"""Gate 1: Op parity against the reference on real activations from 2 packs and 3 layers (L1, L11, L23).

Checks:
  1. K2 Routing: idx bit-exactness, tie-breaking report, w and dlogits max-abs / relative error.
  2. K1 Int8 MoE: forward y, backward dx and dw (fast and --deterministic modes) vs reference MoE.
  3. K1 Native GGUF (Q8_0, Q6_K, IQ3_XXS, IQ3_S): forward y, backward dx and dw vs gguf-py dequantize -> fp32 matmul,
     plus Strata MMQ vs tile-dequant MMA forward comparison.
  4. K3 Fused Loss: CE, top-20+other KD, optional top-16+other stock anchor, and dh backward vs train.py chunk_loss.

Usage (needs the GPU to itself):
  python tests\\check_op_parity.py [--gguf path/to/Ling-3.0-tiny-UDx-Q3.gguf]
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import model as M
import train as T_mod
from data import packs, collate
from strata_kernels import _ext
from strata_kernels.routing import fused_route_and_pack
from strata_kernels.moe import fused_moe_experts, pack_int8_experts, pack_gguf_experts, mmq_moe_forward_eval
from strata_kernels.loss import fused_lm_head_loss
from strata_kernels.gguf_loader import load_gguf_routed_experts, dequantize_gguf_expert_ref

LAYERS = (1, 11, 23)


def err_stats(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af, bf = a.detach().float(), b.detach().float()
    diff = (af - bf).abs()
    max_abs = diff.max().item()
    denom = bf.abs().max().item()
    rel = max_abs / max(1e-12, denom)
    return max_abs, rel


def ref_moe_fp32(x2, idx, w, wg_f32, wu_f32, wd_f32):
    """Exact FP32 reference MoE (for GGUF types: gguf-py dequantize -> fp32 matmul)."""
    N, H = x2.shape
    x_f = x2.float()
    flat = idx.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=128).tolist()
    xs = x_f[order // 8]
    outs = []
    s = 0
    for e, c in enumerate(counts):
        if c:
            a = F.linear(xs[s : s + c], wg_f32[e])
            b = F.linear(xs[s : s + c], wu_f32[e])
            outs.append(F.linear(F.silu(a) * b, wd_f32[e]))
            s += c
    y = torch.cat(outs, 0) * w.reshape(-1)[order].unsqueeze(-1)
    inv = torch.empty_like(order)
    inv[order] = torch.arange(order.numel(), device=order.device)
    return y[inv].view(N, 8, H).sum(1)


def capture_real_activations(m: M.LingLoop, cache_path: Path, n_packs: int = 2):
    examples = torch.load(cache_path, weights_only=False)
    rng = random.Random(1000)
    plist = list(packs(examples, 4096, rng))[:n_packs]
    batches = [collate(examples, p) for p in plist]

    captured = {il: [] for il in LAYERS}
    hidden_packs = []

    hooks = []
    for il in LAYERS:
        def make_hook(layer_id):
            def _hook(_mod, inp, _out):
                captured[layer_id].append(inp[0].detach().clone())
            return _hook
        hooks.append(m.layers[il].mlp.register_forward_hook(make_hook(il)))

    with torch.no_grad():
        for ids, labels, seg, kd in batches:
            ids_g, labels_g = ids.cuda(), labels.cuda()
            kd_g = tuple(t.cuda() for t in kd) if kd is not None else None
            ctx = M.Ctx(seg, "cuda")
            h = m.hidden(ids_g, ctx, T=1, grad=False)[0]
            hidden_packs.append((h.detach().clone(), labels_g, kd_g))

    for hk in hooks:
        hk.remove()
    return captured, hidden_packs


def check_k2_and_k1_int8(m: M.LingLoop, captured: dict):
    print("\n=== Gate 1A: K2 Routing & K1 Int8 MoE (2 packs x L1, L11, L23) ===")
    all_ok = True
    for il in LAYERS:
        mlp: M.MoE = m.layers[il].mlp
        epack = pack_int8_experts(mlp.gu_q, mlp.gu_s, mlp.dn_q, mlp.dn_s)
        for pi, x in enumerate(captured[il]):
            B, T, H = x.shape
            x2_base = x.reshape(-1, H)
            N = x2_base.shape[0]
            dy = torch.randn_like(x2_base) * 0.05

            # --- K2 Routing parity ---
            lg_ref = F.linear(x2_base.float(), mlp.router).detach().requires_grad_(True)
            lg_fus = lg_ref.detach().clone().requires_grad_(True)

            # Reference route
            scores = lg_ref.sigmoid()
            sel = (scores + mlp.expert_bias).detach()
            gs = sel.view(-1, M.N_GROUP, M.N_EXP // M.N_GROUP).topk(2, -1)[0].sum(-1)
            gidx = gs.topk(M.TOPK_GROUP, -1, sorted=False)[1]
            gmask = torch.zeros_like(gs).scatter_(1, gidx, 1.0).bool()
            smask = gmask.unsqueeze(-1).expand(-1, M.N_GROUP, M.N_EXP // M.N_GROUP).reshape(-1, M.N_EXP)
            idx_ref = sel.masked_fill(~smask, float("-inf")).topk(M.TOP_K, -1)[1]
            w_ref = scores.gather(1, idx_ref)
            w_ref = w_ref / (w_ref.sum(-1, keepdim=True) + 1e-20) * M.ROUTE_SCALE

            idx_f, w_f, counts_f, offsets_f, sa_f, inv_f, tmap_f = fused_route_and_pack(lg_fus, mlp.expert_bias)

            idx_mismatch = int((idx_ref.int() != idx_f).sum().item())
            w_abs, w_rel = err_stats(w_f, w_ref)

            # Routing backward
            dw_probe = torch.randn_like(w_ref)
            (w_ref * dw_probe).sum().backward()
            (w_f * dw_probe).sum().backward()
            dlg_abs, dlg_rel = err_stats(lg_fus.grad, lg_ref.grad)

            # Permutation exactness vs torch.argsort(stable=True)
            order_ref = torch.argsort(idx_ref.reshape(-1), stable=True).int()
            perm_mismatch = int((order_ref != sa_f).sum().item())

            ok_r = (idx_mismatch == 0 and perm_mismatch == 0 and w_abs < 1e-5 and dlg_abs < 1e-5)
            all_ok &= ok_r
            print(f"  [{'PASS' if ok_r else 'FAIL'}] K2 L{il} pack{pi}: idx_diff={idx_mismatch} perm_diff={perm_mismatch} "
                  f"w_err=({w_abs:.2e}, {w_rel:.2e}) dlogits=({dlg_abs:.2e}, {dlg_rel:.2e})")

            # --- K1 Int8 MoE forward & backward (fast + deterministic) ---
            # Compare BOTH our fused int8 kernel and the trainer's bf16 reference against an exact fp32 reference
            # (dq8 -> fp32 matmul + fp32 SwiGLU), so large-activation layers like L23 aren't penalized for bf16 ref noise.
            gu_bf16, dn_bf16 = M.dq8(mlp.gu_q, mlp.gu_s), M.dq8(mlp.dn_q, mlp.dn_s)
            wg_f32 = gu_bf16[:, : M.HIDDEN // 3].float() if False else gu_bf16[:, :512].float()
            wu_f32 = gu_bf16[:, 512:].float()
            wd_f32 = dn_bf16.float()

            x_fp32 = x2_base.detach().float().clone().requires_grad_(True)
            wr_fp32 = w_ref.detach().clone().requires_grad_(True)
            y_fp32 = ref_moe_fp32(x_fp32, idx_ref, wr_fp32, wg_f32, wu_f32, wd_f32)
            (y_fp32 * dy.float()).sum().backward()

            # Trainer's bf16 reference path (for side-by-side comparison)
            x_ref = x2_base.clone().requires_grad_(True)
            wr_ref = w_ref.detach().clone().requires_grad_(True)
            flat = idx_ref.reshape(-1)
            order = torch.argsort(flat, stable=True)
            counts = torch.bincount(flat, minlength=M.N_EXP).tolist()
            xs = x_ref[order // M.TOP_K]
            outs, s = [], 0
            for e, c in enumerate(counts):
                if c:
                    a, b = F.linear(xs[s : s + c], gu_bf16[e]).chunk(2, -1)
                    outs.append(F.linear(F.silu(a) * b, dn_bf16[e]))
                    s += c
            y_ref = torch.cat(outs, 0).float() * wr_ref.reshape(-1)[order].unsqueeze(-1)
            inv = torch.empty_like(order)
            inv[order] = torch.arange(order.numel(), device=order.device)
            y_ref = y_ref[inv].view(N, M.TOP_K, H).sum(1).to(x_ref.dtype)
            (y_ref * dy).sum().backward()

            ref_ya, ref_yr = err_stats(y_ref, y_fp32)
            ref_xa, ref_xr = err_stats(x_ref.grad, x_fp32.grad)
            ref_wa, ref_wr = err_stats(wr_ref.grad, wr_fp32.grad)
            print(f"         bf16-ref vs fp32 L{il} pack{pi}: "
                  f"y=({ref_ya:.2e}, {ref_yr:.2e}) dx=({ref_xa:.2e}, {ref_xr:.2e}) dw=({ref_wa:.2e}, {ref_wr:.2e})")

            for det in (False, True):
                x_f = x2_base.clone().requires_grad_(True)
                wr_f = w_ref.detach().clone().requires_grad_(True)
                y_f = fused_moe_experts(x_f, wr_f, sa_f, tmap_f, epack, top_k=M.TOP_K, deterministic=det)
                (y_f * dy).sum().backward()
                ya, yr = err_stats(y_f, y_fp32)
                xa, xr = err_stats(x_f.grad, x_fp32.grad)
                wa, wr_e = err_stats(wr_f.grad, wr_fp32.grad)
                # Pass if kernel error vs fp32 is <= max(bf16_ref_err, 1e-2)
                ok_m = (
                    yr <= max(ref_yr * 1.05, 1e-2)
                    and xr <= max(ref_xr * 1.05, 1e-2)
                    and wr_e <= max(ref_wr * 1.05, 1e-2)
                )
                all_ok &= ok_m
                tag = "det " if det else "fast"
                print(f"  [{'PASS' if ok_m else 'FAIL'}] K1-int8({tag}) vs fp32 L{il} pack{pi}: "
                      f"y=({ya:.2e}, {yr:.2e}) dx=({xa:.2e}, {xr:.2e}) dw=({wa:.2e}, {wr_e:.2e})")
    return all_ok


def check_k1_gguf(m: M.LingLoop, captured: dict, gguf_path: str):
    print(f"\n=== Gate 1B: K1 Native GGUF ({Path(gguf_path).name}) vs gguf-py dequant -> fp32 matmul ===")
    gguf_layers = load_gguf_routed_experts(gguf_path, M.N_LAYERS)
    all_ok = True
    for il in LAYERS:
        entry = gguf_layers[il]
        epack = pack_gguf_experts(entry, device="cuda")
        # Reference: gguf-py dequantize -> fp32 matmul
        wg_ref = dequantize_gguf_expert_ref(entry["gate_raw"], entry["gate_nbytes"], entry["gate_ggml_type"], entry["shapes"]["gate"]).cuda()
        wu_ref = dequantize_gguf_expert_ref(entry["up_raw"], entry["up_nbytes"], entry["up_ggml_type"], entry["shapes"]["up"]).cuda()
        wd_ref = dequantize_gguf_expert_ref(entry["down_raw"], entry["down_nbytes"], entry["down_ggml_type"], entry["shapes"]["down"]).cuda()

        mlp: M.MoE = m.layers[il].mlp
        for pi, x in enumerate(captured[il]):
            x2 = x.reshape(-1, M.HIDDEN)
            dy = torch.randn_like(x2) * 0.05
            with torch.no_grad():
                logits = F.linear(x2.float(), mlp.router)
                idx_f, w_f, counts_f, offsets_f, sa_f, inv_f, tmap_f = fused_route_and_pack(logits, mlp.expert_bias)

            x_ref = x2.detach().float().clone().requires_grad_(True)
            wr_ref = w_f.detach().clone().requires_grad_(True)
            y_ref = ref_moe_fp32(x_ref, idx_f.long(), wr_ref, wg_ref, wu_ref, wd_ref)
            (y_ref * dy.float()).sum().backward()

            x_f = x2.detach().clone().requires_grad_(True)
            wr_f = w_f.detach().clone().requires_grad_(True)
            y_f = fused_moe_experts(x_f, wr_f, sa_f, tmap_f, epack, top_k=M.TOP_K, deterministic=True)
            (y_f * dy).sum().backward()

            ya, yr = err_stats(y_f, y_ref)
            xa, xr = err_stats(x_f.grad, x_ref.grad)
            wa, wr_e = err_stats(wr_f.grad, wr_ref.grad)
            ok_g = (yr < 3e-2 and xr < 3e-2 and wr_e < 3e-2)
            all_ok &= ok_g
            print(f"  [{'PASS' if ok_g else 'FAIL'}] K1-GGUF {entry['types']} L{il} pack{pi}: "
                  f"y=({ya:.2e}, {yr:.2e}) dx=({xa:.2e}, {xr:.2e}) dw=({wa:.2e}, {wr_e:.2e})")

            if _ext.ops().mmq_available() and pi == 0:
                y_mmq = mmq_moe_forward_eval(x2, w_f, counts_f, offsets_f, sa_f, inv_f, epack, top_k=M.TOP_K)
                ma, mr = err_stats(y_mmq, y_ref)
                print(f"         Strata-MMQ vs fp32 ref L{il}: y=({ma:.2e}, {mr:.2e})")

        del wg_ref, wu_ref, wd_ref, epack
        torch.cuda.empty_cache()
    return all_ok


def check_k3_loss(m: M.LingLoop, hidden_packs: list):
    print("\n=== Gate 1C: K3 Fused lm_head + CE + Top-20 KD + Top-16 Anchor KL ===")
    all_ok = True
    for pi, (h0, labels, kd) in enumerate(hidden_packs):
        T = h0.shape[0]
        # Synthetic top-16 stock anchor on ~15% of positions to exercise the 3rd term too.
        anc_pos = torch.arange(0, T, 7, device="cuda", dtype=torch.long)
        with torch.no_grad():
            anc_lg = F.linear(h0[anc_pos], m.lm_head).float()
            anc_lps, anc_ids = F.log_softmax(anc_lg, -1).topk(16, dim=-1)
        anchor = (anc_pos, anc_ids, anc_lps)

        # Reference chunk_loss (CE + KD + Anchor)
        h_ref = h0.clone().requires_grad_(True)
        ce_ref, kd_ref = h_ref.new_zeros((), dtype=torch.float32), h_ref.new_zeros((), dtype=torch.float32)
        for s in range(0, T, 512):
            e = min(T, s + 512)
            c_i, k_i = T_mod.chunk_loss(m, h_ref[s:e], labels[s:e], kd, s, e)
            ce_ref = ce_ref + c_i
            kd_ref = kd_ref + k_i
        # Reference anchor KL
        lq_a = F.log_softmax(F.linear(h_ref[anc_pos], m.lm_head).float(), -1)
        lqi_a = lq_a.gather(1, anc_ids)
        pa = anc_lps.exp()
        qa = lqi_a.exp()
        po = (1 - pa.sum(-1)).clamp_min(0)
        qo = (1 - qa.sum(-1)).clamp_min(1e-6)
        anc_ref = ((pa * (anc_lps - lqi_a)).sum(-1) + torch.where(po > 1e-6, po * (po.clamp_min(1e-12).log() - qo.log()), torch.zeros_like(po))).sum()

        n_lab = max(1, int((labels != -100).sum().item()))
        n_kd = max(1, int(kd[0].numel()) if kd is not None else 1)
        n_anc = max(1, int(anc_pos.numel()))
        (ce_ref / n_lab + kd_ref / n_kd + 0.1 * anc_ref / n_anc).backward()

        for det in (False, True):
            h_f = h0.clone().requires_grad_(True)
            ce_f, kd_f, anc_f = fused_lm_head_loss(h_f, m.lm_head, labels, kd=kd, anchor=anchor, deterministic=det)
            (ce_f / n_lab + kd_f / n_kd + 0.1 * anc_f / n_anc).backward()

            ce_e = abs(ce_f.item() - ce_ref.item()) / n_lab
            kd_e = abs(kd_f.item() - kd_ref.item()) / n_kd
            anc_e = abs(anc_f.item() - anc_ref.item()) / n_anc
            dh_a, dh_r = err_stats(h_f.grad, h_ref.grad)
            ok_l = (ce_e < 5e-4 and kd_e < 5e-4 and anc_e < 5e-4 and dh_r < 2e-2)
            all_ok &= ok_l
            tag = "det " if det else "fast"
            print(f"  [{'PASS' if ok_l else 'FAIL'}] K3({tag}) pack{pi}: "
                  f"ce_diff={ce_e:.2e} kd_diff={kd_e:.2e} anc_diff={anc_e:.2e} dh=({dh_a:.2e}, {dh_r:.2e})")
    return all_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=None, help="Optional native GGUF file (e.g. UDx-Q3 or UDx-Q6) for Gate 1B")
    ap.add_argument("--cache", default=str(T_mod.CACHE_DIR / "train.pt"))
    a = ap.parse_args()

    torch.manual_seed(0)
    m = M.LingLoop(arm="base", moe_kernel="ref")
    captured, hidden_packs = capture_real_activations(m, Path(a.cache), n_packs=2)

    ok = True
    ok &= check_k2_and_k1_int8(m, captured)
    ok &= check_k3_loss(m, hidden_packs)
    if a.gguf:
        ok &= check_k1_gguf(m, captured, a.gguf)
    print("\nGATE 1:", "ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
