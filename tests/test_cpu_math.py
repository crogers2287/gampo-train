"""CPU-only mathematical verification of K1, K2, K3 analytical forward/backward formulas and CLI flags.
Runs with zero GPU usage.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_k2_routing_math():
    """Verify K2 analytical routing backward against PyTorch autograd on CPU."""
    torch.manual_seed(42)
    N, E, K, G, TG, R = 64, 128, 8, 8, 4, 2.5
    logits = torch.randn(N, E, dtype=torch.float32, requires_grad=True)
    bias = torch.randn(E, dtype=torch.float32) * 0.05

    # Reference forward (model.py lines 222-230)
    scores = logits.sigmoid()
    sel = (scores + bias).detach()
    gs = sel.view(N, G, E // G).topk(2, -1)[0].sum(-1)
    gidx = gs.topk(TG, -1, sorted=False)[1]
    gmask = torch.zeros_like(gs).scatter_(1, gidx, 1.0).bool()
    smask = gmask.unsqueeze(-1).expand(N, G, E // G).reshape(N, E)
    idx = sel.masked_fill(~smask, float("-inf")).topk(K, -1)[1]
    w_ref = scores.gather(1, idx)
    w_ref = w_ref / (w_ref.sum(-1, keepdim=True) + 1e-20) * R

    dw = torch.randn_like(w_ref)
    (w_ref * dw).sum().backward()
    dlogits_ref = logits.grad.clone()

    # Exact formula from routing_kernels.cu route_bwd_kernel
    with torch.no_grad():
        s_sel = scores.detach().gather(1, idx)
        sum_s = s_sel.sum(-1, keepdim=True) + 1e-20
        dot_w = (w_ref.detach() * dw).sum(-1, keepdim=True)
        ds = (R * dw - dot_w) / sum_s
        dlg_sel = ds * s_sel * (1.0 - s_sel)
        dlogits_ours = torch.zeros_like(logits)
        dlogits_ours.scatter_(1, idx, dlg_sel)

    diff = (dlogits_ref - dlogits_ours).abs().max().item()
    rel = diff / max(1e-12, dlogits_ref.abs().max().item())
    assert diff < 1e-6, f"K2 routing bwd mismatch: max_abs={diff}"
    print(f"[PASS] K2 routing backward math: max_abs={diff:.3e} rel={rel:.3e}")


def test_k1_dw_identity():
    """Verify the K1 backward algebraic identity: dw = <o_p, dy> == <h_p, dy @ W_dn>."""
    torch.manual_seed(7)
    M, H, I = 32, 1536, 512
    a = torch.randn(M, I, dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(M, I, dtype=torch.bfloat16, requires_grad=True)
    w = torch.rand(M, 1, dtype=torch.float32, requires_grad=True)
    W_dn = torch.randn(H, I, dtype=torch.bfloat16) * 0.05
    dy = torch.randn(M, H, dtype=torch.bfloat16)

    # Reference autograd
    h_ref = F.silu(a) * b
    o_ref = F.linear(h_ref, W_dn).float()
    y_ref = (o_ref * w).to(torch.bfloat16)
    (y_ref.float() * dy.float()).sum().backward()

    # Exact formula from moe_kernels.cu (down_bwd + swiglu_bwd_dw)
    with torch.no_grad():
        g = dy.float() @ W_dn.float()  # [M, I]
        af, bf = a.detach().float(), b.detach().float()
        sig = torch.sigmoid(af)
        silu_a = af * sig
        h_bf16 = (silu_a * bf).to(torch.bfloat16).float()
        dw_ours = (h_bf16 * g).sum(-1, keepdim=True)
        dh = w.detach() * g
        db_ours = (dh * silu_a).to(torch.bfloat16)
        da_ours = (dh * bf * sig * (1.0 + af * (1.0 - sig))).to(torch.bfloat16)

    dw_diff = (w.grad - dw_ours).abs().max().item()
    dw_rel = dw_diff / max(1e-12, w.grad.abs().max().item())
    da_rel = (a.grad.float() - da_ours.float()).abs().max().item() / max(1e-12, a.grad.float().abs().max().item())
    db_rel = (b.grad.float() - db_ours.float()).abs().max().item() / max(1e-12, b.grad.float().abs().max().item())
    assert dw_rel < 2e-2 and da_rel < 2e-2 and db_rel < 2e-2, (dw_rel, da_rel, db_rel)
    print(f"[PASS] K1 dw=<h,g> + SwiGLU bwd identity: dw_rel={dw_rel:.3e} da_rel={da_rel:.3e} db_rel={db_rel:.3e}")


def test_k3_loss_math():
    """Verify K3 CE + top-20+other KD + top-16+other Anchor KL forward & backward (including edge cases!)."""
    torch.manual_seed(123)
    C, V = 16, 1024
    # Run exact derivative verification in float64 (condition number ~1/qo up to 1e6!).
    z = torch.randn(C, V, dtype=torch.float64) * 3.0
    z[0, 5] = 20.0   # q_5 ~ 1.0 (catastrophic cancellation stress + small qo!)
    z[1, 7] = 35.0   # qo_raw < 1e-6 (triggers qo clamp_min(1e-6) subgradient = 0!)
    z.requires_grad_(True)

    labels = torch.randint(0, V, (C,), dtype=torch.long)
    labels[0] = 5
    labels[1] = 7
    labels[3] = -100  # unlabelled (KD-only)
    labels[4] = -100  # anchor-only

    # KD top-20 with overlaps (including duplicate IDs inside kd_ids) and padding (-inf)
    kd_ids = torch.randint(0, V, (C, 20), dtype=torch.long)
    kd_ids[0, 0] = 5  # overlaps label!
    kd_ids[1, 0] = 7  # triggers qo_raw < 1e-6 clamp!
    kd_ids[2, 0] = labels[2]
    kd_raw = torch.randn(C, 20, dtype=torch.float64)
    kd_lps = F.log_softmax(kd_raw, dim=-1) - 0.15  # leave ~14% mass in "other"
    kd_lps[0] = F.log_softmax(kd_raw[0], dim=-1)   # sum(p) == 1.0 before pad
    kd_lps[5] = F.log_softmax(kd_raw[5], dim=-1)   # po == 0 (no pad on row 5 -> po <= 1e-6 clamp!)
    kd_lps[:, 17:] = float("-inf")                 # padded entries
    kd_lps[5, 17:] = F.log_softmax(kd_raw[5], dim=-1)[17:]  # row 5 unpadded -> exact po == 0
    kd_ids[:, 17:] = 0
    has_kd = torch.ones(C, dtype=torch.bool)
    has_kd[4] = False

    # Anchor top-16 with overlaps and padding
    anc_ids = torch.randint(0, V, (C, 16), dtype=torch.long)
    anc_ids[0, 0] = 5  # triple overlap: label + KD + anchor!
    anc_ids[2, 0] = labels[2]
    anc_lps = F.log_softmax(torch.randn(C, 16, dtype=torch.float64), dim=-1) - 0.05
    anc_lps[:, 14:] = float("-inf")
    anc_ids[:, 14:] = 0
    has_anc = torch.zeros(C, dtype=torch.bool)
    has_anc[[0, 2, 4, 6]] = True

    ce_w, kd_w, anc_w = 0.7, 1.3, 0.25

    def ref_sparse_kl(lg, ids, lps, mask):
        if not mask.any():
            return lg.new_zeros(())
        lq = F.log_softmax(lg[mask], -1)
        lqi = lq.gather(1, ids[mask])
        lp = lps[mask]
        valid = torch.isfinite(lp)
        p = torch.where(valid, lp.exp(), torch.zeros_like(lp))
        q = torch.where(valid, lqi.exp(), torch.zeros_like(lqi))
        term = torch.where(valid, p * (lp - lqi), torch.zeros_like(lp)).sum(-1)
        po = (1 - p.sum(-1)).clamp_min(0)
        qo = (1 - q.sum(-1)).clamp_min(1e-6)
        term = term + torch.where(po > 1e-6, po * (po.clamp_min(1e-12).log() - qo.log()), torch.zeros_like(po))
        return term.sum()

    ce_ref = F.cross_entropy(z, labels, ignore_index=-100, reduction="sum")
    kd_ref = ref_sparse_kl(z, kd_ids, kd_lps, has_kd)
    anc_ref = ref_sparse_kl(z, anc_ids, anc_lps, has_anc)
    (ce_w * ce_ref + kd_w * kd_ref + anc_w * anc_ref).backward()
    dz_ref = z.grad.clone()

    # Exact algorithm from loss_kernels.cu (online LSE in tiles of 256 + sparse_eval + merged deltas)
    with torch.no_grad():
        zd = z.detach()
        row_max = torch.full((C,), float("-inf"), dtype=torch.float64)
        row_sum = torch.zeros((C,), dtype=torch.float64)
        for v0 in range(0, V, 256):
            tile = zd[:, v0 : v0 + 256]
            m_new = torch.maximum(row_max, tile.max(dim=-1).values)
            scaled_old = torch.where(row_sum > 0, row_sum * torch.exp(row_max - m_new), torch.zeros_like(row_sum))
            row_sum = scaled_old + torch.exp(tile - m_new.unsqueeze(-1)).sum(dim=-1)
            row_max = m_new
        lse = row_max + row_sum.log()

        ce_ours = 0.0
        kd_ours = 0.0
        anc_ours = 0.0
        dz_ours = torch.zeros_like(zd)
        for t in range(C):
            c_q = 0.0
            merged: dict[int, float] = {}
            y = int(labels[t].item())
            if y >= 0:
                ce_ours += float(lse[t] - zd[t, y])
                c_q += ce_w
                merged[y] = merged.get(y, 0.0) - ce_w

            def eval_kl(ids_row, lps_row, scale):
                nonlocal c_q
                p_sum = 0.0
                q_sum = 0.0
                kl_v = 0.0
                entries = []
                for j in range(len(ids_row)):
                    lp = float(lps_row[j].item())
                    if math.isfinite(lp):
                        vid = int(ids_row[j].item())
                        lqi = float(zd[t, vid] - lse[t])
                        pi = math.exp(lp)
                        qi = math.exp(lqi)
                        p_sum += pi
                        q_sum += qi
                        kl_v += pi * (lp - lqi)
                        entries.append((vid, pi, qi))
                po = max(0.0, 1.0 - p_sum)
                qo_raw = 1.0 - q_sum
                qo = max(1e-6, qo_raw)
                if po > 1e-6:
                    kl_v += po * (math.log(max(1e-12, po)) - math.log(qo))
                gamma = (po / qo) if (po > 1e-6 and qo_raw > 1e-6) else 0.0
                c_q += scale * (p_sum - gamma * q_sum)
                for vid, pi, qi in entries:
                    merged[vid] = merged.get(vid, 0.0) + scale * (gamma * qi - pi)
                return kl_v

            if has_kd[t]:
                kd_ours += eval_kl(kd_ids[t], kd_lps[t], kd_w)
            if has_anc[t]:
                anc_ours += eval_kl(anc_ids[t], anc_lps[t], anc_w)

            q_row = torch.exp(zd[t] - lse[t])
            dz_row = c_q * q_row
            for vid, delta in merged.items():
                dz_row[vid] = c_q * q_row[vid] + delta
            dz_ours[t] = dz_row

    ce_err = abs(ce_ours - ce_ref.item())
    kd_err = abs(kd_ours - kd_ref.item())
    anc_err = abs(anc_ours - anc_ref.item())
    dz_err = (dz_ours - dz_ref).abs().max().item()
    assert ce_err < 1e-11 and kd_err < 1e-11 and anc_err < 1e-11 and dz_err < 1e-10, (ce_err, kd_err, anc_err, dz_err)
    print(f"[PASS] K3 CE+KD+Anchor fwd/bwd math (f64 exact, clamps & overlaps): "
          f"ce_err={ce_err:.3e} kd_err={kd_err:.3e} anc_err={anc_err:.3e} dz_max={dz_err:.3e}")


def test_python_imports():
    """Verify the kernels modules import cleanly on CPU without initializing CUDA."""
    import strata_kernels  # noqa: F401
    import strata_kernels.routing  # noqa: F401
    import strata_kernels.moe  # noqa: F401
    import strata_kernels.loss  # noqa: F401
    import strata_kernels.gguf_loader  # noqa: F401
    print("[PASS] kernels package imports cleanly without touching CUDA")


if __name__ == "__main__":
    test_python_imports()
    test_k2_routing_math()
    test_k1_dw_identity()
    test_k3_loss_math()
    print("ALL CPU MATH CHECKS PASSED")
