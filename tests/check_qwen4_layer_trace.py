"""Compare free-running BF16 activations and matched-stock-input replays to Basalt's verifier."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels.basalt_loader import BasaltExperts
from strata_kernels.moe import fused_moe_experts
from strata_kernels.routing import qwen4_route_and_pack
from strata_kernels.qwen4_model import FrozenBlock, ple_residual


def metrics(actual, reference):
    # Keep separate rows for each token and HC stream so averaging cannot hide a bad stream.
    a, b = (v.double().reshape(-1, v.shape[-1]) for v in (actual, reference))
    diff = torch.linalg.vector_norm(a - b, dim=-1)
    rel = diff / torch.linalg.vector_norm(b, dim=-1).clamp_min(1e-30)
    cos = F.cosine_similarity(a, b, dim=-1, eps=1e-30)
    if not (torch.isfinite(rel).all() and torch.isfinite(cos).all()):
        raise ValueError("non-finite layer comparison")
    return {"min_cos": cos.min().item(), "max_rel_l2": rel.max().item()}


def fp8_activation(x, width):
    groups = x.unflatten(-1, (-1, width))
    scale = groups.abs().amax(-1, keepdim=True) / 448
    codes = (groups * torch.where(scale > 0, scale.reciprocal(), 0)).clamp(-448, 448)
    return (codes.to(torch.float8_e4m3fn).float() * scale).flatten(-2)


def fp8_mix_control(pack, idx, streams, gate):
    # The stock small-window kernel normalizes FP32 residuals to BF16, encodes
    # 512-feature segments to E4M3, and encodes each 256-wide rank vector again.
    x = streams * torch.rsqrt(streams.square().mean(-1, keepdim=True) + 1e-6)
    norm = (x.flatten(1) * gate.norm).bfloat16().float()
    down, up = (
        pack.weight(f"blk.{idx}.hc_attn_{k}.weight").decode(device=x.device)
        for k in ("down", "up")
    )
    latent = F.silu(F.linear(fp8_activation(norm, 512), down) / 4)
    mix = F.linear(fp8_activation(latent, 256), up).sigmoid()
    return (mix * norm).reshape_as(streams).mean(1)


def ffn_fixed(block, x, routing):
    weights, order, tiles = routing
    routed = fused_moe_experts(
        x, weights, order, tiles, block.experts, deterministic=True
    )
    shared = F.linear(
        F.silu(F.linear(x, block.gate)) * F.linear(x, block.up), block.down
    )
    return routed + shared * F.linear(x, block.shared_gate).sigmoid()


@torch.no_grad()
def compare(pack, ids, snapshot, device):
    n, hidden = len(ids), pack.hidden
    width = 11 * hidden + 24
    layers = snapshot[:, : 40 * width].reshape(n, 40, width)
    side = snapshot[:, 40 * width :]
    pre_ple = side[:, : 4 * hidden].reshape(n, 4, hidden) + (
        side[:, 4 * hidden : 5 * hidden, None]
        * (2 * (side[:, None, 5 * hidden :] / 4).sigmoid())
    ).transpose(1, 2)
    streams = pack.weight("token_embd.weight").decode(
        ids, device=device, dtype=torch.bfloat16
    )
    streams = streams[:, None].expand(-1, 4, -1)
    report = []
    for idx in range(40):
        row = layers[:, idx]
        native = row[:, : 4 * hidden].reshape(n, 4, hidden)
        mixed = row[:, 4 * hidden : 5 * hidden]
        mixer_out = row[:, 5 * hidden : 6 * hidden]
        post = row[:, 6 * hidden : 10 * hidden].reshape_as(native)
        ffn_input = row[:, 10 * hidden : 11 * hidden]
        tail = row[:, 11 * hidden :]
        injection, ffn_injection = (2 * (tail[:, :8] / 4).sigmoid()).split(4, dim=1)
        native_ids = tail[:, 8:16].contiguous().view(torch.int32).long()
        native_weights = tail[:, 16:24]
        if native_ids.min() < 0 or native_ids.max() >= 256:
            raise ValueError("invalid native expert IDs")
        block = FrozenBlock(pack, idx, device)
        obs = {"layer": idx, "mixer": type(block.mixer).__name__}
        if idx == 1:
            streams = ple_residual(pack, streams, ids, [n])
            local = ple_residual(pack, pre_ple.bfloat16(), ids, [n])
            obs["matched_ple_update"] = metrics(
                local.float() - pre_ple, native - pre_ple
            )
            obs["matched_ple_output"] = metrics(local, native)
            float_ple = ple_residual(pack, pre_ple, ids, [n])
            obs["fp32_ple_update"] = metrics(float_ple - pre_ple, native - pre_ple)
        obs["free_input"] = metrics(streams, native)
        local_mix, local_inject = block.attn_gate(native.bfloat16())
        obs["matched_hc_mix"] = metrics(local_mix, mixed)
        if pack.weight(f"blk.{idx}.hc_attn_down.weight").storage == "hc_fp8":
            obs["matched_hc_fp8_control"] = metrics(
                fp8_mix_control(pack, idx, native, block.attn_gate), mixed
            )
        obs["matched_hc_inject"] = metrics(local_inject, injection)
        obs["matched_mixer"] = metrics(block.mixer(mixed.bfloat16(), [n]), mixer_out)
        obs["native_residual_identity"] = metrics(
            native + injection[..., None] * mixer_out[:, None], post
        )
        if obs["native_residual_identity"]["max_rel_l2"] > 1e-5:
            raise ValueError(f"misaligned native trace at layer {idx}")
        local_ffn, _ = block.ffn_gate(post.bfloat16())
        obs["matched_ffn_hc"] = metrics(local_ffn, ffn_input)
        if idx < 39:
            next_input = (
                pre_ple
                if idx == 0
                else layers[:, idx + 1, : 4 * hidden].reshape_as(native)
            )
            # Isolate the FFN from upstream mixing and bypass routing changes by
            # replaying the exact eight native choices and their weights through K1.
            x = ffn_input.bfloat16()
            logits = F.linear(ffn_input, block.router)
            match_ids = qwen4_route_and_pack(logits)[0]
            obs["matched_router_set_changes"] = (
                (match_ids.sort(1).values != native_ids.sort(1).values)
                .any(1)
                .sum()
                .item()
            )
            weights = torch.zeros_like(logits).scatter_(1, native_ids, native_weights)
            forced_ids, _, _, _, order, _, tiles = qwen4_route_and_pack(weights)
            if not torch.equal(forced_ids.sort(1).values, native_ids.sort(1).values):
                raise ValueError(
                    "native router weights must be positive on eight unique experts"
                )
            routing = weights.gather(1, forced_ids.long()), order, tiles
            updated = (
                post
                + ffn_injection[..., None]
                * ffn_fixed(block, x, routing).float()[:, None]
            )
            obs["matched_ffn_forced_routes"] = metrics(updated, next_input)

            # Save the FFN input from the normal block call. Replay precisely that
            # activation and residual, changing only the selected experts/weights.
            captured = []

            def observe(module, args, output):
                captured.append((args[0], *output))

            with block.ffn_gate.register_forward_hook(observe):
                matched = block(native.bfloat16(), [n])
            obs["matched_block"] = metrics(matched, next_input)
            ((mid, ffn, gate),) = captured
            chosen = qwen4_route_and_pack(F.linear(ffn.float(), block.router))[0]
            changed = (chosen.sort(1).values != native_ids.sort(1).values).any(1)
            obs["block_router_changed_positions"] = changed.nonzero().flatten().tolist()
            fixed = mid + gate[..., None] * ffn_fixed(block, ffn, routing)[:, None]
            obs["matched_block_forced_routes"] = metrics(fixed, next_input)
        streams = block(streams, [n])
        report.append(obs)
        print(
            idx,
            obs["mixer"],
            "free",
            obs["free_input"],
            "matched",
            obs["matched_mixer"],
            flush=True,
        )
        del block
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("pack", "trace", "stock", "probe-scores", "output"):
        cli.add_argument("--" + name, required=True, type=Path)
    args = cli.parse_args()
    stock, probe = (json.loads(f.read_text()) for f in (args.stock, args.probe_scores))
    for key in ("tokens", "base_sha256", "rows"):
        if probe[key] != stock[key]:
            raise ValueError(f"instrumented scoring changed stock {key}")
    ids = np.asarray(stock["tokens"][:-1], dtype=np.int64)
    with BasaltExperts.open(args.pack) as pack:
        if pack.sha256() != stock["base_sha256"]:
            raise ValueError("pack/fixture digest mismatch")
        snapshot = np.fromfile(args.trace, dtype="<f4").reshape(
            len(ids), 40 * (11 * 2048 + 24) + 5 * 2048 + 4
        )
        device = torch.device("cuda", 0)
        report = compare(pack, ids, torch.from_numpy(snapshot).to(device), device)
    result = {
        "base_sha256": stock["base_sha256"],
        "stock_revision": stock["source_revision"],
        "probe_sha256": probe["engine_sha256"],
        "tokens": stock["tokens"],
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "layers": report,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
