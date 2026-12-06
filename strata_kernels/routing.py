"""K2: GPU group-limited top-k routing, deterministic stable permutation, tile map, and analytical backward."""
from __future__ import annotations

import torch
from . import _ext


class _FusedRouteFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        expert_bias: torch.Tensor,
        n_exp: int,
        top_k: int,
        n_group: int,
        topk_group: int,
        route_scale: float,
        tile_bm: int,
    ):
        idx, w, scores_sel, counts, offsets, sorted_assign, inv_perm, tile_map = _ext.ops().route_fwd(
            logits.contiguous(),
            expert_bias.contiguous(),
            n_exp,
            top_k,
            n_group,
            topk_group,
            route_scale,
            tile_bm,
        )
        ctx.save_for_backward(idx, w, scores_sel)
        ctx.n_exp = n_exp
        ctx.route_scale = route_scale
        ctx.mark_non_differentiable(idx, counts, offsets, sorted_assign, inv_perm, tile_map)
        return idx, w, counts, offsets, sorted_assign, inv_perm, tile_map

    @staticmethod
    def backward(ctx, _didx, dw, *_unused):
        if dw is None:
            return (None,) * 8
        idx, w, scores_sel = ctx.saved_tensors
        dlogits = _ext.ops().route_bwd(
            dw.contiguous(), idx, w, scores_sel, ctx.n_exp, ctx.route_scale
        )
        return dlogits, None, None, None, None, None, None, None


def fused_route_and_pack(
    logits: torch.Tensor,
    expert_bias: torch.Tensor,
    n_exp: int = 128,
    top_k: int = 8,
    n_group: int = 8,
    topk_group: int = 4,
    route_scale: float = 2.5,
    tile_bm: int = 64,
):
    """Route [N, 128] fp32 logits on GPU with zero host syncs.

    Returns (idx [N,8] int32, w [N,8] fp32, counts [128] int32, offsets [129] int32,
             sorted_assign [8*N] int32, inv_perm [8*N] int32, tile_map [max_tiles, 3] int32).
    """
    return _FusedRouteFn.apply(
        logits, expert_bias, n_exp, top_k, n_group, topk_group, route_scale, tile_bm
    )


class _Qwen4Top8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, native):
        if native is None:
            idx, weights = _ext.ops().qwen4_top8(logits.contiguous())
        else:
            idx, weights = native
        ctx.save_for_backward(idx, weights)
        ctx.mark_non_differentiable(idx)
        return idx, weights

    @staticmethod
    def backward(ctx, _didx, dw):
        ids, weights = ctx.saved_tensors
        # Normalization over selected experts cancels the full-softmax denominator.
        grad = weights * (dw - (dw * weights).sum(dim=1, keepdim=True))
        return dw.new_zeros((dw.size(0), 256)).scatter_(1, ids.long(), grad), None


def qwen4_route_and_pack(logits, native=None):
    """Normalized top-8 and stable on-device assignment/worklist for 64-row K1 tiles."""
    ids, weights = _Qwen4Top8.apply(logits, native)
    flat = ids.flatten()
    sorted_ids, perm = torch.sort(flat, stable=True)
    ranks = torch.arange(flat.numel(), device=logits.device, dtype=torch.int32)
    inverse = torch.empty_like(ranks).scatter_(0, perm, ranks)
    experts = torch.arange(257, device=logits.device, dtype=torch.int32)
    offsets = torch.searchsorted(sorted_ids, experts, out_int32=True)
    counts = offsets.diff()
    tiles_per_expert = (counts + 63) // 64
    ends = tiles_per_expert.cumsum(0, dtype=torch.int32)
    tile = torch.arange((flat.numel() + 63) // 64 + 256, device=logits.device, dtype=torch.int32)
    owner = torch.searchsorted(ends, tile, right=True, out_int32=True)
    expert = owner.clamp_max(255).long()
    local = (tile - (ends - tiles_per_expert)[expert]) * 64
    row = offsets[expert] + local
    length = (counts[expert] - local).clamp(0, 64)
    tile_map = torch.stack((owner.masked_fill(owner == 256, -1), row, length), dim=1)
    return ids, weights, counts, offsets, perm.int(), inverse, tile_map
