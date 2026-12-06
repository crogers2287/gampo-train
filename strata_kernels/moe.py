"""K1 + K4: Fused grouped MoE experts (forward & backward) for INT8_ROW and native GGUF Q8_0/Q6_K/IQ3_XXS/IQ3_S."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import torch
import torch.nn.functional as F

from . import _ext
from .routing import fused_route_and_pack, qwen4_route_and_pack


@dataclass
class ExpertsPack:
    """Uniform descriptor for either int8 per-row experts or native GGUF block experts on GPU."""
    w_gate: torch.Tensor               # int8 [E, 2*I, H] (packed) OR uint8 raw GGUF [bytes]
    w_up: Optional[torch.Tensor]       # None when packed into w_gate, else uint8 raw GGUF
    s_gate: Optional[torch.Tensor]     # bf16 [E, 2*I, 1] (packed) or [E, I] for INT8_ROW, else None
    s_up: Optional[torch.Tensor]       # None when packed or GGUF
    w_dn: torch.Tensor                 # int8 [E, H, I] OR uint8 raw GGUF [bytes]
    s_dn: Optional[torch.Tensor]       # bf16 [E, H, 1] for INT8_ROW, else None
    gate_fmt: int
    up_fmt: int
    dn_fmt: int
    H: int = 1536
    I: int = 512
    E: int = 128


def pack_int8_experts(gu_q: torch.Tensor, gu_s: torch.Tensor, dn_q: torch.Tensor, dn_s: torch.Tensor) -> ExpertsPack:
    E, two_I, H = gu_q.shape
    I = two_I // 2
    return ExpertsPack(
        w_gate=gu_q.contiguous(),
        w_up=None,
        s_gate=gu_s.contiguous(),
        s_up=None,
        w_dn=dn_q.contiguous(),
        s_dn=dn_s.contiguous(),
        gate_fmt=_ext.FMT_INT8_ROW,
        up_fmt=_ext.FMT_INT8_ROW,
        dn_fmt=_ext.FMT_INT8_ROW,
        H=H,
        I=I,
        E=E,
    )


def pack_gguf_experts(layer_dict: dict, device="cuda") -> ExpertsPack:
    E, I, H = layer_dict["shapes"]["gate"]
    return ExpertsPack(
        w_gate=layer_dict["gate_raw"].to(device, non_blocking=True),
        w_up=layer_dict["up_raw"].to(device, non_blocking=True),
        s_gate=None,
        s_up=None,
        w_dn=layer_dict["down_raw"].to(device, non_blocking=True),
        s_dn=None,
        gate_fmt=layer_dict["gate_fmt"],
        up_fmt=layer_dict["up_fmt"],
        dn_fmt=layer_dict["down_fmt"],
        H=H,
        I=I,
        E=E,
    )


def pack_basalt_experts(pack, layer: int, device="cuda") -> ExpertsPack:
    """Stage one layer as three contiguous byte matrices plus per-expert FP32 scales."""
    import numpy as np

    weights, scales = {}, {}
    for role in ("gate", "up", "down"):
        first = pack.projection(layer, 0, role)
        matrix = np.empty((pack.experts, *first.blocks.shape), dtype=np.uint8)
        trailers = np.empty(pack.experts, dtype=np.float32)
        for expert in range(pack.experts):
            projection = pack.projection(layer, expert, role)
            matrix[expert] = projection.blocks
            trailers[expert] = projection.scale
        weights[role] = torch.from_numpy(matrix).to(device)
        scales[role] = torch.from_numpy(trailers).to(device)
    fmt = _ext.FMT_BASALT_NVFP4
    return ExpertsPack(weights["gate"], weights["up"], scales["gate"], scales["up"],
                       weights["down"], scales["down"], fmt, fmt, fmt,
                       H=pack.hidden, I=pack.intermediate, E=pack.experts)


class _FusedMoEExpertsFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x2: torch.Tensor,
        w_route: torch.Tensor,
        sorted_assign: torch.Tensor,
        tile_map: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: Optional[torch.Tensor],
        s_gate: Optional[torch.Tensor],
        s_up: Optional[torch.Tensor],
        w_dn: torch.Tensor,
        s_dn: Optional[torch.Tensor],
        gate_fmt: int,
        up_fmt: int,
        dn_fmt: int,
        H: int,
        I: int,
        E: int,
        top_k: int,
        deterministic: bool,
    ):
        save_ab = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
        y, ab = _ext.ops().moe_fwd(
            x2.contiguous(),
            w_gate,
            w_up,
            s_gate,
            s_up,
            w_dn,
            s_dn,
            gate_fmt,
            up_fmt,
            dn_fmt,
            w_route.contiguous(),
            sorted_assign,
            tile_map,
            H,
            I,
            E,
            top_k,
            save_ab,
            deterministic,
        )
        if save_ab:
            ctx.save_for_backward(ab, w_route, sorted_assign, tile_map, w_gate, w_up, s_gate, s_up, w_dn, s_dn)
            ctx.meta = (gate_fmt, up_fmt, dn_fmt, H, I, E, top_k, deterministic)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        ab, w_route, sorted_assign, tile_map, w_gate, w_up, s_gate, s_up, w_dn, s_dn = ctx.saved_tensors
        gate_fmt, up_fmt, dn_fmt, H, I, E, top_k, deterministic = ctx.meta
        dx, dw = _ext.ops().moe_bwd(
            dy.contiguous(),
            ab,
            w_gate,
            w_up,
            s_gate,
            s_up,
            w_dn,
            s_dn,
            gate_fmt,
            up_fmt,
            dn_fmt,
            w_route,
            sorted_assign,
            tile_map,
            H,
            I,
            E,
            top_k,
            deterministic,
        )
        return (dx, dw) + (None,) * 16


def fused_moe_experts(
    x2: torch.Tensor,
    w_route: torch.Tensor,
    sorted_assign: torch.Tensor,
    tile_map: torch.Tensor,
    experts: ExpertsPack,
    top_k: int = 8,
    deterministic: bool = False,
) -> torch.Tensor:
    return _FusedMoEExpertsFn.apply(
        x2,
        w_route,
        sorted_assign,
        tile_map,
        experts.w_gate,
        experts.w_up,
        experts.s_gate,
        experts.s_up,
        experts.w_dn,
        experts.s_dn,
        experts.gate_fmt,
        experts.up_fmt,
        experts.dn_fmt,
        experts.H,
        experts.I,
        experts.E,
        top_k,
        deterministic,
    )


def fused_moe_forward(
    x: torch.Tensor,
    router: torch.Tensor,
    expert_bias: Optional[torch.Tensor],
    experts: ExpertsPack,
    logit_delta=None,
    top_k: int = 8,
    n_group: int = 8,
    topk_group: int = 4,
    route_scale: float = 2.5,
    deterministic: bool = False,
    native_route=None,
) -> torch.Tensor:
    """End-to-end K2 + K1 fused routed MoE forward (differentiable w.r.t. x and router/logit_delta)."""
    B, T, H = x.shape
    x2 = x.reshape(-1, H)
    logits = F.linear(x2.float(), router)
    if logit_delta is not None:
        logits = logits + (logit_delta(x2) if callable(logit_delta) else logit_delta)
    if experts.gate_fmt == _ext.FMT_BASALT_NVFP4:
        if expert_bias is not None or top_k != 8:
            raise ValueError("Qwen4 uses an unbiased top-8 router")
        route = qwen4_route_and_pack(logits, native_route)
    else:
        route = fused_route_and_pack(logits, expert_bias, n_exp=experts.E, top_k=top_k,
                                     n_group=n_group, topk_group=topk_group, route_scale=route_scale)
    _idx, w, _counts, _offsets, sorted_assign, _inv_perm, tile_map = route
    y = fused_moe_experts(
        x2, w, sorted_assign, tile_map, experts, top_k=top_k, deterministic=deterministic
    )
    return y.view(B, T, H)


@torch.no_grad()
def mmq_moe_forward_eval(
    x2: torch.Tensor,
    w_route: torch.Tensor,
    counts: torch.Tensor,
    offsets: torch.Tensor,
    sorted_assign: torch.Tensor,
    inv_perm: torch.Tensor,
    experts: ExpertsPack,
    top_k: int = 8,
) -> torch.Tensor:
    """GGUF forward using Strata's llama.cpp MMQ kernels (for benchmarking against tile-dequant MMA)."""
    assert _ext.ops().mmq_available(), "Strata MMQ kernels were not compiled in this build"
    assert experts.w_up is not None and experts.gate_fmt != _ext.FMT_INT8_ROW
    N, H = x2.shape
    M = N * top_k
    max_rows = int(counts.max().item())
    if max_rows == 0:
        return torch.zeros_like(x2)
    tk_shift = (top_k).bit_length() - 1
    g = _ext.ops().moe_mmq_gemm(
        x2, sorted_assign, tk_shift, experts.w_gate, experts.gate_fmt,
        offsets, M, max_rows, experts.I, H, experts.E
    )
    u = _ext.ops().moe_mmq_gemm(
        x2, sorted_assign, tk_shift, experts.w_up, experts.up_fmt,
        offsets, M, max_rows, experts.I, H, experts.E
    )
    h = (F.silu(g) * u).to(torch.bfloat16)
    o = _ext.ops().moe_mmq_gemm(
        h, None, -1, experts.w_dn, experts.dn_fmt,
        offsets, M, max_rows, H, experts.I, experts.E
    )
    y = (o[inv_perm].view(N, top_k, H) * w_route.unsqueeze(-1)).sum(dim=1)
    return y.to(x2.dtype)
