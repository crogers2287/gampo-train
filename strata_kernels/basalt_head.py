"""Tiled teacher-forced inference with Basalt's native activation and head encodings."""

import torch

from . import _ext


def native_logit_tiles(view, hidden, v_tile):
    """Yield bounded FP32 logit tiles from a single chunk of hidden rows."""
    h = hidden.float()
    if view.storage == "Q8_0":
        # Native q8_1 rounds codes away from zero using the unrounded block scale.
        blocks = h.unflatten(1, (64, 32))
        scale = (blocks.abs().amax(-1, keepdim=True) / 127).clamp_max(65504)
        scaled = blocks / torch.where(scale > 0, scale, 1)
        codes = scaled.sign() * (scaled.abs() + 0.5).floor().clamp_max(127)
        activ = (codes * scale.half().float()).flatten(1)
    elif view.storage == "head_i8":
        scale = h.abs().amax(-1, keepdim=True) / 127
        activ = (h * torch.where(scale > 0, scale.reciprocal(), 0)).round().clamp(-127, 127)
        # cuBLAS int8 GEMM needs aligned row counts. Only pad the short token
        # dimension. The largest 2,048-element integer dot fits exactly in int32.
        int8_activ = None
        if h.is_cuda and h.shape[1] == 2048 and torch.cuda.get_device_capability(h.device)[0] >= 8:
            if not (torch.is_grad_enabled() and h.requires_grad):
                rows = max(32, ((len(h) + 7) // 8) * 8)
                int8_activ = torch.nn.functional.pad(activ.to(torch.int8), (0, 0, 0, rows - len(h)))
    else:
        raise ValueError(f"unsupported stock head encoding {view.storage}")
    for col in range(0, len(view.data), v_tile):
        sl = slice(col, col + v_tile)
        if view.storage == "Q8_0":
            weight = view.decode(sl, device=h.device, dtype=torch.float64)
            tile = (activ.double() @ weight.T).float()
        else:
            weight = torch.from_numpy(view.data[sl].copy())
            if int8_activ is not None and len(weight) % 8 == 0:
                dots = torch._int_mm(int8_activ, weight.to(h.device).T)[:len(h)]
            else:
                dots = activ.double() @ weight.to(h.device, torch.float64).T
            weight_scale = torch.from_numpy(view.scales[sl].copy()).to(h.device)
            tile = dots.float() * scale * weight_scale
        yield col, tile


@torch.no_grad()
def native_head_logprobs(pack, hidden, labels, v_tile=2048, c_tile=128):
    """Score frozen rows with the K3 log-sum-exp and target gather reductions."""
    from .loss import MAX_SPARSE

    view = pack.weight("output.weight")
    if hidden.ndim != 2 or hidden.shape[1] != 2048 or labels.shape != (len(hidden),):
        raise ValueError("expected hidden rows [tokens,2048] and one target per row")
    if not 0 < v_tile < len(view.data) or c_tile <= 0:
        raise ValueError("expected bounded positive tiles")
    if labels.dtype not in (torch.int32, torch.int64) or ((labels < 0) | (labels >= len(view.data))).any():
        raise ValueError("expected scored vocabulary IDs")
    result = torch.empty(len(labels), dtype=torch.float32, device=hidden.device)
    ops = _ext.ops()
    for start in range(0, len(hidden), c_tile):
        h = hidden[start : start + c_tile].float()
        ids = torch.full((len(h), MAX_SPARSE), -1, device=h.device, dtype=torch.int32)
        ids[:, 0] = labels[start : start + c_tile]
        maxima = h.new_full((len(h),), -torch.inf)
        sums = h.new_zeros(len(h))
        selected = h.new_zeros(ids.shape)
        for col, tile in native_logit_tiles(view, h, v_tile):
            ops.loss_online_lse_tile(tile, maxima, sums, ids, selected, col)
        result[start : start + len(h)] = selected[:, 0] - (maxima + sums.log())
    return result


@torch.no_grad()
def native_anchor(pack, hidden, positions, *, v_tile=2048, c_tile=64):
    """Return stock top-16 IDs and normalized log probabilities in K3 anchor format."""
    from .loss import MAX_ANC, MAX_SPARSE

    view = pack.weight("output.weight")
    if not MAX_ANC <= v_tile < len(view.data) or c_tile < 1:
        raise ValueError("invalid anchor tile size")
    selected = hidden.index_select(0, positions)
    ids_out = positions.new_empty((len(selected), MAX_ANC), dtype=torch.int32)
    lp_out = hidden.new_empty(ids_out.shape, dtype=torch.float32)
    for start in range(0, len(selected), c_tile):
        h = selected[start:start+c_tile]
        maxima = h.new_full((len(h),), -torch.inf)
        sums = h.new_zeros(len(h))
        unused = ids_out.new_full((len(h), MAX_SPARSE), -1)
        scratch = h.new_zeros(unused.shape)
        best = h.new_empty((len(h), 0))
        best_ids = ids_out.new_empty((len(h), 0))
        for col, tile in native_logit_tiles(view, h, v_tile):
            _ext.ops().loss_online_lse_tile(tile, maxima, sums, unused, scratch, col)
            values, indices = tile.topk(min(MAX_ANC, tile.shape[1]), dim=1)
            pooled = torch.cat((best, values), dim=1)
            pooled_ids = torch.cat((best_ids, (indices + col).int()), dim=1)
            best, order = pooled.topk(min(MAX_ANC, pooled.shape[1]), dim=1)
            best_ids = pooled_ids.gather(1, order)
        ids_out[start:start+len(h)] = best_ids
        lp_out[start:start+len(h)] = best - (maxima + sums.log())[:, None]
    return positions, ids_out, lp_out
