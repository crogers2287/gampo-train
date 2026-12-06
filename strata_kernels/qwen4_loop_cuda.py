"""The row-independent CUDA overlay arithmetic shared with the native text verifier."""

import ctypes
from functools import lru_cache
import os
from pathlib import Path

import torch

from . import _ext
from .basalt_forward import NativeState
from .qwen4_sequence import refine_streams


@lru_cache(maxsize=1)
def _library():
    path = os.environ.get("GAMPO_LOOP_LIBRARY")
    lib = ctypes.CDLL(str(Path(path) if path else _ext.find_bin_dir() / "libstrata_qwen4_loop.so"))
    lib.gampo_loop_refine.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    lib.gampo_loop_refine.restype = ctypes.c_int
    return lib


def refine_native(previous, candidate, down, up, step, gate):
    tokens, streams, hidden = previous.shape
    if down.ndim != 2:
        raise ValueError("expected a rank by width down projection")
    rank = down.shape[0]
    if (streams, hidden) != (4, 2048) or candidate.shape != previous.shape or rank not in (16, 32):
        raise ValueError("invalid Qwen4 overlay dimensions")
    if (down.shape != (rank, hidden) or up.shape != (hidden, rank) or
            step.shape != (rank,) or gate.shape != (streams, 1) or tokens < 1):
        raise ValueError("invalid Qwen4 overlay parameter dimensions")
    if down.dtype not in (torch.float32, torch.bfloat16) or any(
        param.dtype != down.dtype for param in (up, step, gate)
    ):
        raise ValueError("expected homogeneous FP32 or BF16 overlay weights")
    if (previous.dtype != torch.float32 or candidate.dtype != torch.float32 or
            previous.device != candidate.device or not previous.is_cuda):
        raise ValueError("native Qwen4 residuals must be FP32 CUDA tensors")
    with torch.cuda.device(previous.device):
        params = [p.to(previous.device) for p in (down, up, step, gate)]
        bf16 = down.dtype == torch.bfloat16
        with torch.no_grad():
            args = [previous.contiguous(), candidate.contiguous(), *(p.float().contiguous() for p in params)]
            features = previous.new_empty((tokens, streams, rank))
            output = torch.empty_like(args[0])
            # CUDA grid.y holds the four stream rows of each token.
            for start in range(0, tokens, 16383):
                stop = min(start + 16383, tokens)
                ptrs = [args[0][start], args[1][start], *args[2:], features[start], output[start]]
                code = _library().gampo_loop_refine(*(p.data_ptr() for p in ptrs), stop - start, rank,
                                                    bf16, torch.cuda.current_stream().cuda_stream)
                if code:
                    raise RuntimeError(f"Qwen4 overlay CUDA launch failed with code {code}")
        if torch.is_grad_enabled() and any(t.requires_grad for t in (previous, candidate, *params)):
            return NativeState.apply(output, refine_streams(previous, candidate, *params))
        return output
