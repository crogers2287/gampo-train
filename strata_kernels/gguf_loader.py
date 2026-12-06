"""Native GGUF expert block loader (Q8_0, Q6_K, IQ3_XXS, IQ3_S) with zero int8 re-rounding."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Any
import numpy as np
import torch

from ._ext import FMT_Q8_0, FMT_Q6_K, FMT_IQ3_XXS, FMT_IQ3_S

_GGUF_TRAIL_PAD = 512  # trailing zero bytes for Strata MMQ over-read safety


def _import_gguf():
    try:
        import gguf  # type: ignore
        return gguf
    except ImportError:
        pass
    here = Path(__file__).resolve()
    candidates = [
        here.parents[1] / "third_party" / "InsanelyBiasedStrata" / "third_party" / "llama.cpp" / "gguf-py",
    ]
    for c in candidates:
        if c.is_dir():
            s = str(c)
            if s not in sys.path:
                sys.path.insert(0, s)
            import gguf  # type: ignore
            return gguf
    raise ImportError("Could not import gguf-py: pip install gguf, or clone with --recurse-submodules")


def gguf_type_to_fmt(tensor_type) -> int:
    name = str(tensor_type.name).upper()
    mapping = {
        "Q8_0": FMT_Q8_0,
        "Q6_K": FMT_Q6_K,
        "IQ3_XXS": FMT_IQ3_XXS,
        "IQ3_S": FMT_IQ3_S,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported GGUF expert quant type: {name} (supported: {sorted(mapping)})")
    return mapping[name]


def load_gguf_routed_experts(path: str | Path, n_layers: int = 24) -> Dict[int, Dict[str, Any]]:
    """Read raw GGUF blocks for blk.{1..n_layers-1}.ffn_{gate,up,down}_exps.weight onto CPU uint8 buffers.

    Returns {il: {"gate_raw": u8, "up_raw": u8, "down_raw": u8,
                  "gate_fmt": int, "up_fmt": int, "down_fmt": int,
                  "types": [gate_name, up_name, down_name],
                  "shapes": {"gate": (E, I, H), "up": (E, I, H), "down": (E, H, I)}}}.
    """
    gguf = _import_gguf()
    reader = gguf.GGUFReader(str(path))
    tensors = {t.name: t for t in reader.tensors}
    out: Dict[int, Dict[str, Any]] = {}
    for il in range(1, n_layers):
        entry: Dict[str, Any] = {"types": [], "shapes": {}}
        for role in ("gate", "up", "down"):
            t = tensors[f"blk.{il}.ffn_{role}_exps.weight"]
            fmt = gguf_type_to_fmt(t.tensor_type)
            # gguf shape is ne order [cols, rows, experts] -> reverse to [E, rows, cols]
            shape = tuple(int(v) for v in reversed(t.shape))
            raw_np = np.array(t.data.view(np.uint8).reshape(-1), copy=True)
            # Pad with _GGUF_TRAIL_PAD zero bytes so both our tile kernels and Strata MMQ are always safe.
            buf = torch.zeros(raw_np.size + _GGUF_TRAIL_PAD, dtype=torch.uint8)
            buf[: raw_np.size].copy_(torch.from_numpy(raw_np))
            entry[f"{role}_raw"] = buf
            entry[f"{role}_nbytes"] = int(raw_np.size)
            entry[f"{role}_fmt"] = fmt
            entry[f"{role}_ggml_type"] = t.tensor_type
            entry["types"].append(str(t.tensor_type.name))
            entry["shapes"][role] = shape
        assert entry["shapes"]["gate"] == (128, 512, 1536), entry["shapes"]
        assert entry["shapes"]["up"] == (128, 512, 1536), entry["shapes"]
        assert entry["shapes"]["down"] == (128, 1536, 512), entry["shapes"]
        out[il] = entry
    return out


def dequantize_gguf_expert_ref(raw_u8: torch.Tensor, nbytes: int, ggml_type, shape: tuple[int, ...]) -> torch.Tensor:
    """Reference CPU dequantization via gguf-py -> float32 tensor of logical `shape`."""
    gguf = _import_gguf()
    from gguf.quants import dequantize  # type: ignore

    arr = raw_u8[:nbytes].detach().cpu().numpy()
    dq = dequantize(arr, ggml_type)
    return torch.from_numpy(np.ascontiguousarray(dq.reshape(shape), dtype=np.float32))
