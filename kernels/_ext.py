"""Load the native strata_train PyTorch operators."""
from __future__ import annotations

import os
from pathlib import Path
import torch

FMT_INT8_ROW = 0
FMT_Q8_0     = 1
FMT_Q6_K     = 2
FMT_IQ3_XXS  = 3
FMT_IQ3_S    = 4

FMT_BASALT_NVFP4 = 5

FMT_NAMES = {
    FMT_BASALT_NVFP4: "BASALT_NVFP4",
    FMT_INT8_ROW: "INT8_ROW",
    FMT_Q8_0:     "Q8_0",
    FMT_Q6_K:     "Q6_K",
    FMT_IQ3_XXS:  "IQ3_XXS",
    FMT_IQ3_S:    "IQ3_S",
}

_LIBRARY = "strata_train_torch.dll" if os.name == "nt" else "libstrata_train_torch.so"
_LOADED = False
_DLL_HANDLES = []


def find_bin_dir() -> Path:
    env = os.environ.get("STRATA_TRAIN_BIN")
    if env:
        p = Path(env)
        if p.is_dir():
            return p
    here = Path(__file__).resolve()
    candidates = [
        here.parents[1] / "csrc" / "build" / "bin",
    ]
    for c in candidates:
        if (c / _LIBRARY).exists():
            return c
    raise FileNotFoundError(
        f"{_LIBRARY} not found. Build csrc first, "
        "or set STRATA_TRAIN_BIN."
    )


def ensure_loaded():
    global _LOADED
    if _LOADED:
        return torch.ops.strata_train
    bin_dir = find_bin_dir()
    if hasattr(os, "add_dll_directory"):
        _DLL_HANDLES.append(os.add_dll_directory(str(bin_dir)))
    library = bin_dir / _LIBRARY
    torch.ops.load_library(str(library))
    _LOADED = True
    return torch.ops.strata_train


def ops():
    return ensure_loaded()
