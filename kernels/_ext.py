"""Loader for the csrc/ CUDA training kernels (TORCH_LIBRARY + DLL path setup)."""
from __future__ import annotations

import os
from pathlib import Path
import torch

FMT_INT8_ROW = 0
FMT_Q8_0     = 1
FMT_Q6_K     = 2
FMT_IQ3_XXS  = 3
FMT_IQ3_S    = 4

FMT_NAMES = {
    FMT_INT8_ROW: "INT8_ROW",
    FMT_Q8_0:     "Q8_0",
    FMT_Q6_K:     "Q6_K",
    FMT_IQ3_XXS:  "IQ3_XXS",
    FMT_IQ3_S:    "IQ3_S",
}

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
        if (c / "strata_train_torch.dll").exists():
            return c
    raise FileNotFoundError(
        "strata_train_torch.dll not found. Build csrc\\build.ps1 first, "
        "or set STRATA_TRAIN_BIN."
    )


def ensure_loaded():
    global _LOADED
    if _LOADED:
        return torch.ops.strata_train
    bin_dir = find_bin_dir()
    if hasattr(os, "add_dll_directory"):
        _DLL_HANDLES.append(os.add_dll_directory(str(bin_dir)))
    torch_dll = bin_dir / "strata_train_torch.dll"
    torch.ops.load_library(str(torch_dll))
    _LOADED = True
    return torch.ops.strata_train


def ops():
    return ensure_loaded()
