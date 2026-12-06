"""Standalone Qwen4 loop weights and the extra-pass residual update."""
from pathlib import Path
import os
import re
import tempfile

import torch
from torch import nn

from .qwen4_sequence import refine_streams


class LoopOverlay(nn.Module):
    """One residual adapter and exit gate for each additional visit to the middle slice."""

    def __init__(self, base_sha256, *, first=12, last=27, rank=16, device="cpu", dtype=torch.float32):
        super().__init__()
        if not re.fullmatch(r"[a-f0-9]{64}", base_sha256):
            raise ValueError("expected the immutable base SHA-256")
        if not (1 < first <= last < 39) or rank not in (16, 32):
            raise ValueError("invalid middle slice or adapter rank")
        if dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("overlay tensors must be BF16 or FP32")
        self.base_sha256 = base_sha256
        self.first, self.last, self.rank = first, last, rank
        alloc = dict(device=device, dtype=dtype)
        self.down = nn.Parameter(torch.empty(2, rank, 2048, **alloc))
        self.up = nn.Parameter(torch.empty(2, 2048, rank, **alloc))
        self.step = nn.Parameter(torch.zeros(2, rank, **alloc))
        self.exit_gate = nn.Parameter(torch.zeros(2, 4, 1, **alloc))
        for slot in range(2):
            nn.init.kaiming_uniform_(self.down[slot], a=5**0.5)
            nn.init.kaiming_uniform_(self.up[slot], a=5**0.5)

    def forward(self, previous, candidate, pass_number):
        if pass_number not in (2, 3):
            raise ValueError("expected an additional pass numbered 2 or 3")
        if previous.shape != candidate.shape or previous.shape[-2:] != (4, 2048):
            raise ValueError("expected matching four-stream residuals")
        # Master parameters and optimizer can stay on GPU 0 across device boundaries.
        slot = pass_number - 2
        weights = (param[slot].to(previous.device) for param in (self.down, self.up, self.step, self.exit_gate))
        return refine_streams(previous, candidate, *weights)

    def save(self, path):
        from safetensors.torch import save_file
        path = Path(path)
        if path.suffix != ".safetensors":
            raise ValueError("loop checkpoint output must end in .safetensors")
        meta = dict(format="gampo.qwen4.loop.v1", base_sha256=self.base_sha256,
                    first=str(self.first), last=str(self.last), rank=str(self.rank))
        weights = {k:v.detach().cpu().contiguous() for k,v in self.state_dict().items()}
        if not all(v.isfinite().all() for v in weights.values()):
            raise ValueError("nonfinite loop overlay")
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".overlay-", delete=False) as tmp:
            staged = Path(tmp.name)
        try:
            save_file(weights, staged, metadata=meta)
            os.replace(staged, path)
        finally:
            staged.unlink(missing_ok=True)

    @classmethod
    def load(cls, path, *, base_sha256, device="cpu"):
        from safetensors import safe_open
        with safe_open(path, framework="pt", device="cpu") as handle:
            meta = handle.metadata() or {}
            if meta.get("format") != "gampo.qwen4.loop.v1" or meta.get("base_sha256") != base_sha256:
                raise ValueError("incompatible overlay format or base digest")
            state = {name: handle.get_tensor(name) for name in handle.keys()}
        dtype = state["down"].dtype
        overlay = cls(base_sha256, first=int(meta["first"]), last=int(meta["last"]), rank=int(meta["rank"]),
                      dtype=dtype, device="meta")
        if any(v.dtype != dtype or not v.isfinite().all() for v in state.values()):
            raise ValueError("invalid overlay dtype or values")
        overlay.load_state_dict(state, strict=True, assign=True)
        return overlay.to(device)
