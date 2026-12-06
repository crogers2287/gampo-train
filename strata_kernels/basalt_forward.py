"""Run a headless Basalt verifier on one packed document and one middle-slice visit."""

import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch


class NativeState(torch.autograd.Function):
    """Preserve every native FP32 bit and pass the adjoint through the BF16 replay."""

    @staticmethod
    def forward(ctx, native, replay):
        return native

    @staticmethod
    def backward(ctx, upstream):
        return None, upstream


def native_sweep(pack, engine, expert_profile, profile, ids, *, injection=None, at=None, record_replay=False):
    if at not in (None, 12, 28) or (injection is None) != (at is None):
        raise ValueError("expected a base sweep or a residual at layer 12 or 28")
    if profile not in ("dual_5060ti_16gb", "5060ti_16gb_plus_5070_12gb"):
        raise ValueError("unsupported Basalt layer placement")
    if not engine.is_file() or not expert_profile.is_file():
        raise FileNotFoundError("configure GAMPO_BASALT_ENGINE and GAMPO_EXPERT_PROFILE")
    # Preserve the same open inode as the trainer mapping across model symlink changes.
    fd = pack.file.fileno()
    with TemporaryDirectory(prefix="gampo-basalt-") as name:
        tmp = Path(name)
        base = tmp / "base.basalt"
        base.symlink_to(f"/proc/self/fd/{fd}")
        np.asarray(ids, dtype="<i4").tofile(tmp / "tokens.i32")
        if injection is not None:
            if tuple(injection.shape) != (len(ids), 4, 2048):
                raise ValueError("invalid middle residual dimensions")
            injection.detach().float().cpu().contiguous().numpy().tofile(
                tmp / ("middle.f32" if at == 12 else "coda.f32")
            )
        env = os.environ.copy()
        env.update(GAMPO_TRAIN_IO=name, GAMPO_GROUPED_NVFP4="1")
        env.pop("GAMPO_REPLAY_TAPE", None)
        if record_replay:
            env["GAMPO_REPLAY_TAPE"] = "1"
        env.pop("GAMPO_MIDDLE_ON_GPU1", None)
        if profile == "5060ti_16gb_plus_5070_12gb":
            env["GAMPO_MIDDLE_ON_GPU1"] = "1"
        cmd = [str(engine), "--serve", "--model", str(base), "--gpu", "0,1",
               "--gpu-mode", "split", "--diag-gpu-cut", "20", "--prompt-cache", "0",
               "--max-context", str(max(256, len(ids) + 8)), "--expert-profile", str(expert_profile)]
        # Basalt and the replay share both devices. Release unused PyTorch cache
        # blocks before the native engine budgets its expert slots.
        torch.cuda.empty_cache()
        with (tmp / "engine.log").open("w+b") as log:
            completed = subprocess.run(cmd, env=env, pass_fds=(fd,), stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT)
            if completed.returncode or not (tmp / "states.f32").exists():
                log.seek(max(0, log.tell() - 3500))
                raise RuntimeError(f"Basalt hidden-state run failed ({completed.returncode})\n"
                                   + log.read().decode(errors="replace"))
        if record_replay:
            layers = {12: 16, 28: 12}[at]
            width = 10 * 2048 + 16
            # Linux keeps the mapped inode alive after TemporaryDirectory unlinks it.
            # Only the layer currently being replayed is copied to the GPU.
            tape = np.memmap(tmp / "replay.f32", mode="c", dtype="<f4",
                             shape=(len(ids), layers * width + 8192))
            block_rows = torch.from_numpy(tape[:, :-8192].reshape(len(ids), layers, width))
            final = torch.from_numpy(tape[:, -8192:].reshape(len(ids), 4, 2048))
        rows = np.fromfile(tmp / "states.f32", "<f4").reshape(len(ids), 10240)
        if not np.isfinite(rows).all():
            raise FloatingPointError("nonfinite native residual")
    values = torch.from_numpy(rows)
    result = values[:, :8192].reshape(-1, 4, 2048), values[:, 8192:]
    return (*result, (block_rows, final)) if record_replay else result
