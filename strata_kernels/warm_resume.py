"""Recover a long supervised warm-up with its exact FP32 overlay and Adam moments."""

import json
import os
from pathlib import Path
import tempfile

import torch
from safetensors.torch import load_file, save_file

from .basalt_pin import file_sha256
from .qwen4_overlay import LoopOverlay


class WarmResume:
    def __init__(self, directory, model, optimizer, recipe):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.manifest = self.dir / "current.json"
        self.overlay = model.overlay
        self.optimizer = optimizer
        self.recipe = recipe

    @torch.no_grad()
    def restore(self, info=None):
        if info is None:
            if not self.manifest.exists():
                return 0, 0, 0
            info = json.loads(self.manifest.read_text())
        if info["recipe"] != self.recipe:
            raise ValueError("warm-up resume recipe mismatch")
        path = self.dir / info["directory"]
        weights = path / "overlay_master.safetensors"
        moments = path / "adam.safetensors"
        if [file_sha256(weights), file_sha256(moments)] != info["sha256"]:
            raise ValueError("warm-up resume checkpoint changed")
        params = LoopOverlay.load(weights, base_sha256=self.overlay.base_sha256)
        buffers = load_file(moments)
        for (name, src), weight, master in zip(
            params.named_parameters(), self.optimizer.params, self.optimizer.master
        ):
            master.copy_(src)
            weight.copy_(master)
            self.optimizer.adam.state[master] = {
                k: buffers[name + "." + k].to(master.device if k != "step" else "cpu")
                for k in ("step", "exp_avg", "exp_avg_sq")
            }
        return info["step"], info["tokens"], info["examples"]

    @torch.no_grad()
    def save(self, step, tokens, examples):
        path = Path(tempfile.mkdtemp(prefix=f"{step:07d}-", dir=self.dir))
        live = self.overlay
        fp32 = LoopOverlay(
            live.base_sha256,
            first=live.first,
            last=live.last,
            rank=live.rank,
            dtype=torch.float32,
            device="meta",
        )
        masters = {
            name: p.detach().cpu()
            for (name, _), p in zip(live.named_parameters(), self.optimizer.master)
        }
        fp32.load_state_dict(masters, assign=True)
        weights = path / "overlay_master.safetensors"
        fp32.save(weights)
        moment_file = path / "adam.safetensors"
        buffers = {
            name + "." + k: v.detach().cpu().contiguous()
            for (name, _), p in zip(live.named_parameters(), self.optimizer.master)
            for k, v in self.optimizer.adam.state[p].items()
        }
        save_file(buffers, moment_file)
        info = dict(
            step=step,
            tokens=tokens,
            examples=examples,
            recipe=self.recipe,
            directory=path.name,
            sha256=[file_sha256(weights), file_sha256(moment_file)],
        )
        with tempfile.NamedTemporaryFile("w", dir=self.dir, delete=False) as f:
            json.dump(info, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, self.manifest)
        return info
