"""Differentiable Qwen4 text stack with bounded per-layer weight staging."""

import os
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .basalt_forward import NativeState, native_sweep
from .basalt_loader import gather_ple, load_basalt_head
from .loss import fused_lm_head_loss
from .moe import fused_moe_forward, pack_basalt_experts
from .qwen4_loop_cuda import refine_native
from .qwen4_sequence import GatedResidual, PackedGDN, PackedQSA


def ngram_rows(pack, ids, lengths):
    """Generate two- and three-gram table indices with the pack's own EOS sentinel."""
    if sum(lengths) != len(ids) or not lengths or min(lengths) <= 0:
        raise ValueError("document lengths must cover the nonempty token stream")
    meta = pack.metadata
    prefix = "qwen4exp.ple."
    eos = meta[prefix + "eos_token_id"]
    mult = np.asarray(meta[prefix + "layer_multipliers"], dtype=np.uint64)
    sizes = np.asarray(meta[prefix + "head_vocab_sizes"], dtype=np.uint64)
    offsets = np.asarray(meta[prefix + "head_offsets"], dtype=np.uint64)
    if mult.shape != (3,) or sizes.shape != (16,) or offsets.shape != (16,) or not sizes.all():
        raise ValueError("incompatible PLE n-gram metadata")
    tokens = np.asarray(ids, dtype=np.uint64)
    prev = np.full_like(tokens, eos)
    older = prev.copy()
    start = 0
    for n in lengths:
        end = start + n
        prev[start + 1 : end] = tokens[start : end - 1]
        if n > 2:
            older[start + 2 : end] = tokens[start : end - 2]
        start = end
    older[prev == eos] = eos
    bigram = (tokens * mult[0]) ^ (prev * mult[1])
    trigram = bigram ^ (older * mult[2])
    return np.concatenate((bigram[:, None] % sizes[:8], trigram[:, None] % sizes[8:]), 1) + offsets


def _stream_norm(x, weights):
    value = x.float()
    return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6) * weights.view(4, -1)


def ple_residual(pack, x, ids, lengths):
    def weight(name):
        return pack.weight("blk.1.ple_" + name + ".weight").decode(device=x.device)

    emb = gather_ple(pack, ngram_rows(pack, ids, lengths), x.device, dtype=torch.float32).flatten(1)
    key = _stream_norm(F.linear(emb, weight("key")).unflatten(-1, (4, 2048)), weight("norm_key"))
    query = _stream_norm(x, weight("norm_query"))
    score = (key * query).sum(-1, keepdim=True) * 2048**-0.5
    gate = (score.sign() * score.abs().clamp_min(1e-6).sqrt()).sigmoid()
    gated = F.linear(emb, weight("value"))[:, None] * gate
    normal = _stream_norm(gated, weight("norm_conv")).flatten(1)
    kernel = weight("conv1d")[:, None]
    conv = []
    for doc in normal.split(lengths):
        padded = F.pad(doc.T[None], (3 * (kernel.shape[-1] - 1), 0))
        conv.append(F.silu(F.conv1d(padded, kernel, dilation=3, groups=kernel.shape[0]))[0].T)
    return (x + gated + torch.cat(conv).view_as(x)).to(x.dtype)


class FrozenBlock(nn.Module):
    def __init__(self, pack, index, device):
        super().__init__()

        def load(name, dtype=torch.bfloat16):
            return pack.weight(f"blk.{index}.{name}.weight").decode(device=device, dtype=dtype)

        self.attn_gate = GatedResidual(pack, index, "attn", device)
        self.ffn_gate = GatedResidual(pack, index, "ffn", device)
        recurrent = pack.metadata["qwen4exp.attention.recurrent_layers"][index]
        self.mixer = (PackedGDN if recurrent else PackedQSA)(pack, index, device)
        self.experts = pack_basalt_experts(pack, index, device)
        self.router = load("ffn_gate_inp", torch.float32)
        self.gate, self.up, self.down, self.shared_gate = (
            load(f"ffn_{name}_shexp") for name in ("gate", "up", "down", "gate_inp")
        )

    def forward(self, streams, lengths, trace=None):
        def match(value, offset, size):
            if trace is None:
                return value
            native = trace[:, offset:offset+size].reshape_as(value).to(value.dtype)
            return NativeState.apply(native, value)
        streams = match(streams, 0, 8192)
        x, inject = self.attn_gate(streams)
        x = match(x, 8192, 2048)
        streams = streams + inject[..., None] * self.mixer(x, lengths)[:, None]
        streams = match(streams, 10240, 8192)
        x, inject = self.ffn_gate(streams)
        x = match(x, 18432, 2048)
        route = None if trace is None else (trace[:, 20480:20488].view(torch.int32).contiguous(),
                                            trace[:, 20488:20496].contiguous())
        shared = F.linear(F.silu(F.linear(x, self.gate)) * F.linear(x, self.up), self.down)
        shared = shared * F.linear(x, self.shared_gate).sigmoid()
        routed = fused_moe_forward(x[None], self.router, None, self.experts, deterministic=True, native_route=route)[0]
        return streams + inject[..., None] * (shared + routed)[:, None]


def placement(profile, config):
    import yaml

    desc = yaml.safe_load(Path(config).read_text())["profiles"][profile]
    layers = {}
    for gpu in desc["gpus"]:
        bounds = gpu["layers"]
        if len(bounds) % 2:
            raise ValueError("expected inclusive layer ranges")
        for first, last in zip(bounds[::2], bounds[1::2]):
            for i in range(first, last + 1):
                if i in layers:
                    raise ValueError("overlapping hardware profile ranges")
                layers[i] = torch.device("cuda", gpu["id"])
    if sorted(layers) != list(range(40)):
        raise ValueError("incomplete hardware profile")
    (head,) = [gpu["id"] for gpu in desc["gpus"] if gpu["holds_loss_head"]]
    return layers, torch.device("cuda", head)


class Qwen4Model(nn.Module):
    """Stream frozen blocks from mmap. Checkpoint replay stages the same weights for backward."""

    def __init__(self, pack, *, profile, overlay=None, config=None, native_engine=None, expert_profile=None,
                 bf16_reference=False):
        super().__init__()
        if pack.metadata["qwen4exp.block_count"] != 40 or pack.hidden != 2048:
            raise ValueError("expected Qwen4-35B-A3B")
        if config is None:
            config = (
                Path(__file__).resolve().parents[1]
                / "basalt_strata_rsi_handoff/configs/hardware_profiles.yaml"
            )
        self.layers, self.head_device = placement(profile, config)
        if overlay is not None and overlay.base_sha256 != pack.sha256():
            raise ValueError("overlay base digest differs from the mapped pack")
        self.profile = profile
        self.bf16_reference = bf16_reference
        self.native_engine = Path(native_engine or os.environ.get("GAMPO_BASALT_ENGINE")
                                  or shutil.which("basalt-strata") or "basalt-strata").resolve()
        self.expert_profile = Path(expert_profile or os.environ.get("GAMPO_EXPERT_PROFILE")
                                   or self.native_engine.parents[1] / "data/profiles/qwen4exp-40x256.prof")
        self.pack = pack
        self.overlay = overlay
        self.head = load_basalt_head(pack, self.head_device)
        self.output_weights = [
            pack.weight(f"output_hc_{key}.weight").decode(device=self.head_device, dtype=dtype)
            for key, dtype in (("norm", torch.float32), ("down", torch.bfloat16), ("up", torch.bfloat16))
        ]

    def _layer(self, index, x, lengths, trace=None):
        dev = self.layers[index]
        x = x.to(dev)

        def apply(streams):
            with torch.cuda.device(dev):
                return FrozenBlock(self.pack, index, dev)(streams, lengths, None if trace is None else trace.to(dev))

        if torch.is_grad_enabled() and x.requires_grad:
            return checkpoint(apply, x, use_reentrant=False, preserve_rng_state=False)
        return apply(x)

    def hidden(self, ids, lengths, passes=1, *, single_pass_adapter=False):
        if single_pass_adapter and (passes != 1 or self.overlay is None):
            raise ValueError("matched control requires a single pass and an overlay")
        if passes not in (1, 2, 3) or (passes > 1 and self.overlay is None):
            raise ValueError("extra passes require a loop overlay")
        ids = np.asarray(ids)
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or not len(ids)
            or ids.min() < 0
            or ids.max() >= 248320
            or not lengths
            or min(lengths) <= 0
            or sum(lengths) != len(ids)
        ):
            raise ValueError("invalid IDs or packed document lengths")
        if not self.bf16_reference:
            if self.overlay and (self.overlay.first, self.overlay.last) != (12, 27):
                raise ValueError("the native Qwen4 loop covers layers 12 through 27")
            documents = np.split(ids, np.cumsum(lengths)[:-1])
            return torch.cat([self._native_document(doc, passes, single_pass_adapter) for doc in documents])
        device = self.layers[0]
        emb = self.pack.weight("token_embd.weight").decode(ids, device=device, dtype=torch.bfloat16)
        streams = emb[:, None].expand(-1, 4, -1)
        first, last = (self.overlay.first, self.overlay.last) if self.overlay else (12, 27)
        for layer in range(first):
            if layer == 1:
                streams = ple_residual(self.pack, streams, ids, lengths)
            streams = self._layer(layer, streams, lengths)
        for step in range(1, passes + 1):
            previous = streams
            for layer in range(first, last + 1):
                streams = self._layer(layer, streams, lengths)
            if step > 1:
                streams = self.overlay(previous.to(streams.device), streams, step)
        if single_pass_adapter:
            streams = self.overlay(streams, streams, 2)
        for layer in range(last + 1, 40):
            streams = self._layer(layer, streams, lengths)
        return self._output_mix(streams)

    def _native_document(self, ids, passes, single_pass_adapter=False):
        def sweep(injection=None, at=None, record=False):
            return native_sweep(self.pack, self.native_engine, self.expert_profile, self.profile,
                                ids, injection=injection, at=at, record_replay=record)

        def visit(input_, start, end):
            record = torch.is_grad_enabled() and input_.requires_grad
            result = sweep(input_, start, record)
            native = result[0 if start == 12 else 1]
            if not record:
                return native
            layers, final = result[2]
            replay = input_.bfloat16()
            for layer in range(start, end):
                replay = self._layer(layer, replay, [len(ids)], layers[:, layer-start])
            replay = NativeState.apply(final.to(replay.device, replay.dtype), replay)
            if start == 28:
                replay = self._output_mix(replay)
            return NativeState.apply(native.to(replay.device), replay.float())

        residual, head = sweep()
        if passes == 1 and not single_pass_adapter:
            return head.to(self.head_device)
        residual = residual.to(self.layers[27])
        for step in range(2, 3 if single_pass_adapter else passes + 1):
            candidate = residual if single_pass_adapter else visit(residual, 12, 28).to(residual.device)
            slot = step - 2
            residual = refine_native(residual, candidate, self.overlay.down[slot], self.overlay.up[slot],
                                     self.overlay.step[slot], self.overlay.exit_gate[slot])
        return visit(residual, 28, 40).to(self.head_device)

    def _output_mix(self, streams):
        norm, down, up = self.output_weights
        z = _stream_norm(streams.to(self.head_device), norm).flatten(1).to(torch.bfloat16)
        gate = F.linear(F.silu(F.linear(z, down) / 4), up).sigmoid()
        return (z * gate).view(-1, 4, 2048).mean(1)

    def forward(self, ids, lengths, labels, *, passes=1, anchor=None, token_logprobs=False, single_pass_adapter=False):
        hidden = self.hidden(ids, lengths, passes, single_pass_adapter=single_pass_adapter)
        return fused_lm_head_loss(
            hidden,
            self.head,
            labels.to(self.head_device),
            anchor=anchor,
            deterministic=True,
            return_token_logprobs=token_logprobs,
            native_head=self.pack.weight("output.weight"),
        )
