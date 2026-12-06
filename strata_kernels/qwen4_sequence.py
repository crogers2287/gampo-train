"""Packed Qwen4 sequence mixers over frozen weights in the Basalt v2 layout."""
import itertools

import torch
from torch import nn
from torch.nn import functional as F


def _weight(pack, layer, name, device, dtype=torch.bfloat16):
    return pack.weight(f"blk.{layer}.{name}").decode(device=device, dtype=dtype)


def _documents(x, lengths):
    if any(n <= 0 for n in lengths) or sum(lengths) != len(x):
        raise ValueError("document lengths must be positive and cover the input")
    return x.split(lengths)


class GatedResidual(nn.Module):
    def __init__(self, pack, layer, site, device):
        super().__init__()
        for key in ("down", "up", "inject", "norm"):
            self.register_buffer(key, _weight(pack, layer, f"hc_{site}_{key}.weight", device,
                                              torch.float32 if key == "norm" else torch.bfloat16))

    def forward(self, streams):
        # The converter already folded +1 into the four per-stream RMS weights.
        x = streams.float() if streams.dtype != torch.float64 else streams
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        norm = (x.flatten(-2) * self.norm).to(streams.dtype)
        gate = torch.sigmoid(F.linear(F.silu(F.linear(norm, self.down) / 4), self.up))
        mixed = (norm * gate).unflatten(-1, (4, -1)).mean(-2)
        inject = 2 * torch.sigmoid(F.linear(norm, self.inject) / 4)
        return mixed, inject


class PackedGDN(nn.Module):
    def __init__(self, pack, layer, device):
        super().__init__()
        for attr, name in (("qkv", "attn_qkv.weight"), ("z", "attn_gate.weight"),
                           ("out", "ssm_out.weight"), ("b", "ssm_beta.weight"),
                           ("a", "ssm_alpha.weight"), ("conv", "ssm_conv1d.weight"),
                           ("decay", "ssm_a"), ("bias", "ssm_dt.bias"), ("norm", "ssm_norm.weight")):
            dtype = torch.float32 if attr in ("decay", "bias", "norm") else torch.bfloat16
            self.register_buffer(attr, _weight(pack, layer, name, device, dtype))

    def project(self, x, lengths):
        values = F.linear(x, self.qkv)
        # Convolution history is document-local, as is the recurrent state.
        windows = []
        for doc in _documents(values, lengths):
            v = F.conv1d(F.pad(doc.T[None], (self.conv.size(-1)-1, 0)), self.conv[:, None],
                         groups=self.conv.size(0))
            windows.append(F.silu(v[0].T))
        q, k, v = torch.cat(windows).split((2048, 2048, 4096), dim=-1)
        # Basalt numbers value heads in two runs of sixteen; v-head j uses k-head j % 16.
        q = q.reshape(1,-1,16,128).repeat(1,1,2,1)
        k = k.reshape(1,-1,16,128).repeat(1,1,2,1)
        beta = F.linear(x, self.b).float().sigmoid()
        g = self.decay * F.softplus(F.linear(x, self.a).float() + self.bias)
        return q, k, v.reshape(1,-1,32,128), g[None], beta[None]

    def finish(self, x, core):
        z = F.linear(x, self.z).float().sigmoid()
        h = core.reshape(-1,32,128).float()
        normed = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6)
        return F.linear(((normed * self.norm).flatten(1) * z).to(x.dtype), self.out)

    def forward(self, x, lengths):
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        q, k, v, g, beta = self.project(x, lengths)
        cu_cpu = torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32)
        core, _ = chunk_gated_delta_rule(q, k, v, g=g, beta=beta, cu_seqlens=cu_cpu.to(x.device),
                                         cu_seqlens_cpu=cu_cpu, use_qk_l2norm_in_kernel=True)
        return self.finish(x, core)


class PackedQSA(nn.Module):
    """Use the Qwen4 4-token block indexer and restart positions and visibility per document."""
    def __init__(self, pack, layer, device):
        super().__init__()
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextAttention, Qwen4ExpTextRotaryEmbedding

        config = Qwen4ExpTextConfig(hidden_size=2048, num_attention_heads=16, num_key_value_heads=2,
                                     head_dim=256, indexer_n_heads=4, indexer_kv_heads=1,
                                     indexer_head_dim=128, indexer_budget=2048, indexer_compress_ratio=4,
                                     rope_parameters={"rope_type":"default","rope_theta":1e7,
                                                      "partial_rotary_factor":0.25,"mrope_section":[11,11,10]})
        config._attn_implementation = "sdpa"
        with torch.device("meta"):
            self.attn = Qwen4ExpTextAttention(config, layer)
        self.rope = Qwen4ExpTextRotaryEmbedding(config).to(device)
        mapping = {"q_proj.weight":"attn_q.weight", "k_proj.weight":"attn_k.weight",
                   "v_proj.weight":"attn_v.weight", "o_proj.weight":"attn_output.weight",
                   "q_norm.weight":"attn_q_norm.weight", "k_norm.weight":"attn_k_norm.weight",
                   "indexer.q_layernorm.weight":"indexer.q_norm.weight",
                   "indexer.k_layernorm.weight":"indexer.k_norm.weight"}
        state = {}
        for name, src in mapping.items():
            if "norm" in name:
                state[name] = _weight(pack, layer, src, device, torch.float32) - 1
            else:
                state[name] = _weight(pack, layer, src, device)
        state["indexer.index_qk_proj.weight"] = torch.cat([_weight(pack, layer, f"indexer.{p}_proj.weight", device)
                                                           for p in ("q","k")])
        self.attn.load_state_dict(state, assign=True)
        self.attn.requires_grad_(False)

    def forward(self, x, lengths):
        outputs = []
        for doc in _documents(x, lengths):
            n = len(doc)
            pos = torch.arange(n, device=x.device).expand(3, 1, n)
            mask = torch.ones(n,n,dtype=torch.bool,device=x.device).tril()[None,None]
            y, _ = self.attn(doc[None], self.rope(doc[None], pos), mask)
            outputs.append(y[0])
        return torch.cat(outputs)


def refine_streams(previous, candidate, down, up, step_embedding, exit_gate):
    """The differentiable middle-block exit used for an extra pass over four streams."""
    features = F.linear(previous.to(down.dtype), down) + step_embedding
    adapter = F.linear(F.silu(features), up)
    return previous + (exit_gate.tanh() * (candidate - previous + adapter)).to(previous.dtype)
