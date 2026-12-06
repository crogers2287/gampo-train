"""Read-only views of the routed NVFP4 experts in a qwen4exp Basalt v2 pack."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import mmap
import re
import struct

import numpy as np

from .basalt_dense import DenseIndex


_HEADER = struct.Struct("<8sIIQ40x")
_ENTRY = struct.Struct("<64sQQ32x16x")
_HEADER_BYTES = 65536
_ALIGNMENT = 2 << 20
_ROLES = ("gate", "up", "down")


def _sections(data):
    if len(data) < _HEADER_BYTES:
        raise ValueError("truncated Basalt header")
    magic, version, count, size = _HEADER.unpack_from(data)
    if magic != b"BASALTMF" or version != 2 or size != len(data):
        raise ValueError("invalid Basalt v2 header or file size")
    if not 0 < count <= (_HEADER_BYTES - _HEADER.size) // _ENTRY.size:
        raise ValueError("invalid Basalt section count")
    sections = {}
    for index in range(count):
        raw, offset, length = _ENTRY.unpack_from(data, _HEADER.size + index * _ENTRY.size)
        name = raw.rstrip(b"\0").decode("ascii")
        if not name or "\0" in name or name in sections:
            raise ValueError(f"invalid or duplicate Basalt section name {name!r}")
        if offset < _HEADER_BYTES or offset % _ALIGNMENT or offset + length > size:
            raise ValueError(f"invalid file range for {name}")
        sections[name] = (offset, length)
    end = _HEADER_BYTES
    for offset, length in sorted(sections.values()):
        if offset < end:
            raise ValueError("overlapping Basalt sections")
        end = offset + length
    return sections


@dataclass(frozen=True)
class ExpertProjection:
    offset: int
    scale: float
    blocks: np.ndarray  # read-only uint8 [rows, columns / 64, 36]


class BasaltExperts:
    @classmethod
    @contextmanager
    def open(cls, path):
        """Views are read-only and keep their mapping alive for their own lifetime."""
        with open(path, "rb") as file:
            data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                pack = cls(data)
                pack.file = file
                try:
                    yield pack
                finally:
                    pack._data = None
            finally:
                try:
                    data.close()
                except BufferError:
                    # An exported NumPy view owns the remaining reference, including on error paths.
                    pass

    def __init__(self, data):
        self._data = data
        self._sha256 = None
        sections = _sections(data)
        self._start, length = sections["experts"]
        pos, size = sections["meta"]
        meta = json.loads(data[pos:pos + size])
        self._dense = DenseIndex(data, sections, meta)
        self._gguf = sections.get("gguf")
        self._tensors = meta.get("tensors", {})
        self.metadata = kv = meta["gguf_kv"]
        if kv["general.architecture"] != "qwen4exp":
            raise ValueError("expected qwen4exp pack")
        layers, self.experts, self.hidden, self.intermediate = (
            kv["qwen4exp." + key] for key in
            ("block_count", "expert_count", "embedding_length", "expert_feed_forward_length")
        )
        if not all(type(n) is int and n > 0 for n in (layers, self.experts, self.hidden, self.intermediate)):
            raise ValueError("invalid expert geometry")
        if self.hidden % 64 or self.intermediate % 64:
            raise ValueError("expected whole NVFP4 blocks along each projection row")
        self._projection_bytes = self.hidden * self.intermediate // 64 * 36
        self._blob_bytes = self._projection_bytes * 3 + 16
        pos, size = sections["experts.layout"]
        lines = data[pos:pos + size].decode("ascii").splitlines()
        if not lines or not lines[0].startswith("# experts v6:"):
            raise ValueError("expected expert layout v6")
        totals = re.search(r"\(n_expert (\d+), total (\d+)\)", lines[0])
        if not totals or tuple(map(int, totals.groups())) != (self.experts, length):
            raise ValueError("expert layout totals disagree with pack")
        self._layers = {}
        for line in lines[1:]:
            layer, gu, down, offset, stride = map(int, line.split())
            if (gu, down) != (40, 40) or stride != self._blob_bytes:
                raise ValueError(f"expected block NVFP4 with scale trailer at layer {layer}")
            if layer in self._layers or not 0 <= layer < layers or offset < 0 or offset + stride * self.experts > length:
                raise ValueError(f"invalid layer entry {layer}")
            self._layers[layer] = offset
        if len(self._layers) != layers:
            raise ValueError("incomplete expert layout")
        span = self._blob_bytes * self.experts
        offsets = sorted(self._layers.values())
        if any(left + span > right for left, right in zip(offsets, offsets[1:])):
            raise ValueError("overlapping expert layers")

    def sha256(self):
        """Compute the immutable checkpoint identity once for this mapping."""
        if self._data is None:
            raise ValueError("pack is closed")
        if self._sha256 is None:
            self._sha256 = hashlib.sha256(self._data).hexdigest()
        return self._sha256

    def weight(self, name):
        """Choose the same stored copy as the runtime for a frozen dense tensor."""
        if self._data is None:
            raise ValueError("pack is closed")
        return self._dense.view(self._data, name)

    def q8_blocks(self, name):
        """Borrow a read-only [rows, columns/32, 34] view of a dense Q8_0 matrix."""
        if self._data is None:
            raise ValueError("pack is closed")
        entry = self._tensors[name]
        if self._gguf is None or (entry["type"], entry["type_id"]) != ("Q8_0", 8):
            raise ValueError(f"expected a GGUF Q8_0 tensor for {name}")
        cols, rows = entry["shape"]
        offset = entry["offset"]
        size = rows * (cols // 32) * 34
        base, length = self._gguf
        if (min(cols, rows) < 1 or cols % 32 or offset < 0 or
                size != entry["bytes"] or offset + size > length):
            raise ValueError(f"invalid Q8_0 range for {name}")
        return np.frombuffer(self._data, np.uint8, size, base + offset).reshape(rows, cols // 32, 34)

    def projection(self, layer, expert, role):
        if self._data is None:
            raise ValueError("pack is closed")
        if layer not in self._layers or not 0 <= expert < self.experts:
            raise IndexError("expert or layer outside pack")
        slot = _ROLES.index(role)
        blob = self._start + self._layers[layer] + expert * self._blob_bytes
        scales = struct.unpack_from("<4f", self._data, blob + self._blob_bytes - 16)
        if scales[3] != 0 or not all(math.isfinite(s) and s > 0 for s in scales[:3]):
            raise ValueError("invalid NVFP4 projection scale trailer")
        offset = blob + slot * self._projection_bytes
        rows, cols = (self.hidden, self.intermediate) if role == "down" else (self.intermediate, self.hidden)
        blocks = np.frombuffer(self._data, np.uint8, self._projection_bytes, offset)
        return ExpertProjection(offset, scales[slot], blocks.reshape(rows, cols // 64, 36))


def decode_q8_rows(blocks):
    """Decode only the supplied rows from a GGUF Q8_0 block view to FP32."""
    scales = blocks[..., :2].view("<f2").astype(np.float32)
    return (blocks[..., 2:].view(np.int8) * scales).reshape(len(blocks), blocks.shape[1] * 32)


def load_q8_head(pack, device, rows_per_copy=512):
    """Stage the frozen BF16 head once, decoding bounded host row slices."""
    import torch
    if rows_per_copy <= 0:
        raise ValueError("expected a positive number of rows per copy")
    blocks = pack.q8_blocks("output.weight")
    head = torch.empty((len(blocks), blocks.shape[1] * 32), dtype=torch.bfloat16, device=device)
    for start in range(0, len(blocks), rows_per_copy):
        rows = blocks[start:start + rows_per_copy]
        head[start:start + len(rows)].copy_(torch.from_numpy(decode_q8_rows(rows)).to(torch.bfloat16))
    return head

def load_basalt_head(pack, device, rows_per_copy=512):
    """Read the runtime's selected output head and stage only bounded row ranges."""
    import torch
    if rows_per_copy <= 0:
        raise ValueError("expected a positive number of rows per copy")
    view = pack.weight("output.weight")
    if view.storage == "Q8_0":
        return load_q8_head(pack, device, rows_per_copy)
    rows, cols = view.data.shape
    head = torch.empty((rows, cols), dtype=torch.bfloat16, device=device)
    for start in range(0, rows, rows_per_copy):
        sl = slice(start, min(rows, start + rows_per_copy))
        head[sl].copy_(view.decode(sl, dtype=torch.bfloat16))
    return head


def gather_ple(pack, row_ids, device, *, dtype=None):
    """Stage 16 host-indexed Engram rows per token without uploading the table."""
    import torch
    dtype = torch.bfloat16 if dtype is None else dtype
    ids = np.asarray(row_ids)
    if ids.ndim != 2 or ids.shape[1] != 16 or ids.dtype.kind not in "iu":
        raise ValueError("expected integer PLE row indices [tokens, 16] on the host")
    view = pack.weight("per_layer_token_embd.weight")
    if ids.size and (ids.min() < 0 or ids.max() >= len(view.data)):
        raise IndexError("PLE row index outside the table")
    if not ids.size:
        return torch.empty((0,16,128), device=device, dtype=dtype)
    rows = view.decode(ids, dtype=dtype)
    if torch.device(device).type == "cuda":
        return rows.pin_memory().to(device, non_blocking=True)
    return rows.to(device)
