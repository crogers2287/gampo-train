"""Read-only views of the routed NVFP4 experts in a qwen4exp Basalt v2 pack."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
import mmap
import re
import struct

import numpy as np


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
        sections = _sections(data)
        self._start, length = sections["experts"]
        pos, size = sections["meta"]
        kv = json.loads(data[pos:pos + size])["gguf_kv"]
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
