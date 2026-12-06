"""Matrix indexes for the original and one-copy Qwen4 Basalt v2 layouts."""
from dataclasses import dataclass
import math
import struct

import numpy as np
import torch


@dataclass(frozen=True)
class WeightView:
    """Mapped bytes and row scales. Row selections are decoded before device transfer."""
    storage: str
    data: np.ndarray
    scales: np.ndarray | None = None

    def decode(self, rows=slice(None), *, device="cpu", dtype=torch.float32):
        raw = torch.from_numpy(np.array(self.data[rows], copy=True))
        if self.storage in ("dense_i8", "head_i8", "hc_fp8", "hc8"):
            scale = torch.from_numpy(np.array(self.scales[rows], copy=True))
            if self.storage == "hc_fp8":
                scale = scale.view(torch.bfloat16)
            if self.storage == "hc8":
                scale = scale[..., :raw.shape[-1] // 32, None]
                out = (raw.unflatten(-1, (-1, 32)).float() * scale).flatten(-2)
            else:
                from ._ext import ops
                matrix = raw.reshape(-1, self.data.shape[-1]).view(torch.uint8)
                out = ops().basalt_rows(matrix, scale.float().reshape(-1), self.storage == "hc_fp8").reshape(raw.shape)
        elif self.storage in ("BF16", "F32", "F16", "F32_TO_BF16", "F32_TO_F16"):
            if self.storage == "BF16":
                raw = raw.view(torch.bfloat16)
            elif self.storage == "F32_TO_BF16":
                # Dense kind 1 stores exactly representable BF16 values in F32 words.
                raw = raw.to(torch.bfloat16)
            elif self.storage == "F32_TO_F16":
                raw = raw.half()
            out = raw
        else:
            from .gguf_loader import _import_gguf
            gguf = _import_gguf()
            out = torch.from_numpy(gguf.quants.dequantize(raw.numpy(), gguf.GGMLQuantizationType[self.storage]))
        return out.to(device=device, dtype=dtype)


class DenseIndex:
    def __init__(self, data, sections, meta):
        self.sections = sections
        self.gguf = meta.get("tensors", {})
        self.scaled = {}
        for fmt in ("dense_i8", "hc_fp8", "head_i8"):
            if fmt not in sections and fmt not in meta:
                continue
            record = meta[fmt]
            size = sections[fmt][1]
            scale_format = "bf16" if fmt == "hc_fp8" else "fp32"
            if record["section"] != fmt or record["bytes"] != size or record["scale"] != scale_format:
                raise ValueError(f"invalid {fmt} section descriptor")
            tensors = {"output.weight": record} if fmt == "head_i8" else record["tensors"]
            ranges = []
            for name, entry in tensors.items():
                if fmt == "hc_fp8":
                    r, c, codes, scales = (entry[k] for k in ("rows", "cols", "codes", "scales"))
                else:
                    r, c = entry["out"], entry["in"]
                    codes = 0 if fmt == "head_i8" else entry["offset"]
                    scales = entry["scales_offset"]
                stride = 2 if fmt == "hc_fp8" else 4
                if (min(r, c) <= 0 or codes < 0 or scales < codes + r*c or
                        scales % stride or scales + r*stride > size or name in self.scaled):
                    raise ValueError(f"invalid {fmt} row descriptor for {name}")
                self.scaled[name] = (fmt, r, c, codes, scales)
                ranges.append((codes, scales + r*stride))
            ranges.sort()
            if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
                raise ValueError(f"overlapping {fmt} matrices")
        if "hc8" in sections:
            start, size = sections["hc8"]
            fmt = struct.Struct("<128sIIIIQQ")
            magic, version, n = struct.unpack_from("<8sII", data, start)
            first = 16 + n * fmt.size
            if magic != b"BASALTH8" or version != 1 or first > size:
                raise ValueError("invalid hc8 table")
            for i in range(n):
                name, r, c, stride, _, at, length = fmt.unpack_from(data, start + 16 + i*fmt.size)
                name = name.rstrip(b"\0").decode()
                if (min(r,c) <= 0 or c % 32 or stride != ((c//32 + 7) & ~7) or
                        length != r*(c + 2*stride) or at < first or at + length > size or name in self.scaled):
                    raise ValueError(f"invalid hc8 record for {name}")
                self.scaled[name] = ("hc8", r, c, at, at + r*c)
        self.plain = {}
        if "dense.index" in sections:
            at, size = sections["dense.index"]
            lines = data[at:at + size].decode("ascii").splitlines()
            if not lines or lines[0] != "# dense index v3":
                raise ValueError("unsupported dense index")
            for line in lines[2:]:
                name, _, kind, start, size, _, _, c, r, *_ = line.split()
                if kind == "0":
                    continue
                storage, dt = {"1": ("F32_TO_BF16", "<f4"), "2": ("F32", "<f4"),
                               "3": ("F32_TO_F16", "<f4"), "4": ("BF16", "<u2"),
                               "5": ("F16", "<f2")}[kind]
                shape = (int(r), int(c)) if int(r) else (int(c),)
                if (min(shape) <= 0 or int(size) != math.prod(shape)*np.dtype(dt).itemsize or
                        int(start) < 0 or int(start) + int(size) > sections["dense"][1] or name in self.plain):
                    raise ValueError(f"invalid dense index entry {name}")
                self.plain[name] = (storage, shape, dt, int(start))

    def view(self, data, name):
        if name in self.scaled:
            fmt, r, c, offset, scales = self.scaled[name]
            base = self.sections[fmt][0]
            codes = np.ndarray((r,c), "u1" if fmt == "hc_fp8" else "i1", data, base + offset)
            if fmt == "hc8":
                scale = np.ndarray((r, (c//32 + 7) & ~7), "<f2", data, base + scales)
            else:
                scale = np.ndarray((r,), "<u2" if fmt == "hc_fp8" else "<f4", data, base + scales)
            return WeightView(fmt, codes, scale)
        if name in self.plain:
            fmt, shape, dt, offset = self.plain[name]
            return WeightView(fmt, np.ndarray(shape, dt, data, self.sections["dense"][0] + offset))
        entry = self.gguf[name]
        base, length = self.sections["gguf"]
        cols, rows = entry["shape"]
        fmt = entry["type"]
        block, nbytes, typeid = {"Q8_0": (32,34,8), "Q6_K": (256,210,14), "IQ4_NL": (32,18,20)}[fmt]
        stride = cols // block * nbytes
        offset = entry["offset"]
        if (min(rows, cols) <= 0 or entry["type_id"] != typeid or cols % block or offset < 0 or
                rows*stride != entry["bytes"] or offset + rows*stride > length):
            raise ValueError(f"invalid GGUF row range for {name}")
        return WeightView(fmt, np.ndarray((rows,stride), "u1", data, base + offset))
