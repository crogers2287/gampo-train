"""Verify rows in the pinned official one-copy pack against independent file reads."""
import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels.basalt_loader import BasaltExperts, gather_ple, load_basalt_head
from check_basalt_tile import build_reference
from check_qwen4_loss import run as check_loss


def read(file, offset, count, dtype):
    file.seek(offset)
    return np.frombuffer(file.read(count * np.dtype(dtype).itemsize), dtype=dtype).copy()


def check(pack, file, source):
    # Absolute offsets derived independently from the official v2 directory and
    # tensor records of HF 6c7102b3. They intentionally do not call the reader.
    cases = [
        ("blk.17.attn_gate.weight", 31534874624, 31534874624 + 8388608, 4096, 2048, False),
        ("blk.0.hc_attn_down.weight", 34017902592, 34017902592 + 2097152, 256, 8192, True),
        ("output.weight", 33508294656, 33508294656 + 248320*2048, 248320, 2048, False),
    ]
    for name, at, sc, rows, cols, fp8 in cases:
        w = pack.weight(name)
        assert w.data.shape == (rows, cols) and not w.data.flags.writeable
        for r in [0, 1, rows//2, rows-1]:
            bits = read(file, at+r*cols, cols, "u1")
            if fp8:
                codes = torch.from_numpy(bits).view(torch.float8_e4m3fn).cuda().float()
                scale = torch.from_numpy(read(file, sc+2*r, 1, "<u2")).view(torch.bfloat16).float().item()
            else:
                codes = torch.from_numpy(bits.view("i1")).cuda().float()
                scale = float(read(file, sc+4*r, 1, "<f4")[0])
            ref = codes * scale
            assert torch.equal(w.decode(r, device="cuda").view(torch.int32), ref.view(torch.int32))
        print(name, "4 bit-exact rows")
    ids = np.linspace(0, 160003583, 32, dtype=np.int64).reshape(2, 16)
    ple = gather_ple(pack, ids, "cuda")
    assert not ple.requires_grad
    with tempfile.TemporaryDirectory() as tmp:
        decoder = build_reference(source, tmp, "dequantize_row_iq4_nl")
        for r, actual in zip(ids.flat, ple.flatten(0,1).cpu()):
            codes = read(file, 18278776832 + 540344320 + int(r)*72, 72, "u1")
            out = np.empty(128, dtype=np.float32)
            decoder(codes.ctypes.data, out.ctypes.data, 128)
            assert torch.equal(actual.view(torch.int16), torch.from_numpy(out).bfloat16().view(torch.int16))
    print("IQ4_NL Engram 32 bit-exact rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--basalt-source", required=True, type=Path)
    args = parser.parse_args()
    with BasaltExperts.open(args.pack) as pack, args.pack.open("rb") as file:
        check(pack, file, args.basalt_source)
        head = load_basalt_head(pack, "cuda")
    check_loss(head)
