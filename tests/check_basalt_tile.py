"""Compare layer 0, expert 0 of the published Qwen4 NVFP4 pack to Basalt's own C decoder."""
import argparse
import ctypes
import hashlib
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels._ext import ops
from strata_kernels.basalt_loader import BasaltExperts


# Independent coordinates for the pack identified in docs/PHASE-1.md.
# Section entry "experts", v6 layer 0 offset 0, expert 0, type 40.
FIRST_BLOB = 834_666_496
PROJECTION_BYTES = 589_824
TRAILER = bytes.fromhex("49926439499264396218a63900000000")


def build_reference(source, directory, symbol="dequantize_row_nvfp4"):
    library = Path(directory) / "basalt_reference.so"
    subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-I", str(source / "include"),
                    str(source / "src/kernels/cpu/ggml/ggml_quants.c"), "-lm", "-o", str(library)], check=True)
    decode = getattr(ctypes.CDLL(str(library)), symbol)
    decode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    decode.restype = None
    return decode


def reference_bits(decode, packed, scale):
    out = np.empty((*packed.shape[:-1], 64), dtype=np.float32)
    decode(packed.ctypes.data, out.ctypes.data, out.size)
    out *= np.float32(scale)
    # Independent IEEE round-to-nearest, ties-to-even. These pack weights are finite.
    bits = out.view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def check_projection(pack, file, decode, slot, role, device, whole):
    projection = pack.projection(0, 0, role)
    start = FIRST_BLOB + slot * PROJECTION_BYTES
    cols = 512 if role == "down" else 2048
    rows = 2048 if role == "down" else 512
    scale = struct.unpack_from("<f", TRAILER, 4 * slot)[0]
    if (projection.offset, projection.blocks.shape, projection.scale) != (start, (rows, cols // 64, 36), scale):
        raise AssertionError(f"{role} mapping or scale disagrees with the deployed pack layout")

    # Read the oracle bytes independently of the mmap reader and its stride calculation.
    file.seek(start)
    raw = np.frombuffer(file.read(PROJECTION_BYTES), dtype=np.uint8).reshape(rows, cols // 64, 36)
    selections = [("tile", np.s_[:16, :1])]
    if whole:
        selections.append(("projection", np.s_[:, :]))
    for label, selection in selections:
        reference = reference_bits(decode, np.ascontiguousarray(raw[selection]), scale)
        blocks = torch.from_numpy(projection.blocks[selection].copy())
        for target in ("cpu", device):
            output = ops().basalt_nvfp4_decode(blocks.to(target), projection.scale)
            if output.dtype != torch.bfloat16 or tuple(output.shape) != reference.shape:
                raise AssertionError(f"{role} returned {output.shape}, {output.dtype}")
            actual = output.cpu().view(torch.int16).numpy().view(np.uint16)
            mismatch = np.count_nonzero(actual != reference)
            if mismatch:
                raise AssertionError(f"{role} {label} {target}: {mismatch}/{actual.size} BF16 mismatches")
        digest = hashlib.sha256(reference.tobytes()).hexdigest()
        print(f"{role} {label}: {reference.size} BF16 values, CPU/CUDA mismatches 0/0, sha256 {digest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--basalt-source", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--whole-expert", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (12, 0):
        raise ValueError("this parity gate requires an sm_120 CUDA device")
    print(torch.cuda.get_device_name(device), torch.__version__)
    with tempfile.TemporaryDirectory() as tmp, BasaltExperts.open(args.pack) as pack, args.pack.open("rb") as file:
        decode = build_reference(args.basalt_source, tmp)
        file.seek(FIRST_BLOB + 3 * PROJECTION_BYTES)
        if file.read(16) != TRAILER:
            raise ValueError("unexpected layer 0 expert 0 trailer in the supplied pack")
        torch.cuda.reset_peak_memory_stats(device)
        for slot, role in enumerate(("gate", "up", "down")):
            check_projection(pack, file, decode, slot, role, device, args.whole_expert)
        print(f"Peak PyTorch memory: {torch.cuda.max_memory_allocated(device)} allocated bytes, "
              f"{torch.cuda.max_memory_reserved(device)} reserved bytes")


if __name__ == "__main__":
    main()
