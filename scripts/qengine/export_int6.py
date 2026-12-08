"""Pack routed experts using calibrated Qwen4 inputs and verify the serialized bit planes."""

import argparse
import ctypes
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from calibrate import PREFIX, Source
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def pack(weight, upper, kernel):
    experts, rows, cols = weight.shape
    if weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        raise ValueError("expected contiguous BF16 experts")
    if upper.shape != (cols // 128, 128, 128) or upper.dtype != torch.float32:
        raise ValueError("invalid calibration matrix")
    upper = upper.contiguous()
    if not upper.isfinite().all() or not (upper.diagonal(dim1=1, dim2=2) > 0).all():
        raise ValueError("invalid calibration factor")
    planes = [
        torch.empty((experts, rows, cols // factor), dtype=dtype)
        for factor, dtype in ((8, torch.int32), (16, torch.int32), (128, torch.float16))
    ]
    args = [
        weight.data_ptr(),
        upper.data_ptr(),
        experts * rows,
        cols,
        *(x.data_ptr() for x in planes),
    ]
    if kernel(*args):
        raise ValueError("nonfinite weights or unrepresentable FP16 scale")
    return planes


def verify(source, prefix, path, factors):
    # Independent NumPy reconstruction, including greedy error compensation.
    # Check first, interior and last positions in both real matrices at each layer.
    max_error = 0.0
    with safe_open(path, framework="pt", device="cpu") as data:
        for name, upper in factors.items():
            weight = source.tensor(prefix + name)
            for expert, row in ((0, 0), (113, 73), (255, weight.shape[1] - 1)):
                values = weight[expert, row].float().numpy().reshape(-1, 128)
                lo, hi, scales = (
                    data.get_slice(prefix + name + "." + suffix)[expert, row, :].numpy()
                    for suffix in ("weight_packed", "weight_hi", "weight_scale")
                )
                lower = (
                    lo.astype(np.uint32)[:, None] >> (4 * np.arange(8, dtype=np.uint32))
                ) & 15
                higher = (
                    hi.astype(np.uint32)[:, None]
                    >> (2 * np.arange(16, dtype=np.uint32))
                ) & 3
                levels = (lower.flatten() | (higher.flatten() << 4)).astype(
                    np.int16
                ).reshape(-1, 128) - 32
                np.testing.assert_array_equal(
                    scales, (np.abs(values).max(1) / 31).astype("f2")
                )
                v = values.copy()
                u = upper.numpy()
                for j in range(128):
                    scale = scales.astype("f4")
                    q = np.clip(
                        np.rint(v[:, j] / np.where(scale > 0, scale, 1)), -32, 31
                    )
                    np.testing.assert_array_equal(levels[:, j], q)
                    error = (v[:, j] - q * scale) / u[:, j, j]
                    v[:, j + 1 :] -= error[:, None] * u[:, j, j + 1 :]
                relative = np.linalg.norm(
                    levels * scales.astype("f4")[:, None] - values
                ) / max(np.linalg.norm(values), 1e-20)
                if not np.isfinite(relative) or relative > 0.12:
                    raise ValueError(f"excessive calibration distortion {relative}")
                max_error = max(max_error, float(relative))
    return max_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "calibration", "output", "library"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layers", type=int, default=40)
    args = parser.parse_args()
    source = Source(args.source)
    args.output.mkdir(parents=True, exist_ok=True)
    calibration = json.loads((args.calibration / "calibration.json").read_text())
    if (args.source / "GAMPO_SOURCE_REVISION").read_text().strip() != calibration[
        "source"
    ]:
        raise ValueError("weights and calibration revisions differ")
    kernel = ctypes.CDLL(str(args.library.resolve())).pack_int6
    kernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int] + [
        ctypes.c_void_p
    ] * 3
    kernel.restype = ctypes.c_int
    for i in range(args.layers):
        start = time.monotonic()
        factors_path = args.calibration / f"calibration-{i:02}.safetensors"
        while not factors_path.exists():
            time.sleep(3)
        factors = load_file(factors_path)
        factors = {name: factors[name] for name in ("gate_up_proj", "down_proj")}
        out = args.output / f"experts-{i:02}.safetensors"
        prefix = PREFIX + f"layers.{i}.mlp.experts."
        if out.exists():
            with safe_open(out, framework="pt") as f:
                meta = f.metadata()
            if meta != calibration_id(calibration):
                raise ValueError(f"{out} belongs to different calibration")
            verify(source, prefix, out, factors)
            continue
        planes = {}
        for name, upper in factors.items():
            tensors = pack(source.tensor(prefix + name), upper, kernel)
            for suffix, tensor in zip(
                ("weight_packed", "weight_hi", "weight_scale"), tensors
            ):
                planes[prefix + name + "." + suffix] = tensor
        temporary = out.with_suffix(".partial")
        save_file(planes, temporary, metadata=calibration_id(calibration))
        relative = verify(source, prefix, temporary, factors)
        os.replace(temporary, out)
        print(
            f"verified layer {i}, sampled max relative L2 {relative:.5f}, {time.monotonic() - start:.1f}s",
            flush=True,
        )


def calibration_id(calibration):
    return {k: calibration[k] for k in ("source", "token_sha256", "program_sha256")}


if __name__ == "__main__":
    main()
