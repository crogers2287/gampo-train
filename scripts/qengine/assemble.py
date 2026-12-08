"""Assemble a Qwen4 QEngine candidate using Unbound weights and the stock file schema."""

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

from calibrate import Source
from safetensors.torch import save_file

QENGINE = "3fe0a6b01cb8662591abeae2ae8373c5851ca6fe"


def header(path):
    with path.open("rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        if size > 100_000_000:
            raise ValueError(f"invalid header length in {path}")
        tensors = json.loads(f.read(size))
    tensors.pop("__metadata__", None)
    tail = max(t["data_offsets"][1] for t in tensors.values())
    if size + 8 + tail != path.stat().st_size:
        raise ValueError(f"incorrect data length in {path}")
    return tensors


def schema(path):
    return {k: (v["dtype"], v["shape"]) for k, v in header(path).items()}


def copy_dense(source, stock, out):
    for name in ["base.safetensors"] + [f"layer-{i:02}.safetensors" for i in range(40)]:
        dst = out / name
        weights = {k: source.tensor(k) for k in header(stock / name)}
        if not dst.exists():
            tmp = dst.with_suffix(".partial")
            save_file(weights, tmp)
            os.replace(tmp, dst)
        if schema(dst) != schema(stock / name):
            raise ValueError(f"dense tensor schema mismatch in {name}")
        import torch
        from safetensors import safe_open

        with safe_open(dst, framework="pt") as f:
            for key, value in weights.items():
                if not torch.equal(f.get_tensor(key), value):
                    raise ValueError(f"changed dense tensor {key}")
        print(f"verified BF16 source values in {name}", flush=True)


def mtp(source, qengine, out):
    sys.path.insert(0, str(qengine / "tools"))
    import convert_flash_next as conv

    fam = conv.families.flash_family(str(source.path))
    conv.FAM = fam
    conv.NE, conv.H, conv.I, conv.P = fam.NE, fam.H, fam.I, fam.P
    staging = out / ".mtp-stage"
    staging.mkdir(exist_ok=True)
    for name, builder in [
        ("mtp.safetensors", conv.conv_mtp_bf16),
        ("mtp-int4.safetensors", conv.conv_mtp),
    ]:
        dst = out / name
        if not dst.exists():
            builder((str(source.path), str(staging)))
            os.replace(staging / name, dst)
        print(f"built {name}", flush=True)
    staging.rmdir()


def finalize(src, stock, out):
    index = json.loads((stock / "model.safetensors.index.json").read_text())
    expected = {p.name for p in stock.glob("*.safetensors")}
    if {p.name for p in out.glob("*.safetensors")} != expected:
        raise ValueError("missing or unexpected checkpoint files")
    entries = {}
    for name in sorted(expected):
        if schema(stock / name) != schema(out / name):
            raise ValueError(
                f"incompatible tensor names, dimensions or dtypes in {name}"
            )
        entries[name] = header(out / name)
    stock_map = index["weight_map"]
    union = {key for tensors in entries.values() for key in tensors}
    # The stock JSON was inherited from an earlier INT4 model. Physical tensor
    # headers are authoritative. Keep stock's valid choice for duplicated MTP keys.
    weight_map = {
        key: name
        for key, name in stock_map.items()
        if name in entries and key in entries[name]
    }
    stale_count = len(stock_map) - len(weight_map)
    missing_count = len(union - weight_map.keys())
    for name, tensors in entries.items():
        for key in tensors:
            weight_map.setdefault(key, name)
    index["weight_map"] = weight_map
    if set(index["weight_map"]) != union:
        raise ValueError("index does not match the candidate")
    index["metadata"] = {
        "total_size": sum(
            t["data_offsets"][1] - t["data_offsets"][0]
            for f in entries.values()
            for t in f.values()
        )
    }
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=1))
    config = json.loads((src / "config.json").read_text())
    config["qengine_quant"] = {
        "experts": "block-diagonal GPTQ INT6 g128, low4/high2, signed bias 32 and FP16 scale",
        "dense": "source BF16, QEngine native INT8 at load",
        "ngram_table": "per-row 128 INT8 levels and FP16 scale",
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    for name in (
        "generation_config.json",
        "processor_config.json",
        "preprocessor_config.json",
        "LICENSE",
        "NOTICE",
    ):
        shutil.copyfile(src / name, out / name)
    for name in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(src / "tokenizer-compat" / name, out / name)
    # Frequency-based vocab permutation and optional expert scheduling prior, not model weights.
    for name in ("token_rank.bin", "expert_prior.bin"):
        shutil.copyfile(stock / name, out / name)
    receipt = {
        "source": (src / "GAMPO_SOURCE_REVISION").read_text().strip(),
        "qengine": QENGINE,
        "verified_files": len(entries),
        "stale_stock_index_entries_removed": stale_count,
        "physical_tensors_added_to_index": missing_count,
        "indexed_tensors": len(union),
        "bytes": index["metadata"]["total_size"],
    }
    (out / "conversion.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["dense", "mtp", "verify"])
    for name in ("source", "stock", "out", "qengine"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.source, args.stock, args.out, args.qengine = [
        p.resolve() for p in (args.source, args.stock, args.out, args.qengine)
    ]
    if args.out in {args.stock, args.source}:
        raise ValueError("use a separate output directory")
    if (
        subprocess.check_output(
            ["git", "-C", args.qengine, "rev-parse", "HEAD"], text=True
        ).strip()
        != QENGINE
    ):
        raise ValueError("unexpected QEngine revision")
    source = Source(args.source)
    if args.mode == "dense":
        copy_dense(source, args.stock, args.out)
    elif args.mode == "mtp":
        mtp(source, args.qengine, args.out)
    else:
        finalize(args.source, args.stock, args.out)


if __name__ == "__main__":
    main()
