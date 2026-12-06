"""Build stock and loop-capable Blackwell engines from a fresh checkout of the locked revision."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "strata_kernels"))
from basalt_pin import LOCK, NATIVE, file_sha256  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "output", type=Path, help="new directory for binaries, checkout and objects"
    )
    p.add_argument(
        "--source", help="existing Basalt Git repository, or use the upstream URL"
    )
    p.add_argument(
        "--loop-library",
        type=Path,
        default=ROOT / "csrc/build/bin/libstrata_qwen4_loop.so",
    )
    args = p.parse_args()
    lock = json.loads(LOCK.read_text())
    patch = NATIVE / lock["patch"]
    if file_sha256(patch) != lock["patch_sha256"]:
        p.error("the trainer patch differs from its build lock")
    library = args.loop_library.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source, build = output / "source", output / "build"

    def run(*cmd):
        subprocess.run(cmd, check=True)

    run("git", "init", source)
    origin = args.source or lock["upstream"]
    if Path(origin).exists():
        origin = str(Path(origin).resolve())
    run("git", "-C", source, "fetch", "--no-tags", "--depth=1", origin, lock["build_revision"])
    run("git", "-C", source, "checkout", "--detach", lock["build_revision"])
    for role in ("stock", "loop", "matched"):
        cfg = [
            "cmake",
            "-S",
            source,
            "-B",
            build,
            "-G",
            "Ninja",
            "-DBASALT_MODELS=qwen4exp",
            "-DCMAKE_CUDA_ARCHITECTURES=120",
            "-DCMAKE_BUILD_TYPE=Release",
        ]
        if role == "loop":
            run("git", "-C", source, "apply", patch)
            cfg.extend(
                [
                    f"-DGAMPO_LOOP_INCLUDE={ROOT / 'csrc'}",
                    f"-DGAMPO_LOOP_LIBRARY={library}",
                ]
            )
        if role == "matched":
            extra = NATIVE / lock["matched_patch"]
            if file_sha256(extra) != lock["matched_patch_sha256"]:
                p.error("the matched adapter patch differs from its lock")
            run("git", "-C", source, "apply", extra)
        run(*cfg)
        run("cmake", "--build", build, "--target", "basalt")
        binary = output / f"{role}-basalt"
        shutil.copy2(source / "bin/basalt", binary)
        stamp = dict(
            revision=lock["build_revision"],
            role=role,
            sha256=file_sha256(binary),
            patch_sha256=lock["patch_sha256"] if role in ("loop", "matched") else None,
        )
        if role == "matched":
            stamp["matched_patch_sha256"] = lock["matched_patch_sha256"]
        binary.with_name(binary.name + ".build.json").write_text(
            json.dumps(stamp, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
