"""Verify the Basalt engine used for training and evaluation against the build lock."""

import hashlib
import json
from pathlib import Path

NATIVE = Path(__file__).resolve().parents[1] / "native"
LOCK = NATIVE / "basalt-upstream.json"


def file_sha256(path):
    with open(path, "rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def verify_engine(path, *, role="loop"):
    path = Path(path).resolve(strict=True)
    lock = json.loads(LOCK.read_text())
    digest = file_sha256(path)
    if any(digest == rig[role] for rig in lock["qualified_binaries"].values()):
        return digest
    receipt = path.with_name(path.name + ".build.json")
    if receipt.is_file():
        stamp = json.loads(receipt.read_text())
        if stamp == dict(
            revision=lock["build_revision"],
            role=role,
            sha256=digest,
            patch_sha256=lock["patch_sha256"] if role == "loop" else None,
        ):
            return digest
    raise ValueError(
        f"{path} has no matching {role} build for locked Basalt {lock['build_revision']}"
    )
