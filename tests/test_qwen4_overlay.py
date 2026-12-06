import tempfile
import unittest
from pathlib import Path

import torch

from strata_kernels.qwen4_overlay import LoopOverlay


class LoopCheckpoint(unittest.TestCase):
    def test_base_pack_cannot_be_a_checkpoint_destination(self):
        overlay = LoopOverlay("a" * 64)
        with tempfile.TemporaryDirectory() as tmp:
            pack = Path(tmp) / "base.basalt"
            pack.write_bytes(b"immutable pack")
            with self.assertRaisesRegex(ValueError, "safetensors"):
                overlay.save(pack)
            self.assertEqual(pack.read_bytes(), b"immutable pack")

    def test_roundtrip_and_initial_identity(self):
        torch.manual_seed(48)
        for dtype in (torch.bfloat16, torch.float32):
            overlay = LoopOverlay("a"*64, dtype=dtype)
            streams = torch.randn(3,4,2048, dtype=dtype)
            other = torch.randn_like(streams)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "overlay_test.safetensors"
                for t in (2,3):
                    self.assertTrue(torch.equal(overlay(streams, other, t), streams))
                overlay(streams, other, 2).float().square().mean().backward()
                self.assertGreater(overlay.exit_gate.grad[0].abs().sum(), 0)
                self.assertEqual(overlay.exit_gate.grad[1].count_nonzero(), 0)
                with torch.no_grad():
                    overlay.exit_gate.fill_(0.24)
                overlay.save(path)
                restored = LoopOverlay.load(path, base_sha256=overlay.base_sha256)
                for t in (2,3):
                    self.assertTrue(torch.equal(overlay(streams, other, t), restored(streams, other, t)))
                with self.assertRaises(ValueError):
                    LoopOverlay.load(path, base_sha256="b"*64)
                with torch.no_grad():
                    overlay.step[0,0] = float("nan")
                with self.assertRaises(ValueError):
                    overlay.save(path)
                LoopOverlay.load(path, base_sha256=overlay.base_sha256)
