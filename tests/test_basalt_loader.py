"""Reader regression cases use sparse on-disk v2 containers with two experts per layer."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels.basalt_loader import BasaltExperts


ALIGN = 2 << 20
MATRIX = 64 * 36
BLOB = MATRIX * 3 + 16


def pack_file(path, *, second_offset=2 * BLOB, type_id=40):
    total = 4 * BLOB
    layout = (f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert 2, total {total})\n"
              f"0 40 40 0 {BLOB}\n1 {type_id} 40 {second_offset} {BLOB}\n").encode()
    meta = json.dumps({"gguf_kv": {
        "general.architecture": "qwen4exp", "qwen4exp.block_count": 2, "qwen4exp.expert_count": 2,
        "qwen4exp.embedding_length": 64, "qwen4exp.expert_feed_forward_length": 64,
    }}).encode()
    with path.open("wb") as f:
        f.write(struct.pack("<8sIIQ40x", b"BASALTMF", 2, 3, 3 * ALIGN + len(meta)))
        for i, (name, size) in enumerate(((b"experts", total), (b"experts.layout", len(layout)), (b"meta", len(meta)))):
            f.write(struct.pack("<64sQQ48x", name, (i + 1) * ALIGN, size))
        for expert in range(4):
            f.seek(ALIGN + (expert + 1) * BLOB - 16)
            f.write(struct.pack("<4f", 1, 2, expert + 1, 0))
        f.seek(2 * ALIGN)
        f.write(layout)
        f.seek(3 * ALIGN)
        f.write(meta)


class LoaderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.basalt"
        pack_file(self.path)

    def test_last_expert_readonly_view_owns_mapping(self):
        with BasaltExperts.open(self.path) as pack:
            view = pack.projection(1, 1, "down")
            self.assertEqual(view.offset, ALIGN + 3 * BLOB + 2 * MATRIX)
            self.assertEqual(view.scale, 4)
            self.assertEqual(view.blocks.shape, (64, 1, 36))
            self.assertFalse(view.blocks.flags.writeable)
            with self.assertRaises(IndexError):
                pack.projection(1, 2, "gate")
        self.assertEqual(view.blocks[0, 0, 0], 0)
        with self.assertRaises(ValueError):
            pack.projection(1, 0, "gate")

    def test_corrupt_indices(self):
        for args in ({"second_offset": BLOB}, {"second_offset": 3 * BLOB}, {"type_id": 45}):
            with self.subTest(args=args):
                pack_file(self.path, **args)
                with self.assertRaises(ValueError), BasaltExperts.open(self.path):
                    pass

    def test_truncated_pack(self):
        with self.path.open("r+b") as f:
            f.truncate(2 * ALIGN)
        with self.assertRaises(ValueError), BasaltExperts.open(self.path):
            pass

    def test_failure_with_live_view_preserves_error(self):
        with self.assertRaisesRegex(RuntimeError, "kernel failed"):
            with BasaltExperts.open(self.path) as pack:
                view = pack.projection(0, 0, "gate")
                self.assertEqual(view.scale, 1)
                raise RuntimeError("kernel failed")


if __name__ == "__main__":
    unittest.main()
