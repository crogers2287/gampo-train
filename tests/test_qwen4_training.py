import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from strata_kernels.qwen4_rollouts import completion, rollout_context, sample, verify
from strata_kernels.qwen4_training import Optimizer, advantages, policy_loss, sft_examples


class TrainingControls(unittest.TestCase):
    def test_long_rollout_admission(self):
        self.assertEqual(rollout_context(151, 2048), 2207)
        self.assertEqual(rollout_context(8, 8), 256)

    def test_group_advantages_and_clipped_policy_gradient(self):
        a = advantages([1, 0, 0, 1])
        torch.testing.assert_close(torch.tensor(a), torch.tensor([1.0, -1.0, -1.0, 1.0]))
        self.assertEqual(advantages([1, 1, 1, 1]), [0.0] * 4)
        old = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        new = torch.tensor([0.4, -0.4, 0.0], dtype=torch.float64, requires_grad=True)
        for adv, expected in [
            (1.0, [0.0, -torch.exp(new[1]).item() / 3, -1 / 3]),
            (-1.0, [torch.exp(new[0]).item() / 3, 0.0, 1 / 3]),
        ]:
            new.grad = None
            policy_loss(new, old, adv).backward()
            torch.testing.assert_close(new.grad, torch.tensor(expected, dtype=torch.float64))
            self.assertIsNone(old.grad)

    def test_document_boundaries_prompt_mask_and_budget_chunks(self):
        t = SimpleNamespace(encode=lambda s: list(s.encode()))
        with tempfile.TemporaryDirectory() as name:
            file = Path(name) / "test.txt"
            file.write_text("abcde\n\nXY\n")
            actual = list(sft_examples(file, t, 3))
            self.assertEqual(actual, [([97, 98, 99], [98, 99, 100]), ([100], [101]), ([88], [89])])
            file = file.with_suffix(".jsonl")
            file.write_text(json.dumps(dict(prompt="abc", response="de")) + "\n")
            self.assertEqual(list(sft_examples(file, t, 4)), [([97, 98, 99, 100], [-100, -100, 100, 101])])

    def test_verification_and_action_boundary(self):
        task = dict(verifier_type="python_integer_expression", cases=[[-3, -6], [0, 0], [4, 8]])
        self.assertTrue(verify(task, " x + x "))
        for text in ("x+1", "1/0", "x**10000000", "unknown(x)", "x + x\nx"):
            self.assertFalse(verify(task, text))
        self.assertTrue(verify(dict(verifier_type="json_value", expected={"a": 1}), '{"a": 1}'))
        self.assertFalse(verify(dict(verifier_type="json_value", expected=1), "true"))
        t = SimpleNamespace(decode=lambda ids: "".join({1: "x", 2: "\nnext", 3: "line"}[i] for i in ids))
        self.assertEqual(completion(t, [1, 2, 3], [-1, -2, -3], eos=99, stop="\n"), ([1, 2], [-1, -2], "x"))
        self.assertEqual(completion(t, [1, 99], [-2, -3], eos=99, stop=None), ([1, 99], [-2, -3], "x"))

    def test_native_logprobs_must_match_sampled_actions(self):
        def process(stdout):
            return SimpleNamespace(stdout=io.StringIO(stdout), stdin=io.StringIO())

        proc = process("P 42 -1.25\nT 42\nDONE 1\n")
        self.assertEqual(sample(proc, [15], 2, 818), ([42], [-1.25]))
        self.assertIn("temperature=1.0", proc.stdin.getvalue())
        with self.assertRaises(RuntimeError):
            sample(process("P 41 -1.2\nT 42\n"), [15], 2, 818)

    def test_bf16_optimizer_accumulates_small_updates_in_fp32(self):
        module = torch.nn.Linear(1, 1, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            module.weight.fill_(1)
        optimizer = Optimizer(module, 0.001)
        for _ in range(8):
            module.weight.grad = torch.ones_like(module.weight)
            self.assertEqual(optimizer.step(), 1.0)
        self.assertLess(module.weight.item(), 1.0)
        self.assertEqual(optimizer.master[0].dtype, torch.float32)
