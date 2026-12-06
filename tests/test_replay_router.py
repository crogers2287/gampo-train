"""Check the BF16 replay router's VJP at an independently chosen native top-eight set."""

import importlib.util
import unittest

if importlib.util.find_spec("torch") is not None:
    import torch


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class NativeRouteGradientTest(unittest.TestCase):
    def test_replay_uses_native_probabilities_and_expert_ids(self):
        from strata_kernels.routing import _Qwen4Top8

        gen = torch.Generator().manual_seed(390)
        logits = torch.randn(3, 256, dtype=torch.float64, generator=gen, requires_grad=True)
        native_logits = torch.randn(3, 256, dtype=torch.float64, generator=gen, requires_grad=True)
        ids = native_logits.topk(8, dim=1).indices
        weights = native_logits.gather(1, ids).softmax(1)
        upstream = torch.randn(weights.shape, dtype=weights.dtype, generator=gen)
        result_ids, result_weights = _Qwen4Top8.apply(logits, (ids.int(), weights.detach()))
        actual, = torch.autograd.grad(result_weights, logits, upstream)
        expected, = torch.autograd.grad(weights, native_logits, upstream)

        torch.testing.assert_close(result_ids, ids.int())
        torch.testing.assert_close(result_weights, weights)
        torch.testing.assert_close(actual, expected, atol=1e-14, rtol=0)
