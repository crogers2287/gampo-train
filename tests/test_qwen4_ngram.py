import unittest
from types import SimpleNamespace

import numpy as np

from strata_kernels.qwen4_model import ngram_rows


class NGramHash(unittest.TestCase):
    def test_document_boundaries_eos_and_wrapping_products(self):
        eos = 248044
        sizes = [
            10000019,
            10000079,
            10000103,
            10000121,
            10000139,
            10000141,
            10000169,
            10000189,
            10000223,
            10000229,
            10000247,
            10000253,
            10000261,
            10000271,
            10000303,
            10000339,
        ]
        offsets = np.cumsum([0, *sizes[:-1]]).tolist()
        mult = [23703573157769, 20109073645365, 8052911324071]
        pack = SimpleNamespace(
            metadata={
                "qwen4exp.ple." + k: v
                for k, v in dict(
                    eos_token_id=eos, layer_multipliers=mult, head_offsets=offsets, head_vocab_sizes=sizes
                ).items()
            }
        )
        seq = [tuple([248319, 11, eos, 7, 1]), tuple([29]), tuple([9707, 11, 1917])]
        expected = []
        for doc in seq:
            p1 = p2 = eos
            for token in doc:
                mixed = (token * mult[0]) ^ (p1 * mult[1])
                tri = mixed ^ (p2 * mult[2])
                expected.append(
                    [offsets[i] + ((mixed if i < 8 else tri) & (2**64 - 1)) % sizes[i] for i in range(16)]
                )
                p2, p1 = (eos if token == eos else p1), token
        result = ngram_rows(pack, [t for doc in seq for t in doc], list(map(len, seq)))
        np.testing.assert_array_equal(result, expected)
