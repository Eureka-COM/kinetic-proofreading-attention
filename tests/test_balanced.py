import unittest
from collections import Counter

import numpy as np
import torch

from scripts.kpa_balanced import Segments, intervals, SEEDS, order, RATES


class BalancedTests(unittest.TestCase):
    def test_orders(self):
        orders = [order(s) for s in SEEDS]
        self.assertTrue(all(set(column) == set(RATES) for column in zip(*orders)))
        pairs = Counter((a,b) for row in orders for a,b in zip(row, row[1:]))
        self.assertEqual(pairs, Counter((a,b) for a in RATES for b in RATES if a != b))

    def test_larger_microbatch_preserves_order(self):
        orders = [order(seed, True) for seed in SEEDS]
        self.assertEqual(orders[0], orders[1][::-1])
        self.assertEqual(orders[:2], orders[2:])
        class Source:
            seq_len = 512
            tokens = np.arange(23071)
        sections = intervals(len(Source.tokens), 7, 512, 64)[0]
        for seed in SEEDS:
            train = Segments(Source, sections)
            train.rng = np.random.default_rng(seed*100+1)
            split = [train.sample_batch(8, "cpu") for _ in range(4)]
            train.rng = np.random.default_rng(seed*100+1)
            whole = train.sample_batch(32, "cpu")
            for j in (0,1):
                self.assertTrue(torch.equal(torch.cat([xy[j] for xy in split]), whole[j]))

    def test_all_valid_starts(self):
        sections, spans = intervals(16873, 5, 512, 64)
        class Source:
            seq_len = 512
            tokens = np.arange(16873)
        train = Segments(Source, sections)
        starts = train.locate(np.arange(train.ends[-1]))
        expected = [i for i in range(16873-512)
                    if all(i+512 < a-64 or i >= b+64 for a, b in spans)]
        np.testing.assert_array_equal(starts, expected)
        x, y = train.sample_batch(32, torch.device("cpu"))
        self.assertTrue(torch.equal(x+1,y))
        self.assertTrue(set(x[:, 0].tolist()).issubset(expected))
        with self.assertRaises(RuntimeError):
            train.iter_eval_batches(8, "cpu")
