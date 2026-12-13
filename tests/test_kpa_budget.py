"""Controls for separating routing, dynamic mass and the fixed positional profile."""
import unittest
from unittest.mock import patch

import torch

from lab.model import ModelConfig
from lab.registry import load_all_plugins


class BudgetControlTests(unittest.TestCase):
    def test_constant_is_mean_not_prefix_mean(self):
        registry = load_all_plugins()
        cfg = ModelConfig(d_model=64, n_heads=1, max_seq_len=31)
        for family in ("DOT", "PROOF"):
            with self.subTest(family=family):
                fixed = registry[f"KPA-{family}-FIXED"].builder(cfg)
                const = registry[f"KPA-{family}-CONST"].builder(cfg)
                const.load_state_dict(fixed.state_dict())
                self.assertGreater(fixed.fixed.std().item(), 0.)
                mean = fixed.fixed.mean()
                torch.testing.assert_close(const.fixed, mean.expand_as(const.fixed))
                x = torch.randn(2, 17, 64)
                torch.testing.assert_close(const(x)[:, :9], const(x[:, :9]))
                torch.testing.assert_close(const(x), fixed(x) * mean / fixed.fixed[:, 0, :17])

    def test_paired_initialization(self):
        try:
            from scripts import kpa_budget as trial
        except ModuleNotFoundError as err:
            if err.name == "triton":
                self.skipTest("training runner requires Triton")
            raise
        shape = dict(d_model=64, n_heads=1, n_layers=1, d_ff=128, seq_len=32, vocab_size=128)
        with patch.dict(trial.SCALES, tiny=shape):
            hashes = set()
            for idea in set(trial.FACTORS + trial.METHODS):
                m, opt, row = trial.build(idea, "tiny", 32, 42, "prior", .001, torch.device("cpu"))
                hashes.add(row["shared_sha256"])
                self.assertEqual({id(p) for p in m.parameters()},
                                 {id(p) for p in opt.param_groups[0]["params"]})
            self.assertEqual(len(hashes), 1)

    def test_validation_rule(self):
        try:
            from scripts.kpa_budget import select, RATES, schedule
        except ModuleNotFoundError as err:
            if err.name == "triton":
                self.skipTest("training runner requires Triton")
            raise
        rows = [dict(idea="m", lr=r, val={"loss": loss}) for r, loss in zip(RATES, (5., 4., 4.))]
        self.assertEqual(select(rows, "m"), .001)
        with self.assertRaises(ValueError):
            select(rows[1:], "m")
        for frac, target in ((0., 0.), (.06, 1.), (1., .1)):
            self.assertAlmostEqual(schedule(frac), target)
