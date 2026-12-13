import copy
import unittest

import numpy as np
import torch

from lab.model import ModelConfig, build_model_and_optimizer
from lab.tasks_v3 import PublicTokenDataset
from scripts.kpa_long import (BUDGETS, BUFFER, GATE, HOLD, KPA, WARMUP, branch,
                              calibrate, fork, kinetic_target, multiplier, split)


class LongTests(unittest.TestCase):
    def test_schedule(self):
        for end in BUDGETS:
            start = fork(end)
            self.assertEqual(multiplier(WARMUP), 1.)
            self.assertEqual(multiplier(start, end), 1.)
            self.assertLess(multiplier(start+1, end), 1.)
            self.assertAlmostEqual(multiplier(end, end), .1)
            self.assertEqual(multiplier(end), 1.)
            with self.assertRaises(ValueError):
                multiplier(end+1, end)

    def test_split(self):
        train = object.__new__(PublicTokenDataset)
        train.tokens = np.arange(800000)
        train.n_tokens, train.seq_len = len(train.tokens), 512
        hold = split(train)
        self.assertEqual(train.n_tokens, 800000-2*(HOLD+BUFFER))
        self.assertEqual(hold.tokens[0]-train.tokens[-1], BUFFER+1)
        self.assertEqual(hold.tokens[-1], 800000-HOLD-BUFFER-1)
        self.assertEqual(hold.n_tokens, HOLD)

    def test_calibration(self):
        torch.manual_seed(43)
        ids = torch.randint(32, (2, 37))
        def build(tag):
            return build_model_and_optimizer(ModelConfig(vocab_size=32, n_layers=3, n_heads=2,
                d_model=128, d_ff=192, max_seq_len=37, idea_id=tag))[0]
        kpa, gate = build(KPA), build(GATE)
        target = kinetic_target(kpa, ids)
        self.assertEqual(tuple(target.shape), (3, 2))
        old = copy.deepcopy(gate.state_dict())
        self.assertEqual(calibrate(gate, ids)["bias"], [[0., 0.]]*3)
        stats = calibrate(gate, ids, target)
        torch.testing.assert_close(torch.tensor(stats["gain"]), target, rtol=0, atol=2e-6)
        for k, v in gate.state_dict().items():
            if not k.endswith("gate_proj.bias"):
                torch.testing.assert_close(v, old[k])
        gate(ids).square().mean().backward()
        self.assertTrue(all(p.grad is not None for p in gate.parameters()))

    def test_branch(self):
        m = torch.nn.Linear(4, 1)
        opt = torch.optim.AdamW(m.parameters())
        train = object.__new__(PublicTokenDataset)
        train.rng = np.random.default_rng(124)
        x = torch.rand(2, 4)
        m(x).sum().backward()
        opt.step()
        frozen = copy.deepcopy(m.state_dict())
        other, optimizer, source = branch(m, opt, train)
        self.assertEqual(train.rng.random(), source.rng.random())
        self.assertIsNot(train.rng, source.rng)
        optimizer.zero_grad()
        other(x).sum().backward()
        optimizer.step()
        torch.testing.assert_close(m.state_dict(), frozen)
        self.assertFalse(torch.equal(m.weight, other.weight))
        self.assertEqual(opt.state[m.weight]["step"], 1)
        self.assertEqual(optimizer.state[other.weight]["step"], 2)
