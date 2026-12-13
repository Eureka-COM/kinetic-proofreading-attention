import copy
import math
import unittest

import numpy as np
import torch

from lab.model import ModelConfig, build_model_and_optimizer, precompute_rope
from lab.tasks_v3 import PublicTokenDataset
from scripts import kpa_tuned as trial
from scripts import summarize_kpa_tuned as report


def fixture():
    records = []
    for i, lr in enumerate(trial.RATES):
        env = dict(index=i, lr=lr, steps=2500, seeds=list(trial.PILOT), gpu="RTX 5090",
                   torch="t", cuda="c", triton="tr", sha256=report.HASHES, train_n=117121417)
        rows = []
        for j, seed in enumerate(trial.PILOT):
            for idea in report.order(2*i+j):
                # Opposing preferences: lower mean, not a majority vote.
                loss = [[3., 4.], [3.2, 3.3], [4., 3.]][i][j] if idea == trial.KPA else 3.
                row = dict(seed=seed, idea=idea, lr=lr, params=report.PARAMS.get(idea, 123552096),
                           shared_sha256=str(j)*64, steps=2500, sec=400, tokens=40960000,
                           val=dict(loss=loss, ppl=math.exp(loss), tokens=246784))
                if idea in (trial.MATCH, trial.GATE):
                    row.update(gate_sha256="a"*64, bias_range=[0., 0.], max_gain_gap=1e-7)
                rows.append(row)
        records.append(dict(env=env, runs=rows))
    return records


class TunedTests(unittest.TestCase):
    def test_grid(self):
        data = fixture()
        self.assertEqual(trial.METHODS, report.METHODS)
        self.assertFalse(set(trial.PILOT).intersection(trial.FINAL))
        rates = report.select(data)["rates"]
        self.assertEqual(rates[trial.KPA], .001)
        self.assertEqual(rates[trial.MATCH], .0006)
        for change in (lambda d: d.pop(), lambda d: d[1]["runs"].pop(),
                       lambda d: d[1]["runs"][0].update(hold={}),
                       lambda d: d[1]["runs"][0].update(shared_sha256="x"*64),
                       lambda d: d[0]["runs"][3].update(max_gain_gap=.1),
                       lambda d: d[1]["runs"][0].update(tokens=123),
                       lambda d: d[2]["runs"][0]["val"].update(loss=0.)):
            bad = copy.deepcopy(data)
            change(bad)
            with self.assertRaises(ValueError):
                report.select(bad)

    def test_partition(self):
        train = object.__new__(PublicTokenDataset)
        n = 900000
        train.tokens, train.n_tokens, train.seq_len = np.arange(n), n, 512
        previous = trial.split(copy.copy(train))
        hold = trial.partition(train)
        self.assertEqual(train.n_tokens, n-3*(trial.HOLD+trial.BUFFER))
        self.assertEqual(hold.tokens[0]-train.tokens[-1], trial.BUFFER+1)
        self.assertEqual(previous.tokens[0]-hold.tokens[-1], trial.BUFFER+1)
        self.assertEqual(len(hold.tokens), trial.HOLD)

    def test_full_width(self):
        torch.manual_seed(200)
        model, _ = build_model_and_optimizer(ModelConfig(vocab_size=32, n_layers=2, n_heads=2,
            d_model=128, d_ff=192, max_seq_len=37, idea_id=trial.KPA))
        x = torch.randint(32, (2, 37))
        old_state = copy.deepcopy(model.state_dict())
        before = model(x)
        trial.full_rope(model)
        for block in model.blocks:
            a = block.attn
            torch.testing.assert_close((a.cos, a.sin), precompute_rope(64, 37))
        torch.testing.assert_close(old_state, model.state_dict())
        after = model(x)
        self.assertFalse(torch.equal(before, after))
        torch.testing.assert_close(before[:, 0], after[:, 0])
        after.square().mean().backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))
