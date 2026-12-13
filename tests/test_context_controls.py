import unittest

import torch

from lab.model import ModelConfig, build_model_and_optimizer
from scripts.kpa_context_controls import METHODS, controls, logits, read_settings


class ContextTests(unittest.TestCase):
    def test_prefix_and_reference(self):
        x = torch.randint(0, 64, (2, 32))
        for idea in METHODS:
            cfg = ModelConfig(idea_id=idea, d_model=128, n_heads=2, n_layers=2,
                              d_ff=128, vocab_size=64, max_seq_len=32)
            model, _ = build_model_and_optimizer(cfg)
            with torch.no_grad():
                ref = model(x)
                for mode in controls(idea):
                    settings = read_settings(model, mode, 8)
                    y = logits(model, x.reshape(-1, settings[0].size(0)), settings).reshape_as(ref)
                    if mode == "interpolate":
                        torch.testing.assert_close(y[:, 0], ref[:, 0])
                    else:
                        n = 32 if mode == "plain" else 8
                        torch.testing.assert_close(y[:, :n], ref[:, :n])
                    mask = settings[-1]
                    if mask is not None:
                        self.assertFalse(mask.triu(1).any())
                        self.assertEqual(mask[-1].sum(), 8)
                        self.assertEqual(mask[-1, 0].item(), mode == "anchor")
                    self.assertEqual(settings[2].max().item(), 8 if mode in
                                     ("reset", "cap", "window_cap") else 32)
