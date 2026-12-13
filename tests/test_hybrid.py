import unittest

import torch

from lab.model import ModelConfig, build_model_and_optimizer
from scripts.kpa_hybrid import GATE, KPA, LOW, HIGH, PART, place


class PlacementTests(unittest.TestCase):
    def test_hybrid(self):
        def model(idea):
            torch.manual_seed(761)
            return build_model_and_optimizer(ModelConfig(vocab_size=32, n_layers=12, n_heads=2,
                d_model=128, d_ff=192, max_seq_len=48, idea_id=idea))[0]
        x = torch.randint(32, (1, 37))
        for tag in (LOW, HIGH, GATE, PART):
            gate, kinetic = model(GATE), model(KPA)
            gate.load_state_dict(model("BASELINE").state_dict(), strict=False)
            indexes = place(gate, kinetic, tag)
            self.assertEqual(indexes, {LOW: [0, 1, 2, 3], HIGH: [8, 9, 10, 11]}.get(tag, []))
            for i, block in enumerate(gate.blocks):
                a = block.attn
                if i in indexes:
                    self.assertIs(a, kinetic.blocks[i].attn)
                    self.assertFalse(hasattr(a, "gate_proj"))
                    self.assertTrue(a.flash_direct)
                    self.assertEqual(a.flash_layout, "fp32")
                    a.flash_direct, a.flash_layout = False, None
                else:
                    self.assertTrue(hasattr(a, "gate_proj"))
            gate(x).square().mean().backward()
            self.assertTrue(all(p.grad is not None for p in gate.parameters()))
