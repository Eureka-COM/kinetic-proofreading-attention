import copy
import unittest

import torch

from lab.model import ModelConfig, apply_rope, build_model_and_optimizer
from scripts.kpa_rope import BASE, GATE, partial_rope


class RopeTests(unittest.TestCase):
    def test_only_rotate_binding_slice(self):
        torch.manual_seed(106)
        x = torch.randint(40, (2, 39))
        def build(idea):
            return build_model_and_optimizer(ModelConfig(vocab_size=40, n_layers=2, n_heads=2,
                d_model=128, d_ff=256, max_seq_len=64, idea_id=idea))[0]
        dot = build("KPA-DOT")
        for idea in (BASE, GATE):
            m = build(idea)
            old = copy.deepcopy(m.state_dict())
            full = m(x)
            partial_rope(m)
            torch.testing.assert_close(old, m.state_dict())
            partial = m(x)
            torch.testing.assert_close(full[:, 0], partial[:, 0])
            self.assertFalse(torch.equal(full, partial))
            a = m.blocks[0].attn
            b = dot.blocks[0].attn
            q = torch.randn(2, 2, 39, 64)
            for dtype in (torch.float32, torch.bfloat16):
                z = q.to(dtype)
                ref = torch.cat((apply_rope(z[..., :16], b.cos, b.sin), z[..., 16:]), -1)
                torch.testing.assert_close(apply_rope(z, a.rope_cos, a.rope_sin), ref, atol=0, rtol=0)
            if idea == BASE:
                dot.load_state_dict(m.state_dict())
                torch.testing.assert_close(dot(x), partial)
            partial.square().mean().backward()
            self.assertTrue(all(p.grad is not None for p in m.parameters()))
