import unittest

import torch

from lab.kpa_decode import AttentionCache
from lab.model import ModelConfig, StandardCausalAttention
from lab.plugins.v3_iso_ablations import IsoKineticProofreadingAttention


class DecodeTests(unittest.TestCase):
    @torch.no_grad()
    def test_cached_prefixes(self):
        torch.manual_seed(811)
        for cls in (IsoKineticProofreadingAttention, StandardCausalAttention):
            for d in (16, 64):
                cfg = ModelConfig(d_model=3*d, n_heads=3, max_seq_len=37)
                layer = cls(cfg).eval()
                if hasattr(layer, "gamma0_raw"):
                    layer.gamma0_raw.normal_()
                    layer.gamma1_raw.normal_()
                x = torch.randn(2, 37, 3*d)
                expected = layer(x)
                for prefix in (0, 19):
                    cache = AttentionCache(layer, 2, 37)
                    if prefix:
                        cache.prefill(x[:, :7])
                        cache.prefill(x[:, 7:prefix])
                    got = torch.cat([cache.step(x[:, i:i+1]) for i in range(prefix, 37)], 1)
                    torch.testing.assert_close(got, expected[:, prefix:], rtol=1e-5, atol=2e-6)
                    extra = 3 if cache.kpa else 0
                    self.assertEqual(cache.cache_bytes, 2 * 3 * 37 * (2*d + extra) * 4)
                    with self.assertRaises(ValueError):
                        cache.step(x[:, :1])
                    self.assertEqual(cache.length, 37)

    def test_invalid_inputs(self):
        layer = IsoKineticProofreadingAttention(ModelConfig())
        with self.assertRaises(ValueError):
            AttentionCache(layer, 1, 8)
        cache = AttentionCache(layer.eval(), 1, 8)
        for shape in ((1, 2, 256), (2, 1, 256), (1, 1, 128)):
            with self.assertRaises(ValueError):
                cache.step(torch.randn(shape))
        self.assertEqual(cache.length, 0)
