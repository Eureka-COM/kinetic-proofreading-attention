"""Compare a single interleaved head to the separated FP32 staging path."""
import os
import unittest

import torch

from lab.flash_kpa import HAS_TRITON, flash_kpa_heads, flash_kpa_triton


def check_heads(cfg, device, dtype, precision, length, *, details=False):
    torch.manual_seed(57)
    packed = torch.randn(2, length, 3, 2, 64, device=device, dtype=dtype)
    q, k, v = [x.detach().requires_grad_() for x in packed.transpose(1, 3).unbind(2)]
    g, h = [(torch.rand(1, 2, 3, 1, 1, device=device)+.1).requires_grad_() for _ in range(2)]
    inputs = (q, k, v, g, h)
    qs, ks = [x.unflatten(-1, (4, 16)).transpose(2, 3).float() for x in (q, k)]
    ref = flash_kpa_triton(qs[:, :, 0], ks[:, :, 0], qs[:, :, 1:], ks[:, :, 1:],
                           v.float(), g, h, precision, **cfg)
    out = flash_kpa_heads(*inputs, precision, **cfg)
    grad = torch.randn_like(ref)
    errors = {}
    for name, a, b in zip(("out", "dq", "dk", "dv", "dg0", "dg1"),
                          (ref, *torch.autograd.grad(ref, inputs, grad)),
                          (out, *torch.autograd.grad(out, inputs, grad))):
        errors[name] = (a-b).abs().max().item()
        if details:
            diff = (a.float()-b.float()).abs()
            norm = torch.linalg.vector_norm
            errors[name] = dict(max_abs=errors[name], count=a.numel(),
                                mismatched=int((diff > 1e-5+1e-5*a.float().abs()).sum()),
                                relative_l2=(norm(diff)/norm(a.float()).clamp_min(1e-10)).item())
            if a.dtype == torch.bfloat16:
                errors[name]["over_one_ulp"] = int(((a != b) & (torch.nextafter(a, b) != b)).sum())
        elif a.device.type == "cpu" and a.dtype == torch.bfloat16:
            # Triton's NumPy interpreter truncates FP32 stores to BF16.
            # PyTorch casts the reference gradient to nearest instead.
            truncated = torch.nextafter(a, torch.zeros_like(a))
            if not torch.all((a == b) | (truncated == b)):
                raise AssertionError(f"{name} differs by more than truncation")
        else:
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    return errors


@unittest.skipUnless(HAS_TRITON and (os.getenv("TRITON_INTERPRET") == "1" or torch.cuda.is_available()),
                     "requires CUDA or the Triton interpreter")
class HeadTests(unittest.TestCase):
    def test_preserves_gradients(self):
        device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
        for variant in ("reuse", "key_reduce"):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(variant=variant, dtype=dtype):
                    # Real GPU BF16 storage has measurable rounding error. Test
                    # it separately from the stricter adoption check in kpa_heads.
                    bf16_cuda = device == "cuda" and dtype == torch.bfloat16
                    result = check_heads(dict(variant=variant, tiles=(32, 32, 64, 16, 32, 32)),
                                         device, dtype, "ieee", 67, details=bf16_cuda)
                    if bf16_cuda:
                        self.assertEqual(result["out"]["mismatched"], 0)
                        for name, metrics in result.items():
                            self.assertLess(metrics["relative_l2"], 1e-3, name)

    def test_bad_shapes_and_types(self):
        q = torch.ones(1, 2, 5, 64)
        g = torch.ones(1, 2, 3, 1, 1)
        for k in (q[:, :, :-1], q.bfloat16()):
            with self.assertRaises(ValueError):
                flash_kpa_heads(q, k, q, g, g)
