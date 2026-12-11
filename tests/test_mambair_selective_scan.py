import unittest

import torch
import torch.nn.functional as F

from transformer_surgery.models.mambair.selective_scan import selective_scan_torch
from transformer_surgery.ops import RewrittenLayerNorm


class MambaIRSelectiveScanTests(unittest.TestCase):
    def test_layernorm_keeps_fp16_interface_for_large_inputs(self):
        model = RewrittenLayerNorm(4, 1e-5, allow_matmul=True, compute_fp32=True).half()
        value = torch.tensor([[512, 256, -256, -512]], dtype=torch.float16)
        expected = F.layer_norm(value.float(), (4,)).half()
        torch.testing.assert_close(model(value), expected)

    def test_parallel_scan_matches_sequential_value_and_gradients(self):
        generator = torch.Generator().manual_seed(12)
        shapes = ((2, 3, 69), (2, 3, 69), (3, 4), (2, 1, 4, 69), (2, 1, 4, 69), (3,), (3,))
        values = [torch.randn(shape, generator=generator) * 0.25 for shape in shapes]
        values[2] = -values[2].abs()
        u, delta, A, B, C, D, bias = [value.requires_grad_() for value in values]
        out, last = selective_scan_torch(u, delta, A, B, C, D, delta_bias=bias,
                                        delta_softplus=True, return_last_state=True)

        state = torch.zeros(2, 3, 4)
        expected = []
        for t in range(u.shape[-1]):
            dt = F.softplus(delta[..., t] + bias)
            a = torch.exp(dt.unsqueeze(-1) * A)
            b = (dt * u[..., t]).unsqueeze(-1) * B[:, 0, None, :, t]
            state = a * state + b
            expected.append((state * C[:, 0, None, :, t]).sum(-1) + D * u[..., t])
        ref = torch.stack(expected, dim=-1)
        torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(last, state, atol=1e-6, rtol=1e-5)
        variables = (u, delta, A, B, C, D, bias)
        actual_grad = torch.autograd.grad(out.square().mean() + last.square().mean(), variables)
        expected_grad = torch.autograd.grad(ref.square().mean() + state.square().mean(), variables)
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-6, rtol=1e-5)
