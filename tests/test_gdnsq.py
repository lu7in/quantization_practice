import unittest

import torch

from transformer_surgery.internal.gdnsq import GDNSQQuantizer


class GDNSQQuantizerTests(unittest.TestCase):
    def test_rounding_keeps_clamp_gradient_and_trains_scale(self) -> None:
        quantizer = GDNSQQuantizer()
        quantizer.calibrating = True
        observed = torch.tensor([-1.0, 1.0])
        torch.testing.assert_close(quantizer(observed), observed)
        quantizer.finish_calibration(4)
        torch.testing.assert_close(quantizer.bit_width(), torch.tensor(4.0))

        inputs = torch.tensor([-2.0, -0.27, 0.27, 2.0], requires_grad=True)
        multipliers = torch.tensor([1.0, 2.0, 4.0, 8.0])
        result = quantizer(inputs)
        with torch.no_grad():
            torch.testing.assert_close(result, quantizer(inputs))
        (result * multipliers).sum().backward()
        torch.testing.assert_close(inputs.grad, torch.tensor([0.0, 2.0, 4.0, 0.0]))
        self.assertGreater(abs(quantizer.log_scale.grad.item()), 0.0)
        self.assertTrue(torch.isfinite(quantizer.log_span.grad))
        self.assertTrue(torch.isfinite(quantizer.lower_offset.grad))

    def test_hardening_limits_codes_per_channel(self) -> None:
        quantizer = GDNSQQuantizer(channels=2)
        quantizer.calibrating = True
        observed = torch.tensor([[-1.0, 0.0, 1.0], [10.0, 12.0, 14.0]])
        quantizer(observed)
        quantizer.finish_calibration(10)
        torch.testing.assert_close(quantizer.bit_width(), torch.full((2, 1), 10.0))

        quantizer.hard_bits = 4
        quantizer.audit = True
        quantizer.audit_levels = True
        with torch.no_grad():
            values = quantizer(observed)
        lo, hi = quantizer.audit_range
        torch.testing.assert_close(lo, torch.zeros(2, 1))
        torch.testing.assert_close(hi, torch.full((2, 1), 15.0))
        torch.testing.assert_close(values[:, [0, 2]], observed[:, [0, 2]])
        self.assertEqual(quantizer.observed_levels.sum(dim=-1).tolist(), [3, 3])

    def test_activation_audit_unions_occupied_codes_across_batches(self) -> None:
        quantizer = GDNSQQuantizer()
        quantizer.calibrating = True
        quantizer(torch.tensor([0.0, 15.0]))
        quantizer.finish_calibration(4)
        quantizer.hard_bits = 4
        quantizer.audit = True
        quantizer.audit_levels = True
        with torch.no_grad():
            quantizer(torch.tensor([0.0, 5.0, 15.0]))
            quantizer(torch.tensor([5.0, 8.0, 15.0]))
        self.assertEqual(quantizer.observed_levels.nonzero().flatten().tolist(), [0, 5, 8, 15])
