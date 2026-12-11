"""Floating-point selective scan for the single scan group of MambaIRv2-Light."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _prefix(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Inclusive prefix of affine state transitions h <- a * h + b."""
    stride = 1
    while stride < a.shape[-1]:
        a_right = a[..., stride:]
        b = torch.cat((b[..., :stride], b[..., stride:] + a_right * b[..., :-stride]), dim=-1)
        a = torch.cat((a[..., :stride], a_right * a[..., :-stride]), dim=-1)
        stride *= 2
    return a, b


def selective_scan_torch(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    delta_bias: torch.Tensor | None = None,
    delta_softplus: bool = False,
    return_last_state: bool = False,
):
    """Compute a real-valued, zero-initialized scan with input-dependent B and C."""
    if B.ndim == 4 and B.shape[1] == 1:
        B = B[:, 0]
    if C.ndim == 4 and C.shape[1] == 1:
        C = C[:, 0]
    if B.ndim != 3 or C.ndim != 3:
        raise ValueError("MambaIR's PyTorch scan expects a single scan group")
    delta = delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias.float()[None, :, None]
    if delta_softplus:
        delta = F.softplus(delta)
    signal = u.float()
    a = torch.exp(delta.unsqueeze(2) * A.float()[None, :, :, None])
    b = (delta * signal).unsqueeze(2) * B.float().unsqueeze(1)
    length = u.shape[-1]
    chunk = 32
    pad = (-length) % chunk
    # An identity transition at the padded positions leaves the final state intact.
    a, b = _prefix(F.pad(a, (0, pad), value=1.0).unflatten(-1, (-1, chunk)),
                   F.pad(b, (0, pad)).unflatten(-1, (-1, chunk)))
    if b.shape[-2] > 1:
        _, final = _prefix(a[..., -1], b[..., -1])
        carry = F.pad(final[..., :-1], (1, 0)).unsqueeze(-1)
        b = b + a * carry
    state = b.flatten(-2)[..., :length]
    out = (state * C.float().unsqueeze(1)).sum(dim=2)
    if D is not None:
        out = out + D.float()[None, :, None] * signal
    if z is not None:
        out = out * F.silu(z.float())
    out = out.to(u.dtype)
    return (out, state[..., -1]) if return_last_state else out
