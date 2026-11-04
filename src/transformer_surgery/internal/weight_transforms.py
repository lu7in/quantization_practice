"""
Compile-time weight transforms of a surgery student: exact folds of per-row constants and integer weights.

The surgery driver applies them right after the reference weights are copied, so tail calibration, routing and the
saved checkpoint all see the transformed weights.

- ``fold_key_mean``: the calibrated mean key ``kbar`` is subtracted from the key bias on the head dims that RoPE leaves
  unrotated (a constant added before RoPE would vary with position). Score row ``i`` changes by ``q_i . kbar /
  sqrt(d)``, a constant over the keys, so softmax, top-k, the exact tail and the router selection are unchanged; the
  scores lose their common offset. Pythia-70M blocks 3-5: largest |score| 5.6e4-1.8e5 -> 40-312.
- ``fold_output_mean``: the mean row and mean bias of the softmax output head are subtracted. Every logit row changes by
  a constant, so softmax, cross-entropy and argmax are unchanged.
- ``weight_bits``: per-output-channel symmetric integer weights for every ``nn.Linear`` / ``nn.Conv2d`` outside
  ``weight_quant_exclude``, stored dequantized in the surgery dtype with scale ``max|w| / qmax`` per channel.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from transformer_surgery.internal.calibration import calibration_batch_indices, run_hooked
from transformer_surgery.internal.reporting import log_line

if TYPE_CHECKING:
    from transformer_surgery.cli.surgery_config import SurgeryConfig
    from transformer_surgery.models.adapters import SurgeryModelAdapter


@dataclass
class KeyProjection:
    """Score node ``dot`` reads its keys from output rows ``index`` ([heads, head_dim]) of the fused ``linear``; the
    first ``rotary_ndims`` dims of each head are rotated after the projection."""

    dot: nn.Module
    linear: nn.Linear
    index: torch.Tensor
    rotary_ndims: int = 0


def key_rows(heads: int, head_dim: int, *, heads_first: bool) -> torch.Tensor:
    """Output rows of the keys in a fused qkv projection laid out ``[3, H, D]`` (timm, MambaIR) or ``[H, 3, D]``
    (GPT-NeoX)."""
    h = torch.arange(heads).view(-1, 1)
    d = torch.arange(head_dim).view(1, -1)
    if heads_first:
        return h * 3 * head_dim + head_dim + d
    return heads * head_dim + h * head_dim + d


@dataclass
class WeightTransforms:
    """Compile-time weight transforms of a surgery student (metadata ``calibration`` keys)."""

    key_mean_batches: Optional[int] = None
    # Norm of the folded mean key (unrotated dims) per score node and head.
    key_mean_norm_by_node: Dict[str, List[float]] = field(default_factory=dict)
    output_mean_folded: bool = False
    weight_bits: Optional[int] = None
    weight_quantized_modules: int = 0
    weight_float_modules: List[str] = field(default_factory=list)


@torch.no_grad()
def fold_key_mean(
    model: nn.Module, projections: Sequence[KeyProjection], loader: Any, batch_indices: Sequence[int]
) -> Tuple[int, Dict[str, List[float]]]:
    """Fold the mean key of each score node into its key bias; returns the batch count and the folded norms."""
    names = {m: n for n, m in model.named_modules()}
    sums: Dict[int, torch.Tensor] = {}
    counts: Dict[int, int] = {}

    def observe(i: int):
        def pre(_m: nn.Module, args: Any) -> None:
            k = args[1].detach().double()  # [B, H, N, D]
            sums[i] = sums.get(i, 0) + k.sum((0, 2))
            counts[i] = counts.get(i, 0) + k.shape[0] * k.shape[2]

        return pre

    batches = run_hooked(model, loader, batch_indices, [p.dot.register_forward_pre_hook(observe(i))
                                                         for i, p in enumerate(projections)])
    norms: Dict[str, List[float]] = {}
    for i, p in enumerate(projections):
        if i not in sums:
            continue  # the node never scored keys (e.g. uniform attention)
        bias = p.linear.bias
        if bias is None:
            raise ValueError(f"fold_key_mean needs a key bias on {names[p.linear]}")
        kbar = (sums[i] / counts[i])[:, p.rotary_ndims:]
        rows = p.index[:, p.rotary_ndims:].to(bias.device)
        bias[rows] = (bias[rows].double() - kbar).to(bias.dtype)
        norms[names[p.dot]] = kbar.norm(dim=-1).tolist()
    return batches, norms


@torch.no_grad()
def fold_output_mean(head: nn.Linear) -> None:
    """Subtract the mean row and mean bias of a softmax output head."""
    w = head.weight.double()
    head.weight.copy_(w - w.mean(0, keepdim=True))
    if head.bias is not None:
        b = head.bias.double()
        head.bias.copy_(b - b.mean())


@torch.no_grad()
def quantize_weights(model: nn.Module, bits: int, exclude: Sequence[str]) -> Tuple[int, List[str]]:
    """Per-output-channel symmetric ``bits``-bit weights for every Linear / Conv2d not named in ``exclude``; returns
    the quantized count and the names kept in float."""
    if int(bits) < 2:
        raise ValueError(f"weight_bits must be >= 2 or null, got {bits!r}")
    qmax = 2 ** (int(bits) - 1) - 1
    count, kept = 0, []
    for name, m in model.named_modules():
        if not isinstance(m, (nn.Linear, nn.Conv2d)):
            continue
        if any((s := pattern.strip()) and s in name for pattern in exclude):
            kept.append(name)
            continue
        w = m.weight.float()
        scale = (w.abs().amax(dim=tuple(range(1, w.dim())), keepdim=True) / qmax).clamp_min(torch.finfo(w.dtype).tiny)
        m.weight.copy_(torch.clamp(torch.round(w / scale), -qmax, qmax) * scale)
        count += 1
    return count, kept


def apply_weight_transforms(
    model: nn.Module, adapter: "SurgeryModelAdapter", loader: Any, cfg: "SurgeryConfig"
) -> Optional[WeightTransforms]:
    """Apply the configured transforms in order (key fold, output fold, integer weights); None when none is set."""
    if not (cfg.fold_key_mean or cfg.fold_output_mean or cfg.weight_bits is not None):
        return None
    record = WeightTransforms(weight_bits=cfg.weight_bits)
    if cfg.fold_key_mean:
        batches = calibration_batch_indices(len(loader), cfg.key_mean_calibration_batches)
        record.key_mean_batches, record.key_mean_norm_by_node = fold_key_mean(
            model, adapter.key_projections(model), loader, batches
        )
    if cfg.fold_output_mean:
        if adapter.output_head is None:
            raise ValueError(f"fold_output_mean: model adapter {adapter.key!r} has no softmax output head")
        fold_output_mean(model.get_submodule(adapter.output_head))
        record.output_mean_folded = True
    if cfg.weight_bits is not None:
        record.weight_quantized_modules, record.weight_float_modules = quantize_weights(
            model, cfg.weight_bits, cfg.weight_quant_exclude
        )
    return record


def log_weight_transforms(record: WeightTransforms) -> None:
    if record.key_mean_batches is not None:
        largest = max((max(v) for v in record.key_mean_norm_by_node.values()), default=0.0)
        log_line(
            f"Folded mean key into {len(record.key_mean_norm_by_node)} key bias(es) over {record.key_mean_batches} "
            f"batch(es); largest |kbar| {largest:.4g}"
        )
    if record.output_mean_folded:
        log_line("Folded mean row into the output head")
    if record.weight_bits is not None:
        kept = f"; float: {', '.join(record.weight_float_modules)}" if record.weight_float_modules else ""
        log_line(f"{record.weight_bits}-bit per-channel weights in {record.weight_quantized_modules} module(s){kept}")
