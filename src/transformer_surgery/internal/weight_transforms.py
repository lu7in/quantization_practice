"""
Weight transforms of a surgery student: exact folds, per-channel output scales and integer weights.

The transforms read the fold contracts of the op vocabulary (``ops.py``): every module that defines
``qkv_projections()`` or ``linear_inputs()`` declares its q/k/v rows or Linear inputs, and the model names its softmax
head with ``softmax_head()``. Nothing here names an architecture. Every fold is calibrated and applied in fp32.

Compile-time transforms (surgery, ``apply_weight_transforms``), applied right after the reference weights are copied so
tail calibration, routing and the checkpoint see the final weights. They serve every number format:

- ``fold_key_mean``: the calibrated mean key ``kbar`` is subtracted from the key rows' bias on the head dims that RoPE
  leaves unrotated (a constant added before RoPE would vary with position). Score row ``i`` changes by
  ``q_i . kbar / sqrt(d)``, a constant over the keys, so softmax, top-k, the exact tail and the router selection are
  unchanged; the scores lose their common offset. Pythia-70M blocks 3-5: largest |score| 5.6e4-1.8e5 -> 40-312.
- ``fold_output_mean``: the mean row and mean bias of the softmax head are subtracted. Every logit row changes by a
  constant, so softmax, cross-entropy and argmax are unchanged.
- ``weight_bits``: symmetric integer weights for every ``nn.Linear`` / ``nn.Conv2d`` (one scale per output channel) and
  ``nn.Embedding`` (one scale per row: a lookup, so every row keeps its own scale) outside ``weight_quant_exclude``,
  stored dequantized in the surgery dtype with scale ``max|w| / qmax`` per channel or row.

Folds that serve int8 activations only (PTQ, ``apply_ptq_folds``), applied to the float model before calibration:

- ``fold_qk_balance``: ``q_d -> alpha_d q_d``, ``k_d -> k_d / alpha_d`` in every head dimension with
  ``alpha_d = sqrt(max|k_d| / max|q_d|)`` (one alpha per RoPE pair, so the rotation commutes), folded into the query
  and key rows. Every product ``q . k`` is unchanged; q and k get equal per-dimension ranges under one int8 scale.
- ``fold_linear_split_alpha``: the Linear input split (SmoothQuant). For every declared Linear input, per channel
  ``c``, ``s_c = max|X_c|^alpha / max|W_:,c|^(1-alpha)``; the Linear input columns are multiplied by ``s`` and the
  producer's output divided by it. A per-input-channel activation scale cannot factor out of an integer matmul; the
  split gives the input channels balanced ranges under one per-tensor scale instead. The producer absorbs ``1/s``
  exactly when it is affine: a LayerNorm (gamma, beta), an attention op (its v rows: the output channel is linear in
  v), or a Linear (its output rows). A nonlinear producer matching ``per_layer_ops`` (ops whose output quantizer cannot
  scale per channel) gets a per-channel output scale (buffer ``output_channel_scale`` plus a forward hook, a fixed
  Mul that PTQ leaves in float); other nonlinear producers are left to a per-channel output quantizer.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from transformer_surgery.internal.calibration import calibration_batch_indices, run_hooked
from transformer_surgery.internal.reporting import log_line
from transformer_surgery.internal.util import get_surgery_dtype, matches_ops, set_surgery_dtype
from transformer_surgery.ops import LinearInput, QKVProjection, RewrittenLayerNorm

if TYPE_CHECKING:
    from transformer_surgery.cli.ptq_config import PTQSurgeryConfig
    from transformer_surgery.cli.surgery_config import SurgeryConfig

OUTPUT_SCALE = "output_channel_scale"


def _contracts(model: nn.Module, method: str) -> List[Any]:
    out: List[Any] = []
    for m in model.modules():
        fn = getattr(m, method, None)
        if callable(fn):
            out.extend(fn())
    return out


def find_qkv_projections(model: nn.Module) -> List[QKVProjection]:
    return _contracts(model, "qkv_projections")


def find_linear_inputs(model: nn.Module) -> List[LinearInput]:
    return _contracts(model, "linear_inputs")


def find_softmax_head(model: nn.Module) -> Optional[nn.Linear]:
    fn = getattr(model, "softmax_head", None)
    return fn() if callable(fn) else None


def _scale_output(module: nn.Module, _args: Any, out: torch.Tensor) -> torch.Tensor:
    return out * getattr(module, OUTPUT_SCALE).to(dtype=out.dtype)


def attach_output_scale(module: nn.Module, scale: torch.Tensor) -> None:
    """Multiply ``module``'s output by a fixed per-channel ``scale`` (last dim): a buffer plus a forward hook."""
    if hasattr(module, OUTPUT_SCALE):
        getattr(module, OUTPUT_SCALE).copy_(scale)
        return
    module.register_buffer(OUTPUT_SCALE, scale.detach().clone())
    module.register_forward_hook(_scale_output)


def install_output_scales(model: nn.Module, state_dict: Mapping[str, torch.Tensor]) -> None:
    """Attach empty output scales where a checkpoint holds them, before ``load_state_dict``."""
    for key, value in state_dict.items():
        if key == OUTPUT_SCALE or key.endswith("." + OUTPUT_SCALE):
            attach_output_scale(model.get_submodule(key[: -len(OUTPUT_SCALE)].rstrip(".")), torch.ones_like(value))


@dataclass
class WeightTransforms:
    """Compile-time weight transforms of a surgery student (metadata ``calibration`` keys)."""

    fold_batches: Optional[int] = None
    # Norm of the folded mean key (unrotated dims) per score node and head.
    key_mean_norm_by_node: Dict[str, List[float]] = field(default_factory=dict)
    output_mean_folded: bool = False
    weight_bits: Optional[int] = None
    weight_quantized_modules: int = 0
    weight_float_modules: List[str] = field(default_factory=list)


@dataclass
class PTQFolds:
    """Folds of a PTQ run that serve int8 activations only (PTQ metadata ``folds``)."""

    fold_batches: Optional[int] = None
    # [min, max] of the q/k balance alpha per score node.
    qk_balance_alpha_range_by_node: Dict[str, List[float]] = field(default_factory=dict)
    linear_split_alpha: Optional[float] = None
    # [min, max] of the split scale s per Linear, and how its producer absorbed 1/s.
    linear_split_scale_range: Dict[str, List[float]] = field(default_factory=dict)
    linear_split_producer: Dict[str, str] = field(default_factory=dict)
    # The float model with these folds, in its own dtype (the folded weights are rounded to it once).
    fp_val_acc: Optional[float] = None
    fp_val_loss: Optional[float] = None


def _check_finite(name: str, what: str, t: torch.Tensor) -> None:
    if not torch.isfinite(t).all():
        raise ValueError(f"{what} of {name} is not finite; calibrate the folds in fp32")


def _scale_rows(linear: nn.Linear, rows: torch.Tensor, factor: torch.Tensor) -> None:
    """Multiply output ``rows`` of ``linear`` (weight and bias) by ``factor`` of the same shape."""
    rows = rows.to(linear.weight.device)
    w = linear.weight
    w[rows] = (w[rows].double() * factor.unsqueeze(-1)).to(w.dtype)
    if linear.bias is not None:
        b = linear.bias
        b[rows] = (b[rows].double() * factor).to(b.dtype)


@torch.no_grad()
def fold_key_mean(
    model: nn.Module, projections: Sequence[QKVProjection], loader: Any, batch_indices: Sequence[int]
) -> Dict[str, List[float]]:
    """Fold the mean key of each score node into its key bias; returns the folded norms per node."""
    names = {m: n for n, m in model.named_modules()}
    projections = [p for p in projections if p.dot is not None]
    sums: Dict[int, torch.Tensor] = {}
    counts: Dict[int, int] = {}

    def observe(i: int):
        def pre(_m: nn.Module, args: Any) -> None:
            k = args[1].detach().double()  # [B, H, N, D]
            sums[i] = sums.get(i, 0) + k.sum((0, 2))
            counts[i] = counts.get(i, 0) + k.shape[0] * k.shape[2]

        return pre

    run_hooked(model, loader, batch_indices, [p.dot.register_forward_pre_hook(observe(i)) for i, p in enumerate(projections)])
    norms: Dict[str, List[float]] = {}
    for i, p in enumerate(projections):
        if i not in sums:
            continue  # the node never scored keys (e.g. uniform attention)
        bias = p.linear.bias
        if bias is None:
            raise ValueError(f"fold_key_mean needs a key bias on {names[p.linear]}")
        kbar = (sums[i] / counts[i])[:, p.rotary_ndims:]
        _check_finite(names[p.dot], "mean key", kbar)
        rows = p.k_index[:, p.rotary_ndims:].to(bias.device)
        bias[rows] = (bias[rows].double() - kbar).to(bias.dtype)
        norms[names[p.dot]] = kbar.norm(dim=-1).tolist()
    return norms


@torch.no_grad()
def fold_qk_balance(
    model: nn.Module, projections: Sequence[QKVProjection], loader: Any, batch_indices: Sequence[int]
) -> Dict[str, List[float]]:
    """Fold ``alpha_d = sqrt(max|k_d| / max|q_d|)`` into the query (times) and key (divided) rows of each score node;
    returns the alpha range per node."""
    names = {m: n for n, m in model.named_modules()}
    projections = [p for p in projections if p.dot is not None]
    q_max: Dict[int, torch.Tensor] = {}
    k_max: Dict[int, torch.Tensor] = {}

    def observe(i: int):
        def pre(_m: nn.Module, args: Any) -> None:
            for store, t in ((q_max, args[0]), (k_max, args[1])):
                m = t.detach().abs().amax((0, 2)).double()  # [H, D]
                store[i] = m if i not in store else torch.maximum(store[i], m)

        return pre

    run_hooked(model, loader, batch_indices, [p.dot.register_forward_pre_hook(observe(i)) for i, p in enumerate(projections)])
    ranges: Dict[str, List[float]] = {}
    for i, p in enumerate(projections):
        if i not in q_max:
            continue
        q, k, rd = q_max[i].clone(), k_max[i].clone(), p.rotary_ndims
        _check_finite(names[p.dot], "q/k range", torch.stack((q, k)))
        for t in (q, k):  # one value per RoPE pair (i, i + rd/2)
            pair = torch.maximum(t[:, : rd // 2], t[:, rd // 2: rd])
            t[:, : rd // 2], t[:, rd // 2: rd] = pair, pair
        alpha = torch.where((q > 0) & (k > 0), (k / q.clamp_min(1e-30)).sqrt(), torch.ones_like(q)).clamp(1e-4, 1e4)
        _scale_rows(p.linear, p.q_index, alpha)
        _scale_rows(p.linear, p.k_index, 1.0 / alpha)
        ranges[names[p.dot]] = [float(alpha.min()), float(alpha.max())]
    return ranges


@torch.no_grad()
def fold_output_mean(head: nn.Linear) -> None:
    """Subtract the mean row and mean bias of a softmax output head."""
    w = head.weight.double()
    head.weight.copy_(w - w.mean(0, keepdim=True))
    if head.bias is not None:
        b = head.bias.double()
        head.bias.copy_(b - b.mean())


@torch.no_grad()
def fold_linear_split(
    model: nn.Module,
    edges: Sequence[LinearInput],
    projections: Sequence[QKVProjection],
    loader: Any,
    batch_indices: Sequence[int],
    alpha: float,
    per_layer_ops: Sequence[str],
) -> Tuple[Dict[str, List[float]], Dict[str, str]]:
    """The Linear input split for every declared Linear input; Linear layers that read one producer share its ``s``.
    Returns the range of ``s`` and the way the producer absorbed ``1/s``, per Linear."""
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError(f"fold_linear_split_alpha must be in [0, 1] or null, got {alpha!r}")
    names = {m: n for n, m in model.named_modules()}
    by_op = {p.op: p for p in projections}
    groups: Dict[nn.Module, List[nn.Linear]] = {}
    for e in edges:
        groups.setdefault(e.producer, []).append(e.linear)
    producers = list(groups)
    x_max: Dict[int, torch.Tensor] = {}

    def observe(i: int):
        def pre(_m: nn.Module, args: Any) -> None:
            x = args[0].detach()
            m = x.abs().reshape(-1, x.shape[-1]).amax(0).double()
            x_max[i] = m if i not in x_max else torch.maximum(x_max[i], m)

        return pre

    run_hooked(model, loader, batch_indices,
               [groups[p][0].register_forward_pre_hook(observe(i)) for i, p in enumerate(producers)])
    ranges: Dict[str, List[float]] = {}
    how: Dict[str, str] = {}
    for i, producer in enumerate(producers):
        linears = groups[producer]
        if i not in x_max:
            continue
        _check_finite(names[linears[0]], "input range", x_max[i])
        w_max = torch.stack([lin.weight.detach().abs().amax(0).double() for lin in linears]).amax(0)
        valid = (x_max[i] > 0) & (w_max > 0)
        s = torch.where(valid, x_max[i].pow(alpha) / w_max.pow(1.0 - alpha).clamp_min(1e-30), torch.ones_like(w_max))
        s = s.clamp(1e-4, 1e4)
        if isinstance(producer, (RewrittenLayerNorm, nn.LayerNorm)):
            affine = getattr(producer, "affine", producer)
            affine.weight.copy_((affine.weight.double() / s).to(affine.weight.dtype))
            affine.bias.copy_((affine.bias.double() / s).to(affine.bias.dtype))
            absorbed = "LayerNorm gamma, beta"
        elif producer in by_op:
            p = by_op[producer]
            _scale_rows(p.linear, p.v_index, (1.0 / s).view(p.v_index.shape))
            absorbed = f"v rows of {names[p.linear]}"
        elif isinstance(producer, nn.Linear):
            _scale_rows(producer, torch.arange(producer.out_features), 1.0 / s)
            absorbed = "Linear output rows"
        elif matches_ops(model, names[producer], per_layer_ops):
            attach_output_scale(producer, (1.0 / s).float())
            absorbed = "output scale node"
        else:
            for lin in linears:
                how[names[lin]] = f"skipped: {type(producer).__name__} scales its output per channel"
            continue
        for lin in linears:
            lin.weight.copy_((lin.weight.double() * s).to(lin.weight.dtype))
            ranges[names[lin]] = [float(s.min()), float(s.max())]
            how[names[lin]] = absorbed
    return ranges, how


@torch.no_grad()
def quantize_weights(model: nn.Module, bits: int, exclude: Sequence[str]) -> Tuple[int, List[str]]:
    """Symmetric ``bits``-bit weights, one scale per dim-0 slice (Linear / Conv2d output channel, Embedding row), for
    every module not named in ``exclude``; returns the quantized count and the names kept in float."""
    if int(bits) < 2:
        raise ValueError(f"weight_bits must be >= 2 or null, got {bits!r}")
    count, kept = 0, []
    for name, m in model.named_modules():
        if not isinstance(m, (nn.Linear, nn.Conv2d, nn.Embedding)):
            continue
        if any((s := pattern.strip()) and s in name for pattern in exclude):
            kept.append(name)
            continue
        m.weight.copy_(quantize_per_dim0(m.weight, bits))
        count += 1
    return count, kept


@torch.no_grad()
def quantize_per_dim0(weight: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric ``bits``-bit values of ``weight`` with one scale per dim-0 slice (output channel or table row)."""
    qmax = 2 ** (int(bits) - 1) - 1
    w = weight.float()
    scale = (w.abs().amax(dim=tuple(range(1, w.dim())), keepdim=True) / qmax).clamp_min(torch.finfo(w.dtype).tiny)
    return torch.clamp(torch.round(w / scale), -qmax, qmax) * scale


@contextmanager
def _fp32_calibration():
    """Calibrate folds in fp32 without autocast, as the weights are folded: before the key fold, fp16 scores overflow."""
    surgery_dtype = get_surgery_dtype()
    set_surgery_dtype(torch.float32)
    try:
        yield
    finally:
        set_surgery_dtype(surgery_dtype)


def apply_weight_transforms(model: nn.Module, loader: Any, cfg: "SurgeryConfig") -> Optional[WeightTransforms]:
    """Compile-time transforms in order (key fold, output fold, integer weights); None when none is set."""
    if not (cfg.fold_key_mean or cfg.fold_output_mean or cfg.weight_bits is not None):
        return None
    record = WeightTransforms(weight_bits=cfg.weight_bits)
    if cfg.fold_key_mean:
        batches = calibration_batch_indices(len(loader), cfg.fold_calibration_batches)
        record.fold_batches = len(batches)
        with _fp32_calibration():
            record.key_mean_norm_by_node = fold_key_mean(model, find_qkv_projections(model), loader, batches)
    if cfg.fold_output_mean:
        head = find_softmax_head(model)
        if head is None:
            raise ValueError(f"fold_output_mean: {type(model).__name__} declares no softmax head")
        fold_output_mean(head)
        record.output_mean_folded = True
    if cfg.weight_bits is not None:
        record.weight_quantized_modules, record.weight_float_modules = quantize_weights(
            model, cfg.weight_bits, cfg.weight_quant_exclude
        )
    return record


def apply_ptq_folds(model: nn.Module, loader: Any, cfg: "PTQSurgeryConfig") -> Optional[PTQFolds]:
    """The int8-activation folds of a PTQ run in order (q/k balance, Linear input split) on an fp32 model; None when
    none is set."""
    if not (cfg.fold_qk_balance or cfg.fold_linear_split_alpha is not None):
        return None
    batches = calibration_batch_indices(len(loader), cfg.fold_calibration_batches)
    record = PTQFolds(fold_batches=len(batches), linear_split_alpha=cfg.fold_linear_split_alpha)
    with _fp32_calibration():
        if cfg.fold_qk_balance:
            record.qk_balance_alpha_range_by_node = fold_qk_balance(model, find_qkv_projections(model), loader, batches)
        if cfg.fold_linear_split_alpha is not None:
            record.linear_split_scale_range, record.linear_split_producer = fold_linear_split(
                model, find_linear_inputs(model), find_qkv_projections(model), loader, batches,
                cfg.fold_linear_split_alpha, cfg.per_layer_ops,
            )
    return record


def log_weight_transforms(record: WeightTransforms) -> None:
    if record.key_mean_norm_by_node:
        largest = max(max(v) for v in record.key_mean_norm_by_node.values())
        log_line(
            f"Folded mean key into {len(record.key_mean_norm_by_node)} key bias(es) over {record.fold_batches} "
            f"batch(es); largest |kbar| {largest:.4g}"
        )
    if record.output_mean_folded:
        log_line("Folded mean row into the softmax head")
    if record.weight_bits is not None:
        kept = f"; float: {', '.join(record.weight_float_modules)}" if record.weight_float_modules else ""
        log_line(f"{record.weight_bits}-bit per-channel weights in {record.weight_quantized_modules} module(s){kept}")


def log_ptq_folds(record: PTQFolds) -> None:
    if record.qk_balance_alpha_range_by_node:
        lo = min(v[0] for v in record.qk_balance_alpha_range_by_node.values())
        hi = max(v[1] for v in record.qk_balance_alpha_range_by_node.values())
        log_line(f"Folded q/k balance into {len(record.qk_balance_alpha_range_by_node)} score node(s); alpha {lo:.3g}..{hi:.3g}")
    if record.linear_split_producer:
        tally: Dict[str, int] = {}
        for absorbed in record.linear_split_producer.values():
            kind = absorbed.split(" of ")[0]
            tally[kind] = tally.get(kind, 0) + 1
        lo = min((v[0] for v in record.linear_split_scale_range.values()), default=1.0)
        hi = max((v[1] for v in record.linear_split_scale_range.values()), default=1.0)
        log_line(
            f"Linear input split (alpha {record.linear_split_alpha:g}) on {len(record.linear_split_producer)} Linear(s), "
            f"s {lo:.3g}..{hi:.3g}: " + ", ".join(f"{k} x{c}" for k, c in tally.items())
        )
