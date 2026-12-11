"""Differentiable rounding noise and quantized operands for fast DeiT-Tiny."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer_surgery.models.deit_tiny.surgery_model import DeiTTinySurgeryModel
from transformer_surgery.ops import PairwiseDotBySquare, SparseWeightedSumBySquare


class _RoundingNoise(torch.autograd.Function):
    @staticmethod
    def forward(ctx, codes: torch.Tensor, coordinate: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        ctx.scale_shape = scale.shape
        return scale * (codes - coordinate)

    @staticmethod
    def backward(ctx, gradient: torch.Tensor):
        # Eq. 13 of Salishev and Akhremchik (2025). Input gradients follow the clamp.
        sign = torch.empty_like(gradient).bernoulli_(0.5).sub_(0.5)
        return None, None, (gradient * sign).sum_to_size(ctx.scale_shape)


class GDNSQQuantizer(nn.Module):
    """Per-tensor or per-output-channel affine fake quantization."""

    def __init__(self, channels: int | None = None) -> None:
        super().__init__()
        shape = () if channels is None else (channels, 1)
        self.lower_offset = nn.Parameter(torch.zeros(shape))
        self.log_span = nn.Parameter(torch.zeros(shape))
        self.log_scale = nn.Parameter(torch.zeros(shape))
        self.register_buffer("base_lower", torch.zeros(shape))
        self.register_buffer("base_span", torch.ones(shape))
        self.register_buffer("observed_min", torch.full(shape, math.inf), persistent=False)
        self.register_buffer("observed_max", torch.full(shape, -math.inf), persistent=False)
        self.calibrating = False
        self.hard_bits: int | None = None
        self.audit_range: tuple[torch.Tensor, torch.Tensor] | None = None
        self.audit = False
        self.audit_levels = False
        self.observed_levels: torch.Tensor | None = None
        self.channels = channels

    def _minmax(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.channels is None:
            return x.aminmax()
        lo, hi = x.aminmax(dim=1, keepdim=True)
        return lo, hi

    @torch.no_grad()
    def finish_calibration(self, bits: int) -> None:
        if not torch.isfinite(torch.stack((self.observed_min, self.observed_max))).all():
            raise ValueError("GDNSQ calibration requires finite observations at every selected operand")
        span = (self.observed_max - self.observed_min).clamp_min(1e-8)
        self.base_lower.copy_(self.observed_min)
        self.base_span.copy_(span)
        self.log_span.copy_(span.log2())
        self.log_scale.copy_((span / (2**bits - 1)).log2())
        self.calibrating = False

    def bit_width(self) -> torch.Tensor:
        return F.softplus((self.log_span - self.log_scale) * math.log(2.0)) / math.log(2.0)

    def _observe_codes(self, codes: torch.Tensor) -> None:
        lo, hi = self._minmax(codes)
        if self.audit_range is not None:
            prev_lo, prev_hi = self.audit_range
            lo, hi = torch.minimum(lo, prev_lo), torch.maximum(hi, prev_hi)
        self.audit_range = lo, hi
        if not self.audit_levels or self.hard_bits is None:
            return
        levels = 2**self.hard_bits
        if self.channels is None:
            occupied = torch.histc(codes, bins=levels, min=0, max=levels - 1) > 0
            if self.observed_levels is not None:
                occupied = occupied | self.observed_levels
        else:
            # The weight tensor is fixed across inference batches.
            if self.observed_levels is not None:
                return
            occupied = codes.new_zeros((self.channels, levels), dtype=torch.bool)
            occupied.scatter_(1, codes.to(torch.long), True)
        self.observed_levels = occupied

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.calibrating:
            lo, hi = self._minmax(x.detach())
            self.observed_min.copy_(torch.minimum(self.observed_min, lo))
            self.observed_max.copy_(torch.maximum(self.observed_max, hi))
            return x

        span = self.log_span.exp2()
        scale = self.log_scale.exp2()
        if self.hard_bits is not None:
            limit = 2**self.hard_bits - 1
            scale = torch.maximum(scale, span / limit)
        lower = self.base_lower + self.base_span * self.lower_offset
        clipped = torch.clamp(x.float() - lower, min=torch.zeros_like(span), max=span)
        coordinate = clipped.detach() / scale.detach()
        codes = (coordinate + 0.5).floor()
        if self.hard_bits is not None:
            codes = codes.clamp_max(limit)
        if self.audit:
            self._observe_codes(codes)
        if torch.is_grad_enabled() and self.hard_bits is None:
            rounded = clipped + _RoundingNoise.apply(codes, coordinate, scale)
        else:
            rounded = codes * scale
        return (lower + rounded).to(x.dtype)


class _QuantizedLinear(nn.Module):
    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias
        self.w = GDNSQQuantizer(linear.out_features)
        self.a = GDNSQQuantizer()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(self.a(x), self.w(self.weight), self.bias)


class _QuantizedAttentionProduct(nn.Module):
    def __init__(self, product: nn.Module) -> None:
        super().__init__()
        self.product = product
        self.a = GDNSQQuantizer()
        self.b = GDNSQQuantizer()

    def forward(self, a: torch.Tensor, b: torch.Tensor, v: torch.Tensor | None = None) -> torch.Tensor:
        if v is None:
            return self.product(self.a(a), self.b(b))
        # The sparse mix gathers V by integer indices. Quantizing V before the gather
        # keeps the same tensor-wide grid without materializing quantizer intermediates per query.
        return self.product(self.a(a), b, self.b(v))


def prepare_deit_gdnsq(
    model: DeiTTinySurgeryModel, *, attention_products: bool, blocks: int | None = None
) -> dict[str, GDNSQQuantizer]:
    """Wrap the four internal linears and optionally both attention products of each selected block."""
    if not isinstance(model, DeiTTinySurgeryModel):
        raise ValueError("This GDNSQ stage supports a DeiT-Tiny surgery checkpoint")
    if blocks is not None and not 1 <= blocks <= len(model.blocks):
        raise ValueError("blocks must be between 1 and the DeiT-Tiny depth")
    for block in model.blocks[:blocks]:
        attn = block.attn
        attn.qkv = _QuantizedLinear(attn.qkv)
        attn.proj = _QuantizedLinear(attn.proj)
        block.mlp.fc1 = _QuantizedLinear(block.mlp.fc1)
        block.mlp.fc2 = _QuantizedLinear(block.mlp.fc2)
        if attention_products:
            if (
                not isinstance(getattr(attn, "dot", None), PairwiseDotBySquare)
                or not isinstance(getattr(attn, "sparse_mix", None), SparseWeightedSumBySquare)
                or not attn.dot.allow_matmul
                or not attn.sparse_mix.allow_matmul
                or attn.router is not None
            ):
                raise ValueError("Attention GDNSQ requires the fast top-k graph without a support router")
            attn.dot.qk_matmul = _QuantizedAttentionProduct(attn.dot.qk_matmul)
            attn.sparse_mix = _QuantizedAttentionProduct(attn.sparse_mix)
    return {name: module for name, module in model.named_modules() if isinstance(module, GDNSQQuantizer)}


def prepare_mambair_gdnsq(
    model: nn.Module, *, attention_products: bool, blocks: int | None = None
) -> dict[str, GDNSQQuantizer]:
    """Quantize the window attention and gated-MLP linear operands of MambaIR."""
    layers = model.qkv_projections()
    chosen = len(layers) if blocks is None else blocks
    if not 1 <= chosen <= len(layers):
        raise ValueError("blocks must be between 1 and the number of MambaIR attention layers")
    layer_paths = {id(module): name for name, module in model.named_modules()}
    for qkv in layers[:chosen]:
        attn = qkv.op
        path = layer_paths[id(attn)].rsplit(".", 1)[0]
        layer = model.get_submodule(path)
        for name in ("wqkv", "convffn1.fc1", "convffn1.fc2", "convffn2.fc1", "convffn2.fc2"):
            layer.set_submodule(name, _QuantizedLinear(layer.get_submodule(name)))
        attn.proj = _QuantizedLinear(attn.proj)
        if attention_products:
            if (
                not isinstance(attn.dot, PairwiseDotBySquare)
                or not isinstance(getattr(attn, "sparse_mix", None), SparseWeightedSumBySquare)
                or not attn.dot.allow_matmul
                or not attn.sparse_mix.allow_matmul
            ):
                raise ValueError("Attention GDNSQ requires the MambaIR fast attention graph")
            attn.dot.qk_matmul = _QuantizedAttentionProduct(attn.dot.qk_matmul)
            attn.sparse_mix = _QuantizedAttentionProduct(attn.sparse_mix)
    return {name: module for name, module in model.named_modules() if isinstance(module, GDNSQQuantizer)}
