"""Load the upstream MambaIRv2-Light inference architecture and its scan backend."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from runpy import run_path
from types import ModuleType
from unittest.mock import patch

from torch.nn.init import trunc_normal_
from torch.nn.modules.utils import _pair

_BASICSR = Path(__file__).resolve().parents[4] / "mambal" / "softmax" / "MambaIR" / "basicsr"


def _load_architecture() -> tuple[ModuleType, str]:
    arch_path = _BASICSR / "archs" / "mambairv2light_arch.py"
    if not arch_path.is_file():
        raise ImportError("Place the upstream csguoh/MambaIR tree under mambal/softmax/MambaIR")
    import einops  # Load optional dependency before the scoped upstream imports.

    try:
        from mamba_ssm.ops import selective_scan_interface as scan

        backend = "mamba_ssm"
    except (ImportError, OSError):
        from transformer_surgery.models.mambair.selective_scan import selective_scan_torch

        scan = ModuleType("mamba_ssm.ops.selective_scan_interface")
        scan.selective_scan_fn = scan.selective_scan_ref = selective_scan_torch
        backend = "torch"

    # This architecture imports two tensor helpers and the model registry.
    # Loading those dependencies directly avoids initializing BasicSR training,
    # dataset registries and unrelated CUDA architectures.
    helpers = ModuleType("basicsr.archs.arch_util")
    helpers.to_2tuple = _pair
    helpers.trunc_normal_ = trunc_normal_
    registry = ModuleType("basicsr.utils.registry")
    registry.ARCH_REGISTRY = run_path(str(_BASICSR / "utils" / "registry.py"))["ARCH_REGISTRY"]
    dependencies = {
        helpers.__name__: helpers,
        registry.__name__: registry,
        "mamba_ssm.ops.selective_scan_interface": scan,
    }
    spec = importlib.util.spec_from_file_location("_mambairv2light_upstream", arch_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load the upstream MambaIR architecture from {arch_path}")
    architecture = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, dependencies):
        spec.loader.exec_module(architecture)
    return architecture, backend


_architecture, SCAN_BACKEND = _load_architecture()
MambaIRv2Light = _architecture.MambaIRv2Light
WindowAttention = _architecture.WindowAttention


def build_mambair_lightsr(scale: int) -> MambaIRv2Light:
    """MambaIRv2 Light SR at the given upscale factor with the hyperparameters of the released
    ``mambairv2_lightSR_x{2,4}.pth`` weights (from mambal/softmax/softmax_surgery.py ``build_model``; they differ from
    the class defaults, depths (6,6,6,6) and mlp_ratio 2.0)."""
    return MambaIRv2Light(
        upscale=int(scale),
        img_size=64,
        embed_dim=48,
        d_state=8,
        depths=[5, 5, 5, 5],
        num_heads=[4, 4, 4, 4],
        window_size=16,
        inner_rank=32,
        num_tokens=64,
        convffn_kernel_size=5,
        img_range=1.0,
        mlp_ratio=1.0,
        upsampler="pixelshuffledirect",
        resi_connection="1conv",
    )


__all__ = ["MambaIRv2Light", "WindowAttention", "build_mambair_lightsr"]
