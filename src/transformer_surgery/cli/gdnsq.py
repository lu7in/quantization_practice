"""Train and verify a GDNSQ fake-quantized DeiT-Tiny surgery checkpoint."""

from __future__ import annotations

import copy
import math
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from transformer_surgery.cli.common import RunConfig, apply_device_from_config, parse_cli_config
from transformer_surgery.internal.gdnsq import GDNSQQuantizer, prepare_deit_gdnsq, prepare_mambair_gdnsq
from transformer_surgery.internal.metrics import jeffreys_divergence_dense
from transformer_surgery.internal.reporting import log_line, metadata_path_for_checkpoint, write_json
from transformer_surgery.internal.routing import install_routers_from_state_dict
from transformer_surgery.internal.util import (
    get_device,
    maybe_surgery_cuda_autocast,
    save_model_checkpoint,
    set_seed,
    to_model_input,
)
from transformer_surgery.internal.weight_transforms import install_output_scales
from transformer_surgery.models.adapters import (
    build_surgery_student,
    get_model_adapter,
    load_surgery_student_checkpoint,
)


@dataclass
class GDNSQConfig(RunConfig):
    batch_size: int = 4
    workers: int = 0
    fp_checkpoint: str = "artifacts/checkpoints/ts_surgery_topk64_fast_fp16.pt"
    output: str = "artifacts/checkpoints/ts_gdnsq_pet_w4a4.pt"
    top_k: Optional[int] = None
    eps: Optional[float] = None
    seed: int = 0
    validation_items: int = 368
    calibration_batches: Optional[int] = None
    blocks: Optional[int] = None
    attention_products: bool = True
    initial_bits: int = 10
    weight_bits: int = 4
    activation_bits: int = 4
    convergence_steps: int = 1200
    anneal_steps: int = 300
    learning_rate: float = 3e-4
    quantizer_lr: float = 0.02
    lr_decay: float = 0.9985


@dataclass
class MambaIRGDNSQConfig(GDNSQConfig):
    scale: int = 2
    sr_download: bool = False
    train_hr: Optional[str] = None
    train_lr: Optional[str] = None
    val_hr: Optional[str] = None
    val_lr: Optional[str] = None
    max_train_items: Optional[int] = 16
    max_val_items: Optional[int] = None
    patch_size: int = 32
    train_repeat: int = 1


def _prepare(model, key, cfg):
    prepare = {"deit_tiny_pet": prepare_deit_gdnsq, "mambair_lightsr": prepare_mambair_gdnsq}[key]
    return prepare(model, attention_products=cfg.attention_products, blocks=cfg.blocks)


def _validate_config(cfg: GDNSQConfig) -> None:
    if not all(1 <= bits <= cfg.initial_bits <= 16 for bits in (cfg.weight_bits, cfg.activation_bits)):
        raise ValueError("Target bit widths must be between 1 and initial_bits, with initial_bits at most 16")
    if cfg.batch_size < 1 or cfg.validation_items < 1 or cfg.convergence_steps < 1 or cfg.anneal_steps < 1:
        raise ValueError("Batch size, validation size and both step counts must be positive")
    if cfg.calibration_batches is not None and cfg.calibration_batches < 1:
        raise ValueError("calibration_batches must be positive")
    if not 0 < cfg.learning_rate or not 0 < cfg.quantizer_lr or not 0 < cfg.lr_decay <= 1:
        raise ValueError("Learning rates must be positive and lr_decay must be in (0, 1]")
    if Path(cfg.output).resolve() == Path(cfg.fp_checkpoint).resolve():
        raise ValueError("GDNSQ output must have a different path from the FP input")


def _split_training_data(adapter, cfg: GDNSQConfig) -> tuple[DataLoader, DataLoader]:
    training, _ = adapter.build_loaders(cfg)
    ordered = adapter.build_selection_loader(cfg)
    count = len(training.dataset)
    if cfg.validation_items >= count:
        raise ValueError("validation_items must leave at least one example for calibration and training")
    indices = torch.randperm(count, generator=torch.Generator().manual_seed(cfg.seed)).tolist()
    validation = sorted(indices[:cfg.validation_items])
    training_indices = indices[cfg.validation_items:]
    settings = dict(batch_size=cfg.batch_size, num_workers=cfg.workers, pin_memory=get_device().type == "cuda")
    return (
        DataLoader(Subset(training.dataset, training_indices), shuffle=True, **settings),
        DataLoader(Subset(ordered.dataset, validation), **settings),
    )


def _separate_quantizers(quantizers: dict[str, GDNSQQuantizer]) -> tuple[list[GDNSQQuantizer], list[GDNSQQuantizer]]:
    weights = [quantizer for name, quantizer in quantizers.items() if name.endswith(".w")]
    activations = [quantizer for name, quantizer in quantizers.items() if not name.endswith(".w")]
    return weights, activations


def _widths(group: list[GDNSQQuantizer]) -> torch.Tensor:
    return torch.cat([quantizer.bit_width().flatten() for quantizer in group])


@torch.no_grad()
def _calibrate(model: nn.Module, training: DataLoader, quantizers: dict[str, GDNSQQuantizer], cfg: GDNSQConfig) -> int:
    for quantizer in quantizers.values():
        quantizer.calibrating = True
    count = 0
    for images, _ in islice(training, cfg.calibration_batches):
        model(to_model_input(images, model))
        count += images.size(0)
    for name, quantizer in quantizers.items():
        try:
            quantizer.finish_calibration(cfg.initial_bits)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
    return count


def _training_batches(loader: DataLoader):
    while True:
        yield from loader


def _train(
    student: nn.Module, teacher: nn.Module, loader: DataLoader, quantizers: dict[str, GDNSQQuantizer], cfg: GDNSQConfig
) -> list[dict]:
    weights, activations = _separate_quantizers(quantizers)
    quantizer_params = [p for q in quantizers.values() for p in q.parameters()]
    quantizer_ids = {id(parameter) for parameter in quantizer_params}
    model_params = [parameter for parameter in student.parameters() if id(parameter) not in quantizer_ids]
    optimizer = torch.optim.RAdam([
        {"params": model_params, "lr": cfg.learning_rate},
        {"params": quantizer_params, "lr": cfg.quantizer_lr},
    ])
    running_distance = torch.zeros((), device=get_device())
    teacher_dtype = next(teacher.parameters()).dtype
    total_steps = cfg.convergence_steps + cfg.anneal_steps
    super_resolution = isinstance(cfg, MambaIRGDNSQConfig)
    device = get_device()
    rng_devices = []
    if device.type == "cuda":
        rng_devices = [device.index if device.index is not None else torch.cuda.current_device()]
    history = []
    for step, (images, _) in enumerate(islice(_training_batches(loader), total_steps), 1):
        images = to_model_input(images, student)
        # MambaIR samples Gumbel routing in eval mode. Start both forwards from the same RNG state.
        shared_rng = torch.random.fork_rng(devices=rng_devices) if super_resolution else nullcontext()
        with shared_rng, torch.no_grad(), maybe_surgery_cuda_autocast(get_device(), teacher_dtype):
            target = teacher(images.to(teacher_dtype))
        logits = student(images)
        if super_resolution:
            distance = F.l1_loss(logits.float(), target.float())
        else:
            distance = jeffreys_divergence_dense(target, logits).mean()
        w_bits, a_bits = _widths(weights), _widths(activations)
        penalty = (w_bits - cfg.weight_bits).relu().mean() + (a_bits - cfg.activation_bits).relu().mean()
        # The article's lambda * n ramp stops growing once LR annealing starts.
        temperature = cfg.quantizer_lr * min(step, cfg.convergence_steps)
        loss = distance + temperature * (running_distance / max(step - 1, 1)) * penalty
        running_distance = running_distance + distance.detach()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), math.inf, error_if_nonfinite=True)
        optimizer.step()
        if step > cfg.convergence_steps:
            for group in optimizer.param_groups:
                group["lr"] *= cfg.lr_decay
        if step in (1, cfg.convergence_steps, total_steps) or step % 100 == 0:
            row = {
                "step": step,
                "teacher_l1" if super_resolution else "jeffreys": float(distance.detach()),
                "penalty": float(penalty.detach()),
                "temperature": temperature,
                "weight_bits_mean": float(w_bits.detach().mean()),
                "weight_bits_max": float(w_bits.detach().max()),
                "activation_bits_mean": float(a_bits.detach().mean()),
                "activation_bits_max": float(a_bits.detach().max()),
            }
            history.append(row)
            log_line(f"GDNSQ step {step}/{total_steps}: {row}")
    return history


def _set_hard_bits(quantizers: dict[str, GDNSQQuantizer], cfg: GDNSQConfig) -> None:
    for name, quantizer in quantizers.items():
        quantizer.hard_bits = cfg.weight_bits if name.endswith(".w") else cfg.activation_bits


def load_gdnsq_checkpoint(path: str | Path) -> tuple[nn.Module, dict[str, GDNSQQuantizer], GDNSQConfig]:
    """Restore the fixed-bit fake-quantized model on the current run device."""
    payload = torch.load(path, map_location=get_device(), weights_only=True)
    record = payload["extra"]
    key = record["surgery"]["model_key"]
    cfg_type = MambaIRGDNSQConfig if key == "mambair_lightsr" else GDNSQConfig
    cfg = cfg_type(**record["gdnsq_config"])
    state = payload["model_state_dict"]
    model, _ = build_surgery_student(record["surgery"], cfg, surgery_dtype=torch.float32)
    install_routers_from_state_dict(model, state)
    install_output_scales(model, state)
    quantizers = _prepare(model, key, cfg)
    model.to(get_device())
    model.load_state_dict(state, strict=True)
    _set_hard_bits(quantizers, cfg)
    return model.eval(), quantizers, cfg


def audit_codes(quantizers: dict[str, GDNSQQuantizer]) -> dict[str, dict]:
    report = {}
    for name, quantizer in quantizers.items():
        if quantizer.audit_range is None or quantizer.hard_bits is None:
            raise RuntimeError(f"Missing GDNSQ code audit for {name}")
        lo, hi = quantizer.audit_range
        code_min, code_max = int(lo.min()), int(hi.max())
        if code_min < 0 or code_max >= 2**quantizer.hard_bits:
            raise RuntimeError(f"{name} emitted codes outside its {quantizer.hard_bits}-bit grid")
        entry = {
            "target_bits": quantizer.hard_bits,
            "code_min": code_min,
            "code_max": code_max,
            "estimated_bits_max_before_hardening": float(quantizer.bit_width().detach().max()),
        }
        if quantizer.observed_levels is not None:
            counts = quantizer.observed_levels.sum(dim=-1)
            entry["observed_levels_per_grid_min"] = int(counts.min())
            entry["observed_levels_per_grid_max"] = int(counts.max())
        report[name] = entry
    return report


def run_gdnsq(cfg: GDNSQConfig) -> None:
    _validate_config(cfg)
    set_seed(cfg.seed)
    teacher, surgery_record = load_surgery_student_checkpoint(cfg.fp_checkpoint, cfg)
    key = surgery_record["model_key"]
    expected_key = "mambair_lightsr" if isinstance(cfg, MambaIRGDNSQConfig) else "deit_tiny_pet"
    if key != expected_key:
        raise ValueError(f"This GDNSQ entry point expects a {expected_key} surgery checkpoint")
    teacher.eval().requires_grad_(False)
    student = copy.deepcopy(teacher).float().requires_grad_(True)
    adapter = get_model_adapter(surgery_record["model_key"])
    adapter.freeze_surgery_parameters(student)
    quantizers = _prepare(student, key, cfg)
    student.to(get_device())

    train, validation = _split_training_data(adapter, cfg)
    count = _calibrate(student, train, quantizers, cfg)
    weights, activations = _separate_quantizers(quantizers)
    log_line(f"GDNSQ min-max: {count} images, {len(weights)} weight and {len(activations)} activation quantizers")
    history = _train(student, teacher, train, quantizers, cfg)

    _set_hard_bits(quantizers, cfg)
    images, _ = next(iter(validation))
    set_seed(cfg.seed)
    with torch.no_grad():
        expected = student(to_model_input(images, student))
    output = Path(cfg.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    record = {"surgery": surgery_record, "gdnsq_config": asdict(cfg)}
    with TemporaryDirectory(prefix="gdnsq-", dir=output.parent) as directory:
        temporary = Path(directory) / output.name
        save_model_checkpoint(str(temporary), student, record)
        reloaded, audited, _ = load_gdnsq_checkpoint(temporary)
        set_seed(cfg.seed)
        with torch.no_grad():
            actual = reloaded(to_model_input(images, reloaded))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for quantizer in audited.values():
            quantizer.audit = True
        primary, loss, extra_metrics = adapter.evaluate(reloaded, validation, cfg)
        if not math.isfinite(loss):
            raise RuntimeError("GDNSQ validation produced a non-finite loss")
        codes = audit_codes(audited)
        temporary.replace(output)

    meta_path = metadata_path_for_checkpoint(output)
    write_json(meta_path, {
        **record,
        "calibration_images": count,
        "train_images": len(train.dataset),
        "validation_indices_in_trainval": validation.dataset.indices,
        "history": history,
        "validation_top1" if key == "deit_tiny_pet" else "validation_psnr": primary,
        "validation_extra_metrics": extra_metrics,
        "validation_loss": loss,
        "reload_logits_match": True,
        "codes_by_quantizer": codes,
    })
    if key == "deit_tiny_pet":
        metric = f"{primary:.2%} Top-1"
    else:
        metric = f"{primary:.4f} dB PSNR, {extra_metrics['ssim']:.6f} SSIM"
    log_line(f"GDNSQ training-data holdout: {metric}, loss {loss:.4f}")
    log_line(f"Wrote {output} and {meta_path}")


def main() -> None:
    cfg = parse_cli_config(
        GDNSQConfig, description=__doc__, config_default="configs/gdnsq/deit_pet_w4a4.json"
    )
    apply_device_from_config(cfg)
    run_gdnsq(cfg)


if __name__ == "__main__":
    main()
