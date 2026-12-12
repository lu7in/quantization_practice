"""Compare prepared FP16 and quantized MambaIRv2-Light ×2 on full Set5 images."""

from __future__ import annotations

import argparse
import math
from statistics import mean, stdev

import torch
from torch.utils.data import DataLoader

from transformer_surgery.cli.common import apply_device_from_config
from transformer_surgery.cli.gdnsq import MambaIRGDNSQConfig, audit_codes, load_gdnsq_checkpoint
from transformer_surgery.internal.reporting import write_json
from transformer_surgery.internal.util import set_seed
from transformer_surgery.models.adapters import get_model_adapter, load_surgery_student_checkpoint
from transformer_surgery.models.mambair.arch import SCAN_BACKEND
from transformer_surgery.models.mambair.download import default_sr_paths
from transformer_surgery.models.mambair.loaders import PairedSRDataset
from transformer_surgery.ptq import load_ptq_checkpoint


def _evaluate(adapter, model, loader, cfg, seeds):
    trials = []
    for seed in seeds:
        set_seed(seed)
        psnr, l1, extra = adapter.evaluate(model, loader, cfg)
        trial = {"seed": seed, "psnr_db": psnr, "ssim": extra["ssim"], "l1": l1}
        if not all(math.isfinite(value) for value in trial.values()):
            raise RuntimeError("Non-finite MambaIR test metric")
        trials.append(trial)
        print(f"seed={seed}: PSNR {psnr:.4f} dB · SSIM {extra['ssim']:.6f}", flush=True)
    return {
        "trials": trials,
        "psnr_mean_db": mean(trial["psnr_db"] for trial in trials),
        "psnr_std_db": stdev(trial["psnr_db"] for trial in trials),
        "ssim_mean": mean(trial["ssim"] for trial in trials),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/gdnsq/mambair_x2_w4a4.json")
    parser.add_argument("--ptq-checkpoint")
    parser.add_argument("--output", default="artifacts/metadata/mambair_x2_quantization_set5.json")
    args = parser.parse_args()
    cfg = MambaIRGDNSQConfig.load(args.config)
    apply_device_from_config(cfg)
    adapter = get_model_adapter("mambair_lightsr")
    paths = default_sr_paths(cfg.data_dir, cfg.scale)
    pairs = PairedSRDataset(cfg.val_hr or paths["val_hr"], cfg.val_lr or paths["val_lr"], cfg.scale, train=False)
    test = DataLoader(pairs, batch_size=1, num_workers=cfg.workers)
    if len(test.dataset) != 5:
        raise RuntimeError("Expected five paired images for the Set5 benchmark")
    seeds = (0, 1, 2)  # The upstream router samples Gumbel noise in eval mode.
    candidates = [("fp16", cfg.fp_checkpoint, load_surgery_student_checkpoint)]
    if args.ptq_checkpoint:
        candidates.append(("ptq-w8a8", args.ptq_checkpoint, load_ptq_checkpoint))

    results = {}
    for name, checkpoint, load in candidates:
        print(f"Evaluating {name}", flush=True)
        model, _ = load(checkpoint, cfg)
        results[name] = {"checkpoint": checkpoint, **_evaluate(adapter, model, test, cfg, seeds)}
        del model

    name = f"gdnsq-w{cfg.weight_bits}a{cfg.activation_bits}"
    print(f"Evaluating {name}", flush=True)
    model, quantizers, training_cfg = load_gdnsq_checkpoint(cfg.output)
    if (cfg.weight_bits, cfg.activation_bits, cfg.scale) != (
        training_cfg.weight_bits, training_cfg.activation_bits, training_cfg.scale
    ):
        raise ValueError("Evaluation config and saved GDNSQ model differ")
    for quantizer in quantizers.values():
        quantizer.audit = True
        quantizer.audit_levels = True
    summary = _evaluate(adapter, model, test, cfg, seeds)
    results[name] = {"checkpoint": cfg.output, **summary, "codes_by_quantizer": audit_codes(quantizers)}
    baseline = results["fp16"]
    for result in results.values():
        result["psnr_change_db"] = result["psnr_mean_db"] - baseline["psnr_mean_db"]
        result["ssim_change"] = result["ssim_mean"] - baseline["ssim_mean"]
    write_json(args.output, {
        "dataset": "Set5",
        "images": len(test.dataset),
        "scale": cfg.scale,
        "scan_backend": SCAN_BACKEND,
        "torch_version": torch.__version__,
        "results": results,
    })
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
