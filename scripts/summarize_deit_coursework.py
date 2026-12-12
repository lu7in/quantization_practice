"""Plot GDNSQ training bit widths and measure DeiT block-level sensitivity."""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from statistics import mean

import matplotlib
import torch
from torch import nn

from transformer_surgery.cli.gdnsq import MambaIRGDNSQConfig, _split_training_data, load_gdnsq_checkpoint
from transformer_surgery.internal.reporting import write_json
from transformer_surgery.internal.util import set_default_device, set_seed
from transformer_surgery.models.adapters import get_model_adapter

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def plot_bit_widths(history, output, title="DeiT-Tiny · GDNSQ W4A4"):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), sharey=True, layout="constrained")
    x = [row["step"] for row in history]
    for ax, operand in zip(axes, ("weight", "activation")):
        ax.plot(x, [row[f"{operand}_bits_mean"] for row in history], label="Mean", color="#1B5777", linewidth=2)
        ax.plot(x, [row[f"{operand}_bits_max"] for row in history], label="Maximum", color="#A24623", linewidth=2)
        ax.axhline(4, color="#555555", linewidth=1, linestyle="--", label="W4A4 target")
        ax.set_title("Weights" if operand == "weight" else "Activations", loc="left")
        ax.set_xlabel("Training step")
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Estimated bit width (bits)")
    axes[1].legend(loc="upper right", frameon=False)
    fig.suptitle(title)
    fig.savefig(output, dpi=220)
    plt.close(fig)


@contextmanager
def restore_float_operands(model, quantizers, prefix):
    group = {name: q for name, q in quantizers.items() if name.startswith(prefix)}
    if not group:
        raise ValueError(f"No quantizers found for {prefix}")
    for name in group:
        model.set_submodule(name, nn.Identity())
    try:
        yield
    finally:
        for name, quantizer in group.items():
            model.set_submodule(name, quantizer)


def sensitivity(checkpoint, expected_indices):
    model, quantizers, cfg = load_gdnsq_checkpoint(checkpoint)
    cfg.batch_size = 16
    adapter = get_model_adapter("deit_tiny_pet")
    _, val = _split_training_data(adapter, cfg)
    if val.dataset.indices != expected_indices:
        raise RuntimeError("The holdout split differs from the recorded GDNSQ training split")
    baseline, _, _ = adapter.evaluate(model, val, cfg)
    results = []
    for index in range(len(model.blocks)):
        with restore_float_operands(model, quantizers, f"blocks.{index}."):
            top1, _, _ = adapter.evaluate(model, val, cfg)
        change = 100 * (top1 - baseline)
        results.append({"block_one_based": index + 1, "top1": top1, "change_pp": change})
        print(f"Block {index + 1:2d}: {top1:.2%}, {change:+.2f} pp", flush=True)
    return {"holdout_images": len(val.dataset), "gdnsq_top1": baseline, "restore_one_block": results}


def mambair_sensitivity(training_record):
    cfg = MambaIRGDNSQConfig.load("configs/gdnsq/mambair_x2_w4a4.json")
    model, quantizers, _ = load_gdnsq_checkpoint(cfg.output)
    adapter = get_model_adapter("mambair_lightsr")
    _, val = _split_training_data(adapter, cfg)
    if val.dataset.indices != training_record["validation_indices_in_trainval"]:
        raise RuntimeError("The MambaIR holdout differs from the recorded training split")
    seeds = (0, 1, 2)

    def measure():
        scores = []
        for seed in seeds:
            set_seed(seed)
            psnr, _, _ = adapter.evaluate(model, val, cfg)
            scores.append(psnr)
        return mean(scores)

    baseline = measure()
    results = []
    for index in range(len(model.net.layers)):
        with restore_float_operands(model, quantizers, f"net.layers.{index}."):
            psnr = measure()
        results.append({"group_one_based": index + 1, "psnr_db": psnr, "change_db": psnr - baseline})
        print(f"MambaIR group {index + 1}: {psnr:.4f} dB, {psnr - baseline:+.4f} dB", flush=True)
    return {"holdout_patches": len(val.dataset), "seeds": seeds, "gdnsq_psnr_db": baseline,
            "restore_one_group": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/coursework"))
    parser.add_argument("--deit-history", type=Path, default=Path("results/ts_gdnsq_pet_w4a4.json"))
    parser.add_argument("--mambair-history", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    record = json.loads(args.deit_history.read_text(encoding="utf-8"))
    plot_bit_widths(record["history"], args.output_dir / "deit_gdnsq_bitwidth.png")
    if args.mambair_history:
        record_sr = json.loads(args.mambair_history.read_text(encoding="utf-8"))
        plot_bit_widths(record_sr["history"], args.output_dir / "mambair_gdnsq_bitwidth.png",
                        title="MambaIRv2-Light ×2 · GDNSQ W4A4")
    set_default_device(torch.device("cuda"))
    results = sensitivity(
        record["gdnsq_config"]["output"], record["validation_indices_in_trainval"]
    )
    write_json(str(args.output_dir / "deit_block_sensitivity.json"), results)
    if args.mambair_history:
        write_json(str(args.output_dir / "mambair_group_sensitivity.json"), mambair_sensitivity(record_sr))


if __name__ == "__main__":
    main()
