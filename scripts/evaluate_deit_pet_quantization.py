"""Evaluate the FP16, PTQ and GDNSQ checkpoints on the official Pet test split."""

from __future__ import annotations

import argparse
import math
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from transformer_surgery.cli.gdnsq import GDNSQConfig, audit_codes, load_gdnsq_checkpoint
from transformer_surgery.cli.ptq_config import PTQSurgeryConfig
from transformer_surgery.internal.reporting import write_json
from transformer_surgery.internal.util import accuracy_and_loss, set_default_device
from transformer_surgery.models.adapters import get_model_adapter, load_surgery_student_checkpoint
from transformer_surgery.ops import ptq_signed_qrange, set_inplace_eval
from transformer_surgery.ptq import load_ptq_checkpoint


MODES = ("fp16", "ptq-w8a8", "ptq-w4a4", "gdnsq-w4a4", "gdnsq-w4a8", "gdnsq-w8a4")


def _ptq_input_ranges(ranges, name, _module, _inputs, codes) -> None:
    for index, code in enumerate(codes):
        key = (name, index)
        lo, hi = code.aminmax()
        if key in ranges:
            old_lo, old_hi = ranges[key]
            lo, hi = torch.minimum(lo, old_lo), torch.maximum(hi, old_hi)
        ranges[key] = lo, hi


def _check_ptq_range(lo: torch.Tensor, hi: torch.Tensor, bits: int, name: str) -> list[int]:
    expected_lo, expected_hi = ptq_signed_qrange(bits)
    if not expected_lo <= float(lo) <= float(hi) <= expected_hi:
        raise RuntimeError(f"{name} emitted values outside its signed {bits}-bit PTQ grid")
    return [int(lo), int(hi)]


def _evaluate_ptq(checkpoint, cfg, test):
    model, record = load_ptq_checkpoint(str(checkpoint), cfg)
    ranges = {}
    report = {}
    widths = {}
    with ExitStack() as hooks:
        for wrapper in record["ptq_wrappers"]:
            name = wrapper["name"]
            node = model.get_submodule(name)
            widths[name] = wrapper["activation_bits"]
            hooks.enter_context(node.quantizer.register_forward_hook(partial(_ptq_input_ranges, ranges, name)))
            if wrapper["kind"] == "linear":
                weight = node.accumulator.weight.detach()
                if not torch.equal(weight, weight.round()):
                    raise RuntimeError(f"{name} contains non-integer PTQ weight values")
                report[name] = {"weight_code_range": _check_ptq_range(*weight.aminmax(), cfg.weight_bits, name)}
        accuracy, loss = _score(model, test)
    if {name for name, _ in ranges} != widths.keys():
        raise RuntimeError("Some selected PTQ nodes did not produce activation codes")
    for (name, index), (lo, hi) in ranges.items():
        entry = report.setdefault(name, {})
        entry.setdefault("activation_code_ranges", {})[index] = _check_ptq_range(lo, hi, widths[name], name)
    return accuracy, loss, report


def _score(model, test):
    # Use the same float32 cross-entropy for logits from each runtime dtype.
    accuracy, loss = accuracy_and_loss(model, test, lambda logits, targets: F.cross_entropy(logits.float(), targets))
    if not math.isfinite(loss):
        raise RuntimeError("The test evaluation produced a non-finite loss")
    return accuracy, loss


def _evaluate_mode(mode, fp_cfg, checkpoint_dir, test):
    if mode == "fp16":
        checkpoint = checkpoint_dir / Path(fp_cfg.fp_checkpoint).name
        model, _ = load_surgery_student_checkpoint(str(checkpoint), fp_cfg)
        accuracy, loss = _score(model, test)
        return checkpoint, accuracy, loss, {}
    method, precision = mode.split("-", 1)
    if method == "ptq":
        cfg = PTQSurgeryConfig.load(f"configs/ptq/deit_pet_fp16_{precision}.json")
        checkpoint = checkpoint_dir / Path(cfg.output).name
        accuracy, loss, report = _evaluate_ptq(checkpoint, cfg, test)
        return checkpoint, accuracy, loss, report

    checkpoint = checkpoint_dir / f"ts_gdnsq_pet_{precision}.pt"
    model, quantizers, cfg = load_gdnsq_checkpoint(checkpoint)
    if precision != f"w{cfg.weight_bits}a{cfg.activation_bits}":
        raise ValueError(f"{checkpoint} contains different bit targets than {mode}")
    for quantizer in quantizers.values():
        quantizer.audit = True
        quantizer.audit_levels = True
    accuracy, loss = _score(model, test)
    return checkpoint, accuracy, loss, audit_codes(quantizers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("artifacts/checkpoints"))
    parser.add_argument("--output", default="artifacts/metadata/deit_pet_quantization_test.json")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--data-dir", default="./data")
    args = parser.parse_args()
    cfg = GDNSQConfig(batch_size=args.batch_size, data_dir=args.data_dir)
    device = set_default_device(torch.device("cuda"))
    set_inplace_eval(False)
    _, test = get_model_adapter("deit_tiny_pet").build_loaders(cfg)
    if len(test.dataset) != 3669:
        raise RuntimeError("The official Oxford-IIIT Pet test split must have 3669 images")
    results = {}
    for mode in dict.fromkeys(args.models):
        print(f"Evaluating {mode}", flush=True)
        checkpoint, accuracy, loss, codes = _evaluate_mode(mode, cfg, args.checkpoint_dir, test)
        results[mode] = {
            "checkpoint": checkpoint.as_posix(),
            "top1": accuracy,
            "loss": loss,
            "codes_by_node": codes,
        }
        print(f"{mode}: Top-1 {accuracy:.4%}, loss {loss:.6f}", flush=True)
    if "fp16" in results:
        baseline = results["fp16"]["top1"]
        for result in results.values():
            result["top1_change_pp"] = 100 * (result["top1"] - baseline)
    write_json(args.output, {
        "dataset": "Oxford-IIIT Pet",
        "split": "test",
        "images": len(test.dataset),
        "batch_size": args.batch_size,
        "gpu": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "results": results,
    })
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
