# GDNSQ experiments on DeiT-Tiny and MambaIRv2-Light

Run from the repository root after [setting up the environment](../README.md#повторить-оценку-готовых-моделей).
The Pet reference checkpoint is included. The following commands rebuild the
FP16 checkpoint and train GDNSQ W4A4.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m transformer_surgery.cli.surgery --config configs/surgery/topk64_fast_fp16.json
& $python -m transformer_surgery.cli.gdnsq --config configs/gdnsq/deit_pet_w4a4.json
```

To retrain the Pet reference classifier from its ImageNet initialization, run
`& $python -m transformer_surgery.cli.pretrain_pet --config configs/pretrain/pet_deit_tiny.json`.

The runner takes its min–max observations and training batches from the training
portion of a seeded split of Pet `trainval`. It reports Top-1 and cross-entropy
on the held-out portion of `trainval`. The prepared FP16 model is the frozen
teacher. The student uses FP32 master parameters and fake-quantized operands.

## Method and coverage

- Calibration initializes weight and activation ranges at 10 bits. Weight
  grids are per output channel and activation grids are per tensor.
- The forward pass clamps and rounds to the nearest grid point. In the backward
  pass, gradients through values and bounds follow the clamp and the noise
  term contributes a symmetric Bernoulli scale gradient. The learned span and
  step are parameterized in log space.
- RAdam optimizes the Jeffreys distillation loss and a penalty for bit widths
  above target. The coefficient grows with the step and uses the running
  mean of the divergence. Quantizer parameters have a separate learning rate.
  The final phase applies exponential learning-rate decay.
- Every transformer block quantizes the weights and inputs of its QKV and
  output projections and its two MLP linears. The two activation inputs to each
  QK and sparse PV product are quantized. PV quantizes the adjusted coefficients
  and V before gathering. Biases, patch embedding, the classification head,
  normalizations, residuals, nonlinearities, routing, Gibbs normalization, and
  the separate tail correction use floating-point arithmetic.
- The checkpoint uses bounded integer codes followed by dequantization and
  floating-point operators. The JSON records the continuous bit-width estimates
  during training and the code range after enforcing the fixed bit budget.
  The runner verifies logits after reloading before publishing the checkpoint.

The implementation follows equations 11–21 of the GDNSQ preprint and was
cross-checked against the quantizer, min–max observer, potential loss, and W4A4
configuration in the public MHAQ revision.
[GDNSQ preprint](https://arxiv.org/html/2508.14004v1#S2) · [MHAQ revision](https://github.com/aifoundry-org/MHAQ/tree/7be72aad747ff32306d12be18d39b3a2593f3fbb)

## Official test comparison

Build the PTQ controls and the two mixed-precision GDNSQ checkpoints from the
same prepared FP16 checkpoint. The PTQ configs target the same internal
projections, MLP linears and QK/PV products as GDNSQ. PTQ observes the gathered
V operand at the PV product and calibrates on all of `trainval`. GDNSQ
quantizes V before gathering and reserves part of `trainval` for validation.
[PTQ implementation](../src/transformer_surgery/ptq.py)

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m transformer_surgery.cli.ptq --config configs/ptq/deit_pet_fp16_w8a8.json
& $python -m transformer_surgery.cli.ptq --config configs/ptq/deit_pet_fp16_w4a4.json
& $python -m transformer_surgery.cli.gdnsq --weight-bits 4 --activation-bits 8 --output artifacts/checkpoints/ts_gdnsq_pet_w4a8.pt
& $python -m transformer_surgery.cli.gdnsq --weight-bits 8 --activation-bits 4 --output artifacts/checkpoints/ts_gdnsq_pet_w8a4.pt
& $python scripts/evaluate_deit_pet_quantization.py
```

The [published comparison](../results/deit_pet_quantization_test.json) evaluates all
checkpoints on the same 3,669 test images with
the Pet evaluation transforms and float32 cross-entropy. Its JSON records
Top-1, loss, change in Top-1 from FP16, the realized code range for each
quantizer and the observed number of occupied GDNSQ levels per grid.

| Mode | Test Top-1 | Cross-entropy | Top-1 change vs FP16 |
| --- | ---: | ---: | ---: |
| FP16 | 90.4061% | 0.349347 | 0.00 pp |
| PTQ W8A8 | 89.8337% | 0.366624 | −0.57 pp |
| PTQ W4A4 | 3.5705% | 3.965390 | −86.84 pp |
| GDNSQ W4A4 | 59.3350% | 1.401548 | −31.07 pp |
| GDNSQ W4A8 | 65.4129% | 1.110539 | −24.99 pp |
| GDNSQ W8A4 | 64.9768% | 1.102575 | −25.43 pp |

All three GDNSQ runs used 1,200 steps of bit-width convergence and 300
steps of learning-rate decay. At four bits, GDNSQ used codes 0–15 for both
weights and activations, with 1–16 occupied levels per weight channel and
7–16 per activation grid on the test split. PTQ W4A4 used weight codes
−7 to 7 and activation codes −8 to 7.

## MambaIRv2-Light ×2

The experiment uses the released Light-SR ×2 weights and the upstream
architecture at revision `33d7b3460c4665229334cc8de38c7f4c766ed3be`. The
checkpoint SHA-256 is
`37090fc319e24d42992533a8ee8f72ec2f649e1054afd783f305db13f080d298`.
[Architecture](https://github.com/csguoh/MambaIR/tree/33d7b3460c4665229334cc8de38c7f4c766ed3be) · [Released weights](https://huggingface.co/cguoh/MambaIR/blob/e43ef295891f79037e9e2f4d4918fde54ae7791d/MambaIRv2_ckpt/mambairv2_lightSR_x2.pth)

In the local run the prepared model used FP16 weights and activations, with
FP32 computation inside the rewritten LayerNorm and selective scan. The
unmodified LayerNorm rewrite in FP16 gave 24.19 dB in a diagnostic run. The
attention-only rewrite gave 38.27 dB. The final configuration keeps both
rewrites and computes the normalization in FP32. The PyTorch selective scan
matches a direct recurrence in numerical output and gradients within test
tolerance. GDNSQ and the matched PTQ control keep selective scan arithmetic
in FP32. GDNSQ applies to the 120 internal attention and MLP linears and the
40 QK/PV products across 20 attentive layers.

This is a limited-data run. It uses 16 official DIV2K ×2 training pairs
(IDs 0001–0016) and LR patches of 32×32. The GDNSQ seed splits those pairs
into 12 for calibration and training and four for validation. The PTQ control
calibrates on all 16. GDNSQ uses L1 distance to the prepared FP16 teacher
over 400 convergence steps and 100 annealing steps. The final Set5
comparison uses all five full images and reports mean Y-channel PSNR and
SSIM with a two-pixel crop over evaluation seeds 0, 1 and 2. The evaluation
seeds control the upstream stochastic router.
[DIV2K dataset](https://data.vision.ee.ethz.ch/cvl/DIV2K/) · [Set5 ×2 pairs](https://github.com/JingyunLiang/SwinIR/tree/6545850fbf8df298df73d81f3e8cba638787c8bd/testsets/Set5)

```powershell
$python = ".\.venv\Scripts\python.exe"
curl.exe -fL -o mambal/softmax/mambairv2_lightSR_x2.pth https://huggingface.co/cguoh/MambaIR/resolve/e43ef295891f79037e9e2f4d4918fde54ae7791d/MambaIRv2_ckpt/mambairv2_lightSR_x2.pth
& $python scripts/fetch_mambair_x2_pilot.py
& $python -m transformer_surgery.cli.surgery --config configs/surgery/mambair_x2_topk256_fast_fp16.json
& $python -m transformer_surgery.cli.ptq --config configs/ptq/mambair_x2_fp16_w8a8.json
& $python -m transformer_surgery.cli.gdnsq_mambair --config configs/gdnsq/mambair_x2_w4a4.json
& $python scripts/evaluate_mambair_quantization.py --ptq-checkpoint artifacts/checkpoints/ts_ptq_mambair_x2_fp16_w8a8.pt
```

The architecture checkout follows the [README setup](../README.md#повторить-оценку-готовых-моделей).

| Mode | Set5 PSNR | Set5 SSIM | PSNR change vs FP16 |
| --- | ---: | ---: | ---: |
| Prepared FP16 | 38.2690 dB | 0.966183 | 0.0000 dB |
| PTQ W8A8 | 38.2393 dB | 0.966002 | −0.0297 dB |
| GDNSQ W4A4 | 36.4039 dB | 0.957583 | −1.8651 dB |

On Set5, all 120 weight quantizers and all 200 activation quantizers in
GDNSQ W4A4 emitted codes in 0–15. Both quantized runs cover the same 160
operators. The comparison and per-quantizer audit are written to
`artifacts/metadata/mambair_x2_quantization_set5.json`. The original report is
available in [results](../results/mambair_x2_quantization_set5.json).

## Coursework figures and block sensitivity

```powershell
& $python scripts/fetch_mambair_x2_pilot.py
& $python scripts/summarize_deit_coursework.py --mambair-history results/ts_gdnsq_mambair_x2_w4a4.json
```

The script writes the training bit-width figures and the DeiT block-level
ablation in `artifacts/coursework`. On the same 368-image Pet holdout used
during GDNSQ development, bypassing quantization in one block while keeping
its trained floating-point tensors had the largest effect for blocks 8
(+3.53 points) and 1 (+2.99 points), numbered from 1. The full 12-block
comparison uses the same trained checkpoint and holdout throughout.

For MambaIR the same ablation restores one of the four residual groups at
a time on the four DIV2K holdout patches. Averaged over evaluation seeds
0, 1 and 2, group 2 gave +0.52 dB and group 4 gave +0.49 dB relative to
the fully quantized run on those patches. This is a diagnostic with a
four-patch sample.
