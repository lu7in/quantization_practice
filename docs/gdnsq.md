# GDNSQ on the DeiT-Tiny surgery graph

Run from the repository root with the FP16 Oxford-IIIT Pet checkpoint produced by
`configs/surgery/topk64_fast_fp16.json`.

```powershell
.\.venv\Scripts\python.exe -m transformer_surgery.cli.gdnsq --config configs/gdnsq/deit_pet_w4a4.json
```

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
[PTQ documentation](ptq.md)

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m transformer_surgery.cli.ptq --config configs/ptq/deit_pet_fp16_w8a8.json
& $python -m transformer_surgery.cli.ptq --config configs/ptq/deit_pet_fp16_w4a4.json
& $python -m transformer_surgery.cli.gdnsq --weight-bits 4 --activation-bits 8 --output artifacts/checkpoints/ts_gdnsq_pet_w4a8.pt
& $python -m transformer_surgery.cli.gdnsq --weight-bits 8 --activation-bits 4 --output artifacts/checkpoints/ts_gdnsq_pet_w8a4.pt
& $python scripts/evaluate_deit_pet_quantization.py
```

The comparison evaluates all checkpoints on the same 3,669 test images with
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
