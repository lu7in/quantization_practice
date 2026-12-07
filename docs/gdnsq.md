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

The repository's existing uniform W8A8 PTQ is a separate control for the comparison
on the same underlying FP16 checkpoint. [PTQ documentation](ptq.md)
