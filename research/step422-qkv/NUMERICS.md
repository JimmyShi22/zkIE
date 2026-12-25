# Real GPT-2 LN1 and fused QKV: numerical study

Baseline: fe0d6a9d87ad84cbbdc8518d2ad9077213a86656. This study stops after the fused Q, K and V outputs. The static model is the GPT-2 124M first block and the independent validation capture contains 64 tokens. Calibration and validation captures are distinct; each preserves the native FP32 LN output and QKV input from the same forward execution. The source weight and capture digests, full descriptive distributions and reproducible output digests are in calibration.json.

The independent reference quantizes the original W at Q8, Q10, Q12 and Q14 using nearest ties to even. It holds the LN output, bias and output at Q12 and uses integer floor for rescaling. All 147,456 output values per split contribute to the error statistics below. Only Q12 is the selected model configuration; the other rows are offline simulations.

| Split | Weight fraction bits | Maximum absolute error | Mean absolute error | P99 | P99.9 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Calibration | 8 | 0.0199201 | 0.00327865 | 0.0106842 | 0.0137328 |
| Calibration | 10 | 0.00911474 | 0.00108956 | 0.00390529 | 0.00525346 |
| Calibration | 12 | 0.00658822 | 0.000727393 | 0.00322376 | 0.00443463 |
| Calibration | 14 | 0.00622368 | 0.000690497 | 0.00316570 | 0.00435058 |
| Validation | 8 | 0.0195961 | 0.00330238 | 0.0107338 | 0.0138136 |
| Validation | 10 | 0.00794685 | 0.00109302 | 0.00388868 | 0.00525259 |
| Validation | 12 | 0.00631118 | 0.000721964 | 0.00317310 | 0.00440082 |
| Validation | 14 | 0.00606704 | 0.000684003 | 0.00313460 | 0.00434539 |

Q12 maintains the existing LN precision, avoiding a conversion at the shared H tensor. The 1/64 absolute-output quality budget is an instance-level design target. These two samples meet it, but the samples do not establish a worst-case FP32 error bound. Weight and bias source ranges, intermediate distributions, and output percentiles are recorded in the JSON.

For the real Q12 instance, the maximum absolute quantized weight is 11,648. A conservative H magnitude of 2,147,549,184 follows from the LN quotient range and beta bound used by this instance. Therefore the worst-case magnitude bound for a 768-term dot product is 19,211,253,423,538,176, below 2^55 and the centered Goldilocks field limit. The maximum accumulator magnitude observed in the validation sample was 113,446,456; this observation is not used as the proof bound. The Linear configuration derives its floor-rescale integer widths from the conservative bounds and rejects configurations that would exceed the field or integer capacity.

Real-weight model tests and performance evidence are described in the companion run report. Native FP32 is only a quality reference; the formal computation and witness use the deterministic integers.
