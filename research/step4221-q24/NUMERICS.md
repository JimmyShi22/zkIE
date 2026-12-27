# Delayed requantization: integer relation and data

The sole changed numerical choice is the projection output. For Q12 integers H, W and B, the preserved baseline is

    Y12 = floor((H W) / 4096) + B

and the natural-output instance is

    B24 = B * 4096
    Y24 = H W + B24

Bias conversion is an exact checked integer operation before static commitment. The matrix product and output addition use the same integer semantics and upstream virtual claims as the baseline; the natural path has no division, remainder or rounding witness. The general Linear instance selects the natural path only when the sum of input and weight fractional bits equals the output fractional bits.

For the real instance, the existing LN-bound magnitude of H is at most 2,147,549,184 and the maximum magnitude of quantized W is 11,648. Thus the 768-term accumulator magnitude is at most 19,211,253,423,538,176. The maximum magnitude of the scaled static bias is 22,433,792, giving the conservative output bound 19,211,253,445,971,968, below 2^55. It fits signed 64-bit host integers and is below the centered Goldilocks limit. These bounds derive from the configured domains and the actual static weights, not from the observed sample. Existing LN constraints supply the upstream domain.

The independent reference recomputes the integer matrix product from the saved same-forward captures and evaluates both decoded outputs against native FP32. On the 64-token validation capture, Q24 maximum/mean absolute error is 0.0062100291 / 0.0007071399, compared with Q12 0.0063111782 / 0.0007219638. Across all 147,456 elements, Q24 minus Q12 is nonnegative and strictly below 1/4096 as expected from floor rounding. These are sample measurements, not a universal FP32 error guarantee.

The calibration and validation distributions, source and output hashes, and the independently generated Q24 fixture are recorded in comparison.json. Reproduce with

    python research/step4221-q24/reference.py --baseline /path/to/step422-q12-numeric --out /path/to/output

The baseline directory must contain the previously captured calibration-q12.npz and validation-q12.npz files. Large source and proof artifacts remain outside the repository.
