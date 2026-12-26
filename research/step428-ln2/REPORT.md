> Historical A baseline and earlier B checkpoint. The subsequent same-source A/B/D runs and present status are in [ABD-REPORT.md](ABD-REPORT.md).

# Step 4.2.8: A baseline and B exploration

## A: independent Rescale followed by LN2

Tested executable source: `8674f1152abe3207e170ac29ac73014275f62bbc`,
tree `9c1d213f8b801a08863efb76d704093c34f75602`. This is a 60-token real
GPT-2 block-0 run padded to T64, Q15 probabilities, Q51 residual, Q12 LN2,
16 PCS threads and research parameters 32/10. Source and checked artifacts
are listed in `evidence/a-final-sha256.txt`. Large raw logs, saved proof and
static fixtures are retained in the authorized evidence storage; obtain the
locations from the task owner. Results below apply to A only.

| Measure | Observed |
|---|---:|
| Commit | 0.482520 s |
| Inference | 0.352391 s |
| Prove | 27.411249 s |
| Verify | 1.074704 s |
| Proof | 14,428,220 bytes |
| Peak RSS (whole benchmark process) | 983,268 KiB |
| PCS commitments / openings during Prove | 405 / 655 |
| LN2 relation Prove / Verify | 5.736576 / 0.360189 s |
| Rescale Prove including merge / Verify before merge | 1.108054 / 0.126062 s |

Counts and nested protocol timings may overlap; they must not be summed as
independent costs. The execution uses 16 PCS workers, and the rest of the
computation is serial. Independent process verification of the saved proof
passed. The independent integer reference matched all 49,152 output elements,
including 3,072 padded elements. The reference FP32 comparison is recorded in
`evidence/numeric-results.json`; its observed absolute error max/mean/P99/P99.9
was 0.00201345 / 0.000291573 / 0.00102688 / 0.00136235. These are sample
statistics, not worst-case proof bounds or float32 bit-exact equivalence.

`cargo test --workspace --locked --offline` passed 282 tests across 94
reported suites, with 48 explicitly ignored; no regular test failed. Debug
workspace tests built as part of that run; Release test targets built with
`cargo test --workspace --release --locked --offline --no-run`. Formatting
passed. The wide LN2 numeric/component tests ran with real fixtures; the 19-bit
endpoint proof was also tested separately. T16 and T512 construction, commit
and inference were checked; a T512 complete proof was not run. Negative checks
covered LN2 weights/configuration, floor/remainder and merged claims, wrong
input, omitted branches, output/padding, cross request and upstream checks as
recorded by the model log. The recorded release test binary SHA256 is
`52a5df10b2d3659da8d8d4aa013c96f43d44f51056ee2130801a6b4a476b6afa`.

The Q12 LN2 input is an explicitly proved signed 19-bit range, not an inference
from the observed values. Its permitted Q51 source range is narrower than the
entire preceding residual range; incompatible inputs are rejected. The three
LN2 input roots are shared by conversion and LayerNorm, but remain committed;
fully virtual LN2 input terminals have not been implemented.

## B: fused formulation, not accepted

See FUSED-CHECKPOINT.md and the reproducible offline numeric reference. No B
Model proof, actual PCS/range counts, full performance comparison, certified
full-input error budget or negative tests have been completed. In particular,
mean sums, variable products, and the epsilon correction still need proved
integer-safe relations and range/carry bounds; a modular equality alone is not
enough. The candidate permits multiple outputs, so its semantics cannot be
reported as equality with A. There is no basis to say B is mathematically
impossible or to switch the model to B.
