# Step 4.2.13 — Unified lightweight rescale

Final selected half-offset model passed the actual Gpt2Block entry point, separate saved-proof verification, ordinary Workspace runtime tests, targeted controls and bucket basics. Floor remains configurable in Core; no additional full-model Floor proof was run. No multilayer or scheduling optimization.

Measured source: **486b11a8d31b34ac3870dc97dede5d4e479e993c**, tree **de243c3c38395a88c7250a8d516c895f76f66638**. Production executable source is unchanged from cedd585; later source commits explicitly bind archived test fixtures to Floor. Final documentation/attribution changes do not require rerunning the same binary.

## Contract and migration
One Core constant_floor relation supports frozen offset zero or half the divisor, virtual input/output and shared quotient-bit adapters. Graph Rescale, Softmax, GELU and both LayerNorm product conversions use that implementation. The offset is an affine constant, not another witness or commitment. Identity/upscale uses affine claim reduction under the authenticated source-bound contract, adding no conversion range proof.

Nearest means ties toward positive infinity, not nearest-even or away from zero. Negative division is Euclidean floor. Mathematical mean/root/inverse, epsilon, static weight/table quantization and exact bias alignment retain their definitions. GELU reuses its authenticated quotient bit tensor for sign. Half-table/tail/index constraints, masks, shared LN2/Add2 input, Virtual Claims and inference Witness reuse remain.

Configuration/operator/model/proof identities change deliberately. Current DAG: b6365bdc7e630c027340200817b1b8e21ad16a3d7a8f0e9013fb45c10936f65d; previous DAG: 61e27b212ccf2ac5333cde40e751bfd2777a6cb1110d2515f14701b39db780af. Model/proof unified-rescale versions are v10/v22. Archived RNE bytes are unchanged and the new format explicitly rejects them; byte compatibility is not claimed.

See [MATHEMATICS.md](MATHEMATICS.md), [MIGRATION.md](MIGRATION.md), [ARCHIVE.md](ARCHIVE.md) and [SOURCES.md](SOURCES.md). Integer validity uses checked capacity intervals and authenticated producer/consumer contracts, not sampled ranges.

## End-to-end measurement
Same real GPT-2 124M Block0 weights/input, L60/T64, 12 heads, Q14 EXP/Q15 probability/Q12 Block output, Release, PCS16 and otherwise serial, CPU affinity 0–15, unchanged research 32-bit security/10-bit PoW. These are research settings, not a production-security claim. One final selected run versus the saved 4.2.12 run; no repeated-baseline measurement.

| Metric | Archived RNE 4.2.12 | Half-offset |
|---|---:|---:|
| Commit seconds | 1.195310574 | 1.197519198 |
| Inference seconds | 2.204745933 | 2.413192599 |
| Prove seconds | 50.25840707 | 37.761100842 |
| Verify seconds | 2.194028594 | 1.290104907 |
| Proof bytes | 23171468 | 18322178 |
| Normal HWM before controls KiB | 1193316 | 1218424 |
| Static C | 34 | 34 |
| Dynamic proof C | 617 | 507 |
| Opening | 987 | 796 |
| Range | 150 | 121 |
| Merge | 545 | 483 |

Prove decreases 24.87%, Verify 41.20%, proof bytes 20.93%. Inference increases 9.45% and normal HWM increases 2.10%. These are single-run observations, not statistically established effects or a new attribution of the inference increase.

Whole test including 41 mutation controls: 74.088s, 473.6% CPU (100% = one core), peak 2259596 KiB. This is not normal proving-only CPU/RSS. Separate verifier process includes initialization/static authentication.

## Component measurements
Inclusive timers below overlap; nested rows must not be summed.

| Component | Prove seconds | Verify seconds |
|---|---:|---:|
| LN1 | 6.423022251 | 0.288611487 |
| LN2 relation | 6.943637106 | 0.374917369 |
| LN2 input range / pre-merge verify | 1.039349558 | 0.132870527 |
| Shared input merge (nested) | 0.070361262 | 0.068383919 |
| Softmax | 8.535950832 | 0.156672748 |
| EXP lookup (nested) | 8.375559178 | 0.127519084 |
| GELU | 9.806568559 | 0.205468106 |
| Final rescale preparation | 1.250687438 | 0.018123365 |
| Final rescale reduction | 0.023687122 | 0.011945205 |
| Final rescale merge | 0.012609999 | 0.010816879 |
| Add2 reduction | 0.011623686 | 0.011291818 |

LN2 range/reduction timer boundaries differ between prover and verifier. Full relation timers are separate. The Core conversion scope breakdown uses actual event counts:

| Rescale scope | C | O | Range | Range seconds | PCS C seconds | PCS O seconds |
|---|---:|---:|---:|---:|---:|---:|
| attention-score/qkv/output/rescale | 36 | 72 | 18 | 3.131416 | 0.767132 | 1.366192 |
| block-output/rescale | 9 | 10 | 2 | 1.243666 | 0.329407 | 0.499695 |
| gelu/rescale | 18 | 30 | 6 | 3.874891 | 0.972767 | 1.561899 |
| ln2/output/rescale | 60 | 96 | 18 | 3.353107 | 0.809538 | 1.448006 |
| ln2/rescale | 24 | 27 | 6 | 1.034357 | 0.256876 | 0.433149 |
| softmax/exp-lookup/rescale | 13 | 19 | 3 | 2.743884 | 0.727993 | 1.149002 |

Counts retain necessary quotient/remainder range and bit commitments/openings. Removing RNE parity branches does not eliminate all ranges. A legacy 'floor' metric label does not mean the frozen offset is zero. Full event partition: [pcs-scope-counts.json](pcs-scope-counts.json); detailed metrics and scoped CSVs accompany this report. Range/Sumcheck/PCS times are nested and cannot be added as independent wall time.

## Numerical comparison
Same frozen weights/input; baseline RNE exactly reproduces seven archived executable stages. Its LN product conversions were Floor. Uniform Floor changes all true downscales and is NOT the archived 4.2.12 Floor splice.

| Policy | Signed mean | MAE | Max | P99 | P99.9 | RMSE |
|---|---:|---:|---:|---:|---:|---:|
| baseline_rne | -8.16993745603e-05 | 0.00257555353164 | 0.0610828399658 | 0.0105938625336 | 0.0473210401535 | 0.00410540942142 |
| floor | -0.000324186964079 | 0.00254730066566 | 0.0571451187134 | 0.0104505634308 | 0.0436513748169 | 0.00399042777597 |
| nearest_up | 7.85549979304e-05 | 0.00290195497235 | 0.114295959473 | 0.0106413960457 | 0.0305561065674 | 0.00403294293124 |

Half-offset remains the requested lightweight default with a half-ULP local contract and no RNE parity branch. It is not a uniform numerical winner: sample MAE and maximum worsen, while signed bias, P99.9 and RMSE improve relative to archived RNE. Uniform Floor has lower MAE/RMSE here and a larger negative bias. No global optimum or FP32 equivalence is claimed. The attribution addendum did not change the selected configuration.

[ATTRIBUTION.md](ATTRIBUTION.md) holds each frozen baseline input fixed. RNE to half-offset changes 17 GELU even-quotient half ties; other RNE sites have zero changes. The four LN Floor conversions change 23,020 / 22,945 / 23,160 / 22,744 integers because the entire upper-half remainder interval changes. Every changed integer increases by one. End-to-end MAE is not solely a half-tie effect and local MAEs cannot simply be added.

Policy aggregate: [precision.csv](precision.csv); per-stage data: [numerical-comparison.json](numerical-comparison.json), [rounding-attribution.csv](rounding-attribution.csv). Local theoretical error is Floor (-1,0] output units or half-offset (-1/2,1/2]; empirical full-chain error is distinct.

## Actual validation

- Final Workspace Release/all-features ordinary runtime: **318 passed / 0 failed / 51 explicitly ignored**, 103 harness summaries including zero-test/doc harnesses. No existing ordinary test became ignored. New external-artifact old-RNE rejection was explicitly run after appearing as ignored in the default suite.
- Real L60/T64 full C/I/P/V: 41 mutation controls plus request/shared-branch checks. All 49,152 output integers (including zero padding), 196,608 GELU integers, shared Q12, LN2, c_fc, c_proj and MLP Q12 stages match the independent integer oracle.
- Saved publication/identity/proof passed a separate process. It loads the publication without model recommit, with the existing 15 projection/MLP static-authentication commitments.
- Core/Graph targeted tests cover signed ties/neighbors, wrong quotient/remainder/offset/config/request, virtual claim closure, checked capacity and GELU/Score binding. Full model retains mask/lookup/normalization/range/missing-claim controls.
- T16/L16 and T512/L65: construction/capacity, Commit/Inference, effective prefix equality and padding passed. Neither bucket received a full proof this round.
- Debug all-feature test-target compilation, default Release test-target compilation and fmt passed. Debug compile is not claimed as Debug runtime testing.

Commands and replay: [REPRODUCE.md](REPRODUCE.md). Only the final selected configuration received a complete model proof.

## Failures, coverage and compatibility
The initial timing command failed (exit 127: missing /usr/bin/time); its log is retained and a Python resource runner was used. Workspace then exposed old Floor fixture expectations in batch/Q8/Q12/legacy graph tests. Those tests now explicitly preserve archived Floor; current half-offset uses the independent oracle. Data/assertions remain and final ordinary Workspace passes. Old RNE implementation tests remain reproducible from archived Git history, rather than being relabeled passing.

Production code is unchanged since cedd585; final measured source 486b11a8d31b34ac3870dc97dede5d4e479e993c includes test-only fixture corrections. Final report/attribution files are non-production. Proof identity/bytes deliberately change. One capture and one final timing sample do not establish global quality or statistical performance significance. No additional proof was run for attribution; no multilayer or security reduction.

## Evidence
Successful proof: 18322178 bytes; SHA256 **588eb8950978bf5d8df00db49a2073e4dad2e21c9e2a16a2625944f14e2a83a3**.
Measured binary SHA256 **5d4d321ad3a716a9f691acd019f4f8c416e92828062a82cdb981294dcdff654c**.

Internal replay retains public Q12 input/output, L60/T64, publication, identity, actual proof, binary/source/weights pins, table/fixture hashes, raw logs and checksums. Large artifacts stay outside Git. Old RNE and old Floor are separately identified. [EVIDENCE.md](EVIDENCE.md) provides portable labels/hashes; private machine paths are not published.

Push and manager release are recorded in the final delivery receipt.
