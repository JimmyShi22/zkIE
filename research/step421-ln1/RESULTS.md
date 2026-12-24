# Step 4.2.1 real GPT-2 LN1: results and limits

Implementation source commit `6f5053f284aa33b31b8207cd223a8f1871a392d5`, tree `10c0b1dddf8d2e2a812712045b6c2ce3addb4c1d`. Scope is two tokens of GPT-2 124M Block 0 LN1, all 768 features. No later operator is included.

## Data and precision

Original `openai-community/gpt2` revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`, model SHA-256 `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`, config SHA-256 `0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4`. Native input and output are same-forward CPU FP32 eager captures; PyTorch 2.9.1+cpu and Transformers 5.24.1. The validation proof input uses token IDs 3822 and 15836 and capture SHA-256 `ac384ad20c45a545a52e15343a2ef0f19b90cca619a5fdcce2dda3512ea251c0`. The preserved extracted arrays, source checksums, exact quantized fixtures and scripts are included; the original capture manifest and data must be supplied to reproduce the larger study.

Calibration and validation contain 48 sequences each, at most 32 tokens per sequence: 628 and 599 rows, respectively; all 48 sequences in each split are unique and the two sets do not overlap. Native input/output fraction-width distributions, gamma/beta statistics, A/B, Q/R, remainder and intermediate distributions are in `aggregate.json`. These are sample statistics, not universal bounds.

| Split | Fraction bits | Maximum absolute error | Mean | P99 | P99.9 |
| --- | ---: | ---: | ---: | ---: | ---: |
| calibration | 8 | 0.021773100 | 0.002046943 | 0.007009595 | 0.011788990 |
| calibration | 10 | 0.004618943 | 0.000515128 | 0.001679718 | 0.002614494 |
| calibration | 12 | 0.000979394 | 0.000125271 | 0.000409341 | 0.000624919 |
| calibration | 14 | 0.000229359 | 0.000031194 | 0.000099703 | 0.000137297 |
| validation | 8 | 0.020652950 | 0.002029874 | 0.006983557 | 0.011774797 |
| validation | 10 | 0.004560828 | 0.000514490 | 0.001675986 | 0.002626617 |
| validation | 12 | 0.000999331 | 0.000124695 | 0.000408618 | 0.000619706 |
| validation | 14 | 0.000225157 | 0.000031117 | 0.000099242 | 0.000137567 |

Only Q8 has a Model proof. Other rows are independent offline integer simulations with uniform precision and are not proof results. Real validation Q8 input absolute maximum is 4.696431, P99 0.902562. No validation row reached L_min in this sample; a separate zero-variance graph proof exercises that branch.

## Integer semantics and bindings

The sole scheme is described in `INTEGER-DESIGN.md`: Euclidean floor mean, summed squared deviations, floor square root, bounded maximum, floor division, and explicitly floored output rescaling. Q8 constants are N=768, E=503, T=1816186, L_min=64, K=8. The factor sqrt(N) is included in T. Input/A/B ranges are enforced by committed range proofs; fixed static weights are reconstructed by the verifier. The Model checks eight subgraphs connected through commitments against the same input and four per-row dynamic A/B commitments. Both tokens are processed within each 256-lane graph, and six chunks cover all features. Each A/B table uses coordinate zero as its only logical scalar; the other 255 padding coordinates are range-checked but not required to equal it. Each graph checks complete Claim routing. The verifier rebuilds public input/static commitments; it does not rerun the LayerNorm calculation.

The composed ProofDAGId is `e2b63548f2550b184d0dd7dc617792b9ac97e6dbabf80c2b8e8841d018f5d7b1`. Every graph identity binds topology, static commitments, Port contracts, relation versions and the LN1 configuration. Port rounding marked Exact describes identity edge transfer; the floor rule belongs to the versioned floor-division relation and its configured scale. A separate new proof format version is used for floor division; previous proof encodings remain separately versioned.

## Measurement and tests

All results below use the specified test-machine allocation, 8 logical CPUs, debug profile, offline locked dependencies, 256-lane WHIR, experimental 32-bit security and 10 proof-of-work bits. Four-stage wall times are individual measurements, not a comparative benchmark:

* Commit 152.074 ms; Inference 247.985 ms; Prove 189.189 s; Verify 24.439 s.
* Proof 29,630,892 bytes; whole-test peak RSS 351,184 KiB, including negative checks.
* The saved proof was verified in a fresh process using the same verifier implementation in 24.442 s. Proof SHA-256 `22c4e9ed607e07f7bb872c06cc571385d9ade985e901b5f0099bb0513b59596b`.
* The prior reduced Block proof with DAG ID `687943b6ed3ba6b20484f67dc436010b022a53c3dde173dca8d2d74dd474ade7` also verified under this source in a fresh process; see `prior-proof-compat.txt`.
* The Model-entry test covers incorrect input/output, swapped A/B commitments, zero replacement A/B, omitted graph, omitted proof item, and replaced opening. Separate tests cover signed floor remainders, incorrect remainder and both L_min branches. Independent integer references agree elementwise on two real calibration/validation captures and Q8/Q10/Q12.
* Full source Workspace regression: `suites=50 passed=168 failed=0 ignored=1 measured=0 filtered=0`. The explicitly ignored saved-proof test is executed separately, in a fresh process. The final documentation-only tree receives a Workspace test-target compile check and a fresh-process saved-proof verification; the duplicate full runtime regression was stopped as instructed. Final-tree log hashes are supplied in the delivery handoff.

`benchmark.txt`, `independent.txt`, `source-workspace.txt`, `node-timings.csv`, `node-layout.csv` and `node-summary.csv` provide reviewable records. Per-node compute entries include graph computations during both inference and proof, so their sums are not a substitute for four-stage wall times. Range node IDs 0–9 correspond to x0–x5, a0, a1, b0, b1; the Model commit IDs follow the sorted static-root names. Raw artifact hashes are in `RAW-SHA256SUMS`; the large proof remains in the authorized artifact location.

The field no-wrap argument is conditional on the explicitly proved Q8 domains and the verifier-owned static weights. The native comparison is empirical; neither the sample statistics nor static metadata alone prove a universal FP32 error bound. The current Graph adapter uses 256 lanes and fixed floor-division bounds; arbitrary lane counts and bounds are not implemented. No other proof precision, GPU backend, later operator, complete GPT-2 block, or production security claim is included.

## Subsequent regression policy

The source Workspace runtime regression above was completed before the updated policy; its evidence remains valid. The duplicate final-tree runtime run was stopped, while the documentation-only tree at `cab4d4a3` passed workspace test-target compilation and independent saved-proof verification. This policy-only follow-up changes no executable code, dependencies, test targets or fixtures; those checks are not represented as rerun on this documentation commit. Future iteration coverage and triggers for full historical regression are in `../../docs/testing-strategy.md`.
