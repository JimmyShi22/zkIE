# Step 4.2.4.3 — fixed tensor buckets and unified verifier

Baseline: `fc8264dd8cf74e8a640097ef85480f16e437a3af`. The publication compiles capacities 16, 64 and 512, selects the smallest one containing the actual length, and binds that choice, the actual length, graph, inputs, outputs and mask rule to the proof request. DataNode owns the authoritative tensor shape; the new v6 numerical identity binds each Port to its DataNode rather than encoding a second Port shape. Old Port fields remain for compatibility and must match. Q/K retain a 64-element feature axis independent of token capacity; Score uses separate rectangular input and output polynomial domains.

One model publication identity binds the three graph IDs, common static set and selection rules. QKV weight and EXP table commitments and their prover data are reused. Compact commitments for LN parameters and QKV bias are shared; separately encoded per-capacity expansions are connected to their compact sources by 39 explicit repeated-prefix/zero-padding proofs, checked during verifier initialization. The verifier loads the saved public publication and verifies its static links without recommitting static data. The model uses Q51 score, Q14 EXP input, Q20 probability and the existing integer and normalization relations. With Q14, the configured row tolerance is `2^(21-14)+T`: 144, 192 and 640 for the three capacities. The corresponding configured row-sum range widths are 25, 27 and 30 bits. All remain within the existing Goldilocks integer-range discipline; per-instance constraints, not observed data ranges, define the admissible execution.

The numeric proof DAG identity and Softmax/model proof encoding change with the v1.5 shape, mask, publication and static-link bindings. Compatibility with the previous v1.4 saved proof is not claimed. The public publication has its own versioned encoding. The verifier must receive the expected model identity from a trusted model-registration source.

## Real data and coverage

The main case used GPT-2 124M Block 0's previously captured weights and input, 12 heads, 60 real input rows and T=64. An independent **unpadded** reference starts with those 60 quantized input rows and independently computes LN, fused QKV, Score and Softmax; the separately captured 64-row Score is used only as an additional cross-check. All 49,152 padded output integers matched the independently computed reference. The score tensor has 21,960 valid causal positions, 21,240 future positions within the 60-by-60 valid region, and 5,952 padding positions. Future and padding probability entries were zero.

The saved publication and saved proof were loaded in a separate verifier process; verifier initialization performed zero PCS commitments and checked 78 static-link openings. Negative cases rejected an incorrect request length, bucket, publication identity, stale context both within and across buckets, future/padded outputs, auxiliary C, mask, EXP value, omitted score and altered static link. The complete selector and causal-region helper tests enumerate L=1 through 512 and reject 0 and 513. At the unified Model entry, L=1,16,17,60,64,65,511,512 were checked for the selected bucket, with 0 and 513 rejected.

| Capacity | Actual evidence |
|---:|---|
| 16 | Real-input fixed-graph Commit, Inference, Prove and Verify, including rectangular Q/K-to-Score domains. The unified entry also executes a 16-row inference and rejects its context for a 60-row request. |
| 64 | Unified Model Commit, Inference, Prove, Verify and separate-process verification for 60 real rows. A separate 64-real-row run supports a same-input baseline comparison. |
| 512 | Graph construction, Commit and Inference with a real 64-row prefix; the unified entry also ran 65 valid rows, consisting of 60 real rows and five zero-valued synthetic rows. Valid first-60 outputs and all padding/mask positions were checked. A full 512-capacity proof, 512 real rows and 512-capacity performance acceptance were not run. |

## Release measurements

Same machine, fixture family, affinity 0–15, 16 PCS workers, 32-bit research security / 10-bit PoW. Each row is one measurement. Timings overlap internally; they are not additive. The original baseline has one 64-token graph, whereas the v1.5 Commit publishes three graphs and their static links. The 60-row process also exercises the 512-capacity inference before proving, so its peak RSS covers that additional work. Initialization checks the publication's static links and is listed separately from per-request Verify.

| Case | Commit s | Inference s | Prove s | Verify s | Verifier init s | Prove PCS commits / openings | Per-request proof bytes | Peak RSS KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fc8264dd`, 64 real rows | 0.682 | 0.269 | 21.634 | 0.651 | not separately recorded | 290 / 421 | 10,007,222 | 721,680 |
| v1.5, 60 real rows, T=64 | 3.462 | 0.258 | 31.983 | 0.668 | 0.203 | 296 / 428 | 10,154,905 | 2,567,780 |
| v1.5, 64 real rows, T=64 | 3.465 | 0.275 | 32.394 | 0.669 | 0.210 | 296 / 428 | 10,166,489 | 2,513,128 |

The v1.5 64-row proof time is about 49.7% higher in this single same-input comparison; peak RSS is about 3.48 times the baseline. The common EXP table's proof domain is 2^22 entries instead of the prior 2^19, and the new publication includes three graphs and static links; these are material structural differences, but no isolated profiling establishes their individual contributions. This round did not attempt performance optimization. The publication is 1,156,029 bytes, including 1,150,382 bytes of 39 static link proofs. Commit recorded 56 PCS commitments and 78 openings; verifier initialization checked 78 openings. CPU utilization for the 60/64 whole test processes was 712.77% / 760.10%, respectively, and includes test harness and validation work.

For the 60-row run, the score relation took 7.434 s and Softmax 24.541 s; the Softmax EXP lookup timer was 24.186 s. These nested timings are inclusive. No claim of production security or bit-exact FP32 equivalence is made.

## Regression and artifacts

The Release workspace command `cargo test --offline --release --workspace --no-fail-fast -- --test-threads=1` passed: 87 result groups, 239 passed, 0 failed, 38 ignored. Ignored tests include fixture-dependent tests explicitly invoked above and pre-existing long/research cases; ordinary tests were not changed to ignored. Debug workspace test targets compiled with `cargo test --offline --workspace --no-run`; `cargo fmt --all -- --check` passed. The Rust source tree under test was `e9eb5a6822a0bd80206926636f7550d41e10638b`. The full independent reference script was subsequently strengthened and run separately; its output exactly matches the reference bytes used in the Model test. Documentation and evidence additions do not change the tested Rust source.

The reference, commands, artifact sizes and raw evidence hashes are in [REPRODUCE.md](REPRODUCE.md) and [artifact-manifest.json](artifact-manifest.json). Large captured inputs, raw logs, the publication and proof remain in the authorized evidence store. Subsequent capacities beyond 512 have not received end-to-end validation; changing the bucket list alone is not a substitute for compilation and acceptance of the new graph.
