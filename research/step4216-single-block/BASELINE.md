# Functional adaptation and unoptimized baselines

This is a baseline milestone, not completion of the three optimization research directions.
The genuine 500-token input was retained. No filtering, clamping, precision change or altered rounding was used. See [range options and exact capacity](RANGE-ADAPTATION.md), [reproduction](capacity.py), and the historical [first failure](CHECKPOINT.md).

## Source and scope

Production source and full-run binary: 37b84d2d2e6becd0380bf7f98820d7918d8c2b24, tree 9f66f5075d0b669287444d62df65afaf1240067f. Both complete runs used the same frozen binary. The independent T512 replay required a test-only removal of the T64-specific15-commitment assertion; native T512 has 13. It then verified the same saved proof. Production code did not change. No new proof was generated for replay.

Both cases use signed 29-bit Q/K, Q24 operands, Q51 Score, unchanged Q14/Q15 EXP/probability, original mixed rounding, genuine pinned GPT-2 Block0, 16 PCS threads with other computation serial, Release, CPU0–15 and 32-bit research security/10-bit PoW. Only the requested bucket is initialized.

## Measured performance

| Metric | Accepted T64 signed 28-bit (historical) | Functional T64 signed 29-bit | Functional T512 signed 29-bit |
|---|---:|---:|---:|
| Valid tokens / bucket |60/64|60/64|500/512|
| Commit s |1.154531|1.155973|1.263809|
| Inference s |2.291121|2.373012|17.555221|
| Prove s |28.924172|31.808104|748.775904|
| Verify s |1.007075|1.043246|3.491563|
| Static commitments |34|34|32|
| Dynamic commitments |360|374|957|
| Openings |592|606|1187|
| Range Proofs |94|96|96|
| Claim Merge |363|378|961|
| Proof bytes |13336045|13784101|41275816|
| Normal-path HWM KiB |1080244|1130220|12936088|
| Whole test incl. negative controls HWM KiB |2271296|2318340|12936088|

The historical T64 evidence is retained but is not claimed as the new configuration benchmark. T64 Prove increases 2.883932 s from the additional enforced envelope. Functional T512/T64 Prove ratio is 23.54, while token bucket ratio is 8. Exact scales and integer outputs are unchanged.

The added Score contract at T512 measured 2 Range Proofs, 124 bit commitments, 124 openings and 199.423242 s in Range (including 49.967306 s commit and 84.962863 s opening); its consumer merge measured 0.170386 s. These are nested timers and must not be added again to Range/Score totals. T512 Softmax measured 383.960041 s (EXP relation 381.145723 s); Score inclusive of upstream QKV measured 241.441699 s; LN2 inclusive rescale 41.815348 s; GELU 64.353501 s. Score includes the extra 199.423242 s contract and upstream work. Raw domain/scope/node statistics are retained for non-overlapping analysis.

## Numerical results and acceptance

T64 signed 28-bit Commit/Inference remains exactly equal to the old reference (49152 output integers). T64 signed 29-bit complete proof and independent replay passed with the same output. T512 signed 29-bit complete C/I/P/V, all 41 existing mutation controls, rounding/configuration controls and separate-process saved-proof replay passed. Final 393216 output integers including padding match the independent integer oracle. Recorded shared-Q12/LN2/c_fc/GELU/c_proj/MLP-Q12 intermediates also match.

Same-run L500 FP32 comparison, inherited through exact equality to the frozen oracle: MAE 0.002689731355309656, Max 0.102569580078125, P99 0.010993020534515396, P99.9 0.0459337797164911, RMSE 0.004176395103576201, signed mean -0.0001335384022647001. These are sample quality metrics, not enforced error guarantees.

The explicit instance range changes ModelDefinitionId, frozen graph configuration, ProofDAGId and the versioned proof format. Old proofs are not asserted compatible. Width 30 is rejected by capacity checking. Width 28/29 configuration mismatch is rejected. The Score and all downstream Softmax contracts are retained; the wider Q/K contract is actually checked, not metadata.

Workspace `cargo test --workspace --all-features --locked --offline` completed: 105 harness summaries, 329 passed, 0 failed, 53 ignored (existing long/fixture tests plus the new fixture-dependent range test, which was explicitly run for both real cases). Elapsed860.621s. Release workspace test-target compilation and fmt passed. T16/L16 and T512/L65 basic Commit/Inference, output-prefix and padding checks passed. T16 did not run a full proof; T512/L500 did. No ordinary test was changed to ignored.

## Replay and evidence

Large artifacts remain in the authorized internal evidence store; only the [relative manifest and hashes](functional-artifact-hashes.json) are committed. It includes fixed input/capture/reference, old failure records separately, both saved public commitments/IDs/proofs, frozen binary identity and run/replay logs. The T512 proof SHA256 is 6bc83ab08d00d9f5f89917fbddfae37a7afbc0572ac32e05a43590d866e30d16.

Configure the existing fixture variables from the internal env file, including ZKIE_BLOCK_LENGTH, ZKIE_BLOCK_INPUT, ZKIE_SCORE_OPERAND_BITS=29, public commitment/ID/proof and reference paths. The actual Model entry test is `real_60_independent_bucket_model` (historical name, length configurable). Replay the saved artifacts with:

```sh
cargo test --release --locked --offline -p zkie-gpt2-124m-block --all-features --test causal_softmax_model independent_bucket_saved_proof_verifier -- --exact --ignored --nocapture
python3 research/step4216-single-block/capacity.py
```

The manager-approved exclusive resource window remains active for the authorized follow-up; no release is claimed in this interim milestone.

### Native domain and effective region

| Tensor domain | T64 | T512 |
|---|---:|---:|
| Q/K padded native elements |65536 (16 MLE variables)|524288 (19)|
| Score / Softmax query elements |65536 (16)|4194304 (22)|
| EXP Table / multiplicity elements |262144 (18)|262144 (18)|
| EXP actual table entries |196609|196609|
| Valid causal positions for actual L |21960|1503000|
| Future positions within active12-head L×L region |21240|1497000|
| Token-padding positions within12 physical heads |5952|145728|

The extra four padded heads belong only to the power-of-two proof domain. Mask rules still exclude future tokens and all padding; exact output/reference checks cover the stored padded output. The original Q/K acceptance failure was a functional input-contract rejection, not a finding about cryptographic hardness.

Raw [phase counters](baseline-counters.csv), [scoped counters](baseline-scopes.csv) and [node records](baseline-nodes.csv) are provided. Node records retain original metric names: timing values are nanoseconds, names ending in count are counts. Scope and parent timings overlap and are not additive. Single-run before/after differences are not statistical confidence estimates.

## Directory and remaining scope

Directory review completed before this milestone: generic native-domain range layout stays in Core; Graph owns the inclusive-bound adapter and pending-claim routing; Models owns the instance width, frozen graph contract and publication binding. No Engine specialization was added. Research scripts, capacity arithmetic, comparisons and reports remain in this research directory. Rust module declarations match physical paths; the directory inventory is refreshed.

The three performance research directions and their final optimized T64/T512 acceptance are not completed by this milestone. No numerical semantics, rounding, security parameters or Softmax bounds changed. No new human decision is needed for the completed functional fix; future numerical/security/major architectural choices remain subject to the original decision rule.
