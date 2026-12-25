# Step 4.2.4.2 final cleanup

Baseline `1373424608c59f30825c8f2c03e5d9a6aceecb25`. The numerical relation, protocol, transcript, precision, DAG format and Model semantics were not changed. Backend construction paths were inventoried, including Core standalone examples, framework tests and model entry points. Tests explicitly inject shared serial resources; legacy model entry points use Engine-managed shared serial resources and can accept their existing configured resources. The full Softmax Model continues to receive and reuse its explicit 16-thread Engine resources. Core still has no default pool: unconfigured commitment is rejected. Derived backend inheritance remains covered by `pcs_execution`.

The unused Softmax-specific row-maximum and adjacent-grid-selection implementations, exports and their isolated tests were removed after checking their callers. C generation in inference and reusable generic mathematical protocols remain. Historical research remains intact; the directory inventory was updated.

## Workspace test results

```sh
cargo test --offline --release --workspace --no-fail-fast -- --test-threads=1
cargo test --offline --workspace --no-run
cargo fmt --all -- --check
cargo run --offline --release -p zkie-core --example standalone_protocols
cargo run --offline --release -p zkie-core --example exp_whir_commit -- 256 "$VALUES_U32LE"
```

The complete ordinary Release workspace test run exited 0: **86 result groups, 229 passed, 0 failed, 30 ignored, 0 filtered**; this includes empty documentation-test groups. Test execution was serial, with affinity 0–15. The pre-existing ignored tests require external captured inputs or saved proofs, or are explicitly marked long/research tests; their names and stated reasons are recorded in `evidence/ignored-tests.log`. No regular test was changed to ignored. Debug test targets were compiled but not executed as a separate Debug suite. The examples passed with explicitly supplied serial pools; the EXP example used a 256-entry synthetic u32 input and checks commitment only.

## Real Q14 Model regression

Real GPT-2 124M block 0, original 64-token input, 12 heads, Score Q51, EXP Q14, output Q20, same fixture and host as baseline, Release, 16 PCS workers, 32-bit research security / 10-bit PoW. The model entry point completed Commit, Inference, Prove and Verify; all 49,152 integers matched the independent reference. Old and new saved proofs were independently verified by the new verifier in separate processes. Negative cases rejected wrong C, EXP, tail, mask, output and opening, plus omitted score, Softmax, normalization and range evidence; the separate out-of-budget output check passed.

| Metric | Baseline | Cleanup |
|---|---:|---:|
| Commit | 0.681 s | 0.682 s |
| Inference | 0.270 s | 0.269 s |
| Prove | 22.184 s | 21.634 s |
| Verify | 0.651 s | 0.651 s |
| Prove PCS commitments / openings | 290 / 421 | 290 / 421 |
| Proof bytes | 10,007,222 | 10,007,222 |
| Process peak RSS | 695,328 KiB | 721,680 KiB |
| Process CPU | 675.02% | 684.38% |

The process measurements include in-process negative verification tests; nested protocol timers are not additive. These are individual measurements and cannot establish a statistical noise distribution. Peak RSS increased 3.79%; no repeated trials were performed to attribute the difference.

Both saved proofs have SHA256 `816ee9e386d95f77079002e6ccadc6b62a41767769eef3ab3b69f23ff7df3381` and are byte-identical. The preserved Q14 integer output/reference has SHA256 `49dfbea9058634e9fd92cedfcd166a6ce82c6fc7c64c4696b644a09d8e8d98a7`; the unchanged DAG is `f6d2866af4e8d0fe96c02b38663d4c191b7286fd494ee7a87c274c36a0f84f01`. Successful verification of the exact old proof against the newly generated public commitments checks their compatibility; a separate serialized model-commitment hash was not captured. `artifact-manifest.json` records raw test and proof hashes; large inputs and proofs remain in the authorized evidence store.

This round did not rerun Q10/Q12, ignored historical end-to-end tests or a separate Debug execution suite. The security parameters are research settings, not a production security claim. No new algorithm, dynamic shape or next-stage operator was introduced.
