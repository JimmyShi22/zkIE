# Actual validation and replay

Executable source 4d8c1d81e1d0a91d2d171593374881f7674aba9a, tree19ef58a139cad7b43037b7920bac5001fe33d7b5. Later changes are reports/inventory only; exact executable-source comparison is archived.

| Check | Actual result |
|---|---|
| Release/all-features Workspace ordinary runtime | 323 passed, 0 failed, 51 explicitly ignored; 103 harness summaries; exit0 |
| Real60/T64 final Gpt2Block | 1 passed; 41 proof mutation controls, configuration/request/binding controls; exit0 |
| Saved-proof independent verifier process | 1 passed; exit0 |
| T16/L16 and T512/L65 basics | 1 passed; Commit/Inference/padding; no full proof; exit0 |
| Authenticated Max range reuse | 1 passed; both selection branches, ordinary path, incompatible proof shape/contract rejection |
| Allocation-free interval/decomposition equivalence | 1 passed; signed endpoints and width62 |
| Same-source square | 1 passed; two total openings, changed root/value/version rejected |
| LN static branch and fallback | 1 passed; both instances and l_min1024 fallback |
| Q10/Q12/Q14 real EXP table endpoint component | 1 passed; zero/ties/clipping/tails, wrong table/binding rejection |

No ordinary test was changed to ignored. Historical feature-gated tests are enabled for Workspace validation. The 51 ignored tests are not implicitly claimed run; only the explicitly listed final entrypoints and EXP boundary component were invoked separately. Warnings remain in logs. Corrected intermediate test fixture failures are documented in DESIGN.md and retained as raw logs, not reported as final failures.

Commands (run from the checkout with the authorized fixture/execution environment):

```sh
cargo test --workspace --all-features --release --locked --offline --no-fail-fast -- --test-threads=1
cargo test --workspace --all-features --locked --offline --no-run
cargo test --workspace --release --locked --offline --no-run
cargo check -p zkie-gpt2-124m-block --release --locked --offline
cargo fmt --all -- --check
cargo test -p zkie-gpt2-124m-block --all-features --release --locked --offline --test causal_softmax_model --no-run
# Copy the resulting executable once to the evidence archive, then run:
taskset -c 0-15 "$MODEL_TESTS" --ignored --exact real_60_independent_bucket_model --nocapture
taskset -c 0-15 "$MODEL_TESTS" --ignored --exact independent_bucket_saved_proof_verifier --nocapture
taskset -c 0-15 "$MODEL_TESTS" --ignored --exact independent_bucket_basic_16_and_512 --nocapture
```

The saved verifier consumes the existing publication/proof through ZKIE_PUBLISHED_COMMITMENT, ZKIE_PUBLISHED_ID and ZKIE_PUBLISHED_PROOF; it does not regenerate a proof. The internal replay/verify-existing.sh fixes these paths and execution environment. Replay manifest pins real pretrained checkpoint and tensors, binary/source, public input length60 and padded outputT64. All49,152 output integers and frozen intermediate references match the previous oracle; GELU196,608 integers match too. replay-hashes.json exposes compact checksums, not private machine locations or large data. Previous Floor/RNE/mixed archives remain separate and unchanged.

The new proof header/publication rejects the previous mixed proof. Integer and weight/table semantics are unchanged, but proof byte/DAG compatibility is intentionally not claimed. Both ordinary product and distinct square domains are tested. Scope metrics are inclusive; do not add nested protocol times.

## Final compilation checks

- debug-targets: exit0, 26.400s; compilation/check only, not runtime.
- release-default-targets: exit0, 47.145s; compilation/check only, not runtime.
- production-default: exit0, 10.072s; compilation/check only, not runtime.
- fmt: exit0, 0.743s; compilation/check only, not runtime.
