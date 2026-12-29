# Scoped chunk-range reproduction

Use the tested source SHA in REPORT.md and an approved test-machine lease.
No raw Witness, model weight, full input or proof archive is stored in Git.

The existing test-only census observer can export the two real range inputs:
set `ZKIE_CHUNK_RANGE_EXPORT` to a new internal directory and run the existing
`real_forward_census` test with its pinned real fixture environment. It checks
bit values, exact domains and the complete output against the fixed reference.
The export creates `range37.i64le` and `range25.i64le`, each 2^22 signed integers.
Do not export arbitrary production data or overwrite an existing evidence set.

```sh
cargo build --release --locked --offline -p zkie-engine --features research-benchmarks --example step42178_chunk_range
# Run serially for bits = 0, 8, 12, 16; 0 means the existing bit proof.
taskset -c 0-63 target/release/examples/step42178_chunk_range "$INTERNAL_TRACE_DIR" 16
cargo test --release --locked --offline -p zkie-core --all-features --test chunk_range --test wide_clipped_rescale
cargo test --release --locked --offline -p zkie-graph --all-features --test causal_softmax_wide_lookup
cargo test --workspace --all-features --release --locked --offline -- --test-threads=1
cargo test --workspace --release --no-run --locked --offline
cargo fmt --all -- --check
```

For the final Model use the internal evidence `env.sh`, with L500/T512,
security90/PoW17, cap26, PCS64, CPU0–63 and the same fixture pins as .7.
The test name retains `60`, but the environment selects actual L500.

```sh
taskset -c 0-63 cargo test --release --locked --offline -p zkie-gpt2-124m-block --all-features --test causal_softmax_model real_60_independent_bucket_model -- --exact --ignored --nocapture
taskset -c 0-63 cargo test --release --locked --offline -p zkie-gpt2-124m-block --all-features --test causal_softmax_model independent_bucket_saved_proof_verifier -- --exact --ignored --nocapture
```

The second process loads the saved v36 proof and publication. Historical v34/v35
proofs use their pinned .7 checkout and decoder; no old-header fallback exists
at the new Model entry. The old .7 codec experiment is reproduced at c1dca479.

`analyze.py INTERNAL_SMALL_LOG_DIR OUTPUT_DIR` only parses existing component
logs. For Model metrics reuse `../step42177-layout/analyze.py` on the saved .8
logs. It does not generate proofs. All category sums must equal serialized bytes.
Nested protocol timers are included in their parents and must not be added twice.
