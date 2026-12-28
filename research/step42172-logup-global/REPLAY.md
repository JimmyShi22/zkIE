# Reproduce Step 4.2.17.2

Use the tested executable commit recorded in REPORT.md, its lockfile, the retained fixture bundle and each case's saved `env.sh`. Internal paths and large proofs are deliberately not published. The evidence manifest records hashes; fixtures are the same pinned inputs, weights, lookup tables and integer-stage references used by Step 4.2.17.1. Do not substitute regenerated inputs.

Cases run sequentially: L60/T64 and L500/T512, each backend target 32/10 and 90/17. Release, CPU0–63, one shared PCS64 pool, other model computation serial. Each selected bucket initializes independently. Target parameters do not establish whole-system security.

```sh
# In the isolated checkout, with the retained build/fixture environment:
. "$EVIDENCE/final64-32-10/env.sh"
unset ZKIE_GLOBAL_STACKING_ONLY
# Substitute the other three retained case env files for their exact configuration.
taskset -c 0-63 cargo test --release --locked --offline \
  -p zkie-gpt2-124m-block --all-features --test causal_softmax_model \
  real_60_independent_bucket_model -- --exact --ignored --nocapture

# Separate process, same saved publication ID/commitments/proof and pinned input/output:
taskset -c 0-63 cargo test --release --locked --offline \
  -p zkie-gpt2-124m-block --all-features --test causal_softmax_model \
  independent_bucket_saved_proof_verifier -- --exact --ignored --nocapture

cargo test --workspace --all-features --release --locked --offline -- --test-threads=1
cargo test --workspace --release --no-run --locked --offline
cargo test --workspace --all-features --no-run --locked --offline
cargo fmt --all -- --check
```

The historical test name remains `real_60_independent_bucket_model`; `ZKIE_BLOCK_LENGTH` selects 60 or 500. The runtime checks its bucket and references. The complete test executes normal C/I/P/V, retained integer-stage/output checks and negative controls. `normal_peak_kib` is sampled before controls; the process peak includes them. Verifier initialization (including reconstruction/authentication of the static publication) is measured separately from Verify. Reading the saved publication itself does not recommit it.

For cap research, set `ZKIE_GLOBAL_STACKING_ONLY` and `ZKIE_MAX_STACKED_VARIABLES` to the selected cap and invoke the same test. This deliberately returns after actual-trace collection, seal and one-point-per-logical-polynomial opening/verification. It is **not** a complete Model proof. The cap CSV identifies its source independently from final acceptance.

Independent lookup comparison harnesses live in this Research directory and are exposed only as feature-gated examples:

```sh
cargo run --release --locked --offline -p zkie-engine \
  --features research-benchmarks --example step42172_lookup_managed -- 16 18 32
# Query variables: 16 or 22; native table variables: 18; target: 32 or 90.
```

The inverse baseline is the preserved `e671ce95` implementation with the same research harness, not a production fallback or second model graph. Saved old proof wires require their corresponding archived verifier; v32 is intentionally not wire-compatible. Do not call a component comparison or old-wire rejection a full Model verification.
