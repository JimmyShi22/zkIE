# Reproduce Step 4.2.17.3

Use executable ca39f6d33722b86dc246f43c3df87df64a8c6067, its lockfile, retained input/weight/reference bundle and saved per-case env.sh. The private archive contains successful proof.bin, publication.bin, publication-id.bin, source.json, exact environment and SHA256SUMS.json; EVIDENCE.sha256 records their hashes without publishing large files or internal paths. Fixture-pins.json preserves the existing fixed reference hashes.

Final cases are final64-90-17 (L60/T64) and final512-90-17 (L500/T512), cap26, CPU0–63, PCS64, other work serial. Target90/PoW17 is a backend setting, not a full-system security conclusion.

```sh
. "$EVIDENCE/final64-90-17/env.sh"
# Or the retained final512-90-17 environment.
unset ZKIE_GLOBAL_STACKING_ONLY
taskset -c 0-63 cargo test --release --locked --offline \
  -p zkie-gpt2-124m-block --all-features --test causal_softmax_model \
  real_60_independent_bucket_model -- --exact --ignored --nocapture
# New independent process, same successful saved proof/publication/input/output:
taskset -c 0-63 cargo test --release --locked --offline \
  -p zkie-gpt2-124m-block --all-features --test causal_softmax_model \
  independent_bucket_saved_proof_verifier -- --exact --ignored --nocapture

cargo test --workspace --all-features --release --locked --offline -- --test-threads=1
cargo test --workspace --release --no-run --locked --offline
cargo test --workspace --all-features --no-run --locked --offline
cargo fmt --all -- --check
cargo run --release --locked --offline -p zkie-core --features research-test-hooks \
  --example step42173_capacity_preflight
```

The historical test name accepts actual length60 or500 through ZKIE_BLOCK_LENGTH; no new model implementation is used. Normal memory is sampled before controls; whole-process memory includes controls. The old-proof-replay record sources the preserved Step4.2.17.2 T64cap23 environment and only runs the independent verifier with this new executable. It does not overwrite or regenerate the old proof.

For components use the retained cap-t64-90-17-26, cap-t512-90-17-25 or cap-t512-90-17-26 env.sh; both ZKIE_GLOBAL_STACKING_ONLY and ZKIE_MAX_STACKED_VARIABLES select that cap. This returns after forward-trace dynamic PCS verification and is not a complete model proof. Do not attempt cap27–30 with90/17: the actual backend rejects those physical domains. All measured processes used a90GiB address-space guard within the96GiB lease.
