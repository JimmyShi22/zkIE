# Reproduction

Use a manager-approved exclusive lease. The frozen executable source is
`0ad98e562a4978fc07b68068e5ad749874f56b60` (tree
`7c5dfcd209b246916bb209441354a02657fe80ef`). Later report-only commits do not
change Rust/Cargo source. Use the existing Rust 1.97.1 toolchain and locked
Cargo dependencies. PCS64, CPU0–63, all other computation serial.

Saved .10 proof inspection (no inference/proving):

```sh
ZKIE_METADATA_PROOF="$OLD_ARCHIVE/proof.bin" \
ZKIE_METADATA_OUT="$EVIDENCE/census.json" \
ZKIE_METADATA_REENCODED="$EVIDENCE/reencoded-v39.bin" \
cargo test --release --locked --offline -p zkie-gpt2-124m-block --all-features \
  --lib model::block::metadata_tests::saved_metadata_census -- --exact --ignored --nocapture
```

This explicitly reads v38 through the isolated research entry, verifies that the
production v39 reader rejects it, and checks exact canonical bytes after the
archive round trip. It reports both corrected old categories and new bytes.
It does not certify the outstanding cryptographic binding Review.

Normal regression:

```sh
cargo fmt --all -- --check
cargo test --workspace --all-features --release --locked --offline -- --test-threads=1
cargo test --workspace --release --no-run --locked --offline
```

Real Model / independent saved-proof replay (historical test name says60;
`env.sh` sets the actual length500/bucket512):

```sh
. "$ARCHIVE/env.sh"
taskset -c 0-63 cargo test --release --locked --offline \
  -p zkie-gpt2-124m-block --all-features --test causal_softmax_model \
  real_60_independent_bucket_model -- --exact --ignored --nocapture

taskset -c 0-63 cargo test --release --locked --offline \
  -p zkie-gpt2-124m-block --all-features --test causal_softmax_model \
  independent_bucket_saved_proof_verifier -- --exact --ignored --nocapture
```

Keep original input, weights, reference stage arrays, all58 fixture pins, proof,
publication, publication ID, length/bucket and verifier executable together in
the internal evidence archive. Do not commit these large/raw artifacts. The
report links aggregate CSV/JSON and checksum manifests; private archive paths
and actual commands remain in the internal evidence package.

Aggregate-only table generation:

```sh
python3 research/step421711-metadata/analyze.py \
  research/step421711-metadata/results/saved-proof-census.json \
  research/step421711-metadata/results
```
