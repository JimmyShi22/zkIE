# Reproduction

Use the source SHA in REPORT.md and pinned GPT-2 snapshot
607a30d783dfa663caf39e06633721c8d4cfcd7e. Source/fixture hashes are in
numeric-results.json and artifact-manifest.json. Reuse the Step 4.2.8.3 QKV,
Softmax Q15, projection and LN2 A fixtures with the recorded LN2 output digest.

Run reference.py with --snapshot, --capture, --ln2, --out arguments.
The capture must have the exact native hash recorded in numeric-results.json;
--ln2 points to the existing independent Q12 LN2 output, --out to MLP_NUMERIC.

Set ZKIE_QKV_DIR, ZKIE_SOFTMAX_NUMERIC, ZKIE_SOFTMAX_TABLE,
ZKIE_PROJECTION_NUMERIC and ZKIE_LN2_NUMERIC to matching prior fixtures.
Set ZKIE_MLP_NUMERIC to the new numeric directory, ZKIE_REFERENCE60 to its
output-q24.i64le, ZKIE_EVIDENCE to a fresh output directory, and
CARGO_TARGET_DIR to the authorized build directory.

Run bash research/step429-mlp-fc/run.sh. It uses the actual Gpt2Block entry and
separately verifies the saved proof without regenerating it. Also execute:
cargo test --workspace --locked --offline (RUST_TEST_THREADS=1);
cargo test --workspace --release --no-run --locked --offline;
cargo fmt --all -- --check.

The runner selects affinity 0–15; obtain machine authorization before use.
Model resources explicitly select 16 PCS workers; no global Rayon parallelism
or security change. Explicitly ignored tests are not part of ordinary Workspace
testing; real fixture tests are selected by the runner.
