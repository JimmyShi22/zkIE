# Layout archive reproduction

Use the exact tested commit recorded in REPORT.md. All compilation and real-data
runs require the test-machine manager lease. The raw artifacts remain on that
machine; this repository contains only code and aggregate records.

```sh
cargo fmt --all -- --check
cargo test -p zkie-core --lib pcs::whir::layout::tests
cargo test -p zkie-gpt2-124m-block --features research-test-hooks --lib wire_format_tests
# ZKIE_CENSUS_PROOF26/30 identify the preserved v34 files:
cargo test -p zkie-gpt2-124m-block --features research-test-hooks --lib saved_v34_layout_roundtrip -- --ignored --nocapture
cargo test --workspace --all-features --release --locked --offline -- --test-threads=1
cargo test --workspace --release --no-run --locked --offline
```

For each cap, source that evidence directory's `env.sh`, which pins the same
500-token input, weights, reference outputs, security90, PCS64 and PoW17/28.
Run sequentially with CPU0–63:

```sh
taskset -c 0-63 cargo test --release --locked --offline -p zkie-gpt2-124m-block --all-features --test causal_softmax_model real_60_independent_bucket_model -- --exact --ignored --nocapture
taskset -c 0-63 cargo test --release --locked --offline -p zkie-gpt2-124m-block --all-features --test causal_softmax_model independent_bucket_saved_proof_verifier -- --exact --ignored --nocapture
```

The historical test name includes `60`; `ZKIE_BLOCK_LENGTH=500` selects T512.
The second command opens the saved proof in a separate process. Evidence checksums
cover proof/publication files, public input/output, fixture pins, configuration,
commands and logs. Keep those large/private artifacts internal.

The production v35 reader rejects v34 headers. The explicit research v34 reader
exists for archived-format inspection, not as an automatic verification fallback.
Routine compatibility and model tests do not resolve the pending human binding
Review inherited from 4.2.17.5.
