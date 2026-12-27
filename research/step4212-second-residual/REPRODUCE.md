# Reproduction

Use the pinned checkpoint and capture digests in the internal replay manifest (REPLAY.md). Numerical
work, builds and proof runs require an authorized test-machine allocation.
Set PCS execution resources to 16 threads; all other calculations remain
serial. Use Release with the unchanged 32-bit research / 10-bit PoW settings.

1. Generate the independent integers with reference.py --residual FILE
   --weights FILE --capture FILE --table FILE --old-ln2 FILE --old-fc FILE
   --old-gelu FILE --old-projection FILE --out DIRECTORY.
   The residual, weight and capture SHA256 are checked by the script.
2. Set the established QKV, Softmax, attention projection, LN2 weight,
   c_fc weight, GELU table and c_proj weight fixture environment variables.
   Set ZKIE_REFERENCE60 to output-q12.i64le, ZKIE_GELU_REFERENCE to
   gelu-q14.i64le, and ZKIE_STAGE_REFERENCE to the new numeric directory.
3. Set ZKIE_EVIDENCE to a fresh evidence directory and CARGO_TARGET_DIR.
   Run bash research/step4212-second-residual/run.sh. It compiles the
   actual Gpt2Block integration test, runs the full real60 proof and controls,
   starts a separate saved-proof verifier process, then runs T16/T512 basic
   Commit/Inference and precision identity tests.
4. Run cargo test --workspace --locked --offline for ordinary tests;
   explicitly ignored historical/fixture long tests stay ignored. Run
   cargo test --workspace --release --locked --offline --no-run,
   cargo build --release -p zkie-gpt2-124m-block --lib --locked --offline,
   and cargo fmt --all -- --check.
5. Run collect.py --evidence ROOT --out REPORT_DIRECTORY, where ROOT/final
   contains the final model log. It extracts raw counters and nested scopes;
   do not add nested inclusive durations together.

Original failure logs are retained alongside corrected runs. Intermediate
candidate data is not substituted for final executable-source evidence.
No credentials, host addresses or private architecture locations are needed
in the public reproduction records.

For saved-proof-only verification, follow REPLAY.md; do not run the full
benchmark script when only replaying existing evidence.
