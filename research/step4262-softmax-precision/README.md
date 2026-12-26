# Step 4.2.6.2 reproduction

The design and assumptions are in [DESIGN.md](DESIGN.md); the complete
measurements and limitations are in REPORT.md and evidence/. The scripts take
paths via environment variables and do not download private input data.

Use the original checkpoint, native capture, saved Q51 score tensor, and the
independently reconstructed integer QKV tensor. Their exact SHA256 digests
are in evidence/numeric.json. Python needs NumPy and safetensors. Set
`ZKIE_EVIDENCE`, `ZKIE_SCORE_REFERENCE`, `ZKIE_QKV_REFERENCE`,
`ZKIE_GPT2_WEIGHTS`, and `ZKIE_NATIVE_CAPTURE`, then run
`reproduce_numeric.sh`. It regenerates and checks all ten direct Q14 tables
with a high-precision outward enclosure and computes independent results;
a mismatched fixture digest aborts.

For the full real model, set `ZKIE_EVIDENCE`, `ZKIE_NUMERIC`,
`ZKIE_TABLES`, `ZKIE_QKV_DIR`, `ZKIE_SOFTMAX_NUMERIC`,
`CARGO_TARGET_DIR`, and the previously used offline Cargo environment, then
run `run_models.sh` on the authorized 16-CPU host. It runs Q10–Q15 one at
a time, verifies each saved proof in another process, exercises negative and
DAG binding tests, and checks the T16/T512 inference paths where supported.
It also explicitly checks the unsupported Q16 natural projection and Q10
T512 configuration. The script creates proof files and full raw logs in
`ZKIE_EVIDENCE`; these need not be added to version control. Reuse the same
host, affinity, fixture and security settings for performance comparison.

Run `run_targeted.sh` for the output-precision configuration checks and
nonvirtual Q12 relation round trip. Run `cargo test --locked --offline
--workspace` for ordinary workspace tests; explicitly ignored cases require
their own fixtures and are not counted as passing tests. `summarize.py` and
`summarize_perf.py` generate CSV and plots from the recorded results.
Protocol scope times overlap and must not be summed.

For a clean final-commit run, set the same variables and execute
`final_validation.sh`; it checks the clean Git state, records the commit and
executable-source digest, runs workspace, Release build, targeted checks and
real-model tests, and hashes the resulting evidence.
