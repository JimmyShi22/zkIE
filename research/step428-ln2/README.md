# Step 4.2.8 reproduction

The formal entry is `Gpt2Block`. Run `reference.py` with the authenticated
prior residual output, the pinned `openai-community/gpt2` snapshot, the native
capture and an output directory. It verifies source hashes and emits Q12 LN2
weights, input, output, remainders, auxiliary values and error statistics.
See DESIGN.md for the integer relation, enforced range and remaining commitment
limitation. The exact fixture source and digests are in evidence/numeric-results.json.

For full-model Release verification, set `ZKIE_EVIDENCE`, `ZKIE_QKV_DIR`,
`ZKIE_SOFTMAX_NUMERIC`, `ZKIE_SOFTMAX_TABLE`, `ZKIE_PROJECTION_NUMERIC`,
`ZKIE_LN2_NUMERIC`, `ZKIE_REFERENCE60` to the generated LN2 output,
`CARGO_TARGET_DIR` and the offline Cargo environment. Optional
`ZKIE_CROSS_BITS`, `ZKIE_CROSS_TABLE`, and `ZKIE_CROSS_NUMERIC` enable the
cross-precision rejection. Run `run.sh` on an approved exclusive 16-CPU
machine; it measures the actual entry, saves proof and commitments, verifies
in an independent process, and checks T16/T512 construction and inference.
T512 full proof is not run by this script. Run Workspace regular tests and
Debug/Release test-target compilation separately; retain their logs.

The current same-source A/B/D comparison, proof and test evidence, and remaining
limitations are in ABD-REPORT.md. Earlier reports remain historical checkpoints.
A is the default; B and D require explicit instance configuration.
