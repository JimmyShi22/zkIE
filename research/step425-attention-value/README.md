# Attention × V: preliminary work

Status: incomplete; this is not a Model proof or acceptance report.

For each head, let integer P be Q20 and V be Q24. Then the unshifted
integer sum represents Q44. If every P is proved to be in [0, 2^20] and
every V is proved to be in [-2^27, 2^27-1], each product has absolute
value at most 2^47 and each partial sum for T <= 512 has absolute value
at most 2^56. The Goldilocks modulus is 2^64 - 2^32 + 1, so this is
strictly below its centered positive limit and i64::MAX. This is a
conditional arithmetic bound, not evidence that the current proof enforces
these premises: the V range, consumer claims, graph binding and complete
verification remain to be implemented and checked.

The reference.py program consumes the prior unpadded integer reference
probability and QKV files. It is an independent integer calculation, not
an FP32 comparison or a test of the user-facing model. It checks that
future probabilities are zero and computes the unpadded Q44 result; it
does not prove its inputs' origin or bounds.

Run: python3 research/step425-attention-value/reference.py --probabilities
<prior-reference60.i64le> --qkv <prior-reference60-qkv.i64le> --out <output.i64le>

The 60-row calculation produced Q44 output SHA-256
627869101bd0db63384cd1c06a16e3bf2fecda9d9aaef6da1c97b30c94d09982.
This observation is a calibration record, not an enforced bound.


Preliminary checks on this checkpoint:
- Graph rectangular row-major/Q44 unit test: 1 passed.
- Graph rectangular transpose-claim unit test: 1 passed.
- Earlier graph_compute integration test: 1 passed; it exercises the previous graph.
- Default Block library cargo check: passed, with warnings.
- attention_score_model integration target: compiled; not run.
- causal_softmax_inference: 1 ignored (real artifacts required), 0 passed.
- No end-to-end Attention × V inference or proof was run.

Component testing support is opt-in via component-test-support. Integration
tests activate it through a dev-dependency; an explicit test build can use
cargo test -p zkie-gpt2-124m-block --features component-test-support.
Default library configuration does not enable that feature.

Outstanding: formal model wiring; enforce V bounds and probability bounds
in the actual proof path; route and merge Q/K/V and P claims; freeze the
new graph identity; user-facing complete inference/proving/verifying,
independent verification, FP32 error decomposition, negative controls,
bucket coverage, workspace regression and comparable performance data.
