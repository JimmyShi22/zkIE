# Reproduction and evidence

Use the same pinned GPT-2 checkpoint, weight files, Q12 input, integer references
and tables documented in ../step4216-single-block/REPLAY.md and its fixture
manifest. No new input, table, precision or mathematical relation is generated.

For each fixed pair set ZKIE_PCS_SECURITY and ZKIE_PCS_POW in the existing
real-fixture environment. Use distinct ZKIE_PUBLISHED_COMMITMENT,
ZKIE_PUBLISHED_ID and ZKIE_PUBLISHED_PROOF output paths. Never overwrite the
prior baseline archive. ZKIE_BLOCK_LENGTH=60, score operand width29, EXP
support12, probability Q15 and the existing precision/rounding remain unchanged.

Full entrypoint (Release; CPU0-15; fixture ExecutionConfig PCS16):
    cargo test --release --locked --offline -p zkie-gpt2-124m-block --all-features \
      --test causal_softmax_model real_60_independent_bucket_model \
      -- --exact --ignored --nocapture

Replay the SAME saved publication/proof in another process:
    cargo test --release --locked --offline -p zkie-gpt2-124m-block --all-features \
      --test causal_softmax_model independent_bucket_saved_proof_verifier \
      -- --exact --ignored --nocapture

Use taskset -c 0-15 around both commands on the authorized benchmark machine.
The private archive contains exact resolved env/replay scripts, binary, source
and dependency pins, public Q12 input/output, length/bucket, original logs and
checksums. Large proofs/weights are deliberately not committed to Git.

The model test checks the independent final integer reference, padding and the
existing intermediate references, then runs the existing functional negative
controls and the two new parameter-publication mismatch controls. Its parameter
audit lists every constructed backend dimension and rejects a mismatched pair.
Replay reconstructs the same instance, reads authenticated public commitments,
and verifies the existing bytes without generating a new proof.

The 32/10 timings are the already accepted baseline, not a new benchmark.
A fresh replay checks compatibility. Failed fixed configurations have no proof
or performance result; preserve the original backend error and do not substitute
a different pair.

Measurement notes: phase timings are wall seconds; PCS counters/times are
inclusive, not extra time to add to Prove. Static Commit PCS and Prove PCS are
reported separately. Normal VmHWM is captured after successful Verify before
negative controls; whole-process HWM also includes controls and is not the
normal benchmark peak. Verifier initialization and static authentication are
reported separately from Verify, using the existing baseline convention.
