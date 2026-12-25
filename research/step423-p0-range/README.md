# Tensor range proof — Step 4.2.3 P0

The Core range component represents each offset value as Boolean bits. It chunks the bit axis into consecutive power-of-two groups whose combined row/bit dimensions fit the existing 20-variable capacity. A 28-bit, 65,536-element Q or K tensor uses groups of 16, 8 and 4 bits, for 1,835,008 committed bit values in total. There is no padding on the bit axis. The existing 12-to-16-head source padding remains part of the tensor and is checked by the established view and range constraints.

Each group has one bit-tensor commitment. One weighted product sumcheck reduces integer reconstruction; one Boolean sumcheck checks the bit relation. Their evaluations on the same bit tensor are merged through the existing multipoint reduction, then authenticated with one opening. The original source value is still opened at the reconstruction point and, where used as a Virtual input, its Claim is routed to its producer as before. The original signed/offset interval and finite-field bounds are unchanged. The tensor-shape backend is constructed with the same security and proof-of-work parameters; this changes neither the PCS backend protocol nor its security settings.

Reference: [FlashProve named tensor axes](https://github.com/anthropics/FlashProve/blob/c0b901329435f3060a9b98720529ef1d5575ae69/plan/tensors.py) and its [sumcheck interface](https://github.com/anthropics/FlashProve/blob/c0b901329435f3060a9b98720529ef1d5575ae69/prover/sumcheck.h), revision `c0b901329435f3060a9b98720529ef1d5575ae69`, Apache-2.0. This implementation independently composes existing zkIE protocols; it does not copy FlashProve code or implement its lookup range proof.

The proof DAG domain is versioned `zkie-numeric-proofdag-spec-v5-tensor-range`; score proofs use `zkie-attention-score-tensor-v3-range`. Earlier range-bearing proof encodings and DAG identifiers are not claimed compatible.

Reproduce the real model using the same captured fixtures described in [the score experiment](../step423-attention-score/README.md):

```sh
export ZKIE_QKV_DIR="$QKV_DIR" ZKIE_SCORE_REFERENCE="$SCORE_DIR/score.i64le"
export ZKIE_SCORE_PROOF="$SCORE_DIR/tensor-range-score-proof.bin"
export RAYON_NUM_THREADS=12 RUST_TEST_THREADS=1 ZKIE_RANGE_TRACE=1
cargo test --release --locked -p zkie-gpt2-124m-block --features research-test-hooks --test attention_score_model real_64_score_model -- --ignored --exact --nocapture
cargo test --release --locked -p zkie-gpt2-124m-block --features research-test-hooks --test attention_score_model verify_saved_score_proof -- --ignored --exact --nocapture
```

The second invocation independently reads the saved proof. The full result and scope are recorded in [RESULTS.md](RESULTS.md).
