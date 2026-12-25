# Tensor attention score and direct Claim reduction

This experiment extends the existing 64-token real-weight LN + QKV + Score Model. It preserves Q24 operands, exact Q48 products represented at Q51, and the signed 28-bit constrained Q/K domain; it does not add masking or Softmax. For captured data and an independently generated integer score reference use the [previous experiment](../step423-attention-score/README.md).

The proof groups 12 heads into a 16-head zero-padded tensor. One sumcheck reduces the score relation to two operand claims. Each operand additionally has a tensor-wide range proof. A deterministic view decomposition routes those four claims into the QKV source chunks, where claims on the same polynomial are merged. The resulting claims reduce directly through the projection and then LayerNorm; the 48 dynamic QKV output openings of the prior version are not generated. Static bias and weight openings still occur. The view, merges and returned producer claims are all necessary parts of the end-to-end verification.

Public reference: DeepProve `f79de4324971855517f98f1bad96be33ed87d058`, especially [`zkml/docs/src/einsum_parts/proving.md`](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/zkml/docs/src/einsum_parts/proving.md) and [`zkml/src/iop/same_poly.rs`](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/zkml/src/iop/same_poly.rs). Its repository license restricts use and redistribution. The implementation here uses independently developed composition of the existing zkIE protocols; no DeepProve source is included.

Reproduce against the same fixtures as the prior experiment:

```sh
export ZKIE_QKV_DIR="$QKV_DIR" ZKIE_SCORE_REFERENCE="$SCORE_DIR/score.i64le"
export ZKIE_SCORE_PROOF="$SCORE_DIR/tensor-score-proof.bin"
cargo test --release --locked -p zkie-gpt2-124m-block --features research-test-hooks --test attention_score_model real_64_score_model -- --ignored --exact --nocapture
cargo test --release --locked -p zkie-gpt2-124m-block --features research-test-hooks --test attention_score_model verify_saved_score_proof -- --ignored --exact --nocapture
```

The second command is a separate process that reads the first command's saved proof. The prior score proof has a different protocol version and DAG identity; it is not presented as compatible with this model. See [RESULTS.md](RESULTS.md) for measured counts, limitations and hashes.
