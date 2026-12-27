# Real GPT-2 attention score

This experiment extends the 64-token real-weight Q24 LN + QKV model through the exact scaled score, and stops before masking or Softmax. The computation, integer bounds and range-domain restriction are in [DESIGN.md](DESIGN.md); observed distributions and hashes are in [numeric.json](numeric.json).

The inputs reuse the same capture and the `openai-community/gpt2` revision documented in [Step 4.2.2](../step422-qkv/NUMERICS.md). Produce `validation-Y24.i64le` with the existing [Q24 reference](../step4221-q24/README.md), then generate independent score fixtures:

```sh
python research/step423-attention-score/numeric.py \
  --qkv "$QKV_DIR/validation-Y24.i64le" \
  --native-qkv "$BASELINE_DIR/validation-q12.npz" \
  --native-capture "$CAPTURE_NPZ" --out "$SCORE_DIR"
export ZKIE_QKV_DIR="$QKV_DIR" ZKIE_SCORE_REFERENCE="$SCORE_DIR/score.i64le"
export ZKIE_SCORE_PROOF="$SCORE_DIR/score-proof.bin"
cargo test --release --locked -p zkie-gpt2-124m-block --features research-test-hooks --test attention_score_model real_64_score_model -- --ignored --exact --nocapture
cargo test --release --locked -p zkie-gpt2-124m-block --features research-test-hooks --test attention_score_model verify_saved_score_proof -- --ignored --exact --nocapture
```

The second command starts an independent verifier process and loads the saved proof. The score comparison on the causal lower triangle uses same-inference native FP32 Softmax input before Softmax; the upper triangle in that capture is masked and is excluded. The full-tensor FP32 comparison is an offline reconstruction from captured QKV, not a native score capture. Error includes upstream fixed-point effects. Raw captures and large proof files remain outside the repository; their hashes are in the report and numeric manifest.
