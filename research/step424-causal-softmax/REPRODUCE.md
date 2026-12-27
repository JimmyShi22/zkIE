# Reproduction

Use the captured native NPZ and Q51 score tensor whose hashes appear in `artifact-manifest.json`. They and the real QKV fixture files are stored outside the repository. Obtain them from the authorized evidence store; do not replace the original same-run native tensors with reconstructions. The prior [QKV guide](../step422-qkv/README.md) describes the weight and input preparation. The JSON manifest records sizes and SHA-256 digests without machine-specific paths.

```sh
python research/step424-causal-softmax/numeric.py \
  --scores "$SCORE_Q51_I64LE" --capture "$NATIVE_CAPTURE_NPZ" --out "$NUMERIC_OUT"
python research/step424-causal-softmax/test_numeric.py
```

The numerical script checks the capture and score hashes and writes the tables, C, Q20 outputs and `results.json`. It uses Python Decimal and NumPy. Attention×V is an offline float64 calculation with the same captured V.

Compile the actual Model test entry point, with the research feature for negative tests:

```sh
cargo test --offline --release -p zkie-gpt2-124m-block \
  --features research-test-hooks --test causal_softmax_model --no-run
```

Use the executable path printed by Cargo as `MODEL_TEST_BIN`, choose an authorized single CPU as `CPU`, and provide the existing fixture directory and generated numeric directory:

```sh
export ZKIE_QKV_DIR="$QKV_FIXTURE_DIR" ZKIE_SOFTMAX_NUMERIC="$NUMERIC_OUT"
export RUST_TEST_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for bits in 10 12 14; do
  export ZKIE_SOFTMAX_BITS="$bits" ZKIE_SOFTMAX_PROOF="$PROOF_DIR/softmax-q${bits}.proof"
  taskset -c "$CPU" python research/step424-causal-softmax/measure.py "$MODEL_TEST_BIN" \
    real_model_commit_inference_prove_verify --ignored --exact --nocapture
  taskset -c "$CPU" "$MODEL_TEST_BIN" independent_saved_softmax_verify --ignored --exact --nocapture
done
```

The first command generates one complete proof and runs its in-process negative controls; the second starts a new process, reads that exact saved proof and uses a verifier constructed from static data and the reference output. The 32/10 research parameters are fixed in the test fixture. Each verification failure or missing file must remain visible; do not treat a partial run as acceptance. The historical score-model proof can be checked separately using `attention_score_model::verify_saved_score_proof` and its documented fixture variables.
