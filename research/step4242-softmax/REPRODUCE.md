# Reproduction

Use the authorized original capture, score and QKV inputs identified in `results.json` and the previous `../step424-causal-softmax/artifact-manifest.json`; do not replace the capture with a reconstruction. Store data and proofs outside the public checkout. Python needs NumPy; the proof commands require the repository's locked Rust dependencies.

```sh
python research/step4242-softmax/numeric.py --scores "$SCORE_Q51_I64LE" --capture "$NATIVE_CAPTURE_NPZ" --out "$NUMERIC_OUT"
ZKIE_SOFTMAX_NUMERIC="$NUMERIC_OUT" python research/step4242-softmax/certify_tables.py
cargo fmt --all -- --check
cargo test --offline --workspace --no-run
cargo test --offline --release --workspace --no-run
cargo test --offline --release -p zkie-gpt2-124m-block --features research-test-hooks --test causal_softmax_model --no-run
```

Select the executable reported by the last command as `MODEL_TEST_BIN`. Run with 16 dedicated logical CPUs and one test thread, with the original fixture and generated numeric directories:

```sh
export ZKIE_QKV_DIR="$QKV_FIXTURE_DIR" ZKIE_SOFTMAX_NUMERIC="$NUMERIC_OUT"
export RUST_TEST_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for bits in 10 12 14; do
  export ZKIE_SOFTMAX_BITS="$bits" ZKIE_SOFTMAX_PROOF="$PROOF_DIR/proof-q${bits}.bin"
  taskset -c "$CPUSET" python research/step424-causal-softmax/measure.py "$MODEL_TEST_BIN" real_model_commit_inference_prove_verify --ignored --exact --nocapture
  taskset -c "$CPUSET" "$MODEL_TEST_BIN" independent_saved_softmax_verify --ignored --exact --nocapture
  taskset -c "$CPUSET" "$MODEL_TEST_BIN" rejects_output_beyond_declared_probability_budget --ignored --exact --nocapture
done
```

The independent command reads the saved proof in a new process. Preserve proof and logs, compute their hashes, and record build configuration and CPU conditions. The external data hashes and results describe one capture, not a universal accuracy guarantee.
