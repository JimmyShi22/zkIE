# Reproduction

Provision the real captured fixtures described in the previous [artifact manifest](../step424-causal-softmax/artifact-manifest.json), and set `ZKIE_QKV_DIR`, `ZKIE_SOFTMAX_NUMERIC`, `ZKIE_SOFTMAX_BITS=14` and `ZKIE_SOFTMAX_PROOF` to local paths. Use the same Release toolchain, research security 32 / PoW 10 and an isolated 16-core allocation. Set `RUST_TEST_THREADS=1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1`.

```sh
cargo test --release --locked --offline --workspace --no-run
cargo test --release --locked --offline -p zkie-core --test pcs_execution --test row_sum --test tensor_views --test tensor_projection -- --test-threads=1
cargo test --release --locked --offline -p zkie-graph --test rne_score --test q14_round_tail_lookup -- --test-threads=1
cargo test --release --locked --offline -p zkie-gpt2-124m-block --features research-test-hooks --test causal_softmax_model --no-run
```

Use the executable printed by the final command, under the provisioned 16-core CPU affinity, with `real_model_commit_inference_prove_verify --ignored --exact --nocapture`. `research/step424-causal-softmax/measure.py` wraps that executable to record process CPU and peak RSS. Invoke `independent_saved_softmax_verify --ignored --exact --nocapture` in a separate process with `ZKIE_SOFTMAX_PROOF` pointing to the saved proof. Run `execution_configuration_preserves_model_identity_and_output --ignored --exact --nocapture` for the one-versus-16-worker model check. The logs describe ignored historical long tests and must not be read as results for them.
