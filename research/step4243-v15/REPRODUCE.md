# Reproducing the fixed-bucket experiment

Use the captured, authorized GPT-2 block-0 fixture files documented in the previous QKV and Softmax research. Keep large captured inputs, static publications, and proofs in an authorized evidence store. Set `ZKIE_QKV_DIR` to the directory containing `validation-X.i64le`, `validation-W.i64le`, and `validation-B.i64le`; set `ZKIE_SOFTMAX_NUMERIC` to the directory containing `exp-q14-q20.i64le` and `P-q14-q20.i64le`. The independent reference starts from the 60 real quantized input rows and recomputes LN, QKV, score and Softmax. It optionally cross-checks the preexisting 64-token Q51 `score.i64le`; the reproduction script supplies this file and checks its SHA-256. Do not substitute another input silently.

```sh
export ZKIE_SCORE_FILE=/path/to/score.i64le
export ZKIE_QKV_DIR=/path/to/qkv-fixtures
export ZKIE_SOFTMAX_NUMERIC=/path/to/softmax-fixtures
export ZKIE_EVIDENCE=/path/to/output-directory
bash research/step4243-v15/reproduce.sh
```

The script constructs the full unpadded 60-token integer reference, compiles the Release Model test, runs the 60-token publication/Model and a separate process loading its saved public commitment and proof, then runs a 64-token comparison and the 16/512 bucket checks. It uses a configurable CPU affinity (`ZKIE_CPUSET`, default `0-15`) and the model fixture uses 16 PCS workers. The fixture pins research security to 32 bits with 10-bit PoW; these are not production security parameters. `cargo test --offline --release --workspace --no-fail-fast -- --test-threads=1` is the separately recorded ordinary workspace regression; `cargo test --offline --workspace --no-run` compiles Debug test targets. Explicitly ignored historical end-to-end tests are not included.

The 16-capacity test performs a full real-input proof and verification on a fixed graph. The 512-capacity test performs Commit and Inference, not a full 512 proof. The unified 60-token test also exercises a 65-row input in the 512 bucket: its first 60 rows are real and its remaining five are zero-valued synthetic rows. The selection and mask unit tests cover every legal L from 1 through 512 and reject 0 and 513.
