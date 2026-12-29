# Reproduce Step 4.2.17.4

Serial source141bff1ce80b8120e6704984b365063160a8697d; final parallel source21f8d2238cc828e8613563556c1a094ac3e0ef30. Native component probe source9c94adf9137b96fbf1c4e40553cd485285b70d60 differs from final only in an execution-pool test correction. Use each retained lockfile and frozen fixture bundle. Do not substitute regenerated inputs or reference tensors.

Internal archive cases: final512-cap27-90-25 is the successful serial baseline; final512-cap28-90-26 is the user-stopped partial serial successor. Four final parallel cases are final512-parallel-cap27-90-25, cap28-90-26, cap29-90-27 and cap30-90-28. Each complete case has env.sh, source.json, publication.bin, publication-id.bin, proof.bin and SHA256SUMS.json. Fixed public input/output and intermediate integer references are referenced by env.sh and fixture-pins.json. EVIDENCE.sha256 covers logs and artifacts without publishing large files or private paths.

```sh
. "$EVIDENCE/final512-parallel-cap27-90-25/env.sh"
unset ZKIE_GLOBAL_STACKING_ONLY
taskset -c 0-63 cargo test --release --locked --offline \
 -p zkie-gpt2-124m-block --all-features --test causal_softmax_model \
 real_60_independent_bucket_model -- --exact --ignored --nocapture
# Fresh process, same saved proof and publication, no regeneration:
taskset -c 0-63 cargo test --release --locked --offline \
 -p zkie-gpt2-124m-block --all-features --test causal_softmax_model \
 independent_bucket_saved_proof_verifier -- --exact --ignored --nocapture
cargo test --workspace --all-features --release --locked --offline -- --test-threads=1
cargo test --workspace --release --no-run --locked --offline
cargo test --workspace --all-features --no-run --locked --offline
cargo fmt --all -- --check
cargo run --release --locked --offline -p zkie-core --features research-test-hooks \
 --example step42174_capacity_pow_preflight
# Each probe creates one research-owned pool; production uses Engine resources.
cargo run --release --locked --offline -p zkie-core --features research-test-hooks \
 --example step42174_grinding_probe -- 25 64 1701
```

The historical test name selects L500/T512 from ZKIE_BLOCK_LENGTH. Each full run uses target90, exact explicit PoW budget, PCS64, CPU0–63 and serial other computation. Cap/PoW change the existing frozen policy/identity; pool size does not. Native parallel grinding can choose a different valid witness, so serialized proof bytes need not match a different run; integer results and verification obligations must match. The serial27-new-verifier-replay log verifies the preserved serial proof using the parallel executable.

Runs are bounded by the manager lease and180GiB address-space guard. Reconfirm resources before reproduction; successful constructor checks alone do not guarantee memory or runtime. Small90-second Opening probe timeouts and the initial test byte-equality failure remain in raw evidence. They are not successful full Model results. No failed regular test was marked ignored. Whole-process CPU/RSS includes controls; normal HWM is captured before controls. Timers are nested as described in REPORT.md.
