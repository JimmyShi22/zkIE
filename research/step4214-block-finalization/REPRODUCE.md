# Reproduction and saved-proof replay

Use the approved internal evidence directory as `$EVIDENCE`, checkout measured source e8eaeb7e894728f211111d929a71f6df13f3b8bc, and load its `final-env.sh`. That retained environment pins the original fixture directories, immutable input/weights/tables, independent integer outputs and publication/proof files. Private paths are deliberately absent here.

Actual final commands (CPU affinity 0–15, PCS16/otherwise serial):

```sh
source "$EVIDENCE/final-env.sh"
cargo test --release --locked --offline -p zkie-gpt2-124m-block --all-features --test causal_softmax_model --no-run
taskset -c 0-15 "$EVIDENCE/final/model-tests" --ignored --exact real_60_independent_bucket_model --nocapture --test-threads=1
taskset -c 0-15 "$EVIDENCE/final/model-tests" --ignored --exact independent_bucket_saved_proof_verifier --nocapture --test-threads=1
taskset -c 0-15 "$EVIDENCE/final/model-tests" --ignored --exact independent_bucket_basic_16_and_512 --nocapture --test-threads=1
cargo test --workspace --all-features --release --locked --offline --no-fail-fast -- --test-threads=1
cargo test --workspace --all-features --locked --offline --no-run
cargo test --workspace --release --locked --offline --no-run
cargo fmt --all -- --check
```

For existing proof validation only, use `replay/verify-existing.sh`; it does not regenerate a proof. The saved binary is copied before later builds, and its hash appears in EVIDENCE.md. The verifier reads saved publication/trusted identity and successful proof, reconstructs the pinned statement from exact fixtures/oracle, authenticates static weights and verifies independently. Public raw input (60×768 Q12) and output (64×768 Q12, padding zero) are retained separately. Output bytes came from the oracle only after the executable asserted exact equality of every element.

`replay/checksums.sha256` and manifest pin all required files; use `sha256sum -c` in the retained environment before replay. No credentials or private data are embedded in the public repository. The internal source bundle, current/old proof archives and raw failure/pass logs are retained. Do not substitute a newly generated proof for replay.

Offline mixed reference:

```sh
python research/step4214-block-finalization/reference.py --fixtures "$FIXTURES" --capture "$CAPTURE" --gelu-table "$GELU_TABLE" --fc "$FC_FIXTURES" --projection "$MLP_PROJECTION_FIXTURES" --baseline "$RNE_NUMERIC" --out "$EVIDENCE/numeric"
python research/step4214-block-finalization/compare_frozen.py --old "$OLD_4213_NUMERIC" --mixed "$EVIDENCE/numeric/mixed" --capture "$CAPTURE" --out "$REPORT_OUTPUT"
```

The latter reads existing four-policy outputs and the same capture; it produces frozen-comparison.json and max-coordinate-union.csv without proof work. Historical strategy identities, numeric hashes and measured-vs-offline distinctions are in REPORT.md. Same-input attribution is reused from ../step4213-unified-rescale/ATTRIBUTION.md. A future full-model rerun should use fresh evidence paths so original successful bytes/logs remain unchanged.
