# Reproduce
Use the same authorized fixtures and environment described in
../step4210-gelu/REPRODUCE.md. Numerical reference uses the archived
signed-table output, not this implementation's Compute.

    python research/step42101-gelu-symmetry/compare.py --old-table "$OLD_TABLE" --input "$MLP_Q24_INPUT" --old-output "$OLD_GELU_OUTPUT" --out "$GELU_NUMERIC"

Set ZKIE_GELU_TABLE to GELU_NUMERIC/gelu-correction-q12-q14-c5.i64le.
Set ZKIE_REFERENCE60 to the original signed-table independent output.
Other fixture environment variables and 16-thread PCS resources are unchanged.

    bash research/step42101-gelu-symmetry/run.sh
    cargo test --workspace --locked --offline
    cargo test --workspace --release --locked --offline --no-run
    cargo fmt --all -- --check
    cargo check -p zkie-gpt2-124m-block --lib --no-default-features --locked --offline

The runner executes the actual Gpt2Block test entry, then a separate process
loads the saved proof/publication/identity. It does not regenerate a proof
inside the independent verifier. T16/T512 checks are basic Commit/Inference,
not full proofs. Use only authorized machine resources and fixture access.
The committed half-table is under data/; compare.py binds it to the previous
interval-certified signed table and validates every grid value and real output.
