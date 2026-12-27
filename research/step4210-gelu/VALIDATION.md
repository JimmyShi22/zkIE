# Final validation — Step 4.2.10

The executable source tested is 53b1eaceae6c663e67e8bff2879368995031752e,
tree b8cfaa0c35a75526f6ec19d67833eb44b2663162.
The subsequent report commit changes documentation, collected results and
reproduction assets only. source.sha256 binds all 474 tracked Rust files,
Cargo manifests/lock and test fixtures; source-identity.json records its hash.
No executable source was changed after the final regression began.

## Executed checks

| Actual command / entry | Result |
| --- | --- |
| cargo test --workspace --locked --offline | 103 target summaries; 314 passed, 0 failed, 49 explicitly ignored, 0 filtered; exit 0, 900.55 s wall |
| cargo test --workspace --release --locked --offline --no-run | exit 0; test targets compiled, not executed by this command |
| cargo fmt --all -- --check | exit 0 |
| cargo check -p zkie-gpt2-124m-block --lib --no-default-features --locked --offline | exit 0; default production build without research hooks |
| real_60_independent_bucket_model, Release + research-test-hooks | 1 passed, exit 0; complete Gpt2Block C/I/P/V and 196608 integers equal independent reference |
| independent_bucket_saved_proof_verifier, separate process | 1 passed; reads the saved proof/publication/identity, no proof regeneration |
| independent_bucket_basic_16_and_512 | 1 passed; T16/L16 and T512/L65 Commit/Inference, prefix reference and zero padding |
| projection_precision_budget_changes_dag | 1 passed |
| GELU standalone boundary/rounding and round-trip/rejection tests | 2 passed; also included in Workspace total |

The full real-model entry runs 35 proof-mutation rejection assertions plus
statement, context, static-weight/table and configuration rejection checks.
Four new proof mutations cover GELU index, rounding, missing activation and
missing feature-chunk proof. Upstream Mask, range, lookup, missing branches
and claim-routing controls remain. The log reports aggregate success, while
the exact assertion list is in tests/causal_softmax_model.rs at the tested
commit. These checks establish the executed cases; they are not an exhaustive
formal correctness claim.

The 49 ignored Workspace tests retain their pre-existing explicit exclusions.
The four selected fixture tests above were separately invoked with --ignored;
do not add them to the Workspace count as if they ran there. No ordinary test
was made ignored for this stage.

## Identity and compatibility

Final DAG: 7be482817fa8466d5ddd8cf3b47710baa2485659af94d78baa8c125e118ce2ac.
New GELU output shape and approved table/configuration are bound into model
publication and DAG identity. Public commitment format is v6-gelu; proof
format is v18-gelu. The prior c_fc-only proof is intentionally not compatible
with the extended model. Previous-format rejection is covered by ordinary
tests; no unchanged-DAG or byte-compatible proof claim is made.

Saved proof SHA256:
33508a94daa0e0b3ac54ee76e526536021b46bd8fadfbbe442a70414b6e61262.
Publication SHA256:
38e8f177d59c3a1255175af9ef7ff29462bffb9049b7c6e638201203f1048cb8.
Identity SHA256:
ff34ec613e3a4c8469f5c3110bc817263a4fb874a0ea882075da25a4b1bd8518.

## Scope and retained evidence

Sanitized logs are under evidence/. artifact-manifest.json records hashes of
the original raw logs, proof, publication, identity, reference and measured
binary. Large artifacts stay in the authorized evidence archive. Absolute
machine paths are deliberately omitted from this public report.

Intermediate contract-test and default-feature build failures remain
archived with their corresponding source scope. The successful intermediate
run preceded the final feature-isolation correction; it is not substituted
for final-source validation. The final run is identified as final/ in the
manifest.

Only Q12-input/Q14-output/C5 has a complete real-model proof. The other
35 candidates have numerical analysis; the nonnegative-table alternative
has mathematical/storage analysis but no proof-cost benchmark. T16 and T512
have the basic checks above, not full proofs. No native 512-token accuracy
claim, mlp.c_proj integration, or full production-security claim is made.
Research security remains 32-bit / 10-bit PoW.
