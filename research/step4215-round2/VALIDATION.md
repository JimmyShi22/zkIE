# Validation and reproduction

Executable source cb298cf (parent4abe716); final documentation-only commit is reported at delivery. Source/tree/binary hashes in replay-hashes.json and internal manifest. First attempt4abe716 failed only the old expected table-domain assertion before Commit/Prove; cb298cf derives the assertion from the configured table. No discarded proof is presented as accepted.

Actual final run: real_60_independent_bucket_model,exit0,60.554s including41 mutation controls and configuration checks. Successful proof then independently verified by independent_bucket_saved_proof_verifier in a separate process,exit0,2.177s wall. T16/L16 andT512/L65 independent_bucket_basic_16_and_512,exit0,20.332s wall; no full proof at those sizes. All output and padding equality uses frozen4.2.14 integer references; all intermediate stage comparisons passed. Model negative controls include wrong clip/table configuration and previous-round proof rejection.

Workspace runtime:104 test/doc-test harnesses,325 passed,0 failed,52 explicitly ignored,88.968s wall. The additional ignored real-table test was separately run and passed; existing51 ignored tests were not silently changed to ignored. Debug all-feature test targets,Release default-feature test targets,default real-model check and fmt all passed(exit0);results recorded in log-hashes.json.

Targeted: positive-part bound/config/endpoint controls; GELU4 library tests including sign/ties/aligned-bit encoding,wrong index/output/missing link; actual EXP zero-prefix exhaustive mapping; T16/T64/T512 clip12 Compute equality; Q10/Q12/Q14-input Q20-output nonzero endpoint rejection. Local comparative proofs all verified; no component timing is counted as full-model acceptance.

Commands (run only in an authorized environment with pinned assets from the internal manifest):

```sh
# Frozen final model executable, configured with L60/T64 and clip12/Q14/Q15
source "$EVIDENCE/final-env.sh"
taskset -c 0-15 "$EVIDENCE/final/model-tests" --ignored --exact real_60_independent_bucket_model --nocapture
# Replay existing bytes, without generating another proof:
"$EVIDENCE/replay/verify-existing.sh"
sha256sum -c "$EVIDENCE/replay/checksums.sha256"
# Regular regression actually executed:
cargo test --workspace --all-features --release --locked --offline --no-fail-fast -- --test-threads=1
cargo test --workspace --all-features --locked --offline --no-run
cargo test --workspace --release --locked --offline --no-run
cargo check --release --locked --offline -p zkie-gpt2-124m-block
cargo fmt --all -- --check
# Exact table reproduction from the authenticated old table:
python3 research/step4215-round2/exp_tail_check.py "$OLD_Q14_Q15_TABLE" "$NEW_CLIP12_TABLE"
# Local comparisons: research-only examples,not production model exports
cargo run --release --locked --offline -p zkie-core --features research-test-hooks --example step4215_clip_compare
cargo run --release --locked --offline -p zkie-core --features research-test-hooks --example step4215_affine_compare
cargo run --release --locked --offline -p zkie-graph --features research-test-hooks --example step4215_exp_compare -- "$OLD_Q14_Q15_TABLE"
```

The internal replay environment includes explicit clip12,new table digest,all weight/input pins,PCS16/CPU0–15/security32/PoW10,and paths for saved proof/publication/output. It does not depend on a floating table regeneration. Large artifacts are retained internally,not committed.

Directory audit before source freeze and delivery: Core shared relations/PCS; Graph existing Tensor directories; Engine optional diagnostics; Models explicit instance support; Research comparisons/reports. Physical Rust module paths match declarations. No new reverse dependency or public production test hook. Gist engineering rules are unchanged; fixed revision4b675ab3012677a9ecd7ab5b2c030f56be38292f remains the task reference.

Manifest assembly initially hashed the copied replay script before updating its round-two path. Checksum verification caught that single script mismatch; the script hash was finalized and the entire manifest rechecked. Proof,public input/output,binary and execution logs did not change; no test or proof regeneration was needed. Original checksum failure retained.
