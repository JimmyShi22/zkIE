# Step 4.2.4.4 structure-only closeout

Tested source commit: 9e9449c287167fa1159c7d64532d2db3cc2dd0ec, tree e3d5436e57b6441ddfb00414f4083749515611fa. The worktree was clean at test start. The delivery adds only this report, plan status, directory inventory and evidence text afterward. Baseline: d987565cadf52fce33026f604d2523f4c87b60ea. See [plan](ARCHITECTURE-FINISH-PLAN.md), [reproduction](REPRODUCE-ARCHITECTURE.md), [measurement output](evidence/architecture-results.txt), and [artifact hashes](evidence/architecture-artifacts.sha256). Full logs, input fixtures and proof are retained in the authorized evidence store.

## Responsibilities and migration

* The sole formal Block Model entry is model/block.rs, type Gpt2Block. Instance parameters are in config/parameters.rs; model-specific publication and binding are in model/publication.rs. Earlier component entry points remain for independent component testing.
* Engine retains its generic StaticSetId, per-bucket BucketCommitment, selection and verifier-owned ApprovedBuckets registry. Workspace reference audit found the old PublishedGraphs and ModelCommitment used only in their own historical test; those types and that test were removed. Static-record binding and independent-bucket tests remain.
* Graph native DataNode terminal moved to data_node/native_terminal.rs; the native broadcast OpNode is op_node/broadcast::Broadcast. BroadcastBit selects and repeats one Boolean slice; BroadcastSum proves a field sum and broadcast; repeated-prefix binds compact and expanded committed encodings. These are distinct relations or encodings, still used in tests/graph support, and remain separate.
* Core axis_map.rs owns reusable MLE axis mapping. Tensor protocol modules are bit_view.rs, broadcast.rs, projection.rs, repeated_prefix.rs and row_sum.rs. Standard module declarations follow the physical layout; no engine model-specific dispatch was added. Public Rust module paths changed; mathematical statements, Transcript labels, serialization and frozen numeric configuration were retained.

## Same-machine real Model benchmark

Captured GPT-2 124M block 0, 60 tokens in T64, 12 heads, Q51 Score, Q14 EXP, Q20 probability, Release, 16 PCS threads, 32-bit research security / 10-bit PoW, same input file hashes and same Xeon 6982P-C test host. Single observations, identical measurement wrapper and process scope; the measured process includes negative controls.

| Metric | d987565 baseline | Closeout |
|---|---:|---:|
| Commit | 0.365548 s | 0.367856 s |
| Inference | 0.246762 s | 0.245011 s |
| Prove | 20.725783 s | 20.803648 s |
| Verify | 0.619411 s | 0.625149 s |
| Prover PCS commitments / openings | 281 / 418 | 281 / 418 |
| Proof size | 9,369,388 B | 9,369,388 B |
| Process peak RSS | 559,164 KiB | 564,096 KiB |
| Whole-process average CPU | 674.50% | 676.71% |

The prove difference is +0.38%, verify +0.93% and RSS +0.88% for one run. No obvious regression is observed in this sample; repeated-run variance was not measured. Peak RSS is comparable here because both use the same T64 test wrapper and negative controls, not a different-size inference run.

## Compatibility and tests

The baseline saved proof and its public commitment and identity were verified by the new Gpt2Block verifier in a separate process, without regeneration; old artifact hashes were unchanged before and after. The newly generated proof, commitment and identity also match the baseline byte for byte. Both runs report ProofDAGId 7d8328b1ba0c445e5ab6faeebe1364f88ff6b5e5d767c7a6e43057b27b9b3063. Saved proof SHA256 is 20b6b72250b4f0c7cd97ef8b844a30c4a028fd75817bc917593334975fe96549, publication SHA256 ef0e4597ae17dba6e1524281016890bec71cb43aa5376b9f36d6e4a26fdb752b. Compatibility applies to this saved proof and configuration, not every historical proof.

* Formatting and Debug workspace test-target compilation passed. Release ordinary Workspace regression completed 89 groups: 247 passed, 0 failed and 38 previously ignored. The baseline had 248 passed; the difference is the removed obsolete all-bucket publication test.
* Real 60-token Model Commit, Inference, Prove and Verify passed. The independently built integer reference matched all 49,152 padded positions; Claim closure and rejection of wrong bucket/publication, C, mask, EXP, missing proof, opening, range, identity, request length and cross-request witness were exercised.
* A fresh process accepted the newly saved proof and another fresh process accepted the original baseline proof. T16 and T512 passed selected-bucket construction, commitment and inference checks; T512 at L=65 uses 60 captured and five synthetic inputs and did not run a complete proof. Q10/Q12/Q14 fixture-backed lookup-boundary checks passed.
* No new operator, precision change, protocol optimization or Attention×V was added. Historical research reports were not rewritten. Research security parameters are not production security; no independent security audit or native FP32 bit-exact claim is made.
