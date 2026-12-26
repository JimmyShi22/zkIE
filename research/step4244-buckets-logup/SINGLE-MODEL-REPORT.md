# One GPT-2 Block Model lifecycle

Baseline: 70bffd08f0cba392176ecea269f90d61393c25c5. Final tested source: b6d1222206311f886f7c375fd371d62537467f1c, tree 44e1850bf61d40c8b79ce8068b5aaae89778d756. The worktree was clean at test start. Delivery adds only documentation, plan status and evidence afterward. [Plan](SINGLE-MODEL-PLAN.md), [reproduction](SINGLE-MODEL-REPRODUCE.md), [test output](evidence/single-model-results.txt), [artifact hashes](evidence/single-model-artifacts.sha256).

## Implementation

Gpt2Block is the only production Model implementation in the real GPT-2 Block crate. Block defines the public Input, Output, Statement, Commitments, Witness and Proof types and owns the request-bound Model context. Block explicitly constructs the per-bucket commitment, request key and forward execution; components supply graph, deterministic computation and proof-relation logic. Intermediate LN, projection and score witness data are held directly inside the Block witness rather than in nested Model contexts. Proof routing and verification remain in the component relations called by Block.

LayerNorm, QKV projection, score and Softmax are internal components and no longer implement Model. Their independent regression uses adapters located in integration tests and a hidden component-testing interface; those adapters are not formal model entries. Previously separate test helpers remain for standalone relation checks. No Model-specific Engine logic was added. Subsequent operators extend Block and its graph. Rust public stage-model paths changed; existing proof encoding, Transcript, numerical configuration, bucket commitments and backend settings were retained.

## Same-machine real 60-token comparison

GPT-2 124M block 0, 60 captured tokens in T64, 12 heads, Q51 Score, Q14 EXP, Q20 probability, Release, 16 PCS threads, 32-bit research security / 10-bit PoW. Both runs used the same machine, input hashes, affinity and measurement wrapper. Each is one observation, not a timing distribution. Peak memory and CPU are for the same complete test process including negative controls.

| Metric | Baseline 70bffd08 | This run |
|---|---:|---:|
| Commit | 0.367856 s | 0.367389 s |
| Inference | 0.245011 s | 0.226146 s |
| Prove | 20.803648 s | 20.923713 s |
| Verify | 0.625149 s | 0.620861 s |
| Prover PCS commitments / openings | 281 / 418 | 269 / 418 |
| Proof size | 9,369,388 B | 9,369,388 B |
| Peak process RSS | 564,096 KiB | 550,068 KiB |
| Average process CPU | 676.71% | 672.79% |

Prove changed +0.58%, verify -0.69% and peak RSS -2.49%; these single measurements show no obvious regression but do not establish run-to-run variance. Instrumentation records 12 fewer prover commitment calls, all in the score interval, with opening count unchanged. The refactor removes repeated stage context lookups; those lookups invoked static-root checks, but individual removed calls were not separately instrumented. No change to proof constraints is inferred from timing or call counts. Proof bytes were directly compared as described below.

## Verification and compatibility

* The real Gpt2Block entry completed Commit, Inference, Prove and Verify. The independent unpadded integer reference matched all 49,152 padded positions, including 21,960 valid causal, 21,240 future and 5,952 padding positions. Wrong bucket/publication, C, EXP, mask, missing proof, opening, range, identity, input length and cross-request context were rejected by the exercised negative controls.
* Workspace ordinary Release regression: 89 groups, 247 passed, 0 failed, 39 ignored. The baseline had 38 ignored; the additional ignored test requires real fixtures and was separately run as a complete T16 Block proof. Debug workspace test targets and formatting also passed. Real Q10/Q12/Q14 lookup boundary tests and T16/T512 bucket construction/inference checks passed. T512 used L=65 with 60 captured plus five synthetic rows; no complete T512 proof or real 512-token benchmark was run.
* A fresh verifier process accepted the new saved proof and publication. A separate fresh process accepted the original 70bffd08 saved proof without regenerating it; old artifact hashes were unchanged before and after. New and old proof, public commitment and identity bytes match exactly. Both runs have ProofDAGId 7d8328b1ba0c445e5ab6faeebe1364f88ff6b5e5d767c7a6e43057b27b9b3063.
* Proof SHA256: 20b6b72250b4f0c7cd97ef8b844a30c4a028fd75817bc917593334975fe96549. Public commitment SHA256: ef0e4597ae17dba6e1524281016890bec71cb43aa5376b9f36d6e4a26fdb752b. Compatibility applies to this saved configuration and artifact, not all historical versions.
* Research security settings are not production security. This is functional regression evidence, not an independent security audit; no FP32 bit-exact claim is made. The numerical relations and security parameters were not intentionally changed.
