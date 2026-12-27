# Step 4.2.4.4 — independent buckets and native tensor domains

Tested source 806fca63e841548651e117b90185427b9a71ca45, tree 8f809fa91ceb970bdee7cb744965045450aaa83f, was clean. Delivery adds only report, plan, directory inventory and evidence text after testing. Baseline: 152001aed476a597ed706f8fca0f11e0a185c280. See [reproduction](REPRODUCE.md), [measurement output](evidence/results.txt), and [artifact hashes](evidence/artifacts.sha256). Full inputs, logs and proof remain in the authorized evidence store.

## Scope

Real GPT-2 124M block 0, 60 captured tokens in T64, 12 heads, Q51 score, Q14 EXP input, Q20 probability, Release, 16 PCS threads and 32-bit research security / 10-bit PoW. Affinity covered 16 logical CPUs on the same Intel Xeon 6982P-C host as the recorded baseline. These are research security parameters. Integer relations, quantization and masking remain unchanged. Proof and DAG encodings are versioned and not claimed compatible with old proofs. This is functional regression evidence, not an independent security audit.

Model definition identity is distinct from each approved bucket commitment. The verifier selects a trusted approved commitment using request length. The measured T64 run initialized only [64]; T16 and T512 initialized only themselves in basic tests. A separate-process verifier loaded the saved publication without recommitting.

## Real T64 Model entry point

| Metric | Baseline 152001ae | This run |
|---|---:|---:|
| Commit | 3.462 s | 0.36555 s |
| Inference | 0.258 s | 0.24676 s |
| Prove | 31.983 s | 20.72578 s |
| Verify | 0.668 s | 0.61941 s |
| Softmax prove | 24.541 s | 13.73422 s |
| EXP Lookup prove | 24.186 s | 13.39192 s |
| Prover PCS commitments / openings | 296 / 428 | 281 / 418 |
| Proof bytes | 10,154,905 | 9,369,388 |
| Published commitment bytes | 1,156,029 | 1,164 |
| Process peak RSS | 2,567,780 KiB | 559,164 KiB |

The baseline and this run use the same machine, PCS threads, release mode, request shape and security settings. These are single observations. RSS is not directly comparable: the baseline process also exercised T512 inference; this measurement covers T64 and its negative controls. Current whole-test wall/user/system: 23.502/157.428/1.093 s, average 674.50% CPU, including negatives rather than prove alone. Model initialization was 22.648 ms; verifier initialization 49.320 ms, with no static recommitment.

Prove intervals: score including LN/QKV 6.98363 s; Softmax 13.73422 s. QKV direct linear 0.31964 s and LN 5.30945 s are nested in score. EXP Lookup 13.39192 s is nested in Softmax. Component counts overlap: score 153 commitments / 235 openings, Softmax 127 / 183, QKV direct linear 0 / 4, LN 138 / 222; total prover 281 / 418 includes one operation outside those two component intervals. PCS commit/open times respectively were score 1.5443/3.2280 s, Softmax 3.4592/5.8266 s, QKV linear 0/0.2888 s, LN 1.1838/2.4115 s. These inclusive intervals cannot be summed as independent costs. QKV intermediate output Claim follows direct reduction without an independent intermediate QKV output opening; static input/weight/bias openings remain.

Lookup measured query inverse commit 1/0.00561 s, table inverse commit 1/0.04786 s, multiplicity commit 1/0.04776 s, query openings 4/0.03749 s and table openings 4/0.27819 s. Static table commitment is in Model Commit: one 19-variable commitment took 0.05033 s. With/without table wrapper difference was approximately 0.05145 s, an inclusive interval. Prove recorded 63 range checks, 407 product sumchecks and 229 merges; inclusive timings overlap PCS and other protocols. EXP Lookup remains the dominant measured component.

## Native domains

| Data | Logical shape | Commitment domain / MLE variables |
|---|---|---|
| LN row A or B | [64,1] | 64 / 6 |
| LN gamma or beta feature chunk | [256] | 256 / 8 |
| LN X feature chunk | [64,256] | 16,384 / 14 |
| QKV bias chunk | [1024] | 1,024 / 10 |
| QKV weight chunk | [1024,1024] | 1,048,576 / 20 |
| Softmax C | [12,64,1] | 1,024 / 10, with head padding |
| Score / probability or EXP query | [12,64,64] | 65,536 / 16, with head padding |
| EXP table and multiplicity | Q14 [-16,0] table | 524,288 / 19 |
| LN epsilon, one, L-min and target | public constants | verifier evaluation; no expanded committed tensor |

T16 row vectors have 16 logical elements but the current PCS requires a minimum 32-element domain. Query/table/multiplicity domains: T16 4096/524288/524288; T64 65536/524288/524288; T512 4194304/524288/524288. Query and table use independent MLE and PCS capacities. Index/value binding, frequency consistency, padding, table identity and Claim routing remain required.

Aggregated prover PCS domain counters, as variables: commitment count/time, opening count/time in seconds: 6: 3/0.000155, 12/0.03710; 7: 1/0.000068, 1/0.00120; 8: 19/0.00164, 7/0.01383; 10: 15/0.00246, 26/0.06359; 11: 4/0.00102, 4/0.00361; 12: 2/0.00089, 2/0.00653; 13: 6/0.00477, 6/0.02416; 14: 56/0.08078, 137/0.64856; 15: 8/0.02074, 8/0.03556; 16: 62/0.33662, 106/0.86276; 17: 30/0.31946, 30/0.56190; 18: 23/0.52578, 23/0.81766; 19: 25/1.16718, 27/1.89856; 20: 27/2.54743, 29/4.07944. These aggregate all objects and protocol auxiliary polynomials of each size, not per-DataNode measurements. Detailed verifier/domain events and component intervals are in evidence/results.txt.

## Functional evidence and limits

* Formatting and Debug workspace test-target compilation passed. Release ordinary workspace tests: 89 result groups, 248 passed, 0 failed, 38 previously ignored. Explicit fixture-backed tests ran separately.
* The real 60-token Model completed Commit, Inference, Prove and Verify. An independently constructed unpadded integer reference placed in the padded layout matched all 49,152 positions, including 21,960 legal causal, 21,240 future and 5,952 padding positions. The independent verifier accepted the saved proof and publication in a separate process.
* Wrong bucket/publication, C, mask, EXP result, missing score proof, opening, range, identity, request length, future/padding and cross-request context were rejected in exercised controls. Workspace tests cover N<M, N=M, N>M indexed lookup, repeated queries, incorrect pairs/frequency, out-of-table and padding, axis permutations, native broadcast claims, masked rectangular regions, shared claims and wrong output. Fixture-backed Q10/Q12/Q14 lookup-boundary tests passed.
* The generic affine broadcast reducer handles mapped axes and rectangular valid regions with a zero indicator; other mask shapes need a separately proven mask relation. Tests do not establish support for every arbitrary sparse mask, layout or future operator. Final full proof was run only for T64. T16 final coverage was commit/inference (an earlier targeted end-to-end proof passed); T512 commit/inference at L=65 used 60 captured plus five synthetic inputs. No T512 complete proof or 512-real-token benchmark is claimed.
* Range/domain correctness depends on applicable configured constraints and reused proof components; samples are not mathematical range guarantees. No native FP32 bit-exact equivalence is claimed.

Padded reference SHA256: baaf8f3eee1069b8f05d226fd486d3e2c920c85342a9b4dbb55a4b4f4261ccdd. Saved proof SHA256: 20b6b72250b4f0c7cd97ef8b844a30c4a028fd75817bc917593334975fe96549. See the manifest for other hashes. The v1.5 design was updated separately for independent bucket commitments and native-domain reductions; historical research remains intact.
