# Step 4.2.3 P0 — Tensor range results

The real GPT-2 124M first-layer, 64-token Model passed Commit, Inference, Prove and Verify in Release mode; all 49,152 score integers matched the independent integer reference. A separate process loaded and verified the saved proof. The signed 28-bit Q/K range, Q12 LayerNorm, Q24 projection, exact Q48 product and Q51 representation remain in force. The direct QKV Claim route remains in use and adds no QKV intermediate opening. This is a research configuration (32-bit security and 10 PoW bits), not a production-security result.

## Same-configuration comparison

Baseline `35633bbb9ab18ed0cb892c8806399ffe4278d839` and this run used the same host, input/weights, 16 CPU affinity slots, 12 Rayon threads, Release build, and 32/10 parameters. Results are individual runs, not a statistical speedup guarantee. RSS is the peak of the complete test process, including negative controls and proof deserialization.

| Metric | Baseline | Tensor range | Change |
|---|---:|---:|---:|
| Commit | 4.5648 s | 4.5619 s | — |
| Inference | 0.5219 s | 0.5122 s | — |
| Prove | 71.6579 s | 67.4093 s | −5.93% |
| Verify | 1.9328 s | 0.5495 s | −71.57% |
| Range Prove, inclusive | 64.2578 s | 60.2684 s | −6.21% |
| Q/K range node, including source commits | 13.9205 s | 13.6123 s | −2.21% |
| Proof | 37,704,369 B | 5,418,377 B | −85.63% |
| Peak RSS | 694,704 KiB | 451,928 KiB | −34.95% |

The final run's per-range timers total 13.5208 s for the two Q/K proofs and 46.7460 s for the 36 LayerNorm range proofs. The baseline did not independently time LayerNorm range calls; subtracting its Q/K **node** timer from inclusive range time gives approximately 50.34 s but includes a small measurement mismatch because that node also commits the source tensors. The current run's per-call timers and inclusive metric differ slightly in instrumentation overhead. The 85 added bit-Claim merges cost 0.4763 s in the inclusive protocol timer; all 139 merge calls together cost 0.5130 s. Per-node and protocol timers overlap and must not be summed.

Reducing the number of calls greatly reduced proof bytes and verification time. Proving improved much less in this single run: although PCS opening time fell from 32.06 s to 22.02 s, the inclusive mul-reduction timer rose from 26.79 s to 31.65 s as each Boolean sumcheck processes a larger bit tensor. These inclusive times overlap other timers, so they explain measured contributors rather than a precise additive decomposition.

## Calls, rounds and tensor sizes

| Whole Prove metric | Baseline | Tensor range |
|---|---:|---:|
| PCS commitment calls | 970 | 165 |
| PCS opening calls | 1,934 | 239 |
| Range proof calls | 38 | 38 |
| Mul-reduction sumchecks | 904 | 99 |
| Product sumchecks | 56 | 226 |
| All Claim merges | 54 | 139 |
| QKV intermediate openings | 0 | 0 |

The 38 ranges formerly used 890 individual Boolean bit-plane proofs. Their bit axes now form 85 exact-width chunks, each with one Boolean sumcheck, one reconstruction sumcheck and one two-Claim merge sumcheck. The old 890 Boolean checks had 12,572 rounds in total; the new 255 range-related sumchecks have 4,311 rounds in total, derived from each actual tensor shape and chunk width. This round comparison covers range subprotocols; total rounds of unrelated protocols were not instrumented. Whole-Prove counters above are calls, not unique logical DataNodes, and include work outside range proofs.

The [per-range CSV](evidence/ranges.csv) records all 38 actual widths, tensor sizes, chunk layouts, elapsed times and derived rounds. In aggregate, the new range checks process 17,334,272 bit values without bit-axis padding. Each Q/K input is a 16 × 64 × 64 tensor with 28 bits: 1,835,008 bit values in 16/8/4-bit chunks. Four of its 16 heads are existing source padding, accounting for 458,752 bit positions per Q/K tensor; their zero-view relationship remains checked. The remaining 36 LayerNorm range calls use 16,384-element source tensors with widths 1–44. The early Q-only fixture run is retained separately and is not the final model benchmark.

## Verification and artifacts

- Core library: 9 tests passed; range-dimensions integration: 1 passed; Engine library: 9 passed. Targeted Graph tests covered Range, PairMax, integer sqrt, floor division, padded tensor views, batched ranges and direct Linear; affected matrix, Linear, Port and Claim integration targets passed. Widths 1, 8, 28 and 62 and interval endpoints were tested.
- Negative tests covered an invalid bit witness, incorrect reconstruction and Claim, out-of-range value, nonzero source padding, an extra or missing chunk, wrong bound, and the existing real-model controls for omitted score/range/view/QKV/LN, swapped operand views or bias openings, and wrong input/output. The invalid bit witness and out-of-range value were rejected during proving; the nonzero source padding was rejected by the view prover. Malformed proof/statement controls were rejected by verification. No bit-axis padding is created.
- Workspace Debug and Release test targets compiled and formatting passed. Historical model long-running proofs were not run, under the established iteration strategy. Logs retain existing compiler warnings.
- Score DAG ID: `ff33e8b81b41e088f842d6a82b5d333b4969e7340048d9864ac34a61594cc828`; QKV DAG ID: `ba23944c02abbac7070060ea12eff35526bc10314b7f439fec1045b47ca8a20d`. The global numeric DAG domain changed to `v5-tensor-range`, and score proof encoding to `tensor-v3-range`; compatibility with earlier range-bearing proofs is not claimed or tested.
- Saved final proof SHA256 `320ac462a49e0e7a82cdaf3a54e99810eacad542db6592016dab52a8d894ecaa`, size 5,418,377 B. Integer reference SHA256 `1f790f72d24afffd96b396b105c5d20138c28cd52b79a05f051f2fde00562503`. Large artifacts remain in authorized evidence storage. [Sanitized log hashes](evidence/SHA256SUMS) and [raw artifact hashes](evidence/RAW-SHA256SUMS) are retained.
- The pre-report acceptance tree was `38c783935c6f7e5a6f91d39af280c155452db213`; the final commit adds only the report and evidence after that tree. No executable source, dependency, fixture or test target changed after final testing.

No Lookup Range Proof, PCS backend redesign, Softmax or subsequent operator was added. Results are for this one real 64-token fixture and are not a general performance guarantee.
