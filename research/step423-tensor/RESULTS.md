# Step 4.2.3 — Tensor score and direct Claim results

The real 64-token, 12-head Model passed Commit, Inference, Prove and Verify in Release mode with the inherited 32-bit research security and 10 proof-of-work bits. All 49,152 score integers agree with the independent Q24 integer reference. A separate process read and verified the saved proof. The existing Q24 LN + QKV saved proof also verified with this build. These are research parameters, not production-security measurements.

The Q/K signed 28-bit range proofs are retained. The bound `64 × (2^27)^2 = 2^60` remains below half the Goldilocks modulus; the Q48 integer is represented exactly at Q51 for the factor 1/8. The same input, weights, precision and valid domain as the baseline are used. As before, this constrained domain does not claim to accept arbitrary GPT-2 inputs. Native FP32 error observations and fixture provenance are inherited from the [previous experiment](../step423-attention-score/RESULTS.md); this run checked exact agreement with its independent integer reference, not a new native FP32 capture.

## Release comparison

The baseline is `d957312d20926868204bc0c71d2e203b1489222f`, with measurements retained in the previous report. Both runs used the same test host, real fixtures, Release build and 32/10 research parameters. The previous report records the same core cap but does not include all environment variables; this run used 16 CPU affinity slots and 12 Rayon threads, so exact thread-setting equality was not independently established. These are single runs and the percentages are observations, not statistical guarantees. RSS is the peak for the entire test process, including negative tests and deserialization.

| Measurement | Baseline | Tensor/direct | Change |
|---|---:|---:|---:|
| Commit | 4.5755 s | 4.5648 s | — |
| Inference | 0.5145 s | 0.5219 s | — |
| Prove | 139.0642 s | 71.6579 s | −48.47% |
| Verify | 2.9076 s | 1.9328 s | −33.53% |
| Proof size | 58,288,655 B | 37,704,369 B | −35.31% |
| Peak RSS | 893,608 KiB | 694,704 KiB | −22.26% |

The current Prove node timers are: Tensor score 0.0945 s, two Q/K tensor ranges 13.9205 s, source views plus two Claim merges 0.0481 s, and direct QKV-to-LayerNorm 57.5936 s. The View/merge Verify timer is 0.00073 s. These component timers are inclusive, and are not added to lower-level inclusive protocol timers. Compared with baseline's 50.8576 s for 48 QKV source openings, the direct path produces no dynamic QKV intermediate opening; static bias and weight openings remain. The QKV direct timer includes the upstream LayerNorm proof and therefore is not an isolated Linear benchmark.

## Claims and proof calls

| Item | Baseline | Tensor/direct |
|---|---:|---:|
| Score operand Claims | 24 | 2 |
| Q/K range Claims | 24 | 2 |
| QKV source openings for those Claims | 48 | 0 |
| Score tensor sumchecks | 12 × 6 rounds | 1 × 10 rounds |
| New source Claim merges | 0 | 2 × 16 rounds |
| Direct projection reductions | 3 × 10 rounds | 2 × 10 rounds |
| Whole-Prove PCS commitment calls | 1,630 | 970 |
| Whole-Prove PCS opening calls | 3,258 | 1,934 |
| Whole-Prove range proof calls | 60 | 38 |
| Whole-Prove mul-reduction sumcheck calls | 1,519 | 904 |
| Whole-Prove product sumcheck calls | 67 | 56 |

The score and range Claims become ten deterministic source-view terms: six for the first source polynomial and four for the second. Two same-polynomial reductions return two pending Claims, which are reduced through Linear and then closed by LayerNorm. The 16-head representation pads four heads with zero and the view mapping accounts for the valid 12 heads. The listed sumcheck round counts follow the bound dimensions; the instrumentation reports total call counts, but does not record total rounds of every nested protocol. PCS counts are calls, not numbers of unique logical DataNodes. They include LayerNorm and protocol-internal work.

## Checks and artifacts

- Core library: 7 passed; Engine library: 9 passed. Direct Linear reduction, padded Tensor/range reduction, tensor view, and existing Claim merge targeted Graph tests passed. Four affected Graph integration test targets passed (5 tests). The Core/Graph tests were run on identical Core/Graph source before the last Engine-only orchestration adjustment; Engine/model tests and workspace test-target builds were rerun afterward.
- Debug and Release Workspace test targets compiled; formatting check passed. The existing historical models were compiled but their long proofs were not rerun. Existing warnings are present in the logs.
- The final real Model rejected an omitted score proof, swapped operand views, omitted range proof or view, swapped static bias openings, omitted projection or LayerNorm proof, and wrong output or input. These controls and the saved proof use the same final source.
- Score DAG ID: `c3c0457efecee676094b27e58016b8d68a704406e8e2bb7cbbb4a47777a43a30`. QKV DAG ID remains `f8a07931616bfc4ed6eb91412e1a1e0fc5f45fdb6e6bd2200098a7985c989aea`. The score proof encoding is versioned `zkie-attention-score-tensor-v2`; the earlier score proof is not claimed compatible. The separately saved Q24 QKV proof did verify.
- Saved new proof SHA256: `7c9d95e568aef406062139f22c9334b96c60783c3dec208b11d5edbfc8718b44`, 37,704,369 B. Integer score reference SHA256: `1f790f72d24afffd96b396b105c5d20138c28cd52b79a05f051f2fde00562503`. Large artifacts remain in authorized evidence storage. Sanitized logs and [hashes](evidence/SHA256SUMS), plus [raw artifact hashes](evidence/RAW-SHA256SUMS), are retained here.
- The pre-report acceptance tree was `702f80b886b40cf2a610f2a7521733be6ee6c7bd`; the final commit adds reporting/evidence only after that tree. No executable source, dependency, fixture, or test target changed after the final tests. The retained source tree record and final Git tree permit checking that distinction.

The reusable contraction currently implements `hqd,hsd->hqs` with power-of-two padded dimensions within the existing backend's limits, rather than arbitrary EinSum syntax. The 64-token Model is the only real-model size exercised here; no extrapolated larger-model performance is asserted. Mask, Softmax, EXP and Attention × V are not part of this result.
