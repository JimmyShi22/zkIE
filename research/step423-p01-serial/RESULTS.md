# Step 4.2.3 P0.1 — serial-only follow-up

The real GPT-2 124M first-layer 64-token, 12-head Model passed Commit, Inference, Prove and Verify in Release mode. All 49,152 score integers matched the independent integer reference. The new proof and the proof saved at `85ebde275684b11eadfbaab6e7b876d43031d18f` were each loaded and verified in a separate process. The saved proof bytes are identical. The configuration remains 32-bit research security with 10-bit PoW and is not production security.

The cleanup removes the Rayon dependency and the newly added parallel paths for Mul Reduction and range tensor/weight construction. It retains the shared O(N) equality-basis expansion, range basis reuse, reduced intermediate allocation and timing instrumentation. The unused `Send + Sync` bound and thread-comparison test were replaced by a serial test against independent evaluation. The dependency lock contains no Rayon package; the dependency feature tree records that Plonky3 parallel features were not enabled. No transcript, mathematical relation, numeric configuration, proof encoding, DAG ID or backend protocol was changed.

## Same-machine comparison

All are individual Release runs using the same inputs, weights, hardware and 32/10 parameters. P0 and the previous P0.1 used affinity 0–15 and `RAYON_NUM_THREADS=12`; this follow-up used `taskset -c 0`, `RUST_TEST_THREADS=1` and `RAYON_NUM_THREADS=1`, with no Rayon package linked. The OS process monitor observed a maximum of two threads in the Rust test process; fixing it to one CPU guarantees at most one thread executes at a time, not that the test harness creates only one OS thread. The monitor caught affinity lists `0-63` and `0`: its earliest sample can precede the `taskset` launcher setting affinity; the test executable is launched by `taskset -c 0`. CPU use is the sum of child user and system CPU time divided by whole-test wall time. The 16-CPU-affinity comparisons are useful context but not a controlled same-affinity A/B experiment.

| Metric | P0 `5084a49e` | P0.1 `85ebde27` | Serial follow-up |
|---|---:|---:|---:|
| Commit | 4.5692 s | 4.5668 s | 4.5894 s |
| Inference | 0.5192 s | 0.5181 s | 0.5205 s |
| Prove | 67.4492 s | 36.2598 s | 37.0838 s |
| Verify | 0.5495 s | 0.5506 s | 0.5526 s |
| Range Prove, inclusive | 60.2995 s | 29.4019 s | 30.1890 s |
| LN range per-call total | 46.7642 s | 22.8280 s | 23.4096 s |
| Q/K range per-call total | 13.5341 s | 6.5727 s | 6.7783 s |
| Mul Reduction, inclusive | 31.6437 s | 0.4596 s | 1.0671 s |
| PCS Commit, inclusive | 12.5369 s | 12.5391 s | 12.6043 s |
| PCS Opening, inclusive | 22.0415 s | 22.0483 s | 22.1783 s |
| Whole-test wall | 73.7701 s | 42.5780 s | 43.5252 s |
| Whole-test CPU user + system | 73.6402 s | 43.1546 s | 43.3462 s |
| Average CPU | 0.998 cores | 1.014 cores | 0.996 cores (99.6% of one CPU) |
| Peak RSS, whole test process | 472,080 KiB | 454,520 KiB | 454,212 KiB |
| Proof | 5,418,377 B | 5,418,377 B | 5,418,377 B |

Serial Prove is 45.02% faster than the P0 sample and 2.27% slower than the preceding P0.1 sample. These are single samples with different affinity settings; they do not establish a general performance difference. Protocol times are inclusive and overlap and must not be summed. The serial run measured 0.1498 s for 521 equality-basis calls, 0.0110 s for 85 tensor constructions, 0.0305 s for 85 weighted-table constructions, 0.3130 s for 85 reconstruction sumchecks, 1.0474 s for 85 Boolean sumchecks and 0.4629 s for 85 bit-Claim merges. [All protocol counts and times](evidence/protocol-timings.csv) and [node timings](evidence/model.log) are retained. PCS commitments and openings remain the largest measured inclusive costs.

The serial run made 165 PCS Commit calls, 239 PCS Opening calls, 99 Mul Reductions, 226 Product Sumchecks and 38 range calls. The existing direct QKV route is unchanged; the baseline zero-intermediate-opening proof is byte-identical to this proof. Score DAG ID: `ff33e8b81b41e088f842d6a82b5d333b4969e7340048d9864ac34a61594cc828`. QKV DAG ID: `ba23944c02abbac7070060ea12eff35526bc10314b7f439fec1045b47ca8a20d`. Both proofs have SHA256 `320ac462a49e0e7a82cdaf3a54e99810eacad542db6592016dab52a8d894ecaa`; the integer reference has SHA256 `1f790f72d24afffd96b396b105c5d20138c28cd52b79a05f051f2fde00562503`.

## Tests, artifacts and limitations

- The serial Mul Reduction test checks a 65,536-element result against independent per-index evaluation and verifies its reduction. Core, Engine and affected Graph tests, including range, Claim and opening cases, passed; the [test log](evidence/checks.log) has exact results. Workspace Debug and Release test targets compiled. Existing warnings remain.
- The real Model rejected missing score, swapped operand views, missing range/view/QKV/LN, wrong bias opening and wrong input/output. [Independent verification](evidence/independent.log) passed for both saved proofs.
- The accepted executable-source tree was `78505356cde3391eec8e1475f7e2c177133d1343`; later additions are only this report and sanitized evidence. [Evidence hashes](evidence/SHA256SUMS) are retained. Large input and proof artifacts remain in authorized storage.
- The earlier 5.95-second parallel-backend experiment remains in the [historical report](../step423-p01-performance/RESULTS.md); it was not revisited. Historical model long proofs, 512-token scale and production-security parameters were not tested. No Softmax or later operator was added.
