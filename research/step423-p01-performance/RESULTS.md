# Step 4.2.3 P0.1 — measured results

Historical results for commit `85ebde275684b11eadfbaab6e7b876d43031d18f`. The current serial-only follow-up is documented in [the serial report](../step423-p01-serial/RESULTS.md).

The real GPT-2 124M 64-token / 12-head Score Model passed Commit, Inference, Prove and Verify. Its 49,152 score integers matched the saved independent integer reference. The retained result uses the unchanged P0 proof format, DAG IDs and research 32-bit security / 10-bit PoW parameters; these are not production parameters. Both the P0 saved proof and the new proof were verified in separate processes by the new verifier.

## Implementation

A shared LSB-first equality basis uses linear-size recursive expansion, replacing the per-index per-coordinate expansion in Mul Reduction. It is also used by the existing range, multipoint, matrix and einsum code. A large-input Rayon path parallelizes independent Mul Reduction round calculations, bit-tensor construction and weighted-table construction; smaller inputs remain serial. The same row basis is reused across range chunks, and the initial sums no longer allocate an extra weighted tensor. Transcript operations remain sequential. The generic Mul Reduction prover now requires its field element to be `Send + Sync` for the parallel path. Optional inclusive timers separate basis, tensor, weights, reconstruction and Boolean work; they do not alter proof contents.

## Same-machine, same-input Release comparison

Each column is one isolated run with affinity 0–15, `RAYON_NUM_THREADS=12`, the same weights and inputs and the same 32/10 parameters. The baseline is exactly `5084a49e67e4875a79c63292aef59fc04f73803d`. The accepted code tree was `a3f15e3ee6bcb790977db326525a3492e160045c`; subsequent changes are report, evidence and reproduction instructions only. The same test process includes the model negative controls. Values are wall-clock timings except CPU time.

| Metric | Baseline | Accepted | Change |
|---|---:|---:|---:|
| Commit | 4.5692 s | 4.5668 s | −0.05% |
| Inference | 0.5192 s | 0.5181 s | −0.22% |
| Prove | 67.4492 s | 36.2598 s | −46.24% |
| Verify | 0.5495 s | 0.5506 s | +0.19% |
| Range Prove, inclusive | 60.2995 s | 29.4019 s | −51.24% |
| LayerNorm ranges, sum of per-call timers | 46.7642 s | 22.8280 s | −51.18% |
| Q/K ranges, sum of per-call timers | 13.5341 s | 6.5727 s | −51.44% |
| Mul Reduction, inclusive | 31.6437 s | 0.4596 s | −98.55% |
| PCS Commit, inclusive | 12.5369 s | 12.5391 s | +0.02% |
| PCS Opening, inclusive | 22.0415 s | 22.0483 s | +0.03% |
| Whole-test CPU user + system | 73.6402 s | 43.1546 s | — |
| Whole-test wall | 73.7701 s | 42.5780 s | −42.28% |
| Average CPU, cores / 16-slot capacity | 0.998 / 6.24% | 1.014 / 6.33% | — |
| Peak RSS, whole process | 472,080 KiB | 454,520 KiB | −3.72% |
| Proof | 5,418,377 B | 5,418,377 B | 0% |

The measurements are single samples, not a statistical performance guarantee. Protocol timers are inclusive and overlap, so their values must not be added. The accepted run measured 0.1464 s for 521 basis calls, 0.0115 s for 85 tensor builds, 0.0130 s for 85 weight builds, 0.2974 s for 85 reconstruction sumchecks, 0.4482 s for 85 Boolean sumchecks, and 0.4684 s for 85 bit-Claim merges. The initial parent-sum loop and allocations are included in parent timers, not separately timed. Full counters are in [protocol-timings.csv](evidence/protocol-timings.csv). PCS commitment and opening remain the largest measured inclusive costs; overall CPU use shows substantial remaining serial work despite the configured 12-thread pool.

The run retained 165 PCS Commit, 239 PCS Opening, 99 Mul Reduction, 226 Product Sumcheck and 38 range calls. The existing direct QKV route and its zero intermediate openings were not changed; the complete generated proof also matches the saved baseline byte for byte. Score DAG ID is `ff33e8b81b41e088f842d6a82b5d333b4969e7340048d9864ac34a61594cc828`, QKV DAG ID is `ba23944c02abbac7070060ea12eff35526bc10314b7f439fec1045b47ca8a20d`. Both retained baseline and accepted proofs have SHA256 `320ac462a49e0e7a82cdaf3a54e99810eacad542db6592016dab52a8d894ecaa`.

## Parallel backend experiment — not adopted

An experiment enabling the existing dependency parallel feature, with the same input and 12 threads, gave 5.946 s Prove and 7.457 s whole-test wall (59.915 CPU seconds, peak 449,840 KiB). However, two same-input runs produced different proof sizes, 5,415,881 B and 5,415,177 B, and different SHA256 values `59292fb3810d9ce38d3e26e6d0a4de6f72b1f3118fca90ec03cf7996c4ea47c6` and `3d11121a1b8fb8e9b49ffc7869d67cd3f2833a8fea37a86407f7deab1a5163a8`. The randomness source and reason were not determined. This candidate was discarded because this task requires reproducibility; its timings are not the accepted result. No PCS protocol change was made. Backend caching, eliminating the Boolean minus tensor, and additional parallelization were not implemented or separately measured.

## Verification and limits

- The shared basis matched an independent per-index calculation for 0–11 variables. A 65,536-element Mul Reduction produced identical output, proof and terminal data with 1 and 12 Rayon threads. The core, Engine and affected Graph integration and negative tests passed; [checks.log](evidence/checks.log) records exact cases. Debug and Release Workspace test targets compiled; pre-existing warnings remain.
- The real Model rejected missing Score, swapped operand views, missing range/view/QKV/LN, wrong bias opening, and wrong input/output. Earlier range tests cover invalid values, bit witnesses and malformed chunks. Both old and new saved proofs passed independent verification; see [independent.log](evidence/independent.log).
- The integer reference SHA256 is `1f790f72d24afffd96b396b105c5d20138c28cd52b79a05f051f2fde00562503`. Large proof and model data remain in authorized evidence storage. Sanitized logs and [hashes](evidence/SHA256SUMS) are included; paths are intentionally omitted.
- Only the stated 64-token fixture, research parameters and targeted tests were exercised. The historical full-model long runs, 512-token scale, production security parameters, backend cache and additional parallel design were not tested. Workspace compilation is not a claim that those historical tests ran. No Softmax or later operator was implemented.
