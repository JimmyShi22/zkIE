# PCS parallel execution: stage 1

The 16-worker pool is used only for PCS Merkle-tree work. The unchanged upstream Merkle source and a separately named Rayon facade isolate Cargo features, leaving the original Plonky3 Sumcheck feature serial. The shared pool is configurable independently of precision; derived PCS backends retain the same pool. Upstream source is Plonky3 0.7.0, revision fb9382687f8f62f4478e1757bbdcea9036d75f51, MIT OR Apache-2.0; see `vendor/` for both licenses and source.

The 64-token, 12-head, Q14/Q20 real-model Release run uses research security 32 / PoW 10 on the same machine and captured inputs as baseline c4297f7d. The baseline used one CPU; this run used CPU affinity 0-15 and the default shared 16-worker PCS pool. CPU percentage is whole-process utilization, where 100% is one logical CPU.

| Metric | Serial baseline | PCS parallel |
|---|---:|---:|
| Commit | 5.386 s | 0.730 s |
| Inference | 0.516 s | 0.266 s |
| Prove | 459.527 s | 87.153 s |
| Verify | 1.732 s | 1.574 s |
| Proof bytes | 25,884,348 | 25,884,348 |
| Peak RSS | 628,012 KiB | 902,772 KiB |
| Whole-process CPU | 99.81% | 712.30% |
| Prover PCS commit count/time | 700 / 173.634 s | 700 / 22.613 s |
| Prover PCS opening count/time | 999 / 258.354 s | 999 / 37.093 s |

Prove speedup is 5.27x for these single measurements. PCS and relation timings are inclusive and overlap. The run matched the independent integer reference at all 49,152 positions, passed independent process verification and all 11 listed negative checks, and retained DAG `a94bdb22ed3051a8850e8ddf2bd462ad595753202788b863320f8c6a694a1406`. Its proof SHA-256 `af2ea7df5085e8c00981b8a9f0585a407a0c204047ddc52f2f71ed8f89fe8a7d` is identical to the saved serial proof; the new verifier independently accepted that old proof. The focused test checks 1/16-worker commitment and opening equivalence, derived-backend inheritance and wrong-value rejection.

See `evidence/` for the actual test logs. These results cover stage 1 only; directory migration and its independent repeat remain pending.
