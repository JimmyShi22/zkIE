# PCS execution and directory migration

The complete comparison uses real GPT-2 124M Block 0, 64 captured tokens, 12 heads, Q14 EXP input and Q20 output, Release builds and 32-bit research security / 10-bit PoW. All three runs use the same host and captured fixtures. The serial baseline is c4297f7d; the first-stage commit is e3bca9b227b4a41ce8a8bf9f1e5d080661687240. Each column is one measurement, not a statistical distribution.

| Metric | Original serial | PCS parallel before organization | PCS parallel after organization |
|---|---:|---:|---:|
| CPU binding / PCS workers | 1 / 1 | 16 / 16 | 16 / 16 |
| Commit | 5.386 s | 0.730 s | 0.734 s |
| Inference | 0.516 s | 0.266 s | 0.266 s |
| Prove | 459.527 s | 87.153 s | 88.702 s |
| Verify | 1.732 s | 1.574 s | 1.570 s |
| Prover PCS commitments | 700 / 173.634 s | 700 / 22.613 s | 700 / 22.637 s |
| Prover PCS openings | 999 / 258.354 s | 999 / 37.093 s | 999 / 37.437 s |
| Proof | 25,884,348 B | 25,884,348 B | 25,884,348 B |
| Peak RSS | 628,012 KiB | 902,772 KiB | 827,880 KiB |
| Whole-process CPU | 99.81% | 712.30% | 702.87% |

PCS timers are inclusive and overlap relation timers. The final Prove is 5.18x faster than the serial sample and 1.78% slower than the preceding parallel sample; with one run per configuration, normal run-to-run variation has not been quantified. Final model timing includes 7.627 s score and 81.068 s Softmax; within the latter, maximum and the two selection lookups take 52.016 s, 14.348 s and 14.172 s respectively. These nested figures are not additive.

Both 16-worker runs passed complete Commit, Inference, Prove and Verify; the independent reference matched all 49,152 tensor positions, including 24,960 valid and 24,192 masked positions. One-versus-16-worker execution gave identical Model request identity, static commitments and output. Both saved proofs and the original serial proof are byte-identical (SHA-256 `af2ea7df5085e8c00981b8a9f0585a407a0c204047ddc52f2f71ed8f89fe8a7d`), and the final verifier accepted both the original and final proof in independent processes. The DAG remains `a94bdb22ed3051a8850e8ddf2bd462ad595753202788b863320f8c6a694a1406`. Both full runs reject the recorded missing score, missing Softmax, wrong C, wrong EXP, wrong tail, missing normalization range, missing score range, wrong score opening, wrong mask, wrong output and future-mask output cases.

Workspace Debug and Release test targets compiled. The affected Core tests passed 5 checks with one old long test ignored; the moved Graph tests passed one check with two fixture-dependent long tests ignored. The prior compatibility test separately verifies matching commitment and opening bytes at one and 16 workers and rejection of a wrong evaluation. `cargo fmt --check` passed. The original Plonky3 `p3-maybe-rayon` parallel feature remains disabled; only the isolated Merkle facade enables Rayon. No historical full-model proof suite was run, in accordance with the iteration strategy.

The source, manifests and test files used in the final run have canonical aggregate SHA-256 `304d2bdfb1f47668ca82e057e81c73039b63ec348b18e1b3ef5a607e0fb50e7d` over 315 tracked `.rs`, `.toml`, and `Cargo.lock` files in sorted path order; reports and evidence added afterward do not affect the executable source. The same source digest was checked again after report preparation. Proofs remain in the authorized experiment storage; their digest above identifies their contents. Captured input and weights are described by the earlier [fixture manifest](../step424-causal-softmax/artifact-manifest.json). Logs in [evidence](evidence/) have local paths removed; exact original log digests are listed in [raw-log-hashes.txt](evidence/raw-log-hashes.txt).

## Ownership and limits

Tensor protocols now live in Core `protocols/tensor/`; legacy public module re-exports preserve their callers. The score-specific rounding adapter and fixed bounds live alongside the causal Softmax node; its underlying affine, product and range protocols remain in Core. The GPT-2 model separates `config/{precision,execution}`, `graph/` definitions and `model/` lifecycle entry points. Existing historical Graph adapters were not deleted where current tests or model code still reference them.

Engine-managed explicit resources may be shared across Model instances. For direct Core callers that do not inject resources, the backend retains a lazily initialized process-wide 16-worker fallback; its lifetime is process-wide rather than managed by Engine. A one-thread explicit resource is supported. The two vendored Plonky3 components are isolated solely to prevent Cargo feature unification from turning on Sumcheck parallelism; their upstream source is unchanged and licenses are included. Further lifecycle unification and repeated performance sampling remain open; no other operator, precision or proof protocol optimization is claimed.
