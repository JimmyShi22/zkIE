# Step 4.2.3 results

The real 64-token, 12-head, 64-feature Model passed Commit, Inference, Prove and Verify at the inherited 32-bit research security and 10 proof-of-work bits. Its 49,152 Q51 score integers match the independent Q24 integer reference element by element. The saved proof was read and verified by a separate process. The previous Q24 QKV proof also verifies with this version; its DAG identity remains `f8a07931616bfc4ed6eb91412e1a1e0fc5f45fdb6e6bd2200098a7985c989aea`. The extended score DAG identity is `a64d08eaafc90f36ba6994ef340fae99e036cba33f6610bce1832a1192968c13`.

The calculation proves Q/K in `[-2^27,2^27-1]` at Q24. This is a real, enforced domain restriction, not a claim about all inputs. Both operand range checks and product reductions generate claims, and 48 individual openings authenticate these claims against the fused Linear output commitments. The Linear proof authenticates those same output roots and separately reduces its matrix claims to LayerNorm; it does not independently reduce each of the 48 source points through Linear. This commitment boundary and its per-point opening costs are explicit in the implementation. The shared QKV integer tensor is not serialized into the score proof. See [DESIGN.md](DESIGN.md) for the integer bounds and data-flow details.

For the same capture, maximum observed absolute Q/K values are 5.91481334 and 6.54318571. These sample values do not justify the proven range. The 24,960 unmasked entries of the captured native FP32 Softmax input differ from the integer score by maximum/mean absolute error 0.0413763741 / 0.0040985612, with P99 0.0206817732. For all 49,152 entries, comparison to offline FP32 reconstruction from captured QKV gives maximum/mean 0.0413763741 / 0.0036739982. Errors include the existing LN and QKV quantization. The masked native upper triangle is excluded rather than reconstructed as a native capture. Full distributions and input hashes are in [numeric.json](numeric.json).

## Release benchmark

Single runs on the same test host with the same real fixtures, 32/10 research parameters, core cap, and Release build. The baseline is prior commit `29892e7a383dbeb692daf6d48962d621b24c5358`; values are not statistical performance guarantees.

| Measurement | LN + QKV Q24 baseline | LN + QKV + Score |
|---|---:|---:|
| Commit | 4.5995 s | 4.5755 s |
| Inference | 0.5198 s | 0.5145 s |
| Prove | 73.0697 s | 139.0642 s |
| Verify | 4.0408 s | 2.9076 s |
| Proof | 35,352,339 B | 58,288,655 B |
| Peak RSS, entire test process | 592,596 KiB | 893,608 KiB |

The test-process RSS includes proof deserialization and negative tests, not just the Prove phase; the score test holds additional mutated proof copies. The Verify measurements are not an isolated MatMul speed comparison: the private QKV path authenticates output commitments without rebuilding the public QKV output. Node timers in the score run show QKV Prove 75.076 s, score product 0.110 s, operand ranges 13.019 s and QKV claim openings 50.858 s. Score Verify comprises QKV 1.788 s, score 0.043 s, ranges 1.010 s and claim openings 0.065 s. Timers overlap with lower-level protocol metrics and must not be summed with them.

Instrumentation counts calls, including repeated commitments, rather than unique logical objects. Baseline versus score Prove calls: proof-phase PCS commitments 917 → 1,630, PCS openings 1,830 → 3,258, range proofs 36 → 60 and product-sumchecks 55 → 67. Commit-stage PCS commitments were 16 in each run. The added score path has 12 per-head product reductions, 24 operand range proofs and 48 QKV source openings. These counts expose the remaining per-head and range/opening overhead; they are not an asymptotic scalability claim.

## Verification and retained artifacts

- Debug and Release Workspace test targets compiled; `cargo fmt --check` passed. Existing compiler warnings are retained in the log. The old full-model long tests were not run under the fast-regression strategy.
- Core library tests: 6 passed. Batched MatMul tests: 3 passed. All-head Q/K slice mapping: 1 passed. Six targeted existing range, matrix, Linear, DataNode and Claim integration tests passed.
- Negative controls rejected missing score proof, swapped heads, missing range proof, missing or swapped source openings, omitted QKV or LN proof, and wrong input or output. The independent verifier consumed the saved proof, without regenerating it.
- Model proof `score-proof-final.bin`: SHA256 `b4fb7c283bd6678b251753e346fd65a288292090a10978814d0bb269f4c59b1a`, 58,288,655 bytes. Score reference: SHA256 `1f790f72d24afffd96b396b105c5d20138c28cd52b79a05f051f2fde00562503`. The large files remain in the authorized evidence storage, not in Git.
- [Sanitized logs](evidence/), [their hashes](evidence/SHA256SUMS), and [raw log and artifact hashes](evidence/RAW-SHA256SUMS) are retained. The documented commands and the baseline data manifest permit reproduction with the same private capture.

The current Model supports the requested 64-token shape only; the operand range domain may reject other legitimate GPT-2 inputs. No causal mask, Softmax, EXP, Attention × V, larger context, or production-security configuration was implemented or benchmarked.

The acceptance source tree before adding final reports and sanitized evidence was `75fc3cf2473059602616d5fd27c48a889bd88de4`. The final tree differs from it only in documentation, evidence and the reference script; no Rust source, dependency or test target changed. The reference script was rerun after its final distribution and overflow-check additions, and regenerated the score reference with the same SHA256 shown above.
