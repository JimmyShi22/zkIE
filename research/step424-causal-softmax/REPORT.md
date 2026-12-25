# Causal Softmax — Step 4.2.4

The three real-input configurations passed the composed Model Commit, Inference, Prove and Verify, independent integer-output comparison, in-process negative controls, and saved-proof verification in separate processes. Final workspace compilation and the evidence inventory are recorded below.

Baseline: `127f71976794f12c67dc3e355e096f2325c17f2c`. The requested same-machine, single-core Release baseline was Commit 4.59 s, Inference 0.52 s, Prove 37.08 s, Verify 0.553 s, proof 5.42 MB and peak RSS 444 MiB, with research security 32 bits and PoW 10 bits. The captured input contains 12 heads and 64 tokens: 24,960 causal entries and 24,192 masked entries. This is one real inference fixture, not a population estimate or a native bit-exact claim.

The approved common C rule chooses the smallest Q14-grid offset above the row maximum for which the Q14/Q20 table sum does not exceed one. The same C and Q14 selection table are used in all three configurations. The observed maximum deviation of C from the ideal log-sum-exp is approximately `6.94394e-5`; this is a sample statistic. See `DESIGN.md` for the exact rule, conditional error bound, rounding, field limits and qualifications. Native FP32 is offline quality data, never the witness generator.

| EXP input | Valid table entries | Minimum table padding | Actual output-lookup domain | Additional error: max / mean | P99 / P99.9 | Max row L1 | Max row-sum deviation | New Attention×V max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q10 | 16,385 | 32,768 | 65,536 | 5.41106e-4 / 7.43879e-6 | 1.04950e-4 / 4.20268e-4 | 5.56052e-4 | 5.37872e-4 | 5.47472e-4 |
| Q12 | 65,537 | 131,072 | 131,072 | 1.74779e-4 / 2.11649e-6 | 2.94801e-5 / 1.30208e-4 | 1.85847e-4 | 1.76430e-4 | 1.72039e-4 |
| Q14 | 262,145 | 524,288 | 524,288 | 6.26817e-5 / 1.03537e-6 | 1.24980e-5 / 5.07861e-5 | 7.46168e-5 | 6.48499e-5 | 6.49865e-5 |

Every candidate also uses the Q14 selection table in a 524,288-entry domain. Q14 reuses its selected-value relation for final output. Each candidate had 1,508 valid entries rounded to zero, including 1,033 below the table lower bound, with total ideal-reference probability mass about `1.51671e-4`; masks are excluded. Attention×V is offline using the captured same-run V and is not a proved or integrated operator.

Against native FP32, the high-precision Softmax of the existing Q51 scores has max / mean error `1.45572e-3 / 2.10256e-5`; the corresponding score max / mean difference is `4.13764e-2 / 4.09856e-3`. End-to-end probability max / mean are Q10 `1.49775e-3 / 2.34171e-5`, Q12 `1.49775e-3 / 2.14727e-5`, Q14 `1.49775e-3 / 2.11928e-5`. The full percentiles and Attention×V statistics are in `results.json`. These statistics alone do not establish an application accuracy budget.

The same capture SHA256 is `d92acb6c0d6a53db8f963ddc676ec33ff3c84354f1d78f1f4e1b1fe8c3cc9ec5`; the signed little-endian Q51 score tensor SHA256 is `1f790f72d24afffd96b396b105c5d20138c28cd52b79a05f051f2fde00562503`. The reproducible numeric generator and unit tests are `numeric.py` and `test_numeric.py`; exact commands and storage manifest will be finalized with the measurement logs. Do not substitute the captured FP32 Hint for deterministic integer inference.

The first Q14 end-to-end run passed Commit, Inference, Prove, Verify, the independent integer-output comparison and the in-process negative tests. The saved Q14 proof was also verified in a separate process. Measured Q14: Commit 5.386 s, Inference 0.516 s, Prove 459.527 s, Verify 1.732 s, proof 25,884,348 bytes, peak RSS 628,012 KiB, measured process CPU 99.81%. The Softmax proving subtotal was 422.307 s, including row maxima 271.657 s and the current/previous Q14 selection lookups 74.427 / 74.418 s. Counters reported 700 PCS commits, 999 PCS openings, 132 range proofs, 68 affine proofs and 28 product proofs during proving. Protocol timings are inclusive and overlap; they must not be summed. The count includes upstream work and is not a Softmax-only count.

Q10 also passed the same in-process Model and negative tests: Commit 5.060 s, Inference 0.520 s, Prove 523.450 s, Verify 1.957 s, proof 29,887,894 bytes, peak RSS 637,840 KiB and process CPU 99.81%. Its additional output lookup/relation cost 64.582 s; the Q14 output reuses the selection relation. Thus, in this implementation the smaller Q10 output table did not make the complete proof cheaper than Q14. This is one measurement under the stated configuration, not a general lookup-cost theorem.


| Configuration | Commit s | Inference s | Prove s | Verify s | Proof bytes | Peak KiB | Process CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prior score baseline | 4.59 | 0.52 | 37.08 | 0.553 | 5.42 MB reported | 444 MiB reported | single core |
| Q10 | 5.060 | 0.520 | 523.450 | 1.957 | 29,887,894 | 637,840 | 99.81% |
| Q12 | 5.108 | 0.516 | 527.171 | 1.948 | 29,726,024 | 641,596 | 99.81% |
| Q14 | 5.386 | 0.516 | 459.527 | 1.732 | 25,884,348 | 628,012 | 99.81% |

The baseline and current runs use the same test host, captured input, serial Release configuration and 32/10 research parameters. These are single observations; they do not measure run-to-run variance. Peak RSS covers the whole test process including negative controls; stage times exclude those controls and proof serialization. The test harness has an idle coordinator thread and one executing test thread; affinity restricts the process to one CPU. Core protocol measurements below are inclusive and overlap.

| Proving calls | Q10 | Q12 | Q14 |
|---|---:|---:|---:|
| PCS commitments | 806 | 799 | 700 |
| PCS openings | 1,150 | 1,143 | 999 |
| Range proofs | 153 | 153 | 132 |
| Affine proofs | 78 | 78 | 68 |
| Pointwise product proofs | 33 | 33 | 28 |
| Mul-reduction calls | 621 | 614 | 536 |
| Linear sumcheck calls | 3 | 3 | 2 |
| Product sumcheck calls | 1,203 | 1,189 | 1,046 |

These are instrumented calls for the complete composed Model, not counts of unique roots or a sum of disjoint protocols. Q10/Q12/Q14 Softmax proving took 486.270 / 490.055 / 422.307 s; its row maximum took 271.112 / 271.633 / 271.657 s. The two common selection lookups took approximately 74.36–74.43 s each. The separate Q10/Q12 output relation took 64.582 / 67.829 s; Q14 reuses the first selection relation. The measured upstream Score proving subtotals were 37.132 / 37.069 / 37.173 s. `pcs_commit`, `pcs_open`, range and sumcheck time totals overlap and cannot be added. Per-stage, per-node and protocol-call measurements are in the sanitized evidence logs; per-operator QKV intermediate opening counts and per-subprotocol timing inside each lookup are not separately instrumented.

For this specific common-Q14-selection design and fixture, Q14 is the strongest candidate: it has the smallest observed added error and the smallest and fastest complete proof among the three. Q12 and Q10 require an additional output relation even though their output tables are smaller. The measured Q12 row L1 maximum is `1.85847e-4` and its conditional bound is `2.74667e-4`; whether this is sufficient requires an application error budget. The corresponding Q10 values are `5.56052e-4` and `6.41011e-4`. The Q14 bound is `1.83101e-4`. These are bounds relative to ideal real Softmax of the same bounded integer score, conditional on the table and proved relations; they do not certify native FP32 equivalence or generalize the captured sample.

Model parameters come from `openai-community/gpt2` 124M revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`, weights SHA256 `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`. The original capture used CPU FP32 eager inference; see the existing capture manifest for its version and dataset details. The 32/10 proof parameters are research parameters and are not a production-security claim.

The frozen ProofDAGIds are:

- Q10: `105bbbf8d9b8f5aa136278e7ac79956e7014ffb74bc6469b57a74137b57a308e`
- Q12: `cb8f7aff0a8656b5432b059336e951b602a2492e658f903a3f2bc587fb319d6f`
- Q14: `a94bdb22ed3051a8850e8ddf2bd462ad595753202788b863320f8c6a694a1406`

The Q14 proof was rejected when presented to the Q10 verifier and statement; the expected negative run returned an `einsum opening` verification error. Each positive proof was independently decoded and verified in a separate process. The per-configuration negative runs rejected missing score/Softmax proofs, substituted C, altered EXP lookup, altered tail binding, omitted normalization and score range proofs, a wrong upstream opening, a substituted mask, wrong output and a nonzero future-token output. Separate component tests check invalid row-sum roots and the two neighboring grid points around each exact zero threshold. These tests establish the stated functional rejection cases; they are not a universal claim about every possible malformed proof.

The benchmark executable was built with the research-test-hooks feature so that the same proof could be subjected to the negative controls. Hook methods do not change the proved relation or research security settings. Runtime witnesses come from deterministic integer Compute. The high-precision table is generated offline using Decimal interval checks and bound as trusted static data; the proof does not derive the transcendental exponential from first principles.

Final checks: `cargo fmt --all -- --check` passed; workspace Debug and Release test targets compiled without running historical long proofs. Targeted Core tests for bounded maximum, nearest-even score rounding, tensor lookup, row sums, projections and tensor views passed. Targeted Graph maximum, C-selection and all three table boundary tests passed. The final-tree verifier independently accepted each previously saved Softmax proof. The current baseline's saved serial Score proof (`tensor-v3-range`) also verified; an initial attempt used an earlier `score-v1` artifact and was correctly rejected with `score proof version`. Both the initial rejection and the subsequent matching-version pass are retained in `evidence/`.

The three timed Model runs used the same frozen executable source. Before final compilation, the only executable-source-file difference was a documentation-comment correction; two test files added cutoff-neighbor and invalid-row-sum cases and were separately rerun. Other final additions are reports, manifests and logs; a generated Python cache was removed. The final verifier was rebuilt from the final source and reverified the same saved proof bytes. No historical proof was regenerated to claim compatibility.

Use [REPRODUCE.md](REPRODUCE.md) and [artifact-manifest.json](artifact-manifest.json) for the entry point, captured-data and proof hashes. The complete raw logs and large artifacts remain in the authorized evidence store; sanitized Model, independent-verifier, component and expected-rejection logs are in [evidence](evidence/). Sanitized copies remove private paths and normalize trailing whitespace; the manifest records both the original logs and repository-copy hashes. Release/debug workspace logs contain only compilation evidence, not old-model end-to-end results. The captured native input covers one 64-token inference only; broader inputs, production security and per-operator QKV opening instrumentation remain unverified.
