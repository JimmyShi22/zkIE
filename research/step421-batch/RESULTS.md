# Real GPT-2 LN1 batching and fixed-division results

The numerical implementation was measured at source commit `65ebcee6bf38b0e550a702bcc68929b9527d8785` (tree `4cd3c5dad0b90dc75e49e0ed1d96a1400ba44f30`). The subsequent test/documentation commit `39bd05bcd305413ecf97471d060f33fb92caf8d7` adds targeted tests and documentation without changing the measured Model, its dependencies, the batch test or its fixture. The targeted tests and independent verification below were run at that later commit. No next operator is included.

## Data and precision

The source is the same-forward native GPT-2 124M Block 0 LN1 capture and original weights. Capture SHA-256: `d92acb6c0d6a53db8f963ddc676ec33ff3c84354f1d78f1f4e1b1fe8c3cc9ec5`; pretrained weight SHA-256: `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`; original config SHA-256: `0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4`. The four measurements take prefixes of the same 64-token capture, not four independent quality sets. The compact Q12 fixture and script are included; the original capture and weights remain in the authorized artifact location.

The Q12 64-token native comparison has maximum absolute error 0.000940621, mean 0.000124164, P99 0.000397324 and P99.9 0.000557196. These are observed errors, not a universal FP32 error bound. Exact integer outputs agree elementwise with the independent Python reference for all tested tokens. See `native-q12-metrics.json` for each prefix. Only Q8 and Q12 configurations are currently accepted.

## Matched Q8 optimization comparison

The baseline is `f27e883b0a37cba8cdcfebefada2491d7ed20801` plus only the opt-in Release test-hook patch in `evidence/baseline-release-hooks.patch.gz`; it changes test-hook availability, not the arithmetic or proof relation. Both runs used the same real two-token input, machine allocation, Release profile, precompiled targets, experimental 32-bit security and 10 proof-of-work bits. Each is a single run. Peak RSS is the whole test process peak including serialization and negative checks, not a standalone prover-only peak.

| Measurement | Before | After | Change |
| --- | ---: | ---: | ---: |
| Commit | 13.060 ms | 13.249 ms | +1.4% |
| Inference | 20.663 ms | 20.633 ms | -0.1% |
| Prove | 15.228 s | 8.466 s | -44.4% |
| Verify | 1.763 s | 0.998 s | -43.4% |
| Proof | 29,630,892 B | 16,227,366 B | -45.2% |
| Peak RSS | 197,212 KiB | 120,588 KiB | -38.9% |

The earlier 189.189 s Prove and 24.439 s Verify numbers were debug-profile measurements. They must not be used as a protocol-speedup denominator. In the matched Release baseline the prior floor node accounted for 84.4% of measured prover-node time. In the final Q8 run constant-floor nodes accounted for 50.3%, the remaining dynamic floor node 21.4%, square root 9.0%, maximum 8.2%, and explicit input/A/B range nodes 7.8%. These are inclusive node buckets, not measurements of the internal subprotocols. The non-power-of-two division by 768 still uses the dynamic floor relation.

## Q12 batched Model

Each result below is one Release run on the same allocation and experimental security parameters. The test includes complete Commit, Inference, Prove and Verify, equality to the independent integer fixture, claim routing/closure, and negative checks for changed input/output, A/B roots, missing graph/item and wrong opening. The peak is the whole-test process RSS including negative checks and proof serialization. These runs use a sequential scheduler despite the 16-CPU allocation.

| Tokens | Commit ms | Inference ms | Prove s | Verify s | Proof bytes | Peak KiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 8.102 | 14.094 | 9.651 | 1.156 | 18,919,071 | 124,592 |
| 16 | 60.559 | 102.181 | 53.126 | 6.547 | 103,517,339 | 655,012 |
| 32 | 134.389 | 227.695 | 102.512 | 12.692 | 200,161,325 | 1,266,376 |
| 64 | 307.758 | 531.178 | 201.889 | 25.030 | 393,398,731 | 2,421,136 |

The 64-token DAG ID is `e6404c39aa11e267e8756416ba3fb492535e4ab1b8bba8dfbf92dcc87f15ffa9`. Its saved proof SHA-256 is `581d82b154f864203b2752a29f8a324595a52b85729c4b143fb2b9a010a47fb9`; a new process using the same verifier accepted it in 25.111 s. Per-node records and layout maps are compressed under `evidence/`, and their aggregates are in the node summaries. For 64 tokens, constant-floor nodes consume 88.3% of measured prover-node time, explicit input/A/B range nodes 8.1%, dynamic floor 0.9%, and dynamic terminal openings 1.3%; other buckets are in the summary. Remaining fixed-division cost is dominated by the component work within that node; the node timers do not isolate individual internal range subproofs.

The 64 rows share one A vector root and one B vector root, while the 768 features are split over 192 feature-chunk polynomials and 194 graph proofs. Thus this is a token-batched composed Model, not a single polynomial covering the entire 64x768 tensor. The padding and proof bindings are described in `DESIGN.md`.

## Tests and remaining limits

The targeted Release suite ran 14 suites / 24 tests with no failures, covering Core floor and range components, 256/512 protocol version separation, Graph division/square-root/maximum, Engine tests, real-data reference, Q8 L_min, Q12 zero-variance and extreme-domain inputs, Q8/Q12 configuration mismatch, and the 512-lane graph/512-token Commit smoke tests. The four batch tests and the 64-token fresh-process verification are additional runs. All Workspace crates built in Release, and all Workspace test targets compiled in debug without executing historical long tests.

An additional attempt to compile all Workspace test targets in Release failed with E0599: a test hook in the old reduced GPT-2 model is gated to debug. This does not affect the passing Release build or the explicitly enabled new-model Release tests; it remains an engineering limitation. The interrupted unlogged targeted-test attempt is not counted. Existing old-model end-to-end and Softmax long tests were not run.

The 512-lane relation graph and synthetic 512-token Model Commit are tested, but a real 512-token inference or end-to-end proof was not run. It would use 512-lane tables and 768 feature chunks instead of 256-lane tables and 192 chunks; resource and time feasibility remain unmeasured. The current serial scheduler and repeated per-chunk range work are the primary observed scaling limits. The changed graph adds proof serialization version 7 and new DAG identities; earlier full Model proofs are not claimed cross-compatible. The experiment does not establish production security or FP32 bit-exactness.
