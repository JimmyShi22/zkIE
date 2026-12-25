# v1.5 shape migration — historical experimental checkpoint

This file records an earlier intermediate state and is retained as historical evidence. For the current result and remaining limitations, see REPORT.md.

Status: incomplete; this is not Step 4.2.4.3 acceptance. The model publication and verifier are not yet integrated, and no shared static commitment exists across all three buckets. In particular, LayerNorm currently commits token-expanded parameter polynomials; the Softmax lookup backend also varies with tensor capacity. A catalogue of digests alone does not establish the required cross-bucket sharing and must not be used as a substitute.

## Scope and recorded observations

- Added a checked bucket selector and DataNode shape/causal-region helpers. These are not yet the authoritative shape representation for the existing compiled Graph.
- Introduced valid-prefix Softmax compute and proof handling for a fixed-capacity graph. Its request binds the actual length and the padded rows and future entries are constrained to zero. This changes the Softmax proof encoding; old proofs are not represented as compatible.
- A real 60-token, 64-capacity model trial produced exactly 49,152 outputs matching a separate compact 60-token integer reconstruction, with 21,960 valid, 21,240 future-mask, and 5,952 padding positions. Wrong length, padded/future output, C, mask, EXP, missing score and missing normalization were rejected in the trial. A second process verified its saved proof.
- That trial used Release, 16 PCS threads, 32-bit research security and 10-bit PoW: inference 0.272 s, proving 22.109 s, verification 0.660 s, proof 10,068,695 bytes, peak RSS 667,348 KiB. These are experimental fixed-64 figures, not unified-model acceptance or final-tree results.
- The 16-capacity real model ran a rectangular proof and verification in an intermediate trial. The 512-capacity model was constructed and ran commit/inference on a 64-token real prefix; its 64-by-64 outputs matched the preexisting 64-capacity output. No 512-capacity proof was run.
- Compact reference output SHA-256: `fbc638015266db071a66fbcca171e4a412cc458248d126ea18d3a0f6f0996d95`; fixed-64 padded reference SHA-256: `baaf8f3eee1069b8f05d226fd486d3e2c920c85342a9b4dbb55a4b4f4261ccdd`.

## Remaining work

Make DataNode shape authoritative throughout graph compilation and port binding. Implement one static commitment set actually shared by all compiled capacities, with all necessary links to each graph; implement the real unified Model and independently selecting verifier. Complete request/context isolation and negative checks at that unified entry point. Re-run all required tests and the real 60-token C/I/P/V with independent process verification on the final source, with resource and comparison evidence. Demonstrate the precise tested level of each capacity; do not infer 512-token proof acceptance from construction and inference. Recheck that graph and proof versioning match the final semantics.

## Checkpoint workspace regression

`cargo test --offline --release --workspace --no-fail-fast -- --test-threads=1` completed successfully at this checkpoint: 86 suites, 237 passed, 0 failed, 34 ignored. This is not evidence for subsequent source changes. SHA-256: workspace log `7e326b276eb4ab6610f8dc5ad50249485696478305856b5bc491ab0406cb0526`; intermediate 60-token log `a3d29d6e4b9b2714ef133644e092ec65680ca294359cb08faa992209d3dc7649`; independent-verifier log `be5bbed6921ba3927295b3c847794e2c24a7d21fd4d69af3411964cf5db57549`; saved proof `aae5db9873e6137ebdf2874c6cea18aba9025a4f61a7bbe389721cfe4be560cd`. The 16-capacity proof and the 60-token proof were run before subsequent test-source changes and are recorded as intermediate evidence only.
