# Step 4.2.16 PCS resources and WHIR parameter preflight

Baseline: `ddab969e207062d87011fe5e9673e61299f626d8`. Pending human review of Natural Score remains open.

This experiment keeps the 32/10, 90/17 and 128-bit backend targets distinct from any claim about the security of the complete proof system. It does not change proof mathematics, numerical configuration or transcript labels. The model's resource configuration defaults to 64 shared PCS workers and remains configurable.

The actual backend constructor was checked for variable counts 6 through 22, including the previously audited T64 (6–20) and T512 (8–22) domains. 32/10 and 90/17 were accepted. 128/32 was rejected at 15 variables (required 33); 20 variables required 42 and 22 required 51. The minimum tested common budget is 128/51; 128/42 covers the T64 domain audit only. These are constructor checks, not completed proofs.

A real 14-variable Opening with 64 pool workers took 0.00695 s at 32/10 and 0.07608 s at 90/17. Both 128/42 and 128/51 openings exceeded a 60 s bound (terminated at the explicit timeout); their total runtimes are unknown. The process used about one CPU core while the 64-worker pool existed. These single-domain observations cannot establish the cost of all domains. The high-PoW cases require resource planning; no full-model result is implied by this preflight.

Directory review: division clipped rescale and its wide/endpoint relations are grouped; obsolete Softmax lookup and requantize are test-only; 512-specific affine/product adapters share the generic adapter and keep Rows512 protocol version selection. Existing archive and protocol-version tests are retained.


## Frozen-source measurements

Execution commit `ed97a266c5de0dda1cd6e49f520cd2894e62d752`, tree `a5ce0976e3e5a63b8a587dc8cdf3d89bc9a210d5`. All four completed cases use the same executable source, real fixed inputs/weights, Release, 64 shared PCS threads, CPU affinity 0–63 and 32/10 or 90/17 as shown. Separate process replay and test exit were zero. Normal HWM is before negative controls; the whole-test HWM includes them. CPU is the average of the entire test process (100% = one core), not an isolated Prove measurement.

| Bucket / WHIR | Commit s | Inference s | Prove s | Verify s | Proof bytes | Static C | Dynamic C / O | Range count/s | Sumcheck linear+product count/s | Merge count/s | PCS C/O s | HWM normal / whole KiB | Test CPU % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T64 32/10 | 0.659384 | 2.185777 | 15.013254 | 0.844199 | 10,327,560 | 34 | 353 / 603 | 92 / 11.636 | 549 / 1.773 | 302 / 1.380 | 2.293 / 6.302 | 1,080,352 / 2,251,016 | 595.2 |
| T64 90/17 | 0.662052 | 2.325743 | 287.273308 | 1.724949 | 25,806,216 | 34 | 353 / 603 | 92 / 152.728 | 549 / 1.822 | 302 / 1.423 | 2.311 / 278.129 | 1,088,836 / 2,291,112 | 164.9 |
| T512 32/10 | 0.721326 | 17.372630 | 176.328272 | 2.172894 | 25,042,207 | 32 | 634 / 882 | 92 / 150.811 | 1110 / 23.664 | 583 / 18.607 | 31.810 / 66.364 | 10,244,952 / 10,244,952 | 919.9 |
| T512 90/17 | 0.719001 | 17.391989 | 622.789879 | 4.371415 | 65,811,583 | 32 | 634 / 882 | 92 / 471.215 | 1110 / 23.755 | 583 / 18.624 | 31.911 / 511.947 | 10,281,572 / 10,281,572 | 371.7 |
| T64 128/51 | — | — | not run | — | — | — | — | — | — | — | — | — | — |
| T512 128/51 | — | — | not run | — | — | — | — | — | — | — | — | — | — |

128/51 was not launched as a full case because the measured 14-variable Opening exceeded a 60 s limit and completion cost could not be established within the granted budget. This does not prove the configuration cannot run. The 128/32 constructor was rejected; full audit and timed-out probe logs remain in the evidence archive. PoW-only duration is not separately instrumented: PCS Opening time includes PoW and other work. These are backend target settings, not a statement of full-system security.

Metrics are inclusive and overlap: Range, Sumcheck, PCS and operator subtotals must not be summed. Prove excludes independent verifier initialization. Every completed case compared integer output and recorded intermediate tensors against the fixed per-bucket references, checked Padding and negative controls, and verified the saved proof in a separate process. T512 denotes 500 valid tokens in the 512 bucket.

### Operator timings (inclusive Prove seconds)

| Operator | T64 32/10 | T64 90/17 | T512 32/10 | T512 90/17 |
|---|---:|---:|---:|---:|
| LN1 (within QKV) | 1.623309 | 59.439298 | 10.013729 | 88.049982 |
| QKV direct | 1.864707 | 62.546588 | 10.282091 | 90.440034 |
| Attention Score | 2.779400 | 67.689692 | 17.564292 | 115.585554 |
| Softmax | 1.679662 | 41.226054 | 86.371389 | 172.523885 |
| Attention × V | 0.431796 | 2.070878 | 3.658565 | 12.364166 |
| Output Projection | 0.166941 | 0.270411 | 0.815020 | 1.477033 |
| LN2 | 2.585980 | 81.547028 | 16.547307 | 119.014032 |
| MLP c_fc | 0.246409 | 3.454418 | 0.258958 | 2.695704 |
| GELU | 5.901824 | 79.457515 | 43.746973 | 173.935166 |
| MLP c_proj | 0.245239 | 1.727702 | 0.350561 | 1.288691 |
| Block output | 0.907197 | 9.760701 | 6.934304 | 23.824919 |

### Evidence checksums

- T64 32/10 saved proof SHA-256: `8f321c0a4f81a022242f986c315a30a8c5bfbd251bad372a943e73186ed0742c`; independent replay exit: 0.
- T64 90/17 saved proof SHA-256: `539ef12ac78364ab89320d76925973d9c30c91f26b252d202842e4d4753656e5`; independent replay exit: 0.
- T512 32/10 saved proof SHA-256: `68a320c7ca7cc49f44eb72d4d49e2afacd8e06bf7a445a2e6765c3beb8be218c`; independent replay exit: 0.
- T512 90/17 saved proof SHA-256: `30f577d7b3f432a1e026c93cc9b42cf2d4d4a1bd23a16e633d64a447f9d59915`; independent replay exit: 0.

Internal evidence includes saved proof, public input/output, requested length and bucket, public commitment and model ID, fixed fixture pins, checksums, complete logs and resource measurements. Reproduce from a clean copy of the frozen source with the pinned fixtures: set `ZKIE_PCS_THREADS=64`, `ZKIE_PCS_SECURITY` and `ZKIE_PCS_POW`, then run the ignored real-model and saved-proof verifier tests in `causal_softmax_model` using `--release --locked --offline --all-features`. The archived environment manifest supplies the fixture and proof paths.

The Workspace release test ran 111 result groups: 341 passed, 0 failed and 53 pre-existing ignored; `cargo fmt --all -- --check` passed. The first two attempts failed during compilation because historical research imports had not yet been moved; their original logs are preserved, and the fixes are in the frozen execution commit.

### Compatibility, configuration and replay

The previous 32/10 T64 and T512 saved proofs both passed the new independent verifier, and the per-bucket public model identity bytes matched the previous version. The 90/17 publication identity and DAG differ from 32/10; the parameter-binding negative controls rejected changed parameters. The proof bytes themselves need not be identical across fresh proving runs.

The measured T64 32/10 Prove is 15.013 s versus the stated 16-worker baseline 21.272 s (29.4% lower); T512 is 176.328 s versus 265.031 s (33.5% lower). These are single runs, and the worker count and available CPU affinity differ. T64 90/17 Prove is 19.13 times its 32/10 result and proof size 2.50 times; T512 is 3.53 times and 2.63 times respectively. These ratios are observed comparisons, not predictions of 128/51 runtime.

The actual model fixture reports 64 PCS workers; one observed model process had 67 total threads and CPU affinity 0–63. PCS backends consume the shared Engine-managed pool, and derived backends inherit it. The test-process CPU figures include initialization and negative controls. Existing explicit serial or 16-thread unit-test fixtures remain test-only.

After loading the archived pinned fixtures, set `ZKIE_PCS_THREADS=64`, `ZKIE_PCS_SECURITY`, `ZKIE_PCS_POW`, and the per-case `ZKIE_PUBLISHED_COMMITMENT`, `ZKIE_PUBLISHED_ID`, `ZKIE_PUBLISHED_PROOF`. Then run:

```sh
cargo test --release --locked --offline -p zkie-gpt2-124m-block --all-features --test causal_softmax_model real_60_independent_bucket_model -- --exact --ignored --nocapture
cargo test --release --locked --offline -p zkie-gpt2-124m-block --all-features --test causal_softmax_model independent_bucket_saved_proof_verifier -- --exact --ignored --nocapture
cargo test --workspace --all-features --release --locked --offline
cargo fmt --all -- --check
```

The internal archive's per-case request metadata records its actual measured commit/tree, length, bucket, parameter pair, DAG and publication identity. `EVIDENCE.sha256` names archived artifacts relative to the evidence root; the proof and input data are not added to Git. The architecture Gist was updated append-only and read back at revision `376bde5a8d866d716ab2e91babd70c493061fc5e`. Natural Score's previous human-review item remains open.
