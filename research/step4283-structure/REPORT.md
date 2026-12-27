# Step 4.2.8.3: structure and ownership

The executable source tested is commit `ffef404db63164a73b7d45b04a49c3b34c1160c6`, tree `577511f6ef55b6072d5a5403965a5b4a3e6b2051`; the subsequent delivery commit contains documentation and evidence only. Baseline is `5d5eee967a823509fed68f55c60ea8ef6da60b63`. The architecture document revision is `bd5f3d305377e1905a556d8b7fd9d4c9b476122f`. It adds engineering placement rules only.

## Placement and retained boundaries

* Formal Graph operators now reside in their own `node/op_node/<name>/` modules. Graph-bound affine, product, dot, range, lookup and projection adapters are in `node/data_node/`; the LayerNorm range adapter is retained. The graph-independent public lookup protocol moved to Core. The historical standalone Softmax relation and its regression test remain together under Graph tests.
* The generic signed-floor conversion moved from Linear to `op_node/rescale/floor.rs`; `rescale/linked.rs` owns shared chunk mapping and padded scalar-table construction. LayerNorm and Linear call the same Rescale interface. Request-specific claim aggregation still uses the generic Engine claims facility; LN2 connects its specific graph and requests. This is not a new protocol or claim-closure mechanism.
* Model-wide graph helpers are in `graph/builder.rs`, LayerNorm configuration in `graph/layer_norm.rs`, and QKV topology in `graph/qkv.rs`. LayerNorm proof routing and component tests have dedicated modules; `Gpt2Block` remains the sole production Model. Legacy reduced Block and arithmetic POC remain regression crates. Historical reports and revision links are indexed in `research/README.md`.
* Some dimension-specific Graph adapters and protocol-internal commitment boundaries remain, as required by their current interfaces. This refactor does not claim they were generalized or optimized. The existing protocol labels and serialized types were retained.

See `docs/architecture/directory-tree.txt` for the full tracked inventory and `docs/architecture/workspace.md` for layer responsibilities.

## Real 60-token model and compatibility

One run per row, same machine and captured GPT-2 124M Block 0 weights/input, 60 valid tokens/T64, 16 PCS workers and otherwise serial, Release, 32-bit research security and 10-bit PoW. Times are single observations, not a performance distribution. Peak RSS and CPU are process measurements including surrounding checks.

| Source | Commit s | Inference s | Prove s | Verify s | Prove C / O / Range / Merge | Proof bytes | Peak RSS KiB |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Baseline | 0.484728 | 0.340360 | 26.700928 | 1.006195 | 387 / 607 / 98 / 384 | 13,426,896 | 790,148 |
| Refactor | 0.487292 | 0.341778 | 26.853256 | 1.013706 | 387 / 607 / 98 / 384 | 13,426,896 | 851,512 |

Prove and Verify increased by approximately 0.57% and 0.75% in these single measurements. Peak RSS increased by 61,364 KiB (about 7.77%); no cause or noise distribution has been established, so memory parity is not claimed. Aggregate CPU was 477.55% for the measured process. Nested scopes and per-node timings are in [model.log](evidence/model.log); they should not be summed as independent costs.

All 49,152 output integers, including padding, matched the independent reference. The model commitment, request identity, DAG ID and complete proof bytes are byte-for-byte equal to the saved baseline; SHA-256 values are in [manifest.json](evidence/manifest.json). The old saved proof was verified by the new verifier in a separate process, without regenerating it ([log](evidence/old-proof-verify.log)); the newly generated proof also passed separate-process verification ([log](evidence/independent.log)). A matched output permits reusing the prior FP32 sample comparison, mean `0.000291573` and max `0.002013450`; this is not a new full-domain guarantee.

The actual model test rejected incorrect length, output, padding and cross-request context, plus the recorded residual branch and selected LN2 weight/configuration/auxiliary negative controls. The detailed executed markers are in the model log. T16 and T512 were separately built, committed and inferred ([log](evidence/buckets.log)); a T512 full proof was not run. The precision-to-DAG check passed ([log](evidence/precision.log)).

## Workspace tests and reproduction

`cargo test --workspace --locked --offline` completed with exit 0: 97 test targets and six doc-test targets, 311 passed, 0 failed and 49 explicitly ignored. Ignored captured-input or long tests were not silently converted from ordinary tests. The [workspace log](evidence/workspace.log) retains individual results; machine-specific paths are redacted in the published copy. `cargo test --workspace --release --all-targets --locked --offline --no-run` and `cargo fmt --all -- --check` passed. The full-feature Debug all-target check also passed; see the raw log hashes in the retained evidence. Warnings are retained in the logs.

The actual model entry and independent verification were run with `bash research/step428-ln2/run.sh` after setting `CARGO_TARGET_DIR`, `ZKIE_EVIDENCE`, `ZKIE_QKV_DIR`, `ZKIE_SOFTMAX_NUMERIC`, `ZKIE_SOFTMAX_TABLE`, `ZKIE_PROJECTION_NUMERIC`, `ZKIE_REFERENCE60` and `ZKIE_LN2_NUMERIC` to the retained fixture files. The old-proof check uses `independent_bucket_saved_proof_verifier --ignored --exact --nocapture` on the same release test binary with the saved baseline proof, commitment and identity. Fixture, raw log and executable hashes are in the manifest. Raw logs, both proof copies and captured fixtures remain in the authorized evidence storage; no credentials are included.
