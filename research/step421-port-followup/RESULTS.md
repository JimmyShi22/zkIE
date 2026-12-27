# Step 4.2.1: Port and DataNode follow-up

The starting point is `76d8b77cf4b2a0dc3a741d8961da3c2d7135d5d5`. The final executable source, targeted tests and both workspace compilations correspond to `da5548d89ba8944d10225fa59f52c06fcfca010b`. The report and evidence are documentation-only additions. No earlier model or experiment was removed.

The verifier now requires completion of the same claim trace as the prover. The compiled proof layout supplies the runtime proof graph and the reversed Compute wiring. Rescale checks its instance configuration and derived output bounds during numeric plan compilation. Tensor coverage is derived from successfully completed internal plans and their actual terminal and output slots; no unconditional six-port receipt remains. Port and DataNode contracts and each relation's numeric configuration continue to participate in ProofDAGId.

## Real 64 × 768 Q12 model

One isolated Release run per version, same test host and CPU affinity (16 logical CPUs), Rayon limited to 12 threads, Rust/Cargo 1.93.1, same input fixture, 32-bit research security and PoW parameter 10. The baseline has the same four metrics-only Sumcheck guards applied to `76d8b77`; the instrumentation files were compared byte-for-byte. These single measurements do not establish a statistically significant performance change. They are not production security parameters.

| Measurement | Baseline `76d8b77` | Modified source `da5548d` |
|---|---:|---:|
| Commit | 104.853 ms | 104.491 ms |
| Inference | 245.177 ms | 244.695 ms |
| Prove | 31.026 s | 32.510 s |
| Verify | 1.881 s | 1.882 s |
| Proof size | 34,834,388 B | 34,834,388 B |
| Process peak RSS | 434,596 KiB | 438,800 KiB |

Both runs used the real captured Q12 fixture, SHA-256 `beb01b0bc497665c0acec87549d3d9aee9fbcc0c4a9c1ce7ef5d768adeedd9b9`, and checked every output and each row's A/B against the independent scalar integer reference. Both passed the Model Commit, Inference, Prove and Verify entry points and their negative assertions. A separate verifier process accepted the saved modified-version proof in 1.891 s. The two sampled proof files have the same SHA-256 `fffd6811aa4b477a3ab7269b846639defd6e5d28fcf18e481cb6c7d166f8c018`; the measured ProofDAGId was `b1949dc3078c7d79873898b5ceaf759094caf24ec8e301618e542444dee5136b` in both runs. This is a compatibility observation for this configuration, not a claim about all proofs.

The model test rejects modified input, output, static gamma, missing graph/item, incorrect opening and modified A/B commitments; its row-swap controls execute where the fixture rows differ. The runtime tests cover shared data, multiple points, virtual claims, merge and valid inactive branches. These are functional checks for the tested configurations.

## Inventory and protocol counts

The measured graph has one outer Tensor OpNode, six outer DataNodes and five internal proofs. The inventory test reports the same 335 internal nodes, 383 Claim edges, 151 Transcript edges, 766 internal Claim ports and 383 numeric bindings in both versions. The outer graph has 12 Claim port endpoints. Metrics record the same per-phase PCS calls: Commit 10 commitments, Inference 20 commitments, Prove 921 commitments and 1,815 openings, Verify 13 commitments and 1,815 opening verifications. Prove/Verify respectively recorded 36 range calls, 16 affine calls, 4 product calls, 49 merge calls, 6 fixed-floor calls, 1 fixed-divisor call and 847 multiplication reductions.

The new instrumentation records 0 linear, 49 product and 847 multiplication-reduction Sumcheck invocations on each side, i.e. 896 explicitly instrumented calls during Prove and 896 during Verify. These figures exclude any Sumcheck work internal to the third-party PCS, which is not instrumented; they are not a whole-system total. Inclusive protocol durations overlap and must not be summed.

## Tests and evidence

- Workspace Debug and Release test targets compiled with `--offline --locked --workspace --no-run` at `da5548d`; formatting passed.
- Targeted Release tests at `da5548d`: Graph runtime 18, Rescale instance validation 1, Port/Rescale integration 7, Engine 2, Core 7, model/configuration 3 and Q12 boundaries 2 passed. One unrelated model test was explicitly ignored. The new inventory test also passed at `da5548d`.
- The 64-token model and independent saved-proof verifier passed as described above. Full historical runtime regression was not run under the current testing policy.
- During the prior work, a two-token intermediate run reported `numeric port coverage`, with the diagnostic `Topology`. The `76d8b77` baseline and the current 64-token runs both passed after the intermediate correction; this does not turn the earlier failure into a final-source result. A separate two-token smoke test during this follow-up initially failed with `tensor output coverage` due to the newly added coverage check and passed after correction. Both diagnostic logs are retained.
- Redacted logs, topology and protocol CSVs and their hashes are under `evidence/`. The large proof is retained separately; its hash is above. Run `reproduce-64.sh OUTPUT_DIRECTORY` with a provisioned offline Cargo cache to repeat the real model and independent verifier. Details of local resource allocation are not part of this public report.

Limitations: one measurement per version, 32-bit research parameters, PCS-internal Sumcheck calls are not counted, and no full historical runtime suite. Native FP32 quality was not re-measured in this framework-only follow-up.
