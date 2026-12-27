# Step 4.1.4 plan and acceptance

Baseline: d9b9321b4d6ff104e17814ecf2874cf645d4531f, fixed reduced GPT-2
Block, Q8 and experimental 32-bit security. Preserve mathematical relations,
historical evidence and complete Model proof; no Step 4.2 or precision search.

| Stage | Design and acceptance |
| --- | --- |
| Audit | Trace each instance configuration through graph construction, static data, numeric ranges, frozen ports and Compute/Prove/Verify. Identify all externally supplied Slot paths and concentrated range rules. |
| Instance configuration | Central model-owned instance configs; validate producer/consumer contracts and explicitly reject unsupported conversions. Derive each static tensor and composite intermediate from its own instance and checked math; bind effective config to ProofDAGId. Retain existing Q8 relations and tables, no unsupported mixed configuration silently accepted. |
| Execution | Reuse a frozen, commitment-bound graph and prepared metadata when safe; preserve checks across arbitrary caller-supplied commitments and verifier-approved identity. Avoid repeated graph construction and range derivation, without weakening input, commitment, or request binding. |
| Graph | Every externally supplied invalid Slot returns an error, including primitive and composite builders. Move applicable range rules to their own relations without changing their math. |
| Tests | Independent same-type instance configs in a representative Model, actual two-precision four-phase proof and cross-configuration rejection; Block instance isolation and unsupported precision checks; dimension/range/invalid Slot and tampering/closure tests. |
| Performance | Reproduce baseline, alternate warm inference-only samples of baseline and candidate, explain boundaries and variation; add segment timing where useful. Re-run isolated complete Block Commit, Inference, Prove, Verify, proof size and whole-test peak RSS. |
| Final | Saved proof verified by a fresh process using the same verifier; full workspace on the exact final commit; preserve raw evidence and hashes, normal fast-forward PR #53, coordinator RELEASED. |

The d9b9321b recorded single sample is 123.829 ms Commit, 207.719 ms
Inference, 395.141 s Prove, 47.432 s Verify, 63,471,114 B and 591,772 KiB.
The earlier 64290250 single sample was 185.868 ms Inference. The 244 recorded
inference node events total 3.931132 ms and 3.962506 ms respectively, not
the total change; prior single-run timings do not identify the cause.

Implementation, performance and saved-proof evidence are recorded in [RESULTS.md](RESULTS.md). The report commit is checked by a separate full Workspace run before delivery.
