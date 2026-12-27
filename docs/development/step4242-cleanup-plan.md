# Step 4.2.4.2 final cleanup

Baseline `1373424608c59f30825c8f2c03e5d9a6aceecb25`. Audit every Backend constructor, explicitly provide shared execution resources at callers and test fixtures, preserve resource inheritance in derived backends, and do not reintroduce a Core default pool. Remove obsolete Softmax-specific maximum/adjacent-selection components only after checking their users; retain inference computation and generic relations.

Run the entire ordinary workspace suite without altering ignore annotations, record all passed, failed and ignored counts, and run the real Q14 64-token Model with the same inputs, 16 PCS threads, Release and 32/10 research parameters. Verify saved old proof with the final verifier, compare identity, outputs and commitments by hashes, run independent-process and negative checks, and compare against the 22.18 s / 0.651 s baseline. Save logs and state all exclusions before updating the existing PR branch.

Completed evidence: `research/step4242-cleanup/REPORT.md`. The complete ordinary Release workspace suite passed; explicitly ignored cases are enumerated, and the Q14 baseline proof was cross-verified and reproduced byte-for-byte. Other precisions and a separate Debug execution suite were not rerun.
