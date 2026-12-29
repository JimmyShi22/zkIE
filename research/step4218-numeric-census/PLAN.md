# Step 4.2.18 — full GPT-2 numeric census

Baseline: 43df5538f6b35a54b2de6a0438dfa39d1cddac2c, after separately delivered .11.
Research only: no model/proof production changes, proofs, or new formal buckets.

1. Reuse the existing independent integer reference kernels; check Block0 against saved .11/.16 stages and weights before extending the orchestration to twelve layers.
2. Pin full GPT-2 checkpoint, shared EXP/GELU tables and deterministic real-text inputs at full and partial 16/64/512/1024 lengths. Keep raw data on the leased machine.
3. Capture native eager FP32 boundaries and all integer stage/auxiliary ranges. Use exact wide integer arithmetic with explicit overflow fallback, never clipping contracts to make execution pass.
4. Compare sample coverage at 16/19/20/21/22/23/24 bits separately from static interval capacity and producer/consumer implications. Report full logits and last-token top-k.
5. Test research helpers, publish aggregate CSV/JSON, hashes/reproduction instructions, recommendations and limitations. Independent commit; keep PR56 Draft and release manager lease.

Architecture checked before work: v1.6 Gist revision 652088e0d25cb87623e2688a5bf69d307acbcc7f, workspace.md, directory-tree.txt, development/guide.md. Existing bucket publication semantics unchanged.

Completed: 9 full numeric cases, 13-stage exact Block0 archival comparison, 7 unit tests, static intervals, separate embedding-order full-chain comparison, aggregate reports and hashes. No proofs or production modifications. Final release status is recorded with delivery evidence.
