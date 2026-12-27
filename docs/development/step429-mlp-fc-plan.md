# Step 4.2.9 — c_fc

Base ee38621d. Extend only first MLP Linear through unique Gpt2Block; no GELU.
Reuse general Linear, native static weights/bias, frozen instance precision
and LN2 downstream routing. No new protocol.

Implementation, real-model verification, integer reference, capacity derivation
and bucket checks complete. Workspace regular tests, Release test-target build and fmt passed. Exact outcomes are tracked
in research/step429-mlp-fc/VALIDATION.md. See REPORT.md for tested source,
limitations and evidence. LayerNorm A remains production. Delivery is for
Review, without merge.
