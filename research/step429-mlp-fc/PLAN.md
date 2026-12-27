# Step 4.2.9 — MLP first projection

Base: ee38621d2408562a5be1fe54eede43f568fdc298.

Scope: extend the sole Gpt2Block entry with real block0 c_fc, Q12 input and weights, Q12 bias aligned exactly to Q24. Reuse the general Linear direct-claim path; no GELU or new protocol. LN2 remains virtual. Static column bounds come from the enforced LN2 contract and authenticated weights, never sample extrema.

Acceptance: real 60/T64 C/I/P/V, saved-proof independent verification, independent integer reference, FP32 error attribution, padding and binding negative tests, T16/T512 basic checks, regular workspace tests, Release compilation and fmt. Record measured source/tree and raw evidence hashes. Report static/dynamic PCS, native domains and any unverified coverage. Compare the supplied Step 4.2.8.3 baseline; inspect allocation lifetimes without speculative RSS attribution.

Status: implemented and validated on 83d6836; full real-model run, separate verification, bucket basic checks, regular Workspace execution, Release compilation and fmt passed. See REPORT.md and VALIDATION.md. Await Review after delivery; no GELU.
