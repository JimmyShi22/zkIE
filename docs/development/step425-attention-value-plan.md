# Step 4.2.5: Attention × V

Status: implementation and the requested T64 validation completed; awaiting review.
Baseline: 5877cd7812a82fb82df7241625c61c07e16f537d.

The existing Block model now composes the reusable attention-value tensor node.
Q20 P and Q24 V produce Q44 without requantization. The P proof is bound to
Softmax; V and its explicit range claim join Q and K at the fused projection.
The frozen graph binds dimensions, ranges, and precision to its new identity.

The tested source revision, complete Model measurement, numerical bounds,
reproduction, FP32 comparison scope, ordinary Workspace regression and remaining
limitations are in research/step425-attention-value/REPORT.md. T512 received
bucket construction and inference checks, not a full proof. Do not advance to
the next operator until review.
