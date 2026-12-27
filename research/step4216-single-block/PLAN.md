# Step 4.2.16 — Single Block Proof Optimization Research

Baseline: ea9558e11d0b7bf3b870b2815b575fd2342baa2e (normal merge of PR #53).
Its source tree is identical to accepted 1b510514fbaeadaa2303d0e8005d86ee52453db3.
The accepted T64/L60 evidence is retained; T512/L500 has now completed its first full proof and independent replay after separately recorded functional range/domain adaptation.

1. Freeze real L500 inputs, weights, integer and native FP32 references. Establish unoptimized T512 complete Model execution and independent saved-proof verification before optimization. Record functional fixes separately.
2. Measure authenticated static-range reuse, shared bit/chunk decomposition (including 8/16-bit lookup candidates), and native-row LayerNorm domains as independent research directions. Keep unsuccessful experiments. Preserve all numerical and proof constraints.
3. Final source: complete independent T64/L60 and T512/L500 C/I/P/V, saved-proof replay, exact outputs/intermediates/padding, controls and Workspace regression. Compare timings, counts, sizes and memory without double-counting nested metrics.

Start-of-work directory check: Core owns generic relations; Graph owns tensor operators and domain binding; Engine owns execution and claims; Models owns configuration/composition; research owns experiments. The existing workspace architecture and tracked directory inventory were inspected. The initial checkpoint was plan-only. The separately documented functional follow-up is now validated.

Status: both range-adapted complete baselines, independent replay, Workspace (329/0/53), basic buckets, Release targets and fmt passed. Component comparisons and the static-range/native-row candidate are implemented; final two-bucket proof/replay and Workspace acceptance are pending. See BASELINE.md; proceed to the three authorized research directions. This is not final Step4.2.16 acceptance.
