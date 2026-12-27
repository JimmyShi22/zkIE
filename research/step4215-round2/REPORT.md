# Step 4.2.15 round two — accepted measurement

Final executable source **cb298cf** (full commit/tree in replay-hashes.json). Round-one published base **79e48cc8**; initial research checkpoints7c5d5dd/06a61bac and PAUSE-0012.md are retained. Jimmy approved the32-bit size/performance tradeoff before resumption. No changes to mixed rounding, precision, authenticated producer bounds, integer output, mask, padding or32-bit research/10PoW parameters. This is research configuration, not a production security claim.

## Whole Model

Real GPT-2 124M Block0,60 active tokens/T64,CPU0–15,PCS16 only,Release,same input/weights and hardware as round one. One final successful complete proof; the earlier attempt stopped before Commit/Prove at an obsolete test-domain assertion, retained as an error record. No measured whole-model regression. Values below are single whole-model runs, not confidence intervals.

|Metric|Round one|Round two|
|---|---:|---:|
|Commit|1.198594659|1.154530605|
|Inference|2.266451133|2.291120786|
|Prove|30.638634671|28.92417202|
|Verify|1.050258981|1.00707512|
|Proof bytes|14249400|13336045|
|Normal HWM KiB|1195300|1080244|
|Dynamic commitments|385|360|
|Openings|626|592|
|Range|95|94|
|Merge|379|363|

Prove saves **1.714463s** versus round one and **5.899889s** versus4.2.14 (34.824061268s); **below30s**. Inference increased24.670ms in this single run; no inference speedup claim or causal attribution. Normal memory is after Verify before negative controls; whole test including controls2271296KiB is a different measurement. Static commitments remain34. Nested Range/PCS/Relation times must not be added to whole Prove.

## Implemented and locally measured

1. **Aligned GELU ranges.** The certified c_fc input bound1378585286400,shift12,half-offset2048 yield quotient[-336568673,336568673]. Select32-bit signed encoding and32-bit nonnegative tail; all32 planes are reconstructed and the sign is bit31. No unconstrained padded high bits; upstream authenticated bounds unchanged. Shared quotient bits still drive GELU sign. Approved local pair: tight30/29=1.297862s,303841B; aligned32/32=1.408366s,191574B. Larger proof reduction was explicitly selected over the8.5% local time cost. Frozen real component vectors,not full-model measurements.
2. **Softmax complementarity.** Core positive_part proves I-D=Q+K,I,D>=0,I*D=0. Source quotient interval comes from the existing rescale. Integer bounds cover the affine difference and product below centered field capacity. Consequently I=max(Q+K,0),I<=K since Q<=0; old Q+K column/link and Max auxiliaries are absent. Same-query local comparison versus round-one bounded Max:1.415395→1.027908s,717044→351851B. Generic Max callers unchanged.
3. **Affine auxiliary reuse.** Generic pointwise product accepts a public constant on the full right-input domain. GELU D*(U-K)=0 opens U itself and evaluates the offset; no shifted-column commitment or affine link. Local median49.114→19.754ms,94788→47198B,1→0 C and4→2 O. Core zero-offset callers keep their previous transcript. Constant offset is transcript-bound. Full Boolean-domain padding is included,not silently treated as a masked constant.
4. **Immutable prover data.** Retained WHIR layout/Merkle data was eagerly cloned at wrapper boundaries. Share it immutably and only materialize owned data for a consuming opening; unique ownership can move it.16 retained copies of the same18-variable source: median45.302ms→0.985µs; process HWM about156208→25512KiB. Opening about42.17→41.37ms; this small opening difference is not claimed as a protocol optimization. Proof lengths both29096B and openings verified. Whole-model peak is separately measured. No PCS batching or additional parallelism.
5. **Discarded bits.** Constant-divisor Compute used two discarded bit-plane allocations. Replaced by the existing equivalent integer check_values; all proof Range relations remain. Constant-floor equivalent change was already in round one.
6. **EXP zero tail.** Instance clip support16→12 only for the accepted Q14/Q15 table. Exact old262145-entry table SHA d407d56440fa7741f5b62d831a9e88cff861ba2ff2350db0f011adb0d5fcca69: all65536 removed entries and the new endpoint are zero. New196609-entry table SHA682bc9163c9ab37ee03b8d1f0790471897044bdc69424af16546622968e5eff0,domain524288→262144. Every old grid point maps identically; farther-left inputs select the same zero. Retained entries are copied byte-exactly,no floating regeneration. Local same-query EXP comparison5.970450→5.639172s,1368010→1334095B; C35→34,O47→46 (C includes one static table commit). Static table commit47.427→23.171ms approximately. Q10/Q12/Q14 input with Q20 output cannot use12: endpoint nonzero,tests reject and retain16. C witness allowed interval,normalization tolerance,probability budget,Mask and source ranges unchanged. Models carries explicit clip setting; Compute/lookup/Prove/Verify/table and DAG bindings use it. No OpNode hardcoded12.

See resumed-local-measurements.json for all alternating runs,actual counts and timings. Local comparison inputs and included/excluded commitment work are documented in their research source; they are not substituted for the final Model.

## Assessed without a new production optimization

- **LN row domain:** A/B already native T×1 and Gamma/Beta feature-native. However SumBit's mean/squared sums and subsequent sqrt/division use the existing T×256 relation backend. AtT64 this is14 variables versus6 for a row table. Round-one mean constant-divisor inclusive costs were282.805ms(LN1) and268.800ms(LN2). A row-native implementation would need a heterogeneous execution boundary and complete cross-domain producer/consumer claims; that change is **not implemented or benchmarked end-to-end here**. Existing broadcasts/relations remain. No native-row speedup claimed.
- **Claim duplicates:** optional Engine diagnostics at both T16 and finalT64 report12 groups,49 claims,0 same-point duplicates,0 conflicts. These are Engine entry groups,not the363 total Core/Graph Merge calls. No dedup path was added for this observed zero opportunity; distinct points/obligations remain unchanged. Diagnostics excluded from default production feature set.
- **Remaining copies:** backend ownership at opening still needs a copy when shared; this is not zero-copy PCS. No new weights cache,global batching or scheduler change. Bit plane generation required by Range remains; only discarded validation planes removed.

## Correctness and compatibility

All49152 final output integers (including padding) equal4.2.14; all frozen stages also match. EXP C and output-index Compute equality additionally checked forT16/T64/T512. Independent process verifies the saved successful proof.41 proof mutation controls plus precision/layer/table/clip/config controls reject. GELU signed ties/endpoints,offset binding,invalid index/shape/source intervals and positive-part controls covered by targeted tests.

DAG **cf56d4872a9cee18160751aa7b32cbd73ffec1c1b80a150b4b4f1c04f02946df** differs intentionally. Definition domainv11,proof headerv24,Graph GELU aligned relation and Softmax positive-part/instance-support versions bind the changes. Static EXP table commitment changes. Previous round proof is explicitly rejected under the new identity; old proof/archive remain intact. Output compatibility does not imply proof-byte compatibility.

T16/L16 andT512/L65: actual independent bucket construction,Commit/Inference/padding checks pass; no complete512 proof. Workspace325passed/0failed/52ignored;Debug all-feature test targets,Release default test targets,default production model and fmt all passed. Commands and exclusions in VALIDATION.md. The first stale cached T16 binary run is excluded; component-16-current used the newly built binary. Earlier obsolete fixed524288 assertion failed before proving,then was changed to derive the expected domain from the configured table. Both logs/source pins retained.

## Directory and evidence

Generic arithmetic and immutable PCS storage in Core; lookup/GELU Tensor adapters in their existing Graph OpNode directories; optional diagnostics in Engine; instance clip and identity binding in Models; all comparisons under research with explicit example/test features. No reverse dependency,new model entry or production research export. directory-tree.txt is updated at delivery. No engineering rule changed,so no Gist rewrite is required.

Replay bundle remains in the authorized internal evidence store: successful proof,publication and ID,public Q12 input/output,L60/T64,exact source/tree/binary,checkpoint/weights hashes,configuration env,independent verifier script,logs and SHA256 manifest. Public replay-hashes.json contains hashes and basenames only; no large proof/weights/data are added to Git. Old Floor/RNE/round-one archives remain independently identified.

Limits: no multi-layer or new parallelism; research security parameters unchanged; no claim of global statistical performance confidence or native-row optimization. Block I/O interval remains±210054178464 Q12; sample[-288922,436870] and static bound both fail the next LN1 signed16 contract,unchanged from4.2.14.
