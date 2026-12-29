# Step4.2.19.2 — Full-model numeric rotation research

Research only. No production math, default, proof, identity, format or graph was
changed. The .19.1 structural refactor and its proof regression are a separate
submission. This study is not a security review or a new full-model proof.

## Frozen hidden-state census

All108 saved arrays from .18 were reused: nine real inputs, twelve block outputs,
lengths13,16,60,64,500(two cases),512,997,1024. Exact checkpoint, input and raw
hidden hashes are preserved. A native768 orthogonal `Q3⊗H256` transform and
nearest-even Q12 encoding were applied offline, without padding/truncation.

| Block output | Original max absolute Q12 integer | Rotated max | Original signed bits | Rotated signed bits |
|---|---:|---:|---:|---:|
| 0 |448260|52932|20|17|
| 1 |2516263|135144|23|19|
| 2 |10127079|616717|25|21|
| 3 |10811163|657372|25|21|
| 4 |11398981|689090|25|21|
| 5 |11789724|707739|25|21|
| 6 |12028365|719096|25|21|
| 7 |12169341|726831|25|21|
| 8 |12251090|732501|25|21|
| 9 |12292975|734331|25|21|
| 10 |12297073|737020|25|21|
| 11 |1595201|384464|22|20|

The largest original coordinate is numbers-1024, layer10, active token0/channel447:
12,297,073. In that row channel138 is3,176,179 and channel378 is−124,810.
Per-case/layer channel values and quantiles are in internal frozen evidence and
aggregate `results/frozen-layers.csv`; raw hidden states are not published.
All observed rotated states fit signed21, hence also23/24. This is an empirical
storage result, not a static range guarantee. A generic interval can expand by
`16√3` under this rotation; the smaller production contract is **not established**.

The float64 inverse maximum error before quantization was3.7253e−9 integer units;
maximum relative norm error3.262e−16. After Q12 basis encoding, inverse coordinate
error reached1.796605 Q12 units. Orthogonality does not make integer rounding
lossless. Construction, mean direction and capacity distinctions are detailed in
[ANALYSIS.md](ANALYSIS.md).

## Complete twelve-layer control

The observed frozen benefit triggered a complete numeric follow-up. Its scope is
explicit: existing .18 block arithmetic, rotated static attention/MLP residual
producer parameters, rotated residual storage, and an **explicit inverse plus
Q12 re-encoding before Scheme A LN**. This is not an RMSNorm implementation or a
claim that a static weight-only rewrite preserves old integer outputs. The same
source quantized WTE is used, but the rotated embedding and original head are
different physical encodings. All nine .18 cases and their saved FP32 logits are
used; the native FP32 replay must match the archived reference exactly.

All **nine cases / 108 full Block executions completed**; native FP32 replay
matched the saved .18 logits exactly in every case. No proof was generated.

| Case | Original integer MAE | Rotated control MAE | Rotated Max | P99 | P99.9 | Top1 |
|---|---:|---:|---:|---:|---:|---|
| code-16 | 0.286054 | 0.394151 | 0.472363 | 0.439218 | 0.455256 | same |
| code-512 | 0.791177 | 0.708225 | 0.873790 | 0.779492 | 0.825551 | same |
| multilingual-60 | 0.014768 | 0.014017 | 0.068239 | 0.045349 | 0.057870 | same |
| multilingual-997 | 0.272237 | 0.172816 | 0.303245 | 0.239456 | 0.260851 | same |
| numbers-1024 | 0.835249 | 0.861147 | 0.973307 | 0.924534 | 0.944210 | same |
| numbers-64 | 0.148414 | 0.273839 | 0.394991 | 0.344886 | 0.366100 | same |
| prior-random-500 | 0.648899 | 0.650230 | 0.734165 | 0.692922 | 0.707611 | same |
| prose-13 | 0.324682 | 0.298797 | 0.357671 | 0.332575 | 0.343658 | same |
| prose-500 | 0.057065 | 0.635952 | 0.771498 | 0.712209 | 0.736326 | same |

Last-token Top1 is **9/9** versus both original integer and native FP32; mean
Top5/10/50 overlaps with FP32 are97.78%/96.67%/100%. These nine samples do not
establish population accuracy. Full RMSE, signed mean and direct old-integer
differences are in [full-cases](results/full-cases.csv), and every layer’s hidden
error is in [full-layers](results/full-layers.csv).

**Do not adopt this control as the default.** Although all observed rotated
hidden outputs still fit signed21, error changes are mixed: prose-500 MAE rises
from0.057065 to0.635952; numbers-64 rises from0.148414 to0.273839. The direct
rotated-versus-original logits MAE for prose-500 is0.579736. Preserving Top1 does
not make this error regression negligible or establish integer equivalence.

Actual intermediate observations ([full-stage-maxima](results/full-stage-maxima.csv)):
rotated skip/input/shared/output all fit signed21; inverse LN1/LN2 inputs still
need signed25. Attention projection and Residual Q51 observed signed60, but
Q/K/V still need29/31/29 bits. Thus the full numeric control does not solve the
full-model QKV or LayerNorm contract problem. No observed intermediate exceeded
int64 or Goldilocks centered capacity; this is a sample check, not a static
proof-domain guarantee. Input lengths997/1024 are offline active-row inference
with implicit zero padding, not production T1024 construction or verification.

The experiment uses static parameter re-encoding and25 runtime inverse basis
transforms (two per Block plus final LN). Their arithmetic/rounding is additional
work; no proof or production performance saving is claimed. Timings in raw
case summaries were collected alongside the authorized build and are not
controlled inference-performance benchmarks.

## Residual1 ordering

The existing actual Block0 saved L500 arrays contain384,000 active elements.
Rescaling the Q51 sum and rescaling projection first then adding the Q12 skip
produce **zero differences**, and both match the archived shared Q12 tensor.
The projection was recovered exactly from the saved residual and saved input;
no new inference/proof was needed. Synthetic signed/tie/endpoint tests cover
shifts1,14,39 with unbounded integer arithmetic.

The identity follows from integer translation of floor, including negative ties.
It is conditional on correct unbounded integer representation or sufficient
host/field capacity at every stage. It does not approve a production graph or
range change. The formal derivation and capacity caveat are in ANALYSIS.md.

## Source references, tests and limits

Pinned public sources and hashes: [REFERENCES.md](REFERENCES.md),
[reference-pins.json](reference-pins.json). DeepProve's source performs a whole
centering/affine/parameter rewrite; it is not equivalent to replacing one LN call
by RMSNorm. Its final head weight is not the original raw embedding table after
fusion. No source copied, translated, vendored or linked as dependency.

Eight numerical unit tests cover native orthogonality/inverse, norm, failure of
ordinary rotated LN equivalence, correct generalized centering and affine fusion,
tied-head real identity, signed half-offset translation, precision conversion,
and nonzero basis-encoding roundtrip loss. Initial dense-matrix orthogonality
comparison used an overly tight2e−15 float tolerance and observed4.22e−15;
the retained failure log and corrected dimension-scaled floating error bound
are explicit. No model arithmetic constraint was relaxed.

No new proof, production multilayer graph, transformed RMSNorm protocol, or
formal reduced-range contract was implemented. Runtime inverse transforms mean
this control still presents wide original-basis values to LN; it does not solve
all .18 capacity issues. A production mean-direction/affine-fusion strategy,
integer rounding semantics, static bounds and tied storage representation need
Jimmy's decision and a separate stage. Existing defaults remain unchanged.


## Evidence and source accounting

Internal evidence root: `/data/zkie/zkie-step4219-evidence/numeric`.
`full.log`/`full.exit` record successful nine-case completion; `unit-final.log`
records8/8 tests; `frozen.log`, `residual-check.json`, per-case summaries and
raw hidden/logit arrays remain internal. Published
[evidence-manifest](results/evidence-manifest.json) covers153 files /281,304,341B
without raw data. The aggregation stdout log is excluded because it was being
written during its own manifest generation; this avoids a self-changing hash.
Only aggregate CSV/JSON and reproducible research scripts are committed.

[Full source pins](results/full-provenance.json) identify the exact executed
`full_model.py`, `.18 census.py`, `common/numeric.py` and rotation file bytes.
The final rotation file changes only the comment “Rows” to “Columns” for Q3;
executed source remains archived under `source/rotation.py` with its original
hash. The numerical code is byte-identical. Final export logic excludes its
own active aggregation log; this is evidence bookkeeping, not a rerun or change
to any numerical result. Final source hashes are in
[validation](results/validation.json). The .2 commit SHA is the separate final
research submission; it must not be confused with the .1 proof execution SHA.

Recommended next decision: retain existing production defaults; decide whether
to pursue an explicitly specified generalized-centered/RMS residual basis and
its integer rounding/static-capacity/tied-weight representation. Frozen range
reduction is promising, but the tested inverse-LN control has material accuracy
regressions. Separately, residual rescale-before-add has an exact arithmetic
identity under stated capacity conditions and could be considered in a future
production change; it was not implemented here.
