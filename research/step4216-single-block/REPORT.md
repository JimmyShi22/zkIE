# Step 4.2.16 — single-block optimization research

Both final real Model runs and independent saved-proof verifications passed.
Final Workspace and auxiliary acceptance status is recorded in TESTS.md.
The selected changes reduce Prove from 31.808104 to 27.710697 seconds at T64
and from 748.775904 to 715.421889 seconds at T512. The approximately 20-second
T64 exploration target was not reached. No precision, rounding, input, weight,
mask, padding rule, security parameter or numerical output changed.

## Baselines and tested source

PR #53 was normally merged at ea9558e11d0b7bf3b870b2815b575fd2342baa2e.
Its tree matches accepted 1b510514fbaeadaa2303d0e8005d86ee52453db3.
The research is on PR #55; the separate functional milestone is b75fb763.

The final executable source is
6ebdf27485f1a55ce35e1b0592a84881afe383ec,
tree 08f27268af2273dcd18e09154e81358727dafd5f.
Production changes were frozen at a869d0d; subsequent commits only strengthened
test reference comparisons and their diagnostics. Final report/CSV/manifest
changes do not modify the executable source or dependencies. No new complete
proof is required for those documentation-only additions.

The original L500 failure and functional range/domain repair are documented in
[BASELINE.md](BASELINE.md) and [RANGE-ADAPTATION.md](RANGE-ADAPTATION.md).
True Q/K samples exceeded signed28. The accepted adaptation explicitly configures
signed29 Q/K while preserving Q24/Q51 scale and the old inclusive Score interval
[-2^60,2^60] through actual range relations. The 64-term signed29 dot product
and relation differences remain below centered Goldilocks capacity; signed30 is
rejected. V remains signed28. The input is not filtered or clamped.

The principal before/after comparison below uses the same signed29 configuration
for both cases. Historical accepted T64 signed28 Prove was 28.924172 seconds;
it did not pay for the additional enforced Score envelope and is not presented
as a same-contract optimization baseline. The functional T512 proof and replay
completed before any performance research began.

## Same-condition full Model results

Real GPT-2 124M Block0; L60/T64 and L500/T512 independently initialized;
Q24 operands, Q51 Score, Q14 EXP / Q15 probability and the unchanged mixed
rounding configuration; Release, CPU0–15, PCS16 threads, other computation
serial; 32-bit research security / 10-bit PoW. Same machine, static fixtures and
frozen requests. These are single samples, not statistical confidence estimates.

| Metric | T64 before | T64 after | T512 before | T512 after |
|---|---:|---:|---:|---:|
|Commit s|1.155973|1.159071|1.263809|1.250449|
|Inference s|2.373012|2.365986|17.555221|17.371263|
|Prove s|31.808104|27.710697|748.775904|715.421889|
|Verify s|1.043246|0.884241|3.491563|3.302675|
|Proof bytes|13,784,101|10,850,222|41,275,816|36,659,095|
|Normal HWM KiB|1,130,220|1,055,880|12,936,088|12,760,348|
|HWM including controls KiB|2,318,340|2,251,464|12,936,088|12,760,348|
|Static Commitment|34|34|32|32|
|Dynamic Commitment|374|370|957|911|
|Opening|606|604|1187|1143|
|Range Proof|96|94|96|94|
|Claim Merge|378|330|961|871|

T64 saves 4.097407 seconds (12.88%); T512 saves 33.354016 seconds (4.45%).
Proof bytes decrease 21.28% and 11.19%, respectively. Normal-path memory decreases
74,340 KiB and 175,740 KiB. Whole-test memory includes mutation controls and is
reported separately. CPU utilization in raw process records includes compilation
and controls; it is not a dedicated Prove-only utilization measurement.

T512/T64 Prove grows from 23.54x before to 25.82x after. This larger ratio does not
mean a T512 regression: fixed/small-domain LN work improved more proportionally
at T64, while quadratic attention-query work remains at T512.

## Measured component results

| Prover scope, seconds | T64 before | T64 after | T512 before | T512 after |
|---|---:|---:|---:|---:|
|LN1|4.093586|2.094676|30.574367|14.336848|
|LN2 relation|4.419117|2.244803|33.409462|15.327718|
|Softmax inclusive|5.770923|5.839648|383.960041|383.135650|
|EXP within Softmax|5.612395|5.670891|381.145723|380.292622|
|Score tensor including output envelope|2.852106|2.814013|199.739121|200.828446|
|Q/K operand ranges|1.306821|1.314553|10.550849|10.668127|
|GELU|8.632118|8.663533|64.353501|64.758930|

EXP is included in Softmax; other parent scopes also include child work.
Do not add these rows or raw nested metrics as separate savings.
[Node timings](comparison-nodes.csv), [phase counters](comparison-counters.csv),
[scoped counters](comparison-scopes.csv), [actual PCS domains](comparison-domains.csv)
and [parsed raw results](results.json) preserve the measured detail.

The combined LN1/LN2 reduction is approximately 4.17 seconds at T64 and
34.32 seconds at T512. The full-model savings are slightly smaller because other
unchanged scopes vary between runs. Node records whose names end in count are counters; timing records are nanoseconds.
No isolated experiment is added again to the full-model saving. T512 EXP Lookup (~380.29 s), the explicit Score envelope
(~200 s within Score tensor) and GELU (~64.76 s) remain major costs.

## Direction 1 — authenticated static ranges

Core now derives mean sum/quotient bounds from the authenticated signed input
interval and fixed count. N=768 gives LN1 signed26 sum / signed16 quotient and
LN2 signed29 sum / signed19 quotient, replacing generic 44/24 metadata and proofs.
The Euclidean mean relation, remainder and all necessary ranges remain.

For even sqrt width b<=60, the retained authenticated root range and square
product imply 0<=S^2<2^b below centered-field capacity. Only the duplicate S^2
range argument is removed. Radicand, root, lower/upper slack and product
relations remain. Both LayerNorm instances use this general implementation.
The total Range count decreases by two.

The pinned-weight static audit yields conservative Q/K/V channel bounds above
their consumer ranges, even with a tighter LN output bound. Those range proofs
remain. Likewise signed29 operands do not imply the old Score envelope.
No observation-based range deletion is used. See RESEARCH.md and static_ranges.py.

## Direction 2 — decomposition reuse and lookup candidates

The research-only example compares the existing bit proof with 8/16-bit indexed
lookup compositions, including signed reconstruction and partial-top-chunk
constraints. The existing LogUp interface's legal-index precondition is retained.

For width32, Prove bit / chunk8 / chunk16 was:
T64 0.769782 / 1.086596 / 1.090683 seconds;
T512 5.989141 / 8.568150 / 7.511902 seconds.
Proof bytes were 95,915 / 804,907 / 565,999 and
608,160 / 1,463,624 / 1,184,576.
The signed29 partial-top-chunk checks also passed: T64 bit/chunk8/chunk16 Prove .701914/1.029297/1.017764 seconds, T512 5.568921/8.103007/7.029652 seconds. Full bytes and table timings are in chunk-comparison.csv. Table commitment is measured separately. All are component-only samples.
This conservative composition is slower and larger, so no new chunk lookup
range implementation is selected for production.

Existing authenticated GELU quotient-bit/sign reuse remains. A new fully fused
requantization/GELU or requantization/EXP proof was not implemented: the tested
lookup composition does not replace all index, sign, remainder and clipping
obligations. This is a limitation of the completed experiment, not a claim that
all fusion designs are ineffective. The Softmax original-delta nonpositive
constraint remains; a rounded quotient<=0 alone does not imply it.

DeepProve source was inspected at f79de4324971855517f98f1bad96be33ed87d058.
The exact reference paths and distinction between quantization chunk layout and
graph chunking are recorded in RESEARCH.md. No source was copied; no new protocol,
security setting or table semantics were imported.

## Direction 3 — native row domain

Both LN instances use the same Tensor OpNode. T64 mean/scale arithmetic runs
over 64 lanes rather than 16,384; T512 over 512 rather than 131,072.
Feature square reductions remain feature-domain relations; their row claims
and mean claims map to the original authenticated producers. A/B remain native
auxiliaries. No expanded row-statistic tensor is independently committed.

The tensor operator internally has three additional square-sum plans independent
of token count. Existing row-sum mapping, graph relations and scheduler are reused.
The raw PCS domain counters show the work moving from 14/17-variable feature
domains to 6/9-variable row domains. Range bit polynomials may have larger domains
than their source; those actual domains are recorded rather than called T×1.

T16 retains the previous feature-domain implementation because 16 lanes are below
the current PCS minimum of 32. Compute still materializes full square-sum prefix
tables. Neither limitation is hidden. No model-specific Engine dispatch was added.

## Numerical equality, identity and coverage

The final runs match 49,152 and 393,216 output integers, including padding, and
the frozen intermediate stage references. LN1/QKV/Score/probability/context were
added to the earlier post-LN2 checks. See REPLAY.md for the exact declared-domain
Score-padding comparison: unused old-oracle padding-key values are canonicalized,
not claimed raw-equal. All active Score entries, final probabilities and output
padding are checked.

Each final run passes 41 existing proof mutation controls, six rounding-binding
controls, request/length/output/padding/configuration checks and independent
process verification of the same saved proof. Component tests cover mean
endpoints, sqrt boundary/product binding and native-row claim routing.

The new row schedule and range relation identifiers change the frozen numerical
DAG and proof encoding: ModelDefinition v13, Block proof format v26. Old proofs
and their verifier remain archived; cross-version acceptance is not claimed.
Model identities, exact DAG hashes and saved publication/proof hashes are in the
result and artifact manifests.

Exact equality to each frozen integer oracle preserves its measured FP32 quality.
| Same frozen quality, before and after | L60/T64 | L500/T512 |
|---|---:|---:|
| MAE |.002575550859910436|.002689731355309656|
| RMSE |.004105570105177613|.004176395103576201|
| Max |.06108283996582031|.102569580078125|
| P99 |.01059386253356933|.010993020534515396|
| P99.9 |.04732104015350355|.0459337797164911|
| Signed mean |-.0000816834799883913|-.0001335384022647001|
These are sample errors, not enforced worst-case accuracy bounds. The native
capture and integer oracle were not regenerated to fit the optimized output.

## Directory, evidence and limitations

Core owns the generic mean-bound constructor; Graph owns sqrt and Tensor LN
relation/claim assembly; Models own shape/configuration and test-only stage
accessors; Engine is unchanged. Research examples require research-test-hooks.
No new production model, parallel strategy, remote branch or duplicated protocol
is added. Start/commit directory checks cover changed files and module boundaries;
the tracked inventory and workspace architecture are synchronized.

All large proof/input/reference/binary artifacts stay in the authorized evidence
store. REPLAY.md gives existing-entrypoint commands; the final relative hash
manifest ties logs, public requests, saved proofs and binaries to tested source.
Historical failures remain separate: the original signed28 T512 rejection,
the old T64-only replay commitment-count assertion, an intermediate test-brace
compile error, and the first enhanced Score-padding comparison failure. None is
reported as a successful final test or a cryptographic finding.

The report does not claim the unimplemented full lookup fusions, native T16 row
arithmetic, a 20-second T64 proof, or multi-layer compatibility. Q12 output sample
and authenticated producer interval still do not imply the next LN1 input
contract; this task does not clamp outputs or enter multi-layer execution.
