# Steps 4.2.17.9 / 4.2.17.10 — configured Chunk Range rollout

Draft PR56; no merge. Stage .9 was independently pushed as source
`c17fb2fc5003ede951937fc5e65908fbbcb23be7`, report `313c9190` before starting .10.
Its component report remains under `research/step42179-gelu-chunks/REPORT.md`.
This final combined acceptance ran clean source
`b0ea8b432d14ac52ac4a6caf9abbaea72d515bb8`, tree
`84ab01391125800dc3c2d7e6520475017ad0a379`. Subsequent report commits do not
change executable Rust/Cargo source. Prior human binding Review stays pending;
these are functional and performance tests, not a security audit.

## Outcome

The actual Gpt2Block entry completed C/I/P/V and separate-process saved-proof
replay. Prove is **68.065187s**, saving **86.953981s / 56.09%** against .8's
155.019168s, below the exploratory100s target. Verify regresses **20.23%**,
1.299628→1.562556s. We retain this measured Prover/memory benefit and explicitly
report the verifier tradeoff; no claim that every metric improves.

Same real GPT-2 124M Block0,500active/T512, original pinned inputs/weights,
WHIR backend target90/PoW17, cap26, CPU0–63/PCS64, others serial, Release.
All58 original fixture pins were rechecked. Backend target90 is not a claim of
whole-system security. No precision/rounding/Mask/Padding or interval change.

| Metric | .8 baseline | .9+.10 final |
|---|---:|---:|
| Commit s |1.604998340|1.560143217|
| Inference s |17.251961120|17.720200843|
| Prove s |155.019167515|68.065186949|
| Verify s |1.299627928|1.562556439|
| Proof bytes |2,426,445|2,184,058|
| Normal peak RSS KiB |18,049,448|9,655,156|
| Whole-test peak incl.controls KiB |18,049,448|9,655,156|
| Dynamic native field slots |474,956,800|217,596,928|
| Dynamic physical slots |478,150,656|218,103,808|
| Dynamic padding slots |3,193,856|506,880|
| Dynamic logical polynomials |583|515|
| Static logical polynomials |32|32|
| Static physical C/O |1/1|1/1|
| Dynamic physical C/O |8/8|4/4|
| Total actual Opening groups |9|5|
| Collected claims |835|1,025|
| Deduplicated physical requests |831|936|
| Dynamic seal rounds |1|1|
| Late registration / immediate Opening |0/0|0/0|
| Dynamic PCS Commitment s |27.757690858|12.347341551|
| PCS Opening s |55.088277579|26.343090737|
| PoW calls / s (inside Opening) |166/.389267|95/.194072|
| Bit Range count / s |91/50.962883|44/9.018715|
| Merge count / s |526/10.995113|200/2.543784|
| GKR fraction trees / s |16/1.785344|186/4.289854|
| GKR layer Sumchecks |294|3,155|
| Product Sumchecks |988|336|

Dynamic native slots drop257,359,872 (54.19%); this is actual manifest accounting,
not a projection from local components. Static layout remains one2^24 root.
Dynamic layouts are one2^24 plus three2^26 roots. Exact shape/padding/request
lists are in `results/opening-layouts.csv`; static/dynamic opening times are
separated in `opening-scopes.csv`. The new root count is a real reduction, not
renamed logical requests. More chunk lookups increase GKR work, logical claims
and metadata, explaining a tradeoff rather than making them disappear.
Normal RSS is9.208GiB. Whole-test CPU651.12% includes serial inference, controls
and test launch/build overhead; it is not64cores continuously busy. Timings are
single samples, not confidence intervals. Nested Range/GKR/Sumcheck/Merge/PoW
measurements must not be added to parent/Opening/Prove costs again.

## Implementation and decisions

See DESIGN.md for the unchanged exact interval and reconstruction contract.
Core composes existing Chunk Range/LogUp GKR and virtual affine reconstruction;
Graph consumes returned evaluation claims through existing producer/Merge
paths. Q/K/V do not gain original-input commitments. Rescale virtual quotients
remain virtual and keep their existing remainder/affine obligations. Existing
forward registration, one dynamic seal, layout dictionary and PoW pool remain.
Models freeze strategy independently from integer precision/rounding.

| Site | Final representation | Reason / retained requirements |
|---|---|---|
| GELU quotient |low16 chunk +high16 bits|existing sign-bit projection reuses authenticated high bits|
| GELU remainder/index/tail |16-bit chunks, exact partial top|same tables, signed offsets, cutoff and symmetry|
| Q/K signed29, V signed28 |virtual16-bit chunks|returned range claims merge upstream; exact bounds unchanged|
| Shared Q51→Q12 |chunk quotient +remainder|same nearest offset and39-bit remainder; no new output C|
| Final Q26→Q12 |chunk quotient +remainder|same14-bit shift/rounding and residual branch|
| LN1/LN2 large normalization/affine conversions |configured chunks|same floor, quotient/remainder bounds and producer relations|
| Native-row mean/sqrt/division/A/B |Bits|small-domain setup cost favors existing Bit implementation|
| Softmax .8 remainder/tail-low |existing mixed/chunk|endpoint top bits retained; no duplicate decomposition|
| Small row bounds/two-bit tail-high/gap |Bits|small widths/bit consumers do not justify indiscriminate replacement|

One identified public65536-entry identity table is reused request-wide,
including across operators. Its public evaluation and PCS checks remain. We did
not change static publication semantics merely to cache this table: setup is
already shared and measured within dynamic preparation. No new Node interface,
model-specific Core protocol, DAG scheduling or operator parallelism.

### Component evidence

`.9` actual three-chunk Graph GELU:62.400625→18.691826s Prove,
177,831,936→57,966,592 native slots,186→106 dynamic logical polys,
885,928→533,754bytes,7,982,280→3,659,312KiB. Its measured reduction is not added
arithmetically to final global-group savings.

`.10` generic virtual range components use saved real T512 columns and the
same90/17/cap26/PCS64 environment. Registration,seal,relations,Opening are included.
They verify the returned evaluation against the actual input MLE.

| Input / domain / width | Bit Prove s | Chunk Prove s | Bit→Chunk native slots |
|---|---:|---:|---:|
| Q /2^19/signed29|4.944743|.799554|15,204,352→2,293,760|
| V /2^19/signed28|4.966582|.810971|14,680,064→2,293,760|
| Shared remainder /2^17/39|2.030278|.263491|5,111,808→1,048,576|
| Output remainder /2^19/14|2.326308|.407440|7,340,032→1,179,648|
| LN2 output chunk /2^17/signed19|.981941|.237003|2,490,368→720,896|
|512-element row-domain diagnostic/19|.015257|.091781|9,728→198,656|

The last row is a sampled512-value domain diagnostic, not a claim of timing the
actual LN mean/sqrt protocol. Thus native-row paths stay Bits. Remainder
components use the generic virtual interface for comparison, while the actual
Rescale still commits its necessary remainder; full Model timings below are
the acceptance evidence for that production composition. K shares the signed29
representation and is covered by the full Model, not a separately claimed K
component benchmark. Full component timing/bytes/RSS are in components.csv.
These components ran during development on313c9190 plus working changes now
preserved by b0ea8b43; they were not separately frozen clean-commit Model runs.
Do not misattribute their results to a clean final executable.

## Operator comparison (relation timers, excluding global PCS unless named)

| Timer | .8 seconds | Final seconds |
|---|---:|---:|
| LN1 through QKV |5.941004|1.534385|
| QKV direct Linear |.036946|.036062|
| Q/K tensor ranges |4.273747|.350905|
| Attention Score MatMul |.003992|.004292|
| Softmax inclusive |11.079839|11.577786|
| Attention×V inclusive |2.174670|.334930|
| Attention output Projection |.685606|.721020|
| Shared Q51→Q12 ranges |3.262627|.509055|
| LN2 relations |6.114801|1.766279|
| MLP c_fc |.041657|.040975|
| GELU inclusive |23.473585|6.008396|
| MLP c_proj |.050087|.052935|
| Final Q26→Q12 preparation/ranges |3.917037|.392794|
| Residual2 linear reduction |.010801|.014634|
| Global PCS batch Prove |55.400593|26.632979|

Unchanged Softmax/Projection timers show small increases in this single run;
no optimization of their unrelated relations is claimed. `node-comparison.csv`
and full `node-timings.csv` include preparation/verification; protocol-scopes.csv
contains every instrumented scope. The remaining dominant costs include global
PCS Opening26.34s, Commitment12.35s and Softmax11.58s (inclusive relations).
No additional optimization is included in this delivery.

## Exact proof-byte partition

| Category | .8 | Final |
|---|---:|---:|
| PCS Batch |1,306,122|737,194|
| Opening Marker |3,340|2,036|
| Sumcheck |728,040|110,696|
| GKR |95,856|540,536|
| Range |56,760|26,644|
| Other |236,327|766,952|
| Total |2,426,445|2,184,058|

Disjoint audit categories sum exactly to saved proof.bin length. The historic
`opening_receipt` field name in the audit is marker bytes, not old full receipts.
GKR and Other increase; no claim that chunk auxiliary metadata vanishes.
Existing classification excludes child categories from parents. Proof reduction
242,387bytes (9.99%) is much smaller than native-Witness reduction.

## Acceptance, compatibility and remaining limits

- Final-source Workspace:374passed,0failed,57pre-existing explicit ignores,
  118result targets. No ordinary test was made ignored. Default Release test
  targets compile; fmt passes. New chunk virtual endpoints/configuration checks,
  committed/virtual mode rejection and expanded shift1/12/14/39 signed half-tie
  tests run through the ordinary test suite, preserving original assertions.
- Full real Model and separate saved-proof process both exit0. All393,216 Q12
  outputs match the frozen .8 reference including Padding. GELU1,572,864 values
  and all recorded LN1/QKV/Score/P/Context/Residual/sharedQ12/LN2/c_fc/c_proj/
  final-rescale intermediates match elementwise. Original inputs/tables/weights
  are pinned, not regenerated for this comparison.
-41existing proof mutations,6rounding mismatches, parameter/clip/shape/request
  controls, Softmax strategy mismatch and5new GELU/operand/output/LN1/LN2 strategy
  mismatches reject. Existing Claim closure,Mask,Padding checks remain.
- Formal model wire v38, Graph canonical13/archive14 isolate changed range
  variants; tests reject prior/wrong versions at the formal entry. No current
  old-proof decoder migration is claimed. .7/.8 and stage.9 evidence/readers are
  preserved; this run does not regenerate their proofs or claim byte identity.
- Only the requested L500/T51290/17cap26 full case is newly accepted. Workspace
  contains existing shape/configuration checks, but this stage does not claim
  fresh full T16/T64/cap30/other-security benchmarks.
- Local compile errors were missing strategy fields in old test/example
  constructors and a private wire-module reference; fixed without dropping
  assertions. compile2–7 logs are retained, compile8 passed. A transfer bundle
  exposed HEAD rather than a branch ref: the accidental old-source regression
  launch was stopped after19.76s (exit-15), retained as workspace-final.log,
  and excluded. Final workspace-final-source.log ran clean b0ea8b43 and passed.
- The final result is one benchmark sample. Functional testing does not resolve
  the independent human binding Review. No new security-level conclusion.

## Evidence and reproduction

Internal archive `/data/zkie/zkie-step421710-evidence`, previous .7/.8/.9 archives
untouched. It retains raw component logs, source/tree,commands/configuration,
fixture pins, proof/publication/public I/O,length500/bucket512, executable pin,
58-file pin validation, checksums and replay instructions. Raw tensors/weights
and binaries are not checked into Git; aggregate CSVs and hashes are public.
Saved proof SHA256:
`42c7d3e7ec4d74c2420541287f544c7b5fefb55043545dff4894861e6d149bb3`.

After a manager lease, source the archive's final512-cap26-90-17/env.sh and use:

```sh
cargo test --workspace --all-features --release --locked --offline -- --test-threads=1
cargo test --workspace --release --no-run --locked --offline
cargo fmt --all -- --check
# All runtime commands are taskset -c 0-63; env fixes PCS64/90/17/cap26.
cargo test --release --locked --offline -p zkie-gpt2-124m-block --all-features --test causal_softmax_model real_60_independent_bucket_model -- --exact --ignored --nocapture
cargo test --release --locked --offline -p zkie-gpt2-124m-block --all-features --test causal_softmax_model independent_bucket_saved_proof_verifier -- --exact --ignored --nocapture
```

Despite the historical test name, ZKIE_BLOCK_LENGTH=500 selects T512. For replay
without rebuild, internal REPLAY.md uses the saved test executable and same
pinned public statement. `research/step42177-layout/analyze.py` parses model
logs; this directory's analyze_components.py and analyze_results.py generate
aggregate comparisons without running any prover.

Architecture checked against v1.6 Gist revision
`652088e0d25cb87623e2688a5bf69d307acbcc7f`, workspace/development guide and physical
module inventory before work and submission. Generic code is Core, adapters
Graph, frozen choices Models; research examples stay feature-gated. No new
architecture norm/Gist edit, no duplicate protocol, no Engine scheduling change.
