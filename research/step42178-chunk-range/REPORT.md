# Step 4.2.17.8 — scoped Chunk Range comparison

This report accompanies Draft PR56. Production changes are limited to the
Softmax remainder/tail range implementation. Model integers, precision,
rounding, EXP, Mask and Padding rules are unchanged. Prior human binding Review
remains separate; routine tests do not close that Review.

Tested Model source: `435834be063e53a5af8577befc2125232e304124`,
tree `5affc450c32b94a0bffb83b3b654bb0861efaf0e`. Later report commits do not change
that executable source. Stage .7 baseline is `c1dca479` (tested source `d8575d42`).
The component executable was built on c1dca479 plus the then-uncommitted research
harness; SHA256 `be6850ef13cc3ab6903377619b6d65a0e26b3aeedcbe57867e3ceade0c5577bc`.
It is not falsely attributed to a clean production commit. The harness and
export hook are now preserved in the tested source above.

## Component experiment (actual measurements)

Fixed real L500/T512 Trace, two arrays of 2^22 elements, widths37 and25. Both
arrays were reconstructed from the existing range-bit observation, with every
bit checked. The existing Model forward output and observed identities/domains
matched the saved .7 reference. Raw arrays stay internal. CPU0–63, PCS64,
WHIR target90/PoW17, cap26, Release, other computation serial.

| Range implementation | Prepare s | Seal s | Relations s | Opening s | Prove s | Verify s | Bytes | HWM KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Existing bits |5.191628|16.045673|33.389618|30.741552|85.368496|.283922|723,360|11,772,388|
| 8-bit chunks |1.716485|5.934381|3.824665|11.609006|23.084549|.095600|389,113|7,293,616|
| 12-bit chunks |1.467138|3.920851|3.118226|8.038155|16.544383|.076250|325,455|5,975,240|
| 16-bit chunks |1.057409|4.004838|2.277427|7.779197|15.118883|.071561|278,567|5,649,464|

Times are one sample each, not a distribution. Prove includes preparation,
seal, relation and opening; static table commit is outside Prove (0/.000324/
.000614/.004075s). Nested GKR, Sumcheck and multiplicity timings are in CSV and
must not be added again. Components verify in-process; separate-process replay
is performed on the final Model, not claimed for these component objects.

| Implementation | Auxiliary logical polys | Native dynamic elements incl.2 common inputs | Dynamic physical elements | Dynamic C | Actual O incl.table | Table elements |
|---|---:|---:|---:|---:|---:|---:|
| Bits |62|268,435,456|268,435,456|4|4|0|
| Chunk8 |27|83,888,384|100,663,296|2|3|256|
| Chunk12 |21|67,137,536|67,141,632|2|3|4,096|
| Chunk16 |15|50,659,328|67,108,864|1|2|65,536|

Chunk auxiliaries include index/value columns (one common logical column),
endpoint flags and multiplicities, not merely the chunk count. Static identity
Table is additional and shared; setup work does not disappear. No inverse
columns are introduced. Exact native bytes, padding, group domains, PCS/GKR/
reconstruction costs and disjoint byte categories are in `results/`.
All four bounded synthetic endpoint runs and all four real component runs passed.

## Selected integration and unchanged endpoint requirements

16-bit had the lowest measured component Prover and bytes. The production
remainder retains the top five bit planes in its16+16+5 split; Endpoint consumes
bit4 of that chunk, the original remainder bit36. The existing flag/product,
full-remainder split and zero relation remain. Tail25 uses16+9 lookup chunks.
Consequently the bare component15.12s is not a production Softmax cost estimate.
See DESIGN.md for exact interval reconstruction and partial-top handling.

A single public identity table is registered by logical source per request and
shared by these ranges. Its opened value is also checked against the direct
public MLE; the PCS obligation is retained. This is request-level reuse, not a
new publication-level cache. Existing tagged LogUp GKR, affine and bit-slice
implementations are composed, not duplicated. All Witness registration still
uses the existing global Engine path. Model configuration, definition and DAG
bind the chunk strategy; the verifier does not accept a prover-selected strategy.

## Version and coverage boundaries

Model wire v36 carries the new range proof variant and v35 layout dictionary.
Old v34/v35 headers are rejected at the formal entry. They remain reproducible
with the pinned .7 source and internal archives; no full old-proof migration to
v36 is claimed. Historical saved-v34 codec test is preserved with its pinned
checkpoint requirement. The current production verifier is not relaxed.

Only the requested full T512 cap26/17 candidate received full acceptance.
This stage does not claim new cap30, T64 or other-security full-model runs, nor
promotion of chunk ranges to GELU/LayerNorm. Stage .7's two cap runs remain
independent evidence. WHIR target90 is a backend parameter, not an end-to-end
security claim.

## Final full Model acceptance (actual)

Both Model and separate-process saved-proof replay exited0.

| Metric | .7 Bit baseline | .8 selected chunks |
|---|---:|---:|
| Commit s | 1.561723783 | 1.60499834 |
| Inference s | 18.694222779 | 17.25196112 |
| Prove s | 223.656932301 | 155.019167515 |
| Verify s | 1.518116365 | 1.299627928 |
| Proof bytes | 2928180 | 2426445 |
| Normal HWM KiB | 26190928 | 18049448 |
| Whole-test HWM KiB incl.controls | 26190928 | 18049448 |
| Static logical polynomials | 32 | 32 |
| Dynamic logical polynomials | 626 | 583 |
| Static physical C/O | 1 | 1 |
| Dynamic physical C/O | 11 | 8 |
| Collected claims | 866 | 835 |
| Deduplicated physical requests | 866 | 831 |
| Immediate openings | 0 | 0 |
| Global seal rounds | 1 | 1 |
| PCS dynamic Commitment s | 39.395311773 | 27.757690858 |
| PCS Opening s | 77.046358871 | 55.088277579 |
| PoW s (inside Opening) | 0.458316677 | 0.389266573 |
| PoW calls | 223 | 166 |
| Bit Range proofs | 92 | 91 |
| Bit Range prove s (inclusive) | 84.248369586 | 50.962882696 |
| Merge count | 583 | 526 |
| Merge prove s (nested) | 18.783782072 | 10.995112741 |
| GKR fraction trees | 8 | 16 |
| GKR tree s (inclusive) | 0.517583348 | 1.785344175 |
| GKR layer Sumchecks | 142 | 294 |
| Registered-source copy bytes | 5407645696 | 3799654400 |

Prove saves 68.637765s (30.69%).
Proof shrinks 501,735B (17.13%).
Normal peak RSS falls 31.09%.
These are actual single-run comparisons under the same lease and settings, not
statistical confidence intervals. Whole-test CPU utilization is 760.18%
(sum of CPU time / wall time); it includes serial work and negative controls and
is not a claim that64cores are continuously busy. PCS configuration is64threads.

Static publication remains32logicalpolynomials/onephysicalroot. Dynamic native
slots fall675,955,712→474,956,800; physical slots679,477,248→478,150,656;
padding3,521,536→3,193,856. The selected range auxiliaries occupy59,047,936
slots, replacing260,046,848bit slots: net200,998,912 fewer slots. The selected group includes the public table,
four multiplicities, five chunk columns, four flags and five retained bit columns.

The global dynamic layouts are one2^23 and seven2^26roots; static layout remains
one2^24root. Exact members/domains/padding are in opening-layouts.csv and scope
classification in opening-scopes.csv. No late registration (`late_sources=[]`),
one seal, and zero immediate openings. Storage-copy counters are instrumentation
counts, not a claim that every allocator copy has been eliminated.

Softmax relation Prove41.627777→11.079839s; EXP path40.609554→10.083636s.
Global Witness preparation/commit53.722409→38.247009s; native PCS Commitment
is the smaller separately instrumented value in the table above. These timers
are inclusive and cannot be summed as independent savings.

The former remainder Bit Range21.624323s and tail-low Bit Range13.773781s are
replaced by: retained top-five-bit Range2.810604s, remainder GKR trees.659757s,
tail GKR trees.651659s, affine reconstruction.066834/.033672s. Those GKR timers
already include their layer Sumchecks, and exclude the global final PCS opening.
Other endpoint/Mask/EXP obligations remain; full scoped events are recorded in
protocol-scopes.csv. No claim that a bare component cost equals these full-model
relation timers is made.

### Exact non-overlapping bytes

| Category | .7 | .8 |
|---|---:|---:|
| PCS Batch |1,740,016|1,306,122|
| Opening Marker |3,464|3,340|
| Sumcheck |829,728|728,040|
| GKR |44,656|95,856|
| Range |61,878|56,760|
| Other |248,438|236,327|
| Total |2,928,180|2,426,445|

Byte categories sum exactly to actual proof.bin length. Nested category bytes
are excluded from their parents. Existing GKR's internal layer data follows its
existing audit classification; timer Sumcheck counts do not imply the same wire
category. Range count92→91 alone understates the removed62-plane workload.

### Correctness and validation scope

- Workspace:373passed,0failed,57existing explicitly ignored,118result targets.
  Release test-target compile and fmt passed. No regular test was made ignored.
- Four bounded component variants and four real-Trace component variants pass.
  Core exact chunks checks signed-offset interval endpoints, partial top chunks,
  retained top-bit path, roundtrip, bad input, wrong source/request and config.
  Existing wide relation and Graph adapter tests run both bit and16-bit paths
  with their original assertions retained.
- Full Model checks all393,216final Q12elements, including padding, and recorded
  LN1/QKV/Score/probability/Context/Residual/sharedQ12/LN2/FC/Projection/MLPQ12
  intermediates against the same frozen reference; GELU1,572,864elements match.
-41proof mutations,6rounding mismatches, chunk-strategy mismatch, PCS parameter
  and EXP clip/publication checks reject. These are functional negative controls,
  not a new cryptographic binding assessment.
- Separate process loads saved proof/publication and verifies without static
  recommitment; actual replay command/log and hashes remain in the archive.
-58fixture files rehashed against .7 pins. Public input/output copies, length500,
  bucket512, proof/publication/ID, env, executable hash, source/tree and checksum
  manifest are retained internally. No raw large arrays/weights/proofs uploaded.

DAG changed as intended for the bound range strategy:
`1b51195f5b2c2b936ed15ec37280263788bec31836bc73e4ee3572a8652430b8`.
Integer outputs did not change. This is not byte-compatible proof substitution.

## Evidence, directory check and delivery

Internal archive: `/data/zkie/zkie-step42178-evidence`; commands in README.md and
its archived acceptance.py/env.sh. `results/validation-summary.json` records
pass counts, hashes and exact category sum; `results/EVIDENCE.sha256` indexes
raw internal evidence. Component/source binary pin is separate from final
source SHA. Execution checkout was clean at acceptance; later changes are
report/analysis/aggregate-data only.

Local compilation iterations corrected initializer/field mismatches; original
integration-check logs1–5 are preserved. No final failing tests remain.
Core owns the generic range composition and endpoint bit adapter; Graph selects
its frozen range strategy; Models own instance config/identity and graph binding;
Engine runtime is unchanged (only a research example Cargo target was added).
Research exports, benchmarks, parsers and results are isolated. Standard modules
match physical paths, directory-tree/workspace docs updated. Existing v1.6 Gist revision652088e0 (SHA2569ecc3d17…65fc00)
was checked through the public API; no architectural norm changed, so it was not edited.

The measured Prover/size/memory benefit supports keeping this scoped16-bit
candidate. It is not generalized to other operators. The model needs a new v36
proof and identity. Old .7 proof replay remains at its pinned source. All previous
manual Review obligations remain open independently. PR56 stays Draft/unmerged.
