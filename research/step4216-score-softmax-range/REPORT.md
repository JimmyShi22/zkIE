# Step 4.2.16 — Score/Softmax range composition

## Outcome

The conservative joint rescale/clip implementation passed both real-model
acceptances. The tighter Score range is retained: signed29 Q/K alone imply
a 2^62 envelope, not the existing inclusive +/-2^60 model contract.
No precision, weights, inputs, rounding, masks or security configuration changed.

The EXP path now has four range checks instead of six, 142 rather than 229
decomposed bits per element for the production Q14/-12 configuration. It removes
the independently committed quotient and the redundant original numerator range,
while preserving explicit nonpositive Delta and nonnegative Index checks.

The stronger endpoint-marker/bit-reuse variant was not implemented or benchmarked.
This report does not claim that only remainder and clipping-tail checks remain.
The current indexed Lookup API delegates legal-index/padding constraints to its
caller; the delivered composition proves 0<=I<=K before relying on that API.

## Source and baseline

- Starting branch head: b61088202dd63fa849aacec50d7a8aa44a0e8449.
- Tested implementation: e63feec7515d01304871971f5939e5d332a92fa1.
- Tested tree: 4b423d8bfa9a8c6517ad63487f3a48e33f23037a.
- Following report commits change documentation/collection only. The recorded
  executable Rust/dependency diff against this checkpoint is empty.
- Performance baseline is the prior final **32/10** run, source
  6ebdf27485f1a55ce35e1b0592a84881afe383ec. It is not the 90/17 comparison.
- Real GPT-2 124M Block0, fixed checkpoint/weights and frozen L60/T64 and
  L500/T512 inputs; Release, CPU0–15, PCS16, other computation serial.
  These are configured research parameters, not a claim about whole-system
  cryptographic security.

## Complete Model measurements

| Metric | T64 before | T64 after | T512 before | T512 after |
|---|---:|---:|---:|---:|
| Commit s | 1.159071 | 1.162316 | 1.250449 | 1.260899 |
| Inference s | 2.365986 | 2.198607 | 17.371263 | 18.780128 |
| Prove s | 27.710697 | 25.475518 | 715.421889 | 568.672568 |
| Verify s | 0.884241 | 0.863712 | 3.302675 | 2.950755 |
| Proof bytes | 10,850,222 | 10,462,487 | 36,659,095 | 32,777,432 |
| Static commitments | 34 | 34 | 32 | 32 |
| Prove commitments | 370 | 360 | 911 | 823 |
| Prove openings | 604 | 591 | 1143 | 1052 |
| Range proofs | 94 | 92 | 94 | 92 |
| Claim Merge | 330 | 321 | 871 | 784 |
| Normal peak KiB | 1,055,880 | 1,041,864 | 12,760,348 | 12,908,572 |
| Including controls peak KiB | 2,251,464 | 2,236,996 | 12,760,348 | 12,908,572 |
| Softmax Prove s | 5.839648 | 3.809721 | 383.135650 | 239.662998 |
| EXP path Prove s | 5.670891 | 3.652426 | 380.292622 | 236.852050 |
| EXP path Range total s | 5.148567 | 3.181103 | 367.286658 | 225.809499 |
| Score Prove s (retained) | 6.685167 | 6.646551 | 226.412222 | 224.134335 |

T64: Prove saved 2.235179 s (8.07%); proof bytes fell 3.57%.

T512: Prove saved 146.749320 s (20.51%); proof bytes fell 10.59%.

These are one full measurement per configuration, not a statistical
distribution. T512 Inference and peak memory increased slightly in this run;
no inference or memory optimization is claimed. The substantial Prove saving is
consistent with the isolated comparison and measured EXP range reduction.
PCS/Range/Sumcheck times are nested; do not add them to the enclosing operator
time. Full operator, scope and protocol counters are in operators.csv,
scopes.csv and protocols.csv, including individual Sumcheck categories.

The new four range checks share one timing scope, so their **actual aggregate**
is reported above. Separate in-model times for D, I, T and R were not recorded;
no timings have been allocated to them by bit count or estimated as measurements.

The retained explicit Score output contract itself has these measured Range costs:

| Case | Range calls | Seconds |
|---|---:|---:|
| T64_before | 2 | 2.810623 |
| T64_after | 2 | 2.773310 |
| T512_before | 2 | 200.574565 |
| T512_after | 2 | 198.563808 |

## Local comparison

Three alternating old/new runs on identical 2^16-lane component inputs, 32/10,
PCS16, verified every proof. This includes local witness commitment time and
local roots in serialized bytes; it is not the full Model.

| Component | Mean Prove s | Mean Verify s | Proof+roots bytes |
|---|---:|---:|---:|
| Old | 5.190425 | 0.065967 | 1,112,723 |
| Joint | 3.211081 | 0.042808 | 726,076 |

Local C/O counts are 29/38 -> 19/25, Range 6 -> 4, Merge 24 -> 15.
See components.json for all repeats, times and counters.

## Mathematical obligations retained

RELATIONS.md and bounds.py/bounds.json give exact integer premises and interval
checks for T16/T64/T512 and EXP Q10/Q12/Q14. The actual equation is
D+h=a(I-K-T)+R with nonnegative I/T, complementarity and Euclidean remainder.
All candidate equation residuals are checked strictly inside (-p,p), and the
nonnegative product is below p before interpreting field equality as integers.
Authenticated Score/C bounds imply the removed original numerator/quotient
intervals; the dependency is one-way and does not rely on observed extrema.

Score's explicit +/-2^60 check remains. Changing it to +/-2^62 would enlarge the
current contract, not just remove a redundant proof. If C were correspondingly
expanded, the simple conservative difference bound 2^63+2^55 would exceed the
centered Goldilocks interval; that is not a supported drop-in replacement.

For the retained joint relation, D<=0 implies q<=0 and then I<=K. Thus the
Lookup cannot select padded rows. The lower-tail zero table entry and table
contents are unchanged. The grid-zero endpoint is I=K, distinct from the
lower-tail I=0; no unimplemented endpoint marker is assumed.

## Actual acceptance and coverage

- Workspace ordinary tests actually executed in Release/all-features:
  **106 harnesses, 333 passed, 0 failed, 53 explicitly ignored**. Ignored
  historical long/fixture tests were not relabeled or automatically run.
- Core signed/grid endpoints, rounding, integer capacity and wrong
  input/index/tail/remainder/configuration tests passed.
- Graph lookup tests cover EXP input Q10/Q12/Q14 with Q15 generated component
  tables, clipping/rounding boundaries, valid table prefix and wrong binding.
  These are component fixtures; full real Model tests use the fixed Q14 table.
- Both formal Gpt2Block entry-point runs complete Commit/Inference/Prove/Verify,
  41 proof mutation controls, six rounding-binding controls, two PCS parameter
  binding controls, request/input/output/length/padding checks.
- Each saved proof passed a separate verifier process. T64 compares 49,152
  final integers; T512 compares 393,216. All 11 archived intermediate stages
  and the GELU reference agree. Raw Score padding entries use the baseline
  test's existing canonicalization of excluded positions; active scores are
  exact and final padded outputs are strictly zero.
- Separate T16 and T512 basic Commit/Inference/shape checks passed (the latter
  basic case is L65). The two complete proofs above are L60 and L500.
  No complete T16 proof was run.
- Release test-target compilation and fmt passed. Workspace was not rerun in
  Debug. No additional FP32 inference capture was performed: exact integer
  equality preserves the baseline errors against its frozen FP32 reference.
- Original failed test-authoring attempts and corrections are retained and
  described in DEVELOPMENT-NOTES.md; final acceptance has no failing target.

## Binding and compatibility

Model definition domain v14, complete proof format v27, causal Softmax relation
v7 and its internal scope v5 bind this composition. Old v26 proofs are explicitly
rejected by the new verifier; the old archive and verifier remain available.
Numerical compatibility is exact, proof byte/identity compatibility is not.

T64 DAG before: 10a6be6ee729421619c27ccac8977e01efa2b52a73ace29334dc5e64146872e5

T64 DAG after: 5e3f1287340438dad071b11e440285f25eb0d12f54a4c163fb1bb322ab675cfe

T512 DAG before: a8963cf4adbaa58234316c4844a720103117b89c061a0fe9f9bf31d8ecc1e881

T512 DAG after: 0c70c9525529dfa54ce71f21b2b4915b80fca3ea9f799709e8b3fb0e75bd6666

## Directory audit and reproduction

Generic composition is Core protocols/division/clipped_rescale.rs; the existing
causal Softmax Graph adapter owns source/table/Claim binding. Models only change
relation/model/proof version bindings. Engine is unchanged. Research helpers
are isolated examples/tests, not production exports. Standard Rust modules,
one-way dependencies and existing model entry points are preserved.
workspace.md and directory-tree.txt are updated; existing implementation was
checked before adding the composition. The existing architecture revision
d5165b23e8c43ed18996c477cdc1eb9cf317fb19 was checked read-only; no design/plan
document was changed externally.

REPLAY.md documents exact entry points. artifact-hashes.json identifies raw
logs, saved proofs, public I/O, publications, requests, fixture pins, verifier
binary and source bundle. Large evidence remains internal. The original
baseline inputs, weights, proofs and reports are untouched.

Remaining work, not included in the claimed saving: authenticated tighter
Score inference; a separately justified endpoint/bit-based replacement for
the retained Delta/Index checks; individual timing scopes for those four
range checks. No multilayer work or other optimization was performed.
