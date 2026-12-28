# Step 4.2.17.2 — LogUp GKR and global PCS collection

Base `e671ce95ce75f1036677f674417c5ec413c0e19f`; tested executable commit `c03a185a28977e0286a2b063f3543db6723be1ae`, tree `306efe862b34deed528ff19b1e60da301331b903`. Later report-only commits must preserve this executable tree. PR #56 remains unmerged for human Review; the earlier Natural Score Review item is independent and remains pending.

The four final real Gpt2Block cases and their separate saved-proof replays passed. Model arithmetic, precision, rounding, masks, padding, input/weights and WHIR target parameters are unchanged. This is a candidate implementation with measured performance and memory tradeoffs, not a whole-system security certification or approval to merge.

## Implementation and identity

Core provides a native-domain fraction-sum tree, terminal bindings and existing WHIR integration. Graph captures challenge-independent relation columns and assigns sources. Engine registers canonical logical PolynomialIDs, seals cross-source groups and authenticates final evaluation receipts. Models compose existing components; Node interfaces and serial operator scheduling are unchanged. See [DESIGN.md](DESIGN.md) and [GLOBAL-COLLECTION.md](GLOBAL-COLLECTION.md).

Four heterogeneous/tagged LogUps now reduce two virtual fraction trees each to original query/table/multiplicity roots. The eight inverse logical polynomials and their post-challenge commitments are absent. Multiplicities are registered before compression/shift challenges. Both root denominators are required nonzero; numerator and denominator recurrences and all leaf bindings remain. Original valid-prefix/endpoint/padding and caller range/claim obligations remain. No intermediate GKR layer has a PCS commitment.

Static publication and request-local registries are separate. Static parameters are globally grouped once per selected publication and reused. The saved forward trace supplies dynamic columns, ranges and multiplicities before reverse claim reduction. Logical source ownership is carried by registry ProverData handles, never inferred from equal root bytes. Same-source conflicts reject; distinct sources remain distinct even with identical zero values. The frozen catalogue digest is cached without changing its encoding or transcript bytes; new seals invalidate it.

Proof wire is v32, model-definition v19 and the DAG salt is `zkie-pcs-engine-logup-gkr-v4`. Old inverse proofs need the archived verifier. Public publication envelope remains v10, but authenticated roots/model/DAG identities change. Configuration-negative checks reject mismatched targets, grouping, weights and precision. Final per-case DAG/identity pins are in the CSV and internal publication files.

## Four real Model cases

Same authorized machine, Release, CPU0–63, one PCS64 pool, other work serial. L60/T64 and L500/T512 use independent model construction and the exact prior fixtures. Caps: 32/10 uses20; 90/17 uses23 atT64 and24 atT512. Every result is a single sample; small changes are not statistically established improvements. Backend targets 32/10 and90/17 do not establish whole-system security.

| Case | Commit s | Inference s | Prove s | Verify s | Proof B | normal HWM KiB | whole HWM KiB |
|---|---|---|---|---|---|---|---|
| final64-32-10 | 1.094125 | 2.230243 | 15.016955 | 0.667131 | 3696680 | 2394804 | 3296372 |
| final512-32-10 | 1.181169 | 17.314977 | 182.579937 | 2.126650 | 14891555 | 26356628 | 26356628 |
| final64-90-17 | 1.204628 | 2.341647 | 24.448952 | 2.427982 | 5047543 | 2585796 | 2877780 |
| final512-90-17 | 1.562790 | 17.389525 | 256.249985 | 6.034630 | 8547272 | 26223804 | 26223804 |

Verify excludes separately measured verifier initialization. The loader itself does not recommit; the approved verifier reconstructs/authenticates the static publication once and reuses it. Whole-test CPU/RSS includes reference checks and negative controls; normal HWM is sampled before controls.

| Case | vs42171 Prove % | vs42171 Verify % | vs42171 proof % | vs42171 normal RSS % | verifier init s |
|---|---|---|---|---|---|
| final64-32-10 | 0.002607 | 9.593628 | -33.259118 | -2.351742 | 1.284819 |
| final512-32-10 | 11.428158 | 3.238731 | -11.030328 | 28.648365 | 1.338072 |
| final64-90-17 | -80.335101 | 167.382557 | -59.535684 | -0.215176 | 1.370470 |
| final512-90-17 | -24.407113 | 86.499312 | -61.738442 | 11.687001 | 1.753956 |

The complete PR55/4.2.17/4.2.17.1/current comparison is in `version-comparison.csv`; prior rows are copied from the preserved report, not rerun or relabelled.

## Commitments, openings and protocol counters

| Case | static logical / C | dynamic logical / C | seal / late | claims / native requests / O | immediate | Range | Merge |
|---|---|---|---|---|---|---|---|
| final64-32-10 | 34 / 11 | 345 / 48 | 1 / [] | 587 / 587 / 57 | 0 | 92 | 302 |
| final512-32-10 | 32 / 10 | 626 / 414 | 1 / [] | 866 / 865 / 349 | 0 | 92 | 583 |
| final64-90-17 | 34 / 2 | 345 / 6 | 1 / [] | 587 / 587 / 8 | 0 | 92 | 302 |
| final512-90-17 | 32 / 1 | 626 / 41 | 1 / [] | 866 / 866 / 42 | 0 | 92 | 583 |

| Case | PCS C / O s | Range s | linear+product Sumcheck count/s | GKR tree count/s | GKR layer count/s | Merge s | registry copied B | Raw ProverData clone count/s |
|---|---|---|---|---|---|---|---|---|
| final64-32-10 | 2.278715 / 4.196305 | 6.557983 | 541 / 1.841268 | 8 / 0.064032 | 127 / 0.058935 | 1.388192 | 395789312 | 11 / 0.034346 |
| final512-32-10 | 30.720190 / 44.467145 | 84.670770 | 1102 / 24.471708 | 8 / 0.537646 | 142 / 0.467491 | 18.238238 | 5407645696 | 10 / 0.040505 |
| final64-90-17 | 2.455093 / 11.433151 | 7.566728 | 541 / 1.847734 | 8 / 0.064366 | 127 / 0.059200 | 1.386507 | 395789312 | 2 / 0.064456 |
| final512-90-17 | 36.926877 / 107.076271 | 87.869609 | 1102 / 24.515039 | 8 / 0.526366 | 142 / 0.465458 | 18.490587 | 5407645696 | 1 / 0.077222 |

Timers are inclusive and nested: Range contains its reconstruction/Boolean/merge work; GKR tree contains its layer Sumchecks. Do not add these columns or subtract every child timer as independent savings. `metrics.csv` and `protocol-scopes.csv` preserve all event counts and timings, including evaluation-copy instrumentation. Physical commitment operations and native Opening groups are different counters; identical root encodings can share an opening group while logical registration and all receipts remain distinct.

`opening-layouts.csv` gives actual final per-group physical variables, native shapes, padding and requests. `selected-group-members.csv` records the selected actual-trace component manifest's canonical owner/part for every logical tensor, with mixed-owner group counts and domains. These are exact logical identifiers, not guesses based on tensor bytes. Source roles are defined by the Graph/Core preparation functions: LN protocol/native A/B ranges; Q/K/V ranges; configured Rescale bits; GELU columns/ranges/multiplicity; Softmax C/clip/endpoint/normalization/multiplicity. Static sources are LN Gamma/Beta, four Linear weight/bias instances, EXP and GELU tables. These catalogue measurements are not per-operator allocations of mixed physical PCS cost.

One dynamic seal does not mean one physical root. Publication has its own once-per-publication seal. Challenge-dependent GKR denominator/tree arrays are transient and virtual; they introduce no later C/O. Final counts explicitly identify any late sources; do not infer this merely from API names.

## Operator timing and preparation

`node-timings.csv` retains all Model timers, including global witness preparation/commit, final PCS batch, LN1/LN2, Linear, Score, Softmax, GELU, residual and Rescale stages. Model wrapper timers can include their upstream components; use the labelled local timers rather than adding wrapper totals. Global physical PCS is charged to the global barrier, not falsely attributed to one mixed-source operator.

## Capacity experiments and component comparison

Thirteen actual-forward-trace cap runs passed at source `51f1c3aa`: T64 caps20/22/23 and T512 caps20/22/23/24, both targets (T512 cap20 only32/10). `cap-components.csv` reports preparation, physical commitment, one-point-per-logical-polynomial opening, proof bytes and RSS. Larger groups reduced bytes but were slower at32/10;90/17 benefited from amortized opening setup. This is a measured selection among tested candidates, not an exhaustive optimum. Caps do not shrink a required larger native tensor. No backend budget was lowered. The later digest cache/explicit-handle correction does not change group construction; the final full Model runs measure its actual cost with real multi-point claims.

The independently written inverse/GKR comparison uses the same native query domains2^16/2^22, table2^18, tagged valid prefix and endpoint. `lookup-components.csv` and its binary/source pins retain both runs. The inverse production code is `e671ce95` with only research harness/Cargo entries added. GKR measurements use source3115; the fraction-tree/LogUp implementation is unchanged in the final source. These component runs include their native batch closure and verification; they are not whole-model timings. Pinned DeepProve source/version, paper, file hashes and independent implementation/license notes are in DESIGN.md and reference-sha256.json.

## Correctness, regression and preserved failures

Final Workspace regular tests (357 passed, 0 failed, 53 existing ignored across116 targets), fmt and Debug/Release target compilation all passed; see test-summary.json. Existing explicitly ignored long/fixture tests were not silently reclassified; four required fixture cases were explicitly run. Separate process replay reads the saved proof/publication/identity and fixed input/output, without generating another proof. `functional-checks.csv` lists exact stage equality and negative-control markers. Final tests cover the existing weights/config/rounding/Mask/Padding/request/Claim/proof-mutation checks, plus fraction-tree root denominator, missing layer, wrong child/terminal/challenge; heterogeneous/tagged lookup frequency, entries/prefix/endpoint/padding; registry identity/conflicts/isolation/deadlines and cache encoding/invalidation.

The initial Workspace compile failed because the transcript-handoff test omitted State.pcs_identity; the fixture was fixed, not ignored. Saved-publication replay initially asserted11 commits vs expected0: an unnecessary publication scope was removed from decoding while retaining verifier authentication. Earlier collection/index and verifier-approval/parameter-audit failures remain in internal logs, separately labelled. None is relabelled as a successful final run.

The complete3115 candidate passed four C/I/P/V/replays but showed a10.9% T51232 Prover regression, higher Verify cost and two late Tail High bit sources. `candidate3115-model-results.csv` preserves it. Repeated manifest serialization per Context was eliminated by caching identical digest bytes; root-byte reverse identity lookup was replaced by explicit registered handle metadata. The final four cases were rerun after these corrections; prior outputs were not substituted as final acceptance.

## Remaining limits and Review

No claim is made of full zero-copy execution or all historical standalone adapters being globally migrated. Registry buffers are consumed by commitment and single-view retrieval avoids cloning all sibling views, but Range paths still rebuild some bit/scalar arrays, shared bit tables can clone, and native Opening can require real ProverData copies. Forward collection retains more witness material at once. Registry copied bytes are aggregate traffic, not resident-memory attribution; the instruments do not provide an exhaustive allocator census. Report measured RSS tradeoffs rather than claiming memory universally improved.

Committed Merge Sumchecks and all required Virtual Claim reductions remain; this round does not claim their universal elimination. The final source remains a research candidate for human Review; performance or memory regressions in the tables are not hidden or automatically approved. No model arithmetic change, new stage, operator parallelism, security downgrade, merge or new PR occurred.

## Directory, evidence and delivery

Opening and submission checks follow the existing workspace/physical module rules. New fraction-tree/lookup code is Core; collection/registry/resource logic is Engine; preparation/relations are Graph; model composition stays Models. Research harnesses are feature-gated examples in Research, not production exports. docs/architecture/workspace.md, directory-tree.txt and development guide are updated; the architecture history is appended rather than overwritten.

Use REPLAY.md for commands. EVIDENCE.sha256 and source/pin summaries identify retained raw logs, proof/publication files, fixture environment and reference pins. Large artifacts and internal paths remain private. Final report-only commit/head, append-only architecture revision and confirmed lease release are supplied in the PR handoff. Do not equate this report with a merge authorization.

## Explicit disposition and measurement gaps

This patch is submitted for Review, not presented as an unqualified replacement for the accepted baseline. T51232 Prove regresses, both90/17 Verify costs increase, and T512 normal RSS increases. The Prover/size benefits at90/17 do not erase these tradeoffs. The baseline remains reproducible at e671ce95, and the earlier complete candidate is retained separately. Choosing a production policy remains a human Review decision; no PR merge is performed.

The final runtime opening-layout CSV is captured from each full proof. Detailed logical member/source identifiers are captured from the separately measured actual-forward-trace cap runs under the selected policy, not re-labelled as a final proof manifest dump. The final counters independently verify one dynamic seal and no late registration in all four cases. Human-readable per-member operator labels, an exhaustive allocator/clone census, and committed-Merge elimination are not claimed complete. Native static publication grouping and dynamic grouping remain separate authenticated scopes.

execution-observations.json summarizes the retained process sampler; fixture-pins.json hashes the reused input/weight/reference files without publishing their contents or internal paths. Workspace357 passed/0 failed/53 existing ignored and all four full proofs/replays are actual runs, not compile-only evidence. T16 was not a required full-proof case in this round. No new FP32 input capture or new integer reference generation was substituted for the frozen baseline fixtures.
