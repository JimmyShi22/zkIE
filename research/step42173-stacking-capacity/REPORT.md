# Step 4.2.17.3 — stacking capacity and physical openings

Base `c7ebb587a3338c9a763f5bcd0b46fcaf811f769c`; executable commit `ca39f6d33722b86dc246f43c3df87df64a8c6067`, tree `12d97824aa9dde9190a1fd9336735dde68a220ab`. Subsequent delivery changes are reports/documentation only. PR #56 remains unmerged; the earlier Natural Score human Review item remains independent.

Both maximum-supported cap26 real Model runs and separate saved-proof replays passed. Under the unchanged WHIR target90/PoW17, physical domains27–30 are rejected by the actual backend parameter constructor. They were not allocated, benchmarked or presented as passed. One static plus one dynamic physical root is a goal, not a counter definition: the actual scope-separated results below determine what was achieved.

## Engineering change and boundaries

Engine's instance-owned grouping cap no longer has an artificial26 ceiling. Configuration checks addressable layout sizes; each actual physical group's Core constructor still checks the existing WHIR settings and FFT two-adicity. The allocation-free capacity probe shares that exact constructor configuration code. A grouping cap is a ceiling, not an instruction to allocate a tensor at that size, and native larger tensors remain intact.

Core physical-key construction previously instantiated a BatchBackend and FFT cache just to serialize a root identity. It now derives and validates the same shapes/parameters and serializes the identical canonical tuple without constructing the FFT. An exact-byte equivalence test and an actual previous saved-proof replay passed. This removes unnecessary allocation; it does not change root encoding, proof versions, Transcript, receipts, GKR or operator relations. No new commitment protocol, static/dynamic combination, Node interface or scheduler is introduced.

Scope timing records actual batch calls classified by membership in the current request manifest; external published roots are static in these Model runs. Logical requests, dynamic seal rounds, physical commitments and actual native opening groups are reported separately. Timers do not treat a group as one logical polynomial.

Numeric configurations, integer outputs, masks/padding, security targets and static publication reuse remain unchanged. Larger physical caps use the existing identity-bound instance policy, so cap26 model/DAG/publication identities differ from prior cap23/24. The default remains20; measured candidates do not silently replace the reviewed policy. Backend target90 is not a claim about the full system's attained security.

## Capacity admission and rejected domains

| physical variables | actual backend90/17 | action |
|---|---|---|
|25|accepted; required PoW17|T512 component|
|26|accepted; required PoW17|T64/T512 components and final full Model|
|27|required25 exceeds budget17|rejected, no allocation/full proof|
|28|required26 exceeds budget17|rejected, no allocation/full proof|
|29|required27 exceeds budget17|rejected, no allocation/full proof|
|30|required28 exceeds budget17|rejected, no allocation/full proof|

`parameter-preflight.txt` retains constructor diagnostics. Additional allocation-free checks show folded-domain FFT rejection from37 variables (two-adicity32); no large-domain memory probe was attempted. These are current backend configuration limits, not mathematical impossibility claims or security-strength assessments.

`capacity-admission.json` distinguishes planning estimates from runs. Prior real trace shapes give49,473,664 dynamic native elements atT64 and675,955,712 atT512. Cap26 T64 pads to67,108,864. T512 cap25/26 both total679,477,248 padded elements, distributed into21/11 groups. The hypothetical cap30 single group would pad to1,073,741,824, but fails backend admission. Its predicted memory is not a measurement.

The manager granted96GiB; each measured process also had a90GiB address-space guard. Conservative admission used32GiB process/trace allowance plus8 times padded field storage (T6436GiB; T512cap25/2672.5GiB). This is an engineering estimate, not an allocator guarantee. Actual RSS and failures remain recorded. No security budget increase or resource-limit bypass was used.

## Actual-trace component comparison

| Actual-trace component | prepare s | dynamic C s | dynamic O s | component proof B | whole HWM KiB |
|---|---|---|---|---|---|
| cap-t512-90-17-25 | 13.289890 | 40.525933 | 98.896431 | 2899450 | 24267912 |
| cap-t512-90-17-26 | 13.435127 | 40.931365 | 96.806663 | 1600070 | 24614596 |
| cap-t64-90-17-26 | 0.974080 | 3.950299 | 9.585666 | 160746 | 4319432 |

These runs invoke the real Model forward trace and dynamic PCS seal/open/verify path with one prescribed point per logical tensor. They are not full reverse-claim proofs or full Model timings. `component-group-members.csv` records exact source identities, native/physical dimensions and padding. Final multi-point results below are measured separately.

Prior component data remain in the4.2.17.2 report. This round also eliminates FFT construction during key formation; comparisons against that prior code measure the combined implementation/cap change, not an isolated cap effect. The current cap25/26 component comparison uses identical executable source and fixtures. Fewer opening groups do not guarantee minimum Prover time; preserve all rows, including slower candidates. No repeated-sample confidence interval or exhaustive optimum is claimed.

## Final real Model acceptance

Same authorized machine, Release, CPU0–63, sharedPCS64 pool, other computation serial; L60/T64 and L500/T512 independently construct and commit. Both usecap26 and90/17. Inputs/weights/references are frozen prior fixtures. Each row is one complete Model run including separately reported negative controls.

| Case | Commit s | Inference s | Prove s | Verify s | Proof B | normal HWM KiB | whole-test HWM KiB |
|---|---|---|---|---|---|---|---|
| final512-90-17 | 1.582124 | 18.850331 | 246.842945 | 1.547260 | 5612736 | 26152924 | 26152924 |
| final64-90-17 | 1.554488 | 2.208660 | 25.670927 | 0.924537 | 6026041 | 4358808 | 4358808 |

Changes versus4.2.17.2 (T64cap23; T512cap24):

| Case | Prove change % | Verify change % | Proof change % | normal RSS change % |
|---|---|---|---|---|
| final512-90-17 | -3.67 | -74.36 | -34.33 | -0.27 |
| final64-90-17 | 5.00 | -61.92 | 19.39 | 68.57 |

Verify excludes verifier initialization; that value remains in `model-results.csv`. Normal HWM is sampled before negative controls, whole HWM includes controls and reference checks. Whole-test CPU utilization is not a per-phase parallel speedup metric. `execution-observations.json` records sampled affinity/thread totals; configured PCS workers64 are separate from OS main/test threads.

## Physical groups, logical obligations and cost

| Case | static logical / C / O | dynamic logical / C / O | seal / late | claims / requests | Range / Merge | immediate |
|---|---|---|---|---|---|---|
| final512-90-17 | 32 / 1 / 1 | 626 / 11 / 11 | 1 / [] | 866 / 866 | 92 / 583 | 0 |
| final64-90-17 | 34 / 1 / 1 | 345 / 1 / 1 | 1 / [] | 587 / 587 | 92 / 302 | 0 |

| Case | static C s | dynamic C s | static native O s | dynamic native O s | Core PCS open s | Range s | Merge s | registry copied B |
|---|---|---|---|---|---|---|---|---|
| final512-90-17 | 0.916032 | 39.364461 | 3.054945 | 97.226670 | 100.274503 | 84.307469 | 18.487757 | 5407645696 |
| final64-90-17 | 0.925352 | 3.892967 | 3.672998 | 9.215168 | 12.884365 | 6.615605 | 1.391229 | 395789312 |

`opening-scopes.csv` records every actual opening group by static/dynamic scope, physical domain, request count and native call time. `opening-layouts.csv` records native shapes and padding from the final proof path. Static publication and dynamic request seals stay separate. One seal is not one physical root. Zero immediate openings does not mean zero authentication obligations.

`metrics.csv`, `node-timings.csv` and `protocol-scopes.csv` retain operator and internal protocol costs, Sumcheck/GKR/Range/Merge counts, PCS events, copies and clone timings. Timers nest: Range/GKR include child Sumchecks, and global PCS timers include their own work. Do not add inclusive columns or assign mixed-source physical costs to a guessed single operator. Scope-native opening time wraps Backend::open and excludes earlier data acquisition/copy work; Core PCS timers use their own inner boundary and remain alongside it.

Registry copy traffic and remaining ProverData clone counters are not an exhaustive allocation census. This round removes key-only FFT allocation, not all retained witness data or Padding. Static/dynamic roots remain independently reusable; combining them was explicitly outside scope.

## Correctness, compatibility and regression

Workspace regular tests: 359 passed, 0 failed, 53 existing ignored across117 targets. Actual Workspace execution, fmt, default Release test-target compilation and all-feature Debug test-target compilation passed. Required fixture tests were explicitly executed; existing ignored tests were not reclassified. `test-summary.json` gives exit statuses and measured execution times.

Both final proofs were saved and verified in independent processes with their approved publication and fixed public input/output. The prior T64cap23 proof was also replayed by the new verifier with its original configuration; it was not regenerated. Wrong cap/config remains rejected. `functional-checks.csv` preserves exact stage/reference, Mask/Padding and negative-control markers. Existing tests cover receipt/root/point/value conflicts, missing/extra batches, wrong policy, request isolation, malformed proof, weights/config/Claim and range boundaries. Capacity tests cover invalid domains and exact physical-key encoding compatibility.

Complete intermediate and output equality use the frozen integer reference checks in the actual Gpt2Block entry point. No new FP32 capture, changed fixture or new arithmetic path was substituted. The cap changes identity through the existing policy binding; unchanged-policy wire/root compatibility is evidenced by byte tests and old-proof replay, not a claim that different-cap proofs are interchangeable.

## Directory audit, evidence and remaining limits

Opening/submission directory checks preserve Models→Engine→Graph→Core, standard Rust module paths and unchanged Graph/model composition. Core owns backend capacity/key derivation; Engine owns instance policy and request-scope observations; the feature-gated preflight executable lives in Research. Tests are in owning crates. No protocol implementation was copied, no legacy production path added, and no operator/DAG parallelism introduced. Workspace architecture, development guide, research index and tracked directory inventory are synchronized.

See `REPLAY.md`, `EVIDENCE.sha256`, `fixture-pins.json` and exact source/tree pins. Raw logs, proof bytes, publication and public input/output stay in the internal evidence archive; only small summaries/hashes are committed. No large proof or input payload is added to Git.

Cap27–30 full proofs remain unrun because90/17 backend construction rejects them. This does not authorize changing PoW, security targets, FFT implementation or static/dynamic protocol. T512 cannot reach the requested single dynamic root within the supported domain; maximum feasible and best speed are distinct findings. This round does not run32/10, new Token sizes, multilayer or additional operator optimizations. All capacity and performance tradeoffs remain for Jimmy's Review; PR #56 is not merged.

## Measured choice, not an automatic policy replacement

T64cap26 attains exactly one static C/O group and one dynamic C/O group, but Prove increases5.00%, proof bytes19.39% and normal RSS68.57%; Verify decreases61.92%. The prior cap23 is still the better measured T64 choice for Prover/bytes/memory. Cap26 is the minimum-opening candidate, not a universal improvement.

T512cap26 has one static and11 dynamic physical roots/openings, down from1+41. Its full Prove decreases3.67%, Verify74.36%, proof bytes34.33%; normal RSS changes-0.27%. On identical current code, the cap25/26 dynamic component C+O totals are139.422364/137.738029s; the small timing difference is a single-sample observation, while component bytes decrease2,899,450→1,600,070. Cap25 was not run as a full reverse-claim Model; no full-model cap25 optimum is asserted. Existing default20 and prior reproducible policies are retained pending Review.

The explicit wrong-cap negative replay used the successful cap26 publication/proof with a cap25 verifier instance. It rejected before verification with `bucket publication identity` (test harness unwrap at `models/gpt2-124m-block/tests/causal_softmax_model.rs:1288`, exit101). This is an expected negative test, not a failed positive acceptance; the raw log is retained. Same-cap independent replays and the old cap23 compatibility replay exited0.

| Case / scope | actual groups | native elements | physical elements | padding fraction |
|---|---|---|---|---|
| final512-90-17 / dynamic_request | 11 | 675955712 | 679477248 | 0.518271% |
| final512-90-17 / published_static | 1 | 11840512 | 16777216 | 29.425049% |
| final64-90-17 / dynamic_request | 1 | 49473664 | 67108864 | 26.278496% |
| final64-90-17 / published_static | 1 | 10791680 | 16777216 | 35.676575% |
