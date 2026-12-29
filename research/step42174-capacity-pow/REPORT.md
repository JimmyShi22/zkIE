# Step 4.2.17.4 — fixed stacking capacity / PoW tradeoffs

Base `553047e41187150e1b9af608ae8429e2e2d2d3f1`; serial executable `141bff1ce80b8120e6704984b365063160a8697d` (tree `1ef26151576327bc8d0fb51445f6087ead65a736`); final parallel executable `21f8d2238cc828e8613563556c1a094ac3e0ef30` (tree `588e6b1386fe529049766bba5cc543e8e63a4192`). This is an engineering benchmark, not an assessment of cryptographic hardness or the complete system's attained security. The backend target remains90; the four explicitly authorized PoW budgets are25/26/27/28. No default policy, arithmetic, precision, rounding, protocol, receipt, Node interface or scheduler was changed.

The constructor preflight uses the same checked configuration path as production and visits every physical/native domain5 through the candidate cap. All four candidates pass. The largest folded FFT variables are23/24/25/26. `parameter-preflight.txt` retains each actual derived starting/round/final PoW field. A configured budget is not a claim that every grind uses that budget. Every final physical opening domain has been matched to the checked constructor fields in actual-parameter-fields.csv; all logged PCS configurations use target90 and the exact requested budget.

Small real commit/open/verify probes at domain5 are admission diagnostics only. Budgets25 and26 completed (Opening2.046299202s and17.681243440s);27 and28 exceeded the90-second limit and exited124. These are bounded runtime failures, not rejected backend parameters. Each is a single stochastic execution, not a stable cost model. Opening time includes PoW and other work; the initial serial executable did not expose a separate grinding timer, so standalone serial PoW seconds and exact serial full-run grinding invocations are unavailable. Constructor field values are not a substitute for measured invocation counts.

Prior frozen T512 trace contains626 dynamic native polynomials and675,955,712 elements. Admission estimates are80/80/96/96GiB for cap27/28/29/30, using32GiB process allowance plus8 times an upper bound on padded field storage. This is not an allocator guarantee. The granted192GiB limit is protected by180GiB process address-space guards. Actual RSS, physical groups and padding are recorded separately. Runs are sequential, PCS64/CPU0–63, other computation serial. Static publication and dynamic request scopes remain distinct and reusable.

`serialized_batch_vector_bytes` measures bincode serialization of the actual Engine Vec<BatchProof>, including keys and vector framing. Subtracting it from serialized Model proof length gives the remaining Model/protocol envelope. It is not raw WHIR payload bytes alone. The new statistic is not itself serialized into the proof. Scope-native Opening timers wrap existing calls; Core timers have their own inner boundaries. Inclusive timers must not be summed as independent contributions.

Raw successful proofs, publications, public Q12 inputs/outputs, length/bucket, frozen fixture pins and replay commands remain in the internal evidence archive. Only summaries, hashes and reproducibility instructions enter Git. Earlier cap26/17 data are retained as historical same-machine measurements, not new runs. Defaults remain unchanged regardless of which candidate wins a metric. PR #56 remains unmerged and the earlier human Review item remains independent.

## Authorized native grinding supplement

Serial executable141bff1 completed cap27/25 full Model and replay before the supplement. The manager terminated only the already-started serial cap28/26 successor and its automation on explicit user direction; its partial log/publication remain preserved, and it is not an accepted proof. Serial cap29/30 were not started.

The parallel executable uses the pinned upstream p3-challenger0.7.0 source, revision fb9382687f8f62f4478e1757bbdcea9036d75f51, byte-identical source files with recorded SHA256 ([pinned native implementation](https://github.com/Plonky3/Plonky3/blob/fb9382687f8f62f4478e1757bbdcea9036d75f51/challenger/src/grinding_challenger.rs)). Only its Cargo manifest redirects p3-maybe-rayon to the existing PCS-isolated p3-pcs-rayon package. Thus native into_par_iter/find_map_any runs in Engine's already-installed pool; registry p3-maybe-rayon remains serial for Sumcheck and other consumers. A global parallel feature was deliberately not enabled. The existing vendor licenses/provenance are preserved.

Core's MeasuredChallenger delegates every operation and verifier check to the native challenger and records actual grind calls/wall time. No custom search, witness predicate, challenge order, difficulty, sampling, verification or protocol change is introduced. pow_grind counts all calls including zero-bit calls; pow_grind_nonzero counts positive-bit calls. Their timers overlap each other and the enclosing PCS Opening; never add them to Opening as separate costs. Unlike the historical serial run, the parallel full runs have direct grinding wall-time instrumentation. Exact serial grinding time cannot be reconstructed from its Opening timer.

Matched-seed native component probes compare a one-worker pool and64-worker pool across multiple seeds and bit settings. A separate research process creates one explicit pool; production creates no new pool and reuses Engine resources. Native parallel search may return a different valid witness and consequently different later challenges/proof bytes. Same-prefix samples therefore do not mean identical numbers of candidate attempts; report timing spread and CPU utilization, not an exact deterministic64-fold speedup. All probe witnesses pass the native verifier, an invalid witness is rejected, and post-grind prover/verifier transcript samples match. This is functional validation, not a new claim about system security.

The initial parallel Workspace run stopped at crates/zkie-core/tests/pcs_execution.rs:51 with `assertion left == right failed`: its old assertion required identical serialized proofs across pool sizes. The new authorized native search need not choose the same witness. The corrected test retains root/value equality and verifies both proofs under both pools, retaining wrong-value rejection; it passed. Raw failure is preserved. Final executable21f8d223 differs from grinding-probe source9c94adf9 only by this test correction. Final Workspace execution is reported separately, not replaced by the earlier partial run.

All four final parallel Model runs and separate-process replays passed. The final verifier also replays the preserved successful serial27 proof without regeneration. The stopped serial28 row is partial and not accepted. Stacking and PoW defaults remain unchanged; only the explicitly authorized native PCS grinding execution becomes parallel.

## Complete Model measurements

Each new successful row is one actual L500/T512 Model run, followed by separate-process replay of the saved proof. Historical cap26/17 is not rerun. All rows include regressions. Timeout/partial rows are not accepted proofs.

| case | Commit s | Inference s | Prove s | Verify s | proof B | normal HWM KiB |
|---|---|---|---|---|---|---|
| historical cap26/17 | 1.582124 | 18.850331 | 246.842945 | 1.547260 | 5612736 | 26152924 |
| final512-cap27-90-25 | 1.591923 | 18.880696 | 2264.856145 | 1.668561 | 5827877 | 26181544 |
| final512-cap28-90-26 | 1.584875 | 18.514101 | unavailable | unavailable | unavailable | unavailable |
| final512-parallel-cap27-90-25 | 1.593352 | 17.106831 | 288.832901 | 1.645432 | 5828581 | 26182004 |
| final512-parallel-cap28-90-26 | 1.577464 | 17.864963 | 372.019668 | 2.149053 | 8657303 | 31503352 |
| final512-parallel-cap29-90-27 | 1.593052 | 17.485225 | 342.328275 | 2.277444 | 9473822 | 31536444 |
| final512-parallel-cap30-90-28 | 1.589705 | 17.495738 | 435.928384 | 3.326601 | 16492581 | 52851608 |


## Scope, counts and timings

| case | static logical | static C | static O | dynamic logical | dynamic C | dynamic O | seal | immediate | claims | requests |
|---|---|---|---|---|---|---|---|---|---|---|
| final512-cap27-90-25 | 32 | 1 | 1 | 626 | 6 | 6 | 1 | 0 | 866 | 866 |
| final512-cap28-90-26 | 32 | 1 | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |
| final512-parallel-cap27-90-25 | 32 | 1 | 1 | 626 | 6 | 6 | 1 | 0 | 866 | 866 |
| final512-parallel-cap28-90-26 | 32 | 1 | 1 | 626 | 3 | 3 | 1 | 0 | 866 | 866 |
| final512-parallel-cap29-90-27 | 32 | 1 | 1 | 626 | 2 | 2 | 1 | 0 | 866 | 866 |
| final512-parallel-cap30-90-28 | 32 | 1 | 1 | 626 | 1 | 1 | 1 | 0 | 866 | 866 |


| case | static C s | dynamic C s | static native O s | dynamic native O s | Core O s | Range s | Merge s |
|---|---|---|---|---|---|---|---|
| final512-cap27-90-25 | 0.936045 | 42.236923 | 31.757365 | 2086.249179 | 2117.999510 | 81.391377 | 18.705535 |
| final512-cap28-90-26 | 0.927915 | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |
| final512-parallel-cap27-90-25 | 0.919105 | 41.617250 | 2.665067 | 136.268486 | 138.926524 | 84.643538 | 18.464012 |
| final512-parallel-cap28-90-26 | 0.914602 | 51.757830 | 20.521827 | 190.022887 | 210.537792 | 85.704717 | 18.766371 |
| final512-parallel-cap29-90-27 | 0.904752 | 51.449508 | 3.443056 | 177.284919 | 180.721134 | 85.437505 | 18.344111 |
| final512-parallel-cap30-90-28 | 0.915556 | 73.462367 | 30.955792 | 220.433719 | 251.382798 | 85.646594 | 18.483023 |


| case | serialized batch vector B | remaining proof B | whole HWM KiB | whole CPU % |
|---|---|---|---|---|
| final512-cap27-90-25 | 988911 | 4838966 | 26181544 | 184.16 |
| final512-cap28-90-26 | unavailable | unavailable | unavailable | unavailable |
| final512-parallel-cap27-90-25 | 989615 | 4838966 | 26182004 | 1651.59 |
| final512-parallel-cap28-90-26 | 590623 | 8066680 | 31503352 | 2212.66 |
| final512-parallel-cap29-90-27 | 449088 | 9024734 | 31536444 | 1890.93 |
| final512-parallel-cap30-90-28 | 305889 | 16186692 | 52851608 | 2052.15 |


| case | scope | groups | physical vars | native elements | physical elements | padding fraction |
|---|---|---|---|---|---|---|
| final512-cap27-90-25 | published_static | 1 | 24 | 11840512 | 16777216 | 29.425049% |
| final512-cap27-90-25 | dynamic_request | 6 | 23,27,27,27,27,27 | 675955712 | 679477248 | 0.518271% |
| final512-parallel-cap27-90-25 | published_static | 1 | 24 | 11840512 | 16777216 | 29.425049% |
| final512-parallel-cap27-90-25 | dynamic_request | 6 | 23,27,27,27,27,27 | 675955712 | 679477248 | 0.518271% |
| final512-parallel-cap28-90-26 | published_static | 1 | 24 | 11840512 | 16777216 | 29.425049% |
| final512-parallel-cap28-90-26 | dynamic_request | 3 | 28,28,28 | 675955712 | 805306368 | 16.062291% |
| final512-parallel-cap29-90-27 | published_static | 1 | 24 | 11840512 | 16777216 | 29.425049% |
| final512-parallel-cap29-90-27 | dynamic_request | 2 | 28,29 | 675955712 | 805306368 | 16.062291% |
| final512-parallel-cap30-90-28 | published_static | 1 | 24 | 11840512 | 16777216 | 29.425049% |
| final512-parallel-cap30-90-28 | dynamic_request | 1 | 30 | 675955712 | 1073741824 | 37.046719% |


Exact opening groups and actual constructor fields are in opening-scopes.csv, opening-layouts.csv and parameter-preflight.txt. Native logical dimensions and physical dimensions are distinct. Operator and protocol timers are in node-timings.csv, protocol-scopes.csv and metrics.csv; comparisons with the historical cap26/17 source are in node-comparison.csv. These counters do not redefine one seal as one root or one group as one logical polynomial.

## Native grinding samples and full-run counters

| bits | workers | samples | min s | median s | max s | mean s |
|---|---|---|---|---|---|---|
| 22 | 1 | 3 | 4.138361526 | 5.277864591 | 9.587619919 | 6.334615345 |
| 22 | 64 | 3 | 0.007896305 | 0.024456458 | 0.584640864 | 0.205664542 |
| 25 | 1 | 3 | 13.197738802 | 14.986617498 | 154.695184021 | 60.959846774 |
| 25 | 64 | 3 | 0.024548083 | 0.188167303 | 1.457269896 | 0.556661761 |


All12 samples passed native witness verification, invalid-witness rejection and post-grind transcript agreement. Full sample data and CPU ticks/utilization are in grinding-samples.csv. The one-worker/64-worker mean-time ratios are descriptive sample ratios; differing search trajectories and stochastic stopping times prevent treating them as fixed-work hardware speedups.

| case | grind calls incl0 | positive-bit calls | positive-bit grind wall s |
|---|---|---|---|
| final512-cap27-90-25 | unavailable | unavailable | unavailable |
| final512-cap28-90-26 | unavailable | unavailable | unavailable |
| final512-parallel-cap27-90-25 | 158 | 158 | 55.478791 |
| final512-parallel-cap28-90-26 | 94 | 94 | 109.301886 |
| final512-parallel-cap29-90-27 | 69 | 69 | 79.095202 |
| final512-parallel-cap30-90-28 | 44 | 44 | 111.378994 |


The same-parameter cap27/25 serial-to-parallel full Prove ratio is 2264.856145099 / 288.832900782 = 7.84x for these runs. Different valid PoW witnesses and later challenges make this a measured end-to-end comparison, not a fixed-work parallel speedup.

## Validation and limits

Workspace actual execution: {'passed': 360, 'failed': 0, 'ignored': 53}, across117 targets. Existing ignored tests were not silently enabled or reclassified. Gate exit codes and whole-process measurements are in test-summary.json. Successful full cases additionally execute the existing integer-stage/output/Mask/Padding and mutation/configuration controls. Functional markers are in functional-checks.csv. Separate replay exit codes must be0; a constructor pass or small Opening pass alone is not full acceptance.

- final512-cap27-90-25: full test exit 0, replay 0.
- final512-cap28-90-26: full test exit not completed, replay not run.
- final512-parallel-cap27-90-25: full test exit 0, replay 0.
- final512-parallel-cap28-90-26: full test exit 0, replay 0.
- final512-parallel-cap29-90-27: full test exit 0, replay 0.
- final512-parallel-cap30-90-28: full test exit 0, replay 0.

No repeated-sample confidence interval or universal best policy is claimed. Full-model outputs are compared with fixed prior integer references, not a newly regenerated reference using changed arithmetic. Cap/PoW policies retain their existing model/publication identity binding; proofs from different policies are not interchangeable. No precision, mask, padding or arithmetic configuration was changed.

fastest measured full Prover: historical cap26/17 (246.842945234).
smallest measured complete proof: historical cap26/17 (5612736).
fewest measured dynamic openings: final512-parallel-cap30-90-28 (1).

Relative to historical cap26/17:

| case | Prove ratio | proof ratio | Verify ratio |
|---|---|---|---|
| final512-cap27-90-25 | 9.1753 | 1.0383 | 1.0784 |
| final512-parallel-cap27-90-25 | 1.1701 | 1.0385 | 1.0634 |
| final512-parallel-cap28-90-26 | 1.5071 | 1.5424 | 1.3889 |
| final512-parallel-cap29-90-27 | 1.3868 | 1.6879 | 1.4719 |
| final512-parallel-cap30-90-28 | 1.7660 | 2.9384 | 2.1500 |


## Directory and delivery audit

Core owns the feature-gated exact-constructor parameter-field diagnostic; Engine owns the observational serialized batch-vector byte count. Research owns the capacity probe, experiment plan and evidence summaries. Graph, Models, Node interfaces, protocol identifiers and serialized proof structures are unchanged. Normal Rust modules and Models→Engine→Graph→Core dependencies are retained. No reimplemented proof protocol, new search algorithm, new branch, operator parallelism or static/dynamic protocol combination is introduced. Native upstream Challenger source is vendored unchanged for existing PCS dependency isolation; Core owns a delegating metrics wrapper. The tracked directory inventory and research index are synchronized at delivery.

See REPLAY.md, fixture-pins.json and EVIDENCE.sha256 for source/data/commands and retained raw evidence. Final report-only commits are distinguished from the tested executable above. Lease release, remote head and Gist read-back are reported in the final delivery receipt.

## Final evidence checks

All four final clean source snapshots identify executable21f8d2238cc828e8613563556c1a094ac3e0ef30 and tree588e6b1386fe529049766bba5cc543e8e63a4192. Final delivery changes after this executable are documentation and small evidence summaries only. The separate serial27-new-verifier-replay exited0. Runtime sampling recorded4,111 observations with affinity0–63 and67 process threads (64 PCS workers plus main/test/runtime threads). Whole-run CPU averages include serial operators and negative controls; they are not isolated grinding utilization. Native64-worker component probes reached about63 CPU equivalents, with all individual sample CPU data retained.

The native PCS batch vector shrinks with fewer openings while the rest of the Model proof grows in these runs. The measured split is published; no unmeasured attribution of the remaining growth to one protocol is asserted. There is no new cap26 parallel full run, no T64 full run in this task, and no multiple full-model repetitions/confidence interval. Serial cap28 was explicitly stopped by the manager, not rejected by constructor checks. Serial cap29/30 were not run; all four authorized parallel configurations were run in full.
