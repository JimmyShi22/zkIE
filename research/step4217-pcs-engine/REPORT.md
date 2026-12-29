# Step 4.2.17 — PCS Engine candidate

Base: bfb833713e2dfbc8e4ea9777f3163c6e17dfa48d, merged PR #55. New PR #56.
Execution commit: 0c874ffce6cba862b264dde3cd7ad3ae9965b2e9; tree: 028ad5637ecf6c7a8d3a7fccf252d37c70ea72e8.
Later report commits do not change executable source. Architecture source: v1.6 revision 04ad87cb3e39c90b4e928de01725fd3fbb763616.

All four real Model cases and independent saved-proof replays passed. This is an engineering candidate for review, not a claim that fewer PCS calls always improve performance. T64 32/10 is slower and request-lifetime memory rises. Remaining logical-ID migration limitations are explicit below.

## Measurements

Same authorized machine, fixed GPT-2 124M Block0 inputs/weights, L60/T64 or L500/T512, Release, CPU 0–63, PCS64, other model compute serial. Each case was measured once; small differences are not statistical performance guarantees. Backend 32/10 and 90/17 targets are not assertions of whole-system security.

| Case | Commit s | Inference s | Prove s | Verify s | Proof bytes | Baseline P/V s | P change | Size change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T64 32/10 | 0.697411 | 2.382107 | 18.282468 | 0.933336 | 9,345,995 | 15.013254/0.844199 | +21.78% | -9.50% |
| T512 32/10 | 0.755991 | 18.587218 | 173.881060 | 2.549268 | 22,054,180 | 176.328272/2.172894 | -1.39% | -11.93% |
| T64 90/17 | 0.697666 | 2.371265 | 241.692334 | 1.881898 | 23,660,611 | 287.273308/1.724949 | -15.87% | -8.31% |
| T512 90/17 | 0.753122 | 17.226775 | 570.383403 | 4.638410 | 57,546,388 | 622.789879/4.371415 | -8.41% | -12.56% |

| Case | Static C | Dynamic C | Physical O | Range count/s | Linear+product Sumcheck count/s | Merge count/s | PCS C/O s | Normal / whole HWM KiB | Test CPU % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T64 32/10 | 34 | 230 | 510 | 92/8.840 | 549/1.961 | 302/1.358 | 2.691/8.298 | 2,557,840/3,375,320 | 677.1 |
| T512 32/10 | 32 | 563 | 764 | 92/109.319 | 1110/25.667 | 583/18.108 | 31.854/54.702 | 22,967,444/22,967,444 | 862.9 |
| T64 90/17 | 34 | 230 | 510 | 92/42.383 | 549/12.065 | 302/1.356 | 2.686/231.333 | 2,547,600/3,358,708 | 194.2 |
| T512 90/17 | 32 | 563 | 764 | 92/143.833 | 1110/38.037 | 583/18.058 | 31.374/451.638 | 22,969,200/22,969,200 | 374.3 |

Normal HWM is after verification, before negative controls; whole HWM/CPU cover the test process and controls. CPU 100% means one core. Existing verification-side root recomputation is separately counted in measurements.json. Timings overlap: do not add inclusive Range, Sumcheck, PCS or operator totals.

## Tables, groups and obligations

| Case | Committed table instances* | Named registry IDs | Ready groups/tables | Terminal claims | Unique terminal requests | Native batch O | Barrier O | Named reuse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T64 32/10 | 353 | 33 | 106/229 | 206 | 205 | 113 | 397 | 0 |
| T512 32/10 | 634 | 88 | 439/510 | 418 | 416 | 300 | 464 | 0 |
| T64 90/17 | 353 | 33 | 106/229 | 206 | 205 | 113 | 397 | 0 |
| T512 90/17 | 634 | 88 | 439/510 | 418 | 416 | 300 | 464 | 0 |

*Table instances expand measured commit events by actual ready-group membership; they are not globally deduplicated Graph DataNode IDs. A ready group can have one table. Static handles retain authenticated publication and reuse, while their openings use the same finalizer. Named registration currently covers virtual-input Range bindings. Different sources with equal bytes are not merged. Committed-input protocol bindings are not assumed to identify one source.

All real-Model committed openings pass through the runtime. A later append/challenge or cross-context serialization is a barrier and materializes its original opening. Terminal groups use native WHIR; independent roots stay separate. Identical same-table/point/value requests may share a physical evaluation while retaining source occurrences. Existing Virtual/upstream Merge remains; no Sumcheck is removed solely because native multipoint opening exists.

terminal-layouts.csv records each final batch's native dimensions, physical variables, padding and requests. pcs-domains.csv records all actual commit/open domains including barriers. Per-event native layouts for barrier-only groups are not exported; no unrecorded layout is invented.

## Operator timing and memory

| Operation, seconds (inclusive) | T64 32/10 | T512 32/10 | T64 90/17 | T512 90/17 |
|---|---:|---:|---:|---:|
| LN1 within QKV | 1.839601 | 10.574757 | 60.429750 | 85.365419 |
| QKV incl LN1 | 1.871557 | 10.612404 | 60.461032 | 85.403742 |
| Score incl QKV | 2.625966 | 16.515785 | 61.217811 | 91.280548 |
| Softmax local | 1.173871 | 57.623982 | 7.983910 | 64.181360 |
| Attention x V | 0.360646 | 2.974967 | 0.367597 | 2.952911 |
| Output projection | 0.094036 | 0.768338 | 0.088316 | 0.688561 |
| LN2/shared rescale | 5.144560 | 18.398263 | 86.155131 | 122.395418 |
| MLP first Linear | 0.035950 | 0.043695 | 0.036105 | 0.043582 |
| GELU | 4.141462 | 31.522776 | 19.579159 | 51.035717 |
| MLP output Linear | 0.034574 | 0.056137 | 0.033558 | 0.059387 |
| Block output | 1.194845 | 7.415363 | 5.410816 | 22.480653 |
| Terminal PCS batches | 3.405945 | 38.478279 | 60.749335 | 215.180868 |

Terminal work is moved into pcs_batch_prove/verify, so lower local operator timing alone is not a net speedup. Full scoped protocol and verifier timings are retained in measurements.json.

| Case | Registry source copy bytes | ProverData clone count/s | Evaluation copy count/s | Baseline → new normal HWM KiB |
|---|---:|---:|---:|---:|
| T64 32/10 | 73,498,624 | 411/0.255625 | 603/0.041069 | 1,080,352 → 2,557,840 |
| T512 32/10 | 588,775,424 | 458/0.893253 | 882/0.773025 | 10,244,952 → 22,967,444 |
| T64 90/17 | 73,498,624 | 411/0.259777 | 603/0.042185 | 1,088,836 → 2,547,600 |
| T512 90/17 | 588,775,424 | 458/0.864287 | 882/0.765836 | 10,281,572 → 22,969,200 |

Immutable handles use Arc and registry source buffers are released after commit. Native WHIR consumes data, so shared owners still require real clones. Deferred groups retain data until finalization and raise peak memory. Registry copy bytes do not include every backend stacking allocation or raw ProverData clone byte; no zero-copy claim is made.

## Validation and compatibility

- Frozen-source Workspace: 350 passed, 0 failed, 53 explicitly ignored, 114 test/doc-test targets; fmt and the no-default-features Release check passed. No regular test was made ignored.
- Nine new Core/Engine tests cover heterogeneous multi-column/multi-point requests, branch order, source conflicts/reuse, missing requests, wrong points/columns/layouts/bindings, late finalization and serialization barriers.
- Four complete Gpt2Block C/I/P/V runs and four independent saved-proof replays exit 0. All logged intermediate and final integer/padding comparisons match fixed per-bucket references. Existing Model and parameter-binding negative controls remain enabled.
- Numerical shapes, inputs/weights, precision, rounding, masks and independent bucket semantics are unchanged. No new Node preparation method, scheduler or operator parallelism is introduced.
- Block proof v30 and model definition v17 version the wrapper/layout and DAG binding. Old proof bytes require the prior verifier; wire compatibility is not asserted.
- Early serialized openings preserve their original bytes and following challenge, checked by a focused regression. Earlier context-drop-only runs are intermediate evidence.

## Directory audit and review limits

Core owns WHIR layout/prescribed-point adaptation and narrow callbacks. Engine owns registration, grouping and final obligations. Models enter the existing execution context; Graph has no reverse Engine dependency. Rust modules match physical files; workspace.md, guide.md and directory-tree.txt are updated. No model numerical rule was added to Engine. Inherited cross-bucket design wording is not adopted.

Not every legacy call site is migrated to a compile-time Graph PolynomialId. The explicit registry supports static/dynamic namespaces; existing static publication handles are retained. Ambiguous committed-input sources stay separate rather than being guessed. Scoped injection is thread-local; registration is thread-safe, but future operator workers must explicitly enter their scope. Automatic scheduling, cross-root aggregation and operator parallelism remain outside this change.

Results show smaller proofs/fewer calls, mixed Prover performance and higher memory. Keep this candidate for human review rather than automatically declaring it better than the baseline. The previous Natural Score review item remains independent. No merge is performed.

See DESIGN.md and REPLAY.md. Raw archives, source/fixture pins, logs and manifests remain internal; compact measurements and evidence hashes are committed. Initial export/ID serialization errors, ambiguous-source rejection and metric-harness concurrency failure are preserved. Intermediate runs are not final acceptance.

## Execution and evidence notes

All four entrypoints report PCS64 and were launched with taskset 0–63. OS samples captured 67 total process threads (including the 64 PCS workers and harness/management threads), affinity 0–63, for T512 32/10 and both 90/17 cases. The OS sampler started after T64 32/10; that case has configuration/command and CPU-usage evidence but no independent OS thread sample. Thread count is not a claim of full 64-core utilization.

Internal evidence contains original successful proof bytes, publications, frozen request/environment/source pins, replay commands, copied file fixtures with checksums and raw success/failure logs. EVIDENCE.sha256 indexes the delivered run evidence; fixture-pins.json omits private paths. Raw data and proofs are not uploaded to Git. Resource release is confirmed separately in delivery after all task work ends.
