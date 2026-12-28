# Step 4.2.17.1 — request-wide PCS opening batches

Base: 6b807b682a28adfe4e433b44c19a12ad831a93ca. Tested source: b973fa208c95adb8241eb17561bdc2ee5b56332d; tree: 29907b1384b13d9175c7d38a6f4ba77fc92e9fbe.
Subsequent evidence/documentation commits do not change executable source. Same PR #56, no merge. Natural Score human-review item remains independent.

Four final real Model runs and independent saved-proof replays passed. Integer relations, inputs/weights, precision, rounding, masks, padding and independent buckets are unchanged. The receipt transcript and physical grouping are explicitly versioned: Block wire v31, model definition v18, native-batches-v3 DAG salt. Prior wire bytes need the archived verifier; no wire compatibility is claimed.

## Three-version measurements

Same authorized machine, Release, CPU0–63, PCS64, other compute serial; L60/T64 and L500/T512. Fixed backend targets 32/10 and 90/17 are not whole-system security claims. Each complete case is one sample. Physical cap20 is retained for 32/10; cap23 selected for 90/17 from the fixed-workload local measurements. No PoW budget was lowered or auto-adjusted.

| Case | Version | Commit s | Inference s | Prove s | Verify s | Proof bytes | Normal HWM KiB |
|---|---|---:|---:|---:|---:|---:|---:|
| T64 32/10 | PR55 | — | — | 15.013254 | 0.844199 | 10,327,560 | 1,080,352 |
| T64 32/10 | 4.2.17 | 0.697411 | 2.382107 | 18.282468 | 0.933336 | 9,345,995 | 2,557,840 |
| T64 32/10 | 4.2.17.1 | 0.694078 | 2.262828 | 15.016564 | 0.608732 | 5,538,854 | 2,452,480 |
| T512 32/10 | PR55 | — | — | 176.328272 | 2.172894 | 25,042,207 | 10,244,952 |
| T512 32/10 | 4.2.17 | 0.755991 | 18.587218 | 173.881060 | 2.549268 | 22,054,180 | 22,967,444 |
| T512 32/10 | 4.2.17.1 | 0.752893 | 17.493437 | 163.854398 | 2.059934 | 16,737,788 | 20,487,340 |
| T64 90/17 | PR55 | — | — | 287.273308 | 1.724949 | 25,806,216 | 1,088,836 |
| T64 90/17 | 4.2.17 | 0.697666 | 2.371265 | 241.692334 | 1.881898 | 23,660,611 | 2,547,600 |
| T64 90/17 | 4.2.17.1 | 0.694807 | 2.194658 | 124.327881 | 0.908055 | 12,474,060 | 2,591,372 |
| T512 90/17 | PR55 | — | — | 622.789879 | 4.371415 | 65,811,583 | 10,281,572 |
| T512 90/17 | 4.2.17 | 0.753122 | 17.226775 | 570.383403 | 4.638410 | 57,546,388 | 22,969,200 |
| T512 90/17 | 4.2.17.1 | 0.755673 | 17.100733 | 338.986900 | 3.235738 | 22,339,059 | 23,479,728 |

three-version-comparison.csv supplies full C/I/P/V, PCS, Range, Sumcheck, Merge and memory comparisons.

PR55 complete metrics remain in research/step4216-pcs64-whir/REPORT.md; a dash above means not transcribed, not unmeasured.

| Case | Static C | Dynamic C | Native O | Range count/s | Linear+product Sumcheck count/s | Merge count/s | PCS C/O s | Whole HWM KiB | Test CPU % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T64 32/10 | 34 | 226 | 243 | 92/8.618 | 549/1.858 | 302/1.387 | 2.738/5.087 | 3,449,912 | 730.2 |
| T512 32/10 | 32 | 560 | 500 | 92/105.973 | 1110/24.563 | 583/18.128 | 31.189/45.770 | 20,487,340 | 901.5 |
| T64 90/17 | 34 | 212 | 231 | 92/8.822 | 549/1.865 | 302/1.378 | 2.873/114.192 | 3,127,080 | 261.7 |
| T512 90/17 | 32 | 253 | 266 | 92/111.875 | 1110/24.669 | 583/18.283 | 35.800/214.453 | 23,479,728 | 582.5 |

CPU100% is one core. Whole-process CPU/HWM includes reference and negative controls; normal HWM is sampled after Verify before controls. PCS timings are nested inside relations: do not sum inclusive totals. Thread/affinity observations remain in the internal process-samples log.

## Grouping and complete opening obligations

| Case | Table instances | Named IDs | Ready groups/tables | Receipt occurrences | Unique requests | Native batches | Immediate O | Registry reuse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T64 32/10 | 353 | 45 | 114/241 | 603 | 588 | 243 | 0 | 0 |
| T512 32/10 | 634 | 100 | 448/522 | 882 | 866 | 500 | 0 | 0 |
| T64 90/17 | 353 | 45 | 100/241 | 603 | 588 | 231 | 0 | 0 |
| T512 90/17 | 634 | 100 | 141/522 | 882 | 866 | 266 | 0 | 0 |

Opening obligation counts are preserved: T64 has603=397 former immediate+206 former terminal occurrences; T512 has882=464+418. All source occurrences remain in the bound ledger, while physical repeated-point requests reduce to588/866.

Table instances are measured physical groups expanded by membership, not a claim that every legacy DataNode has a canonical ID. Receipt source occurrences remain bound even when identical table/point/value requests share a physical opening. Different origins are not discarded. terminal-layouts.csv records every group/domain/native shape/padding/request count; pcs-domains.csv records physical commit/open domains. Single-table groups with requests>1 are native multipoint groups; multi-table group counts are explicit. A complete per-table point histogram and all canonical Graph IDs are not exported by the current counters; no unobserved IDs are invented.

Old T512 464 immediate openings were reproduced with only observer instrumentation on base6b807b68. They total 16.342894073 seconds in that audit run. The source/trigger/domain/count/time table is immediate-opening-attribution.json, with the observer patch hash in the evidence manifest. Serialization and append/challenge barriers describe the old implementation trigger, not proof that authentication must physically execute there. The new path still binds the complete statement at each opening event, before subsequent challenges and parent serialization; final native authentication is mandatory before acceptance. DESIGN.md states the reasoning and its limits.

## Local stacking experiments

stacking-results.json contains all26 experiments: caps20/22/23/24/25/26, native20 and native22, both backend targets, an actual physical26 run and non-power-of-two padding. It records supported backend parameters, actual required PoW, physical domains, C/O/V time, bytes, RSS and padding. Workload is eight tables per native family; cap26 does not imply a26-domain unless enough tables exist. The explicit16×2^22 run reaches2^26; the5×2^20 run tests padded2^23. The synthetic PCS tables exercise Range-sized domains, not a standalone semantic Range-Proof benchmark; actual Range witnesses at these domains are covered by the real Model runs. These component data are not model performance predictions.

At32/10 larger grouping shrinks proofs but can slow commitment/opening and increase RSS; retain20. At90/17 cap23 reduces repeated PoW overhead in the fixed workloads; larger caps did not clearly improve the large-native case. Keep policy configurable rather than force one root. Native tensors exceeding the cap are never truncated. Grouping policy is bound to model/DAG; PCS worker count is independent.

## Operator timing (inclusive seconds)

| Operation | T64 32/10 | T512 32/10 | T64 90/17 | T512 90/17 |
|---|---:|---:|---:|---:|
| LN1 within QKV | 0.954645 | 7.131147 | 0.949497 | 7.438465 |
| QKV incl LN1 | 0.985358 | 7.169069 | 0.979692 | 7.475509 |
| Score incl QKV | 1.757273 | 13.116433 | 1.745293 | 13.724754 |
| Softmax local | 1.093259 | 53.143254 | 1.164863 | 54.500635 |
| Attention x V | 0.367362 | 2.953176 | 0.378366 | 3.237177 |
| Output projection | 0.095355 | 0.771785 | 0.090109 | 0.745183 |
| LN2/shared rescale | 1.791326 | 11.821011 | 1.786043 | 14.206530 |
| MLP first Linear | 0.033494 | 0.043848 | 0.035723 | 0.040959 |
| GELU | 3.968721 | 30.611649 | 4.019211 | 32.197159 |
| MLP output Linear | 0.033896 | 0.051180 | 0.032697 | 0.052479 |
| Block output | 0.660489 | 5.212357 | 0.752869 | 5.397702 |
| Global native batches | 5.138571 | 46.037827 | 114.246188 | 214.793812 |

Opening work moved from local relations to the final batch timer; lower local time is not independently additive savings. Scoped verifier and relation metrics remain in measurements.json.

## Memory and ownership

| Case | Registry copy bytes | Native ProverData clone count/s | Half-size evaluation fold count/s | Old → new normal HWM KiB |
|---|---:|---:|---:|---:|
| T64 32/10 | 81,362,944 | 34/0.034485 | 603/0.142162 | 2,557,840 → 2,452,480 |
| T512 32/10 | 640,679,936 | 32/0.040262 | 882/1.435671 | 22,967,444 → 20,487,340 |
| T64 90/17 | 81,362,944 | 34/0.034387 | 603/0.147522 | 2,547,600 → 2,591,372 |
| T512 90/17 | 640,679,936 | 32/0.040776 | 882/1.453533 | 22,969,200 → 23,479,728 |

The previous engine retained request-lifetime ProverData, including entries whose serialization barrier had materialized their openings. This is a concrete ownership cause of the prior9.77→21.90GiB rise, not a measured allocation-by-allocation attribution. New named registration hashes by streaming, copies only a new source once and moves its buffer into commitment; evaluation folds allocate half a tensor rather than clone all of it. Native opening still clones when other Arc owners retain backend data. Complete receipt batching retains more roots until finalization; measured HWM above includes that cost. The evaluation metric now includes the first pair-fold allocation and arithmetic, whereas the old metric covered the full-table copy; its timer is not a pure memcpy comparison. Registry byte counts do not measure every backend allocation. No zero-copy or complete memory optimization claim is made.

## Validation

- Final frozen-source Workspace: 351 passed, 0 failed, 53 explicitly ignored, 114 test/doc-test targets. Existing ignored long tests were not reclassified.
- Four real Gpt2Block C/I/P/V runs, four separate saved-proof replays, fixed integer intermediate/final/padding checks and existing negative controls passed.
- Targeted Engine tests cover wrong receipt bytes, old inline opening substitution, wrong point/value, missing final batch, cross-request reuse, logical-source conflict, heterogeneous layouts and live-context finalization. LogUp heterogeneous and endpoint tests passed.
- Initial command used the nonexistent test target logup_indexed and exited101; corrected logup_tensor ran4passed/1existingignored. Earlier tests expecting old transcript bytes failed before assertions were updated for the explicitly versioned behavior. Both logs retained.
- The first90/17 T64 attempt inherited the T512 ZKIE_BLOCK_INPUT in the shell driver and failed before Prove (both arrays196608 elements, but input data differed). Reconstructed environment diff isolates that input variable; the reference checksum was correct. Explicit per-case frozen environment variables corrected the driver; no source change or weakened assertion. Error evidence retained.
- Saved-proof negative replay with cap22 against cap20 publication rejected with "bucket publication identity"; old v30 wire rejected with "bucket proof version". These expected-rejection commands exit101 and are separate from passing acceptance runs. Relocated self-contained T51290/17 archive replay also passed.
- fmt and default-feature Release build passed. All final logs correspond to the tested source SHA above; later changes only documentation/evidence.

## Architecture audit and remaining work

Core owns backend layouts and bound receipts; Engine owns request collection, named registry, policy and finalization; Models supply frozen policy through existing execution resources. No new Node preparation API, DAG scheduler, operator parallelism, numeric relation or reverse dependency. Research-only stacking example is feature-gated outside production exports; Rust modules and physical paths match and directory inventory is updated.

Named registration now includes Range and heterogeneous LogUp multiplicity/inverse witnesses. Query/table inverse tables are ready only after their original challenges and can share a physical group when the configured domain permits. Static publication handles remain separately authenticated and reused. No table-content hash is used as logical identity; hashes only detect conflicting values for the same declared source.

Not completed: universal compile-time PolynomialID coverage for every legacy Graph/static adapter; accumulation of ready data across synchronous commit calls that already returned a physical root; replacement of committed-input Merge Sumchecks; exhaustive allocation-byte attribution. These are explicit remaining items, not reported as globally solved. Existing committed merges may carry relation/challenge obligations, so they were retained; Virtual Claim reductions remain intact. The request-wide opening aggregation is complete for exercised managed Model paths, but that is distinct from globally optimal commitment grouping. Thread-safe registry operations are tested; no concurrent operator scheduler is introduced.

Keep this candidate for Jimmy Review. Backend targets do not establish whole-system security. Prior Natural Score review remains pending. See DESIGN.md, REPLAY.md and EVIDENCE.sha256; raw proofs, public inputs/outputs, pins and logs remain internal.
