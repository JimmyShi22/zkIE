# Step 4.2.15 round one — static range reuse and square openings

The real L60/T64 Gpt2Block passed C/I/P/V, all 41 proof mutation controls and separate saved-proof verification. All 49,152 output integers (including padding) and frozen intermediate references match 4.2.14 exactly. Source **4d8c1d81e1d0a91d2d171593374881f7674aba9a**, tree **19ef58a139cad7b43037b7920bac5001fe33d7b5**. Report-only follow-up preserves executable source. Base **f8bc895eb239aee716737d17640019d7a7ef5e4b**.

## Result

Same GPT-2 124M Block0 weights/input, 60 active tokens/T64, mixed rounding and precision, Release, CPU0–15, PCS16 otherwise serial, 32-bit research security/10-bit PoW. One final model run; no claim of repeated statistical measurements.

| Metric | 4.2.14 | Round one |
|---|---:|---:|
| Commit s | 1.193475114 | 1.198594659 |
| Inference s | 2.305231686 | 2.266451133 |
| Prove s | 34.824061268 | 30.638634671 |
| Verify s | 1.189682197 | 1.050258981 |
| Proof bytes | 16795158 | 14249400 |
| Normal HWM KiB | 1139932 | 1195300 |
| Dynamic commitments | 459 | 385 |
| Openings | 736 | 626 |
| Range proofs | 109 | 95 |
| Merges | 435 | 379 |
| Static commitments | 34 | 34 |
| Whole test HWM including negative controls KiB | 2245320 | 2285048 |

Prove saves **4.185426597s (12.02%)**. It is **not below 30s** (0.638635s remaining). First-round acceptance is independent of that target; round two follows this commit. Normal HWM increased 55,368KiB (4.86%); no memory improvement is claimed. The whole test (including initialization/negative controls) took 63.321s at 470.6% CPU, not proving-only utilization. Separate verifier took 2.238s including initialization, HWM409,768KiB. T16/L16 and T512/L65 basics took20.938s; neither is a complete proof.

## Changes and measured attribution

See [DESIGN.md](DESIGN.md) for the static integer implications and preserved constraints.

* Softmax removes two covered index ranges and two covered Max input ranges. C/O changes76/104→62/86; inclusive Softmax8.584301→6.383838s; EXP lookup8.421592→6.226287s.
* Each LN drops its statically redundant lower Max. Same-source square input opens once. LN1 C/O120/204→90/158, inclusive4.935058→4.110649s. LN2 relation5.256936→4.413529s. Across the complete model, C−74/O−110/Range−14/Merge−56. Square-specific local metrics confirm output+one input equals two openings; ordinary multiplication remains two input openings.
* Compute-only interval checks avoid discarded bit planes. GELU inference24.943ms→10.777ms, shared Rescale4.761ms→1.177ms, final Rescale14.222ms→1.196ms in these samples. Actual proof-stage ranges remain.
* Legacy Graph research nearest-even/Q8 dependencies require explicit legacy-research. Reduced regression models enable it. Formal default real-Block build excludes them; all-feature Workspace retains regression coverage.

Scope/node CSVs are actual counters and inclusive timers. Nested Range/PCS/Sumcheck timings must not be summed as independent wall time. Some LN deferred events retain their enclosing QKV scope label. Remaining dominant inclusive components are GELU9.742s, Softmax6.384s, LN1 4.111s and LN2 relation4.414s; shared input/final conversion and other upstream relations remain separate.

## Identity, compatibility and numerical scope

Publication definition is v10, proof header v23; square uses a separate domain and optional second-opening encoding. The static LN graph changes DAG identity to `1d69745d79704d31a0ab0c69d312d856c2961cb9d72487ab99dfd252341b0763`. Old4.2.14 proof is explicitly rejected by the new binding/format; archives remain unchanged, not relabelled compatible. This is a proof-structure change, not an integer relation/output change. Ordinary product's two-opening execution is unchanged, while its enclosing serialized structure gains the optional field tag.

Numerical results and Block I/O capacity are inherited only because exact output/stage equality was checked. No new FP32 capture or precision search. Static output bound remains±210054178464 atQ12; sampled range[-288922,436870]. Neither establishes next same-config signed16 input compatibility. No clamp or multilayer work.

## Directory self-check

Before work: reviewed fixed architecture rules, workspace.md and tracked directory inventory. Before submission: all new generic range/product behavior is Core; authenticated Softmax and static LN graph choices are Graph; model edits only bind version/config and test expected format; experiments/reports are Research. No reverse dependency or model-specific Engine dispatch. Existing physical Rust modules retained; no rename changes protocol IDs. Directory inventory updated. Legacy feature gates preserve ordinary production isolation and explicit historical tests. Stale LN2 Floor and GELU nearest-even architecture descriptions now state the actual configured half-offset conversions. No architecture rule change requiring a Gist edit.

Actual test counts, commands, corrected intermediate fixture errors and replay hashes are in [VALIDATION.md](VALIDATION.md). Full proof, public Q12 I/O, publication, binary, pins and raw logs remain in the authorized evidence archive; only compact measurements and checksums are committed. Round two has its own plan/report and must stop for a decision on ambiguous or regressed benefits.
