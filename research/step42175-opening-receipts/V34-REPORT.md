# v34 test adaptation and fixed-configuration benchmarks

2026-12-29. Both requested L500/T512 runs and independent saved-proof replays passed. The only Rust change is the existing Engine test's use of the explicit legacy archive decoder. **Receipt-binding human Review remains pending. These ordinary functional tests and measurements do not establish a cryptographic binding or system-security conclusion. PR #56 remains Draft, not approved for merge.**

## Source and scope

Tested commit: `b67bc84428bb9d9e2f5852a7a79287d3d2d89605`; tree: `390645d073d7482630031a444f4c2a4a57170b4c`. Production implementation is byte-identical to v34 `8f2d77d0c86469d94bb2a10aeab58bac6f3c52ef`: no production Core/Graph/Engine/Model, Cargo configuration, protocol, calculation, rounding or default parameter change. The final report commit follows this tested commit and contains documentation/data only.

`crates/zkie-engine/tests/pcs_terminal.rs` now asserts that ordinary decoding rejects legacy bytes, decodes those bytes only inside `with_legacy_opening_decoding`, and checks that ordinary decoding still rejects them after leaving that scope. Existing round-trip, challenge-value comparisons, final-batch checks and all five existing rejection cases remain intact. No assertion was removed, weakened or ignored. This adapts the test to the already shipped v34 format isolation; it is not a new binding assessment. The original failure is preserved in [V34-BENCHMARK-STATUS.md](V34-BENCHMARK-STATUS.md).

Gist v1.6 revision `652088e0d25cb87623e2688a5bf69d307acbcc7f`, §2.2, workspace architecture, directory inventory and development guide were checked. Test code remains in Engine tests; reports/data remain in Research. No production module or architecture changed. The directory inventory includes the new records. No Gist change was needed.

## Actual validation

| Check | Result | Wall seconds |
|---|---|---:|
| fmt --check | exit0 | 0.887187 |
| Engine pcs_terminal, research-benchmarks feature | 8 passed, 0 failed | 7.022087 |
| Full Workspace, all features, Release, one test thread | 368 passed, 0 failed, 53 existing ignored; 117 result summaries | 133.673265 |
| Default-feature Workspace Release test targets, --no-run | exit0 | 29.932320 |
| cap26/17 complete Model and existing controls | exit0 | 284.775544 |
| cap26/17 separate-process saved-proof replay | exit0 | 3.658417 |
| cap30/28 complete Model and existing controls | exit0 | 502.676663 |
| cap30/28 separate-process saved-proof replay | exit0 | 5.353893 |

Compilation is not counted as executed tests. The two explicit real-model tests are ignored tests selected separately after Workspace passed; the 53 Workspace ignored cases were not generally enabled. No Debug build, new binding analysis, new negative-test design or additional model experiment was performed.

Both runs used the same executable SHA256 `b342a33bbb935dbfa9846b34cbf898059bce45cc3286d2d45cdb0e1dd20906cf`. Actual Model entry: `Gpt2Block`, exercised by `real_60_independent_bucket_model` with runtime length500/bucket512, followed by `independent_bucket_saved_proof_verifier` in a separate process. The historical test name does not mean 60 tokens were used.

Both logs contain exact intermediate reference matches for LN1, QKV, Score, Probability, Context, Residual, shared Q12, LN2, c_fc, c_proj and MLP Q12; the GELU comparison covers 1,572,864 elements. Final Q12 output is compared element-by-element with the frozen reference, including all 393,216 entries. The existing test checks zero padding and rejects changed input/output/length/padding. All 41 existing proof mutation controls and existing rounding, table/configuration, weights and PCS parameter checks passed. These are regression results, not an exhaustive assurance claim. See [functional-checks.csv](v34-results/functional-checks.csv).

Each case rechecked all 58 existing fixture pins. Inputs, weights, precision, Mask/Padding and integer reference files are unchanged. Old v32/v33 headers remain rejected by the production v34 reader, as covered by the existing format tests; no old full-model proof was newly accepted through the v34 entry. Historical archive data remain separate. No new old-proof replay experiment was run.

## Complete Model measurements

Real GPT-2 124M Block0, L500/T512, backend target90, CPU0–63, PCS64, existing parallel grinding, other computation serial, Release. Target90 is a backend configuration, not a claim of whole-system security. No defaults changed. Each new row is one measurement, not a statistical average.

| Case | Commit s | Inference s | Prove s | Verify s | Proof bytes | Normal peak KiB |
|---|---:|---:|---:|---:|---:|---:|
| 4.2.17.4 historical cap26/17, serial grinding baseline | 1.582124 | 18.850331 | 246.842945 | 1.547260 | 5,612,736 | 26,152,924 |
| v34 cap26/17, parallel grinding | 1.579028 | 17.599500 | 223.401562 | 1.517275 | 3,867,994 | 26,166,820 |
| 4.2.17.4 cap30/28, parallel grinding | 1.589705 | 17.495738 | 435.928384 | 3.326601 | 16,492,581 | 52,851,608 |
| v34 cap30/28, parallel grinding | 1.586506 | 18.634006 | 430.240118 | 3.207708 | 7,786,719 | 52,851,680 |

Historical source/data are in [4.2.17.4 REPORT](../step42174-capacity-pow/REPORT.md) and its CSVs. cap26's historical runtime comparison includes a grinding-execution difference, so its 23.441383s reduction cannot be attributed solely to serialization. cap30's 5.688266s reduction is a single sample with stochastic grinding; it is not an isolated causal speedup measurement. No same-executable pre-change baseline was newly run.

| v34 case | Static / dynamic physical C | Static / dynamic physical O | Static C s | Dynamic C s | Static native O s | Dynamic native O s | Core O s, inclusive | PoW calls / wall s |
|---|---|---|---:|---:|---:|---:|---:|---|
| cap26/17 | 1 / 11 | 1 / 11 | 0.909969 | 39.073508 | 1.735890 | 75.175151 | 76.903949 | 223 / 0.527820 |
| cap30/28 | 1 / 1 | 1 / 1 | 0.901520 | 71.392418 | 78.957712 | 168.582777 | 247.533673 | 44 / 108.934030 |

Historical cap26 static/dynamic C were 1/11, Opening total12, static C0.916032s, dynamic C39.364461s, Core O100.274503s; no separate historical serial PoW measurement is available. Historical cap30 C1/1 and O1/1, static C0.915556s, dynamic C73.462367s, Core O251.382798s, PoW44 calls/111.378942s. Counts therefore remain unchanged.

Opening includes grinding; PoW is not an additional term to add. Native scope timers enclose different boundaries than Core timers. Range, Merge, Sumcheck and operator timers also overlap and must not be summed as disjoint costs. Both cases retain32 static and626 dynamic logical polynomials,866 requests, zero immediate openings and one dynamic seal. Physical roots/opening groups are reported separately. Full precision data: [model-results](v34-results/model-results.csv), [metrics](v34-results/metrics.csv), [opening-scopes](v34-results/opening-scopes.csv), [node-timings](v34-results/node-timings.csv), [protocol-scopes](v34-results/protocol-scopes.csv).

| Case | Range count / s | Merge count / s | Whole test peak KiB, including controls | Whole-test CPU % |
|---|---|---|---:|---:|
| cap26/17 | 92 / 84.054546 | 583 / 18.275253 | 26,166,820 | 782.47 |
| cap30/28 | 92 / 85.853649 | 583 / 18.467480 | 52,851,680 | 2057.48 |

Normal HWM is sampled after Verify and before controls; whole-test HWM includes controls and happened to equal it in both runs. CPU percentages use100% per core and describe the full test, not exclusively grinding. Replay whole-process peak RSS was947,052 and1,933,296KiB, respectively; replay wall time includes loading/setup and is not a verifier-only timer.

| Scope | Native elements | Physical elements | Physical variables | Padding fraction |
|---|---:|---:|---|---:|
| Static, both | 11,840,512 | 16,777,216 | 24 | 29.425049% |
| cap26 dynamic | 675,955,712 | 679,477,248 | 23 + ten groups of26 | 0.518271% |
| cap30 dynamic | 675,955,712 | 1,073,741,824 | 30 | 37.046719% |

These physical layouts match the historical layout totals. Logical table shapes and requests per actual group are retained in [opening-layouts.csv](v34-results/opening-layouts.csv). This is PCS layout padding, distinct from the12 padded tokens.

## Disjoint serialization accounting

The existing serializer audit counts the actual saved Model proof, including framing, and the test asserts that category sum equals `bytes.len()`. The archive check independently compares that sum with `proof.bin` file length. `opening_receipt` in the existing metric field is labeled Opening Marker below for v34. Categories are serialized-object attribution, not protocol timing or counts of mathematical obligations. Nested Sumcheck bytes are excluded from the enclosing Range/GKR categories. PCS Batch Proof is the audit category, not the separately serialized Engine Vec framing statistic.

| Category | cap26 bytes | cap26 % | cap30 bytes | cap30 % |
|---|---:|---:|---:|---:|
| PCS Batch Proof | 1,740,592 | 44.999863 | 304,345 | 3.908514 |
| Opening Marker | 3,464 | 0.089555 | 3,464 | 0.044486 |
| Sumcheck | 829,728 | 21.451119 | 829,728 | 10.655682 |
| GKR | 44,656 | 1.154500 | 44,656 | 0.573489 |
| Range Proof | 749,646 | 19.380744 | 5,172,078 | 66.421788 |
| Other | 499,908 | 12.924219 | 1,432,448 | 18.396041 |
| **Exact byte sum / actual file** | **3,867,994** | **100** | **7,786,719** | **100** |

Rounded displayed percentages may not sum exactly to100; integer byte sums do. Machine-readable values: [serialization-bytes.csv](v34-results/serialization-bytes.csv).

The retained historical cap30 audit partitions16,492,581B as PCS305,881 + Receipt8,707,800 + Sumcheck829,728 + GKR44,656 + Range5,172,078 + Other1,432,438. The receipt category was52.8% of that file, its largest category. Current markers are3,464B, a reduction of8,704,336B in that category. Total file reduction is8,705,862B (52.786535%): the additional difference is PCS−1,536B and Other+10B; neither is counted as removed receipt bytes. The current cap30 file is still dominated by Range serialization (66.42%); this run does not optimize or further analyze it. cap26's whole-file reduction versus the historical baseline is1,744,742B (31.085410%); no newly measured old cap26 category partition is claimed.

## Evidence, reproduction and resource status

Internal archive label: `zkie-step42175-v34-adapt-evidence`. It retains raw command/exit/time logs, frozen-source metadata, both saved proofs, public commitments and IDs, Q12 public input/output, explicit length500/bucket512, case env scripts, fixture pins, executable hash and SHA256 manifests. Large proofs, weights and raw private paths are not uploaded. [replay-artifacts.json](v34-results/replay-artifacts.json) identifies the retained files; [EVIDENCE.sha256](v34-results/EVIDENCE.sha256) hashes raw evidence by relative name. No evidence from the failed run or older candidate was overwritten.

Use the existing fixture cache and archived env.sh for each case on an authorized test machine. `EVIDENCE` below denotes that archive root; set the recorded toolchain/Cargo cache/target environment as retained in env.sh. Run from the exact tested checkout:

```sh
cargo fmt --all -- --check
taskset -c 0-63 cargo test --release --locked --offline -p zkie-engine --features research-benchmarks --test pcs_terminal -- --test-threads=1
taskset -c 0-63 cargo test --workspace --all-features --release --locked --offline -- --test-threads=1
taskset -c 0-63 cargo test --workspace --release --no-run --locked --offline

# In order: final512-cap26-90-17, then final512-cap30-90-28.
. "$EVIDENCE/$CASE/env.sh"
taskset -c 0-63 cargo test --release --locked --offline -p zkie-gpt2-124m-block --all-features --test causal_softmax_model real_60_independent_bucket_model -- --exact --ignored --nocapture
# Separate process; loads the saved proof/publication, does not regenerate it.
taskset -c 0-63 cargo test --release --locked --offline -p zkie-gpt2-124m-block --all-features --test causal_softmax_model independent_bucket_saved_proof_verifier -- --exact --ignored --nocapture
```

The runner used40-minute per-model and15-minute replay guards plus a180GiB address-space limit within the192GiB manager allowance. Neither guard fired. Manager granted the independent lease at16:32:23 +08:00, then explicitly confirmed **RELEASED** around17:07 after independently checking no task processes remained; archives were preserved. The tested remote checkout was clean atb67bc844. Final documentation and normal Git push take place on the Mac after resource release.

Remaining: human receipt-binding Review and acceptance of the overall research candidate are unresolved. No claim is made about exhaustive correctness, whole-system security, performance variance across repeated runs, or unrequested configurations. No production decoder relaxation, protocol change, default change, additional optimization or merge is part of this delivery.
