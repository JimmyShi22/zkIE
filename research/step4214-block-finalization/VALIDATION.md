# Actual validation

Measured source e8eaeb7e894728f211111d929a71f6df13f3b8bc; tree 2a1e15b883d64038abc7f45d6d3d01a4a4093eff. Final report-only changes retain the exact executable source.

| Check | Actual result |
|---|---|
| Release/all-features Workspace ordinary runtime | 319 passed, 0 failed, 51 explicitly ignored; 103 harness summaries including empty/doc harnesses; exit 0 |
| Real60/T64 full Model and controls | 1 passed; exit 0 |
| Separate saved-proof verifier process | 1 passed; exit 0 |
| T16/L16 and T512/L65 basics | 1 passed; both Commit/Inference/padding; no full proof; exit 0 |
| Debug/all-features test targets | compile passed, exit 0; not Debug runtime |
| Release/default-feature test targets | compile passed, exit 0 |
| fmt | passed, exit 0 |
| Floor implication targeted unit | 1 passed, 0 failed; also covered in final Workspace |

All 49,152 final output integers including padding and intermediate shared/LN2/c_fc/c_proj/MLP-Q12 tensors match the independent oracle; GELU matches 196,608 integers. Full model test includes 41 proof mutation controls, six instance-rounding publication mutations, layer identity, request/input/output/length/padding/shared-branch and precision/static-data rejection. Previous uniform-half-offset proof is rejected against the new model publication. Old RNE archive remains unchanged; its historical format rejection is not rerun as a separate ignored test this round.

No ordinary test was converted to ignored. The 51 historical external-artifact/long tests are not implicitly claimed run: only the three explicitly listed ignored final entrypoints were additionally executed. Optional peer-config paths were not set. Warnings remain in build logs. Earlier compilation failures (missing explicit configuration arguments, renamed accessors and borrow lifetimes) are retained as intermediate logs, then corrected; they are not final failures.

Only the mixed policy received a new full proof. No new proof was run for four-policy numerical attribution or maximum-coordinate analysis. Model timing ran separately from Workspace/build activity. Runtime was 87.934s for the ordinary Workspace command (includes incremental build); compilation-only commands were 26.616s Debug and 46.777s Release/default. These are command durations, not protocol benchmarks.
