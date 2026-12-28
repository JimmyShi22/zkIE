# Step 4.2.16: joint Softmax chunk investigation

Baseline: 14ab7e9907934740713daf51fcb698eacfac7cee. Preserve the existing
production relation unless a complete binding and measured benefit are shown.

1. Compare independently implemented packed-query layouts for remainder,
   clipped index and tail; calculate fixed-table and padded query domains.
2. Check reconstruction, clipping, rounding, endpoint, row broadcasting and
   field capacity at boundaries; distinguish physical query/table costs from
   conceptual shared decomposition. Benchmark actual proof components and
   account separately for any missing binding obligations.
3. Keep the existing production path if a candidate lacks a complete
   authenticated relation or does not beat the current path. Run the final
   real T64/T512 model and saved-proof replay once on the chosen source.
4. Follow workspace/development/directory rules; document the exact sources,
   measured scope, baseline, final source, independent tests and limitations.

The measured packed-query probe is incomplete and slower in the conservative
class-bound experiment. Retain the existing production relation. The final
T64/T512 full-model regression is run on the frozen research-source checkpoint;
the report-only completion commit records its results and evidence hashes.

Final frozen-source Workspace, T64/T512 Model and saved-proof independent
replays passed; see REPORT.md. The measured probe remains research-only and
does not close all claims. Further alternatives require a separately
justified, fully bound implementation and comparable measurement.
