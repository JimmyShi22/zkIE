# Step 4.2.17.10

Baseline stage .9: 313c9190. Evaluate native domain and actual bit consumers before rollout. Reuse chunk reconstruction with a returned virtual evaluation for producer closure; no intermediate input commitment. Compare real Q/K/V and Rescale columns; retain small row-domain Bit proofs if table setup dominates. Freeze per-instance selection, preserve all intervals and rounding. One final full Model/Workspace gate, independent replay and integer reference after all changes.

Completed on source b0ea8b432d14ac52ac4a6caf9abbaea72d515bb8: large-column
components favor chunks; small-row diagnostic favors Bits and remains Bits.
Final Workspace374/0/57, fmt/Release targets, full real500/T51290/17cap26 and
saved-proof replay passed. P68.065187s, V1.562556s,2,184,058B. See REPORT.md for
the verifier regression, exact coverage and preserved pending human Review.
Report-only delivery follows; no further optimization or merge.
