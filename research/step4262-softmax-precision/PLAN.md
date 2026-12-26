# Step 4.2.6.2 plan

Baseline: 98a98b76ef9268ae84fd984ca839cb775a9315c8.

1. Derive bucket-specific normalization and field-capacity conditions; generate
   each Q14-input EXP table directly at its intended output precision.
2. Compare Q10–Q18 and Q20 numerically using the same captured GPT-2 scores,
   values, output weights, and native FP32 outputs. Distinguish observed error
   from enforced bounds and preserve failed candidates.
3. Freeze supported per-instance settings, bind tables and numerical rules to
   model identity and ProofDAGId, and reject unsupported configurations.
4. For safe candidates run the actual model entry point, independent integer
   reference and saved-proof verification, negative cases, workspace tests,
   and same-machine measurements. Record precise tested source and limits.

Numerical comparison and the Q10–Q15 full-model measurement are recorded in
[REPORT.md](REPORT.md), with per-bucket limits and the unsupported Q16 and
Q10/T512 cases. Final source validation and raw proof/log retention use
[final_validation.sh](final_validation.sh); subsequent Residual and LN2 work
are outside this step. Review the chosen precision against independent inputs
and an agreed quality criterion before treating it as a general deployment
choice.
