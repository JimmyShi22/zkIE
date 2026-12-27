# Step 4.2.4.2 plan

Start at 57f7beb. Establish a deterministic, enforced error bound for row-shared auxiliary C and the single EXP lookup plus normalization, including fixed-point rounding, masked positions, tail handling, ranges and field capacity. Distinguish permitted quantized outputs from the earlier unique C-selection relation. Do not substitute observations for a guarantee.

Then implement the simplified tensor relation, reuse inference witnesses and shared commitments, freeze per-instance numerical settings, and route execution resources from Engine without a Core default pool. Preserve the established parallel PCS scope and keep the rest serial.

After all changes, run affected tests, Debug and Release workspace test-target builds, and the real 64-token Model at Q10/Q12/Q14 with 16 PCS workers, research security 32 / PoW 10. For each record full Model stages, relation and PCS metrics, accuracy, memory, CPU, independent saved-proof verification and negative controls. Compare with the 57f7beb baseline, document proof version changes and limitations, then submit to the existing PR branch.

Completion evidence and limitations are in `research/step4242-softmax/REPORT.md`. The relation and encoding changed to v2; the prior proof format is intentionally incompatible. Q10/Q12/Q14 full Model and independent verification ran on the same 64-token fixture, with the targeted negative cases documented there. Further operators and dynamic shapes remain outside this step.
