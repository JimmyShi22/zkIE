# Step 4.2.10.1
Base e01326947af96602175b4cf240369bcb86aee1b5. GELU only.
Compare even H and even correction C. Prefer correction C with native half-table,
reuse authenticated RNE quotient sign bit, and exact bounded saturation.
Keep output integers identical to the prior signed-table implementation.
Run component boundaries and negatives before one final real-model proof,
independent verifier, integer/FP32 comparison and Workspace ordinary regression.
Preserve research security, frozen instance config, explicit variant binding,
three native query chunks and one static table. Report retained PCS and limits.

Final source 70b00985 passed selected full-model and separate-process validation, old integer equality, T16/T512 basics, Workspace314/0/49, Release/default/fmt. See VALIDATION.md.
