# Two-query joint proof: proposed next step

This is a design, not an implemented or validated proof.

For two causal query rows, concatenate the two 256-key score vectors into a
512-element column. The query values and prefix masks are public; the
duplicated static key and V representations are fixed and committed. Prove
the score and masking relations once over the combined column, not as two
independent complete Model proofs. Commit the combined masked score and each
256-element row projection before challenges. For each row, authenticate
consistency at one common random 8-dimensional point: open the row commitment
at r and the combined commitment at (r, row_bit). Both opening transcripts
must bind the same complete model statement and all static/dynamic commitments
before the challenge. Their evaluations must match.

One combined Model proof can then include two row-specific Softmax reductions
and two dot-product reductions, reusing the one approved table and V static
commitments. The row reductions are not separate full Model proofs: their input
claims derive from the single combined score relation. The complete output,
query vector, masks, both row projections, all dynamic C/Z/T/Y commitments,
graph/port configuration and static roots must be bound before dependent
challenges. A single request context contains both rows' non-challenge
witnesses. Verifier-owned root equality and the cross-dimension links close
all claims; merely concatenating two existing per-row proofs is insufficient.

The existing product/affine research components are fixed to 256 entries and
must first support the larger domain. The 256-entry EXP table remains under
the 8-variable backend; the combined score backend uses 9 variables. The
cross-dimension opening protocol and transcript binding require explicit
implementation and review. Tests must include swapping rows or projections,
altering one mask/output, a one-row-only proof, independent integer reference,
both table branches, empty/invalid prefixes and no-wrap bounds. Performance,
proof size, memory and FP32 quality must be measured on this joint execution.
