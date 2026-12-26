# Step 4.2.7: residual add

Baseline 0b03bcc6027e2f34a762b250c7f518a23ea4c5e0. The actual entry is
Gpt2Block on GPT-2 124M block 0, 60 tokens padded to T64, 12 heads, Q14 EXP,
Q15 probabilities, Q24 V, Q39 context, Q12 projection weights, and Q51
projection and residual output. PCS uses 16 threads; the remaining execution
is serial. Release, research security 32 and PoW 10 are unchanged.

The real-model measurement on the final executable implementation before the
final documentation-only commit is Commit 0.482198 s, Inference 0.317348 s,
Prove 20.385839 s, Verify 0.585 s; the proof contains 8,702,207 bytes. The
Prove PCS counts are 235 commitments and 380 openings. The preceding baseline
reported 20.320 s, 0.585 s, 235/380 and 8,702,347 bytes respectively. These
are single observations, not a statistical performance guarantee. Peak RSS
was 834,840 KiB and process CPU 644.53%, including 16-thread PCS activity.
Residual inference was 0.148 ms and its claim reduction Prove 1.682 ms and
Verify 1.017 ms. The residual adds no dynamic commitment, opening, range proof
or input claim merge: the input is public and directly evaluated at each point.
Existing LN1 input binding and all other claims remain. Timings are nested and
must not be summed as independent protocol costs.

The saved model run matched all 49,152 reference integers (46,080 valid,
3,072 padded), passed independent-process verification, and rejected wrong
input, missing either branch, wrong scale, wrong output, padding, cross-request,
wrong P merge and missing reduction. Existing mask, lookup, range, weights,
bias, precision and claim negatives also ran. T16 and T512 were checked for
construction, commit and inference, not full proofs. See DESIGN.md for the
bound derivation and evidence/bounds.json for the three checked buckets.

Against the same native FP32 capture, valid residual absolute error had maximum
0.0207353, mean 0.000679064, P99 0.00490842, P99.9 0.0115412. Input quantization
and upstream projection comparisons are recorded separately in
 evidence/reference.json; these absolute statistics cannot be subtracted to
attribute error. Integer residual arithmetic is exact at its configured scale;
the small floating comparison residual in the JSON is floating conversion,
not an integer rounding operation. Sample errors are not global guarantees.

The evidence scripts require the licensed/captured fixture paths and a test
machine with the indicated execution configuration. Raw model logs, saved proof,
commitment, request identity, reference output and checksums are retained at
the authorized evidence location; they are not bundled into this repository.
Final regression logs record the exact source commit and tree separately.
