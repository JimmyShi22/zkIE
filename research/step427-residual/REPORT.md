# Step 4.2.7: residual add

Baseline 0b03bcc6027e2f34a762b250c7f518a23ea4c5e0. The actual entry is
Gpt2Block on GPT-2 124M block 0, 60 tokens padded to T64, 12 heads, Q14 EXP,
Q15 probabilities, Q24 V, Q39 context, Q12 projection weights, and Q51
projection and residual output. PCS uses 16 threads; the remaining execution
is serial. Release, research security 32 and PoW 10 are unchanged.

The real-model measurement on the final executable implementation before the
final documentation-only commit is Commit 0.479371 s, Inference 0.322309 s,
Prove 20.229044 s, Verify 0.585282 s; the proof contains 8,702,207 bytes. The
Prove PCS counts are 235 commitments and 380 openings. The preceding baseline
reported 20.320 s, 0.585 s, 235/380 and 8,702,347 bytes respectively. These
are single observations, not a statistical performance guarantee. Peak RSS
was 881,252 KiB and process CPU 647.45%, including 16-thread PCS activity.
Residual inference was 0.130 ms and its claim reduction Prove 1.682 ms and
Verify 1.042 ms. The residual adds no dynamic commitment, opening, range proof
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

Final validation executed on source commit 9e463d4ec47e0bfe466f46812d171a67118bb8cd
(tree b3ddabaf5ed9b02c169f65a6d75b19c9dfbde6be); the subsequent evidence-only
commit changes no executable code, dependencies, or test targets. The complete
Workspace regular run reported 93 suites, 275 passed, 0 failed, 43 ignored;
the ignored tests retain their existing status. Debug test compilation, Release
workspace test-target compilation and formatting passed. The saved proof SHA256
is 363048026944bbd3171b4fc429bb6f6d7dd5dc6e0548d32db362b3c899e88ffb;
the workspace log SHA256 is
b4f34b12633d1121fd29fe054ce4ddd9fefd6347294b7f4edb42ef44be4f5ec4.
The final proof DAG identity is
c5f6e718c23c47fba9f791e033792037daa1283111429fc34cd1c9b6d97b31b0.
The new request and proof version intentionally differ from the prior baseline;
old proof cross-verification has not been performed.
