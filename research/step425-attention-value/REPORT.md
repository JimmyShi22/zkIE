# Step 4.2.5: Attention × V

The real GPT-2 Block 0 now extends LN1 → fused QKV → scaled score → causal
Softmax with Attention × V. The tested source commit is
cc76fc63b47feab3737f7fe07d890e86849ce4ba, tree
8003366864718b5f6f5a0e63e9ec5ba9a8e7f5c6. The worktree was clean at the
start of the tests; delivery afterward adds only this report, plan, numerical
results and evidence summaries. Baseline: 5877cd7812a82fb82df7241625c61c07e16f537d.
[Design and bounds](DESIGN.md), [reproduction](reproduce.sh),
[FP32 results](fp32-results.json), [FP64 results](float64-results.json),
[test summary](evidence/results.txt), [artifact hashes](evidence/artifacts.sha256).

## Scope and integer guarantee

P is Q20, V is Q24 and the result is the natural Q44 sum. For the frozen
P and signed V bounds, the absolute value of any product is at most 2^47
and any T≤512 partial sum is at most 2^56, strictly below the centered
Goldilocks bound and i64 maximum. V has a 28-bit range proof; P is bounded
by the approved table and its lookup/mask proof. The P claim is linked to
the existing Softmax output commitment, while the contraction and range V
claims join Q and K at the fused QKV producer. See DESIGN.md for the
premises, layout and exact bounds.

The 60-token input selects T64. There are 21,960 valid causal probability
entries, 21,240 future entries and 5,952 padded probability entries. The
output has 46,080 valid values and 3,072 zero padded-row values. The
independent unpadded integer implementation, padded only for comparison,
matched all 49,152 output values. T and the head dimension are independent.

## Same-machine Release comparison

Both rows use the same 60 captured inputs, GPT-2 124M block 0, 12 heads,
Q14 EXP, Q20 probabilities, 16 PCS threads, 16-CPU affinity, and 32-bit
research security / 10-bit proof of work. The first row is the immediately
preceding baseline. Each column is a single run, not a timing distribution.
Peak RSS and CPU cover the complete process including its negative controls.

| Measurement | Baseline | Attention × V |
| --- | ---: | ---: |
| Commit | 0.367389 s | 0.367293 s |
| Inference | 0.226146 s | 0.248891 s |
| Prove | 20.923713 s | 21.361575 s |
| Verify | 0.620861 s | 0.635978 s |
| Prover PCS commitments / openings | 269 / 418 | 274 / 426 |
| Proof size | 9,369,388 B | 9,580,682 B |
| Peak process RSS | 550,068 KiB | 565,028 KiB |
| Process CPU | 672.79% | 669.89% |

Measured Attention × V integer computation took 2.470 ms, tensor product
and V range proving 0.703 s, and their verification 14.898 ms. These node
measurements exclude the additional QKV claim merge and probability
opening, which are included in the overall timings. The committed Softmax
probability is opened once for the consumer; no QKV output opening is
introduced for the V claims. See evidence/results.txt for the logged
counters and timings.

## Accuracy

The native FP32 QKV values were captured in the same GPT-2 forward run as
the input; causal score, Softmax and Attention × V were subsequently run
offline with single-threaded PyTorch CPU. They are not same-pass native
Softmax or Attention × V captures, and no bit-exact claim is made.

For the 46,080 valid output elements, the Q44 result versus this offline
FP32 output had maximum absolute error 0.0017697811, mean 0.0002061853,
P99 0.0007889516 and P99.9 0.0011223561. Against a float64 matrix product
of the *same quantized P and V*, the Q44 result had zero observed error in
this sample; the new operator does not requantize. Against an FP32 matrix
product of those same quantized inputs, the maximum observed difference was
2.2893e-7. These are sample measurements, not universal error bounds.
The separate P comparison and file hashes are in fp32-results.json.

## Validation and limitations

* The real Model entry completed Commit, Inference, Prove and Verify. A
  fresh process loaded the saved publication and verified the saved proof.
* Wrong request length/context/output, bucket/publication, C, EXP, Mask,
  omitted Score, wrong score opening, omitted score range, wrong V view,
  omitted Attention × V, omitted V range, omitted P opening and wrong
  identity were rejected in the exercised negative controls.
* Ordinary Release Workspace regression: 90 groups, 252 passed, 0 failed,
  39 ignored. Ignored historical or external-fixture tests were not counted
  as passed. Debug Workspace test targets compiled; default library check and
  formatting passed. An external consumer was rejected when importing the
  test-only API with default features and compiled with the opt-in feature.
* T16/L16 and T512/L65 committed and inferred. The latter uses the first
  60 captured rows and five zero input rows; a complete T512 proof and
  real 512-token input were not run.
* ProofDAGId changed from
  7d8328b1ba0c445e5ab6faeebe1364f88ff6b5e5d767c7a6e43057b27b9b3063 to
  d198dcc96e0fa0440e5dcd93d9cfed2fdb50160888cab8711a495bf612620e4b.
  Model publication and proof encoding are versioned v2 for the changed
  graph and output; the previous proof format is not claimed compatible.
  Previous and new proof bytes were not cross-verified.
* Initial development encountered an offline Cargo resolution error when a
  command omitted the designated Cargo cache; rerunning with the correct
  environment succeeded. A preliminary small proof test returned
  InvalidParameters because its backend had too few variables; the test was
  changed to a supported rectangular shape and passed. An intermediate
  Model run returned "attention value transcript" at commit because two
  transcript ports were added to one operator; using the existing dependency
  chain fixed the graph, and the final Model run passed.
* Research security parameters are not a production security claim. The
  numerical and proof results apply to the tested configuration and input;
  they do not establish equivalence to native FP32 across all inputs.
