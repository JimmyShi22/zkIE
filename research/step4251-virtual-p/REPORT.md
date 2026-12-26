# Step 4.2.5.1: virtual Softmax probability claim

The production GPT-2 Block routes the two P claims from Attention×V and row
normalization through one generic multipoint merge, then reduces the merged
claim through P = E × M. E is bound to the EXP lookup and M to the causal
mask. The full Block does not independently commit or open P; P remains
available in the inference/proving witness. The standalone component test
interface still commits its public P output. See [design](DESIGN.md) and
[reproduction](reproduce.sh).

The tested executable source was commit
`12461efa5dcd9784ca3726657d5add9ca80daec6`, tree
`d3075545d447143ce8062fa55c9d8512f2fbf69e`, based on
`67864ca990dddba6ffb7b8f0866db279eafd70f5`. The following delivery commit
only adds this report and evidence summaries. The source worktree was clean
when the test run started. Its [hash list](evidence/artifacts.sha256) covers
saved data and logs; large data and full logs are retained separately. Inputs,
reference programs, scripts and checksums permit reproduction when the real
fixture data are available.

## Same-machine results

Both columns are one Release run of real GPT-2 124M block 0 with the same
60-token input, T64, 12 heads, Q51 score, Q14 EXP, Q20 P, Q24 V, Q44 output,
16 PCS threads, 16-CPU affinity, and 32-bit research security / 10-bit PoW.
Peak RSS and CPU cover the full measured test process, including its negative
controls. These are single measurements, not a timing distribution.

| Metric | Baseline | Virtual P |
|---|---:|---:|
| Commit | 0.367293 s | 0.368208 s |
| Inference | 0.248891 s | 0.243672 s |
| Prove | 21.361575 s | 21.582162 s |
| Verify | 0.635978 s | 0.629389 s |
| Prover PCS commitments | 274 | 273 |
| Prover PCS openings | 426 | 423 |
| Merge proofs / product sumchecks | 233 / 415 | 234 / 416 |
| Proof size | 9,580,682 B | 9,516,613 B |
| Peak process RSS | 565,028 KiB | 592,408 KiB |
| Process CPU | 669.89% | 638.80% |

The one additional merge combines two P claims into one; one pointwise
product reduction then routes it to E/M. Source-path inspection confirms no P
commit/open call in the full Block, and measured total PCS counts fell by one
commitment and three openings. There is no per-DataNode PCS counter in this
run, so the per-P attribution combines the actual executed path with global
counters rather than a separate per-object event trace. The 1.0% Prove increase
and 4.8% peak RSS increase are single-run observations, not proof of a stable
performance change. Softmax proving was 13.747 s, including 0.117 s for
normalization and P routing; Attention×V proving was 0.696 s. The aggregate
merge counter includes all graph merges, not just P.

## Validation and limits

- `cargo fmt --all -- --check`, default library check and Debug Workspace test
  target compilation passed. Release Workspace ordinary tests passed: 90 test
  groups, 253 passed, 0 failed and 39 already ignored. Ignored tests were not
  reported as passed.
- The user-facing `Gpt2Block` completed Commit → Inference → Prove → Verify.
  Independent unpadded integer reference output matched all 49,152 padded output
  values. The recorded test rejected wrong request length/output/padding and
  cross-request context; mask, EXP, normalization and Attention×V relations
  remain in the proved path.
- A separately started verifier loaded the saved proof and public commitment
  and verified without recommitting model data. The real-model negative controls
  rejected altered C, mask, EXP, score, V, missing Attention/value range,
  incorrect P merge, missing P merge, missing P producer reduction and invalid
  publication/bucket. The focused Graph test rejected a wrong consumer P claim,
  a mutated merge and missing merge/reduction. Wrong P claim was tested in this
  focused relation, not by altering the real-model consumer claim.
- Baseline DAG was `d198dcc96e0fa0440e5dcd93d9cfed2fdb50160888cab8711a495bf612620e4b`;
  the new DAG is `186f02fab92efcefc29371803fdec43450872cc6f60a938e8da1003d521232c1`.
  The Block proof encoding is versioned for the new path and the standalone
  component encoding is also versioned. The changed DAG and proof format are
  not claimed compatible with prior saved proofs; cross-version verification
  was not run. Static data and integer computation were not changed.
- T16/T512 full proofs, other candidate intermediate commitments, and any later
  operator are outside this run. The V range commitment is a candidate for future
  investigation only; no conclusion that it can safely be removed is asserted.
