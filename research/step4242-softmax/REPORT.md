# Step 4.2.4.2: row-shared Softmax offset

Baseline: `57f7beb9ef39331ea630888ce853d8d43cc9e0bc`. The production model is real GPT-2 124M block 0, the same 64-token input, 12 heads, 24,960 unmasked and 24,192 masked entries. Score is Q51, EXP input Q10/Q12/Q14, output Q20. All measurements use the same host and fixture, Linux affinity 0–15, 16 PCS workers, Release, 32-bit research security and 10-bit PoW. Other graph execution is serial. These are research parameters, not a production security claim.

## Relation and compatibility

The auxiliary-witness / EXP-lookup approach was informed by the public [DeepProve paper](https://eprint.iacr.org/2026/1112), Softmax section. The bounded fixed-point relation and implementation here are independently developed; no DeepProve source is copied. The prior tensor research records its repository revision and license note.

One dynamic C per row is generated in inference and retained with the other integer witnesses. The verifier checks the row-shared broadcast, one authenticated EXP lookup applied after nearest-even requantization of score minus C, fixed mask, tail and row-sum tolerance, rather than proving how C was generated. A valid proof may now describe several legal quantized outputs; it is not the old unique-grid-search claim. Deterministic inference still chooses one value. The frozen instance config records scales, table digest, clipping, row tolerance and output error budget. `ERROR-BOUND.md` gives the conditional bound, including what the table certificate must establish; observed native errors do not establish it. The complete tables were checked using directed high-precision enclosures; see `table-certificate.json`.

The relation, Model proof encoding and DAG identity are versioned v2. A saved v1 proof is explicitly rejected by the new decoder; old-proof compatibility is intentionally not claimed. Score commitment/ProverData and the one static EXP table are reused. The Engine supplies a shared pool to every derived PCS backend; missing resources are rejected. The captured FP32 tensors are used only for offline comparisons. The additional application-level budget must be chosen against the conditional bound and downstream requirements.

## Full Model measurements

| EXP input | Commit s | Inference s | Prove s | Verify s | Softmax Prove s | PCS commits / opens (Prove) | PCS commit / opening s (Prove) | Proof bytes | Peak KiB | CPU % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q10 | 0.638 | 0.268 | 20.349 | 0.653 | 12.740 | 294 / 425 | 4.904 / 8.957 | 10,012,754 | 695,692 | 666.06 |
| Q12 | 0.644 | 0.278 | 20.936 | 0.643 | 13.288 | 287 / 418 | 5.032 / 9.254 | 9,844,538 | 638,344 | 669.41 |
| Q14 | 0.681 | 0.270 | 22.184 | 0.651 | 14.610 | 290 / 421 | 5.262 / 9.814 | 10,007,222 | 695,328 | 675.02 |

PCS counts and durations above are from the Prove interval; node and protocol durations are nested and must not be summed. CPU percent and peak RSS cover the whole measured process, including in-process negative controls, rather than Prove alone. Baseline Q14: Commit 0.734 s, Inference 0.266 s, Prove 88.702 s, Verify 1.570 s, Softmax Prove 81.068 s, 700 commitments / 999 openings, 25,884,348 proof bytes and 827,880 KiB peak RSS. This is a single-run comparison, not a noise distribution. Q14 Prove is about 4.00× faster; the changed relation and proof are the reason this is not a comparison of identical statements.

Per-Softmax proving time (seconds, mask / C / EXP lookup / normalization / binding): Q10 0.092 / 0.075 / 12.373 / 0.167 / 0.028; Q12 0.091 / 0.096 / 12.930 / 0.133 / 0.031; Q14 0.091 / 0.089 / 14.243 / 0.156 / 0.024. EXP lookup remains dominant. Raw logs retain all protocol, node and PCS metrics.

## Accuracy

Against high-precision Softmax on the same Q51 scores, the following are observations for this input only. The conditional theoretical row bounds use the configured tolerances, not these samples. Attention×V is an offline float64 reconstruction using the captured same-run V, not an integrated proven operator.

| EXP | table entries / padded | max / mean abs | P99 / P99.9 | max row sum deviation | max Attention×V abs | conditional per-item bound |
|---|---:|---:|---:|---:|---:|---:|
| Q10 | 16,385 / 32,768 | 9.546e-4 / 1.503e-5 | 1.977e-4 / 8.350e-4 | 9.766e-4 | 1.045e-3 | 3.025e-3 |
| Q12 | 65,537 / 131,072 | 2.414e-4 / 3.905e-6 | 5.811e-5 / 2.118e-4 | 2.441e-4 | 2.583e-4 | 8.247e-4 |
| Q14 | 262,145 / 524,288 | 6.268e-5 / 1.035e-6 | 1.250e-5 / 5.079e-5 | 6.485e-5 | 6.499e-5 | 2.752e-4 |

In this sample Q12 reduces the added max error about 4× versus Q10, with similar proving cost; Q14 gives about another 4× reduction at a larger table and 1.25 s additional proving. Q12 is a candidate, not an unconditional minimum precision: applications with a tighter guaranteed budget may need Q14 or a different design. The upstream score's high-precision Softmax differs from captured native probability by max 0.001456 and mean 2.103e-5. Full upstream, end-to-end, P99.9, row L1, zero-tail mass and V statistics are in `results.json`.

## Acceptance and limits

Each precision passed the Model entry point Commit, Inference, Prove and Verify, all 49,152 output integers matched the independent reference, and a new process verified the saved proof. Negative tests rejected a modified C, EXP, tail, mask, output, missing score/Softmax/normalization/range evidence and wrong opening. A separate check rejects a changed public output farther than the declared budget; it is a statement-binding negative, not an exhaustive search of possible witnesses. A focused normalization test rejects excessive row deviation and a wrong sum root. A small-tensor test covers two different valid offsets and outputs; it is not a claim that all configurations have multiple solutions. One- and sixteen-thread executions produced matching commitment identity and output. Static data and input artifacts remain in the authorized evidence store and are identified by hashes; saved proof hashes are in the manifest. Debug and Release workspace test targets were compiled; old model end-to-end tests were not run. After the full model runs, only the separate beyond-budget test was added; the production source and dependencies were unchanged. The final test target was rebuilt and that test was run against each saved proof.

An initial Q10 run produced `static root` during Verify because an internally constructed LN verifier lacked the shared PCS resources. Its failed log is retained. Resource propagation was fixed before the three reported successful runs; the failed run is not part of the performance table. This report does not claim bit-exact FP32 equivalence, production security, dynamic shape support, or acceptance of later operators.
