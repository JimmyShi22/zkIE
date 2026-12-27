# Step 4.2.2.1: delayed QKV requantization

Baseline source: a0261696cead45377901af7da6a5a9daf049c60e. The frozen code and test tree for both runs is 1c28432655d23e0862be8b363629463dfd2340a2; the delivery adds reports, documentation and logs only. The same real 64-token GPT-2 input, Q12 LN output, quantized W and original quantized B are used in both experiments. The only numerical change is QKV output precision and its corresponding rescaling relation.

Both full Model runs use Release, 16 allowed logical CPUs, 12 Rayon threads, research security 32 and PoW 10. These are single measurements, not statistical performance estimates. No full historical proof suite was run; older models were compiled as required by the testing strategy.

| Stage | Q12 | Q24 |
| --- | ---: | ---: |
| Commit | 4.594761 s | 4.599534 s |
| Inference | 0.511192 s | 0.519789 s |
| Prove | 910.479630 s | 73.069705 s |
| Verify | 4.566126 s | 4.040786 s |
| Proof size | 47,539,016 B | 35,352,339 B |
| Peak RSS | 2,399,324 KiB | 592,596 KiB |
| LN proof bytes | 34,838,208 | 34,836,032 |
| Linear proof bytes | 12,700,808 | 516,288 |

Linear Prove was 857.379 s / 19.975 s; Linear Verify was 2.780 s / 2.254 s for Q12 / Q24. LN Prove was 52.999 s / 52.993 s. Whole-Model Prove decreased by 91.97% in these single runs. Q24 includes a 19-byte format/version marker; Q12 retains the prior proof encoding.

Q12 ProofDAGId: `cff40e65815b1132da54e8717c66c023d896b279a01855fb18db97b5eb2464ee`. Q24 ProofDAGId: `f8a07931616bfc4ed6eb91412e1a1e0fc5f45fdb6e6bd2200098a7985c989aea`. The Q12 saved proof and Q24 saved proof were each verified by independent processes. The prior a026169 saved Q12 proof was also verified with the new verifier. Q12 proof SHA-256: `2bea9fc527d8874f6e42a2be1dfa220287682b31e380ee0d509aeccaca1c7392`; Q24 proof SHA-256: `fd3a9e54554ee34b3539ef09cad6e44d9b5364b42687e7f26ef490a9ef7fac68`. Large proofs are retained outside the repository.

## Protocol counts

Each cell is Prove / Verify calls, using the same instrumentation in both runs. Counts exclude Sumchecks internal to the PCS. Protocol timings are inclusive and overlap.

| Instrumented call | Q12 | Q24 |
| --- | ---: | ---: |
| PCS commitments | 1091 / 16 | 917 / 16 |
| PCS openings | 2181 / 2181 | 1830 / 1830 |
| Range checks | 42 / 42 | 36 / 36 |
| Affine relations | 22 / 22 | 19 / 19 |
| Fixed floors | 9 / 9 | 6 / 6 |
| Multiplication reductions | 1015 / 1015 | 847 / 847 |
| Product Sumchecks | 55 / 55 | 55 / 55 |

Fixed-floor Prove time was 849.377 s / 16.890 s inclusive, and Range Prove time 873.199 s / 50.034 s inclusive. These values overlap and must not be added. The Q24 path removes the three projection floor proofs while retaining the LN floor proofs, matrix relation, bias addition, upstream claims, and applicable range constraints.

## Correctness and limitations

Each output tensor was compared element-by-element against an independent integer reference. On the validation capture, Q12 / Q24 maximum FP32 absolute error is 0.0063111782 / 0.0062100291; mean is 0.0007219638 / 0.0007071399. The measurement is not a universal error bound. Integer derivation, conservative bounds, calibration statistics and input/output hashes are in [NUMERICS.md](NUMERICS.md) and [comparison.json](comparison.json).

The model tests reject wrong input, output, static weight, wrong precision, missing projection chunk and missing LN subgraph. Targeted Linear and claim-routing tests and workspace Debug/Release test-target compilation were run. See the evidence logs and hash manifests. The result ends at QKV and does not cover later attention operations. Research security parameters are unchanged and are not production-security parameters.

The [Q12 run](evidence/q12-final.log), [Q24 run](evidence/q24-final.log), [independent verifier logs](evidence/), and [workspace and component tests](evidence/regression.log) are retained with [sanitized hashes](evidence/SHA256SUMS) and [raw hashes](evidence/RAW-SHA256SUMS). The final Q12 and Q24 independent verifications took 4.574 s and 4.049 s respectively.
