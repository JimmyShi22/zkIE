# Step 4.2.2: real GPT-2 LN1 and fused QKV

The experiment uses source baseline fe0d6a9d87ad84cbbdc8518d2ad9077213a86656. The source and test tree used for the acceptance run was 04f11ba5b5971c038adc8e7235972bd4223474f7; subsequent additions contain only reports and evidence. The final commit records the complete delivery. The prior LN-only studies remain available.

The model uses real GPT-2 124M LN1 gamma/beta and fused QKV weight/bias and the same 64-token capture. The independent reference checks 49,152 LN elements and 147,456 QKV elements. The native FP32 comparison and calibrated instance configuration are in [NUMERICS.md](NUMERICS.md); the data manifest and detailed distribution statistics are in [calibration.json](calibration.json). The Q12 target is an empirical quality target, not a universal FP32 or bit-exactness claim.

## Model entry point

One Release run, experimental security 32 and PoW 10, 16 logical CPUs in the allowed affinity and 12 Rayon threads. Values are wall times from the same run; individual node timers omit framework overhead. Peak RSS is a process high-water mark. No parallel-task comparison is implied by a single measurement.

| Stage | LN component | QKV component | Whole Model |
| --- | ---: | ---: | ---: |
| Commit | 105.153 ms | 4471.195 ms | 4.576408722s |
| Inference | 230.447 ms | 178.460 ms | 510.163319ms |
| Prove | 52.809 s | 871.742 s | 924.652008852s |
| Verify | 1.783 s | 2.770 s | 4.554222971s |
| Proof bytes | 34,838,208 | 12,700,808 | 47,539,016 |

Peak RSS was 2,384,024 KiB. The ProofDAGId is `cff40e65815b1132da54e8717c66c023d896b279a01855fb18db97b5eb2464ee`. The saved proof is 47,539,016 bytes, SHA-256 `2bea9fc527d8874f6e42a2be1dfa220287682b31e380ee0d509aeccaca1c7392`; it is retained separately from the repository. The previous LN-only study measured 32.510 s Prove, 1.882 s Verify and 34,834,388 bytes on the same experimental security settings. It used a different statement and output-claim path, so this is context rather than an isolated speed comparison.

The logical outer graph has two tensor OpNodes, nine logical DataNodes, ten Claim edges, twenty Claim port endpoints and one Transcript edge. LN has five internal relation groups; the QKV projection has three output-column groups. H is a Virtual DataNode and each downstream claim is forwarded to the LN proof. The outer numeric contracts, both node configurations, static values and commitments are bound in the DAG identifier.

## Instrumented protocol calls

These counts are for this run, not estimates. Prove and Verify counters are phase-local. PCS-internal Sumchecks are not instrumented and are excluded; protocol timings are inclusive and overlap.

| Instrumented call | Prove | Verify |
| --- | ---: | ---: |
| PCS commitments | 1091 | 16 |
| PCS openings | 2181 | 2181 |
| Range checks | 42 | 42 |
| Affine relations | 22 | 22 |
| Product relations | 4 | 4 |
| Claim merges | 52 | 52 |
| Fixed floors | 9 | 9 |
| Constant divisor | 1 | 1 |
| Multiplication reductions | 1015 | 1015 |
| Linear Sumchecks | 0 | 0 |
| Product Sumchecks | 55 | 55 |

Commit recorded 16 PCS commitments and Inference 30; the Prove phase recorded 1091 commitments and 2181 openings. Fixed-floor proving was 863.829 s inclusive, and range proving 887.610 s inclusive; these overlap and must not be summed.

## Verification and limits

The Model test completed Commit, Inference, Prove and Verify and matched the integer reference output. The real-data component comparison separately matched every LN and QKV value. Negative assertions rejected changed static weight, an omitted projection chunk, an omitted LN graph, changed output, and changed input. The same saved proof was verified in a separate process in 4.559 s; see the [independent verifier log](evidence/independent-final.log). The affected claim-routing and configuration tests and Debug/Release workspace test-target compilations passed. Historical long-running models were compiled rather than re-proved, as required by the testing strategy.

The outer claim graph and instantiated contracts describe the tested tensor layout; only the tested 64-token Q12 configuration has this end-to-end result. The result does not include attention score or later GPT-2 operators. It does not claim production security or FP32 equivalence. Reproduction requires the external source files identified by their hashes in the numerical manifest. The repository retains sanitized test logs and checksums; large proof and fixtures remain in the authorized evidence store.

The [final model log](evidence/model-accepted.log), [workspace and real-reference log](evidence/regression-bound.log), [targeted test log](evidence/regression-final.log), and [component log](evidence/component-final.log) are retained with [sanitized-log hashes](evidence/SHA256SUMS) and [raw-log hashes](evidence/RAW-SHA256SUMS).
