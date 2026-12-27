# Step 4.2.8: production LayerNorm A consolidation

A is the only LayerNorm execution path in the GPT-2 model. LN1 and LN2 use
the same Tensor LayerNorm implementation with separately frozen instance
configurations. LN1 uses Q12 with a 16-bit input and 40-bit square-root domain;
LN2 uses Q51 input, an independent signed-floor Rescale to Q12, a 19-bit LN
input and a 48-bit square-root domain. Both output Q12. See
[the archived research](ARCHIVE.md) for B/D/E, including the limits of those
experiments. Core's reusable arithmetic protocols remain.

LN1's public input claims are checked directly against the request input. For
LN2, the output of Rescale is virtual: LayerNorm's input claims are merged with
the quotient range claim, then reduced through the floor relation to the
Residual producer. The conversion shift is derived from source and target
precision; the remainder remains committed and range-checked. A and B remain
independently committed and checked; Gamma/Beta use the authenticated static
data. Deferred input claims are returned explicitly and must be closed by the
caller. This removes the three LN2 quotient input commitments and the three LN1
input commitments, without claiming all internal LayerNorm data or bit
decompositions are shared. Range proofs and intermediate commitments still
remain where the current relations require them.

The executable source tested is commit
`17a493eeb152eb1eb30dbba441ce017859d08df2`, tree
`2f1635836c8db53a92ac77c9a7e3789f06399bc9`. The Workspace regression uses commit
`0b42efb33e3b8d9b717dc2c31752475db88eb3c4`; its only change from the
benchmark source is an outdated test assertion, with no executable model
source change. Later documentation commits do not alter that source. The bound DAG and proof encoding changed:
the new LN encoding uses v2 and the Block proof uses v16. Old proof bytes are
not claimed compatible. [Artifact hashes and DAG ID](evidence/manifest.json)
identify the saved proof, public commitment, verifier input and test binary.

## Real 60-token model

One measurement per row, on the same machine and real GPT-2 124M Block 0
fixture, 60 valid tokens in T64, Q15 Softmax output, 16 PCS threads, otherwise
serial, Release, 32-bit research security and 10-bit PoW. No claim is made
about production security or a statistical performance guarantee. The
baseline is the previously reported A run on source `714661c`.

| A run | Commit s | Inference s | Prove s | Verify s | Prove commitments / openings / ranges | Proof bytes | Peak RSS KiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous A | 0.487019 | 0.380063 | 27.259567 | 1.086399 | 405 / 655 / 104 | 14,428,220 | 822,032 |
| Consolidated A | 0.484728 | 0.340360 | 26.700928 | 1.006195 | 387 / 607 / 98 | 13,426,896 | 790,148 |

The process CPU measurement was 477.78% including the surrounding checks;
only PCS uses its configured thread pool. Prove counts are whole-model
measurements; the aggregate reduction of 18 commitments, 48 openings and six
range proofs includes all changes and is not attributed solely to one node.
The new run records LN1 prove/verify 4.898/0.250 s and total LN2 prove/verify
6.533/0.504 s. LN2 range preparation, LayerNorm relation, and final
conversion/claim merge were 1.083, 5.285 and 0.085 s within the LN2 prove
measurement. These are nested timings and must not be summed with their parent.
The complete scoped counters are in [model.log](evidence/model.log).

All 49,152 output integers, including padded positions, matched the saved
independent A integer reference. Accordingly, on this same captured FP32
fixture the previously recorded A errors remain applicable: max 0.002013450,
mean 0.000291573, P99 0.001026880 and P99.9 0.001362350. This is a sample
comparison, not an all-input or float32 bit-exact claim. Fixture provenance
and earlier decomposition are in [the numeric report](../step428-ln2/NUMERIC.md).

The saved proof passed a [separate-process verification](evidence/independent.log).
The model test checked changed input/output, padding, request length and
context, missing and incorrect claims, LN2 remainder/merge/A/B, weights and
configuration. T16 at length 16 and T512 at length 65 were built, committed and
inferred in [the bucket check](evidence/buckets.log); no full T512 proof was
run. [Precision binding](evidence/precision.log) passed. Full Workspace results and scope are recorded below.

## Reproduction

Set `CARGO_TARGET_DIR`, `ZKIE_EVIDENCE`, `ZKIE_QKV_DIR`,
`ZKIE_SOFTMAX_NUMERIC`, `ZKIE_SOFTMAX_TABLE`,
`ZKIE_PROJECTION_NUMERIC`, `ZKIE_REFERENCE60` and
`ZKIE_LN2_NUMERIC` to the retained fixtures described in
[the existing instructions](../step428-ln2/README.md), then run
`bash research/step428-ln2/run.sh`. The script uses cores 0-15; adjust
affinity to the granted machine allocation if needed. Record input hashes and
hardware when reproducing.

## Final Workspace regression

The initial `cargo test --workspace --locked --offline` reached 35
completed targets and then failed an older test that assumed changing the
minimum divisor was always an unsupported configuration. That assumption
was obsolete: the changed configuration is valid; zero is invalid. The
assertion was corrected in the test-only commit cited above, and the failed
test was rerun and passed. The unchanged 35 targets were not rerun. All 61
remaining Cargo-listed test binaries ran with one test thread, in their
respective package directories and with their package manifest environment;
the default ignored tests remained ignored. Combined coverage: 97 targets,
311 passed, 0 remaining failed, 49 ignored. This was a split execution, not
a single successful rerun of the original Workspace command.

The six Workspace doc-test targets passed with zero examples.
`cargo test --workspace --release --all-targets --locked --offline --no-run`
and `cargo fmt --all -- --check` passed. A first attempt to launch the
Workspace test through `/usr/bin/time` failed because that utility was not
installed; the actual run used shell timing. Logs, the original assertion
failure and correction, summary and hashes are in [evidence](evidence/).
The archived B/D-only sources, examples and tests are not current Workspace
targets and are excluded from these counts.
