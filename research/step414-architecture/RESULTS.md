# Step 4.1.4 evidence and limits

Baseline `d9b9321b4d6ff104e17814ecf2874cf645d4531f`; measured
implementation `0ce44f24ae4d6d7880b9ca1022ad13f3741f9823`. Both use the same isolated allocated CPUs and
test entry, 3 tokens, width 4, two heads, MLP width 16, Q8, 256 lanes,
seed 7, debug profile, disabled incremental compilation, and experimental
32-bit security with 10 proof-of-work bits. Each four-phase column is one
sample. Commit includes compiling and preparing the reusable Compute program;
Inference includes request binding and full integer Compute; Prove reuses the
matching integer context; Verify uses the full verifier. Peak RSS is for the
whole test including repeated and negative checks.

| Metric | Baseline | Candidate | Change |
| --- | ---: | ---: | ---: |
| Commit | 123.829 ms | 125.219 ms | +1.12% |
| Inference | 207.719 ms | 4.821 ms | -97.68% |
| Prove | 395.141 s | 395.565 s | +0.11% |
| Verify | 47.432 s | 47.365 s | -0.14% |
| Proof | 63,471,114 B | 63,471,114 B | +0 B |
| Peak RSS, whole test | 591,772 KiB | 593,848 KiB | +0.35% |

The preceding `64290250` sample recorded Inference 185.868 ms, versus
207.719 ms at the `d9b9321b` baseline. Their 244 corresponding inference
node events sum to 3.931132 and 3.962506 ms, respectively. Those two
single samples alone do not establish why their totals differed.

## Alternating warm inference

The same example source (SHA-256
`a32a1da5102de99848d19b2dba000060dffd66ebccd3adb9be0c38a6f00e2e6c`)
was compiled against each source version. Twenty fresh process pairs alternate
base/candidate then candidate/base; each process performs two warm-ups and
records three inference samples. Request-key and Compute segment samples are
separate calls, not additive instrumentation of an individual inference.
Durations below are wall-clock milliseconds:

```text
base total n=60 min_ms=148.943314 median_ms=149.931705 max_ms=150.560416
base node n=60 min_ms=3.710102 median_ms=3.766728 max_ms=3.844472
base key n=20 min_ms=57.166346 median_ms=57.501817 max_ms=57.945969
base compute n=20 min_ms=91.980515 median_ms=92.542778 max_ms=93.042092
candidate total n=60 min_ms=4.373290 median_ms=4.424853 max_ms=4.507624
candidate node n=60 min_ms=3.718564 median_ms=3.769656 max_ms=3.836477
candidate key n=20 min_ms=0.101558 median_ms=0.103060 max_ms=0.109912
candidate compute n=20 min_ms=4.277395 median_ms=4.340130 max_ms=4.395872
```

In the baseline, request-key and Compute each perform configuration checking
and graph work; the measured medians are about 57.50 and 92.54 ms. In the
candidate, a fully checked commitment/spec-bound plan and Compute program are
reused, with medians about 0.103 and 4.34 ms. The nearly unchanged node-time
medians and matching output tests support that explanation for this controlled
comparison. This does not identify the cause of the older 185.868→207.719 ms
single-sample difference, nor is it a production-scale claim. Raw samples,
analysis and alternating runner are included.

## Functional evidence

The frozen source commit's complete Workspace regression reported
`suites=43 passed=155 failed=0 ignored=0 measured=0 filtered=0`; its sanitized log is `source-workspace.txt`. The baseline
`d9b9321b` final-tree regression was 43 suites / 151 passed. The complete
Model benchmark passed Commit, Inference, Prove, Verify,
request binding, missing and replaced items, altered input/output/static or
intermediate roots, wrong graph and wrong-opening rejection. The log and
`node-comparison.csv` contain 756 matching node timing events.
A fresh process verified the saved Proof with the same verifier implementation
and approved graph identity; this is not a different cryptographic verifier.
Twenty seeds and two input categories matched 520 independent integer stage
vectors. Targeted tests cover invalid Slots, no graph mutation after rejected
input, independent instance mappings, unsupported settings, cache mismatch,
two different valid arithmetic precisions, full proofs and cross-configuration
rejection. A reused Compute program was checked against two distinct inputs
and their independent integer references.

The prior approved ProofDAGId was
`e6fb089289c2e1ffaa1fa6a64d2bc22c3c87188624d50d6bd0b9b6674502e12d`.
The new ID is `687943b6ed3ba6b20484f67dc436010b022a53c3dde173dca8d2d74dd474ade7`: versioned rules now include every high-level
instance parameter, alongside existing low-level port and relation contracts.
The previous saved proof is rejected under the new identity. The intermediate
and final candidate Proofs have identical bytes even though the latter also
reuses the Compute program.

Final Proof SHA-256: `55be71ef41518135340eb6f24572e0de95fd4c80901ebad0de18376a746e7db6`; statement SHA-256:
`da6c247b0a5be8de356715bab5855f38d12b3d837702eaa537033d2a34ff808f`. Raw artifact
hashes are in `RAW-SHA256SUMS`; sanitized evidence is in `SHA256SUMS`.
The large proof and unsanitized logs remain in the authorized artifact
location. The exact report commit is separately subjected to full Workspace
regression; its raw log and hash are provided in the delivery handoff.

The initial cache compile failed because the proof plan is consumed; the
implementation was corrected to clone its immutable plan and the failure and
retest logs remain available. See `DESIGN.md` for configuration semantics,
cache invalidation and remaining limitations. The Block accepts only the
reviewed reduced Q8 configuration. Division, square root, EXP and GELU retain
common range-rule fallback. The public numeric-bounds fallback is no longer a
complete registry for moved rules; callers should dispatch through the actual
Plan relation. Low-level Block ports still use a fixed 62-bit storage
declaration with conservative field guards; per-instance width tuning is not
implemented. Core still uses concrete WHIR/Goldilocks types. The current Rc-based execution is not parallel or GPU-ready. Static
metadata does not by itself establish runtime range enforcement. No real GPT-2
weights, precision search, native FP32 equivalence or production security is
claimed.
