# Step 4.2.8.1: LayerNorm D claim and range reuse

The tested executable source is commit e3323507ded34224d492b8abad3de35d0d1f70bb,
tree 42115526be7de8d6994efcaba1dc96a26c1c7007. The baseline is PR head
52f8f7f4a5b3df3087473b2f6b1f1ef0bd06f431; its A/B/D history is retained in
[the previous report](../step428-ln2/ABD-REPORT.md). A remains the default.
D is an explicit experiment; B was not developed further.

The same real GPT-2 124M Block 0 input and weights, 60 valid tokens padded to
T64, Q15 probability, 16 PCS threads, serial other work, Release build, and
32-bit research security / 10-bit PoW were used. These are single measurements,
not statistical performance guarantees. PCS counts below are for Prove. RSS
and CPU utilization cover the benchmark process including surrounding checks.

| Configuration | Commit s | Inference s | Prove s | Verify s | Commitments | Openings | Range proofs | Proof bytes | Peak KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A baseline | 0.487 | 0.380 | 27.260 | 1.086 | 405 | 655 | 104 | 14,428,220 | 822,032 |
| D Q19 baseline | 0.504 | 0.467 | 33.642 | 2.409 | 1,612 | 2,824 | 443 | 23,933,173 | 982,992 |
| D Q12 optimized | 0.504 | 0.480 | 30.618 | 2.200 | 1,555 | 2,056 | 435 | 19,111,345 | 912,208 |
| D Q19 optimized | 0.503 | 0.490 | 31.487 | 2.225 | 1,563 | 2,066 | 437 | 19,335,353 | 921,308 |

The direct same-precision comparison is old versus optimized D Q19: 49 fewer
commitments, 758 fewer openings, six fewer range proofs, and 4,597,820 fewer
proof bytes. Q12 is a separate precision change, not an isolated measure of
the graph optimization. Q12/Q19 used 323.17% / 325.31% process CPU. Both
remain slower and larger than A in this sample; A remains the default.

The same-input native FP32 absolute errors, max / mean / P99 / P99.9, are:

* A: 0.00201345 / 0.000291573 / 0.00102688 / 0.00136235.
* D Q12: 0.002257586 / 0.000329910 / 0.001123245 / 0.001431480.
* D Q19: 0.002257586 / 0.000327252 / 0.001122633 / 0.001425261.

These are observations for this capture, not a universal error bound. D uses
the reciprocal operator for both LN1 and LN2 and does not have A's identical
integer output. The earlier report records upstream and same-input reference
comparisons. The two D precisions also produce different integer outputs and
identities; neither is represented as float32 bit-exact.

[Comparison data](evidence/comparison.csv) and
[per-relation data](evidence/relations.csv) are generated from saved logs.
Relation timings are inclusive; nested timings overlap and must not be added.
Counts in the relation CSV sum distinct deepest scope paths and exclude source
setup outside those scopes. LN1 instrumented relation scopes change from
384 commitments / 910 openings / 150 ranges to 378 / 663 / 147 in both runs.
LN2 changes from 753 / 1,756 / 267 to 741 / 1,235 / 262 for Q12, and
747 / 1,245 / 264 for Q19. The enclosing LN1 prove scope including setup has
499 commitments / 663 openings versus 517 / 910 in the baseline.

| Relation | Q12 LN1 P/V s | Q12 LN2 P/V s | Q19 LN1 P/V s | Q19 LN2 P/V s |
|---|---:|---:|---:|---:|
| Source ranges | 1.856 / 0.315 | 4.449 / 0.661 | 1.925 / 0.315 | 4.713 / 0.667 |
| Row | 0.417 / 0.107 | 0.720 / 0.260 | 0.354 / 0.107 | 0.762 / 0.265 |
| Statistics | 0.195 / 0.021 | 0.662 / 0.074 | 0.194 / 0.020 | 0.663 / 0.074 |
| Mean | 0.170 / 0.015 | 0.290 / 0.030 | 0.155 / 0.015 | 0.294 / 0.030 |
| Product | 0.667 / 0.044 | 4.310 / 0.247 | 0.674 / 0.043 | 4.898 / 0.259 |
| Affine | 0.710 / 0.045 | 0.726 / 0.044 | 0.691 / 0.044 | 0.691 / 0.044 |

LN1 total P/V is 4.050 / 0.567 s for Q12 and 4.028 / 0.567 s for Q19.
LN2 total P/V is 11.260 / 1.362 s for Q12 and 12.120 / 1.386 s for Q19.
Source ranges and split product remain the main measured D costs.

## Reuse and remaining costs

* X, Z, and independently represented remainder limbs are virtual in both D
  instances. Range and consumer evaluations are merged and routed to their
  producer; the enclosing model must close the returned X claim. The old
  separate input bridge opening is removed.
* The split middle limb is computed from two bounded fragments, rather than
  separately committed. The same two fragment commitments and their single
  range decompositions are shared across statistics, mean and product. Their
  range and consumer claims are merged before one opening per fragment.
* For the direct instance, the proved constant-floor remainder and its linked
  equality supply the remainder range. The duplicate range proof is omitted
  only for that checked strategy.
* T64 and T512 row statistics are routed to sum producers using the feature-axis
  broadcast mapping. T16 retains committed statistics because the PCS minimum
  row dimension introduces padding.
* Multiple compatible terminal evaluations are merged before opening,
  including native-domain terminals. Deferred leaves are explicit obligations;
  the ordinary standalone verifier rejects unresolved leaves. The composition
  checks exact pending-slot coverage.

A/B row witnesses remain independently committed and constrained. Gamma/Beta
reuse authenticated static commitments. Mean remainders, carry/row auxiliaries
and split fragments retain commitments required by the present composition.
Range bit tensors, floor/division and other protocol-internal commitments remain
where their protocols require them. Per-individual-source PCS attribution is not
instrumented. The middle fragments share their range bit tensors and commitment,
but not every consumer limb claim is projected directly onto the original bit
tensor; its single merged source opening remains. The implementation does not
claim to have eliminated every potentially virtual intermediate or opening.

## Integer and capacity conditions

The D integer relation retains the adjacent-square specification, real epsilon
1/100000, mean-floor remainder, positive reciprocal and Euclidean multiplication
remainder. LN2 B is Q12 or Q19 per frozen instance. The derived product shift
is 51 or 58; configured B maxima are 1,295,268 and 165,794,422. X and A have
the signed 58-bit Q51 contract, so abs(X-A) is below 2^58. Products with B
are below 2^79 or 2^86 and are not placed in one Goldilocks element. Existing
checked split, limb and carry relations enforce them. R is in [0,2^51) or
[0,2^58), represented by three at-most-20-bit limbs, with top widths 11 or 18.
The middle reconstruction has maximum 2^20-1 and both input bit ranges are
checked.

For 768 features, the sum of products of two 20-bit unsigned limbs is below
768*2^40 < 2^50; a signed 18-bit Z times a 20-bit limb summed over a row is
below 768*2^17*2^20 < 2^47. Both are below the Goldilocks centered limit.
Scaled difference is a field relation, not by itself an integer division proof:
surrounding ranges and the original split relation supply the integer
interpretation and prevent wrap. Larger variance, epsilon and carry expressions
remain in bounded limbs, as in the earlier D mathematical report. These claims
depend on enforced frozen contracts, not sample extrema. They are per row and
independent of T16/T64/T512; shape and PCS validation still apply per bucket.

## Validation and reproducibility

Both Q12 and Q19 completed real T64 Commit → Inference → Prove → Verify,
saved-proof verification in a separate process, and exact comparison of all
49,152 padded output elements to independent integer references. The original
saved A proof also verified with the new verifier. Negative controls reject
wrong output/input, mask, EXP, source root, omitted producer relation, omitted
input/normalized/remainder/middle merges and incompatible frozen precision.
T16 round-trip and T16/T512 construction, commitment and inference were checked.
No full T512 proof or T512 performance run was performed.

The entry point is research/step428-ln2/run.sh with its documented fixture
environment and ZKIE_RECIPROCAL_LN1=1, ZKIE_RECIPROCAL_LN2=1,
ZKIE_RECIPROCAL_LN2_BITS=12 or 19, and the matching ZKIE_REFERENCE60.
The integer reference is research/step428-ln2/unified_reference.py with
--reciprocal-fraction 12 or 19 and the same captured and quantized data. Its
NumPy sample-envelope checks do not prove a global capacity bound.
[Reference hashes and artifact metadata](evidence/manifest.json),
[Q12 reference](evidence/q12-reference.json), and
[Q19 reference](evidence/q19-reference.json) identify the data. Full proof
artifacts and raw logs remain in authorized test evidence storage; their hashes
and sizes are in the manifest.

D proof format, transcript and DAG identity changed with virtual routing; old D
proofs are not asserted compatible. Q12 DAG:
4c6bd6186094f6e6bacc1fda349c34962f6cd6ba7749dced76c0d161aa2a379f;
Q19 DAG:
36ee1ba2d5d56ed8b018ffc81ab4d3e2b11eeacaf4563ea5bba4c41c90f62b54.
Cross-precision commitment verification was explicitly rejected. A's saved
proof was accepted; this is not D cross-version compatibility.

The final-source Workspace run used cargo test --workspace --locked --offline:
108 suites, 327 passed, 0 failed and 53 explicitly ignored, in 1,108.37 seconds.
Debug and Release Workspace test targets compiled with --no-run; cargo fmt
--all -- --check passed. [Workspace summary](evidence/workspace-summary.json)
and [sanitized test log](evidence/workspace-test.log) retain the results. A first
test-launch attempt failed because /usr/bin/time was absent; the test had not
started. The successful run used Python process timing. A later local coordination
shell variable error occurred only after the tests had passed; the two build
checks were then run separately and passed. Raw log hashes are in the manifest.

The LN2 signed-58-bit input contract is explicitly range-proved. The earlier
model-wide residual envelope alone is wider, so it does not guarantee that
every otherwise admissible upstream request fits LN2. Inputs outside the LN2
contract must be rejected; the observed capture fitting it is not a general
upstream-range proof. The phrase “bridge” in the saved-control log is an old
test label: the current controls actually omit the input relation or one of
the explicit claim merges, as shown in the test source.
