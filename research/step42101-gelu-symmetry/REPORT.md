# Step 4.2.10.1 — GELU symmetry and range reuse

The formal Gpt2Block now uses a nonnegative even-correction table:
Y=4*ReLU(q)+T_C[min(abs(q),20480)], q=RNE(Q24 input/4096).
The selected Q12 grid, Q14 output, C=5 and every output integer are unchanged.
The scope ends at GELU; mlp.c_proj is not included.

## Selected construction

MATH.md compares both even decompositions and covers parity/ties, tails,
bounded saturation and field interpretation. The ReLU correction folds the
H formulation's index-dependent correction into the static table. The H
alternative has not been benchmarked as another full proof.

For the same sign/saturation construction, a structural estimate for H is
147 GELU commitments, 243 openings and 30 ranges, versus measured C correction
147/240/30. Both half-tables have 20481 entries/domain32768; H's final affine
claim includes the already committed index in addition to ReLU and table
value, adding one opening per chunk. These are interface-level estimates,
not measurements of an implemented H prover or a claim of globally minimal
H cost. No H timing or memory benefit is asserted.

The highest bit of the existing RNE quotient's offset range encoding is the
nonnegative flag. It is reused from the original authenticated bit tensor.
A generic Core range::bit_slice adapter binds a committed sign slice to that
same root. No new sign decomposition, bit-tensor commitment or Boolean/range
proof is generated. The small slice commitment and two projection openings
are retained for the existing committed product interface. Only this sign
plane is reused: the new tail difference involves absolute value and index
subtraction, so its bits are not asserted to be unchanged quotient bits.
Its fresh range decomposition remains; more general carry-based bit reuse
was not implemented or claimed.

Both old Max relations are removed. Exact clipping uses d=abs(q)-u>=0,
0<=u<=c and d*(u-c)=0. The absolute tensor is an affine expression
2*ReLU(q)-q, not separately committed. One wide tail-difference range replaces
the two Max constructions. Index lower/upper ranges remain, including
exclusion of padded table entries. No constraint is removed based on honest
multiplicities, sample ranges or a merely smaller table.

The source c_fc tensor remains virtual and is reduced through Linear Direct
Claim. The final public output is evaluated directly by the verifier.
Engine is unchanged. Core provides bit-plane reuse, Graph owns activation
relations, and Models bind the instance/table and existing graph lifecycle.

## Exact comparison and numerical error

The complete old signed grid (40961 entries) and all 196608 real-model output
integers, including 12288 Padding positions, match the previous implementation.
The final Model explicitly uses the previous independent integer output as
its reference. comparison.json and compare.py record this, with output hash
b97f06319c376f43516d741faf86bf756b4dbdb34fb7b02665107e7519c2f68b.

Because both integer outputs and native reference are unchanged, the FP32
error arrays and summaries are identical, not newly captured or inferred
from subtracting aggregate errors:

| Error reference | Max | Mean | P99 | P99.9 |
| --- | ---: | ---: | ---: | ---: |
| GELU itself vs ideal activation of upstream integer input | .000164232 | .0000260467 | .000111159 | .000138493 |
| Whole chain vs same-run native FP32 GELU | .006496370 | .000326512 | .002056279 | .003285449 |

Previous certified tail bound and input-rounding error bound remain valid.
The archived interval-certified table is transformed by exact integer
subtraction; no new floating rounding implementation changes the table.

## Native table and relation costs

| Table quantity | Previous | Optimized |
| --- | ---: | ---: |
| Effective entries | 40961 | 20481 |
| Padded domain | 65536 | 32768 |
| MLE variables | 16 | 15 |
| Raw padded field bytes | 524288 | 262144 |
| Shared static table commitments | 1 | 1 |

Three feature chunks reuse this table. Query domains for T16/T64/T512 remain
16384/65536/524288. The table never expands with query length.
The selected correction table hash is
d439f46e70a994088efe4d7e1a1d54f8f1ae3772bd7f86420f24f5d624df6076.

| GELU proof category, all three chunks | C | O | Range |
| --- | ---: | ---: | ---: |
| Original RNE relations / shared quotient bits | 84 | 126 | 21 |
| Six query-length columns per chunk | 18 | 0 | 0 |
| Reused sign bit projection | 0 | 6 | 0 |
| ReLU product | 0 | 9 | 0 |
| Affine links and public output | 0 | 24 | 0 |
| Index lower/upper ranges | 24 | 30 | 6 |
| Tail difference range | 12 | 15 | 3 |
| Saturation zero product | 0 | 6 | 0 |
| Native LogUp | 9 | 24 | 0 |
| Total | 147 | 240 | 30 |

The six columns are sign slice, ReLU, index, correction value, tail difference
and shifted index. Index/value are required by the current indexed LogUp
interface; the other columns support the existing product/affine interfaces.
Their commitments are explicit, not falsely labelled virtual.

The old Max category (174 C / 240 O / 30 ranges) is gone. New sign/product,
clipping links and the difference range still have real cost. Index ranges
now use width15; the existing bit chunk layout splits 15 into 8+4+2+1 rather
than a single 16-plane chunk. Consequently their commitments increase from
6 to24 despite the smaller table. This is retained and disclosed; this task
does not claim that every individual PCS category decreases.

Actual GELU nested range times: RNE 9.616633 s; lower index 1.058844 s;
upper index 1.056334 s; tail difference 2.618238 s. Sign-slice opening time
.148737 s, ReLU product .093029 s, saturation zero product .065007 s.
Native lookup PCS Commitment .034133 s and Opening .173585 s are measured
subtimes, not the full lookup wall time. The detailed scope/event CSV is
authoritative. Range includes PCS work; nested times must not be added.

## Final real-model measurement

Same dedicated machine, Release, 60 valid/T64, 16 PCS threads, other arithmetic
serial, research32/PoW10. Previous numbers are the saved e0132694 run, not a
new alternating benchmark; both are single measurements.

| Metric | Previous | Optimized |
| --- | ---: | ---: |
| Commit s | .835421109 | .835737734 |
| Inference s | 1.383268687 | 1.234976820 |
| Prove s | 63.530044398 | 42.679151859 |
| Verify s | 1.588182737 | 1.306474600 |
| GELU Commit s | .006498818 | .003310838 |
| GELU Compute s | .027673430 | .015189697 |
| GELU Prove s | 37.209785611 | 16.021692621 |
| GELU Verify s | .637360339 | .348209310 |
| Static C | 28 | 28 |
| Proof C | 666 | 534 |
| Opening | 1042 | 853 |
| Range | 155 | 128 |
| Merge | 579 | 483 |
| Proof bytes | 25383022 | 19954551 |

Measured overall Prove reduction is 32.8%; GELU Prove reduction is 56.9%.
These are observed single-run comparisons, not a multi-run confidence claim.
Normal-path high-water RSS is 1012572 KiB, versus1051680 previously.
After Prove alone it is1012572 versus1005176; not every memory checkpoint
improves. The process including all negative controls peaks1543192 KiB,
versus1593404 previously. Full test-process CPU492.67%/wall75.623s includes
negative controls and must not be labelled Prove-only utilization.

## Coverage, identities and limits

Final executable source and actual regression status are in VALIDATION.md.
Real Model C/I/P/V, saved-proof separate-process verification and all output
integers passed. Component controls cover signed half-grid, zero, cutoffs,
out-of-table inputs, wrong sign/index/difference binding, missing relation,
wrong output and request binding. Existing full-model proof mutations,
configuration/table changes, Mask/Padding and upstream claim checks remain.

T16/L16 and T512/L65 have Commit/Inference, prefix reference and Padding checks,
not complete proofs. No native 512-token quality measurement is claimed.
At equal input/output fractional precision, odd translation can reverse an
RNE tie; the new correction variant explicitly rejects Fout<=Fin. It does
not silently reuse the selected argument for all historical configurations.
The selected Q12/Q14 configuration is unchanged.

Publication/proof versions are v7-gelu-symmetry / v19-gelu-symmetry.
DAG is b3cbaf7dcc5e09c9932d6868e0f411fe41ba7e1ee8194f348bddad1d368fccd4.
The old signed-table proof is intentionally incompatible. No claim of
unchanged proof bytes or commitment identity is made. Old records remain
under step4210-gelu. No new operator, security reduction or MLP second layer
was introduced.
