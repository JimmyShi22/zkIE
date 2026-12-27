# Step 4.2.10 — configured real GPT-2 GELU

This stage extends the sole Gpt2Block entry through gelu_new after mlp.c_fc.
It does not include mlp.c_proj. The selected configuration is Q24 input,
nearest-even Q12 lookup grid, Q14 output, signed table [-5,5], constrained
zero/identity tails. A, D and older reduced-model research remain unchanged.

Final validation status and source binding: see VALIDATION.md.
The checkpoint is openai-community/gpt2 revision
607a30d783dfa663caf39e06633721c8d4cfcd7e; its activation_function is gelu_new.
The native input/output arrays are the same-run Block0 mlp.act capture from
the preceding c_fc experiment, first 60 causal tokens. No reconstructed
floating computation is labelled native evidence.

## Numerical choice

All 36 Fin10/12/14 × Fout12/14/16 × C4/5/6/8 numerical candidates are retained
in candidates.json and candidate-grid.csv. Only the selected configuration
has a complete real-model proof; no other candidate is described as proved.

Native c_fc input: min -6.51818514, max 11.74987411; absolute P99 2.97162951,
P99.9 4.21674694, P99.99 5.17165400. The selected rounded grid has 25 negative
and one positive tail positions out of 184320 valid elements. The sum of
absolute tail approximation error is 1.2620623e-6. There are 225 quantized
zeros. These are observations, not the allowed input bound.

| Q input/output, C=5 | GELU own mean error on same upstream integer input | End-to-end mean vs native FP32 | Signed table domain |
| --- | ---: | ---: | ---: |
| 10/12 | .000103858 | .000343545 | 16384 |
| 10/14 | .0000780613 | .000333922 | 16384 |
| 10/16 | .0000753742 | .000333077 | 16384 |
| 12/12 | .0000652337 | .000337180 | 65536 |
| **12/14 selected** | **.0000260467** | **.000326512** | **65536** |
| 12/16 | .0000196476 | .000325815 | 65536 |
| 14/12 | .0000615680 | .000336506 | 262144 |
| 14/14 | .0000161290 | .000326155 | 262144 |
| 14/16 | .00000649533 | .000325389 | 262144 |

Q12/Q14 is a tested compromise, not a proven cost optimum or a universal
minimum precision. Q16 output improves numerical quality without increasing
table item count; its complete proof cost was not measured. Q14 input
quadruples the signed table domain while the observed final mean improvement
is small relative to upstream error. No independent application quality SLO
was supplied.

| Selected error reference | Max | Mean | P99 | P99.9 |
| --- | ---: | ---: | ---: | ---: |
| Table vs gelu_new on the same rounded grid | .0000305158 | .0000152427 | .0000303053 | .0000304859 |
| GELU including input RNE, same upstream integer input | .000164232 | .0000260467 | .000111159 | .000138493 |
| Propagated upstream error, using floating gelu_new on both inputs | .006591486 | .000325249 | .002053797 | .003283415 |
| Full integer chain vs native FP32 GELU | .006496370 | .000326512 | .002056279 | .003285449 |

These are separate signed difference arrays before absolute statistics.
They are not obtained by subtracting error summaries. The native FP32
kernel differs from the float64 formula by max 2.43784e-7, mean 9.38171e-9.

## Table and mathematical bounds

MATH.md gives the signed RNE, parity, clipping and capacity derivations.
For |grid|>=5, a rational exponential bound is strictly below 2.335136e-7,
less than half a Q16 unit. When Fout>=Fin, identity/zero tails therefore
produce the same integer rounding as gelu_new on the grid, including the
endpoints. C4 does not establish this equivalence for every candidate.
Fout<Fin has half-grid translation cases; the present formal configuration
rejects those combinations rather than silently add another rounding stage.

The selected table has 40961 effective entries, padded to 65536, 327688
stored i64 bytes and 524288 raw padded field bytes (not total PCS memory).
table.py uses outward interval arithmetic at 80 decimal digits; every
nonzero entry is strictly inside one nearest-integer cell. Zero is exact.
Minimum distance from a rounding boundary: 0.0000283935 output integer units.
The table hash is b4103a65303511abef7a00678881690f64c2cac83de566283bb818ca43b7472e.
The interval script is reproducible numerical certification, not a
machine-checked formalization of real analysis.

The mathematical identity g(-x)=g(x)-x is exact. Nearest-even translation
needs care at ties: an odd integer shift can change the chosen parity;
Fout>Fin makes the shift even for every input grid point. A nonnegative table
would have 20481 entries/domain32768, halving raw table storage. Its extra
sign/absolute-value/recovery proof was not implemented or benchmarked.
The selected signed design has measured costs below; no unmeasured
symmetric-proof speedup is claimed.

A conservative global Lipschitz constant 3/2 gives a complete selected
activation error bound .000213623046875 relative to gelu_new of the same
upstream integer input. This includes input RNE and table/output rounding.
It is not a bound on the entire chain's error against FP32.

The certified upstream c_fc absolute integer bound is 12586235205000288,
not the observed max. Source values fit below 2^54. The nearest-even
relation uses conservative quotient/range bounds; scale-times-quotient,
remainders, maximum selection and the output affine relation stay below
the centered Goldilocks capacity. The host uses checked i128 where products
could exceed narrower intermediate types. T16/T64/T512 do not reduce across
tokens in GELU, so the per-entry integer bound is unchanged.

## Integration and retained commitments

Core owns configurable signed nearest-even composition of existing range,
affine and product relations. Graph GELU owns configuration, Compute trace,
tail selection, index bounds and heterogeneous lookup. The model owns
instance wiring, approved table and feature-chunk composition. Engine was
not changed; the formal entry remains Gpt2Block.

c_fc output is virtual. Each GELU input evaluation goes directly to its
corresponding Linear output claim, then LN2 and the existing upstream graph.
There is no independent c_fc output or public GELU output commitment.
Inference saves the GELU trace; Prove consumes it and generates only protocol
auxiliary data. Three feature chunks share one native table commitment.

Padding is not a free prover choice: the raw c_fc padding row is derived from
the authenticated LN2 beta and c_fc parameters; the corresponding static
GELU padding row is reconstructed for claim routing. Public positions beyond
the actual length must be exactly zero. This static padding calculation is
not verifier recomputation of the valid inference tensor.

The query domains per feature chunk are 16384/65536/524288 for T16/T64/T512;
the table domain remains 65536. Existing LogUp requires committed index and
lookup value columns; those and protocol auxiliaries are retained. The new
activation's static table adds one commitment. RNE and branch witnesses use
existing range/bit/merge mechanisms; repeated shifted range relations were
not removed merely to reduce counts.

| GELU proof category, three chunks | Commitments | Openings | Range proofs |
| --- | ---: | ---: | ---: |
| RNE witnesses and range internals | 84 | 126 | 21 |
| Two constrained maxima and range internals | 174 | 240 | 30 |
| Index/value columns | 6 | 0 | 0 |
| Index lower/upper bounds | 6 | 12 | 6 |
| LogUp multiplicity and inverse witnesses | 9 | 24 | 0 |
| Affine links and public-output reduction | 0 | 27 | 0 |
| Total | 279 | 429 | 57 |

Counts are from actual scoped metrics, including protocol-internal bit
commitments, not counts of original model tensors. The bit-range machinery
adds 192 merge sumchecks; the activation has 387 product-sumcheck events
including those nested inside range and merge. Do not add nested timer
totals to obtain wall time.


## Final measured performance

Same dedicated CPU allocation and release/security settings as the preceding
stage; environment.json records the CPU model and execution configuration.
The baseline below is the recorded 553a5cb7 c_fc stage, not a freshly repeated
baseline. Each number is a single run; no statistical speedup claim is made.

| Metric | c_fc baseline | Through GELU, final source |
| --- | ---: | ---: |
| Commit s | .842276 | .835421109 |
| Inference s | 1.226571 | 1.383268687 |
| Prove s | 27.097079 | 63.530044398 |
| Verify s | .957853 | 1.588182737 |
| Static commitments | 27 | 28 |
| Proof commitments | 387 | 666 |
| Openings | 613 | 1042 |
| Range proofs | 98 | 155 |
| Claim merges | 387 | 579 |
| Proof bytes | 13557218 | 25383022 |

GELU alone: Commit .006498818 s, Compute .027673430 s,
Prove 37.209785611 s, Verify .637360339 s. End-to-end Prove increased
36.432965398 s; the small difference from the GELU sub-timer is measurement
variation in the upstream work. No inference PCS calls were recorded.

Normal-path high-water RSS: 460732 KiB after Commit, 1005176 KiB after
Prove, 1051680 KiB after Verify. The process including all negative controls
peaked at 1593404 KiB; this is not the normal proof RSS. Full test-process
CPU usage was 502.80% and wall time 107.069 s, including negative controls;
it must not be reported as Prove-only CPU utilization. Allocation permits
16 PCS threads; other arithmetic remains serial.

GELU scoped Range Proof time was 34.785255 s, PCS Commitment 9.412283 s and Opening 15.563399 s. These overlap: Range includes its PCS work.
pcs-and-relation-scopes.csv contains every measured scope/event. The two
max branches and signed-RNE ranges dominate the new cost; selecting the
signed table avoided extra symmetry branches but does not establish a
global cheapest implementation. No optimization beyond the requested
activation integration is claimed.

## Coverage and limitations

The selected true 60/T64 Model includes every stage through GELU, compares
all 196608 output integers including padding, and verifies the saved proof
in a separate process. T16/L16 and T512/L65 have Commit/Inference, prefix
reference and padding checks; T512 uses the original 60 rows plus five zero
rows supplied as valid inputs. No full T16/T512 proof or native 512-token
quality claim is made.

Negative controls include wrong GELU index link, wrong rounding link,
missing GELU or feature-chunk proof, changed table/precision, output/input
changes, incompatible context/length, and existing upstream Mask, lookup,
range, static-parameter and missing-branch controls. Standalone tests cover
positive/negative half-grid and cutoff behavior. The complete frozen model
uses 16 PCS threads and otherwise serial execution, Release and unchanged
32-bit research security /10-bit PoW parameters.

Intermediate failures are retained: initial component compilation fixes;
an old test expected wider LN2 configuration to construct even though it
now exceeds the frozen GELU contract; default Workspace compilation exposed
missing test-feature gates; the first timing launcher lacked /usr/bin/time.
They are not counted as passing final validation. No ordinary test was
changed to ignored and no mathematical bound was weakened.

Timing measurements, final test counts, source identity, proof hashes and
remaining unmeasured items are in results.json, VALIDATION.md and the
artifact manifest. The nonnegative-table proof alternative and complete
proofs of other numerical candidates remain unmeasured. No mlp.c_proj,
new stage Model or additional performance optimization was added.
