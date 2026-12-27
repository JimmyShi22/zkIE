# Step 4.2.14 — Single Block architecture finalization

The mixed-policy real L60/T64 Gpt2Block passed Commit, Inference, Prove, Verify and a separate saved-proof verifier process. This report distinguishes that final execution from historical offline alternatives. Ordinary Workspace validation is recorded in VALIDATION.md. No multilayer execution, scheduling change or new proof protocol was introduced.

Measured executable source: **e8eaeb7e894728f211111d929a71f6df13f3b8bc**, tree **2a1e15b883d64038abc7f45d6d3d01a4a4093eff**. Subsequent report/evidence changes do not modify executable source. Baseline: **5ba9a7c9ffa54186846ff218bdead13085655b6a**.

## Final configuration and implementation

LN1 and LN2 normalization/affine use Floor through the same configured Core Rescale relation. Mathematical mean/root/inverse Floor is unchanged. Shared Q51→Q12, final Q26→Q12, Softmax Q51→Q14 and GELU Q24→Q12 explicitly choose nearest with ties toward positive infinity. Static table/weight quantization remains separate. Models owns each instance policy; Graph consumes it, and Core owns offset derivation. Current Softmax's certified budget supports nearest; a Floor Softmax policy is explicitly rejected, not silently assigned the nearest budget.

Publication definition v9 binds layer index, LN policies and all external conversion policies. Node/graph numeric contracts freeze them too. Six policy mutations and a layer-identity mutation are rejected in the final model test. Layer index provides identity/configuration plumbing only; no other layer was executed.

Block now owns the LN1, QKV, Score, Softmax and later operator states separately. Temporary construction bundles are consumed; execution views borrow sibling states without owning upstream components. There is still one public Model. Standalone historical component adapters are test-feature-only. Verifier initialization approves existing states instead of rebuilding and discarding upstream subtrees. Cross-operator timers belong to Block.

Rescale's outer Witness no longer duplicates Core quotient/remainder buffers. LN2's reordered remainder and duplicate beta buffers are removed. Necessary output/layout buffers remain; this is not a claim of zero-copy execution. See [DESIGN.md](DESIGN.md), [MIGRATION.md](MIGRATION.md) and the repository directory listing.

## Measurement

Same real GPT-2 124M Block0 input/weights, L60/T64, 12 heads, Q14 EXP/Q15 probability/Q12 Block I/O, Release, CPU affinity 0–15, PCS16 and otherwise serial, unchanged 32-bit research security/10-bit PoW. One final mixed measurement versus the saved baseline; not repeated statistical benchmarking.

| Metric | 4.2.13 all half-offset | 4.2.14 mixed |
|---|---:|---:|
| Commit seconds | 1.197519198 | 1.193475114 |
| Inference seconds | 2.413192599 | 2.305231686 |
| Prove seconds | 37.761100842 | 34.824061268 |
| Verify seconds | 1.290104907 | 1.189682197 |
| Static commitments | 34 | 34 |
| Dynamic proof commitments | 507 | 459 |
| Openings | 796 | 736 |
| Range proofs | 121 | 109 |
| Claim merges | 483 | 435 |
| Proof bytes | 18,322,178 | 16,795,158 |
| Normal HWM before negative controls KiB | 1,218,424 | 1,139,932 |
| Whole test HWM including controls KiB | 2,259,596 | 2,245,320 |

Prove improves 7.78%, Verify 7.78%, proof size 8.33%, normal HWM 6.44% in these samples. Whole final test including controls takes 69.569s at 470.5% CPU (100%=one core); this is not proving-only CPU. Separate verifier: 2.382s including initialization/static authentication, HWM 417,712KiB. T16/T512 combined basics: 21.462s, HWM 1,649,372KiB; not a 512 proof measurement.

### LayerNorm range change

For divisor d and offset b, authenticated quotient q∈[q0,q1] and remainder 0≤r<d imply numerator ∈[d q0−b,d q1+d−1−b]. Existing checked field-capacity conditions remain. The complete reconstructed interval fits the configured numerator interval with LN Floor; half-offset crosses its lower bound. A unit test covers both instances. Therefore only the now-implied numerator range proofs disappear.

| Conversion event scope | Baseline C/O/Range | Mixed C/O/Range | Range time old→new seconds |
|---|---:|---:|---:|
| LN1 product conversions | 36/72/18 | 18/48/12 | 3.131416→1.608744 |
| LN2 product conversions | 60/96/18 | 30/60/12 | 3.353107→1.685016 |
| Shared input Rescale | 24/27/6 | 24/27/6 | 1.034357→1.066187 |
| Final output Rescale | 9/10/2 | 9/10/2 | 1.243666→1.263020 |
| GELU input Rescale | 18/30/6 | 18/30/6 | 3.874891→3.935878 |
| Softmax input Rescale | 13/19/3 | 13/19/3 | 2.743884→2.770369 |

The 48 C, 60 O, 12 Range and 48 Merge reductions are accounted for by the two LN conversion scopes. No other range deletion is inferred. Range time includes nested PCS/Sumcheck and must not be added to them.

| Inclusive component timer | Prove seconds | Verify seconds |
|---|---:|---:|
| LN1 | 4.935058 | 0.248306 |
| QKV direct Linear | 0.461431 | 0.005874 |
| Score MatMul relation | 0.000743 | 0.000250 |
| Q/K/V operand ranges | 1.265242 | 0.013933 |
| Softmax | 8.584301 | 0.156468 |
| EXP lookup (nested) | 8.421592 | 0.127302 |
| Attention×V | 0.636746 | 0.007201 |
| Attention output projection | 0.239633 | 0.003099 |
| Residual1 claim | 0.000795 | 0.000786 |
| LN2 relation | 5.256936 | 0.315471 |
| LN2 input range / pre-merge verifier | 1.071141 | 0.132012 |
| Shared X12 consumer merge (nested) | 0.069779 | 0.067854 |
| c_fc | 0.450023 | 0.005854 |
| GELU | 9.938280 | 0.205677 |
| c_proj | 0.469430 | 0.005442 |
| Final Rescale prepare / range verifier | 1.270994 | 0.018167 |
| Final Rescale reduction | 0.017942 | 0.011977 |
| Add2 reduction | 0.011637 | 0.011225 |

Timers overlap and prover/verifier boundaries differ where noted. Detailed node, metric and scope CSVs record all actual counters; they are not an additive wall-time partition.

## Four policies and maximum coordinates

Same frozen input/weights and native FP32 reference, active 60×768 only. Historical outputs are reused. Uniform Floor is offline-only and is not the old 4.2.12 archived Floor splice. Archived RNE uses Floor inside LN; previous all-half-offset and new mixed have complete model proof evidence in their respective rounds.

| Policy | Signed mean | MAE | Max | P99 | P99.9 | RMSE | Max token/channel (zero-based) |
|---|---:|---:|---:|---:|---:|---:|---|
| 4.2.12 RNE mixed | -0.0000816994 | 0.002575554 | 0.061082840 | 0.010593863 | 0.047321040 | 0.004105409 | 16 / 373 |
| 4.2.13 uniform Floor | -0.0003241870 | 0.002547301 | 0.057145119 | 0.010450563 | 0.043651375 | 0.003990428 | 50 / 266 |
| 4.2.13 all half-offset | 0.0000785550 | 0.002901955 | 0.114295959 | 0.010641396 | 0.030556107 | 0.004032943 | 0 / 138 |
| 4.2.14 mixed | -0.0000816835 | 0.002575551 | 0.061082840 | 0.010593863 | 0.047321040 | 0.004105570 | 16 / 373 |

At the union of maximum coordinates, these are the **actual Q12 integer outputs**, not unrelated maxima presented as one element:

| token/channel | Same FP32 | RNE | Uniform Floor | All half-offset | Mixed |
|---|---:|---:|---:|---:|---:|
| 0 / 138 | 106.71041107177734 | 436870 | 436863 | 437554 | 436870 |
| 16 / 373 | -18.42890739440918 | -75735 | -75710 | -75680 | -75735 |
| 50 / 266 | 12.627213478088379 | 51514 | 51487 | 51810 | 51514 |

Divide each integer by 4096 before comparison. [max-coordinate-union.csv](max-coordinate-union.csv) includes signed/absolute errors and frozen shared-input/LN2/MLP intermediates at all 12 combinations.

At (0,138), all-half-offset has skip=-1859 and MLP=439413; mixed has skip=-1858 and MLP=438728. The output difference is therefore -684 integer units, with both branch changes visible. LN2 values are -858 versus -855 there. This describes observed propagation, not an independent causal decomposition of nonlinear layers. At (16,373), mixed and RNE both have skip=-56726 and MLP=-19009; their worst errors coincide here. They are not globally bit-identical (different output hashes).

The previous frozen-input attribution remains valid: the four LN Floor→half-offset sites changed 23,020/22,945/23,160/22,744 of 46,080 active values; changes span the upper-half remainder interval. RNE→half-offset changed 17 of 184,320 GELU inputs at even-quotient exact ties and zero values at the other frozen RNE sites. Every changed integer was +1. It would be incorrect to attribute the entire Max/MAE change to 17 ties. Mixed improves MAE and Max versus all-half-offset, while RMSE and P99.9 worsen slightly; it is not uniformly superior and no global quality guarantee is inferred from one capture. No extra full proof was run for this comparison.

## Block I/O contract: two separate questions

Current compiled Q12 input contract: **[-32768,32767]**, shared by LN1 and Residual1. LN2's Q12 input contract is signed19, **[-262144,262143]**. Q12 alone does not imply magnitude compatibility.

The actual static c_proj output absolute bound is **3,441,523,364,982,656** at Q26. The conservative Q12 bound is ceil(that / 16384) = **210,053,916,320**. Adding the authenticated shared-skip absolute bound 262,144 gives the current producer interval **[-210,054,178,464,+210,054,178,464]**, requiring signed39 bits. It matches the old numeric value after recomputation from the current configuration; it is not an observed maximum or a copied assertion. Padding outputs are exactly zero.

| Question | Result |
|---|---|
| Do active sample outputs fit next same-config LN1/Residual signed16 input? | **No:** observed integers [-288922,436870], signed20 required. |
| Does the static producer interval imply that consumer interval? | **No:** signed39 producer bound is much wider. |
| Do equal Q12 fractions establish compatibility? | **No.** |

The current model rejects out-of-contract inputs. No clamp, silent range relaxation or multilayer execution was added. A later layer configuration/range decision and corresponding validation remain necessary. T16/L16 and T512/L65 compile/configuration, Commit/Inference and padding basics pass; neither received a complete proof in this round.

## Remaining commitments, openings and reductions

Static 34 commitments authenticate native weights, bias, LN Gamma/Beta and shared tables. Dynamic auxiliaries retain required LN A/B, Softmax C, range-bit witnesses, lookup multiplicities/inverses and mathematical division/root relation data. Public input/masks use verifier evaluation; inter-operator tensors, Linear accumulators/outputs and shared Rescale outputs remain virtual. Existing source-aware merges preserve all consumers. No equal-value-only deduplication was added.

Proof PCS C time is 7.872s and O time 15.434s, nested inside protocol timers. Sumcheck instrumentation records 4 linear, 767 product, 365 multiplication-reduction and 318 range-bit-merge events; these are layered categories, not a sum of independent calls. Booleanity/reconstruction and merge internals explain many repeated categories. [prove_scopes.csv](prove_scopes.csv) is the exact innermost event partition, while node timers are inclusive. [pcs-scope-counts.json](pcs-scope-counts.json) groups event scope names, not a replacement for data ownership attribution. Some deferred LN work is logged under the enclosing QKV scope; avoid treating those labels as exact operator boundaries.

Existing required range and lookup witnesses were not aggressively redesigned. This round removes only the strictly implied LN conversion ranges and redundant host buffers/builds. Old historical nearest-even arithmetic remains compiled under a research namespace for reduced regression nodes; it is not used by the formal 124M Block.

## Identity, coverage and evidence

New DAG: **c8d4ce5cdc63d07cc0ccc24104c6c08a9c2bc962e7d383588682a0c95733519a**. Old DAG: b6365bdc7e630c027340200817b1b8e21ad16a3d7a8f0e9013fb45c10936f65d. Mixed rounding/configuration binding deliberately changes model/DAG identity and proof bytes. Previous all-half-offset bytes parse but are rejected against the new publication. Pure ownership/module moves do not rename Transcript identifiers. No cross-policy proof compatibility is claimed.

Final output 49,152 integers, GELU 196,608 integers and shared/LN2/c_fc/c_proj/MLP-Q12 intermediates match the independent integer oracle including padding. The final test passes 41 existing proof mutation controls, request/length/input/output/padding/shared-branch checks, six new rounding-publication controls and layer identity binding. The saved-proof verifier loads the publication without model recommit; its existing 15 projection/MLP static-authentication commitments are explicitly logged.

Proof SHA256: **fd3e6469ef5fe065df1ab10f30054762d99060e301ae05a058c82b50fe795ad2**. Binary SHA256: **bb92c20f7a578b6e2b4f3d88a616c4e7c7c672d5bc9f48097404c942f8b42738**. Replay includes public Q12 input/output, L/T, publication/identity, successful proof, binary/source/weight pins, checksums, logs and commands. Large files remain in retained internal storage, not Git. Historical RNE/Floor/all-half-offset evidence stays separate and unchanged. See EVIDENCE.md and REPRODUCE.md.

Limitations: one real capture and one final performance sample; no T16/T512 complete proofs, no new layer, no statistical performance confidence interval. Optional peer-configuration environment paths were not supplied; direct policy/precision/weight/table rejection checks were run instead. Initial compile errors from explicit configuration arguments, renamed fields and borrowed view lifetimes were corrected; raw intermediate logs are retained and are not counted as passing validation. Remaining compiler warnings are recorded; no warning-free claim.
