# Step 4.2.12 — complete single Q12 Transformer Block

Final real60/T64 C/I/P/V, independent saved-proof verification, stage integer references and mutation controls passed. Workspace/build/fmt results are recorded in VALIDATION.md. No multilayer execution is included.

## Source and semantic migration

Base: 189feacca7f73a0acce6faadcaaf1d90ed212258. Final tested executable source: 19c5aa982d6fc6fc2bdd5b9ea3a056aad80e955d; tested tree: ce5cc33397f4fea4e85fdc2bbc71cc33453644cd. Later delivery changes contain reports/evidence only.

The old LN2 input used signed floor. The approved production migration uses RNE on Q51→Q12 and Q26→Q12. This intentionally changes LN2 and downstream integers. The old source, verifier, saved proof, public commitment and numeric records remain preserved (ARCHIVE.md). No second production graph is maintained.

One shared X12 DataNode and stored inference witness feed LN2 and Add2. Add2 computes Y12=X12+M12 exactly. Generic Rescale/Core nearest-even relations derive shifts from instance precision; generic Add and Engine Claim Merge carry both branches upstream. RNE auxiliaries bind before downstream challenges. Prove reuses stored conversion witnesses.

The public output is [T,768] Q12; c_proj, X12 and M12 have no independent tensor commitments/openings. Necessary parity, remainder and range/bit witnesses remain authenticated. Security parameters and numerical constraints are preserved.

## Comparable setup and performance

Same test machine/input/checkpoint as Step 4.2.11, Release, exclusive CPU affinity 0–15, 16 PCS threads, other computation serial, research security 32 bits / PoW 10 bits. These are research settings, not production-security claims. The old benchmark ends at c_proj; the new benchmark adds Add2 and changes the first conversion.

| Metric | Step 4.2.11 floor prefix | Complete Q12 Block |
|---|---:|---:|
| Commit seconds | 1.178497644 | 1.195310574 |
| Inference seconds | 2.310311506 | 2.204745933 |
| Prove seconds | 43.093944319 | 50.258407070 |
| Verify seconds | 1.318745794 | 2.194028594 |
| Dynamic PCS C | 534 | 617 |
| Opening | 859 | 987 |
| Range | 128 | 150 |
| Merge | 486 | 545 |
| Static Commit C | 34 | 34 |
| Proof bytes | 20079851 | 23171468 |
| Normal HWM KiB | 1228884 | 1193316 |
| HWM including negatives KiB | 2256796 | 2272004 |

Wrapper CPU includes initialization and negative controls, not Prove-only utilization. Final wrapper wall 113.898s, process CPU 408.83%.

## Added costs and PCS classification

| Operation / wrapper | Prove seconds | Verify seconds |
|---|---:|---:|
| Final RNE + Add2 inclusive | 3.583977275 | 0.251192574 |
| New RNE preparation/ranges | 3.375159826 | 0.067585078 |
| Add2 reduction/public evaluation/binding | 0.045113618 | 0.044680200 |
| New rounded-consumer merge wrapper | 0.046199063 | 0.044257010 |
| New RNE reduction/openings | 0.115380319 | 0.093234620 |
| Shared X12 merge wrapper, three chunks | 0.274509133 | 0.271901027 |
| LN2 relation excluding input Rescale | 5.421628296 | 0.454300048 |

Wrapper timers include encoding/binding and public evaluation. Nested timers are inclusive and must not be added to their parents. Inference: new conversion 0.003378813s, Add2 0.000114733s, shared first conversion 0.003033390s.

- New final RNE: 32 C / 44 O / 7 Range. Seven protocol auxiliary columns plus 25 range/bit commitments; 31 range openings, six affine openings, six product openings and one remainder opening. Input and rounded-output tensor C/O are zero.
- Add2 itself: 0 C / 0 O / 0 Range. Its skip evaluation remains an upstream obligation.
- First conversion migration: LN2 direct C 5→23 (three remainders become 21 RNE auxiliary columns; two LN auxiliaries remain). LN2 range C 28→61, O 33→81, Range 8→23. New affine/product openings add 18+18. Net first conversion: +51 C / +84 O / +15 Range.
- Combined increment: +83 C / +128 O / +22 Range. Static Commit stays 34. No independent X12/M12/c_proj/accumulator commitment.
- Each shared X12 feature chunk merges the LN2 consumers, skip consumer and rounded-range obligation, then reduces through one first RNE. LN2 direct Merge stays four (three chunks plus residual source). New final rounded Merge is one; remaining Merge growth is range-internal.

Full measured PCS scopes and relation timings are retained internally as report/pcs-and-relation-scopes.csv and report/results.json, covered by the delivery evidence manifest. Retained parity/remainder/range validation and binding overhead is not optimized further in this task.

## Whole-chain measured breakdown

These are recorded relation/wrapper timers, not an additive partition of total wall time.

| Scope | Prove seconds | Verify seconds |
|---|---:|---:|
| LN1 | 4.925909696 | 0.248234823 |
| QKV Linear | 0.470880073 | 0.005969720 |
| Score tensor relation | 0.000745422 | 0.000251145 |
| Q/K/V operand ranges | 1.266797100 | 0.014014745 |
| Q/K/V view merge | 0.014999737 | 0.001044083 |
| Softmax | 12.361845196 | 0.215091813 |
| Attention x V | 0.643359541 | 0.007263829 |
| Attention output projection | 0.237047209 | 0.003059896 |
| Residual1 claim | 0.000836354 | 0.000775066 |
| LN2 + first Rescale + merges (inclusive) | 9.606392186 | 1.056425362 |
| c_fc Linear | 0.461663856 | 0.005837546 |
| GELU | 16.155348310 | 0.344608799 |
| c_proj Linear | 0.461225752 | 0.005483915 |
| Final Rescale + Add2 (inclusive) | 3.583977275 | 0.251192574 |

| PCS phase | Event | Calls | Recorded seconds |
|---|---|---:|---:|
| commit | pcs_commit | 34 | 1.062581742 |
| prove | pcs_commit | 617 | 11.513839177 |
| prove | pcs_open | 987 | 21.665919898 |
| verify | pcs_commit | 12 | 0.001000785 |
| verify | pcs_verify_open | 987 | 0.860266974 |

Verify-phase commitments are the retained authentication operations, distinct from the 34 model-static and 617 proof-dynamic commitments. Independent verifier initialization additionally records 15 static authentication commitments. Counts from nested scopes are not summed again.

## Integer and native FP32 results

All 49,152 final integers (46,080 valid; 3,072 padding) match the independent reference. Shared input/LN2/c_proj/M12 each match 49,152 values; c_fc and GELU each match 196,608. Public padding is exactly zero.

| Full Block vs same-run native FP32 | Value |
|---|---:|
| mean | 0.00257555353164 |
| max | 0.0610828399658 |
| p99 | 0.0105938625336 |
| p999 | 0.0473210401535 |
| rmse | 0.00410540942142 |

Each RNE has a theoretical 2^-13 real-unit bound; combined rounding at fixed c_proj is at most 2^-12. This excludes nonlinear propagation through LN2/MLP. Statistics are computed on difference arrays; error summaries are never subtracted.

| Comparison | Mean abs | Max abs |
|---|---:|---:|
| first_rescale | 6.08953077647e-05 | 0.000122065102873 |
| second_rescale | 6.14371635796e-05 | 0.0001220703125 |
| sum_rounding_effect | 8.17271491622e-05 | 0.000243634997769 |
| upstream_residual | 0.000679063989046 | 0.0207352559082 |
| upstream_projection | 0.00248510414308 | 0.0649335384369 |
| unquantized_skip_same_projection | 0.00257304614758 | 0.0613052007572 |
| offline_no_early_rescale_float_chain | 0.00195071327979 | 0.0287725098914 |

The unquantized-skip reference holds actual Q26 projection fixed. The no-early-rescale floating chain starts from the same integer residual and uses real-valued LN2/MLP with original weights: offline reconstruction, not native capture or a second proof path. The native target is same-run layer0.block.output.

| RNE vs floor stage | Changed valid integers | Mean abs real-unit difference | Max |
|---|---:|---:|---:|
| ln2 | 12924 | 8.1565645006e-05 | 0.000732421875 |
| fc | 184309 | 0.000442319818022 | 0.00380450487137 |
| gelu | 117665 | 0.000123284591569 | 0.00323486328125 |
| projection | 46080 | 0.000882275851392 | 0.0146354138851 |

First conversion changed 23207 of 46,080 valid integers. Old-floor full-Block composition is offline only; its comparison is retained in the internal numerical summary. Its FP32 mean/max are 0.002526723036/0.058854103089; new-minus-old floor composed output mean/max are 0.000900734795/0.014404296875.

## Capacity, identity and limits

Authenticated c_proj bound 3441523364982656; rounded M12 bound 210053916320; Y12 bound 210054178464. Bounds use static weights and enforced upstream contracts, not samples. MATH.md records parity, signed remainder and no-wrap conditions. T16/T64/T512 share these elementwise bounds; upstream bucket-specific contracts remain enforced.

New DAG: 61e27b212ccf2ac5333cde40e751bfd2777a6cb1110d2515f14701b39db780af. Proof/publication encodings are v21-block-output-rne / v9-block-output-rne, and model definition identity is updated. Old proofs are preserved, with no compatibility claim across the semantic change. Successful pre-instrumentation and final proof bytes match exactly; SHA256 is in evidence.

T16/L16 and T512/L65 run basic construction, Commit, Inference, prefix/padding and capacity checks. T512 uses 60 captured tokens plus five valid zero-input rows; no 512-real-token or T512 full proof is claimed. Only real60/T64 has complete proof acceptance.

See VALIDATION.md for runtime/build results, failure fixes and evidence hashes. Replay artifacts, raw logs and complete counters stay in the authorized evidence store; REPLAY.md describes verification without regenerating a proof. Only concise documentation and reproduction scripts are committed.
