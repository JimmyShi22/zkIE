> Historical component checkpoints: the subsequent whole-model results, revised source bounds and remaining limitations are in [ABD-REPORT.md](ABD-REPORT.md). Each individual entry below retains its original scope and date.

# D reciprocal-multiplier exploration: numerical checkpoint

These are offline calculations on the same 60 captured GPT-2 Block 0 tokens,
not a proof or final Model result. The input, native FP32 capture, weight and
A/B references are the same data as the A/B reports. The reference implements
Euclidean floor for the mean, the reciprocal and the final product, and retains
epsilon 1/100000. It computes the variance about the unrounded real mean.
Run reciprocal_reference.py with the fixture paths to reproduce; original
output files and logs remain in the task's authorized evidence location.

| Reciprocal | FP32 max | FP32 mean | FP32 P99 | FP32 P99.9 | Changed entries vs B | Remainder bits |
|---|---:|---:|---:|---:|---:|---:|
| Q7 | .0217340 | .000737721 | .00324344 | .00587210 | 35,479 | 46 |
| Q12 | .00225759 | .000329994 | .00112156 | .00142680 | 3,036 | 51 |
| Q16 | .00225759 | .000327770 | .00112324 | .00142680 | 221 | 55 |
| Q19 | .00225759 | .000327626 | .00112298 | .00142526 | 24 | 58 |

On this sample Q19 is the closest of these four to B. Q16 changes 221 of
46,080 valid outputs; the choice is not yet a proven cost/quality optimum.
The naive remainder bit counts are widths, not measured Range proof costs.
The reference also checks the product split and wrong quotient/remainder
predicates with unbounded host integers. It does not authenticate witnesses,
prove ranges, or establish any property of a proof implementation.

For Q19, using the candidate centered-input range
-2^58 <= X-A < 2^58 and epsilon, the reciprocal is at most 165,794,422,
which needs 28 total bits, not 19. With a 32-bit low limb,
L*B <= 712081620183428490 and
abs(H*B + carry) <= 11126275483751030; both are below the Goldilocks
centered limit 9223372034707292160, conditional on those input and B ranges
actually being proved. The complete (X-A)*B and squared normalization
terms still exceed one field element and require separately constrained limbs
and carries. These scalar bounds apply to every row for T16/T64/T512; they do
not establish the capacity or measured performance of an entire proof.

The narrower input envelope |X| <= 64 (Q51 integer magnitude <= 2^57)
implies a positive Q7 reciprocal, but the centered-value bound alone permits
a wider range. An abstract row within that wider centered envelope can round
Q7 B to zero and is explicitly rejected by the reference; this is not a claim
that such a row occurs in actual GPT-2 inference. Unsupported configurations
must be rejected or their additional range constraint proved.

All four configurations still need the exact multi-limb normalization and
remainder constraints, actual reuse of authenticated Range bit witnesses,
complete Claim closure, model integration, independent proof verification and
negative controls. The current Range proof keeps its bit roots/data internal;
the necessary reusable interface is not yet in place. No D proof, no
measured D PCS counts and no final recommendation are claimed here.

## Reciprocal Compute checkpoint

The experimental Graph row Compute implements exact mean-floor correction,
rational epsilon, adjacent-square reciprocal floor, signed Euclidean product
floor and affine output. It is not connected to a proof or the Model.
Release unit tests passed 2/2, log SHA256
`a002f08270aa818fc8ea9ca7e9bd36e9f7b3da70ad40b19c02d405668848935f`.
The separate Rust example compared all 46,080 valid outputs for each of Q7,
Q12, Q16 and Q19 against the independently produced bigint reference, and
checked the reference padding is zero. Log SHA256
`81817f0be8ff8122c146f0059f38e92e99f13250d666b37c6609b8d06edd5c6c`.
These are numerical checks on saved data, not range proofs or final acceptance.

The independent 20-bit limb witness script checked 60 rows for all four
precisions, including adjacent reciprocal bounds and row identities. Its log
SHA256 is `e499f24467fc1241d8456705026302250709f7d6a0596dcc4fa7250bac592189`.
This does not prove the carry trace or bind it to a Claim.

## Row limb statistics and mean column prototype

For Q19, the row Compute can produce remainder limb sums, signed Z×limb
sums and limb-product sums. On the 60 saved real rows, all 1,020 such values
matched a separate Python integer reference. The log SHA256 is recorded in
the run evidence. No source Claim or range proof is bound by this comparison.

An experimental signed mean-column graph was tested on three Q19 columns
derived from 60 real rows and zero-padded to 256 lanes. Three independent
component proofs verified; a separate unit test rejected an altered output.
The component inputs are separately committed fixtures: the example does
not establish their provenance, constrain their range, connect adjacent
carries or prove full LayerNorm. A first component-test compilation failed
because a verifier plan was consumed; the test was corrected and passed.

### Unified reciprocal LN1: offline comparison (60 valid tokens)

The exact-reciprocal Q12 candidate changes 384 of 46,080 valid LN1 outputs relative to the existing integer calculation, with maximum absolute difference 0.000244140625 and mean 0.0000020345052. The old row auxiliary values were checked against the saved fixture. This is an offline reconstruction, not a full-model run; downstream output and proof changes remain unmeasured. Candidate selection is not yet connected to the LayerNorm OpNode or a frozen model configuration.

Old integer output SHA-256: c61b4b2703f7774c992cb555de49abf2fe2bd7dc3514bba6a483fa9de54beac1; candidate: 7376fb2a899576a6dcc743df5844b6dbbc1d0e6b49cb36282e04018fcbebd1d3. Shared-product fixture SHA-256: 4616e4c351dc46a6c9c8fbaa2c21d85f5e0608836301029dbdb6588521495fea. These samples are not global error bounds.

### Shared adjacent-bound component

Using the same committed digit and carry tables across all columns, the Q19 adjacent-square component verified 58 relations and 119 input ranges on 60 real rows. It rejected an omitted relation and a changed relation claim. This test repeated the first real row into unused component lanes; it is not a model Padding test. It used 390 commitments and 720 openings including component range proofs. The reciprocal and variance input digits remain separately committed, not connected to the LayerNorm input, positivity constraints or the complete Block. It is not an end-to-end proof and does not demonstrate any cost target.

The first run returned `nonzero product column`: zero-filled unused lanes did not satisfy the nonzero public target. The standalone fixture was corrected to repeat a valid row; the earlier command output was not separately retained. The successful log and its digest are stored with the evidence.

### Shared reciprocal integer Compute candidate

The same frozen numeric configuration and Compute code ran two independent 768-feature instances: LN1 Q12 selected the direct-product candidate; LN2 Q51/Q19 selected the split-product candidate. Against the separately generated real-data integer references, each matched 46,080 valid elements. The range used for strategy selection comes from the configured input and reciprocal limits, not measured samples. This is Compute-only: neither the configuration nor either chosen strategy is connected to the formal LayerNorm proof or Block, and the range assumptions still require proof. No cost or end-to-end equivalence is established.

The first unit run failed with `reciprocal input shape or range` because its positive sample equaled the exclusive configured limit; the sample was corrected and the test passed. Both logs are retained in the evidence directory.

The adjacent-bound component now also expresses positive B using a range-checked predecessor and shared carry. The 60-row example verified 60 relation roots and 122 range proofs; it rejected missing and incorrect root claims. A separate Compute check showed that setting B and its predecessor to zero violates a root; this particular zero-B check was not an independent Verifier negative proof. The example still uses independently committed variance and B inputs and does not connect those values to the complete Model. Its component-only 398 commitments/734 openings are not an end-to-end cost.

### Variance numerator component

A shared limb relation expresses the variance numerator and checks the mean-remainder guard. With separate committed input statistics it passed 60 real rows at each Q12 and Q51, including 24 input range proofs and missing/wrong root-claim checks. Changing the mean remainder was checked at Compute, not by a standalone verifier negative proof. Component padding repeats a valid row and does not test the Model mask. S and the mean remainder are still not authenticated against X; the numerator is still not connected to the adjacent-bound component. Component timings and 72 commitments/112 openings per run are not full-model costs.

The first Q51 test returned `value opening`: the test verifier supplied zero as the lower bound for signed carry ranges while the prover used a negative lower bound. The test now supplies the same signed bound, and both failed and passing logs are retained.

### Shared variance-to-bound component

The variance numerator and adjacent-square constraints now use the same variance limb slots in one experimental graph. Its real-row Q51 component test passed 69 root claims and 138 range proofs, with 447 commitments and 823 openings in 3.100 seconds. Missing and altered root claims were rejected. The zero-reciprocal check is a Compute check. Squared-deviation sums and mean remainders remain independently committed inputs, so the result does not establish their connection to the original Block input or constitute a Model proof.

The variance/bound component now uses a common Graph composition function that rejects mismatched variance slots and limb widths. The first refactor compile failed because a local `roots` binding had been removed before its use; the saved compile log records the error. After fixing it, the 60-row component and mismatched-slot check passed. This adds no source or Block binding.

The shared composition now derives and checks the public reciprocal target from the configured input/reciprocal fractional bits, feature count and epsilon denominator; the component test rejects different precision and target constants. The initial caller compile missed the newly required precision argument; its build log and the corrected passing run are retained. This still does not bind the source statistics to the model.

### Shared row mean component

A shared mean relation now reduces per-feature quotient/remainder tables to four row claims and binds the three-digit B*RA value within the component. Real 60-row Q12 and Q51/Q19 fixtures each passed, including 20 range proofs and missing/wrong root-claim checks. The deliberately changed RA was checked against Compute, not as a separate verifier negative. Q/R, B and RA are still independently committed, not connected to the original input or a shared bit witness; the broadcast fixture is temporary and is not a native-shape Model benchmark.

The first attempt failed with `missing output` because unused square/cross statistics were included in the graph. A sums-only helper removed those unused nodes. The next attempt reached the negative check but indexed a nonexistent fifth claim; the check was corrected to an existing claim. Both logs are retained.

The mean component was also exercised with native 64-row B, RA, RHS and carry commitments and feature-domain Q/R tables. Both Q12 and Q51/Q19 real-row tests passed. Each remained a standalone component using independent commitments; no input/bit-source or Model closure is established. The first native test failed with `value opening` because the range verifier received the feature backend instead of the row backend. The corrected test passed, and the failure log remains available.

### Shared native B and mean-remainder commitments

A real-row component test now reuses the same native 64-row B-limb and RA commitments in the mean graph and the separate variance/adjacent-bound graph. It rejects replacement of a shared B root. The combined component run recorded 509 commitments, 919 openings and 4.840 seconds, including repeated range checks. Four unused rows repeat a valid row, so this is not a Model Padding test. Q/R and the row statistics remain independently committed and are not connected to X, the original bit witnesses, or Gpt2Block; there is no end-to-end acceptance yet.

### Signed row-statistic limbs

A reusable Graph relation checks three signed limbs against each row statistic. A Q19 component test on 60 saved real rows passed 13 decomposition relations, 39 digit range proofs and missing/incorrect-claim checks. Statistics are still independent inputs, not connected to the feature tensors, bit witnesses, variance columns or Block. This is a component result only.

### Shared row-square expansion

A Q19 real-row component reconstructed ten signed statistics and twelve radix columns, sharing symmetric cross-statistic slots. It passed 53 input range proofs and missing/incorrect root-claim checks. The signed digit capacity calculation was updated to include the negative endpoint of the stated range, and its unit test passed. The statistics and output still use independent commitments; neither their input source nor the output relation to S and B is closed, and no bit commitments were reused in this test. This is not Model acceptance.

The square expansion and adjacent-bound component now share the same B², S and B²S limb slots, and passed a 60-row Q19 component test. The square relation also accepts an instance shift: standalone Q12 and Q51/Q19 real-row tests both passed. These are not Model tests: the statistics and S remain independently committed, not tied to the feature input or shared bit witnesses; Q12 has not been integrated with the full bound component. The 103-root Q19 example made 718 commitments and 1,285 openings, so it is not evidence of the requested final efficiency.

### Feature statistics to row-square components

The Q19 component now computes the ten symmetric square/cross statistics from three Q/R feature chunks and binds them to the row bound/square component through the same ten native row commitments. A 60-real-row test passed; replacing a statistic root was rejected. The run recorded 755 commitments and 1,391 openings in 7.129 seconds, including separate component range proofs. Q/R remain independently committed and are not yet bound to X, A, B or the shared range bits; this is not a Gpt2Block proof or final performance result. Four component padding rows repeat one valid row.

### Shared Q/R product, mean and variance components

A Q19 real-row component run connected all three Q/R chunks to X-A and the shared B limbs, and reused those Q/R, B and RA commitments across separate mean, feature-statistic, variance and reciprocal-bound graphs. A wrong product claim and an omitted mean claim were rejected. This run used independent X/A commitments and did not connect the static affine relation, shared range bits or Gpt2Block; its 920 commitments, 1,675 openings and 14.655 seconds are the entire component run, not complete-model P/V timing. Its four unused rows repeat a valid row. The initial source-component build failed because the test example lacked an import; the failed build log is retained.

### Component affine output

The Q19 component now shares its Q commitments with an instance-configured affine relation and checks 46,080 valid output elements against the independent integer reference. The verifier rejected a changed output claim. The combined component run includes separate product, mean, square/bound and affine proofs: 965 commitments, 1,741 openings and 15.404 seconds. X/A and static weight roots are independently committed; authenticated Model roots, shared range bits, a unified serialized proof and Gpt2Block execution are not connected. Four unused component rows repeat a real row. These results do not establish A/B/D end-to-end acceptance or final performance.

### Configured direct and split product dispatch

A common product dispatch accepts the instance-selected direct or split strategy. The direct Q12 component and split Q51/Q19 component both passed real-row tests through this dispatch. The Q12 direct test used independent X/A/B/Q/R commitments; the Q19 component linked additional internal relations but still used independent X/A and unauthenticated model static roots. This is not yet one production LayerNorm OpNode, DAG identity binding, or a full model proof.

### Q12 component relation chain

The Q12 direct-product candidate also passed the same category of product, mean, variance, adjacent-bound and affine component relations for 60 real LN1 rows; 46,080 valid outputs matched its independent integer reference, and altered root/output and missing-claim checks were rejected. This Q12 run recorded 848 commitments, 1,567 openings and 9.592 seconds across all component checks. X/A and static roots are still independently committed, component padding repeats a valid row, and no Gpt2Block or default-LN1 proof has been changed. The earlier reported 384 changed LN1 elements remain an offline comparison against the old numerical semantics, not a full downstream measurement.

### Instance-derived limb domains

A frozen experimental instance now derives conservative per-row limb counts from configured ranges, epsilon and fractional bits. In the tested examples Q12 and Q51/Q19 need respectively one and three remainder limbs, three and seven squared-deviation limbs, and four and eight variance limbs. These are capacity planning values, not proofs. The actual selected Q19 product split is 29 bits, while earlier feasibility measurements used a manually selected 32-bit split; a 60-row component rerun using the selected split passed and matched the same integer reference. It recorded 992 commitments/1,768 openings over 15.597 seconds for all component checks; this is not a full-model performance measurement. The current proof graph still uses a larger fixed limb layout, so avoiding unnecessary Q12 work remains unfinished.

### Shape-derived square component

A separate experimental square component uses the frozen instance profile to select the number of remainder and output limbs. Q12 used one remainder limb, three statistics and five output limbs (74 C/105 O, 0.307 s); Q51/Q19 used three remainder limbs, ten statistics and ten output limbs (205 C/302 O, 0.965 s). These are independent component tests on 60 real rows, with independent statistic and output commitments; neither is an end-to-end model or a performance comparison of production operators. Integration with the bound and source paths, range-bit reuse and removal of the earlier fixed-size experiment remain outstanding.

### Shape-derived row constraint plan

An experimental row plan now selects its variance, reciprocal-bound and square limb domains from one frozen instance. Real-row component checks passed for Q12 (121 row terminals, 416 C/724 O, 2.219 s) and Q51/Q19 (207 row terminals, 715 C/1,274 O, 4.397 s); missing and wrong root claims were rejected. These timings include standalone range proofs and use independent source commitments, so they are not complete-model or production-cost results. The row plan still needs connection to feature input, shared bits and Gpt2Block. The first example compile referred to an obsolete local plan function; that failed log and the corrected results are retained.

The shape-derived row plan now accepts one B row tensor and derives its limbs inside the graph. Real Q12 and Q19 row component tests passed, and changing epsilon changed the row-plan identity. The identity is not yet attached to the Model ProofDAGId. A changed-epsilon test initially failed with `missing output` because a one-limb instance created an unused radix constant; that case was corrected, and its diagnostic log remains available. B/A/feature Claims and shared bit witnesses are still not connected to Gpt2Block.

### Shape-derived mean and square-statistic component checkpoint

The experimental mean relation now derives the number of remainder and row columns from the instance configuration. On 60 real rows with four repeated component rows, Q12 (`shift=12`, one remainder limb) and Q19 (`shift=58`, three remainder limbs) separately passed the component proof and verifier, input range proofs, missing/incorrect root rejection, and a changed-remainder compute check. Q12 recorded 36 commitments / 53 openings, 1.073 s; Q19 recorded 62 / 93, 2.135 s. Logs: `d-mean-compact-q12.log`, `d-mean-compact-q19.log`.

Square-statistic construction now accepts the instance-derived number of limbs. The aggregate component matched an independent host integer calculation and passed its component proof and verifier with the same data: Q12 0.309 s / 0.067 s, Q19 0.942 s / 0.152 s. Logs: `d-stats-compact-q12-final.log`, `d-stats-compact-q19-final.log`. An earlier log described the four repeated rows as padded; they are repeated fixture rows, not a model-padding test.

These are independently committed source components. They do not establish linkage to X, bit-witness reuse, full normalization, model padding, or Gpt2Block acceptance. The compiled plan identity is not yet bound into the model ProofDAGId. Preserve A/B and prior logs; D remains unfinished.

The shape-derived feature statistics are now tested against the row constraint graph using the same native row commitments. Q12 shares 3 statistics (427 commitments / 743 openings, 2.604 s); Q19 shares 10 (732 / 1342, 5.694 s). A replaced shared commitment, a missing claim, and an incorrect claim were rejected. Logs: `d-compact-stat-row-q12.log`, `d-compact-stat-row-q19.log`. Initial Rust E0382 compilation errors and use of the obsolete row fixture caused failures; both logs are preserved as `d-compact-stat-row-compile-failed.log` and `d-compact-stat-row-old-fixture-failed.log`, respectively. The corrected run uses the native-B row fixture. These are component tests: feature inputs are independently committed and are not yet linked to X, range bit witnesses, the mean relation, or Gpt2Block.

The compact mean graph was connected to the same feature commitments and the same native B and mean-remainder commitments as the feature-statistics/row graph. The Q12 and Q19 60-real-row component checks passed, including changed-B rejection: respectively 439 commitments / 771 openings, 2.874 s, and 752 / 1392, 6.198 s (`d-compact-mean-stat-row-q12.log`, `d-compact-mean-stat-row-q19.log`). Feature Q/R remains independently committed; X/product, source range-bit reuse, complete model binding, real padding, and end-to-end acceptance are not yet verified. Counts are component totals, not final model costs.

The compact feature/mean/row component now connects the configured product relation using the same Q/R feature and native B commitments; source and split-fragment range checks are included. Q12 uses the direct multiplication strategy and Q19 the split strategy. Both 60-real-row checks passed, including a wrong product claim: Q12 480 commitments / 841 openings, 4.746 s; Q19 949 / 1687, 14.756 s (`d-compact-product-mean-row-q12.log`, `d-compact-product-mean-row-q19.log`). X and A are still independent component commitments, not yet linked to Gpt2Block; range-bit witness reuse, authenticated model weights and true padding remain unverified. Component counts do not represent final-model costs.

The instance-derived component chain now includes the affine relation using shared normalized-input commitments. Q12 and Q19 each matched 46,080 valid reference outputs and rejected a changed affine output claim. Q12 totals: 531 commitments / 913 openings, 5.791 s; Q19: 1000 / 1759, 15.859 s (`d-compact-affine-q12.log`, `d-compact-affine-q19.log`). An initial missing Rust import caused a compilation failure, retained in `d-compact-affine-import-failed.log` and corrected before these runs. Q12 uses a direct product; Q19 uses a split product. These figures are for independently orchestrated components, not the full model. X/A and affine weights remain standalone component commitments; bit-witness reuse, authenticated model bindings, real padding, ProofDAGId integration and end-to-end validation remain outstanding.

A Rust host-side row-witness generator now derives limb counts from the frozen instance and emits the row-plan terminal order without loading the Python witness fixture. Against independently generated 60-row fixtures it matched all 120 Q12 or 206 Q19 terminals for each row; zero input was computed for the remaining four rows (`d-row-witness-generated-q12.log`, `d-row-witness-generated-q19.log`). The resulting row data was separately accepted by the component row proof and verifier, including its missing/incorrect claim checks: Q12 420 commitments / 722 openings, 2.355 s; Q19 719 / 1272, 4.403 s (`d-row-witness-proof-q12.log`, `d-row-witness-proof-q19.log`). The CLI-argument test failed once while adding the output option and was corrected; the failed log is `d-row-witness-output-cli-failed.log`. These are host/component checks, not Gpt2Block or full padding acceptance; witnesses still require complete source and claim binding.

An experimental tensor host-witness assembler now produces normalized values, remainder limbs, native row terminals, mean columns and split fragments from a frozen instance. Q12 and Q19 each matched all 46,080 valid output values and normalized/remainder inputs against saved reference fixtures, computed four zero-input rows, and rejected nonzero input padding (`d-tensor-native-q12.log`, `d-tensor-native-q19.log`). Its generated arrays were then used in the component proof chain, rather than loading the prior row witnesses: Q12 531 commitments / 913 openings, 5.934 s; Q19 1000 / 1759, 15.698 s (`d-tensor-native-proof-q12.log`, `d-tensor-native-proof-q19.log`). The component test keeps unmasked affine beta on zero rows; this is not verification of the model's output mask. The row generator's initial command-shell quoting error did not write source; the subsequent code compiled and ran. These component checks do not establish Gpt2Block integration, authenticated X/weights, bit-witness reuse, ProofDAGId binding, or full model acceptance.

The experimental tensor plan builder derives row, feature-statistic, mean, product and affine plans from a frozen instance and token/feature layout. Q12 and Q19 plans were constructed for T16/T64/T512; T64 host-compute checks found all component relation roots zero and 46,080 output values matched (`d-tensor-plan-q12.log`, `d-tensor-plan-q19.log`). T16/T512 were constructed only. The instance-derived plans were then used for the 60-real-row component proof chain with four zero-input rows: Q12 531 commitments / 913 openings, 5.830 s; Q19 1000 / 1759, 15.603 s (`d-tensor-plan-proof-q12.log`, `d-tensor-plan-proof-q19.log`). These are separate component proofs with reused commitments, not a full Model proof. Two initial Rust type/shape compilation attempts failed and were corrected; logs are `d-tensor-plan-compile-failed.log` and `d-tensor-plan-type-failed.log`. The tensor identity is included in this test binding but is not yet included in the model ProofDAGId. Authentication of model X and static weights, range-bit reuse, production claim routing and final acceptance remain open.

A reusable Graph-side tensor relation preparation interface now consumes the configured plans and a single host witness, prepares all five relation tables and checks their computed roots/output; scheduling is supplied by the caller. Q12/Q19 real T64 component checks passed and a modified normalized witness was rejected (`d-tensor-execute-q12.log`, `d-tensor-execute-q19.log`). The host tensor assembler now constructs its row plan once rather than once per token. These tests do not authenticate source data, establish proofs, or exercise Gpt2Block.

A verifier-owned semantic source map now identifies shared inputs across the five experimental plans. Its canonical encoding is included in the experimental tensor-plan identity; the model ProofDAGId is still not changed. Q12/Q19 mapping values matched the prepared tables on real T64 data (`d-tensor-sources-q12.log`, `d-tensor-sources-q19.log`). The independent component proof example was rerun with the updated identity: Q12 531 commitments / 913 openings, 5.942 s; Q19 1000 / 1759, 15.633 s (`d-tensor-sources-proof-q12.log`, `d-tensor-sources-proof-q19.log`). Those tests do not authenticate the upstream model or establish final claim closure.

The semantic-source layer now derives each source's native domain, static/dynamic category and configured range obligation, including the narrower high remainder limb. Q12/Q19 T64 source data was checked against these specifications and the prepared relation tables (`d-tensor-source-spec-q12.log`, `d-tensor-source-spec-q19.log`). This is an input check only; it is not a range proof and does not replace the corresponding proof obligations.

An experimental shared-source commitment preparation interface now deduplicates semantic sources in native domains and requires externally supplied static commitments and opening data. Q12/Q19 real-data host checks passed; missing static sources were rejected (`d-tensor-commit-q12.log`, `d-tensor-commit-q19.log`). The supplied static roots in these checks were freshly created test roots, not authenticated Gpt2Block weight commitments. This step does not establish range proofs, source claims, or any model proof.

The experimental shared-source range interface proves each configured source range once, binds the complete source-root list and plan identity, and serializes the proof. With test static roots, Q12 produced 2,859,110 bytes in 2.507 s and Q19 5,550,622 bytes in 5.884 s for prove + verify + negative checks (`d-tensor-ranges-q12.log`, `d-tensor-ranges-q19.log`); wrong request binding and substituted input root were rejected. This is not a full LayerNorm proof, does not authenticate Gpt2Block data, and does not yet reuse range bit witnesses for limb construction.

An experimental Graph-side composition now combines source-range proofs and the five configured relation plans, authenticates caller-supplied static roots, binds output claims and returns pending input claims. The standalone test closed those input claims by directly evaluating its input arrays; it did not route them through Gpt2Block. Q12 proof serialization/verification and negative checks produced 5,909,673 bytes in 5.742 s; Q19 produced 14,101,439 bytes in 15.322 s (`d-tensor-composed-q12.log`, `d-tensor-composed-q19.log`). Wrong output, static root, and request binding were rejected. Earlier Rust lifetime and claim-type errors are retained in `d-tensor-proof-lifetime-failed.log`. The current composition explicitly rejects token-bit sizes below the PCS minimum, so T16 proof execution is not supported by this experimental path. Test static commitments and standalone input evaluation are not real model authentication; bit-witness reuse, production masking, model ProofDAGId/claim integration and full end-to-end acceptance remain open.

The experimental composition also derives verifier-owned output evaluation claims for a public valid-prefix tensor, handles zero public padding with the internal affine beta value, and round-trips commitments in verifier-owned source order. Q12 and Q19 standalone proof serialization, verification, input-array evaluation and negative checks passed (`d-tensor-public-q12.log`, `d-tensor-public-q19.log`), at 5,912,297 and 14,107,647 proof bytes respectively. These remain standalone tests, not model authentication or end-to-end acceptance.

A non-default reciprocal LN2 option is now wired into the Gpt2Block lifecycle, with a distinct configured plan identity and proof prefix. Static gamma/beta are sourced from the existing LN2 commitments; three returned input claims are merged for routing to the residual producer. The original A and B paths and their encoding prefixes are retained in the implementation. `cargo check --release --locked --offline -p zkie-gpt2-124m-block --tests` completed (`d-model-compile.log`), with warnings. This is only a compilation checkpoint: real model execution, B-proof compatibility after this change, upstream claim closure, true padding, independent verification, and LN1/LN2 unification have not yet been validated. The experimental reciprocal proof currently rejects T16 because the row PCS domain is below the backend minimum.

At source commit `468555c8336973d467b11884fff259f08a96b106`, a non-default reciprocal LN2 path completed a first real Gpt2Block 60-token/T64 run (old LN1 still in use): Commit 0.502111 s, Inference 0.468263 s, Prove 34.135519 s, Verify 2.111817 s, 1,227 PCS commitments / 2,142 openings, proof 22,830,807 bytes. All 49,152 padded outputs matched the saved independent integer reference. An independent process verified the saved proof (`d-model-first/model.log`, `d-model-first/independent.log`; artifact hashes in `d-model-first/artifacts.sha256`). The previous saved B proof also verified with this source (`d-model-b-compat.log`). This is an intermediate result without research-test-hooks negative coverage, range-bit reuse, T16 proof support, or the required unified LN1/LN2 path. Final-source regression, A/B/D comparison and final acceptance remain outstanding.

The experimental tensor proof now accepts multiple output claims per chunk for upstream use. Q12 and Q19 standalone tests each verified two claims per chunk and rejected missing/wrong claims (`d-tensor-grouped-q12.log`, `d-tensor-grouped-q19.log`). The single-claim transcript remains compatible: the saved first D model proof was independently reverified (`d-grouped-old-proof.log`). This does not yet connect LN1 or establish its multi-consumer claims in the actual model.

On the saved intermediate D proof, a separate verifier with research test hooks rejected an omitted relation, omitted input bridge, changed source root, changed claim merge, and omitted LN2 (`d-model-first/controls.log`). The test initially referenced a nonexistent helper and failed to compile; the original log is `d-model-first/controls-compile-failed.log`, and it was corrected to use the existing public-commitment entry point. This does not replace final-source full-model negative coverage or the pending LN1 unification.

The optional LN1 instance has been wired through the same experimental tensor relation and grouped QKV output claims, using its own Q12 configuration and a separately bound instance identity. Existing A/B path encodings are retained. `cargo check --release --locked --offline -p zkie-gpt2-124m-block --tests` passed (`d-unified-model-check.log`). This is a compilation checkpoint only: the changed LN1 numerical output, actual QKV/Block proof, old-proof compatibility, performance, and final acceptance remain unverified. The new reciprocal LN1 proof is explicitly version-tagged inside the existing LayerNorm proof container.

At model source commit `8133a0cec7c12bb3357b1c5d8586f284a4567126`, the optional unified reciprocal LN1/LN2 path completed a first real 60-token/T64 smoke run: Commit 0.535600 s (includes model init), Inference 0.496462 s, Prove 33.995335 s, Verify 2.593264 s, 1,624 PCS commitments / 2,836 openings, proof 24,230,131 bytes (`d-unified-smoke/model.log`). The smoke test itself was added as an uncommitted test-file change at execution time; therefore the source commit alone does not identify the full test tree. The saved proof was independently verified against the separately constructed integer output (`d-unified-smoke/independent.log`). A standalone NumPy/Python reference, using independently saved reciprocal LN1 results and the real quantized weights/input, reconstructed QKV through LN2; all 49,152 outputs matched (`d-unified-reference/reference.json`). Its 46,080 valid outputs vs the native FP32 capture had max 0.002257586, mean 0.000327252, P99 0.001122633, P99.9 0.001425261. These are sample observations, not global bounds. Expanded saved-proof negative controls rejected omitted LN1/LN2/relation/bridge/score, wrong root/merge/mask/EXP/input/output/padding (`d-unified-smoke/controls-expanded.log`). Artifact hashes are in `d-unified-smoke/artifacts.sha256`.

This remains an intermediate experiment: T16 proof is explicitly unsupported by the experimental composition, range-bit witness reuse and Virtual reductions are not implemented, source counts and costs are high, final-source Workspace regression and final measured A/B/D comparisons are not complete. The `unified_reference.py` tolerance constant was corrected from 66 to 68 before the final reference rerun; the original sample happened to satisfy the narrower value. The reference uses the independently generated saved LN1 output rather than recomputing it in the same script.

The experimental T16 row-domain limitation was addressed by filling the PCS minimum-domain extra rows with a deterministically generated zero-input row witness; the logical T16 feature domain remains unchanged. On real first-16-row Q12 and Q19 inputs, standalone component proofs serialized and verified, each matched 12,288 reference outputs and rejected a changed output claim (`d-tensor-t16-q12.log`, `d-tensor-t16-q19.log`), with proof sizes 4,524,721 and 10,890,827 bytes. These are component proofs with test static roots and direct public input closure, not T16 Gpt2Block acceptance. T512 remains build-only for this experimental path.

After the PCS row-domain change, the unified model completed T16 and T512 Commit + Inference using the real fixture, including a 65-token request for T512 (`d-unified-buckets.log`); T512 proving was not run. A real T16 unified Block Commit/Inference/Prove/Verify round trip also passed (`d-unified-t16-model.log`). These are intermediate checks before final-source regression.
