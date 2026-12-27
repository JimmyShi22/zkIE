# T512 functional range adaptation (candidate; not final acceptance)

This follows the original authorization to fix bucket functionality before optimization.
The original 500-token capture, failed baseline and independent oracle remain unchanged.
No optimization direction has started. The first failure is documented in CHECKPOINT.md.

## Options and selected scope

1. Keep signed28 Q/K: rejects the fixed genuine input (one Q, 36 K values). No filtering, clamping or precision reduction is acceptable.
2. Configure signed29 Q/K and retain the original inclusive Score interval [-2^60,2^60], enforcing that interval through existing virtual Range and Merge protocols. This is the selected functional candidate. It adds proof work and restricts acceptance to the existing downstream contract.
3. Widen Score/Softmax automatically: not selected. A symmetric Score bound 2^62 makes the generic subtraction envelope reach 2^63 before auxiliary offsets; this is outside the existing centered-field contract and requires broader changes.

## Integer capacity

Q/K remain Q24; the dot product remains Q48 with the existing 1/8 interpreted as Q51. Signed29 bounds each absolute operand by 2^28. Each product is at most 2^56 and the 64-term sum is at most 2^62. Goldilocks centered maximum is 2^63-2^31. The difference between this sum and a Score constrained to +/-2^60 has absolute bound 2^62+2^60, below that centered maximum. Host accumulation remains i128. No arithmetic or rounding changes.

The exact inclusive Score interval is expressed as the intersection of two existing 62-bit offset ranges: [-2^60, -2^60+2^62-1] and [2^60-(2^62-1),2^60]. Both individual intervals are centered-field legal. Their input claims and the downstream consumer claim are merged, then reduced through the existing MatMul relation. There is no independent Score commitment. This adapter does not terminate the returned claim.

Score/Softmax C, difference, quotient, lookup, clipping, normalization and probability contracts remain unchanged. V remains signed28 and Q24. Instance widths above29 are rejected; no bucket-specific precision or implicit fallback is introduced. The same selected configuration applies to T16/T64/T512; T only changes tensor shapes, not the dot-product inner dimension64.

## Configuration and compatibility

The Q/K width is an explicit Model instance parameter, included in ModelDefinitionId and frozen graph configuration. A changed relation envelope requires new block/Score proof versions and DAG identity. Old proofs are not represented as compatible. Width28 retains its inferred Score bound and does not execute the extra Score range adapter. T64 arithmetic/output must match the saved reference under both widths; costs under width29 are a new measurement, not a reuse of the old28-bit timing.

## Domain capacity repair

The existing range chunk layout used 20-n as an unsigned shift, although native tensor Shape already supports n through24. For n>=20 the candidate uses one bit per native-domain chunk; n<20 layout is unchanged. This preserves every bit, boolean and reconstruction constraint and does not enlarge the allowed integer interval. It may be expensive for T512; this is capacity repair, not a chunk-performance optimization.

## Verification status

Initial candidate compilation found a normal Rust claim-type adapter mismatch; fixed by explicit conversion between existing Evaluation and InputClaim types. A test initially referenced a private equality helper; its independent evaluation uses direct multilinear folding instead. Original logs are retained. Final component tests, real T512 C/I/P/V, independent replay, T64 checks and workspace regression remain pending until recorded below.

### Component checkpoint

Release model target compilation passed. Inclusive-bound tests (including +/-2^60 endpoints, out-of-range values and request/consumer binding) passed. Range chunk layout coverage for native domains16/19/20/21/22/24 passed. The configured29-bit real L500 Model Commit/Inference test passed: all393216 output integers including padding equal the unchanged independent reference. It also checked changed DAG/configuration rejection and unsupported width30 rejection. This is not full proof acceptance.

Observed independent Score extrema are -104665399688240014 and110924961679038219, within the retained contract. These observations justify attempting this fixed fixture; the explicit range relation, not the observed extrema, enforces the bound.
