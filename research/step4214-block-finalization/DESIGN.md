# Single Block finalization

## Frozen conversions and range reuse
For s>0, d=2^s, the existing Core relation is x+b=dq+r, 0<=r<d.
Floor uses b=0; nearest ties toward positive infinity uses b=d/2.
No new protocol is introduced. LN1/LN2 normalization and affine choose Floor;
external shared input/output and Softmax/GELU input conversions choose nearest.
Mean, square root and inverse keep their mathematical Floor definitions.

For authenticated q in [q0,q1], reconstruction lies in
[d*q0-b, d*q1+d-1-b]. The existing numerator_range_implied check requires this
entire interval to fit the configured numerator interval, in addition to its
centered-field difference/capacity checks. A unit test covers both LN instance
configurations: Floor satisfies the implication; half-offset crosses the same
lower endpoint. Restoring Floor permits the existing implementation to omit
those duplicate numerator proofs. No bound is removed on sample evidence.

The Softmax supported probability budget still requires its explicit nearest
policy; unsupported Floor policy is rejected rather than silently assigning the
same half-grid budget. GELU static correction entries remain nearest-even;
its dynamic input policy is explicit and separate. Model-level policy mutations
must fail publication validation.

## Ownership and reuse
Block owns LN1, QKV, Score, Softmax and all later local states. Temporary
construction bundles are consumed, and execution views borrow sibling states
for model composition. They are not new Model implementations and do not own
an upstream subtree. The common Graph OpNodes and Core proofs remain single
implementations. Standalone historical stage adapters remain test-feature-only.

Verifier initialization sets approved identities on the already created local
states instead of constructing and replacing nested QKV/LN subtrees. Block
owns cross-operator timers. The Rescale adapter retains one Core Witness buffer
and returns slices; LN2's extra reordered remainder buffer is removed.

## Claim/PCS review
- Public input and deterministic masks terminate by verifier evaluation.
- Shared Q12 input merges LN2 and residual consumers by DataNode/chunk.
- Both residual additions and exact scale alignment use linear evaluation;
  no new product Sumcheck or PCS is introduced for addition.
- Linear outputs/accumulators and inter-operator tensors remain virtual.
- Q/K/V consumers and their range claims use the existing source-aware merge.
- Softmax P remains virtual through its consumers, mask relation and EXP source.
- LN A/B, Softmax C and protocol-internal range bits/lookup multiplicities remain
  bound as required by the existing relations.
- No deduplication based merely on equal values or an observed sample is added.
  The existing collector retains every consumer obligation and keys sources by
  DataNode/chunk. Equal points with distinct bindings are not collapsed.
Actual counts and retained scope costs must come from the final execution log;
nested protocol timings cannot be summed as independent wall time.

## Compatibility and I/O
The mixed policy changes numerical identity; definition v9 explicitly binds LN
and external conversion policies and layer index. Pure state/file moves do not
change transcript protocol labels or serialization field order. A previous
uniform-half-offset proof must not verify against the new publication.
The final public output is Q12, but Q12 says nothing about the allowed magnitude.
Report static output endpoints and observed active endpoints independently.
No multilayer execution or clamp is introduced.
