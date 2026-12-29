# Scoped range composition

The numerical interval is unchanged. For minimum m and width w, write
x-m = sum(c_j 2^(j b)), each c_j in [0,2^min(b,w-jb)).
The existing tagged LogUp GKR checks each lookup chunk against the public
identity table i -> i, with the exact valid prefix for the partial top chunk.
The existing affine relation binds the original column to the weighted sum.
Widths and centered endpoints use the existing checked_bounds contract; no
sample maximum is used to change the interval. A verifier checks the public
table evaluation sum(r_i 2^i) and still verifies the registered PCS opening.
Multiplicity and all GKR obligations use the existing implementation.

For the 37-bit remainder, 16+16+5 decomposition retains the top five bit
planes. Endpoint projection selects bit4 of that authenticated top chunk,
which is original bit36. The existing full-remainder split, flag product and
endpoint zero relation remain in place. The 25-bit tail uses16+9 lookup chunks.
The original remainder, tail, clipping, Mask and EXP relations are unchanged.
The new option is frozen in ModelDefinitionId, Node configuration, DAG and
relation binding. It cannot be selected only by a prover.

Only data from the real forward Trace is used in component timing. Export
reconstructs the two original range inputs from constrained bit tensors and
checks each bit. Those files remain internal. Bare component timings exclude
the production endpoint's retained five-bit path; only the final full Model
run establishes net benefit. The component's common input commitments and
static identity table setup are listed separately in its logs.

The production candidate registers one common identity table per request; it
is public and reusable within that request, not a claim of zero table cost or
publishing-level reuse. Index/value are one logical chunk column; endpoint
flags, multiplicities and retained top bits remain separate required witnesses.
No LogUp/GKR, PCS backend or Engine protocol is duplicated.

Wire v36 is intentionally incompatible with prior full-model v34/v35 payloads.
Stage .7 c1dca479 preserves their decoder and exact codec-only roundtrip tests.
The new formal entry rejects old headers; no compatibility fallback is added.
Existing binding Review remains independent of functional regression results.
