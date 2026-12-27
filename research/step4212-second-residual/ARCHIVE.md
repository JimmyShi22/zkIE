# Preserved floor baseline

The exact previous production tree remains in commit
189feacca7f73a0acce6faadcaaf1d90ed212258. Its executable source was tested at
498aa8def38b65f45666d11568360f028dbd8cc4; the later baseline commit only added
reports and evidence. See ../step4211-mlp-output/REPORT.md and its manifest.

The authorized evidence store retains that version's measured verifier
binary, saved proof, public commitment/identity, inputs, weights, stage
references and logs. Their current hashes are recorded in the new evidence
manifest. None are overwritten. The new graph deliberately changes the first
conversion from floor to nearest-even and finishes with a second residual;
old proofs are not represented as proofs of the new output or new identity.
No compatibility is claimed across the version change.

The numerical reference compares LN2, c_fc, GELU and c_proj against the exact
old saved integers. An old-floor *full Block* value is also composed offline
from the prior saved output and skip. It is not a historical end-to-end
proof: Step 4.2.11 ended at c_proj Q26.
