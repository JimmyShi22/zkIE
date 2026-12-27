# Step 4.2.8.2 numerical checkpoint

Baseline: PR V2 630864a98bf7973c6384883235cf49a7390686e0. A remains default;
existing A and D are unchanged. The v1.5 architecture used for this analysis
was revision 3b16e1c60f8149e5fed2a991d29b2c843764f697.

The proposed global, symmetric statistical tolerances must accept the existing
floor-generated witness on every input in the declared instance domain. For
LN2 the exact examples in [BOUNDS.md](BOUNDS.md) show that such thresholds
also admit a different legal numerical witness whose normalized value differs
from the same-input ideal by more than 0.2 at one coordinate. LN1 has a
separate canonical floor example with more than 0.07 same-input error. These
are whole-contract numerical examples, not sampled model outputs, protocol
security findings, or evidence that the complete model can reach those rows.

A conservative sufficient bound for all legal witnesses of the stated
relation is approximately 0.317928 for LN1 and 0.459558 for LN2 before the
affine transformation, under the assumptions in the derivation. Those numbers
are not tight and are not evidence that any particular application budget is
acceptable. The prior experimental Port budget does not establish an approved
worst-case quality target. A narrowly certified upstream domain or a revised
mathematical relation could change the conclusion; neither is assumed here.

Executed on the authorized test host:

```
python3 bounds.py
python3 uniform_thresholds.py
python3 ln1_floor_gap.py
python3 -m py_compile *.py
```

Saved output files and the scripts allow the exact integer and rational
examples to be reproduced. No E OpNode, graph integration, model proof,
independent verification, performance benchmark, workspace regression or
Gpt2Block E acceptance has been performed. Historical A/D numbers belong to
prior tested source, not this numerical checkpoint. No observed sample error
is asserted to be a global bound. The project decision is to retain this as a research result for review; no
threshold adjustment or E proof implementation is being pursued in this round.
