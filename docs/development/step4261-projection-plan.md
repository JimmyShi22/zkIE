# Step 4.2.6.1: projection claims and precision comparison

Status: implementation and final validation in progress. The base is
f0b4519bb401bff276ea619391ba47d6803bbbd1.

- Reuse Linear's direct natural-output claim reduction, retain authenticated
  weights and bias and remove output/accumulator commitments.
- Route a virtual floor quotient through the shared claim reduction and keep
  the full quotient and remainder range guarantees.
- Compare the same real GPT-2 input and weights with Q39×Q12 and Q44×Q7;
  freeze each instance's numeric specification and measure both proofs.
- Validate actual Gpt2Block entry points, independent saved proof verification,
  integer reference, boundaries, negative cases, and workspace regression.
  Record measured evidence and limits before review.
