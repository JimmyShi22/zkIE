# Restricted integer arithmetic Model checkpoints

The Mul and AddMul experiment uses 256 public unsigned 16-bit inputs and
registered static 16-bit weights. AddMul computes (a+b)*weight. The largest
intermediate is below 2^17 and the product is below 2^33, so all are well
inside the centered Goldilocks range. Its integer graph is executed through
the generic Engine; the numerical contract and static root are bound into its
graph ID. The verifier validates public ranges and checks the proof relations;
it does not calculate the result as a replacement for proof verification.
The original native/Hint models remain legacy research.

The Linear Lookup experiment takes two public 7-bit vectors, computes their
sum as an index and proves an indexed lookup into the registered 256-element
16-bit static table. The 7-bit bounds put every sum in 0..254 without field
wrap. The index is shared between the committed affine relation and the
indexed lookup relation. Inference computes it, and Prove reuses the same
request-bound integer witness. The verifier checks the two relations and
commitment openings. This is a fixed-size research experiment, not a general
Lookup implementation.

Both tests check independent expected output, exact-context reuse, stale
context recomputation, changed statements and out-of-domain inputs. Linear
Lookup additionally checks a different table identity. The first arithmetic
test incorrectly expected a changed output after changing an input whose weight
was zero; it failed for that reason. The corrected test changes a nonzero
weight position. The original failure log is retained on the test machine.
Both tests pass after correction. They use 32-bit research security parameters
and verifier-owned public inputs and static registrations; they do not prove
private input bounds, floating-point equivalence or production readiness.
The verifier constructor must receive a graph ID from a trusted registration;
it rejects proofs presented under a different ID.
The Linear Lookup proof graph routes transcript inputs and audits each
declared operator/root opening. Internal component rounds are not individual
graph nodes. Built-in arithmetic proof items support bounded, versioned
serialization; unknown extension types are rejected.

One illustrative test run measured Mul at 2.85 ms / 0.56 ms / 72.19 ms /
17.24 ms and 9,823 proof bytes; AddMul at 3.01 ms / 1.03 ms / 49.66 ms /
23.39 ms and 14,612 bytes. The four times are Commit / Inference / Prove /
Verify. Indexed Linear Lookup measured 3.14 ms / 0.91 ms / 311.92 ms /
50.67 ms and 53,514 bytes in a separate run. These are single test runs.
The benchmark log SHA-256 is
cb1fcf55e0488bba3295eb554fdb7ba7fb6427baa49f70650d21083f01fe1273.

Run on the designated test machine with the coordinator grant:

    cargo test --offline --locked -p zkie-poc-mul --test v13_arithmetic_research
    cargo test --offline --locked -p zkie-poc-mul --test v13_linear_lookup_research
