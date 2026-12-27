# LayerNorm final consolidation

Base: 90df1c39faafdaf5cf3af62aa912771da6a51b10. A remains the production
algorithm. Historical B, D, and E evidence remains available. No new algorithm
or MLP work is in scope.

1. Inventory the active A LayerNorm and rescaling paths, frozen instance
   configuration, proof identity, and tested A baseline. Keep the A integer
   operations, valid ranges, transcript and claim obligations explicit.
2. Consolidate LN1 and LN2 through the same parameterized tensor operator;
   move conversion computation and proof orchestration into reusable Rescale
   components. Freeze and validate instance-specific source/target precision.
3. Reuse applicable already-tested virtual claims, same-data claim merging,
   bit witnesses and deferred claim closure without changing A semantics or
   removing required range checks. Keep historical experimental material and
   clean obsolete production-facing paths only after checking their consumers.
4. Run focused tests, then one final real 60-token model proof, independent
   verification, integer A comparison, shape/capacity and negative tests,
   workspace tests, Release compilation and formatting. Record source/tree,
   performance, prior A baseline, test scope and any unverified items.

Status: production A has one configured Tensor LayerNorm and a separate
configured Rescale. Public LN1 input claims are evaluated by the verifier.
LN2 quotient claims and their range claim are merged and reduced through the
floor relation to Residual; required remainder commitments and range checks
remain. B/D model implementations and their experiments are archived, and
generic Core protocols remain. The proof encoding and bound graph identity
change; earlier proof bytes are not claimed compatible.

The final source passed the real 60-token model, separate-process proof
verification, controls and T16/T512 build/commit/inference. Workspace
regression passed as a documented split run after correcting one obsolete
test assertion; Release test-target compilation and formatting passed.
See REPORT.md for counts, identities, artifact hashes and limitations.
