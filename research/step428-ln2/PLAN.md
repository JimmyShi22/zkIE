# Step 4.2.8: second LayerNorm

Baseline 114038599c998f3b380c50b7a3f2ae9a2373f0e5. Preserve the sole
Gpt2Block model and all upstream numerical and proof semantics. Capture actual
block-0 LN2 weights, bias, epsilon and 60-token FP32 reference with hashes.
Derive the Q51 to Q12 signed floor relation, bounded remainder and checked
field/host ranges; prove that the resulting input satisfies the LN2 instance
range rather than assuming the observed values suffice. Bind independent LN2
parameters and configuration to the graph and model commitment.

Reuse the Tensor LayerNorm and general Rescale nodes. Route the LN2 input claim
through the rescale and residual relations into the prior projection and the
same public X; retain necessary auxiliary witnesses and claim closure. Test
integer/reference and FP32 errors, proof lifecycle, fresh-process verification,
request/parameter/range/claim negative cases, T16/T512 base checks, and the
full workspace. Benchmark the actual 60-token model with the existing security
and execution configuration; save logs, hashes, exact source commit and tree.

Implementation note: the Q12 LN2 input is a separately constrained 19-bit
instance. The existing Tensor LayerNorm internal inputs currently require
commitments; those roots are shared with the conversion proof. Fully virtual
LN2 input terminals remain outside this implementation and must not be reported
as already achieved.
