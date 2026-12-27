# Attention × V design

The single GPT-2 Block entry is extended with a tensor Attention × V
operation. The operation consumes P[H,T,T] and V[H,T,D], produces
O[H,T,D], and reuses the generic batched tensor contraction. T and D are
independent dimensions. Causal and padding zeroes are enforced by the
upstream Softmax proof; the integer implementation also rejects invalid P
positions. Invalid output rows are zero because every P value in such a
row is zero.

The instance has P in Q20 and V in Q24 and performs no shift, so O is Q44.
The frozen graph config binds the dimensions, fractions, operand limits,
and relation versions into the new ProofDAGId. The compiled graph has
separate edges from Softmax probability and fused projection data to the
new operation. It uses the existing request-specific witness context.

## Integer bounds

For P in [0, 2^20], and signed V in [-2^27, 2^27-1], one product has
absolute magnitude at most 2^47. For T at most 512, any partial sum has
absolute magnitude at most 512 * 2^47 = 2^56. This is below both i64::MAX
and (p-1)/2, where p = 2^64-2^32+1 is the Goldilocks modulus. Thus the
field sum represents the same centered integer, including all intermediate
partial sums. This conclusion depends on the bounds being proved, not on
a measured dataset.

The approved EXP table is checked to have values in [0, 2^20], and its
lookup plus mask relation supplies the probability bound. A signed 28-bit
tensor range proof supplies the V bound. Its claim and the contraction V
claim both return to the same fused QKV producer, together with Q and K
claims. The probability claim is opened against the Softmax output
commitment already used by its proof; the verifier checks that exact
opening. The V transpose is a layout transformation with a corresponding
claim-axis swap, so it works when T and D differ. No new QKV output
commitment or opening is required for these claims.

## Offline quality and test support

The input QKV FP32 capture belongs to the same native GPT-2 forward run as
the integer input. PyTorch CPU score, causal Softmax and Attention × V are
rerun offline from that capture; they are not claimed to be the original
same-pass Softmax/Attention output. The independent integer reference uses
the earlier unpadded QKV and probability reference artifacts and writes
Q44 values with padded output rows.

Production builds do not expose component_test_support by default. The
component-test-support feature enables this API for integration tests;
the package dev-dependency enables it for ordinary package tests. Test
targets can also explicitly select --features component-test-support.
