> Historical design checkpoint: later D integration and final-source evidence are in [ABD-REPORT.md](ABD-REPORT.md). The Q51 split-32 equations below are an illustrative decomposition; the current frozen configuration selects split-29. Historical statements that integration had not happened describe the checkpoint date, not the current model. Shared range-bit reuse and virtual intermediate sources remain unimplemented.

# D reciprocal: conditional integer design, not yet a proof

Let the signed Q51 input integers be X, N=768 and epsilon=1/100000.
For a row, A=floor(sum(X)/N), RA=sum(X)-N*A, 0<=RA<N, and V_i=X_i-A.
The true unrounded mean is A+RA/N in integer coordinates. Set
S=sum(V_i^2), W=N*S-RA^2. Then W>=0 and the real variance is
W/(N^2*2^102). This mean correction is not omitted.

For f fractional bits in the row-shared reciprocal B, define the integers

    I = 100000*W + N^2*2^102
    J = 100000*N^2*2^(102+2*f).

The deterministic target B=floor(2^f/sqrt(variance+epsilon)) is the unique
nonnegative integer satisfying B^2*I <= J < (B+1)^2*I, because I>0. The
positive-B requirement is additional; some inputs admitted by a broad range
make Q7 B=0. Implementations must reject those or prove a narrower domain.

For k=39+f, Z_i=floor(V_i*B/2^k), and R_i=V_i*B-2^k*Z_i,
the exact Euclidean relation requires B>0 and 0<=R_i<2^k. In particular

    B*RA = 2^k*sum(Z) + sum(R)
    B^2*S = 2^(2*k)*sum(Z^2)
             + 2^(k+1)*sum(Z*R) + sum(R^2).

These are integer identities, not equalities justified by a single field
element. If B^2*S is reconstructed from the second identity, B>0 makes S
unique. The two adjacent-square inequalities then pin B uniquely; the
Euclidean remainder pins every Z uniquely for fixed inputs and A. This is one
candidate specification, not an implemented proof and not the B candidate's
looser normalization-only semantics.

For Q19, split V=2^32*H+L with 0<=L<2^32, then split L*B=2^32*C+R_L
and H*B+C=2^26*Z+R_H. R=2^32*R_H+R_L, with
0<=R_L<2^32 and 0<=R_H<2^26. H must use signed Euclidean floor.
Under the independently proved candidate |V|<=2^58 and epsilon bound,
B<=165794422 and |H|<=2^26. Therefore L*B is below
712081620183428491 and |H*B+C| is below 11126275483751031; each is
strictly below the Goldilocks centered limit 9223372034707292160.
These bounds are conditional until the actual graph proves the inputs.

The normalized value can be bounded without assuming its own range:
write the actual centered real values as x_i-mu with zero sum. Cauchy gives
|x_i-mu|/sqrt(variance+epsilon) < sqrt(N-1) < 28. Mean floor adds less
than 2^-51 in real units, and B/2^f <= 1/sqrt(variance+epsilon) <= sqrt(100000).
Consequently, after Q12 floor, |Z_i| < 28*4096+2. This bound depends on the
exact reciprocal/variance relation above, not on a normalization condition
that already assumes the Z bound.

For R<2^58, use 20/20/18 bit limbs in row aggregates. With the stated Z
bound, every sum of 768 same-limb products R_a*R_b is at most
844423319520000; every |sum(Z*R_a)| is at most 92360499264000; and
sum(Z^2) is at most 10102115404800. Each fits the centered field.
Reconstruction and comparison still need individual bounded carries/borrows:
the raw S bound needs 126 bits, I 152 bits, J 176 bits, and the conservative
independent bound on (B+1)^2*I is 207 bits. These must not be reconstructed
into one field element. Using 20-bit limb multiplication with at most 64
terms per column bounds an individual convolution plus carry below
70368677068800, but a proof must actually bind every term and carry.

The per-row inequalities are unchanged by T=16,64,512. A batched proof must
keep rows and their masks separate and also validate MLE/PCS sizes; no T512
full proof or capacity benchmark follows from this scalar argument.

The implementation presently has only offline integer calculations, reusable
Range bit-tensor handles and checked host limb/carry arithmetic. It does not
yet have the required constrained shared-bit limb reduction, batched
multiplication/carry proof, exact B comparison, Model integration or final
acceptance. In particular, the bit handles do not themselves close any Claim.
