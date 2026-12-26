# LN2 integer relation and bounds

The residual R is Q51. The instance derives d=2^(51-12) and computes Euclidean
floor Q=floor(R/d), U=R-dQ with 0 <= U < d, including negative R. LN2 accepts
Q in [-2^18, 2^18-1] at Q12. Therefore the conversion relation constrains R
to [-2^57, 2^57-1]. Wider preceding-stage residuals are rejected; sample
observations are not a substitute for this condition. The quotient range and
remainder range are authenticated in the conversion relation and linked to
LN2. The previous-stage range and this conversion range are independently
bound. The static range check rejects configurations for which their difference
could wrap Goldilocks.

For T16, T64 and T512 the existing certified residual absolute bounds are
6,597,555,342,974,910,464; 6,607,186,510,783,447,040; and
6,697,077,410,329,788,416. Against centered Goldilocks maximum
9,223,372,034,707,292,160, subtracting each source bound and the conversion
bound 2^57 leaves margins 2,481,701,503,656,525,824;
2,472,070,335,847,989,248; and 2,382,179,436,301,647,872 respectively.
The corresponding signed host calculations fit i64, with intermediates checked
in i128.

For LN2, |x-A| <= 2^19-1 and the conservative radicand bound is
768*(2^19-1)^2+128849 = 211,105,427,356,241 < 2^48. The configured
square-root relation uses a 48-bit radicand and 24-bit root. Its subsequent
positive denominator L=max(floor(sqrt(Q))+1,64) is at most 2^24 and uses a
24-bit denominator relation. The other intermediate bounds remain checked by
compiled operator relations. LN1 retains the preexisting 40-bit radicand and
20-bit denominator versions. E=128849 and target=464943848 correspond to the
existing Q12 integer LayerNorm with native epsilon 1e-5; gamma and beta are
independent authenticated LN2 parameters.

The logical graph routes LN2 -> conversion -> residual -> Projection and the
same public Block input. At present, the existing Tensor LayerNorm internal
plans require three committed input chunks. Their exact roots and prover data
are reused by the floor proof; the conversion does not commit a separate copy.
Consequently the LN2 input still has commitments/openings and is not a fully
virtual terminal. Removing those would require a generic external-claim terminal
in the existing LayerNorm plan. This is a documented remaining optimization,
not a claim of zero input commitments. A/B and floor remainders remain
independently constrained. Padded public LN2 outputs are zero; internal padded
LayerNorm outputs use the authenticated beta so the valid-prefix relation is
checked consistently.
