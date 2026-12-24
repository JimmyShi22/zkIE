# Current integer LN1 candidate: floor, square root, floor divide

This is the sole current scheme. The bounded Q8 Model and its evidence are described in RESULTS.md.

For N=768 and configured scales fx, fg, fb, fy, K=fb, input X encodes x*2^fx, gamma G encodes gamma*2^fg, and beta C encodes beta*2^fy. E=RNE(N*epsilon*2^(2fx)) is a positive static integer, and T=floor(sqrt(N*2^(2fx+2fb))) is a static integer. The factor sqrt(N) appears because Q represents a sum of squared deviations, rather than variance. L_min is a positive configured integer. All such parameters, domains and rounding rules must bind the ProofDAGId.

For each row:
* A=floor(sum X/N), RA=sum X-N*A, 0<=RA<N. Floor is Euclidean for negative sums.
* V_i=X_i-A, Q=sum V_i²+E.
* R=floor(sqrt Q), D=Q-R², 0<=D<=2R.
* L=max(R+1,L_min), B=floor(T/L), U=T-BL, 0<=U<L.
* Z_i=floor(V_i*B/2^K), including negative numerators.
* Y_i=floor(G_i*Z_i/2^(fg+fx-fy))+C_i; this affine rescaling rule is a configured deterministic choice. Other scale differences require explicit conversion.

This matches the requested deterministic integer relationships, not exact floating-point LayerNorm. E's quantization and floor approximations cause error; measure against native outputs.

A and B must be two distinct dynamic DataNodes per row, committed before the relevant random challenges and used by every chunk for that same row. The three 256-feature chunks of a row can be summed with existing 256-lane operators, but common outputs, roots, all chunks and both rows require a complete graph topology and Claim closure. R, D, RA, U, max branch selection and elementwise floor remainders need actual verifier-enforced constraints. Checking them in Compute or observing samples is not enough.

The 256-lane graph packs 128 features from each token; six chunks cover both 768-element rows. Eight verifier-approved graphs share the same six committed input chunks and four committed scalar DataNodes A0, A1, B0 and B1. Each scalar is read by broadcasting coordinate zero, then selected with a fixed row mask. The mean and scale graphs require zero residuals; six output graphs cover all chunks. Every terminal is opened through the common graph Claim machinery. The Model proof checks all eight graphs and the shared roots, plus range proofs on the dynamic roots; omission of a graph is rejected.

For Q8, fx=fg=fb=fy=K=8; E=RNE(768*2^16/100000)=503, T=floor(sqrt(768*2^32))=1816186, L_min=64. All are frozen into each graph identity. Input and A roots are range-proved in [-2048,2047]; B roots in [0,32767]. The verifier reconstructs the public input commitments and static weight/mask commitments. Weights and biases must be in [-4096,4096]. For either row, the authenticated fixed masks and scalar broadcast imply |V|<=4095 and Q<=768*4095²+503=12878611703<2^34. Hence R<=113483, L<=113484, and 1<=B<=floor(1816186/64)=28377. The B positivity follows from T>=2^20 while the floor-division component enforces 1<=L<=2^20. More conservative separately authenticated bounds |B|<=32767 give |V*B|<=134180865, |Z|<=524145, |gamma*Z|<=2146897920, and |Y|<=8390416.

The floor-division component constrains its numerator and DQ to signed 44-bit ranges, denominator to [1,2^20], quotient to signed 24-bit range, and remainder/slack to [0,2^20). Its identities N=DQ+R, slack=D-R-1 and DQ=D*quotient enforce Euclidean floor, with all products and sums below the centered Goldilocks limit. The square-root component constrains Q below 2^40 and nonnegative R and residual; its Q=R²+D and D<=2R define floor sqrt. The max component selects between R+1 and L_min under bounded signed comparisons. Propagation and individual subrelation bounds keep all intermediate integer expressions far below half the field modulus 9223372034707292160. These are conditional on the frozen domains and proof relations, not sample-derived bounds.

The Graph/Model implementation fixes this one Q8 configuration and rejects other precision configurations. Q10/Q12/Q14 below are offline accuracy studies only. The experiment uses public, unmodified original GPT-2 weights and same-run native FP32 inputs as an accuracy reference; it proves the configured integer computation, not FP32 equivalence or a production security level.

For review, the inclusive Q8 bounds above imply the following magnitude widths (a separate sign bit is needed for signed quantities):

| Quantity | Bound | Magnitude bits |
| --- | ---: | ---: |
| X, A | 2048 | 12 |
| sum X | 1,572,864 | 21 |
| RA | 767 | 10 |
| V | 4095 | 12 |
| Q | 12,878,611,703 | 34 |
| R, L | 113,484 | 17 |
| D | 226,966 | 18 |
| B | 32,767 | 15 |
| U | 113,483 | 17 |
| V*B | 134,180,865 | 27 |
| Z | 524,145 | 19 |
| G*Z | 2,146,897,920 | 31 |
| Y | 8,390,416 | 24 |

These bounds follow from the verifier-enforced dynamic ranges and verifier-owned weights, not the observed dataset. Component-internal division and square-root ranges are stated above; their largest arithmetic expressions are also below the centered field limit.
