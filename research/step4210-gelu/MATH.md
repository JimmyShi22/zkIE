# GELU numerical semantics and candidate selection

The checkpoint specifies gelu_new: g(x)=x(1+tanh(a(x+b x^3)))/2, a=sqrt(2/pi), b=8943/200000. This is not the erf GELU. Native FP32 kernels are an offline reference only.

The candidate rounds signed Q24 input to Q12 with nearest-even (Euclidean quotient/remainder including negative ties), then looks up a Q14 nearest-even table on [-5,5]. Outside the grid, negative values return zero and positive values return the exactly aligned grid value. All table entries and configuration are authenticated. The tail rules act on the rounded grid, not original Q24 input.

For x>=C>=4, e(x)=x-g(x)=x/(1+exp(2a(x+b x^3))). The negative tail has the same magnitude by oddness of tanh. e(x)<x exp(-2a(x+b x^3))<=C exp(-2a(C+b C^3)): the last envelope decreases because 2a x(1+3b x^2)>1. A rational lower bound a>797/1000 and the positive Taylor partial sum for exp give a rigorous rational upper bound C/sum_{j=0}^{100}(2*(797/1000)*(C+b*C^3))^j/j!. This bound is independent of observed inputs. For C=5 it is below half an output unit for all requested Q12/Q14/Q16 outputs. When Fout>=Fin, positive grid values are exact output integers; the strict half-unit bound establishes identical tail RNE (including endpoints), with no tie. For Fout<Fin this argument does not establish identical rounding: a positive grid can be an output half-grid. Those configurations remain explicitly piecewise approximations in the offline comparison.

A signed full table avoids a sign branch and the translation/tie condition of symmetry reconstruction. g(-x)=g(x)-x holds over reals. RNE does not commute with an odd integer translation at a tie; it does with an even integer translation. Fout>Fin makes every grid translation even. A nonnegative table halves its domain but needs sign/absolute-value/recovery relations. This task selects the signed table for simpler relation composition; no unmeasured proof-cost improvement is claimed for symmetry.

The clipped index can be computed without unconstrained branches: u=max(q+c,0), v=max(u-2c,0), i=u-v, y=table[i]+v*2^(Fout-Fin), c=C*2^Fin. Existing bounded maximum, range, affine and heterogeneous lookup relations can enforce each identity. i in [0,2c] excludes padded table entries. The positive tail uses exactly the same rounded grid as the lookup path.

For input RNE, x=2^s q+r, |r|<=2^(s-1); q=2h+p, p boolean, and p*(half-1+r), p*(half-1-r) nonnegative force even q at the two ties. Existing affine/product/range relations enforce these constraints. The upstream certified absolute bound is 12586235205000288<2^54; the conversion uses i128 host arithmetic. With s=12 the quotient fits signed 43 bits; scale*q and all relation sums remain well below the centered Goldilocks limit. T changes the number of independent entries, not these per-entry bounds.

Numerical quality measurements compare (1) table output against g of the same rounded grid, (2) complete GELU against g of the upstream integer input, (3) propagated upstream error g(integer input)-g(native input), and (4) final output versus captured native GELU. These are distinct arrays, not differences of error summaries. No sample statistic is a global error guarantee.

Implementation and full Model acceptance are pending. Table generation must record interval certification or explicitly state its rounding limitations before final selection.
