# Integer capacity and routing
All bounds below are consequences of existing integer relations, not observed maxima.

For scheme A, write d_i=x_i-a, Q=sum(d_i²)+E with E>0,
r=floor(sqrt(Q)), l=max(r+1,l_min), b=floor(target/l).
Then |d_i|<l and b*l<=target, so |d_i*b|<target.
For z=floor(d_i*b/2^k), |z|<=ceil(target/2^k), including negative floor.
For y=floor(z*gamma/2^k)+beta,
|y|<=ceil(ceil(target/2^k)*G/2^k)+B.
The checked existing instance has matching affine shift k and gamma/output scales.
This inference requires the existing integer sqrt, floor, mean/scale, range
and no-wrap constraints; none is removed. The previous independent product-of-ranges
bound remains valid but was unnecessarily loose.

Q12 instances use target=464943848,k=12,G=B=65536:
|z|<=113512, |LN output|<=1881728. This applies to LN1 and LN2;
actual integer outputs do not change. Frozen numeric contracts/DAG do change.

Using the exact authenticated c_fc weight columns and aligned biases:
|fc_j|<=1881728 sum_i |W_fc[i,j]|+|b_fc[j]*4096|.
Maximum=1378585286400. For RNE to Q12, a conservative quotient bound is
ceil(B_fc/4096). GELU uses 4 ReLU(q)+T[min(|q|,cut)], with its frozen table
validation bounding |T| by (cutoff+1)*2^14. Therefore |GELU|<=1346373000.
This is deliberately wider than the true table envelope. No new range proof,
sample-dependent range, or alteration of GELU/RNE/bit reuse is introduced.

The exact c_proj column L1 maximum is 2556144, weight magnitude <=25163.
Q14 input times Q12 weight yields Q26; Q12 bias aligns by 2^(26-12).
Product <=33878783799000; every partial accumulator <=3441523265712000;
bias <=99270656; final per-column maximum <=3441523364982656.
All are below centered Goldilocks 9223372034707292160 and signed i64.
Host derivation/accumulation uses checked i128; the independent NumPy i64
reference is run only after these global partial-sum bounds are verified.
The reduction dimension is 3072, independent of T16/T64/T512.

The new Linear uses the existing native static weights/bias and Direct Claim.
Three output feature chunks each return claims on three 1024-feature GELU
chunks. Same-source consumers are merged using the existing Engine reduction,
then the affine GELU output evaluation opens its existing correction/ReLU
columns at that point. The rest of GELU, its half-table, RNE bit sharing and
upstream c_fc claim reduction is unchanged. There is no GELU output root,
Linear accumulator/output root, dynamic rescale or new range obligation.

Public padding rows are strictly zero. Internal unmasked padding is derived
from authenticated static LN beta -> c_fc -> GELU -> c_proj, allowing the same
polynomial relation for every tensor row. It is never substituted for valid
data or accepted as arbitrary witness. The request length and final public
output are bound before deriving initial claims.
