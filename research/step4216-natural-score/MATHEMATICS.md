# Natural Score and bounded joint rescale: integer obligations

Status: candidate integrated into the Model; the final frozen-source Model
proofs, full regression, independent replays and performance are pending.
No claimed performance result follows from this note.

## Score and representation

For independently authenticated signed29 Q/K elements and head dimension 64,
absolute products are at most 2^56 and absolute partial/final sums at most
B=2^62. This is below Goldilocks' centered capacity. The interval [-B,B]
has width 2B<p, so distinct integers in this interval have distinct field
representations. The producer's existing MatMul relation and authenticated
operand ranges are necessary premises; the inference observations are not.
The existing accumulator-plus-output centered-capacity check cannot simply be
left unchanged when removing the separate bounded-output relation. Its purpose
and the producer relation must be reconciled at integration.

The masked value is X_m=(X+B)M-B with a public Boolean M. Evaluate the host
expression using i128 or separate field additions: X+B can equal 2^63.
The masked value itself remains in [-B,B]. For E=2^55, C lies in [-B,B+E].
Its canonical decomposition is C=(j-1)B+c, j in {0,1,2}, 0<=c<B,
and j=2 implies c<=E. All row columns must be bound to the same native C.
The conditional top-limb bound is required; a two-bit j range alone is not
this contract. Inactive row C=-B must retain its public padding binding.

The full difference has lower bound -2B-E=-9259400833873739776, which is
below i64::MIN. Do not construct it with signed i64 subtraction or reinterpret
a modular field representative as an integer difference.

## Joint relation and integer lifting

For F_EXP=f, a=2^(51-f), h=a/2, K=12*2^f and L=B/a, require

    0 <= I <= K; 0 <= k <= j; 0 <= t < L; 0 <= R < a;
    T=kL+t; I*T=0;
    X_m-C+kB+h = a*(I-K-t)+R;
    I=K implies R<=h.

These bounds are independent obligations, not deductions from an unchecked
field equality. Substitute C=(j-1)B+c. The affine residual is

    e=X_m+(1+k-j)B-c+h-aI+aK+at-R.

Since -1<=1+k-j<=1, a conservative interval is

    -3B + 2 + h-a <= e <= 3B + h+aK-a.

For f in {10,12,14}, both endpoints lie strictly inside (-p,p). Thus a
field equality for this bounded residual lifts to integer equality. Also
I*T <= K*(3L-1)<p, so the complement equation lifts to integer zero.
These conclusions depend on the actual proof enforcing every listed bound
and authenticating X_m, C and the row-to-tensor j mapping.

Rearrange the lifted equality to

    X_m-C+h=a*(I-K-T)+R.

Euclidean division makes q=I-K-T the unique rounded quotient. Nonnegative
I,T and IT=0 imply I=max(q+K,0), T=max(-q-K,0). If I<K then q<=-1 and
X_m-C<=-h-1<0; if I=K, complement forces T=0 and the endpoint condition
R<=h gives X_m-C<=0. Consequently the clipping and nonpositive relation
match the intended half-offset Floor semantics.

Conversely, for X_m<=C, form q=floor((X_m-C+h)/a), its Euclidean remainder,
I=max(q+K,0) and T=max(-q-K,0). Because X_m>=-B and c<B,
X_m-C>=-jB-c, giving T<(j+1)L. Its decomposition T=kL+t therefore has
k<=j. The endpoint remainder condition follows from X_m-C<=0. This
establishes completeness of these integer equations, including negative
half-offset rounding and the tails. It does not implement their proof.

## Table and endpoint obligations

The currently implemented heterogeneous indexed Lookup explicitly requires
its caller to constrain legal indices and padding. The new tagged heterogeneous path binds the valid prefix, the endpoint, the
query flag root and the table root before challenges. It checks query tuples
(index, value, 1, flag) against table tuples (index, value, valid, endpoint).
The verifier owns both public table tags. The original untagged API retains
its original caller obligation to constrain indices and padding.

## Compatibility and remaining work

For old legal active Score inputs and the same C, deterministic integer
indices and EXP values are unchanged. Masked sentinel changes are intentional
intermediate differences, not automatically output differences: the graph
must still prove Mask and active-row normalization. The 60-token integer inference comparison passed on an intermediate source;
final-source full-model tests are still pending.

The candidate implements row decomposition, tensor high-part binding, tagged
Lookup endpoint and valid-prefix constraints, bit reuse, and Virtual Claim
routing. The Q/K ranges remain; the separate Score, Delta and Index ranges are
removed from the candidate path. No final-source T64/T512 proof, independent
replay, Workspace regression, or end-to-end performance comparison has yet
been produced for this new contract.

## Native row bounded decomposition prototype

A Core component now composes existing range, affine and product relations on
the source's native domain. It writes j as h0+2h1, separately proves each
high bit Boolean and h0*h1=0, and proves the low limb in [0,B). For the top
limb it binds an auxiliary s in [0,2^ceil(log2(E+1))) and u=c+s, then proves
h1*(u-E)=0. When h1=1, c+s=E; since c+s<2B<p, this is an integer equality
and enforces c<=E. When h1=0, that condition does not restrict c. The source
field element is bound by C=c+B*h0+2B*h1-B. The declared signed interval has
width 2B+E<p, hence has a unique field representation. The source must still
be authenticated and its graph claim closed by the caller.

At the earlier checkpoint the component was isolated from the Model. Its
small native-domain test checks both endpoints, just-outside values, altered
source/configuration/request, contradictory high bits, and a self-consistent
upper-bound violation. This does not establish the remaining k<=j tensor
binding, lookup padding/endpoint requirements, graph closure or full Model.

## Native row to tensor high-limb prototype

A separate research-gated Core component binds a full-domain nonnegative k
and gap to the native row bits using k+gap=h0+2*h1. Both tensor columns are
range constrained to [0,3], and the independently verified row component
requires h0,h1 to be disjoint bits. Therefore the affine residual lies in
[-6,2], so field equality lifts to integer equality and establishes k<=j.
The axis mapping, roots and request binding are included in the relation.
The earlier test composed both prototypes and checked a changed row mapping, request
and a tensor high limb above its row value. The caller must verify the row
proof and authenticate all roots; this test does not close a Model graph.

## Endpoint guard prototype

The earlier research-gated generic component supplied a conservative alternative before
Lookup endpoint-marker support exists. It proves index and K-index in
nonnegative bounded intervals, binds their sum to K, and binds a Boolean flag
to whether K-index is zero using a field inverse relation. With an independently
verified remainder range, it proves flag*(h-R)=s for nonnegative bounded s.
When the flag is one, the authenticated remainder lies in [0,2h), so both
h-R and s lie strictly inside (-p,p), enforcing R<=h. This retains explicit
index and distance ranges, adds witness commitments and product proofs, and
has not been benchmarked. That initial alternative did not implement the Lookup marker optimization or
prove the remainder range; it is preserved in local checkpoint f20317e.
The earlier component test covered both sides of the half endpoint, changed root,
configuration and request, including a committed invalid remainder.

## Wide clipped-rescale prototype

The initial research-feature-only composition joined the bounded native row
decomposition, row-to-tensor high-limb comparison, low-tail and remainder
ranges, explicit endpoint guard, tail reconstruction and complementarity,
and a virtual affine reduction to a masked-score claim. The caller must bind
that returned claim to the authenticated masked Score producer. Its index
root can be shared with the existing heterogeneous Lookup, whose actual table
root remains the caller's responsibility. That initial endpoint guard kept index and distance ranges and introduced
additional commitments; it did not establish a net performance result.

A small component test compared the returned MLE claim to the integer source,
including a difference below i64::MIN, and checked request, configuration,
axis and mutated-remainder bindings. A second test bound the same index root
to a heterogeneous Lookup and rejected a wrong query value. These are local
component tests, not independent Model verification or full Claim closure.

## Synthetic Graph lookup adapter and local measurement

The earlier research-gated Graph adapter shared the prototype's bounded index root with
the existing heterogeneous Lookup and binds its config, request and expected
table root. The enclosing caller still has to authenticate the table contents,
C padding, and the returned masked-score claim. A synthetic Q10 table test
passed source-claim, table, precision and request checks; this is not a real
GPT-2 or full Softmax proof.

On the permitted 16-core setup, one 2^16-query synthetic component run recorded
old clipped-rescale alone at 3.202650 s and 720700 B, and the wide prototype
including row decomposition and source-claim binding at 3.389449 s and
1622462 B. Their scopes differ, and neither includes the full model or Score
range removal, so these values do not establish the net speedup or regression.
Raw component64.log is retained with the internal evidence; the preliminary
compiler errors were recorded in the session output. The component harness initially had an unclosed
delimiter and then a moved-value compilation error; both were corrected before
the successful run.

## Integrated tagged Lookup and endpoint bit reuse

The tagged Lookup binds index, value, endpoint-flag, table and multiplicity
commitments before deriving independent random compression challenges for
the value, valid-row tag and endpoint tag. On the Boolean table domain the
valid tag is 1 exactly for indices below the frozen table length; the endpoint
tag is 1 exactly at K. The query valid tag is 1. A verified lookup therefore
authenticates the index prefix and the flag relation under the existing LogUp
argument's random-challenge assumptions. For any fixed unequal tuple, if one
coefficient differs, an independent uniform compression challenge gives a
per-pair collision probability of 1/p. This is a conditional statement about
the composition; it is not a claim of an end-to-end security level.

The verifier returns an opaque receipt tied to the query backend parameters,
index root, flag root, prefix, endpoint and request binding. The wide relation
requires that receipt before returning the masked-score claim. The enclosing
Graph must still close that claim against its public-mask and Score producers.

The remainder range proof supplies its actual high bit via the existing bit
slice relation. Write R=h*r_high+r_low, with the authenticated bit and
0<=r_low<h implied by the same decomposition. The component binds that split
and proves both=flag*r_high and both*r_low=0. Since flag and r_high are bits
and 0<=r_low<h<p, the latter field equation is the integer condition required
for flag=1 => R<=h. It does not add an index or endpoint-slack range proof.
The query table tag is authenticated by the same tagged Lookup; it is not a
free witness. Missing tag, row, mask, table, remainder or source binding is
not an acceptable substitute for the complete Model proof.

All source/intermediate configurations, model and DAG identities change.
The frozen input/weight/table digests, exact output comparisons, old proof
rejection and final test logs were checked on the executable source identified
in REPORT.md; the raw evidence is retained separately.
