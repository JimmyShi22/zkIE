//! Indexed LogUp relations shared by the legacy and shape-parameterized adapters.
//! Caller must bind source claims and independently constrain valid table indices.
//! Padded rows are not made invalid by this protocol alone.
use crate::{
    protocols::sumcheck::mul_reduction, protocols::sumcheck::product_sumcheck,
    protocols::sumcheck::sumcheck, Transcript,
};
use p3_field::{Field, PrimeField64};

use crate::pcs::whir::{
    Backend, Commitment, Context, GoldilocksSumcheckField as F, Opening, ProverData, Scalar,
};

pub use crate::protocols::opening::{OpeningBoundary, OpeningRole};

#[derive(Clone, Copy)]
pub(crate) enum Encoding {
    Legacy,
    Tensor,
}

type MulProof = mul_reduction::Proof<Scalar>;
type SumProof = sumcheck::Proof<Scalar>;
type ProductProof = product_sumcheck::Proof<Scalar>;
#[derive(serde::Serialize, serde::Deserialize)]
struct Open {
    value: Scalar,
    proof: Opening,
}
#[derive(serde::Serialize, serde::Deserialize)]
struct QueryInverse {
    reduction: MulProof,
    inverse: Open,
    index: Open,
    value: Open,
}
#[derive(serde::Serialize, serde::Deserialize)]
struct TableInverse {
    reduction: MulProof,
    inverse: Open,
    table: Open,
}
#[derive(serde::Serialize, serde::Deserialize)]
struct ProductSum {
    reduction: ProductProof,
    count: Open,
    inverse: Open,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    count_root: Commitment,
    query_inverse_root: Commitment,
    table_inverse_root: Commitment,
    query: QueryInverse,
    table: TableInverse,
    total: Scalar,
    sum: SumProof,
    query_sum_open: Open,
    product: ProductSum,
}
impl Proof {
    #[doc(hidden)]
    pub fn research_shift_query_value(&mut self, delta: Scalar) {
        self.query.value.value += delta;
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Roots {
    pub index: Commitment,
    pub value: Commitment,
    pub table: Commitment,
}
pub struct Data {
    pub index: ProverData,
    pub value: ProverData,
    pub table: ProverData,
}

fn open(
    boundary: &impl OpeningBoundary,
    backend: &Backend,
    kind: OpeningRole,
    root: &Commitment,
    d: &ProverData,
    p: &Vec<Scalar>,
    ctx: &mut Context,
) -> Result<Open, &'static str> {
    let (proof, value) = boundary
        .open(backend, kind, root, d.clone(), p, ctx)
        .map_err(|_| "open")?;
    Ok(Open { value, proof })
}
fn check(
    boundary: &impl OpeningBoundary,
    backend: &Backend,
    kind: OpeningRole,
    r: &Commitment,
    p: &Vec<Scalar>,
    o: &Open,
    ctx: &mut Context,
) -> Result<(), &'static str> {
    boundary
        .verify(backend, kind, r, p, &o.value, &o.proof, ctx)
        .map_err(|_| "opening")
}
fn bind(
    backend: &Backend,
    roots: &Roots,
    count: &Commitment,
    encoding: Encoding,
) -> Result<Context, &'static str> {
    let mut ctx = backend.context();
    match encoding {
        Encoding::Legacy => ctx.append(b"zkie-logup-indexed-research-v1", b"256"),
        Encoding::Tensor => ctx.append(
            b"zkie-logup-indexed-tensor-v1",
            &(backend.num_variables() as u64).to_le_bytes(),
        ),
    }
    for r in [&roots.index, &roots.value, &roots.table, count] {
        backend.bind_commitment(r, &mut ctx).map_err(|_| "bind")?;
    }
    Ok(ctx)
}
fn point(ctx: &mut Context, label: &'static [u8], n: usize) -> Vec<Scalar> {
    (0..n).map(|_| ctx.challenge(label)).collect()
}
fn index_eval(p: &[Scalar]) -> Scalar {
    p.iter().enumerate().fold(Scalar::new(0), |acc, (i, x)| {
        acc + *x * Scalar::new(1u64 << i)
    })
}
fn invert(v: &[Scalar]) -> Result<Vec<Scalar>, &'static str> {
    v.iter()
        .map(|x| {
            if *x == Scalar::new(0) {
                Err("challenge denominator zero")
            } else {
                Ok(x.inverse())
            }
        })
        .collect()
}
fn boolean_product(
    boundary: &impl OpeningBoundary,
    backend: &Backend,
    ctx: &mut Context,
    inv: &[Scalar],
    denom: &[Scalar],
    inv_root: &Commitment,
    inv_data: &ProverData,
    left_root: &Commitment,
    left_data: &ProverData,
    left_kind: OpeningRole,
    right_data: Option<(&Commitment, &ProverData)>,
) -> Result<(MulProof, Open, Open, Option<Open>, Vec<Scalar>), &'static str> {
    let r = point(ctx, b"inverse-check-point", backend.num_variables());
    let (value, reduction, end) =
        mul_reduction::prove::<F, Context>(inv, denom, &r, ctx).map_err(|_| "inverse reduction")?;
    if value != Scalar::new(1) {
        return Err("inverse relation");
    }
    let inverse = open(
        boundary,
        backend,
        OpeningRole::Dynamic,
        inv_root,
        inv_data,
        &end.claim.point,
        ctx,
    )?;
    let left = open(
        boundary,
        backend,
        left_kind,
        left_root,
        left_data,
        &end.claim.point,
        ctx,
    )?;
    let right = match right_data {
        Some((root, d)) => Some(open(
            boundary,
            backend,
            OpeningRole::Dynamic,
            root,
            d,
            &end.claim.point,
            ctx,
        )?),
        None => None,
    };
    if inverse.value != end.left {
        return Err("inverse opening");
    }
    Ok((reduction, inverse, left, right, end.claim.point))
}

/// Query and table tensors each have the backend domain length. The caller
/// must enforce padding and legal-index constraints and authenticate all roots.
pub(crate) fn prove_inner(
    boundary: &impl OpeningBoundary,
    backend: &Backend,
    roots: &Roots,
    data: &Data,
    indices: &[usize],
    values: &[Scalar],
    table: &[Scalar],
    encoding: Encoding,
) -> Result<Proof, &'static str> {
    let length = 1usize
        .checked_shl(backend.num_variables() as u32)
        .ok_or("shape")?;
    if indices.len() != length
        || values.len() != length
        || table.len() != length
        || indices.iter().any(|&i| i >= length)
    {
        return Err("shape");
    }
    let index: Vec<_> = indices.iter().map(|&x| Scalar::new(x as u64)).collect();
    let mut counts = vec![Scalar::new(0); length];
    for &i in indices {
        counts[i as usize] += Scalar::new(1);
    }
    let (count_root, count_data) = backend
        .commit(&counts, &mut backend.context())
        .map_err(|_| "count commitment")?;
    let mut ctx = bind(backend, roots, &count_root, encoding)?;
    let beta = ctx.challenge(b"pair-compression");
    let gamma = ctx.challenge(b"inverse-shift");
    let qden: Vec<_> = index
        .iter()
        .zip(values)
        .map(|(i, v)| gamma + *i + beta * *v)
        .collect();
    let tden: Vec<_> = table
        .iter()
        .enumerate()
        .map(|(i, v)| gamma + Scalar::new(i as u64) + beta * *v)
        .collect();
    let qinv = invert(&qden)?;
    let tinv = invert(&tden)?;
    let (query_inverse_root, query_inverse_data) = backend
        .commit(&qinv, &mut ctx)
        .map_err(|_| "query inverse")?;
    let (table_inverse_root, table_inverse_data) = backend
        .commit(&tinv, &mut ctx)
        .map_err(|_| "table inverse")?;
    let (reduction, inverse, index_open, value_open, _) = boolean_product(
        boundary,
        backend,
        &mut ctx,
        &qinv,
        &qden,
        &query_inverse_root,
        &query_inverse_data,
        &roots.index,
        &data.index,
        OpeningRole::Dynamic,
        Some((&roots.value, &data.value)),
    )?;
    let value_open = value_open.ok_or("value")?;
    let query = QueryInverse {
        reduction,
        inverse,
        index: index_open,
        value: value_open,
    };
    let (reduction, inverse, table_open, _, _) = boolean_product(
        boundary,
        backend,
        &mut ctx,
        &tinv,
        &tden,
        &table_inverse_root,
        &table_inverse_data,
        &roots.table,
        &data.table,
        OpeningRole::Static,
        None,
    )?;
    let table_proof = TableInverse {
        reduction,
        inverse,
        table: table_open,
    };
    let (total, sum, sum_end) =
        sumcheck::prove::<F, Context>(&qinv, &mut ctx).map_err(|_| "sum")?;
    let query_sum_open = open(
        boundary,
        backend,
        OpeningRole::Dynamic,
        &query_inverse_root,
        &query_inverse_data,
        &sum_end.point,
        &mut ctx,
    )?;
    if query_sum_open.value != sum_end.value {
        return Err("sum opening");
    }
    let (product_sum, reduction, end) =
        product_sumcheck::prove::<F, Context>(&counts, &tinv, &mut ctx)
            .map_err(|_| "product sum")?;
    if total != product_sum {
        return Err("lookup multiset");
    }
    let count = open(
        boundary,
        backend,
        OpeningRole::Dynamic,
        &count_root,
        &count_data,
        &end.claim.point,
        &mut ctx,
    )?;
    let inverse = open(
        boundary,
        backend,
        OpeningRole::Dynamic,
        &table_inverse_root,
        &table_inverse_data,
        &end.claim.point,
        &mut ctx,
    )?;
    if count.value != end.left || inverse.value != end.right {
        return Err("product opening");
    }
    Ok(Proof {
        count_root,
        query_inverse_root,
        table_inverse_root,
        query,
        table: table_proof,
        total,
        sum,
        query_sum_open,
        product: ProductSum {
            reduction,
            count,
            inverse,
        },
    })
}

pub(crate) fn verify_inner(
    boundary: &impl OpeningBoundary,
    backend: &Backend,
    roots: &Roots,
    proof: &Proof,
    encoding: Encoding,
) -> Result<(), &'static str> {
    let mut ctx = bind(backend, roots, &proof.count_root, encoding)?;
    let beta = ctx.challenge(b"pair-compression");
    let gamma = ctx.challenge(b"inverse-shift");
    backend
        .bind_commitment(&proof.query_inverse_root, &mut ctx)
        .map_err(|_| "query inverse root")?;
    backend
        .bind_commitment(&proof.table_inverse_root, &mut ctx)
        .map_err(|_| "table inverse root")?;
    let r = point(&mut ctx, b"inverse-check-point", backend.num_variables());
    let end =
        mul_reduction::verify::<F, Context>(&r, &Scalar::new(1), &proof.query.reduction, &mut ctx)
            .map_err(|_| "query reduction")?;
    check(
        boundary,
        backend,
        OpeningRole::Dynamic,
        &proof.query_inverse_root,
        &end.point,
        &proof.query.inverse,
        &mut ctx,
    )?;
    check(
        boundary,
        backend,
        OpeningRole::Dynamic,
        &roots.index,
        &end.point,
        &proof.query.index,
        &mut ctx,
    )?;
    check(
        boundary,
        backend,
        OpeningRole::Dynamic,
        &roots.value,
        &end.point,
        &proof.query.value,
        &mut ctx,
    )?;
    if end.claim
        != end.weight
            * proof.query.inverse.value
            * (gamma + proof.query.index.value + beta * proof.query.value.value)
    {
        return Err("query relation");
    }
    let r = point(&mut ctx, b"inverse-check-point", backend.num_variables());
    let end =
        mul_reduction::verify::<F, Context>(&r, &Scalar::new(1), &proof.table.reduction, &mut ctx)
            .map_err(|_| "table reduction")?;
    check(
        boundary,
        backend,
        OpeningRole::Dynamic,
        &proof.table_inverse_root,
        &end.point,
        &proof.table.inverse,
        &mut ctx,
    )?;
    check(
        boundary,
        backend,
        OpeningRole::Static,
        &roots.table,
        &end.point,
        &proof.table.table,
        &mut ctx,
    )?;
    if end.claim
        != end.weight
            * proof.table.inverse.value
            * (gamma + index_eval(&end.point) + beta * proof.table.table.value)
    {
        return Err("table relation");
    }
    let end =
        sumcheck::verify::<F, Context>(backend.num_variables(), &proof.total, &proof.sum, &mut ctx)
            .map_err(|_| "sum")?;
    check(
        boundary,
        backend,
        OpeningRole::Dynamic,
        &proof.query_inverse_root,
        &end.point,
        &proof.query_sum_open,
        &mut ctx,
    )?;
    if end.value != proof.query_sum_open.value {
        return Err("sum terminal");
    }
    let end = product_sumcheck::verify::<F, Context>(
        backend.num_variables(),
        &proof.total,
        &proof.product.reduction,
        &mut ctx,
    )
    .map_err(|_| "product sum")?;
    check(
        boundary,
        backend,
        OpeningRole::Dynamic,
        &proof.count_root,
        &end.point,
        &proof.product.count,
        &mut ctx,
    )?;
    check(
        boundary,
        backend,
        OpeningRole::Dynamic,
        &proof.table_inverse_root,
        &end.point,
        &proof.product.inverse,
        &mut ctx,
    )?;
    if end.product != proof.product.count.value * proof.product.inverse.value {
        return Err("product terminal");
    }
    Ok(())
}

/// Legacy fixed 256-row encoding, retaining its transcript domain.
pub fn prove(
    boundary: &impl OpeningBoundary,
    backend: &Backend,
    roots: &Roots,
    data: &Data,
    indices: &[u8],
    values: &[Scalar],
    table: &[Scalar],
) -> Result<Proof, &'static str> {
    if backend.num_variables() != 8 || indices.len() != 256 {
        return Err("shape");
    }
    let wide: Vec<usize> = indices.iter().map(|&i| usize::from(i)).collect();
    prove_inner(
        boundary,
        backend,
        roots,
        data,
        &wide,
        values,
        table,
        Encoding::Legacy,
    )
}
/// Verify the legacy 256-row encoding.
pub fn verify(
    boundary: &impl OpeningBoundary,
    backend: &Backend,
    roots: &Roots,
    proof: &Proof,
) -> Result<(), &'static str> {
    if backend.num_variables() != 8 {
        return Err("shape");
    }
    verify_inner(boundary, backend, roots, proof, Encoding::Legacy)
}

/// Indexed lookup with independently dimensioned query and table domains.
/// The caller must authenticate the source roots and constrain legal indices
/// and padding as part of the surrounding relation.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct HeterogeneousProof {
    count_root: Commitment,
    query_inverse_root: Commitment,
    table_inverse_root: Commitment,
    query: QueryInverse,
    table: TableInverse,
    total: Scalar,
    sum: SumProof,
    query_sum_open: Open,
    product: ProductSum,
}

impl HeterogeneousProof {
    #[doc(hidden)]
    pub fn research_shift_query_value(&mut self, delta: Scalar) {
        self.query.value.value += delta;
    }
    #[doc(hidden)]
    pub fn research_shift_count_value(&mut self, delta: Scalar) {
        self.product.count.value += delta;
    }
    #[doc(hidden)]
    pub fn research_replace_count_root(&mut self, root: Commitment) {
        self.count_root = root;
    }
}

/// Prefix and endpoint metadata are verifier-owned and request-bound.
pub struct TaggedStatement<'a> {
    pub flag: &'a Commitment,
    pub valid_length: usize,
    pub endpoint: usize,
}
pub struct TaggedWitness<'a> {
    pub statement: TaggedStatement<'a>,
    pub flag_data: &'a ProverData,
    pub flag_values: &'a [Scalar],
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct TaggedProof {
    base: HeterogeneousProof,
    flag: Open,
}
/// Receipt produced only after verification of the exact tagged statement.
pub struct TaggedReceipt<'a> {
    backend: &'a Backend,
    index: Commitment,
    flag: Commitment,
    valid_length: usize,
    endpoint: usize,
    binding: Vec<u8>,
}
impl TaggedReceipt<'_> {
    pub(crate) fn matches(
        &self,
        backend: &Backend,
        index: &Commitment,
        flag: &Commitment,
        endpoint: usize,
        binding: &[u8],
    ) -> bool {
        self.backend.compatible_except_shape(backend)
            && self.backend.num_variables() == backend.num_variables()
            && self.index == *index
            && self.flag == *flag
            && self.valid_length == endpoint + 1
            && self.endpoint == endpoint
            && self.binding == binding
    }
}
impl TaggedProof {
    #[doc(hidden)]
    pub fn research_shift_flag_value(&mut self, delta: Scalar) {
        self.flag.value += delta;
    }
    #[doc(hidden)]
    pub fn research_shift_query_value(&mut self, delta: Scalar) {
        self.base.research_shift_query_value(delta);
    }
}

struct MeasuredBoundary<'a, B> {
    inner: &'a B,
    query: bool,
}
impl<B: OpeningBoundary> OpeningBoundary for MeasuredBoundary<'_, B> {
    fn open(
        &self,
        b: &Backend,
        role: OpeningRole,
        root: &Commitment,
        data: ProverData,
        point: &Vec<Scalar>,
        ctx: &mut Context,
    ) -> Result<(Opening, Scalar), &'static str> {
        let event = if self.query {
            crate::metrics::Event::LookupQueryOpen
        } else {
            crate::metrics::Event::LookupTableOpen
        };
        let _guard = crate::metrics::Guard::new(event);
        self.inner.open(b, role, root, data, point, ctx)
    }
    fn verify(
        &self,
        b: &Backend,
        role: OpeningRole,
        root: &Commitment,
        point: &Vec<Scalar>,
        value: &Scalar,
        proof: &Opening,
        ctx: &mut Context,
    ) -> Result<(), &'static str> {
        let event = if self.query {
            crate::metrics::Event::LookupQueryVerifyOpen
        } else {
            crate::metrics::Event::LookupTableVerifyOpen
        };
        let _guard = crate::metrics::Guard::new(event);
        self.inner.verify(b, role, root, point, value, proof, ctx)
    }
}

fn hetero_context(
    backend: &Backend,
    query_variables: usize,
    table_variables: usize,
    roots: &Roots,
    count: &Commitment,
    binding: &[u8],
    tag: Option<&TaggedStatement<'_>>,
) -> Result<Context, &'static str> {
    if binding.is_empty() {
        return Err("missing lookup binding");
    }
    let mut ctx = backend.context();
    ctx.append(b"zkie-logup-indexed-heterogeneous-v1", binding);
    ctx.append(b"query-variables", &(query_variables as u64).to_le_bytes());
    ctx.append(b"table-variables", &(table_variables as u64).to_le_bytes());
    for r in [&roots.index, &roots.value, &roots.table, count] {
        backend.bind_commitment(r, &mut ctx).map_err(|_| "bind")?;
    }
    if let Some(tag) = tag {
        let table_size = 1usize
            .checked_shl(table_variables as u32)
            .ok_or("tagged table shape")?;
        if tag.valid_length == 0
            || tag.valid_length > table_size
            || tag.endpoint >= tag.valid_length
        {
            return Err("tagged lookup prefix");
        }
        ctx.append(
            b"zkie-tagged-prefix-v1",
            &(tag.valid_length as u64).to_le_bytes(),
        );
        ctx.append(b"tagged-endpoint", &(tag.endpoint as u64).to_le_bytes());
        backend
            .bind_commitment(tag.flag, &mut ctx)
            .map_err(|_| "tagged flag root")?;
    }
    Ok(ctx)
}

fn bind_hetero_inverses(
    backend: &Backend,
    ctx: &mut Context,
    query: &Commitment,
    table: &Commitment,
) -> Result<(), &'static str> {
    backend
        .bind_commitment(query, ctx)
        .map_err(|_| "query inverse root")?;
    backend
        .bind_commitment(table, ctx)
        .map_err(|_| "table inverse root")?;
    Ok(())
}

/// The separate PCS backends must use matching security parameters and
/// statement bindings, except for their domain dimensions.
#[allow(clippy::too_many_arguments)]
pub fn prove_heterogeneous(
    boundary: &impl OpeningBoundary,
    query_backend: &Backend,
    table_backend: &Backend,
    roots: &Roots,
    data: &Data,
    indices: &[usize],
    values: &[Scalar],
    table: &[Scalar],
    binding: &[u8],
) -> Result<HeterogeneousProof, &'static str> {
    prove_heterogeneous_inner(
        boundary,
        query_backend,
        table_backend,
        roots,
        data,
        indices,
        values,
        table,
        binding,
        None,
    )
    .map(|v| v.0)
}
#[allow(clippy::too_many_arguments)]
pub fn prove_tagged_heterogeneous(
    boundary: &impl OpeningBoundary,
    query_backend: &Backend,
    table_backend: &Backend,
    roots: &Roots,
    data: &Data,
    indices: &[usize],
    values: &[Scalar],
    table: &[Scalar],
    binding: &[u8],
    tag: &TaggedWitness<'_>,
) -> Result<TaggedProof, &'static str> {
    let (base, flag) = prove_heterogeneous_inner(
        boundary,
        query_backend,
        table_backend,
        roots,
        data,
        indices,
        values,
        table,
        binding,
        Some(tag),
    )?;
    Ok(TaggedProof {
        base,
        flag: flag.ok_or("missing lookup flag")?,
    })
}
#[allow(clippy::too_many_arguments)]
fn prove_heterogeneous_inner(
    boundary: &impl OpeningBoundary,
    query_backend: &Backend,
    table_backend: &Backend,
    roots: &Roots,
    data: &Data,
    indices: &[usize],
    values: &[Scalar],
    table: &[Scalar],
    binding: &[u8],
    tag: Option<&TaggedWitness<'_>>,
) -> Result<(HeterogeneousProof, Option<Open>), &'static str> {
    let _scope = crate::metrics::Scope::new("indexed-lookup");
    if !query_backend.compatible_except_shape(table_backend) {
        return Err("incompatible lookup backends");
    }
    let query_boundary = MeasuredBoundary {
        inner: boundary,
        query: true,
    };
    let table_boundary = MeasuredBoundary {
        inner: boundary,
        query: false,
    };
    let qn = query_backend.num_variables();
    let tn = table_backend.num_variables();
    let qlen = 1usize.checked_shl(qn as u32).ok_or("query shape")?;
    let tlen = 1usize.checked_shl(tn as u32).ok_or("table shape")?;
    if indices.len() != qlen
        || values.len() != qlen
        || table.len() != tlen
        || indices.iter().any(|&i| i >= tlen)
        || tag.is_some_and(|t| {
            t.flag_values.len() != qlen || indices.iter().any(|&i| i >= t.statement.valid_length)
        })
    {
        return Err("shape");
    }
    let index: Vec<_> = indices.iter().map(|&i| Scalar::new(i as u64)).collect();
    let mut counts = vec![Scalar::new(0); tlen];
    for &i in indices {
        counts[i] += Scalar::new(1);
    }
    let (count_root, count_data) = {
        let _guard = crate::metrics::Guard::new(crate::metrics::Event::LookupMultiplicityCommit);
        let source = bincode::serialize(&(b"logup-multiplicity-slot-v1", binding, roots))
            .map_err(|_| "lookup source")?;
        table_backend
            .commit_ready_named(&source, &[counts.clone()])
            .map_err(|_| "count commitment")?
            .pop()
            .ok_or("missing count commitment")?
    };
    let mut qc = hetero_context(
        query_backend,
        qn,
        tn,
        roots,
        &count_root,
        binding,
        tag.map(|t| &t.statement),
    )?;
    let beta = qc.challenge(b"pair-compression");
    let (valid_challenge, endpoint_challenge) = if tag.is_some() {
        (
            qc.challenge(b"valid-tag-compression"),
            qc.challenge(b"endpoint-tag-compression"),
        )
    } else {
        (Scalar::new(0), Scalar::new(0))
    };
    let gamma = qc.challenge(b"inverse-shift");
    let qden: Vec<_> = index
        .iter()
        .zip(values)
        .enumerate()
        .map(|(n, (i, v))| {
            gamma
                + *i
                + beta * *v
                + tag.map_or(Scalar::new(0), |t| {
                    valid_challenge + endpoint_challenge * t.flag_values[n]
                })
        })
        .collect();
    let tden: Vec<_> = table
        .iter()
        .enumerate()
        .map(|(i, v)| {
            gamma
                + Scalar::new(i as u64)
                + beta * *v
                + tag.map_or(Scalar::new(0), |t| {
                    valid_challenge * Scalar::new(u64::from(i < t.statement.valid_length))
                        + endpoint_challenge * Scalar::new(u64::from(i == t.statement.endpoint))
                })
        })
        .collect();
    let qinv = invert(&qden)?;
    let tinv = invert(&tden)?;
    // Both inverse tensors exist after the same compression/shift challenge.
    // Seal one compatible ready set before either inverse-check challenge.
    let inverse_source = bincode::serialize(&(
        b"logup-inverse-slots-v1",
        binding,
        roots,
        &count_root,
        beta,
        gamma,
        valid_challenge,
        endpoint_challenge,
    ))
    .map_err(|_| "lookup inverse source")?;
    let mut inverse_ready = query_backend
        .commit_ready_named(&inverse_source, &[qinv.clone(), tinv.clone()])
        .map_err(|_| "inverse ready commitments")?
        .into_iter();
    let (query_inverse_root, query_inverse_data) = inverse_ready.next().ok_or("query inverse")?;
    let (table_inverse_root, table_inverse_data) = inverse_ready.next().ok_or("table inverse")?;
    bind_hetero_inverses(
        query_backend,
        &mut qc,
        &query_inverse_root,
        &table_inverse_root,
    )?;
    let (reduction, inverse, index_open, value_open, flag_point) = boolean_product(
        &query_boundary,
        query_backend,
        &mut qc,
        &qinv,
        &qden,
        &query_inverse_root,
        &query_inverse_data,
        &roots.index,
        &data.index,
        OpeningRole::Dynamic,
        Some((&roots.value, &data.value)),
    )?;
    let flag_open = if let Some(t) = tag {
        Some(open(
            &query_boundary,
            query_backend,
            OpeningRole::Dynamic,
            t.statement.flag,
            t.flag_data,
            &flag_point,
            &mut qc,
        )?)
    } else {
        None
    };
    let query = QueryInverse {
        reduction,
        inverse,
        index: index_open,
        value: value_open.ok_or("value")?,
    };
    let (total, sum, sum_end) = sumcheck::prove::<F, Context>(&qinv, &mut qc).map_err(|_| "sum")?;
    let query_sum_open = open(
        &query_boundary,
        query_backend,
        OpeningRole::Dynamic,
        &query_inverse_root,
        &query_inverse_data,
        &sum_end.point,
        &mut qc,
    )?;
    if query_sum_open.value != sum_end.value {
        return Err("sum opening");
    }

    let mut tc = hetero_context(
        table_backend,
        qn,
        tn,
        roots,
        &count_root,
        binding,
        tag.map(|t| &t.statement),
    )?;
    let mut challenge_bytes = beta.as_canonical_u64().to_le_bytes().to_vec();
    if tag.is_some() {
        challenge_bytes.extend(valid_challenge.as_canonical_u64().to_le_bytes());
        challenge_bytes.extend(endpoint_challenge.as_canonical_u64().to_le_bytes());
    }
    challenge_bytes.extend(gamma.as_canonical_u64().to_le_bytes());
    tc.append(b"query-challenges", &challenge_bytes);
    bind_hetero_inverses(
        table_backend,
        &mut tc,
        &query_inverse_root,
        &table_inverse_root,
    )?;
    tc.append(b"query-total", &total.as_canonical_u64().to_le_bytes());
    let (reduction, inverse, table_open, _, _) = boolean_product(
        &table_boundary,
        table_backend,
        &mut tc,
        &tinv,
        &tden,
        &table_inverse_root,
        &table_inverse_data,
        &roots.table,
        &data.table,
        OpeningRole::Static,
        None,
    )?;
    let table_proof = TableInverse {
        reduction,
        inverse,
        table: table_open,
    };
    let (product_sum, reduction, end) =
        product_sumcheck::prove::<F, Context>(&counts, &tinv, &mut tc)
            .map_err(|_| "product sum")?;
    if total != product_sum {
        return Err("lookup multiset");
    }
    let count = open(
        &table_boundary,
        table_backend,
        OpeningRole::Dynamic,
        &count_root,
        &count_data,
        &end.claim.point,
        &mut tc,
    )?;
    let inverse = open(
        &table_boundary,
        table_backend,
        OpeningRole::Dynamic,
        &table_inverse_root,
        &table_inverse_data,
        &end.claim.point,
        &mut tc,
    )?;
    if count.value != end.left || inverse.value != end.right {
        return Err("product opening");
    }
    Ok((
        HeterogeneousProof {
            count_root,
            query_inverse_root,
            table_inverse_root,
            query,
            table: table_proof,
            total,
            sum,
            query_sum_open,
            product: ProductSum {
                reduction,
                count,
                inverse,
            },
        },
        flag_open,
    ))
}

pub fn verify_heterogeneous(
    boundary: &impl OpeningBoundary,
    query_backend: &Backend,
    table_backend: &Backend,
    roots: &Roots,
    proof: &HeterogeneousProof,
    binding: &[u8],
) -> Result<(), &'static str> {
    verify_heterogeneous_inner(
        boundary,
        query_backend,
        table_backend,
        roots,
        proof,
        binding,
        None,
    )
}
pub fn verify_tagged_heterogeneous<'a>(
    boundary: &impl OpeningBoundary,
    query_backend: &'a Backend,
    table_backend: &Backend,
    roots: &Roots,
    proof: &TaggedProof,
    binding: &[u8],
    tag: &TaggedStatement<'_>,
) -> Result<TaggedReceipt<'a>, &'static str> {
    verify_heterogeneous_inner(
        boundary,
        query_backend,
        table_backend,
        roots,
        &proof.base,
        binding,
        Some((tag, &proof.flag)),
    )?;
    Ok(TaggedReceipt {
        backend: query_backend,
        index: roots.index.clone(),
        flag: tag.flag.clone(),
        valid_length: tag.valid_length,
        endpoint: tag.endpoint,
        binding: binding.to_vec(),
    })
}
#[allow(clippy::too_many_arguments)]
fn verify_heterogeneous_inner(
    boundary: &impl OpeningBoundary,
    query_backend: &Backend,
    table_backend: &Backend,
    roots: &Roots,
    proof: &HeterogeneousProof,
    binding: &[u8],
    tag: Option<(&TaggedStatement<'_>, &Open)>,
) -> Result<(), &'static str> {
    let _scope = crate::metrics::Scope::new("indexed-lookup");
    if !query_backend.compatible_except_shape(table_backend) {
        return Err("incompatible lookup backends");
    }
    let query_boundary = MeasuredBoundary {
        inner: boundary,
        query: true,
    };
    let table_boundary = MeasuredBoundary {
        inner: boundary,
        query: false,
    };
    let qn = query_backend.num_variables();
    let tn = table_backend.num_variables();
    let mut qc = hetero_context(
        query_backend,
        qn,
        tn,
        roots,
        &proof.count_root,
        binding,
        tag.map(|t| t.0),
    )?;
    let beta = qc.challenge(b"pair-compression");
    let (valid_challenge, endpoint_challenge) = if tag.is_some() {
        (
            qc.challenge(b"valid-tag-compression"),
            qc.challenge(b"endpoint-tag-compression"),
        )
    } else {
        (Scalar::new(0), Scalar::new(0))
    };
    let gamma = qc.challenge(b"inverse-shift");
    query_backend
        .validate_ready(
            &[
                proof.query_inverse_root.clone(),
                proof.table_inverse_root.clone(),
            ],
            &[qn, tn],
        )
        .map_err(|_| "inverse ready layout")?;
    table_backend
        .validate_ready(std::slice::from_ref(&proof.count_root), &[tn])
        .map_err(|_| "multiplicity ready layout")?;
    bind_hetero_inverses(
        query_backend,
        &mut qc,
        &proof.query_inverse_root,
        &proof.table_inverse_root,
    )?;
    let r = point(&mut qc, b"inverse-check-point", qn);
    let end =
        mul_reduction::verify::<F, Context>(&r, &Scalar::new(1), &proof.query.reduction, &mut qc)
            .map_err(|_| "query reduction")?;
    check(
        &query_boundary,
        query_backend,
        OpeningRole::Dynamic,
        &proof.query_inverse_root,
        &end.point,
        &proof.query.inverse,
        &mut qc,
    )?;
    check(
        &query_boundary,
        query_backend,
        OpeningRole::Dynamic,
        &roots.index,
        &end.point,
        &proof.query.index,
        &mut qc,
    )?;
    check(
        &query_boundary,
        query_backend,
        OpeningRole::Dynamic,
        &roots.value,
        &end.point,
        &proof.query.value,
        &mut qc,
    )?;
    let flag_value = if let Some((t, flag)) = tag {
        check(
            &query_boundary,
            query_backend,
            OpeningRole::Dynamic,
            t.flag,
            &end.point,
            flag,
            &mut qc,
        )?;
        valid_challenge + endpoint_challenge * flag.value
    } else {
        Scalar::new(0)
    };
    if end.claim
        != end.weight
            * proof.query.inverse.value
            * (gamma + proof.query.index.value + beta * proof.query.value.value + flag_value)
    {
        return Err("query relation");
    }
    let end =
        sumcheck::verify::<F, Context>(qn, &proof.total, &proof.sum, &mut qc).map_err(|_| "sum")?;
    check(
        &query_boundary,
        query_backend,
        OpeningRole::Dynamic,
        &proof.query_inverse_root,
        &end.point,
        &proof.query_sum_open,
        &mut qc,
    )?;
    if end.value != proof.query_sum_open.value {
        return Err("sum terminal");
    }

    let mut tc = hetero_context(
        table_backend,
        qn,
        tn,
        roots,
        &proof.count_root,
        binding,
        tag.map(|t| t.0),
    )?;
    let mut challenge_bytes = beta.as_canonical_u64().to_le_bytes().to_vec();
    if tag.is_some() {
        challenge_bytes.extend(valid_challenge.as_canonical_u64().to_le_bytes());
        challenge_bytes.extend(endpoint_challenge.as_canonical_u64().to_le_bytes());
    }
    challenge_bytes.extend(gamma.as_canonical_u64().to_le_bytes());
    tc.append(b"query-challenges", &challenge_bytes);
    bind_hetero_inverses(
        table_backend,
        &mut tc,
        &proof.query_inverse_root,
        &proof.table_inverse_root,
    )?;
    tc.append(
        b"query-total",
        &proof.total.as_canonical_u64().to_le_bytes(),
    );
    let r = point(&mut tc, b"inverse-check-point", tn);
    let end =
        mul_reduction::verify::<F, Context>(&r, &Scalar::new(1), &proof.table.reduction, &mut tc)
            .map_err(|_| "table reduction")?;
    check(
        &table_boundary,
        table_backend,
        OpeningRole::Dynamic,
        &proof.table_inverse_root,
        &end.point,
        &proof.table.inverse,
        &mut tc,
    )?;
    check(
        &table_boundary,
        table_backend,
        OpeningRole::Static,
        &roots.table,
        &end.point,
        &proof.table.table,
        &mut tc,
    )?;
    let table_tag = if let Some((t, _)) = tag {
        let prefix = crate::protocols::tensor::public::evaluate(&end.point, |i| {
            Scalar::new(u64::from(i < t.valid_length))
        })?;
        let marker = crate::protocols::tensor::public::evaluate(&end.point, |i| {
            Scalar::new(u64::from(i == t.endpoint))
        })?;
        valid_challenge * prefix + endpoint_challenge * marker
    } else {
        Scalar::new(0)
    };
    if end.claim
        != end.weight
            * proof.table.inverse.value
            * (gamma + index_eval(&end.point) + beta * proof.table.table.value + table_tag)
    {
        return Err("table relation");
    }
    let end =
        product_sumcheck::verify::<F, Context>(tn, &proof.total, &proof.product.reduction, &mut tc)
            .map_err(|_| "product sum")?;
    check(
        &table_boundary,
        table_backend,
        OpeningRole::Dynamic,
        &proof.count_root,
        &end.point,
        &proof.product.count,
        &mut tc,
    )?;
    check(
        &table_boundary,
        table_backend,
        OpeningRole::Dynamic,
        &proof.table_inverse_root,
        &end.point,
        &proof.product.inverse,
        &mut tc,
    )?;
    if end.product != proof.product.count.value * proof.product.inverse.value {
        return Err("product terminal");
    }
    Ok(())
}
