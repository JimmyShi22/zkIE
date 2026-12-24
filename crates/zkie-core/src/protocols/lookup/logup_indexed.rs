//! Experimental fixed-size indexed lookup argument; the caller supplies Model integration.
//! Research parameters only; no privacy or production-security claim.
use crate::{
    protocols::sumcheck::mul_reduction, protocols::sumcheck::product_sumcheck,
    protocols::sumcheck::sumcheck, Transcript,
};
use p3_field::Field;

use crate::pcs::whir::{
    Backend, Commitment, Context, GoldilocksSumcheckField as F, Opening, ProverData, Scalar,
};

pub use crate::protocols::opening::{OpeningBoundary, OpeningRole};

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
fn bind(backend: &Backend, roots: &Roots, count: &Commitment) -> Result<Context, &'static str> {
    let mut ctx = backend.context();
    ctx.append(b"zkie-logup-indexed-research-v1", b"256");
    for r in [&roots.index, &roots.value, &roots.table, count] {
        backend.bind_commitment(r, &mut ctx).map_err(|_| "bind")?;
    }
    Ok(ctx)
}
fn point(ctx: &mut Context, label: &'static [u8]) -> Vec<Scalar> {
    (0..8).map(|_| ctx.challenge(label)).collect()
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
) -> Result<(MulProof, Open, Open, Option<Open>), &'static str> {
    let r = point(ctx, b"inverse-check-point");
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
    Ok((reduction, inverse, left, right))
}

/// Exactly 256 query rows and a 256-entry table. All entries are legal; there
/// is no padding, masked lookup, range checking or table-generation proof.
pub fn prove(
    boundary: &impl OpeningBoundary,
    backend: &Backend,
    roots: &Roots,
    data: &Data,
    indices: &[u8],
    values: &[Scalar],
    table: &[Scalar],
) -> Result<Proof, &'static str> {
    if indices.len() != 256 || values.len() != 256 || table.len() != 256 {
        return Err("shape");
    }
    let index: Vec<_> = indices.iter().map(|&x| Scalar::new(x as u64)).collect();
    let mut counts = vec![Scalar::new(0); 256];
    for &i in indices {
        counts[i as usize] += Scalar::new(1);
    }
    let (count_root, count_data) = backend
        .commit(&counts, &mut backend.context())
        .map_err(|_| "count commitment")?;
    let mut ctx = bind(backend, roots, &count_root)?;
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
    let (reduction, inverse, index_open, value_open) = boolean_product(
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
    let (reduction, inverse, table_open, _) = boolean_product(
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

pub fn verify(
    boundary: &impl OpeningBoundary,
    backend: &Backend,
    roots: &Roots,
    proof: &Proof,
) -> Result<(), &'static str> {
    let mut ctx = bind(backend, roots, &proof.count_root)?;
    let beta = ctx.challenge(b"pair-compression");
    let gamma = ctx.challenge(b"inverse-shift");
    backend
        .bind_commitment(&proof.query_inverse_root, &mut ctx)
        .map_err(|_| "query inverse root")?;
    backend
        .bind_commitment(&proof.table_inverse_root, &mut ctx)
        .map_err(|_| "table inverse root")?;
    let r = point(&mut ctx, b"inverse-check-point");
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
    let r = point(&mut ctx, b"inverse-check-point");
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
        sumcheck::verify::<F, Context>(8, &proof.total, &proof.sum, &mut ctx).map_err(|_| "sum")?;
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
    let end =
        product_sumcheck::verify::<F, Context>(8, &proof.total, &proof.product.reduction, &mut ctx)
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
