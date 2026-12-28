//! Heterogeneous indexed LogUp using virtual fraction-sum trees.
use super::*;
use crate::protocols::lookup::fraction_tree;

pub(super) fn prove(
    boundary: &impl OpeningBoundary,
    qb: &Backend,
    tb: &Backend,
    roots: &Roots,
    data: &Data,
    indices: &[usize],
    values: &[Scalar],
    table: &[Scalar],
    binding: &[u8],
    tag: Option<&TaggedWitness<'_>>,
) -> Result<(HeterogeneousProof, Option<Open>), &'static str> {
    let _scope = crate::metrics::Scope::new("indexed-lookup-gkr");
    if !qb.compatible_except_shape(tb) {
        return Err("incompatible lookup backends");
    }
    let qn = qb.num_variables();
    let tn = tb.num_variables();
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
    let mut counts = vec![Scalar::new(0); tlen];
    for &i in indices {
        counts[i] += Scalar::new(1);
    }
    let (count_root, count_data) = {
        let _guard = crate::metrics::Guard::new(crate::metrics::Event::LookupMultiplicityCommit);
        let source = multiplicity_source(binding, qn, tn)?;
        tb.commit_ready_named(&source, &[counts.clone()])
            .map_err(|_| "count commitment")?
            .pop()
            .ok_or("missing count commitment")?
    };
    let mut ctx = hetero_context(
        qb,
        qn,
        tn,
        roots,
        &count_root,
        binding,
        tag.map(|t| &t.statement),
    )?;
    ctx.append(b"fraction-tree-logup-v1", b"");
    let beta = ctx.challenge(b"pair-compression");
    let (valid, endpoint) = if tag.is_some() {
        (
            ctx.challenge(b"valid-tag-compression"),
            ctx.challenge(b"endpoint-tag-compression"),
        )
    } else {
        (Scalar::new(0), Scalar::new(0))
    };
    let gamma = ctx.challenge(b"inverse-shift");
    let qden: Vec<_> = indices
        .iter()
        .zip(values)
        .enumerate()
        .map(|(n, (&i, v))| {
            gamma
                + Scalar::new(i as u64)
                + beta * *v
                + tag.map_or(Scalar::new(0), |t| valid + endpoint * t.flag_values[n])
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
                    valid * Scalar::new(u64::from(i < t.statement.valid_length))
                        + endpoint * Scalar::new(u64::from(i == t.statement.endpoint))
                })
        })
        .collect();
    let qbnd = MeasuredBoundary {
        inner: boundary,
        query: true,
    };
    let tbnd = MeasuredBoundary {
        inner: boundary,
        query: false,
    };
    let qnum = vec![-Scalar::new(1); qlen];
    let (query, qe) = fraction_tree::prove::<F, Context>(&qnum, &qden, &mut ctx)?;
    let index = open(
        &qbnd,
        qb,
        OpeningRole::Dynamic,
        &roots.index,
        &data.index,
        &qe.point,
        &mut ctx,
    )?;
    let value = open(
        &qbnd,
        qb,
        OpeningRole::Dynamic,
        &roots.value,
        &data.value,
        &qe.point,
        &mut ctx,
    )?;
    let flag = tag
        .map(|t| {
            open(
                &qbnd,
                qb,
                OpeningRole::Dynamic,
                t.statement.flag,
                t.flag_data,
                &qe.point,
                &mut ctx,
            )
        })
        .transpose()?;
    let expected = gamma
        + index.value
        + beta * value.value
        + flag
            .as_ref()
            .map_or(Scalar::new(0), |o| valid + endpoint * o.value);
    if qe.numerator != -Scalar::new(1) || qe.denominator != expected {
        return Err("query GKR terminal");
    }
    let mut ctx = table_context(
        tb,
        qn,
        tn,
        roots,
        &count_root,
        binding,
        tag.map(|t| &t.statement),
        &[
            beta,
            valid,
            endpoint,
            gamma,
            query.numerator,
            query.denominator,
        ],
    )?;
    let (table_tree, te) = fraction_tree::prove::<F, Context>(&counts, &tden, &mut ctx)?;
    let table_open = open(
        &tbnd,
        tb,
        OpeningRole::Static,
        &roots.table,
        &data.table,
        &te.point,
        &mut ctx,
    )?;
    let count = open(
        &tbnd,
        tb,
        OpeningRole::Dynamic,
        &count_root,
        &count_data,
        &te.point,
        &mut ctx,
    )?;
    let tags = table_tags(&te.point, valid, endpoint, tag.map(|t| &t.statement))?;
    if te.numerator != count.value
        || te.denominator != gamma + index_eval(&te.point) + beta * table_open.value + tags
    {
        return Err("table GKR terminal");
    }
    if query.numerator * table_tree.denominator + table_tree.numerator * query.denominator
        != Scalar::new(0)
    {
        return Err("lookup multiset");
    }
    Ok((
        HeterogeneousProof {
            count_root,
            query,
            table: table_tree,
            index,
            value,
            table_open,
            count,
        },
        flag,
    ))
}
fn table_tags(
    p: &[Scalar],
    valid: Scalar,
    endpoint: Scalar,
    tag: Option<&TaggedStatement<'_>>,
) -> Result<Scalar, &'static str> {
    if let Some(t) = tag {
        let prefix = crate::protocols::tensor::public::evaluate(p, |i| {
            Scalar::new(u64::from(i < t.valid_length))
        })?;
        let marker = crate::protocols::tensor::public::evaluate(p, |i| {
            Scalar::new(u64::from(i == t.endpoint))
        })?;
        Ok(valid * prefix + endpoint * marker)
    } else {
        Ok(Scalar::new(0))
    }
}
pub(super) fn verify(
    boundary: &impl OpeningBoundary,
    qb: &Backend,
    tb: &Backend,
    roots: &Roots,
    p: &HeterogeneousProof,
    binding: &[u8],
    tag: Option<(&TaggedStatement<'_>, &Open)>,
) -> Result<(), &'static str> {
    let _scope = crate::metrics::Scope::new("indexed-lookup-gkr");
    if !qb.compatible_except_shape(tb) {
        return Err("incompatible lookup backends");
    }
    let qn = qb.num_variables();
    let tn = tb.num_variables();
    tb.validate_ready(std::slice::from_ref(&p.count_root), &[tn])
        .map_err(|_| "multiplicity ready layout")?;
    let mut ctx = hetero_context(qb, qn, tn, roots, &p.count_root, binding, tag.map(|t| t.0))?;
    ctx.append(b"fraction-tree-logup-v1", b"");
    let beta = ctx.challenge(b"pair-compression");
    let (valid, endpoint) = if tag.is_some() {
        (
            ctx.challenge(b"valid-tag-compression"),
            ctx.challenge(b"endpoint-tag-compression"),
        )
    } else {
        (Scalar::new(0), Scalar::new(0))
    };
    let gamma = ctx.challenge(b"inverse-shift");
    let qbnd = MeasuredBoundary {
        inner: boundary,
        query: true,
    };
    let tbnd = MeasuredBoundary {
        inner: boundary,
        query: false,
    };
    let qe = fraction_tree::verify::<F, Context>(qn, &p.query, &mut ctx)?;
    check(
        &qbnd,
        qb,
        OpeningRole::Dynamic,
        &roots.index,
        &qe.point,
        &p.index,
        &mut ctx,
    )?;
    check(
        &qbnd,
        qb,
        OpeningRole::Dynamic,
        &roots.value,
        &qe.point,
        &p.value,
        &mut ctx,
    )?;
    let flag = if let Some((t, o)) = tag {
        check(
            &qbnd,
            qb,
            OpeningRole::Dynamic,
            t.flag,
            &qe.point,
            o,
            &mut ctx,
        )?;
        valid + endpoint * o.value
    } else {
        Scalar::new(0)
    };
    if qe.numerator != -Scalar::new(1)
        || qe.denominator != gamma + p.index.value + beta * p.value.value + flag
    {
        return Err("query GKR terminal");
    }
    let mut ctx = table_context(
        tb,
        qn,
        tn,
        roots,
        &p.count_root,
        binding,
        tag.map(|t| t.0),
        &[
            beta,
            valid,
            endpoint,
            gamma,
            p.query.numerator,
            p.query.denominator,
        ],
    )?;
    let te = fraction_tree::verify::<F, Context>(tn, &p.table, &mut ctx)?;
    check(
        &tbnd,
        tb,
        OpeningRole::Static,
        &roots.table,
        &te.point,
        &p.table_open,
        &mut ctx,
    )?;
    check(
        &tbnd,
        tb,
        OpeningRole::Dynamic,
        &p.count_root,
        &te.point,
        &p.count,
        &mut ctx,
    )?;
    let tags = table_tags(&te.point, valid, endpoint, tag.map(|t| t.0))?;
    if te.numerator != p.count.value
        || te.denominator != gamma + index_eval(&te.point) + beta * p.table_open.value + tags
    {
        return Err("table GKR terminal");
    }
    if p.query.numerator * p.table.denominator + p.table.numerator * p.query.denominator
        != Scalar::new(0)
    {
        return Err("lookup multiset");
    }
    Ok(())
}

fn table_context(
    tb: &Backend,
    qn: usize,
    tn: usize,
    roots: &Roots,
    count: &Commitment,
    binding: &[u8],
    tag: Option<&TaggedStatement<'_>>,
    values: &[Scalar],
) -> Result<Context, &'static str> {
    let mut ctx = hetero_context(tb, qn, tn, roots, count, binding, tag)?;
    ctx.append(
        b"fraction-tree-table-v1",
        &bincode::serialize(values).map_err(|_| "GKR challenge encoding")?,
    );
    Ok(ctx)
}

pub(super) fn multiplicity_source(
    binding: &[u8],
    qn: usize,
    tn: usize,
) -> Result<Vec<u8>, &'static str> {
    if binding.is_empty() {
        return Err("lookup instance binding");
    }
    bincode::serialize(&(b"logup-multiplicity-instance-v2", binding, qn, tn))
        .map_err(|_| "lookup source")
}
