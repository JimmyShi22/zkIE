//! Integer row-sum tolerance, including canonical zero padded rows.
use crate::node::data_node::GraphBoundary;
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use zkie_core::protocols::{arithmetic::affine, range};
const ONE: i64 = 1 << super::PROBABILITY_FRACTION_BITS;
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    delta: Commitment,
    relation: affine::Proof,
    low: range::Proof,
    high: range::Proof,
}
fn signed(x: i64) -> Scalar {
    range::signed(x)
}
fn params(eps: u32) -> Result<(i64, u8), &'static str> {
    if eps == 0 || eps >= (1 << (super::PROBABILITY_FRACTION_BITS - 1)) {
        return Err("normalization tolerance");
    }
    let eps = i64::from(eps);
    let width = (2 * eps as u64).next_power_of_two().trailing_zeros() as u8;
    Ok((eps, width))
}
pub(crate) fn active(
    rows: &Backend,
    heads: usize,
    tokens: usize,
    valid_length: usize,
) -> Result<(Commitment, ProverData, Vec<i64>), &'static str> {
    let n = 1usize
        .checked_shl(rows.num_variables() as u32)
        .ok_or("normalization shape")?;
    let count = heads.checked_mul(tokens).ok_or("normalization shape")?;
    if count > n || valid_length == 0 || valid_length > tokens {
        return Err("normalization shape");
    }
    let mut v = vec![0i64; n];
    for h in 0..heads {
        v[h * tokens..h * tokens + valid_length].fill(1);
    }
    let values: Vec<_> = v.iter().copied().map(signed).collect();
    let (root, data) = rows
        .commit(&values, &mut rows.context())
        .map_err(|_| "normalization active")?;
    Ok((root, data, v))
}
fn statement(delta: &Commitment, sums: &Commitment, active: &Commitment) -> affine::Statement {
    affine::Statement {
        roots: vec![delta.clone(), sums.clone(), active.clone()],
        coefficients: vec![signed(1), signed(-1), signed(ONE)],
        constant: signed(0),
    }
}
pub fn prove(
    rows: &Backend,
    heads: usize,
    tokens: usize,
    tolerance: u32,
    sums: &[i64],
    sum_root: &Commitment,
    sum_data: &ProverData,
) -> Result<Proof, &'static str> {
    prove_with_length(
        rows, heads, tokens, tokens, tolerance, sums, sum_root, sum_data,
    )
}
pub fn prove_with_length(
    rows: &Backend,
    heads: usize,
    tokens: usize,
    valid_length: usize,
    tolerance: u32,
    sums: &[i64],
    sum_root: &Commitment,
    sum_data: &ProverData,
) -> Result<Proof, &'static str> {
    let (eps, width) = params(tolerance)?;
    let (ar, ad, a) = active(rows, heads, tokens, valid_length)?;
    if sums.len() != a.len() {
        return Err("normalization shape");
    }
    let d: Vec<i64> = sums.iter().zip(&a).map(|(&s, &x)| s - ONE * x).collect();
    if d.iter().any(|v| v.abs() > eps) {
        return Err("normalization tolerance");
    }
    let values: Vec<_> = d.iter().copied().map(signed).collect();
    let (dr, dd) = rows
        .commit(&values, &mut rows.context())
        .map_err(|_| "normalization delta")?;
    let relation = affine::prove(
        &GraphBoundary,
        affine::Version::Variables(rows.num_variables()),
        rows,
        &statement(&dr, sum_root, &ar),
        &[dd.clone(), sum_data.clone(), ad],
    )?;
    let low = range::prove(&GraphBoundary, rows, &dr, dd.clone(), &d, -eps, width)?;
    let high = range::prove(
        &GraphBoundary,
        rows,
        &dr,
        dd,
        &d,
        eps - ((1i64 << width) - 1),
        width,
    )?;
    Ok(Proof {
        delta: dr,
        relation,
        low,
        high,
    })
}
pub fn verify(
    rows: &Backend,
    heads: usize,
    tokens: usize,
    tolerance: u32,
    sums: &Commitment,
    p: &Proof,
) -> Result<(), &'static str> {
    verify_with_length(rows, heads, tokens, tokens, tolerance, sums, p)
}
pub fn verify_with_length(
    rows: &Backend,
    heads: usize,
    tokens: usize,
    valid_length: usize,
    tolerance: u32,
    sums: &Commitment,
    p: &Proof,
) -> Result<(), &'static str> {
    let (eps, width) = params(tolerance)?;
    let (ar, _, _) = active(rows, heads, tokens, valid_length)?;
    affine::verify(
        &GraphBoundary,
        affine::Version::Variables(rows.num_variables()),
        rows,
        &statement(&p.delta, sums, &ar),
        &p.relation,
    )?;
    range::verify(&GraphBoundary, rows, &p.delta, -eps, width, &p.low)?;
    range::verify(
        &GraphBoundary,
        rows,
        &p.delta,
        eps - ((1i64 << width) - 1),
        width,
        &p.high,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use zkie_core::pcs::whir::Parameters;
    #[test]
    fn rejects_excess_row_deviation_and_wrong_sum_root() {
        let mut b = Backend::new(Parameters {
            version: 1,
            num_variables: 5,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        b.set_execution_pool(Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap(),
        ));
        let mut valid = vec![0; 32];
        valid[..2].fill(ONE);
        let values: Vec<_> = valid.iter().copied().map(signed).collect();
        let (r, d) = b.commit(&values, &mut b.context()).unwrap();
        let p = prove(&b, 1, 2, 2112, &valid, &r, &d).unwrap();
        verify(&b, 1, 2, 2112, &r, &p).unwrap();
        let mut invalid = valid.clone();
        invalid[1] += 2113;
        let values: Vec<_> = invalid.iter().copied().map(signed).collect();
        let (bad, bd) = b.commit(&values, &mut b.context()).unwrap();
        assert!(prove(&b, 1, 2, 2112, &invalid, &bad, &bd).is_err());
        assert!(verify(&b, 1, 2, 2112, &bad, &p).is_err());
    }
}
