//! Batched field matrix-product relation using existing sumcheck and PCS.
//! The caller owns the statement roots and is responsible for integer ranges,
//! padding, scale conversion, and connecting these roots to the surrounding graph.
use crate::pcs::whir::{
    Backend, Commitment, GoldilocksSumcheckField as F, Opening, ProverData, Scalar,
};
use crate::protocols::opening::{OpeningBoundary, OpeningRole};
use crate::protocols::sumcheck::product_sumcheck;
use crate::Transcript;
pub mod virtual_claim;
pub mod virtual_input;
pub mod virtual_pair;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub rows: usize,
    pub inner: usize,
    pub columns: usize,
}
impl Shape {
    fn bits(self, backend: &Backend) -> Result<(usize, usize, usize, usize), &'static str> {
        if !self.rows.is_power_of_two()
            || !self.inner.is_power_of_two()
            || !self.columns.is_power_of_two()
        {
            return Err("matrix shape");
        }
        let r = self.rows.trailing_zeros() as usize;
        let k = self.inner.trailing_zeros() as usize;
        let c = self.columns.trailing_zeros() as usize;
        let n = backend.num_variables();
        if r + k > n || k + c > n || r + c > n || n > 20 {
            return Err("matrix backend shape");
        }
        Ok((r, k, c, n))
    }
}
pub struct Statement {
    pub shape: Shape,
    pub input: Commitment,
    pub weight: Commitment,
    pub output: Commitment,
}
pub struct Data {
    pub input: ProverData,
    pub weight: ProverData,
    pub output: ProverData,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    output_value: Scalar,
    output_opening: Opening,
    reduction: product_sumcheck::Proof<Scalar>,
    input_value: Scalar,
    input_opening: Opening,
    weight_value: Scalar,
    weight_opening: Opening,
}

fn basis(point: &[Scalar]) -> Vec<Scalar> {
    let mut result = vec![Scalar::new(1)];
    for &r in point {
        let n = result.len();
        result.resize(n * 2, Scalar::new(0));
        for i in 0..n {
            let x = result[i];
            result[i] = x * (Scalar::new(1) - r);
            result[i + n] = x * r;
        }
    }
    result
}
fn context(b: &Backend, s: &Statement) -> Result<crate::pcs::whir::Context, &'static str> {
    s.shape.bits(b)?;
    let mut c = b.context();
    c.append(b"zkie-matrix-product-v1", b"");
    for n in [s.shape.rows, s.shape.inner, s.shape.columns] {
        c.append(b"dimension", &(n as u64).to_le_bytes());
    }
    for root in [&s.input, &s.weight, &s.output] {
        b.bind_commitment(root, &mut c).map_err(|_| "matrix root")?;
    }
    Ok(c)
}
fn challenges(
    c: &mut crate::pcs::whir::Context,
    r: usize,
    col: usize,
) -> (Vec<Scalar>, Vec<Scalar>) {
    let columns = (0..col).map(|_| c.challenge(b"matrix-column")).collect();
    let rows = (0..r).map(|_| c.challenge(b"matrix-row")).collect();
    (rows, columns)
}
fn point(low: &[Scalar], high: &[Scalar], n: usize) -> Vec<Scalar> {
    let mut p = Vec::with_capacity(n);
    p.extend_from_slice(low);
    p.extend_from_slice(high);
    p.resize(n, Scalar::new(0));
    p
}

/// Reduce an output-table claim to authenticated input and weight openings.
/// The supplied tables must use k+inner*row and k+inner*column layouts.
pub fn prove(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    s: &Statement,
    d: &Data,
    input: &[Scalar],
    weight: &[Scalar],
) -> Result<Proof, &'static str> {
    let (r, k, col, n) = s.shape.bits(b)?;
    let lanes = 1usize.checked_shl(n as u32).ok_or("matrix shape")?;
    if input.len() != lanes || weight.len() != lanes {
        return Err("matrix table shape");
    }
    let mut c = context(b, s)?;
    let (rt, rc) = challenges(&mut c, r, col);
    let output_point = point(&rc, &rt, n);
    let (output_opening, output_value) = boundary
        .open(
            b,
            OpeningRole::Dynamic,
            &s.output,
            d.output.clone(),
            &output_point,
            &mut c,
        )
        .map_err(|_| "matrix output opening")?;
    let rows = basis(&rt);
    let columns = basis(&rc);
    let mut left = vec![Scalar::new(0); s.shape.inner];
    let mut right = vec![Scalar::new(0); s.shape.inner];
    for (i, &coefficient) in rows.iter().enumerate() {
        for j in 0..s.shape.inner {
            left[j] += input[j + s.shape.inner * i] * coefficient;
        }
    }
    for (i, &coefficient) in columns.iter().enumerate() {
        for j in 0..s.shape.inner {
            right[j] += weight[j + s.shape.inner * i] * coefficient;
        }
    }
    let (sum, reduction, end) =
        product_sumcheck::prove::<F, _>(&left, &right, &mut c).map_err(|_| "matrix reduction")?;
    if sum != output_value || end.claim.point.len() != k {
        return Err("matrix product");
    }
    let input_point = point(&end.claim.point, &rt, n);
    let weight_point = point(&end.claim.point, &rc, n);
    let (input_opening, input_value) = boundary
        .open(
            b,
            OpeningRole::Dynamic,
            &s.input,
            d.input.clone(),
            &input_point,
            &mut c,
        )
        .map_err(|_| "matrix input opening")?;
    let (weight_opening, weight_value) = boundary
        .open(
            b,
            OpeningRole::Static,
            &s.weight,
            d.weight.clone(),
            &weight_point,
            &mut c,
        )
        .map_err(|_| "matrix weight opening")?;
    if input_value != end.left || weight_value != end.right {
        return Err("matrix terminal");
    }
    Ok(Proof {
        output_value,
        output_opening,
        reduction,
        input_value,
        input_opening,
        weight_value,
        weight_opening,
    })
}

pub fn verify(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    s: &Statement,
    p: &Proof,
) -> Result<(), &'static str> {
    let (r, k, col, n) = s.shape.bits(b)?;
    let mut c = context(b, s)?;
    let (rt, rc) = challenges(&mut c, r, col);
    boundary
        .verify(
            b,
            OpeningRole::Dynamic,
            &s.output,
            &point(&rc, &rt, n),
            &p.output_value,
            &p.output_opening,
            &mut c,
        )
        .map_err(|_| "matrix output opening")?;
    let end = product_sumcheck::verify::<F, _>(k, &p.output_value, &p.reduction, &mut c)
        .map_err(|_| "matrix reduction")?;
    boundary
        .verify(
            b,
            OpeningRole::Dynamic,
            &s.input,
            &point(&end.point, &rt, n),
            &p.input_value,
            &p.input_opening,
            &mut c,
        )
        .map_err(|_| "matrix input opening")?;
    boundary
        .verify(
            b,
            OpeningRole::Static,
            &s.weight,
            &point(&end.point, &rc, n),
            &p.weight_value,
            &p.weight_opening,
            &mut c,
        )
        .map_err(|_| "matrix weight opening")?;
    if end.product != p.input_value * p.weight_value {
        return Err("matrix terminal");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pcs::whir::{Context, Parameters};
    use crate::OpeningVerifier;
    struct TestBoundary;
    impl OpeningBoundary for TestBoundary {
        fn open(
            &self,
            b: &Backend,
            _: OpeningRole,
            _: &Commitment,
            d: ProverData,
            p: &Vec<Scalar>,
            c: &mut Context,
        ) -> Result<(Opening, Scalar), &'static str> {
            b.open(d, p, c).map_err(|_| "open")
        }
        fn verify(
            &self,
            b: &Backend,
            _: OpeningRole,
            root: &Commitment,
            p: &Vec<Scalar>,
            v: &Scalar,
            o: &Opening,
            c: &mut Context,
        ) -> Result<(), &'static str> {
            b.verify_opening(root, p, v, o, c).map_err(|_| "verify")
        }
    }
    #[test]
    fn matrix_statement_and_openings_roundtrip() {
        let b = Backend::new(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let shape = Shape {
            rows: 2,
            inner: 4,
            columns: 8,
        };
        let mut x = vec![Scalar::new(0); 256];
        let mut w = x.clone();
        let mut y = x.clone();
        for t in 0..shape.rows {
            for k in 0..shape.inner {
                x[k + shape.inner * t] = Scalar::new((t + k + 1) as u64);
            }
        }
        for j in 0..shape.columns {
            for k in 0..shape.inner {
                w[k + shape.inner * j] = Scalar::new((1 + j * 2 + k) as u64);
            }
        }
        for t in 0..shape.rows {
            for j in 0..shape.columns {
                y[j + shape.columns * t] = (0..shape.inner).fold(Scalar::new(0), |a, k| {
                    a + x[k + shape.inner * t] * w[k + shape.inner * j]
                });
            }
        }
        let (xr, xd) = b.commit(&x, &mut b.context()).unwrap();
        let (wr, wd) = b.commit(&w, &mut b.context()).unwrap();
        let (yr, yd) = b.commit(&y, &mut b.context()).unwrap();
        let s = Statement {
            shape,
            input: xr,
            weight: wr,
            output: yr,
        };
        let d = Data {
            input: xd,
            weight: wd,
            output: yd,
        };
        let p = prove(&TestBoundary, &b, &s, &d, &x, &w).unwrap();
        verify(&TestBoundary, &b, &s, &p).unwrap();
        let mut wrong = y.clone();
        wrong[0] += Scalar::new(1);
        let (wrong_root, wrong_data) = b.commit(&wrong, &mut b.context()).unwrap();
        let bad = Statement {
            shape,
            input: s.input.clone(),
            weight: s.weight.clone(),
            output: wrong_root,
        };
        let bad_data = Data {
            input: d.input.clone(),
            weight: d.weight.clone(),
            output: wrong_data,
        };
        assert!(prove(&TestBoundary, &b, &bad, &bad_data, &x, &w).is_err());
        assert!(verify(&TestBoundary, &b, &bad, &p).is_err());
    }
}
