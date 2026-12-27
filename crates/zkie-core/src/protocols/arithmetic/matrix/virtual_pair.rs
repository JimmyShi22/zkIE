//! Matrix reduction with two virtual operands. Returned claims are obligations,
//! not authenticated values: the caller must route both to their producers.
use super::{basis, point, Shape};
use crate::pcs::whir::{
    Backend, Commitment, GoldilocksSumcheckField as F, Opening, ProverData, Scalar,
};
use crate::protocols::opening::{OpeningBoundary, OpeningRole};
use crate::protocols::sumcheck::product_sumcheck;
use crate::Transcript;

pub struct Statement {
    pub shape: Shape,
    pub binding: Vec<u8>,
    pub output: Commitment,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputClaim {
    pub point: Vec<Scalar>,
    pub value: Scalar,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    output_value: Scalar,
    output_opening: Opening,
    reduction: product_sumcheck::Proof<Scalar>,
    left: Scalar,
    right: Scalar,
}
fn context(b: &Backend, s: &Statement) -> Result<crate::pcs::whir::Context, &'static str> {
    s.shape.bits(b)?;
    if s.binding.is_empty() {
        return Err("virtual pair binding");
    }
    let mut c = b.context();
    c.append(b"zkie-matrix-virtual-pair-v1", b"");
    c.append(b"binding", &s.binding);
    for n in [s.shape.rows, s.shape.inner, s.shape.columns] {
        c.append(b"dimension", &(n as u64).to_le_bytes());
    }
    b.bind_commitment(&s.output, &mut c)
        .map_err(|_| "matrix output root")?;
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
pub fn prove(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    s: &Statement,
    output: ProverData,
    left: &[Scalar],
    right: &[Scalar],
) -> Result<(Proof, InputClaim, InputClaim), &'static str> {
    let (r, k, col, n) = s.shape.bits(b)?;
    if left.len() != s.shape.rows * s.shape.inner || right.len() != s.shape.columns * s.shape.inner
    {
        return Err("virtual pair shape");
    }
    let mut c = context(b, s)?;
    let (rt, rc) = challenges(&mut c, r, col);
    let (opening, value) = boundary
        .open(
            b,
            OpeningRole::Dynamic,
            &s.output,
            output,
            &point(&rc, &rt, n),
            &mut c,
        )
        .map_err(|_| "matrix output opening")?;
    let rows = basis(&rt);
    let cols = basis(&rc);
    let mut a = vec![Scalar::new(0); s.shape.inner];
    let mut d = a.clone();
    for (i, &f) in rows.iter().enumerate() {
        for x in 0..s.shape.inner {
            a[x] += left[x + s.shape.inner * i] * f;
        }
    }
    for (i, &f) in cols.iter().enumerate() {
        for x in 0..s.shape.inner {
            d[x] += right[x + s.shape.inner * i] * f;
        }
    }
    let (sum, reduction, end) =
        product_sumcheck::prove::<F, _>(&a, &d, &mut c).map_err(|_| "matrix reduction")?;
    if sum != value || end.claim.point.len() != k {
        return Err("matrix product");
    }
    let mut left_point = end.claim.point.clone();
    left_point.extend_from_slice(&rt);
    let mut right_point = end.claim.point;
    right_point.extend_from_slice(&rc);
    let l = InputClaim {
        point: left_point,
        value: end.left,
    };
    let r = InputClaim {
        point: right_point,
        value: end.right,
    };
    Ok((
        Proof {
            output_value: value,
            output_opening: opening,
            reduction,
            left: end.left,
            right: end.right,
        },
        l,
        r,
    ))
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    s: &Statement,
    p: &Proof,
) -> Result<(InputClaim, InputClaim), &'static str> {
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
    if p.left * p.right != end.product {
        return Err("matrix terminal");
    }
    let mut lp = end.point.clone();
    lp.extend_from_slice(&rt);
    let mut rp = end.point;
    rp.extend_from_slice(&rc);
    Ok((
        InputClaim {
            point: lp,
            value: p.left,
        },
        InputClaim {
            point: rp,
            value: p.right,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pcs::whir::{Context, Parameters};
    use crate::OpeningVerifier;
    struct Boundary;
    impl OpeningBoundary for Boundary {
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
            r: &Commitment,
            p: &Vec<Scalar>,
            v: &Scalar,
            o: &Opening,
            c: &mut Context,
        ) -> Result<(), &'static str> {
            b.verify_opening(r, p, v, o, c).map_err(|_| "verify")
        }
    }
    fn evaluate(x: &[Scalar], p: &[Scalar]) -> Scalar {
        x.iter()
            .zip(basis(p))
            .fold(Scalar::new(0), |a, (v, f)| a + *v * f)
    }
    #[test]
    fn routes_both_virtual_claims_and_rejects_wrong_statement() {
        let b = crate::test_support::backend(Parameters {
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
        let x: Vec<_> = (1..=8).map(Scalar::new).collect();
        let w: Vec<_> = (1..=32).map(Scalar::new).collect();
        let mut y = vec![Scalar::new(0); 256];
        for i in 0..shape.rows {
            for j in 0..shape.columns {
                y[j + shape.columns * i] = (0..shape.inner).fold(Scalar::new(0), |a, k| {
                    a + x[k + shape.inner * i] * w[k + shape.inner * j]
                });
            }
        }
        let (root, data) = b.commit(&y, &mut b.context()).unwrap();
        let s = Statement {
            shape,
            binding: b"model-instance".to_vec(),
            output: root,
        };
        let (p, l, r) = prove(&Boundary, &b, &s, data, &x, &w).unwrap();
        let (vl, vr) = verify(&Boundary, &b, &s, &p).unwrap();
        assert_eq!((l.clone(), r.clone()), (vl, vr));
        assert_eq!(l.value, evaluate(&x, &l.point));
        assert_eq!(r.value, evaluate(&w, &r.point));
        let bad = Statement {
            shape,
            binding: b"wrong-instance".to_vec(),
            output: s.output.clone(),
        };
        assert!(verify(&Boundary, &b, &bad, &p).is_err());
        let mut bad_y = y;
        bad_y[0] += Scalar::new(1);
        let (bad_root, bad_data) = b.commit(&bad_y, &mut b.context()).unwrap();
        let bad = Statement {
            shape,
            binding: s.binding.clone(),
            output: bad_root,
        };
        assert!(verify(&Boundary, &b, &bad, &p).is_err());
        assert!(prove(&Boundary, &b, &bad, bad_data, &x, &w).is_err());
    }
}
