//! Tensor contraction `hqd,hsd->hqs`, with both operand claims deferred.
//! The result must be composed with producer proofs; it is not acceptance.
use crate::pcs::whir::{
    Backend, Commitment, Context, GoldilocksSumcheckField as F, Opening, ProverData, Scalar,
};
use crate::protocols::{
    opening::{OpeningBoundary, OpeningRole},
    sumcheck::mul_reduction,
};
use crate::Transcript;
use p3_field::Field;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub batches: usize,
    pub padded_batches: usize,
    pub rows: usize,
    pub inner: usize,
    pub columns: usize,
}
impl Shape {
    fn bits(&self, b: &Backend) -> Result<(usize, usize, usize, usize), &'static str> {
        if self.batches == 0
            || self.batches > self.padded_batches
            || !self.padded_batches.is_power_of_two()
            || !self.rows.is_power_of_two()
            || !self.inner.is_power_of_two()
            || !self.columns.is_power_of_two()
        {
            return Err("einsum shape");
        }
        let h = self.padded_batches.trailing_zeros() as usize;
        let r = self.rows.trailing_zeros() as usize;
        let k = self.inner.trailing_zeros() as usize;
        let c = self.columns.trailing_zeros() as usize;
        if r + c + h != b.num_variables()
            || k + h > crate::protocols::shape::MAX_VARIABLES
            || k + r + h > crate::protocols::shape::MAX_VARIABLES
            || k + c + h > crate::protocols::shape::MAX_VARIABLES
        {
            return Err("einsum backend shape");
        }
        Ok((h, r, k, c))
    }
}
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
    output: Scalar,
    opening: Opening,
    reduction: mul_reduction::Proof<Scalar>,
    left: Scalar,
    right: Scalar,
}
fn ctx(b: &Backend, s: &Statement) -> Result<Context, &'static str> {
    s.shape.bits(b)?;
    if s.binding.is_empty() {
        return Err("einsum binding");
    }
    let mut c = b.context();
    c.append(b"zkie-einsum-hqd-hsd-v1", &s.binding);
    for n in [
        s.shape.batches,
        s.shape.padded_batches,
        s.shape.rows,
        s.shape.inner,
        s.shape.columns,
    ] {
        c.append(b"dimension", &(n as u64).to_le_bytes());
    }
    b.bind_commitment(&s.output, &mut c)
        .map_err(|_| "einsum output root")?;
    Ok(c)
}
fn basis(point: &[Scalar]) -> Vec<Scalar> {
    crate::protocols::sumcheck::equality::basis::<F>(point, Scalar::new(1))
}
fn claims(
    ctx: &mut Context,
    h: usize,
    r: usize,
    c: usize,
) -> (Vec<Scalar>, Vec<Scalar>, Vec<Scalar>) {
    let cols = (0..c).map(|_| ctx.challenge(b"einsum-column")).collect();
    let rows = (0..r).map(|_| ctx.challenge(b"einsum-row")).collect();
    let heads = (0..h).map(|_| ctx.challenge(b"einsum-batch")).collect();
    (rows, cols, heads)
}
fn scale(k: usize) -> Scalar {
    let half = Scalar::new(2).inverse();
    (0..k).fold(Scalar::new(1), |a, _| a * half)
}
fn input_points(
    k: usize,
    terminal: &[Scalar],
    rows: &[Scalar],
    cols: &[Scalar],
) -> (Vec<Scalar>, Vec<Scalar>) {
    let mut l = terminal[..k].to_vec();
    l.extend_from_slice(rows);
    l.extend_from_slice(&terminal[k..]);
    let mut r = terminal[..k].to_vec();
    r.extend_from_slice(cols);
    r.extend_from_slice(&terminal[k..]);
    (l, r)
}
pub fn prove(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    s: &Statement,
    output: ProverData,
    left: &[Scalar],
    right: &[Scalar],
) -> Result<(Proof, InputClaim, InputClaim), &'static str> {
    let (h, r, k, c) = s.shape.bits(b)?;
    let sh = s.shape;
    if left.len() != sh.padded_batches * sh.rows * sh.inner
        || right.len() != sh.padded_batches * sh.columns * sh.inner
    {
        return Err("einsum input shape");
    }
    let mut transcript = ctx(b, s)?;
    let (row, col, head) = claims(&mut transcript, h, r, c);
    let mut out = col.clone();
    out.extend_from_slice(&row);
    out.extend_from_slice(&head);
    let (opening, value) = boundary
        .open(
            b,
            OpeningRole::Dynamic,
            &s.output,
            output,
            &out,
            &mut transcript,
        )
        .map_err(|_| "einsum opening")?;
    let rb = basis(&row);
    let cb = basis(&col);
    let mut a = vec![Scalar::new(0); sh.padded_batches * sh.inner];
    let mut d = a.clone();
    for batch in 0..sh.padded_batches {
        for x in 0..sh.inner {
            for (i, &w) in rb.iter().enumerate() {
                a[x + sh.inner * batch] += left[x + sh.inner * (i + sh.rows * batch)] * w;
            }
            for (i, &w) in cb.iter().enumerate() {
                d[x + sh.inner * batch] += right[x + sh.inner * (i + sh.columns * batch)] * w;
            }
        }
    }
    let mut weight = vec![Scalar::new(2).inverse(); k];
    weight.extend_from_slice(&head);
    let (sum, reduction, end) = mul_reduction::prove::<F, _>(&a, &d, &weight, &mut transcript)
        .map_err(|_| "einsum reduction")?;
    if sum != value * scale(k) {
        return Err("einsum output relation");
    }
    let (lp, rp) = input_points(k, &end.claim.point, &row, &col);
    let l = InputClaim {
        point: lp,
        value: end.left,
    };
    let r = InputClaim {
        point: rp,
        value: end.right,
    };
    Ok((
        Proof {
            output: value,
            opening,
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
    let (h, r, k, c) = s.shape.bits(b)?;
    let mut transcript = ctx(b, s)?;
    let (row, col, head) = claims(&mut transcript, h, r, c);
    let mut out = col.clone();
    out.extend_from_slice(&row);
    out.extend_from_slice(&head);
    boundary
        .verify(
            b,
            OpeningRole::Dynamic,
            &s.output,
            &out,
            &p.output,
            &p.opening,
            &mut transcript,
        )
        .map_err(|_| "einsum opening")?;
    let mut weight = vec![Scalar::new(2).inverse(); k];
    weight.extend_from_slice(&head);
    let end = mul_reduction::verify::<F, _>(
        &weight,
        &(p.output * scale(k)),
        &p.reduction,
        &mut transcript,
    )
    .map_err(|_| "einsum reduction")?;
    if end.claim != end.weight * p.left * p.right {
        return Err("einsum terminal");
    }
    let (lp, rp) = input_points(k, &end.point, &row, &col);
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
    use crate::pcs::whir::Parameters;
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
    fn eval(v: &[Scalar], p: &[Scalar]) -> Scalar {
        v.iter()
            .zip(basis(p))
            .fold(Scalar::new(0), |a, (x, b)| a + *x * b)
    }
    #[test]
    fn padded_batch_returns_two_tensor_claims() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 6,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let shape = Shape {
            batches: 3,
            padded_batches: 4,
            rows: 4,
            inner: 4,
            columns: 4,
        };
        let mut left = vec![Scalar::new(0); 64];
        let mut right = left.clone();
        let mut out = left.clone();
        for h in 0..3 {
            for i in 0..4 {
                for k in 0..4 {
                    left[k + 4 * (i + 4 * h)] = Scalar::new((1 + h * 7 + i * 3 + k) as u64);
                    right[k + 4 * (i + 4 * h)] = Scalar::new((1 + h * 5 + i + k * 2) as u64);
                }
            }
        }
        for h in 0..3 {
            for i in 0..4 {
                for j in 0..4 {
                    out[j + 4 * (i + 4 * h)] = (0..4).fold(Scalar::new(0), |s, k| {
                        s + left[k + 4 * (i + 4 * h)] * right[k + 4 * (j + 4 * h)]
                    });
                }
            }
        }
        let (root, data) = b.commit(&out, &mut b.context()).unwrap();
        let s = Statement {
            shape,
            binding: b"instance".to_vec(),
            output: root,
        };
        let (p, l, r) = prove(&Boundary, &b, &s, data, &left, &right).unwrap();
        let (vl, vr) = verify(&Boundary, &b, &s, &p).unwrap();
        assert_eq!((l.clone(), r.clone()), (vl, vr));
        assert_eq!(l.value, eval(&left, &l.point));
        assert_eq!(r.value, eval(&right, &r.point));
        let output_claim = InputClaim {
            point: vec![Scalar::new(3); 6],
            value: eval(&out, &vec![Scalar::new(3); 6]),
        };
        let (virtual_proof, vl, vr) =
            prove_virtual(&b, shape, b"virtual-instance", &output_claim, &left, &right).unwrap();
        assert_eq!(
            (vl.clone(), vr.clone()),
            verify_virtual(
                &b,
                shape,
                b"virtual-instance",
                &output_claim,
                &virtual_proof
            )
            .unwrap()
        );
        assert_eq!(vl.value, eval(&left, &vl.point));
        assert_eq!(vr.value, eval(&right, &vr.point));
        let mut wrong = output_claim.clone();
        wrong.value += Scalar::new(1);
        assert!(verify_virtual(&b, shape, b"virtual-instance", &wrong, &virtual_proof).is_err());
        assert!(
            verify_virtual(&b, shape, b"wrong-instance", &output_claim, &virtual_proof).is_err()
        );

        let bad = Statement {
            shape,
            binding: b"different".to_vec(),
            output: s.output.clone(),
        };
        assert!(verify(&Boundary, &b, &bad, &p).is_err());
        let mut swapped = out;
        swapped.swap(0, 16);
        let (root, data) = b.commit(&swapped, &mut b.context()).unwrap();
        let bad = Statement {
            shape,
            binding: s.binding.clone(),
            output: root,
        };
        assert!(verify(&Boundary, &b, &bad, &p).is_err());
        assert!(prove(&Boundary, &b, &bad, data, &left, &right).is_err());
    }
}

/// A contraction proof whose output is a pending consumer evaluation.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct VirtualProof {
    reduction: mul_reduction::Proof<Scalar>,
    left: Scalar,
    right: Scalar,
}
fn virtual_context(
    b: &Backend,
    shape: Shape,
    binding: &[u8],
    output: &InputClaim,
) -> Result<(Context, usize, usize, usize, usize), &'static str> {
    use crate::protocols::sumcheck::sumcheck::Field;
    let (h, r, k, c) = shape.bits(b)?;
    if binding.is_empty() || output.point.len() != h + r + c {
        return Err("virtual einsum statement");
    }
    let mut ctx = b.context();
    ctx.append(b"zkie-einsum-virtual-output-v1", binding);
    for n in [
        shape.batches,
        shape.padded_batches,
        shape.rows,
        shape.inner,
        shape.columns,
    ] {
        ctx.append(b"dimension", &(n as u64).to_le_bytes());
    }
    for x in &output.point {
        ctx.append(b"output-point", &F::encode(x));
    }
    ctx.append(b"output-value", &F::encode(&output.value));
    Ok((ctx, h, r, k, c))
}
pub fn prove_virtual(
    b: &Backend,
    shape: Shape,
    binding: &[u8],
    output: &InputClaim,
    left: &[Scalar],
    right: &[Scalar],
) -> Result<(VirtualProof, InputClaim, InputClaim), &'static str> {
    let (mut transcript, h, r, k, c) = virtual_context(b, shape, binding, output)?;
    if left.len() != shape.padded_batches * shape.rows * shape.inner
        || right.len() != shape.padded_batches * shape.columns * shape.inner
    {
        return Err("einsum input shape");
    }
    let col = &output.point[..c];
    let row = &output.point[c..c + r];
    let head = &output.point[c + r..c + r + h];
    let rb = basis(row);
    let cb = basis(col);
    let mut a = vec![Scalar::new(0); shape.padded_batches * shape.inner];
    let mut d = a.clone();
    for batch in 0..shape.padded_batches {
        for x in 0..shape.inner {
            for (i, &w) in rb.iter().enumerate() {
                a[x + shape.inner * batch] += left[x + shape.inner * (i + shape.rows * batch)] * w;
            }
            for (i, &w) in cb.iter().enumerate() {
                d[x + shape.inner * batch] +=
                    right[x + shape.inner * (i + shape.columns * batch)] * w;
            }
        }
    }
    let mut weight = vec![Scalar::new(2).inverse(); k];
    weight.extend_from_slice(head);
    let (sum, reduction, end) = mul_reduction::prove::<F, _>(&a, &d, &weight, &mut transcript)
        .map_err(|_| "einsum reduction")?;
    if sum != output.value * scale(k) {
        return Err("einsum output relation");
    }
    let (lp, rp) = input_points(k, &end.claim.point, row, col);
    Ok((
        VirtualProof {
            reduction,
            left: end.left,
            right: end.right,
        },
        InputClaim {
            point: lp,
            value: end.left,
        },
        InputClaim {
            point: rp,
            value: end.right,
        },
    ))
}
pub fn verify_virtual(
    b: &Backend,
    shape: Shape,
    binding: &[u8],
    output: &InputClaim,
    p: &VirtualProof,
) -> Result<(InputClaim, InputClaim), &'static str> {
    let (mut transcript, h, r, k, c) = virtual_context(b, shape, binding, output)?;
    let col = &output.point[..c];
    let row = &output.point[c..c + r];
    let head = &output.point[c + r..c + r + h];
    let mut weight = vec![Scalar::new(2).inverse(); k];
    weight.extend_from_slice(head);
    let end = mul_reduction::verify::<F, _>(
        &weight,
        &(output.value * scale(k)),
        &p.reduction,
        &mut transcript,
    )
    .map_err(|_| "einsum reduction")?;
    if end.claim != end.weight * p.left * p.right {
        return Err("einsum terminal");
    }
    let (lp, rp) = input_points(k, &end.point, row, col);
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
#[cfg(feature = "research-test-hooks")]
impl VirtualProof {
    pub fn research_wrong_left(&mut self) {
        self.left += Scalar::new(1);
    }
}
