//! Bind a public causal mask to a score tensor without a maximum reduction.
use crate::node::data_node::GraphBoundary;
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use zkie_core::protocols::{
    arithmetic::{affine, pointwise_product as product},
    range,
};
const B: i64 = super::SCORE_BOUND;
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    shifted: Commitment,
    product: Commitment,
    masked: Commitment,
    shift: affine::Proof,
    mul: product::Proof,
    unshift: affine::Proof,
}
impl Proof {
    pub fn masked_root(&self) -> &Commitment {
        &self.masked
    }
}
pub struct Witness {
    pub masked: ProverData,
}
fn signed(v: i64) -> Scalar {
    range::signed(v)
}
fn shift_statement(score: &Commitment, shifted: &Commitment) -> affine::Statement {
    affine::Statement {
        roots: vec![shifted.clone(), score.clone()],
        coefficients: vec![signed(1), signed(-1)],
        constant: signed(-B),
    }
}
fn unshift_statement(masked: &Commitment, product: &Commitment) -> affine::Statement {
    affine::Statement {
        roots: vec![masked.clone(), product.clone()],
        coefficients: vec![signed(1), signed(-1)],
        constant: signed(B),
    }
}
pub fn prove(
    tensor: &Backend,
    scores: &[i64],
    score_root: &Commitment,
    score_data: &ProverData,
    mask: &[i64],
) -> Result<(Commitment, Proof, Witness), &'static str> {
    prove_bounded(tensor, scores, score_root, score_data, mask, B)
}
/// The caller must separately prove this bound for C before composing claims.
pub(crate) fn prove_bounded(
    tensor: &Backend,
    scores: &[i64],
    score_root: &Commitment,
    score_data: &ProverData,
    mask: &[i64],
    upper: i64,
) -> Result<(Commitment, Proof, Witness), &'static str> {
    let n = 1usize
        .checked_shl(tensor.num_variables() as u32)
        .ok_or("mask shape")?;
    if scores.len() != n
        || mask.len() != n
        || scores.iter().any(|&x| !(-B..=upper).contains(&x))
        || mask.iter().any(|&x| x != 0 && x != 1)
    {
        return Err("mask input");
    }
    let shifted: Vec<_> = scores.iter().map(|&x| x + B).collect();
    let prod: Vec<_> = shifted.iter().zip(mask).map(|(&x, &m)| x * m).collect();
    let masked: Vec<_> = prod.iter().map(|&x| x - B).collect();
    let vs: Vec<_> = shifted.iter().copied().map(signed).collect();
    let ms: Vec<_> = mask.iter().copied().map(signed).collect();
    let ps: Vec<_> = prod.iter().copied().map(signed).collect();
    let ss: Vec<_> = masked.iter().copied().map(signed).collect();
    let (sr, sd) = tensor
        .commit(&vs, &mut tensor.context())
        .map_err(|_| "mask shifted")?;
    let (mr, md) = tensor
        .commit(&ms, &mut tensor.context())
        .map_err(|_| "mask commit")?;
    let (pr, pd) = tensor
        .commit(&ps, &mut tensor.context())
        .map_err(|_| "mask product")?;
    let (out, od) = tensor
        .commit(&ss, &mut tensor.context())
        .map_err(|_| "mask output")?;
    let shift = affine::prove(
        &GraphBoundary,
        affine::Version::Variables(tensor.num_variables()),
        tensor,
        &shift_statement(score_root, &sr),
        &[sd.clone(), score_data.clone()],
    )?;
    let roots = product::Roots {
        left: sr.clone(),
        right: mr.clone(),
        output: pr.clone(),
    };
    let data = product::Data {
        left: sd,
        right: md,
        output: pd.clone(),
    };
    let mul = product::prove(
        &GraphBoundary,
        product::Version::Variables(tensor.num_variables()),
        tensor,
        &roots,
        &data,
        &vs,
        &ms,
    )?;
    let unshift = affine::prove(
        &GraphBoundary,
        affine::Version::Variables(tensor.num_variables()),
        tensor,
        &unshift_statement(&out, &pr),
        &[od.clone(), pd],
    )?;
    Ok((
        mr,
        Proof {
            shifted: sr,
            product: pr,
            masked: out,
            shift,
            mul,
            unshift,
        },
        Witness { masked: od },
    ))
}
pub fn verify(
    tensor: &Backend,
    score: &Commitment,
    mask: &Commitment,
    p: &Proof,
) -> Result<(), &'static str> {
    affine::verify(
        &GraphBoundary,
        affine::Version::Variables(tensor.num_variables()),
        tensor,
        &shift_statement(score, &p.shifted),
        &p.shift,
    )?;
    product::verify(
        &GraphBoundary,
        product::Version::Variables(tensor.num_variables()),
        tensor,
        &product::Roots {
            left: p.shifted.clone(),
            right: mask.clone(),
            output: p.product.clone(),
        },
        &p.mul,
    )?;
    affine::verify(
        &GraphBoundary,
        affine::Version::Variables(tensor.num_variables()),
        tensor,
        &unshift_statement(&p.masked, &p.product),
        &p.unshift,
    )
}

/// Virtual masked score: (score + B) * public mask - B.
/// Returns a pending score claim which the caller must route to its producer.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct VirtualProof {
    product: Option<product::PublicRightProof>,
}
pub fn prove_virtual(
    tensor: &Backend,
    scores: &[i64],
    rule: crate::node::data_node::public_tensor::CausalMask,
    masked: &zkie_core::protocols::multipoint::Evaluation,
    binding: &[u8],
) -> Result<(VirtualProof, zkie_core::protocols::multipoint::Evaluation), &'static str> {
    let _scope = zkie_core::metrics::Scope::new("causal-mask");
    if scores.len() != (1usize << tensor.num_variables())
        || scores.iter().any(|&x| !(-B..=B).contains(&x))
    {
        return Err("virtual mask score shape or range");
    }
    let shifted: Vec<_> = scores.iter().map(|&x| signed(x + B)).collect();
    let target = zkie_core::protocols::multipoint::Evaluation {
        point: masked.point.clone(),
        value: masked.value + signed(B),
    };
    let (product, mut score) =
        product::prove_public_right(tensor, &shifted, |i| rule.value_at(i), &target, binding)?;
    score.value -= signed(B);
    Ok((
        VirtualProof {
            product: Some(product),
        },
        score,
    ))
}
pub fn verify_virtual(
    tensor: &Backend,
    rule: crate::node::data_node::public_tensor::CausalMask,
    masked: &zkie_core::protocols::multipoint::Evaluation,
    binding: &[u8],
    proof: &VirtualProof,
) -> Result<zkie_core::protocols::multipoint::Evaluation, &'static str> {
    let _scope = zkie_core::metrics::Scope::new("causal-mask");
    let target = zkie_core::protocols::multipoint::Evaluation {
        point: masked.point.clone(),
        value: masked.value + signed(B),
    };
    let mut score = product::verify_public_right(
        tensor,
        |i| rule.value_at(i),
        &target,
        binding,
        proof.product.as_ref().ok_or("missing mask reduction")?,
    )?;
    score.value -= signed(B);
    Ok(score)
}
#[cfg(feature = "research-test-hooks")]
impl VirtualProof {
    pub fn research_wrong_mask(&mut self) {
        if let Some(p) = self.product.as_mut() {
            p.research_wrong_left();
        }
    }
}

#[cfg(test)]
mod virtual_tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    fn eval(v: &[Scalar], p: &[Scalar]) -> Scalar {
        v.iter().enumerate().fold(Scalar::new(0), |a, (i, x)| {
            let w = p.iter().enumerate().fold(Scalar::new(1), |w, (j, r)| {
                w * if (i >> j) & 1 == 0 {
                    Scalar::new(1) - *r
                } else {
                    *r
                }
            });
            a + *x * w
        })
    }
    #[test]
    fn causal_mask_reduces_claim_to_score() {
        let backend = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let rule = crate::node::data_node::public_tensor::CausalMask::new(3, 8, 6).unwrap();
        let scores: Vec<i64> = (0..256).map(|i| i as i64 - 100).collect();
        let masked: Vec<_> = scores
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                if rule.value_at(i) == Scalar::new(1) {
                    signed(x)
                } else {
                    signed(-B)
                }
            })
            .collect();
        let point = vec![Scalar::new(3); 8];
        let claim = zkie_core::protocols::multipoint::Evaluation {
            value: eval(&masked, &point),
            point,
        };
        let (proof, score_claim) =
            prove_virtual(&backend, &scores, rule, &claim, b"mask-request").unwrap();
        assert_eq!(
            score_claim,
            verify_virtual(&backend, rule, &claim, b"mask-request", &proof).unwrap()
        );
        assert_eq!(
            score_claim.value,
            eval(
                &scores.iter().map(|&x| signed(x)).collect::<Vec<_>>(),
                &score_claim.point
            )
        );
        let wrong = crate::node::data_node::public_tensor::CausalMask::new(3, 8, 5).unwrap();
        assert!(verify_virtual(&backend, wrong, &claim, b"mask-request", &proof).is_err());
        let mut bad = claim;
        bad.value += Scalar::new(1);
        assert!(verify_virtual(&backend, rule, &bad, b"mask-request", &proof).is_err());
    }
    #[test]
    fn public_active_padding_binds_inactive_rows() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 5,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let active = crate::node::data_node::public_tensor::ActiveRows::new(3, 8, 6).unwrap();
        let values: Vec<i64> = (0..32)
            .map(|i| {
                if active.value_at(i) == Scalar::new(1) {
                    i as i64
                } else {
                    -B
                }
            })
            .collect();
        let table: Vec<_> = values.iter().map(|&v| signed(v)).collect();
        let (root, data) = b.commit(&table, &mut b.context()).unwrap();
        let proof = prove_active_padding(&b, &values, &root, &data, active, b"padding").unwrap();
        verify_active_padding(&b, &root, active, b"padding", &proof).unwrap();
        let wrong = crate::node::data_node::public_tensor::ActiveRows::new(3, 8, 5).unwrap();
        assert!(verify_active_padding(&b, &root, wrong, b"padding", &proof).is_err());
        let mut bad = values;
        bad[6] += 1;
        assert!(prove_active_padding(&b, &bad, &root, &data, active, b"padding").is_err());
    }
}

/// Enforce C=-B on inactive public rows while retaining the C commitment.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct ActivePaddingProof {
    product: product::PublicRightProof,
    opening: zkie_core::pcs::whir::Opening,
}
fn active_claim(
    rows: &Backend,
    root: &Commitment,
    binding: &[u8],
) -> Result<zkie_core::protocols::multipoint::Evaluation, &'static str> {
    use zkie_core::Transcript;
    if binding.is_empty() {
        return Err("active padding binding");
    }
    let mut ctx = rows.context();
    ctx.append(b"zkie-public-active-padding-v1", binding);
    rows.bind_commitment(root, &mut ctx)
        .map_err(|_| "active padding root")?;
    let point = (0..rows.num_variables())
        .map(|_| ctx.challenge(b"active-padding-point"))
        .collect();
    Ok(zkie_core::protocols::multipoint::Evaluation {
        point,
        value: Scalar::new(0),
    })
}
pub fn prove_active_padding(
    rows: &Backend,
    values: &[i64],
    root: &Commitment,
    data: &ProverData,
    active: crate::node::data_node::public_tensor::ActiveRows,
    binding: &[u8],
) -> Result<ActivePaddingProof, &'static str> {
    let _scope = zkie_core::metrics::Scope::new("active-padding");
    if values.len() != (1usize << rows.num_variables())
        || values
            .iter()
            .enumerate()
            .any(|(i, &v)| active.value_at(i) == Scalar::new(0) && v != -B)
    {
        return Err("active padding values");
    }
    let shifted: Vec<_> = values.iter().map(|&v| signed(v) + signed(B)).collect();
    let claim = active_claim(rows, root, binding)?;
    let (product, terminal) = product::prove_public_right(
        rows,
        &shifted,
        |i| Scalar::new(1) - active.value_at(i),
        &claim,
        binding,
    )?;
    let map = zkie_core::protocols::tensor::axis_map::AxisMap::new(
        rows.num_variables(),
        (0..rows.num_variables()).collect(),
    )?;
    let (value, opening) = zkie_core::protocols::tensor::broadcast::prove_native(
        &GraphBoundary,
        rows,
        zkie_core::protocols::opening::OpeningRole::Dynamic,
        root,
        data,
        &map,
        &terminal.point,
        binding,
    )?;
    if value + signed(B) != terminal.value {
        return Err("active padding claim");
    }
    Ok(ActivePaddingProof { product, opening })
}
pub fn verify_active_padding(
    rows: &Backend,
    root: &Commitment,
    active: crate::node::data_node::public_tensor::ActiveRows,
    binding: &[u8],
    proof: &ActivePaddingProof,
) -> Result<(), &'static str> {
    let _scope = zkie_core::metrics::Scope::new("active-padding");
    let claim = active_claim(rows, root, binding)?;
    let terminal = product::verify_public_right(
        rows,
        |i| Scalar::new(1) - active.value_at(i),
        &claim,
        binding,
        &proof.product,
    )?;
    let map = zkie_core::protocols::tensor::axis_map::AxisMap::new(
        rows.num_variables(),
        (0..rows.num_variables()).collect(),
    )?;
    zkie_core::protocols::tensor::broadcast::verify_native(
        &GraphBoundary,
        rows,
        zkie_core::protocols::opening::OpeningRole::Dynamic,
        root,
        &map,
        &terminal.point,
        terminal.value - signed(B),
        binding,
        &proof.opening,
    )
}
