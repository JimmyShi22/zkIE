//! Exact 256-element Goldilocks dot product, not a quantized model operator.
//! The verifier must independently select/authenticate both expected roots and
//! the claimed sum. Test parameters are not production security parameters.
use zkie_core::{product_sumcheck, Transcript};
use zkie_whir::{Backend, Commitment, GoldilocksSumcheckField, Opening, Scalar};

const VARIABLES: usize = 8;
const LENGTH: usize = 1 << VARIABLES;

pub struct Proof {
    reduction: product_sumcheck::Proof<Scalar>,
    values: [Scalar; 2],
    openings: [Opening; 2],
}

/// Commit in left/right order and prove the exact field dot product.
/// Returned commitments are not automatically trusted by a verifier.
pub fn prove(backend: &Backend, left: &[Scalar], right: &[Scalar])
    -> Result<([Commitment; 2], Scalar, Proof), &'static str>
{
    if left.len() != LENGTH || right.len() != LENGTH { return Err("invalid shape"); }
    let mut context = backend.context();
    let (left_root, left_data) = backend.commit(left, &mut context).map_err(|_| "left commitment")?;
    let (right_root, right_data) = backend.commit(right, &mut context).map_err(|_| "right commitment")?;
    context.append(b"zkie-dot-product-v1", b"");
    let (sum, reduction, terminal) = product_sumcheck::prove::<GoldilocksSumcheckField, _>(left, right, &mut context)
        .map_err(|_| "sumcheck")?;
    let (left_opening, left_value) = backend.open(left_data, &terminal.claim.point, &mut context).map_err(|_| "left opening")?;
    let (right_opening, right_value) = backend.open(right_data, &terminal.claim.point, &mut context).map_err(|_| "right opening")?;
    if [left_value, right_value] != [terminal.left, terminal.right] { return Err("terminal mismatch"); }
    Ok(([left_root, right_root], sum, Proof { reduction, values: [left_value, right_value], openings: [left_opening, right_opening] }))
}

/// Verify the claimed sum against two verifier-selected roots, in order.
pub fn verify(backend: &Backend, expected_roots: [&Commitment; 2], expected_sum: Scalar, proof: &Proof)
    -> Result<(), &'static str>
{
    let mut context = backend.context();
    for root in expected_roots { backend.bind_commitment(root, &mut context).map_err(|_| "commitment binding")?; }
    context.append(b"zkie-dot-product-v1", b"");
    zkie_graph::verify_product_sumcheck_terminals::<GoldilocksSumcheckField, _>(
        backend, expected_roots, &expected_sum, VARIABLES, &proof.reduction,
        [&proof.values[0], &proof.values[1]], [&proof.openings[0], &proof.openings[1]], &mut context,
    ).map_err(|_| "dot-product verification")
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkie_whir::Parameters;

    #[test]
    fn independent_statement_and_authenticated_terminals() {
        let backend = Backend::new(Parameters { version: 1, num_variables: VARIABLES, security_bits: 32, pow_bits: 10 }).unwrap();
        let left: Vec<_> = (0..LENGTH).map(|i| Scalar::new((3 * i + 7) as u64)).collect();
        let right: Vec<_> = (0..LENGTH).map(|i| Scalar::new((i * i + 2) as u64)).collect();
        let expected = left.iter().zip(&right).fold(Scalar::new(0), |s, (x, y)| s + *x * *y);
        // In this fixture the verifier derives its roots independently, before
        // receiving the proof; the verification API never receives witnesses.
        let mut verifier_setup = backend.context();
        let (left_root, _) = backend.commit(&left, &mut verifier_setup).unwrap();
        let (right_root, _) = backend.commit(&right, &mut verifier_setup).unwrap();
        let (_, sum, mut proof) = prove(&backend, &left, &right).unwrap();
        assert_eq!(sum, expected);
        let roots = [&left_root, &right_root];
        assert!(verify(&backend, roots, expected, &proof).is_ok());
        assert!(verify(&backend, roots, expected + Scalar::new(1), &proof).is_err());
        assert!(verify(&backend, [&right_root, &left_root], expected, &proof).is_err());
        let mut different = right.clone(); different[0] += Scalar::new(1);
        let (different_root, _) = backend.commit(&different, &mut backend.context()).unwrap();
        assert!(verify(&backend, [&left_root, &different_root], expected, &proof).is_err());
        proof.values[0] += Scalar::new(1);
        assert!(verify(&backend, roots, expected, &proof).is_err());
        proof.values[0] -= Scalar::new(1);
        proof.reduction.rounds[2].two += Scalar::new(1);
        assert!(verify(&backend, roots, expected, &proof).is_err());
        assert!(prove(&backend, &left[..LENGTH - 1], &right).is_err());
    }
}
