//! Reusable signed-floor conversion linked to an authenticated quotient.
//! The caller must bind the quotient and close the returned numerator claim.
use zkie_core::{
    pcs::whir::{Backend, Commitment, ProverData},
    protocols::{division::constant_floor, multipoint::Evaluation, range},
};

#[derive(serde::Serialize, serde::Deserialize)]
pub struct LinkedFloorProof {
    pub roots: constant_floor::VirtualRoots,
    pub proof: constant_floor::VirtualSharedRangeProof,
}

pub fn compute(
    numerator: &[i64],
    config: constant_floor::Config,
) -> Result<constant_floor::Witness, &'static str> {
    constant_floor::compute(numerator, config)
}

pub fn prove(
    backend: &Backend,
    config: constant_floor::Config,
    witness: &constant_floor::Witness,
    quotient: Commitment,
    quotient_data: ProverData,
    binding: &[u8],
) -> Result<(LinkedFloorProof, Evaluation), &'static str> {
    let remainder: Vec<_> = witness
        .remainder
        .iter()
        .copied()
        .map(range::signed)
        .collect();
    let (remainder_root, remainder_data) = backend
        .commit(&remainder, &mut backend.context())
        .map_err(|_| "rescale remainder commit")?;
    let roots = constant_floor::VirtualRoots {
        quotient,
        remainder: remainder_root,
    };
    let data = constant_floor::VirtualData {
        quotient: quotient_data,
        remainder: remainder_data,
    };
    let (proof, claim) = constant_floor::prove_virtual_shared_range(
        &crate::node::data_node::GraphBoundary,
        backend,
        config,
        &roots,
        &data,
        witness,
        binding,
    )?;
    Ok((LinkedFloorProof { roots, proof }, claim))
}

pub fn verify(
    backend: &Backend,
    config: constant_floor::Config,
    proof: &LinkedFloorProof,
    quotient_range: &range::Proof,
    binding: &[u8],
) -> Result<Evaluation, &'static str> {
    constant_floor::verify_virtual_shared_range(
        &crate::node::data_node::GraphBoundary,
        backend,
        config,
        &proof.roots,
        quotient_range,
        &proof.proof,
        binding,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::op_node::rescale::Conversion;
    use zkie_core::pcs::whir::Parameters;

    #[test]
    fn linked_floor_preserves_negative_floor_and_rejects_changed_binding() {
        let backend = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let Conversion::FloorDown(config) = Conversion::checked_floor_down(12, 8, -16, 5).unwrap()
        else {
            panic!("floor configuration");
        };
        let numerator: Vec<_> = (0..256).map(|x| i64::from(x) - 128).collect();
        let witness = compute(&numerator, config).unwrap();
        assert_eq!(witness.quotient[127], -1);
        assert_eq!(witness.remainder[127], 15);
        let q: Vec<_> = witness
            .quotient
            .iter()
            .copied()
            .map(range::signed)
            .collect();
        let (root, data) = backend.commit(&q, &mut backend.context()).unwrap();
        let qrange = range::prove(
            &crate::node::data_node::GraphBoundary,
            &backend,
            &root,
            data.clone(),
            &witness.quotient,
            config.quotient_min,
            config.quotient_bits,
        )
        .unwrap();
        let (mut proof, source) =
            prove(&backend, config, &witness, root, data, b"linked-floor-test").unwrap();
        let verified = verify(&backend, config, &proof, &qrange, b"linked-floor-test").unwrap();
        assert_eq!(verified.point, source.point);
        assert_eq!(verified.value, source.value);
        assert!(verify(&backend, config, &proof, &qrange, b"wrong-request").is_err());
        let other: Vec<_> = witness
            .quotient
            .iter()
            .map(|v| range::signed(v + 1))
            .collect();
        let (other_root, _) = backend.commit(&other, &mut backend.context()).unwrap();
        proof.roots.quotient = other_root;
        assert!(verify(&backend, config, &proof, &qrange, b"linked-floor-test").is_err());
    }
}
