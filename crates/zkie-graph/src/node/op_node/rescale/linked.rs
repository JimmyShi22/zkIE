//! Reusable signed-floor conversion linked to an authenticated quotient.
//! The caller must bind the quotient and close the returned numerator claim.
pub use super::relation::{
    prepare_virtual_quotient, prove_virtual_quotient_opening, verify_virtual_quotient_opening,
    verify_virtual_quotient_ranges, VirtualQuotientPrepared, VirtualQuotientProof,
};
use zkie_core::{
    pcs::whir::{Backend, Commitment, ProverData},
    protocols::{division::constant_floor, multipoint::Evaluation, range},
};

/// Extract one feature chunk in token-major order.
pub fn chunk_values(
    values: &[i64],
    tokens: usize,
    features: usize,
    chunk_width: usize,
    chunk: usize,
) -> Result<Vec<i64>, &'static str> {
    if chunk_width == 0
        || features == 0
        || features % chunk_width != 0
        || tokens.checked_mul(features) != Some(values.len())
        || chunk >= features / chunk_width
    {
        return Err("rescale chunk shape");
    }
    let start = chunk * chunk_width;
    Ok((0..tokens)
        .flat_map(|row| {
            values[row * features + start..row * features + start + chunk_width]
                .iter()
                .copied()
        })
        .collect())
}

/// Form the padded scalar table used to combine claims over feature chunks.
pub fn padded_scalar_table(
    values: &[i64],
    tokens: usize,
    features: usize,
) -> Vec<zkie_core::pcs::whir::Scalar> {
    let padded_features = features.next_power_of_two();
    let mut table = vec![zkie_core::pcs::whir::Scalar::new(0); tokens * padded_features];
    for row in 0..tokens {
        for col in 0..features {
            table[row * padded_features + col] = range::signed(values[row * features + col]);
        }
    }
    table
}

/// Extend a chunk-local MLE point to the padded full feature axis.
pub fn lift_chunk_claim(
    local: Evaluation,
    tokens: usize,
    features: usize,
    chunk_width: usize,
    chunk: usize,
) -> Result<
    crate::Claim<Vec<zkie_core::pcs::whir::Scalar>, zkie_core::pcs::whir::Scalar>,
    &'static str,
> {
    use zkie_core::pcs::whir::Scalar;
    if !tokens.is_power_of_two()
        || !chunk_width.is_power_of_two()
        || features == 0
        || features % chunk_width != 0
    {
        return Err("rescale claim shape");
    }
    let chunks = features / chunk_width;
    let feature_bits = chunk_width.trailing_zeros() as usize;
    let chunk_bits = chunks.next_power_of_two().trailing_zeros() as usize;
    let token_bits = tokens.trailing_zeros() as usize;
    if chunk >= chunks || local.point.len() != feature_bits + token_bits {
        return Err("rescale claim shape");
    }
    let mut point = local.point[..feature_bits].to_vec();
    point.extend((0..chunk_bits).map(|i| Scalar::new(((chunk >> i) & 1) as u64)));
    point.extend_from_slice(&local.point[feature_bits..]);
    Ok(crate::Claim {
        point,
        value: local.value,
    })
}

/// Bind a chunk to the caller-provided request and node scope.
pub fn chunk_binding(binding: &[u8], chunk: usize) -> Result<Vec<u8>, &'static str> {
    if binding.is_empty() {
        return Err("rescale binding");
    }
    let mut result = binding.to_vec();
    result.extend_from_slice(b"rescale-floor-linked-shared-range-v2");
    result.extend_from_slice(&(chunk as u64).to_le_bytes());
    Ok(result)
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct LinkedRescaleProof {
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
) -> Result<(LinkedRescaleProof, Evaluation), &'static str> {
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
    Ok((LinkedRescaleProof { roots, proof }, claim))
}

pub fn verify(
    backend: &Backend,
    config: constant_floor::Config,
    proof: &LinkedRescaleProof,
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
    fn chunk_mapping_preserves_point_evaluation_and_rejects_invalid_shapes() {
        use zkie_core::{pcs::whir::Scalar, protocols::tensor::public::evaluate};
        let values: Vec<i64> = (0..24).map(|i| i * 3 - 11).collect();
        let chunk = chunk_values(&values, 4, 6, 2, 2).unwrap();
        let point = vec![Scalar::new(7), Scalar::new(11), Scalar::new(13)];
        let value = evaluate(&point, |i| range::signed(chunk[i])).unwrap();
        let full = lift_chunk_claim(Evaluation { point, value }, 4, 6, 2, 2).unwrap();
        let actual = evaluate(&full.point, |i| {
            let row = i / 8;
            let feature = i % 8;
            if feature < 6 {
                range::signed(values[row * 6 + feature])
            } else {
                Scalar::new(0)
            }
        })
        .unwrap();
        assert_eq!(full.value, actual);
        assert!(chunk_values(&values, 4, 6, 2, 3).is_err());
        assert!(chunk_values(&values, 3, 6, 2, 0).is_err());
        assert!(lift_chunk_claim(
            Evaluation {
                point: vec![],
                value
            },
            4,
            6,
            2,
            0
        )
        .is_err());
        assert!(chunk_binding(b"", 0).is_err());
    }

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
