//! Graph DataNode boundary for the reusable constant-floor relation.
use crate::node::data_node::GraphBoundary;
pub use core::{Config, Data, Proof, Roots, Witness};
use zkie_core::pcs::whir::Backend;
use zkie_core::protocols::division::constant_floor as core;

pub fn prove(
    b: &Backend,
    config: Config,
    roots: &Roots,
    data: &Data,
    witness: &Witness,
) -> Result<Proof, &'static str> {
    core::prove(&GraphBoundary, b, config, roots, data, witness)
}
pub fn verify(
    b: &Backend,
    config: Config,
    roots: &Roots,
    proof: &Proof,
) -> Result<(), &'static str> {
    core::verify(&GraphBoundary, b, config, roots, proof)
}

pub fn prove_virtual(
    b: &Backend,
    config: Config,
    roots: &core::VirtualRoots,
    data: &core::VirtualData,
    witness: &Witness,
    binding: &[u8],
) -> Result<
    (
        core::VirtualProof,
        zkie_core::protocols::multipoint::Evaluation,
    ),
    &'static str,
> {
    core::prove_virtual(&GraphBoundary, b, config, roots, data, witness, binding)
}
pub fn verify_virtual(
    b: &Backend,
    config: Config,
    roots: &core::VirtualRoots,
    proof: &core::VirtualProof,
    binding: &[u8],
) -> Result<zkie_core::protocols::multipoint::Evaluation, &'static str> {
    core::verify_virtual(&GraphBoundary, b, config, roots, proof, binding)
}

/// A floor relation whose numerator and quotient are both virtual. The caller
/// must merge the returned quotient range claim with every quotient consumer,
/// then route the returned numerator claim to the numerator's producer.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct VirtualQuotientProof {
    pub remainder: zkie_core::pcs::whir::Commitment,
    pub quotient_range: zkie_core::protocols::range::VirtualProof,
    pub remainder_range: zkie_core::protocols::range::Proof,
    pub remainder_value: zkie_core::pcs::whir::Scalar,
    pub remainder_opening: zkie_core::pcs::whir::Opening,
}
pub struct VirtualQuotientPrepared {
    pub remainder: zkie_core::pcs::whir::Commitment,
    pub remainder_data: zkie_core::pcs::whir::ProverData,
    pub quotient_range: zkie_core::protocols::range::VirtualProof,
    pub remainder_range: zkie_core::protocols::range::Proof,
}
pub fn virtual_quotient_binding(
    binding: &[u8],
    root: &zkie_core::pcs::whir::Commitment,
) -> Result<Vec<u8>, &'static str> {
    if binding.is_empty() {
        return Err("floor binding");
    }
    let mut result = binding.to_vec();
    result.extend_from_slice(b"zkie-floor-virtual-quotient-v1");
    result.extend(bincode::serialize(root).map_err(|_| "floor root encoding")?);
    Ok(result)
}
pub fn prepare_virtual_quotient(
    b: &Backend,
    cfg: Config,
    witness: &Witness,
    binding: &[u8],
) -> Result<
    (
        VirtualQuotientPrepared,
        zkie_core::protocols::multipoint::Evaluation,
    ),
    &'static str,
> {
    use zkie_core::protocols::range;
    cfg.validate()?;
    if !cfg.numerator_range_implied()?
        || witness.quotient.len() != (1usize << b.num_variables())
        || witness.remainder.len() != witness.quotient.len()
    {
        return Err("virtual quotient floor shape");
    }
    let table: Vec<_> = witness
        .remainder
        .iter()
        .copied()
        .map(range::signed)
        .collect();
    let (remainder, remainder_data) = b
        .commit(&table, &mut b.context())
        .map_err(|_| "floor remainder commit")?;
    let scope = virtual_quotient_binding(binding, &remainder)?;
    let (quotient_range, claim) = range::prove_virtual_bound(
        &GraphBoundary,
        b,
        &witness.quotient,
        cfg.quotient_min,
        cfg.quotient_bits,
        &scope,
    )?;
    let remainder_range = range::prove_bound(
        &GraphBoundary,
        b,
        &remainder,
        remainder_data.clone(),
        &witness.remainder,
        0,
        cfg.shift,
        &scope,
    )?;
    Ok((
        VirtualQuotientPrepared {
            remainder,
            remainder_data,
            quotient_range,
            remainder_range,
        },
        claim,
    ))
}
pub fn verify_virtual_quotient_ranges(
    b: &Backend,
    cfg: Config,
    proof: &VirtualQuotientProof,
    binding: &[u8],
) -> Result<zkie_core::protocols::multipoint::Evaluation, &'static str> {
    use zkie_core::protocols::range;
    cfg.validate()?;
    if !cfg.numerator_range_implied()? {
        return Err("floor bound");
    }
    let scope = virtual_quotient_binding(binding, &proof.remainder)?;
    let claim = range::verify_virtual_bound(
        &GraphBoundary,
        b,
        cfg.quotient_min,
        cfg.quotient_bits,
        &proof.quotient_range,
        &scope,
    )?;
    range::verify_bound(
        &GraphBoundary,
        b,
        &proof.remainder,
        0,
        cfg.shift,
        &proof.remainder_range,
        &scope,
    )?;
    Ok(claim)
}
pub fn prove_virtual_quotient_opening(
    b: &Backend,
    cfg: Config,
    prepared: VirtualQuotientPrepared,
    claim: &crate::Claim<Vec<zkie_core::pcs::whir::Scalar>, zkie_core::pcs::whir::Scalar>,
    binding: &[u8],
) -> Result<
    (
        VirtualQuotientProof,
        crate::Claim<Vec<zkie_core::pcs::whir::Scalar>, zkie_core::pcs::whir::Scalar>,
    ),
    &'static str,
> {
    use zkie_core::pcs::whir::Scalar;
    use zkie_core::protocols::{
        opening::OpeningRole,
        tensor::{axis_map::AxisMap, broadcast},
    };
    let scope = virtual_quotient_binding(binding, &prepared.remainder)?;
    let map = AxisMap::new(b.num_variables(), (0..b.num_variables()).collect())?;
    let (value, opening) = broadcast::prove_native(
        &GraphBoundary,
        b,
        OpeningRole::Dynamic,
        &prepared.remainder,
        &prepared.remainder_data,
        &map,
        &claim.point,
        &scope,
    )?;
    let source = crate::Claim {
        point: claim.point.clone(),
        value: claim.value * Scalar::new(1u64 << cfg.shift) + value,
    };
    Ok((
        VirtualQuotientProof {
            remainder: prepared.remainder,
            quotient_range: prepared.quotient_range,
            remainder_range: prepared.remainder_range,
            remainder_value: value,
            remainder_opening: opening,
        },
        source,
    ))
}
pub fn verify_virtual_quotient_opening(
    b: &Backend,
    cfg: Config,
    proof: &VirtualQuotientProof,
    claim: &crate::Claim<Vec<zkie_core::pcs::whir::Scalar>, zkie_core::pcs::whir::Scalar>,
    binding: &[u8],
) -> Result<
    crate::Claim<Vec<zkie_core::pcs::whir::Scalar>, zkie_core::pcs::whir::Scalar>,
    &'static str,
> {
    use zkie_core::pcs::whir::Scalar;
    use zkie_core::protocols::{
        opening::OpeningRole,
        tensor::{axis_map::AxisMap, broadcast},
    };
    let scope = virtual_quotient_binding(binding, &proof.remainder)?;
    let map = AxisMap::new(b.num_variables(), (0..b.num_variables()).collect())?;
    broadcast::verify_native(
        &GraphBoundary,
        b,
        OpeningRole::Dynamic,
        &proof.remainder,
        &map,
        &claim.point,
        proof.remainder_value,
        &scope,
        &proof.remainder_opening,
    )?;
    Ok(crate::Claim {
        point: claim.point.clone(),
        value: claim.value * Scalar::new(1u64 << cfg.shift) + proof.remainder_value,
    })
}

#[cfg(test)]
mod virtual_quotient_tests {
    use super::*;
    use zkie_core::pcs::whir::{Parameters, Scalar};
    use zkie_core::protocols::range::signed;

    fn eval(values: &[i64], point: &[Scalar]) -> Scalar {
        let mut t: Vec<_> = values.iter().copied().map(signed).collect();
        for r in point {
            for i in 0..t.len() / 2 {
                t[i] = t[2 * i] + *r * (t[2 * i + 1] - t[2 * i]);
            }
            t.truncate(t.len() / 2);
        }
        t[0]
    }

    #[test]
    fn virtual_quotient_reduces_negative_floor_and_rejects_wrong_remainder() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let cfg = Config {
            shift: 5,
            numerator_min: -512,
            numerator_bits: 10,
            quotient_min: -16,
            quotient_bits: 5,
        };
        let values: Vec<_> = (0..256).map(|i| (i as i64 * 37 % 1000) - 500).collect();
        let w = core::compute(&values, cfg).unwrap();
        assert_eq!((-1i64).div_euclid(32), -1);
        assert_eq!((-1i64).rem_euclid(32), 31);
        let (prepared, range_claim) = prepare_virtual_quotient(&b, cfg, &w, b"floor-test").unwrap();
        let claim = crate::Claim {
            point: range_claim.point,
            value: range_claim.value,
        };
        let (mut proof, source) =
            prove_virtual_quotient_opening(&b, cfg, prepared, &claim, b"floor-test").unwrap();
        let range = verify_virtual_quotient_ranges(&b, cfg, &proof, b"floor-test").unwrap();
        assert_eq!(range.point, claim.point);
        assert_eq!(range.value, claim.value);
        let checked =
            verify_virtual_quotient_opening(&b, cfg, &proof, &claim, b"floor-test").unwrap();
        assert_eq!(checked.value, source.value);
        assert_eq!(checked.value, eval(&values, &checked.point));
        assert!(verify_virtual_quotient_ranges(&b, cfg, &proof, b"other").is_err());
        proof.remainder_value += Scalar::new(1);
        assert!(verify_virtual_quotient_opening(&b, cfg, &proof, &claim, b"floor-test").is_err());
    }
    #[test]
    fn virtual_quotient_q51_to_q12_routes_claim_and_checks_remainder() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let super::super::super::rescale::Conversion::FloorDown(cfg) =
            super::super::super::rescale::Conversion::checked_floor_down(51, 12, -(1 << 18), 19)
                .unwrap()
        else {
            panic!("configuration");
        };
        let d = 1i64 << cfg.shift;
        let mut values = vec![0i64; 256];
        values[..7].copy_from_slice(&[-d - 1, -d, -1, 0, 1, d - 1, d]);
        let witness = core::compute(&values, cfg).unwrap();
        let (prepared, range_claim) =
            prepare_virtual_quotient(&b, cfg, &witness, b"ln2-q51-q12").unwrap();
        let claim = crate::Claim {
            point: range_claim.point,
            value: range_claim.value,
        };
        let (mut proof, source) =
            prove_virtual_quotient_opening(&b, cfg, prepared, &claim, b"ln2-q51-q12").unwrap();
        let checked_range =
            verify_virtual_quotient_ranges(&b, cfg, &proof, b"ln2-q51-q12").unwrap();
        assert_eq!(checked_range.point, claim.point);
        assert_eq!(checked_range.value, claim.value);
        let checked =
            verify_virtual_quotient_opening(&b, cfg, &proof, &claim, b"ln2-q51-q12").unwrap();
        assert_eq!(checked.value, source.value);
        assert_eq!(checked.value, eval(&values, &checked.point));
        assert!(verify_virtual_quotient_ranges(&b, cfg, &proof, b"different-request").is_err());
        proof.remainder_value += Scalar::new(1);
        assert!(verify_virtual_quotient_opening(&b, cfg, &proof, &claim, b"ln2-q51-q12").is_err());
    }
}
