//! Graph binding adapter for the reusable configurable rescale relation.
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

pub use core::virtual_output::{
    Prepared as VirtualQuotientPrepared, Proof as VirtualQuotientProof,
};
type C = crate::Claim<Vec<zkie_core::pcs::whir::Scalar>, zkie_core::pcs::whir::Scalar>;
pub fn virtual_quotient_binding(
    base: &[u8],
    cfg: Config,
    p: &core::virtual_output::PreparedProof,
) -> Result<Vec<u8>, &'static str> {
    core::virtual_output::binding(base, cfg, p)
}
pub fn prepare_virtual_quotient(
    b: &Backend,
    c: Config,
    w: &Witness,
    base: &[u8],
) -> Result<
    (
        VirtualQuotientPrepared,
        zkie_core::protocols::multipoint::Evaluation,
    ),
    &'static str,
> {
    core::virtual_output::prepare(&GraphBoundary, b, w, c, base)
}
pub fn verify_virtual_quotient_ranges(
    b: &Backend,
    c: Config,
    p: &VirtualQuotientProof,
    base: &[u8],
) -> Result<zkie_core::protocols::multipoint::Evaluation, &'static str> {
    core::virtual_output::verify_prepared(&GraphBoundary, b, c, &p.prepared, base)
}
pub fn prove_virtual_quotient_opening(
    b: &Backend,
    c: Config,
    p: VirtualQuotientPrepared,
    q: &C,
    base: &[u8],
) -> Result<(VirtualQuotientProof, C), &'static str> {
    let (p, q) = core::virtual_output::prove(
        &GraphBoundary,
        b,
        c,
        p,
        &zkie_core::protocols::multipoint::Evaluation {
            point: q.point.clone(),
            value: q.value,
        },
        base,
    )?;
    Ok((
        p,
        C {
            point: q.point,
            value: q.value,
        },
    ))
}
pub fn verify_virtual_quotient_opening(
    b: &Backend,
    c: Config,
    p: &VirtualQuotientProof,
    q: &C,
    base: &[u8],
) -> Result<C, &'static str> {
    let q = core::virtual_output::verify(
        &GraphBoundary,
        b,
        c,
        p,
        &zkie_core::protocols::multipoint::Evaluation {
            point: q.point.clone(),
            value: q.value,
        },
        base,
    )?;
    Ok(C {
        point: q.point,
        value: q.value,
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
            offset: 0,
            shift: 5,
            numerator_min: -512,
            numerator_bits: 10,
            range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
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
        proof.value += Scalar::new(1);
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
        proof.value += Scalar::new(1);
        assert!(verify_virtual_quotient_opening(&b, cfg, &proof, &claim, b"ln2-q51-q12").is_err());
    }
}
