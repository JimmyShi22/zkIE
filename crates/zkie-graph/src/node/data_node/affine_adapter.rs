//! Graph opening adapter for the existing affine protocol.
use crate::node::data_node::GraphBoundary;
pub use core::{Proof, Statement};
#[cfg(test)]
use zkie_core::pcs::whir::Scalar;
use zkie_core::pcs::whir::{Backend, ProverData};
use zkie_core::protocols::arithmetic::affine::{self as core, Version};
fn version(b: &Backend) -> Result<Version, &'static str> {
    match b.num_variables() {
        8 => Ok(Version::Rows256),
        9 => Ok(Version::Rows512),
        n if (1..=zkie_core::protocols::shape::MAX_VARIABLES).contains(&n) => {
            Ok(Version::Variables(n))
        }
        _ => Err("shape"),
    }
}
pub fn prove(b: &Backend, s: &Statement, d: &[ProverData]) -> Result<Proof, &'static str> {
    core::prove(&GraphBoundary, version(b)?, b, s, d)
}
pub fn verify(b: &Backend, s: &Statement, p: &Proof) -> Result<(), &'static str> {
    core::verify(&GraphBoundary, version(b)?, b, s, p)
}
#[cfg(test)]
mod tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    #[test]
    fn rounding_decomposition_affine_relation() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let k: Vec<_> = (0..256).map(|i| Scalar::new(i as u64)).collect();
        let r: Vec<_> = (0..256).map(|i| Scalar::new((i % 17) as u64)).collect();
        let z: Vec<_> = k
            .iter()
            .zip(&r)
            .map(|(k, r)| *k * Scalar::new(512) + *r)
            .collect();
        let mut roots = Vec::new();
        let mut data = Vec::new();
        for col in [&z, &k, &r] {
            let (x, d) = b.commit(col, &mut b.context()).unwrap();
            roots.push(x);
            data.push(d);
        }
        let s = Statement {
            roots,
            coefficients: vec![
                Scalar::new(1),
                Scalar::new(0) - Scalar::new(512),
                Scalar::new(0) - Scalar::new(1),
            ],
            constant: Scalar::new(0),
        };
        let mut p = prove(&b, &s, &data).unwrap();
        assert!(verify(&b, &s, &p).is_ok());
        p.research_shift_value(0, Scalar::new(1));
        assert!(verify(&b, &s, &p).is_err());
        let mut bad = Statement {
            roots: s.roots.clone(),
            coefficients: s.coefficients.clone(),
            constant: s.constant,
        };
        bad.coefficients[1] += Scalar::new(1);
        assert!(prove(&b, &bad, &data).is_err());
    }
}

#[cfg(test)]
mod tests512 {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    #[test]
    fn rounding_decomposition_affine_relation() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 9,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let k: Vec<_> = (0..512).map(|i| Scalar::new(i as u64)).collect();
        let r: Vec<_> = (0..512).map(|i| Scalar::new((i % 17) as u64)).collect();
        let z: Vec<_> = k
            .iter()
            .zip(&r)
            .map(|(k, r)| *k * Scalar::new(512) + *r)
            .collect();
        let mut roots = Vec::new();
        let mut data = Vec::new();
        for col in [&z, &k, &r] {
            let (x, d) = b.commit(col, &mut b.context()).unwrap();
            roots.push(x);
            data.push(d);
        }
        let s = Statement {
            roots,
            coefficients: vec![
                Scalar::new(1),
                Scalar::new(0) - Scalar::new(512),
                Scalar::new(0) - Scalar::new(1),
            ],
            constant: Scalar::new(0),
        };
        let mut p = prove(&b, &s, &data).unwrap();
        assert!(verify(&b, &s, &p).is_ok());
        p.research_shift_value(0, Scalar::new(1));
        assert!(verify(&b, &s, &p).is_err());
        let mut bad = Statement {
            roots: s.roots.clone(),
            coefficients: s.coefficients.clone(),
            constant: s.constant,
        };
        bad.coefficients[1] += Scalar::new(1);
        assert!(prove(&b, &bad, &data).is_err());
    }
}
