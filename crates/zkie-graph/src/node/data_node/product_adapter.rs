//! Graph opening adapter for the existing pointwise product protocol.
use crate::node::data_node::GraphBoundary;
pub use core::{Data, Proof, Roots};
use zkie_core::pcs::whir::{Backend, Scalar};
use zkie_core::protocols::arithmetic::pointwise_product::{self as core, Version};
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
pub fn prove(
    b: &Backend,
    r: &Roots,
    d: &Data,
    l: &[Scalar],
    rr: &[Scalar],
) -> Result<Proof, &'static str> {
    core::prove(&GraphBoundary, version(b)?, b, r, d, l, rr)
}
pub fn prove_static_right(
    b: &Backend,
    r: &Roots,
    d: &Data,
    l: &[Scalar],
    rr: &[Scalar],
) -> Result<Proof, &'static str> {
    core::prove_static_right(&GraphBoundary, version(b)?, b, r, d, l, rr)
}
pub fn verify(b: &Backend, r: &Roots, p: &Proof) -> Result<(), &'static str> {
    core::verify(&GraphBoundary, version(b)?, b, r, p)
}
pub fn verify_static_right(b: &Backend, r: &Roots, p: &Proof) -> Result<(), &'static str> {
    core::verify_static_right(&GraphBoundary, version(b)?, b, r, p)
}
#[cfg(test)]
mod tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    #[test]
    fn authenticates_pointwise_product() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let a: Vec<_> = (0..256).map(|x| Scalar::new(x as u64)).collect();
        let c: Vec<_> = (0..256).map(|x| Scalar::new((x % 3) as u64)).collect();
        let z: Vec<_> = a.iter().zip(&c).map(|(x, y)| *x * *y).collect();
        let (ar, ad) = b.commit(&a, &mut b.context()).unwrap();
        let (cr, cd) = b.commit(&c, &mut b.context()).unwrap();
        let (zr, zd) = b.commit(&z, &mut b.context()).unwrap();
        let roots = Roots {
            left: ar,
            right: cr,
            output: zr,
        };
        let data = Data {
            left: ad,
            right: cd,
            output: zd,
        };
        let mut p = prove(&b, &roots, &data, &a, &c).unwrap();
        assert!(verify(&b, &roots, &p).is_ok());
        p.research_shift_left_value(Scalar::new(1));
        assert!(verify(&b, &roots, &p).is_err());
    }
}
