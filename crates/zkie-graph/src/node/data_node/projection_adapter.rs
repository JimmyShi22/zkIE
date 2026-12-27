//! Graph opening adapter for the committed 512-to-256 projection protocol.
use crate::node::data_node::GraphBoundary;
pub use core::Proof;
use zkie_core::pcs::whir::{Backend, Commitment, ProverData};
use zkie_core::protocols::vector_projection as core;
pub fn prove(
    b8: &Backend,
    b9: &Backend,
    wide: &Commitment,
    row: &Commitment,
    wd: &ProverData,
    rd: &ProverData,
    i: u8,
) -> Result<Proof, &'static str> {
    core::prove(&GraphBoundary, b8, b9, wide, row, wd, rd, i)
}
pub fn verify(
    b8: &Backend,
    b9: &Backend,
    wide: &Commitment,
    row: &Commitment,
    i: u8,
    p: &Proof,
) -> Result<(), &'static str> {
    core::verify(&GraphBoundary, b8, b9, wide, row, i, p)
}
#[cfg(test)]
use zkie_core::pcs::whir::Scalar;
#[cfg(test)]
mod tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    #[test]
    fn row_links_share_one_wide_commitment() {
        let p = Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        };
        let b8 = crate::test_support::backend_bound(p, b"example statement".to_vec()).unwrap();
        let b9 = crate::test_support::backend_bound(
            Parameters {
                num_variables: 9,
                ..p
            },
            b"example statement".to_vec(),
        )
        .unwrap();
        let a: Vec<_> = (0..256).map(|v| Scalar::new(v as u64)).collect();
        let b: Vec<_> = (0..256).map(|v| Scalar::new((v + 1000) as u64)).collect();
        let wide: Vec<_> = a.iter().chain(&b).copied().collect();
        let (ar, ad) = b8.commit(&a, &mut b8.context()).unwrap();
        let (br, bd) = b8.commit(&b, &mut b8.context()).unwrap();
        let (wr, wd) = b9.commit(&wide, &mut b9.context()).unwrap();
        let p0 = prove(&b8, &b9, &wr, &ar, &wd, &ad, 0).unwrap();
        let p1 = prove(&b8, &b9, &wr, &br, &wd, &bd, 1).unwrap();
        assert!(verify(&b8, &b9, &wr, &ar, 0, &p0).is_ok());
        assert!(verify(&b8, &b9, &wr, &br, 1, &p1).is_ok());
        assert!(verify(&b8, &b9, &wr, &br, 0, &p0).is_err());
        assert!(verify(&b8, &b9, &wr, &ar, 1, &p0).is_err());
    }
}
