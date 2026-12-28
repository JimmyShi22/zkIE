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

/// The same root is opened only once at the same reduction point and context.
pub fn prove_square(
    b: &Backend,
    r: &Roots,
    d: &Data,
    values: &[Scalar],
) -> Result<Proof, &'static str> {
    core::prove(
        &GraphBoundary,
        Version::SquareVariables(b.num_variables()),
        b,
        r,
        d,
        values,
        values,
    )
}
pub fn verify_square(b: &Backend, r: &Roots, p: &Proof) -> Result<(), &'static str> {
    core::verify(
        &GraphBoundary,
        Version::SquareVariables(b.num_variables()),
        b,
        r,
        p,
    )
}

#[cfg(test)]
mod square_tests {
    use super::*;
    #[test]
    fn same_source_square_opens_once_and_rejects_different_source() {
        let b = crate::test_support::backend(zkie_core::pcs::whir::Parameters {
            version: 1,
            num_variables: 5,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let x: Vec<_> = (0..32).map(Scalar::new).collect();
        let z: Vec<_> = x.iter().map(|v| *v * *v).collect();
        let (r, d) = b.commit(&x, &mut b.context()).unwrap();
        let (o, od) = b.commit(&z, &mut b.context()).unwrap();
        let roots = Roots {
            left: r.clone(),
            right: r,
            output: o,
        };
        let data = Data {
            left: d.clone(),
            right: d,
            output: od,
        };
        zkie_core::metrics::enable(true);
        zkie_core::metrics::reset();
        let mut p = prove_square(&b, &roots, &data, &x).unwrap();
        assert_eq!(
            zkie_core::metrics::snapshot()
                .iter()
                .find(|(n, _, _)| *n == "pcs_open")
                .unwrap()
                .1,
            2
        );
        verify_square(&b, &roots, &p).unwrap();
        assert!(verify(&b, &roots, &p).is_err());
        let mut wrong = Roots {
            left: roots.left.clone(),
            right: roots.output.clone(),
            output: roots.output.clone(),
        };
        assert!(verify_square(&b, &wrong, &p).is_err());
        wrong.right = roots.right.clone();
        p.research_shift_left_value(Scalar::new(1));
        assert!(verify_square(&b, &wrong, &p).is_err());
    }
}

#[cfg(test)]
mod tests512 {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    #[test]
    fn authenticates_pointwise_product() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 9,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let a: Vec<_> = (0..512).map(|x| Scalar::new(x as u64)).collect();
        let c: Vec<_> = (0..512).map(|x| Scalar::new((x % 3) as u64)).collect();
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
