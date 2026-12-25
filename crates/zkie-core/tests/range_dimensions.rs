use zkie_core::pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar};
use zkie_core::protocols::{
    opening::{OpeningBoundary, OpeningRole},
    range,
};
use zkie_core::{OpeningProver, OpeningVerifier};
struct Direct;
impl OpeningBoundary for Direct {
    fn open(
        &self,
        b: &Backend,
        _: OpeningRole,
        _: &Commitment,
        d: ProverData,
        p: &Vec<Scalar>,
        c: &mut Context,
    ) -> Result<(Opening, Scalar), &'static str> {
        b.prove_opening(d, p, c).map_err(|_| "open")
    }
    fn verify(
        &self,
        b: &Backend,
        _: OpeningRole,
        r: &Commitment,
        p: &Vec<Scalar>,
        v: &Scalar,
        o: &Opening,
        c: &mut Context,
    ) -> Result<(), &'static str> {
        b.verify_opening(r, p, v, o, c).map_err(|_| "verify")
    }
}
#[test]
fn ranges_use_backend_shape_and_reject_mismatches() {
    for n in [7, 8, 9] {
        let b = support::backend(Parameters {
            version: 1,
            num_variables: n,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let values: Vec<_> = (0..1usize << n).map(|i| (i % 8) as i64 - 4).collect();
        let table: Vec<_> = values.iter().map(|&v| range::signed(v)).collect();
        let (root, data) = b.commit(&table, &mut b.context()).unwrap();
        let p = range::prove(&Direct, &b, &root, data.clone(), &values, -4, 3).unwrap();
        assert!(range::verify(&Direct, &b, &root, -4, 3, &p).is_ok());
        assert!(range::verify(&Direct, &b, &root, -3, 3, &p).is_err());
        assert!(
            range::prove(&Direct, &b, &root, data, &values[..values.len() - 1], -4, 3).is_err()
        );
    }
}

mod support;
