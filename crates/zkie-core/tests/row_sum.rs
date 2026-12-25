use zkie_core::pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar};
use zkie_core::protocols::{
    opening::{OpeningBoundary, OpeningRole},
    row_sum,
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
fn backend(n: usize) -> Backend {
    support::backend(Parameters {
        version: 1,
        num_variables: n,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap()
}
#[test]
fn sums_and_statement_are_bound() {
    let r = backend(5);
    let t = backend(8);
    let values: Vec<_> = (0..256).map(|i| Scalar::new((i * 3 + 1) as u64)).collect();
    let sums: Vec<_> = values
        .chunks_exact(8)
        .map(|row| row.iter().copied().fold(Scalar::new(0), |a, x| a + x))
        .collect();
    let (tr, td) = t.commit(&values, &mut t.context()).unwrap();
    let (rr, rd) = r.commit(&sums, &mut r.context()).unwrap();
    let p = row_sum::prove(&Direct, &r, &t, &rr, &tr, &rd, &td, b"row-test").unwrap();
    row_sum::verify(&Direct, &r, &t, &rr, &tr, b"row-test", &p).unwrap();
    assert!(row_sum::verify(&Direct, &r, &t, &rr, &tr, b"other", &p).is_err());
    let mut bad = sums.clone();
    bad[3] += Scalar::new(1);
    let (br, bd) = r.commit(&bad, &mut r.context()).unwrap();
    assert!(row_sum::prove(&Direct, &r, &t, &br, &tr, &bd, &td, b"row-test").is_err());
    assert!(row_sum::verify(&Direct, &r, &t, &br, &tr, b"row-test", &p).is_err());
    assert!(row_sum::prove(&Direct, &t, &r, &tr, &rr, &td, &rd, b"row-test").is_err());
}

mod support;
