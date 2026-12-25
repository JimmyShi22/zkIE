use zkie_core::pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar};
use zkie_core::protocols::{
    opening::{OpeningBoundary, OpeningRole},
    tensor_bit_view as view, tensor_broadcast as broadcast,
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
fn b(n: usize) -> Backend {
    support::backend(Parameters {
        version: 1,
        num_variables: n,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap()
}
#[test]
fn broadcast_connects_rows_and_tensor() {
    let r = b(5);
    let t = b(8);
    let rows: Vec<_> = (0..32).map(|i| Scalar::new(i as u64)).collect();
    let values: Vec<_> = rows
        .iter()
        .flat_map(|&v| std::iter::repeat_n(v, 8))
        .collect();
    let (rr, rd) = r.commit(&rows, &mut r.context()).unwrap();
    let (tr, td) = t.commit(&values, &mut t.context()).unwrap();
    let p = broadcast::prove(&Direct, &r, &t, &rr, &tr, &rd, &td, b"sample").unwrap();
    broadcast::verify(&Direct, &r, &t, &rr, &tr, b"sample", &p).unwrap();
    let mut bad = values;
    bad[5] += Scalar::new(1);
    let (br, bd) = t.commit(&bad, &mut t.context()).unwrap();
    assert!(broadcast::prove(&Direct, &r, &t, &rr, &br, &rd, &bd, b"sample").is_err());
    assert!(broadcast::verify(&Direct, &r, &t, &rr, &tr, b"other", &p).is_err());
}
#[test]
fn bit_slice_is_repeated_and_bound() {
    let b = b(8);
    let source: Vec<_> = (0..256).map(|i| Scalar::new(i as u64)).collect();
    let (sr, sd) = b.commit(&source, &mut b.context()).unwrap();
    for bit in 0..3 {
        for value in [false, true] {
            let slice: Vec<_> = (0..256)
                .map(|i| source[(i & !(1 << bit)) | (usize::from(value) << bit)])
                .collect();
            let (vr, vd) = b.commit(&slice, &mut b.context()).unwrap();
            let p = view::prove(&Direct, &b, &sr, &vr, &sd, &vd, bit, value, b"sample").unwrap();
            view::verify(&Direct, &b, &sr, &vr, bit, value, b"sample", &p).unwrap();
            assert!(view::verify(&Direct, &b, &sr, &vr, bit, !value, b"sample", &p).is_err());
        }
    }
}

mod support;
