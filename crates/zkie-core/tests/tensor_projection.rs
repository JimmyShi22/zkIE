use zkie_core::pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar};
use zkie_core::protocols::opening::{OpeningBoundary, OpeningRole};
use zkie_core::protocols::tensor_projection as projection;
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
fn tensor_slices_bind_values_dimensions_and_statement() {
    let s = backend(5);
    let w = backend(8);
    let values: Vec<_> = (0..256).map(|i| Scalar::new((i * 17 + 3) as u64)).collect();
    let (wr, wd) = w.commit(&values, &mut w.context()).unwrap();
    for i in [0, 3, 7] {
        let (sr, sd) = s
            .commit(&values[i * 32..(i + 1) * 32], &mut s.context())
            .unwrap();
        let proof =
            projection::prove(&Direct, &s, &w, &wr, &sr, &wd, &sd, i, b"request-1").unwrap();
        assert!(projection::verify(&Direct, &s, &w, &wr, &sr, i, b"request-1", &proof).is_ok());
        assert!(
            projection::verify(&Direct, &s, &w, &wr, &sr, (i + 1) % 8, b"request-1", &proof)
                .is_err()
        );
        assert!(projection::verify(&Direct, &s, &w, &wr, &sr, i, b"request-2", &proof).is_err());
        assert!(projection::verify(&Direct, &s, &w, &wr, &sr, 8, b"request-1", &proof).is_err());
    }
    let (sr, sd) = s.commit(&values[..32], &mut s.context()).unwrap();
    assert!(projection::prove(&Direct, &s, &w, &wr, &sr, &wd, &sd, 1, b"request-1").is_err());
}

#[test]
#[ignore = "requires the real Q14 EXP table and serial resources"]
fn real_q14_table_slice() {
    let bytes = std::fs::read(std::env::var("ZKIE_EXP_Q14_TABLE").unwrap()).unwrap();
    let mut table: Vec<_> = bytes
        .chunks_exact(8)
        .map(|chunk| Scalar::new(u64::from_le_bytes(chunk.try_into().unwrap())))
        .collect();
    assert_eq!(table.len(), 262145);
    table.resize(1 << 19, Scalar::new(0));
    let small = backend(16);
    let wide = backend(19);
    let (wr, wd) = wide.commit(&table, &mut wide.context()).unwrap();
    let (sr, sd) = small
        .commit(&table[..1 << 16], &mut small.context())
        .unwrap();
    let start = std::time::Instant::now();
    let proof = projection::prove(
        &Direct,
        &small,
        &wide,
        &wr,
        &sr,
        &wd,
        &sd,
        0,
        b"q14-table-test",
    )
    .unwrap();
    eprintln!("real_q14_projection_prove={:?}", start.elapsed());
    let start = std::time::Instant::now();
    projection::verify(
        &Direct,
        &small,
        &wide,
        &wr,
        &sr,
        0,
        b"q14-table-test",
        &proof,
    )
    .unwrap();
    eprintln!("real_q14_projection_verify={:?}", start.elapsed());
    assert!(projection::verify(
        &Direct,
        &small,
        &wide,
        &wr,
        &sr,
        1,
        b"q14-table-test",
        &proof
    )
    .is_err());
}

mod support;
