mod support;
use zkie_core::{
    pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar},
    protocols::{
        opening::{OpeningBoundary, OpeningRole},
        range,
    },
};
use zkie_graph::{
    node::data_node::{claim_bridge, whir_open, whir_verify},
    DataKind,
};

struct Boundary;
impl OpeningBoundary for Boundary {
    fn open(
        &self,
        b: &Backend,
        _role: OpeningRole,
        root: &Commitment,
        data: ProverData,
        p: &Vec<Scalar>,
        ctx: &mut Context,
    ) -> Result<(Opening, Scalar), &'static str> {
        whir_open(b, DataKind::Dynamic, root, data, p, ctx)
    }
    fn verify(
        &self,
        b: &Backend,
        _role: OpeningRole,
        root: &Commitment,
        p: &Vec<Scalar>,
        value: &Scalar,
        opening: &Opening,
        ctx: &mut Context,
    ) -> Result<(), &'static str> {
        whir_verify(b, DataKind::Dynamic, root, p, value, opening, ctx)
    }
}
#[test]
fn reuse_range_bit_tensor_without_recommitment() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let values: Vec<i64> = (0..256).map(|i| (i * 1019) % ((1 << 19) - 1)).collect();
    let table: Vec<_> = values.iter().map(|&v| range::signed(v)).collect();
    let (root, data) = b.commit(&table, &mut b.context()).unwrap();
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let (proof, shared) =
        range::prove_shared_bound(&Boundary, &b, &root, data, &values, 0, 19, b"range request")
            .unwrap();
    let snapshot = zkie_core::metrics::snapshot();
    let commits = snapshot.iter().find(|v| v.0 == "pcs_commit").unwrap().1;
    assert_eq!(commits, shared.chunks.len() as u64);
    range::verify_bound(&Boundary, &b, &root, 0, 19, &proof, b"range request").unwrap();
    assert!(range::verify_bound(&Boundary, &b, &root, 0, 19, &proof, b"wrong request").is_err());
    assert_eq!(
        range::bit_chunk_layout(19, 8).unwrap(),
        shared
            .chunks
            .iter()
            .map(|x| (x.start, x.width))
            .collect::<Vec<_>>()
    );
    assert!(proof
        .bit_roots()
        .iter()
        .eq(shared.chunks.iter().map(|x| &x.root)));
    for chunk in &shared.chunks {
        for i in 0..256 {
            for bit in 0..chunk.width {
                assert_eq!(
                    chunk.table[bit * 256 + i],
                    Scalar::new(((values[i] as u64) >> (chunk.start + bit)) & 1)
                );
            }
        }
        let cb = b
            .with_num_variables(8 + chunk.width.trailing_zeros() as usize)
            .unwrap();
        let (claim, p) = claim_bridge::prove(
            &cb,
            &chunk.root,
            chunk.data.clone(),
            b"bit use",
            chunk.start as u64,
        )
        .unwrap();
        assert_eq!(
            claim,
            claim_bridge::verify(&cb, &chunk.root, b"bit use", chunk.start as u64, &p).unwrap()
        );
        assert!(
            claim_bridge::verify(&cb, &chunk.root, b"wrong bit use", chunk.start as u64, &p)
                .is_err()
        );
    }
    let (virtual_proof, source, virtual_bits) =
        range::prove_virtual_shared_bound(&Boundary, &b, &values, 0, 19, b"virtual request")
            .unwrap();
    assert_eq!(
        source,
        range::verify_virtual_bound(&Boundary, &b, 0, 19, &virtual_proof, b"virtual request")
            .unwrap()
    );
    assert_eq!(
        source.value,
        zkie_core::protocols::tensor::public::evaluate(&source.point, |i| table[i]).unwrap()
    );
    assert!(virtual_proof
        .bit_roots()
        .iter()
        .eq(virtual_bits.chunks.iter().map(|x| &x.root)));
}
