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

#[test]
fn weighted_slice_routes_to_same_range_bit_roots() {
    use zkie_core::protocols::{multipoint::Evaluation, tensor::weighted_bits};
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let values: Vec<i64> = (0..256).map(|i| (i * 1019) % ((1 << 19) - 1)).collect();
    let (proof, _source, bits) =
        range::prove_virtual_shared_bound(&Boundary, &b, &values, 0, 19, b"request").unwrap();
    range::verify_virtual_bound(&Boundary, &b, 0, 19, &proof, b"request").unwrap();
    let row_point: Vec<_> = (0..8).map(|i| Scalar::new((i * 7 + 3) as u64)).collect();
    let mut sum = Scalar::new(0);
    zkie_core::metrics::reset();
    for chunk in &bits.chunks {
        if chunk.start >= 17 || chunk.start + chunk.width <= 3 {
            continue;
        }
        let spec = weighted_bits::Slice {
            row_variables: 8,
            chunk_start: chunk.start,
            chunk_width: chunk.width,
            limb_start: 3,
            limb_width: 14,
        };
        let mut contribution = vec![Scalar::new(0); 256];
        for j in 0..chunk.width {
            let bit = chunk.start + j;
            if (3..17).contains(&bit) {
                for (row, value) in contribution.iter_mut().enumerate() {
                    *value += chunk.table[j * 256 + row] * Scalar::new(1 << (bit - 3));
                }
            }
        }
        let value = zkie_core::protocols::tensor::public::evaluate(&row_point, |i| contribution[i])
            .unwrap();
        sum += value;
        let claim = Evaluation {
            point: row_point.clone(),
            value,
        };
        let cb = b
            .with_num_variables(8 + chunk.width.trailing_zeros() as usize)
            .unwrap();
        let (p, pending) =
            weighted_bits::prove(&cb, &chunk.root, spec, &claim, b"bit limb", &chunk.table)
                .unwrap();
        assert_eq!(
            pending,
            weighted_bits::verify(&cb, &chunk.root, spec, &claim, b"bit limb", &p).unwrap()
        );
        let mut wrong = claim.clone();
        wrong.value += Scalar::new(1);
        assert!(weighted_bits::verify(&cb, &chunk.root, spec, &wrong, b"bit limb", &p).is_err());
        assert!(weighted_bits::verify(&cb, &chunk.root, spec, &claim, b"wrong", &p).is_err());
        let mut pc = cb.context();
        cb.bind_commitment(&chunk.root, &mut pc).unwrap();
        let (opening, opened) = whir_open(
            &cb,
            DataKind::Dynamic,
            &chunk.root,
            chunk.data.clone(),
            &pending.point,
            &mut pc,
        )
        .unwrap();
        assert_eq!(opened, pending.value);
        let mut vc = cb.context();
        cb.bind_commitment(&chunk.root, &mut vc).unwrap();
        whir_verify(
            &cb,
            DataKind::Dynamic,
            &chunk.root,
            &pending.point,
            &pending.value,
            &opening,
            &mut vc,
        )
        .unwrap();
    }
    let expected = zkie_core::protocols::tensor::public::evaluate(&row_point, |i| {
        Scalar::new(((values[i] as u64) >> 3) & ((1 << 14) - 1))
    })
    .unwrap();
    assert_eq!(sum, expected);
    assert_eq!(
        zkie_core::metrics::snapshot()
            .iter()
            .find(|v| v.0 == "pcs_commit")
            .unwrap()
            .1,
        0
    );
}

#[test]
fn range_merges_weighted_slice_claims_without_extra_bit_openings() {
    use zkie_core::protocols::{multipoint::Evaluation, tensor::weighted_bits};
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let values: Vec<i64> = (0..256).map(|i| (i * 1019) % ((1 << 19) - 1)).collect();
    let row_point: Vec<_> = (0..8).map(|i| Scalar::new((i * 7 + 3) as u64)).collect();
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let prepared = range::prepare_shared_bits(&b, &values, 0, 19).unwrap();
    let count = prepared.chunks.len();
    let mut claims = vec![Vec::new(); count];
    let mut proofs = Vec::new();
    let mut total = Scalar::new(0);
    for (idx, chunk) in prepared.chunks.iter().enumerate() {
        if chunk.start >= 17 || chunk.start + chunk.width <= 3 {
            continue;
        }
        let spec = weighted_bits::Slice {
            row_variables: 8,
            chunk_start: chunk.start,
            chunk_width: chunk.width,
            limb_start: 3,
            limb_width: 14,
        };
        let mut contribution = vec![Scalar::new(0); 256];
        for j in 0..chunk.width {
            let bit = chunk.start + j;
            if (3..17).contains(&bit) {
                for (r, v) in contribution.iter_mut().enumerate() {
                    *v += chunk.table[j * 256 + r] * Scalar::new(1 << (bit - 3));
                }
            }
        }
        let value = zkie_core::protocols::tensor::public::evaluate(&row_point, |i| contribution[i])
            .unwrap();
        total += value;
        let limb_claim = Evaluation {
            point: row_point.clone(),
            value,
        };
        let cb = b
            .with_num_variables(8 + chunk.width.trailing_zeros() as usize)
            .unwrap();
        let (proof, pending) = weighted_bits::prove(
            &cb,
            &chunk.root,
            spec,
            &limb_claim,
            b"limb request",
            &chunk.table,
        )
        .unwrap();
        claims[idx].push(pending);
        proofs.push((idx, spec, limb_claim, proof));
    }
    let expected = zkie_core::protocols::tensor::public::evaluate(&row_point, |i| {
        Scalar::new(((values[i] as u64) >> 3) & ((1 << 14) - 1))
    })
    .unwrap();
    assert_eq!(total, expected);
    let (proof, input) = range::prove_virtual_prepared_bound(
        &Boundary,
        &b,
        &values,
        0,
        19,
        b"range request",
        prepared,
        &claims,
    )
    .unwrap();
    let metrics = zkie_core::metrics::snapshot();
    assert_eq!(
        metrics.iter().find(|v| v.0 == "pcs_commit").unwrap().1,
        count as u64
    );
    assert_eq!(
        metrics.iter().find(|v| v.0 == "pcs_open").unwrap().1,
        count as u64
    );
    let mut verified = vec![Vec::new(); count];
    let layout = range::bit_chunk_layout(19, 8).unwrap();
    for (i, spec, limb_claim, p) in &proofs {
        let cb = b
            .with_num_variables(8 + layout[*i].1.trailing_zeros() as usize)
            .unwrap();
        verified[*i].push(
            weighted_bits::verify(
                &cb,
                &proof.bit_roots()[*i],
                *spec,
                limb_claim,
                b"limb request",
                p,
            )
            .unwrap(),
        );
    }
    assert_eq!(
        input,
        range::verify_virtual_prepared_bound(
            &Boundary,
            &b,
            0,
            19,
            &proof,
            b"range request",
            &verified
        )
        .unwrap()
    );
    let eval =
        zkie_core::protocols::tensor::public::evaluate(&input.point, |i| range::signed(values[i]))
            .unwrap();
    assert_eq!(input.value, eval);
    let mut missing = verified.clone();
    missing[0].clear();
    assert!(range::verify_virtual_prepared_bound(
        &Boundary,
        &b,
        0,
        19,
        &proof,
        b"range request",
        &missing
    )
    .is_err());
    let mut altered = verified.clone();
    altered[0][0].value += Scalar::new(1);
    assert!(range::verify_virtual_prepared_bound(
        &Boundary,
        &b,
        0,
        19,
        &proof,
        b"range request",
        &altered
    )
    .is_err());
    assert!(range::verify_virtual_prepared_bound(
        &Boundary,
        &b,
        0,
        19,
        &proof,
        b"wrong request",
        &verified
    )
    .is_err());
}
