use zkie_core::pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar};
use zkie_core::protocols::lookup::logup_tensor as lookup;
use zkie_core::protocols::opening::{OpeningBoundary, OpeningRole};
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
fn indexed_tensor_dimensions_and_wrong_entries() {
    for n in [7, 8, 9] {
        let b = support::backend(Parameters {
            version: 1,
            num_variables: n,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let len = 1usize << n;
        let table: Vec<_> = (0..len).map(|i| Scalar::new((i * i + 7) as u64)).collect();
        let indices: Vec<_> = (0..len).map(|i| (i * 17) % len).collect();
        let idx: Vec<_> = indices.iter().map(|&i| Scalar::new(i as u64)).collect();
        let vals: Vec<_> = indices.iter().map(|&i| table[i]).collect();
        let (ir, id) = b.commit(&idx, &mut b.context()).unwrap();
        let (vr, vd) = b.commit(&vals, &mut b.context()).unwrap();
        let (tr, td) = b.commit(&table, &mut b.context()).unwrap();
        let roots = lookup::Roots {
            index: ir,
            value: vr,
            table: tr,
        };
        let data = lookup::Data {
            index: id,
            value: vd,
            table: td,
        };
        let mut p = lookup::prove(&Direct, &b, &roots, &data, &indices, &vals, &table).unwrap();
        assert!(lookup::verify(&Direct, &b, &roots, &p).is_ok());
        p.research_shift_query_value(Scalar::new(1));
        assert!(lookup::verify(&Direct, &b, &roots, &p).is_err());
        let mut invalid = indices.clone();
        invalid[0] = len;
        assert!(lookup::prove(&Direct, &b, &roots, &data, &invalid, &vals, &table).is_err());
    }
}

#[test]
#[ignore = "requires the real Q14 EXP table and substantial serial resources"]
fn real_q14_table_roundtrip() {
    let path = std::env::var("ZKIE_EXP_Q14_TABLE").expect("table path");
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(bytes.len(), 262_145 * 8);
    let mut table: Vec<_> = bytes
        .chunks_exact(8)
        .map(|chunk| Scalar::new(u64::from_le_bytes(chunk.try_into().unwrap())))
        .collect();
    let valid = table.len();
    table.resize(valid.next_power_of_two(), Scalar::new(0));
    let n = table.len().trailing_zeros() as usize;
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: n,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let indices: Vec<_> = (0..table.len()).map(|i| (i * 17) % valid).collect();
    let index: Vec<_> = indices.iter().map(|&i| Scalar::new(i as u64)).collect();
    let value: Vec<_> = indices.iter().map(|&i| table[i]).collect();
    let (ir, id) = backend.commit(&index, &mut backend.context()).unwrap();
    let (vr, vd) = backend.commit(&value, &mut backend.context()).unwrap();
    let (tr, td) = backend.commit(&table, &mut backend.context()).unwrap();
    let roots = lookup::Roots {
        index: ir,
        value: vr,
        table: tr,
    };
    let data = lookup::Data {
        index: id,
        value: vd,
        table: td,
    };
    let start = std::time::Instant::now();
    let proof = lookup::prove(&Direct, &backend, &roots, &data, &indices, &value, &table).unwrap();
    eprintln!(
        "q14_generic_lookup_prove={:?} domain={} valid={}",
        start.elapsed(),
        table.len(),
        valid
    );
    let start = std::time::Instant::now();
    lookup::verify(&Direct, &backend, &roots, &proof).unwrap();
    eprintln!("q14_generic_lookup_verify={:?}", start.elapsed());
}

#[test]
fn tensor_and_legacy_domains_are_distinct() {
    use zkie_core::protocols::lookup::logup_indexed as legacy;
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let indices: Vec<_> = (0..256).collect();
    let values: Vec<_> = indices
        .iter()
        .map(|&i| Scalar::new((i * 3 + 1) as u64))
        .collect();
    let index: Vec<_> = indices.iter().map(|&i| Scalar::new(i as u64)).collect();
    let (ir, id) = backend.commit(&index, &mut backend.context()).unwrap();
    let (vr, vd) = backend.commit(&values, &mut backend.context()).unwrap();
    let (tr, td) = backend.commit(&values, &mut backend.context()).unwrap();
    let roots = lookup::Roots {
        index: ir,
        value: vr,
        table: tr,
    };
    let data = lookup::Data {
        index: id,
        value: vd,
        table: td,
    };
    let tensor =
        lookup::prove(&Direct, &backend, &roots, &data, &indices, &values, &values).unwrap();
    let legacy_indices: Vec<u8> = indices.iter().map(|&i| i as u8).collect();
    let old = legacy::prove(
        &Direct,
        &backend,
        &roots,
        &data,
        &legacy_indices,
        &values,
        &values,
    )
    .unwrap();
    assert!(lookup::verify(&Direct, &backend, &roots, &tensor).is_ok());
    assert!(legacy::verify(&Direct, &backend, &roots, &old).is_ok());
    assert!(legacy::verify(&Direct, &backend, &roots, &tensor).is_err());
    assert!(lookup::verify(&Direct, &backend, &roots, &old).is_err());
}

mod support;
