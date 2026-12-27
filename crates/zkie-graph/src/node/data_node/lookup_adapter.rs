//! Graph adapter for the fixed-size indexed lookup protocol.
use crate::node::data_node::GraphBoundary;
use zkie_core::pcs::whir::{Backend, Scalar};
#[cfg(test)]
use zkie_core::pcs::whir::{Commitment, ProverData};
use zkie_core::protocols::lookup::logup_indexed as core;
pub use zkie_core::protocols::lookup::logup_indexed::{Data, Proof, Roots};

pub fn prove(
    b: &Backend,
    roots: &Roots,
    data: &Data,
    indices: &[u8],
    values: &[Scalar],
    table: &[Scalar],
) -> Result<Proof, &'static str> {
    core::prove(&GraphBoundary, b, roots, data, indices, values, table)
}
pub fn verify(b: &Backend, roots: &Roots, proof: &Proof) -> Result<(), &'static str> {
    core::verify(&GraphBoundary, b, roots, proof)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    fn committed(b: &Backend, v: &[Scalar]) -> (Commitment, ProverData) {
        b.commit(v, &mut b.context()).unwrap()
    }
    #[test]
    fn indexed_pairs_bind_to_all_three_commitments() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let table: Vec<_> = (0..256).map(|i| Scalar::new((i * i + 7) as u64)).collect();
        let indices: Vec<_> = (0..256).map(|i| ((i * 17) % 256) as u8).collect();
        let index: Vec<_> = indices.iter().map(|i| Scalar::new(*i as u64)).collect();
        let values: Vec<_> = indices.iter().map(|i| table[*i as usize]).collect();
        let (ir, id) = committed(&b, &index);
        let (vr, vd) = committed(&b, &values);
        let (tr, td) = committed(&b, &table);
        let roots = Roots {
            index: ir,
            value: vr,
            table: tr,
        };
        let data = Data {
            index: id,
            value: vd,
            table: td,
        };
        let mut p = prove(&b, &roots, &data, &indices, &values, &table).unwrap();
        assert!(verify(&b, &roots, &p).is_ok());
        p.research_shift_query_value(Scalar::new(1));
        assert!(verify(&b, &roots, &p).is_err());
        p.research_shift_query_value(Scalar::new(0) - Scalar::new(1));
        let mut wrong = values.clone();
        wrong[0] += Scalar::new(1);
        assert!(prove(&b, &roots, &data, &indices, &wrong, &table).is_err());
        let mut other = table.clone();
        other[0] += Scalar::new(1);
        let (bad, _) = committed(&b, &other);
        let bad_roots = Roots {
            index: roots.index.clone(),
            value: roots.value.clone(),
            table: bad,
        };
        assert!(verify(&b, &bad_roots, &p).is_err());
        let (wrong_root, wrong_data) = committed(&b, &wrong);
        let wrong_roots = Roots {
            index: roots.index.clone(),
            value: wrong_root,
            table: roots.table.clone(),
        };
        let wrong_data = Data {
            index: data.index.clone(),
            value: wrong_data,
            table: data.table.clone(),
        };
        assert!(prove(&b, &wrong_roots, &wrong_data, &indices, &wrong, &table).is_err());
        let repeated = vec![42u8; 256];
        let repeated_index = vec![Scalar::new(42); 256];
        let repeated_value = vec![table[42]; 256];
        let (ir, id) = committed(&b, &repeated_index);
        let (vr, vd) = committed(&b, &repeated_value);
        let repeated_roots = Roots {
            index: ir,
            value: vr,
            table: roots.table.clone(),
        };
        let repeated_data = Data {
            index: id,
            value: vd,
            table: data.table.clone(),
        };
        let repeated_proof = prove(
            &b,
            &repeated_roots,
            &repeated_data,
            &repeated,
            &repeated_value,
            &table,
        )
        .unwrap();
        assert!(verify(&b, &repeated_roots, &repeated_proof).is_ok());
    }
}
