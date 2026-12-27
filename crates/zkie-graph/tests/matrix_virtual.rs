use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_core::protocols::arithmetic::matrix::{
    virtual_input::{Data, Statement},
    Shape,
};
use zkie_graph::node::op_node::linear::matrix::{prove_virtual, verify_virtual};

fn evaluate(v: &[Scalar], point: &[Scalar]) -> Scalar {
    let mut a = v.to_vec();
    for &r in point {
        a = a
            .chunks_exact(2)
            .map(|pair| pair[0] + (pair[1] - pair[0]) * r)
            .collect();
    }
    assert_eq!(a.len(), 1);
    a[0]
}
#[test]
fn deferred_input_claims_require_upstream_authentication() {
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let shape = Shape {
        rows: 2,
        inner: 8,
        columns: 8,
    };
    let chunks: Vec<Vec<Scalar>> = (0..3)
        .map(|c| {
            (0..4)
                .map(|i| Scalar::new((1 + c * 8 + i) as u64))
                .collect()
        })
        .collect();
    let mut w = vec![Scalar::new(0); 256];
    let mut y = w.clone();
    for j in 0..8 {
        for k in 0..8 {
            w[k + 8 * j] = Scalar::new((1 + j + k) as u64);
        }
    }
    for t in 0..2 {
        for j in 0..8 {
            for k in 0..6 {
                y[j + 8 * t] += chunks[k / 2][k % 2 + 2 * t] * w[k + 8 * j];
            }
        }
    }
    let (wr, wd) = backend.commit(&w, &mut backend.context()).unwrap();
    let (yr, yd) = backend.commit(&y, &mut backend.context()).unwrap();
    let statement = Statement {
        shape,
        chunk_bits: 1,
        chunks: 3,
        binding: b"test-request".to_vec(),
        weight: wr,
        output: yr,
    };
    let data = Data {
        weight: wd,
        output: yd,
    };
    let (proof, claims) = prove_virtual(&backend, &statement, &data, &chunks, &w).unwrap();
    let verified = verify_virtual(&backend, &statement, &proof).unwrap();
    assert_eq!(claims, verified);
    for (claim, chunk) in claims.iter().zip(&chunks) {
        assert_eq!(claim.value, evaluate(chunk, &claim.point));
    }
    let wrong = Statement {
        shape,
        chunk_bits: 1,
        chunks: 3,
        binding: b"other-request".to_vec(),
        weight: statement.weight.clone(),
        output: statement.output.clone(),
    };
    assert!(verify_virtual(&backend, &wrong, &proof).is_err());
}

mod support;
