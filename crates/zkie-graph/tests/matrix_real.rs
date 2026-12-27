//! Optional real-data field-product component test, not a full Model proof.
use std::path::Path;
use std::time::Instant;
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::node::op_node::linear::matrix::{self, Data, Shape, Statement};

fn read_i64(path: &Path) -> Vec<i64> {
    let data = std::fs::read(path).expect("fixture");
    assert_eq!(data.len() % 8, 0);
    data.chunks_exact(8)
        .map(|x| i64::from_le_bytes(x.try_into().unwrap()))
        .collect()
}
fn signed(x: i64) -> Scalar {
    if x < 0 {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    } else {
        Scalar::new(x as u64)
    }
}

#[test]
#[ignore = "requires external verified 64-token GPT-2 fixture and substantial resources"]
fn real_64_q_chunk_field_product() {
    let dir = std::env::var("ZKIE_QKV_DIR").expect("fixture directory");
    let path = Path::new(&dir);
    let h = read_i64(&path.join("validation-H.i64le"));
    let w = read_i64(&path.join("validation-W.i64le"));
    let acc = read_i64(&path.join("validation-ACC.i64le"));
    assert_eq!(
        (h.len(), w.len(), acc.len()),
        (64 * 768, 768 * 2304, 64 * 2304)
    );
    let shape = Shape {
        rows: 64,
        inner: 1024,
        columns: 1024,
    };
    let lanes = 1 << 20;
    let mut input = vec![Scalar::new(0); lanes];
    let mut weight = vec![Scalar::new(0); lanes];
    let mut output = vec![Scalar::new(0); lanes];
    for t in 0..64 {
        for k in 0..768 {
            input[k + 1024 * t] = signed(h[t * 768 + k]);
        }
    }
    for j in 0..768 {
        for k in 0..768 {
            weight[k + 1024 * j] = signed(w[k * 2304 + j]);
        }
    }
    for t in 0..64 {
        for j in 0..768 {
            output[j + 1024 * t] = signed(acc[t * 2304 + j]);
        }
    }
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 20,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let t = Instant::now();
    let (xr, xd) = backend.commit(&input, &mut backend.context()).unwrap();
    let (wr, wd) = backend.commit(&weight, &mut backend.context()).unwrap();
    let (yr, yd) = backend.commit(&output, &mut backend.context()).unwrap();
    eprintln!("matrix_component_commit={:?}", t.elapsed());
    let statement = Statement {
        shape,
        input: xr,
        weight: wr,
        output: yr,
    };
    let data = Data {
        input: xd,
        weight: wd,
        output: yd,
    };
    let t = Instant::now();
    let proof = matrix::prove(&backend, &statement, &data, &input, &weight).unwrap();
    eprintln!("matrix_component_prove={:?}", t.elapsed());
    let bytes = bincode::serialize(&proof).unwrap();
    let t = Instant::now();
    matrix::verify(&backend, &statement, &proof).unwrap();
    eprintln!(
        "matrix_component_verify={:?} proof_bytes={}",
        t.elapsed(),
        bytes.len()
    );
}

mod support;
