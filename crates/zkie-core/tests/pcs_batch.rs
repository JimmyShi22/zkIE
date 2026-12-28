use std::sync::Arc;
use zkie_core::pcs::whir::{
    batch::{BatchBackend, Request, Shape},
    Backend, Parameters, Scalar,
};

fn backend() -> Backend {
    let mut b = Backend::new(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    b.set_execution_pool(Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap(),
    ));
    b
}
fn evaluate(input: &[Scalar], point: &[Scalar]) -> Scalar {
    let mut v = input.to_vec();
    for &r in point {
        v = v
            .chunks_exact(2)
            .map(|p| p[0] + r * (p[1] - p[0]))
            .collect();
    }
    assert_eq!(v.len(), 1);
    v[0]
}
#[test]
fn heterogeneous_stacking_multiple_columns_and_points() {
    let b = backend();
    let shapes = vec![
        Shape {
            variables: 5,
            columns: 2,
        },
        Shape {
            variables: 7,
            columns: 1,
        },
    ];
    let batch = BatchBackend::new(&b, shapes).unwrap();
    assert_eq!(batch.num_variables(), 8);
    let a: Vec<_> = (0..64).map(|i| Scalar::new(i * i + 3)).collect();
    let z: Vec<_> = (0..128).map(|i| Scalar::new(3 * i + 9)).collect();
    let r = vec![Scalar::new(3); 5];
    let s = vec![Scalar::new(7); 5];
    let t = vec![Scalar::new(11); 7];
    let requests = vec![
        Request {
            table: 0,
            columns: vec![0, 1],
            point: r.clone(),
            values: vec![evaluate(&a[..32], &r), evaluate(&a[32..], &r)],
        },
        Request {
            table: 0,
            columns: vec![0],
            point: s.clone(),
            values: vec![evaluate(&a[..32], &s)],
        },
        Request {
            table: 1,
            columns: vec![0],
            point: t.clone(),
            values: vec![evaluate(&z, &t)],
        },
    ];
    let mut c = batch.context(b"request").unwrap();
    let (root, data) = batch.commit(vec![a, z], &mut c).unwrap();
    let proof = batch.open(data, &requests, &mut c).unwrap();
    let verify = |req: &[Request], binding: &[u8]| {
        let mut c = batch.context(binding).unwrap();
        batch.bind(&root, &mut c).unwrap();
        batch.verify(&root, req, &proof, &mut c)
    };
    assert!(verify(&requests, b"request").is_ok());
    assert!(verify(&requests, b"other request").is_err());
    let mut wrong = requests.clone();
    wrong[1].values[0] += Scalar::new(1);
    assert!(verify(&wrong, b"request").is_err());
    assert!(verify(&requests[..2], b"request").is_err());
    let mut wrong = requests.clone();
    wrong[2].point.pop();
    assert!(verify(&wrong, b"request").is_err());
    let mut wrong = requests.clone();
    wrong[0].columns[1] = 2;
    assert!(verify(&wrong, b"request").is_err());
    let mut wrong = requests.clone();
    wrong.swap(0, 2);
    assert!(verify(&wrong, b"request").is_err());
    let mut wrong = requests.clone();
    wrong[1].point[0] += Scalar::new(1);
    assert!(verify(&wrong, b"request").is_err());
    let encoded = bincode::serialize(&proof).unwrap();
    let restored = bincode::deserialize(&encoded).unwrap();
    let mut c = batch.context(b"request").unwrap();
    batch.bind(&root, &mut c).unwrap();
    batch.verify(&root, &requests, &restored, &mut c).unwrap();
}
#[test]
fn invalid_layout_rejected_before_backend() {
    let b = backend();
    assert!(BatchBackend::new(&b, vec![]).is_err());
    assert!(BatchBackend::new(
        &b,
        vec![Shape {
            variables: 5,
            columns: 0
        }]
    )
    .is_err());
    assert!(BatchBackend::new(
        &b,
        vec![Shape {
            variables: usize::MAX,
            columns: 1
        }]
    )
    .is_err());
    assert!(BatchBackend::new(
        &b,
        vec![Shape {
            variables: 4,
            columns: 1
        }]
    )
    .is_err());
}
