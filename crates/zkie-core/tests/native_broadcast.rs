use zkie_core::pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar};
use zkie_core::protocols::opening::{OpeningBoundary, OpeningRole};
use zkie_core::protocols::tensor::tensor_broadcast::{self as broadcast, AxisMap};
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
fn native_broadcast_opening_binds_axis_and_claim() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 6,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let values: Vec<_> = (0..64)
        .map(|i| Scalar::new(3 + 5 * (i & 1) as u64 + 8 * ((i >> 1) & 1) as u64))
        .collect();
    let (root, data) = b.commit(&values, &mut b.context()).unwrap();
    let point: Vec<_> = (1..=9).map(Scalar::new).collect();
    let map = AxisMap::new(9, vec![4, 1, 0, 2, 3, 5]).unwrap();
    let (value, proof) = broadcast::prove_native(
        &Direct,
        &b,
        OpeningRole::Dynamic,
        &root,
        &data,
        &map,
        &point,
        b"claim",
    )
    .unwrap();
    let expected = Scalar::new(3) + Scalar::new(5) * point[4] + Scalar::new(8) * point[1];
    assert_eq!(value, expected);
    broadcast::verify_native(
        &Direct,
        &b,
        OpeningRole::Dynamic,
        &root,
        &map,
        &point,
        value,
        b"claim",
        &proof,
    )
    .unwrap();
    assert!(broadcast::verify_native(
        &Direct,
        &b,
        OpeningRole::Dynamic,
        &root,
        &map,
        &point,
        value + Scalar::new(1),
        b"claim",
        &proof
    )
    .is_err());
    let other = AxisMap::new(9, vec![1, 4, 0, 2, 3, 5]).unwrap();
    assert!(broadcast::verify_native(
        &Direct,
        &b,
        OpeningRole::Dynamic,
        &root,
        &other,
        &point,
        value,
        b"claim",
        &proof
    )
    .is_err());
    assert!(broadcast::verify_native(
        &Direct,
        &b,
        OpeningRole::Dynamic,
        &root,
        &map,
        &point,
        value,
        b"wrong",
        &proof
    )
    .is_err());
}
mod support;

#[test]
fn supported_small_native_backend_dimensions() {
    for n in 0..=6 {
        let result = support::backend(Parameters {
            version: 1,
            num_variables: n,
            security_bits: 32,
            pow_bits: 10,
        });
        eprintln!("native_backend_variables={n} accepted={}", result.is_ok());
    }
}

#[test]
fn affine_broadcast_handles_backend_padding_and_active_region() {
    use zkie_core::protocols::arithmetic::affine_broadcast as affine;
    let tensor = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let native = tensor.with_num_variables(5).unwrap();
    let mut bias = vec![Scalar::new(0); 32];
    for i in 0..4 {
        bias[i] = Scalar::new((i + 1) as u64);
    }
    let x: Vec<_> = (0..256).map(|i| Scalar::new((i * 2) as u64)).collect();
    let y: Vec<_> = (0..256)
        .map(|i| x[i] + if i < 32 { bias[i % 4] } else { Scalar::new(0) })
        .collect();
    let (xr, xd) = tensor.commit(&x, &mut tensor.context()).unwrap();
    let (yr, yd) = tensor.commit(&y, &mut tensor.context()).unwrap();
    let (br, bd) = native.commit(&bias, &mut native.context()).unwrap();
    let full = AxisMap::new(8, (0..8).collect()).unwrap();
    let bm = AxisMap::new(8, vec![0, 1])
        .unwrap()
        .with_fixed_zeros(3)
        .unwrap();
    let statement = affine::Statement {
        columns: vec![
            affine::Column {
                backend: &tensor,
                root: &yr,
                coefficient: Scalar::new(1),
                role: OpeningRole::Dynamic,
                map: full.clone(),
                zero_axes: vec![],
            },
            affine::Column {
                backend: &tensor,
                root: &xr,
                coefficient: Scalar::new(0) - Scalar::new(1),
                role: OpeningRole::Dynamic,
                map: full,
                zero_axes: vec![],
            },
            affine::Column {
                backend: &native,
                root: &br,
                coefficient: Scalar::new(0) - Scalar::new(1),
                role: OpeningRole::Static,
                map: bm,
                zero_axes: vec![5, 6, 7],
            },
        ],
        constant: Scalar::new(0),
    };
    let proof = affine::prove(
        &Direct,
        &tensor,
        &statement,
        &[yd, xd, bd],
        b"masked-affine",
    )
    .unwrap();
    affine::verify(&Direct, &tensor, &statement, &proof, b"masked-affine").unwrap();
    assert!(affine::verify(&Direct, &tensor, &statement, &proof, b"wrong").is_err());
    let mut invalid = statement;
    invalid.columns[2].zero_axes.push(0);
    assert!(affine::verify(&Direct, &tensor, &invalid, &proof, b"masked-affine").is_err());
}
