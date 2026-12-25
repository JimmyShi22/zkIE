//! Example of using Core without Graph, Engine or a model crate.
//! Uses research-only parameters. The application owns commitment binding.
use zkie_core::pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar};
use zkie_core::protocols::{
    arithmetic::affine,
    arithmetic::boolean,
    arithmetic::pointwise_product,
    opening::{OpeningBoundary, OpeningRole},
    range,
};
use zkie_core::{OpeningProver, OpeningVerifier, Transcript};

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
fn main() -> Result<(), &'static str> {
    let mut b = Backend::new(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .map_err(|_| "parameters")?;
    b.set_execution_pool(std::sync::Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .map_err(|_| "pool")?,
    ));
    let x: Vec<_> = (0..256).map(|i| Scalar::new(i)).collect();
    let y: Vec<_> = x.iter().map(|v| *v * Scalar::new(2)).collect();
    let (xr, xd) = b.commit(&x, &mut b.context()).map_err(|_| "x")?;
    let (yr, yd) = b.commit(&y, &mut b.context()).map_err(|_| "y")?;
    let statement = affine::Statement {
        roots: vec![xr.clone(), yr.clone()],
        coefficients: vec![Scalar::new(2), Scalar::new(0) - Scalar::new(1)],
        constant: Scalar::new(0),
    };
    let proof = affine::prove(
        &Direct,
        affine::Version::Rows256,
        &b,
        &statement,
        &[xd.clone(), yd],
    )?;
    affine::verify(&Direct, affine::Version::Rows256, &b, &statement, &proof)?;
    let values: Vec<i64> = (0..256).collect();
    let proof = range::prove(&Direct, &b, &xr, xd.clone(), &values, 0, 8)?;
    range::verify(&Direct, &b, &xr, 0, 8, &proof)?;
    let bits: Vec<_> = (0..256).map(|i| Scalar::new(i % 2)).collect();
    let (br, bd) = b.commit(&bits, &mut b.context()).map_err(|_| "bits")?;
    let mut proving_ctx = b.context();
    proving_ctx.append(b"example-boolean-v1", b"256");
    b.bind_commitment(&br, &mut proving_ctx)
        .map_err(|_| "bind bits")?;
    let bp = boolean::prove(&Direct, &b, &mut proving_ctx, &bits, &bd, &br)?;
    let mut verifying_ctx = b.context();
    verifying_ctx.append(b"example-boolean-v1", b"256");
    b.bind_commitment(&br, &mut verifying_ctx)
        .map_err(|_| "bind bits")?;
    boolean::verify(&Direct, &b, &mut verifying_ctx, &br, &bp)?;
    let invalid = vec![Scalar::new(2); 256];
    let (bad_root, bad_data) = b
        .commit(&invalid, &mut b.context())
        .map_err(|_| "bad bits")?;
    let mut bad_ctx = b.context();
    bad_ctx.append(b"example-boolean-v1", b"256");
    b.bind_commitment(&bad_root, &mut bad_ctx)
        .map_err(|_| "bind bad bits")?;
    assert!(boolean::prove(&Direct, &b, &mut bad_ctx, &invalid, &bad_data, &bad_root).is_err());
    let z: Vec<_> = x.iter().map(|v| *v * *v).collect();
    let (zr, zd) = b.commit(&z, &mut b.context()).map_err(|_| "z")?;
    let roots = pointwise_product::Roots {
        left: xr.clone(),
        right: xr,
        output: zr,
    };
    let data = pointwise_product::Data {
        left: xd.clone(),
        right: xd,
        output: zd,
    };
    let proof = pointwise_product::prove(
        &Direct,
        pointwise_product::Version::Rows256,
        &b,
        &roots,
        &data,
        &x,
        &x,
    )?;
    pointwise_product::verify(
        &Direct,
        pointwise_product::Version::Rows256,
        &b,
        &roots,
        &proof,
    )?;
    println!("standalone Core affine, range, Boolean and product round trips verified");
    Ok(())
}
