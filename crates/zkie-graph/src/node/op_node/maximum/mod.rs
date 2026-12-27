//! Fixed full 256-item row maximum and centered subtraction proof.
//! No mask support or complete Softmax Model; unaudited research component.
use crate::{node::data_node::affine_adapter as linear, node::data_node::range_adapter as range};
use crate::{
    node::data_node::{whir_open, whir_verify},
    DataKind,
};
use zkie_core::pcs::whir::{Backend, Commitment, Context, Opening, ProverData, Scalar};
use zkie_core::Transcript;
fn signed(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
pub struct Statement {
    pub x: Commitment,
    pub z: Commitment,
}
pub struct Data {
    pub x: ProverData,
    pub z: ProverData,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    max: i64,
    hit: u8,
    c_root: Commitment,
    d_root: Commitment,
    x_range: range::Proof,
    d_range: range::Proof,
    relations: Vec<linear::Proof>,
    hit_open: Opening,
}
pub struct Witness {
    pub maximum: i64,
    pub z: Vec<i64>,
    difference: Vec<i64>,
    hit: u8,
}
/// Masking is applied by the enclosing model before this operation.
pub fn prepare(x: &[i64]) -> Result<Witness, &'static str> {
    if x.len() != 256 || x.iter().any(|v| !(-(1i64 << 40)..(1i64 << 40)).contains(v)) {
        return Err("input");
    }
    let maximum = *x.iter().max().ok_or("empty")?;
    let hit = x.iter().position(|v| *v == maximum).ok_or("maximum")? as u8;
    let z: Vec<_> = x.iter().map(|v| v - maximum).collect();
    let difference = z.iter().map(|v| -v).collect();
    Ok(Witness {
        maximum,
        z,
        difference,
        hit,
    })
}
pub fn compute(x: &[i64]) -> Result<(i64, Vec<i64>), &'static str> {
    let w = prepare(x)?;
    Ok((w.maximum, w.z))
}
fn statement(roots: &[Commitment], coefficients: &[i64], constant: i64) -> linear::Statement {
    linear::Statement {
        roots: roots.to_vec(),
        coefficients: coefficients.iter().map(|c| signed(*c)).collect(),
        constant: signed(constant),
    }
}
fn hit_context(
    b: &Backend,
    s: &Statement,
    c: &Commitment,
    d: &Commitment,
    max: i64,
    hit: u8,
) -> Result<(Context, Vec<Scalar>), &'static str> {
    let mut ctx = b.context();
    ctx.append(b"zkie-row-max-hit-research-v1", b"256");
    ctx.append(b"max", &max.to_le_bytes());
    ctx.append(b"hit", &[hit]);
    for root in [&s.x, &s.z, c, d] {
        b.bind_commitment(root, &mut ctx).map_err(|_| "bind")?;
    }
    let point = (0..8)
        .map(|i| Scalar::new(((hit >> i) & 1) as u64))
        .collect();
    Ok((ctx, point))
}
pub fn prove(b: &Backend, s: &Statement, data: &Data, x: &[i64]) -> Result<Proof, &'static str> {
    let (max, _) = compute(x)?;
    let c_fields = vec![signed(max); 256];
    let (c_root, c_data) = b
        .commit(&c_fields, &mut b.context())
        .map_err(|_| "commit C")?;
    prove_with_c(b, s, data, x, &c_root, &c_data)
}
pub fn prove_with_c(
    b: &Backend,
    s: &Statement,
    data: &Data,
    x: &[i64],
    c_root: &Commitment,
    c_data: &ProverData,
) -> Result<Proof, &'static str> {
    let witness = prepare(x)?;
    prove_prepared(b, s, data, x, c_root, c_data, &witness)
}
pub fn prove_prepared(
    b: &Backend,
    s: &Statement,
    data: &Data,
    x: &[i64],
    c_root: &Commitment,
    c_data: &ProverData,
    w: &Witness,
) -> Result<Proof, &'static str> {
    let max = w.maximum;
    let hit = w.hit;
    let ds = &w.difference;
    let d_fields: Vec<_> = ds.iter().map(|v| signed(*v)).collect();
    let (d_root, d_data) = b
        .commit(&d_fields, &mut b.context())
        .map_err(|_| "commit D")?;
    let x_range = range::prove(b, &s.x, data.x.clone(), x, -(1i64 << 40), 41)?;
    let d_range = range::prove(b, &d_root, d_data.clone(), ds, 0, 41)?;
    let definitions = [
        (
            statement(&[c_root.clone()], &[1], -max),
            vec![c_data.clone()],
        ),
        (
            statement(
                &[s.x.clone(), d_root.clone(), c_root.clone()],
                &[1, 1, -1],
                0,
            ),
            vec![data.x.clone(), d_data.clone(), c_data.clone()],
        ),
        (
            statement(&[s.z.clone(), d_root.clone()], &[1, 1], 0),
            vec![data.z.clone(), d_data.clone()],
        ),
    ];
    let mut relations = Vec::new();
    for (s, ds) in definitions {
        relations.push(linear::prove(b, &s, &ds)?);
    }
    let (mut ctx, point) = hit_context(b, s, c_root, &d_root, max, hit)?;
    let (hit_open, value) = whir_open(b, DataKind::Dynamic, &s.x, data.x.clone(), &point, &mut ctx)
        .map_err(|_| "hit opening")?;
    if value != signed(max) {
        return Err("hit value");
    }
    Ok(Proof {
        max,
        hit,
        c_root: c_root.clone(),
        d_root,
        x_range,
        d_range,
        relations,
        hit_open,
    })
}
pub fn verify_with_c(
    b: &Backend,
    s: &Statement,
    c_root: &Commitment,
    p: &Proof,
) -> Result<(), &'static str> {
    if &p.c_root != c_root {
        return Err("C root");
    }
    verify(b, s, p)
}
pub fn verify(b: &Backend, s: &Statement, p: &Proof) -> Result<(), &'static str> {
    if !(-(1i64 << 40)..(1i64 << 40)).contains(&p.max) || p.relations.len() != 3 {
        return Err("shape");
    }
    range::verify(b, &s.x, -(1i64 << 40), 41, &p.x_range)?;
    range::verify(b, &p.d_root, 0, 41, &p.d_range)?;
    let definitions = [
        statement(&[p.c_root.clone()], &[1], -p.max),
        statement(
            &[s.x.clone(), p.d_root.clone(), p.c_root.clone()],
            &[1, 1, -1],
            0,
        ),
        statement(&[s.z.clone(), p.d_root.clone()], &[1, 1], 0),
    ];
    for (s, proof) in definitions.iter().zip(&p.relations) {
        linear::verify(b, s, proof)?;
    }
    let (mut ctx, point) = hit_context(b, s, &p.c_root, &p.d_root, p.max, p.hit)?;
    whir_verify(
        b,
        DataKind::Dynamic,
        &s.x,
        &point,
        &signed(p.max),
        &p.hit_open,
        &mut ctx,
    )
    .map_err(|_| "hit")?;
    Ok(())
}

#[cfg(test)]
mod tamper_tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    #[test]
    fn rejects_wrong_max_and_hit() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let x: Vec<_> = (0..256).map(|i| i as i64 - 128).collect();
        let (_, z) = compute(&x).unwrap();
        let xs: Vec<_> = x.iter().map(|v| signed(*v)).collect();
        let zs: Vec<_> = z.iter().map(|v| signed(*v)).collect();
        let (xr, xd) = b.commit(&xs, &mut b.context()).unwrap();
        let (zr, zd) = b.commit(&zs, &mut b.context()).unwrap();
        let s = Statement { x: xr, z: zr };
        let d = Data { x: xd, z: zd };
        let mut p = prove(&b, &s, &d, &x).unwrap();
        assert!(verify(&b, &s, &p).is_ok());
        p.max -= 1;
        assert!(verify(&b, &s, &p).is_err());
        p.max += 1;
        p.hit = 0;
        assert!(verify(&b, &s, &p).is_err());
    }
}
