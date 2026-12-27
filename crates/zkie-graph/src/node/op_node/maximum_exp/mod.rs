//! Linked max, rescale and table lookup for 256 unmasked values.
//! Includes a constrained zero-tail branch; no mask or complete Model.
use crate::{node::op_node::exp_tail as exp, node::op_node::maximum as max};
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
fn signed(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
pub struct Statement {
    pub x: Commitment,
    pub t: Commitment,
    pub table: Commitment,
}
pub struct Data {
    pub x: ProverData,
    pub t: ProverData,
    pub table: ProverData,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    z: Commitment,
    max: max::Proof,
    exp: exp::Proof,
}
pub fn compute(x: &[i64], table: &[u64]) -> Result<(i64, Vec<u64>), &'static str> {
    let (c, z) = max::compute(x)?;
    Ok((c, exp::compute(&z, table)?))
}
pub fn prove(
    b: &Backend,
    s: &Statement,
    d: &Data,
    x: &[i64],
    table: &[u64],
) -> Result<Proof, &'static str> {
    let (_, z) = max::compute(x)?;
    // Check the configured domain before doing expensive proving work.
    exp::compute(&z, table)?;
    let zs: Vec<_> = z.iter().map(|v| signed(*v)).collect();
    let (z_root, z_data) = b
        .commit(&zs, &mut b.context())
        .map_err(|_| "z commitment")?;
    let max_statement = max::Statement {
        x: s.x.clone(),
        z: z_root.clone(),
    };
    let max_data = max::Data {
        x: d.x.clone(),
        z: z_data.clone(),
    };
    let max = max::prove(b, &max_statement, &max_data, x)?;
    let exp_statement = exp::Statement {
        z: z_root.clone(),
        t: s.t.clone(),
        table: s.table.clone(),
    };
    let exp_data = exp::Data {
        z: z_data,
        t: d.t.clone(),
        table: d.table.clone(),
    };
    let exp = exp::prove(b, &exp_statement, &exp_data, &z, table)?;
    Ok(Proof {
        z: z_root,
        max,
        exp,
    })
}
/// Prepared roots allow an enclosing Model to bind its whole statement
/// before deriving any per-component challenges.
pub fn prove_prepared(
    b: &Backend,
    s: &Statement,
    d: &Data,
    x: &[i64],
    table: &[u64],
    z_root: &Commitment,
    z_data: &ProverData,
    c_root: &Commitment,
    c_data: &ProverData,
    max_witness: &max::Witness,
    exp_witness: &exp::Witness,
) -> Result<Proof, &'static str> {
    let max_statement = max::Statement {
        x: s.x.clone(),
        z: z_root.clone(),
    };
    let max_data = max::Data {
        x: d.x.clone(),
        z: z_data.clone(),
    };
    let max = max::prove_prepared(b, &max_statement, &max_data, x, c_root, c_data, max_witness)?;
    let exp_statement = exp::Statement {
        z: z_root.clone(),
        t: s.t.clone(),
        table: s.table.clone(),
    };
    let exp_data = exp::Data {
        z: z_data.clone(),
        t: d.t.clone(),
        table: d.table.clone(),
    };
    let exp = exp::prove_prepared(b, &exp_statement, &exp_data, table, exp_witness)?;
    Ok(Proof {
        z: z_root.clone(),
        max,
        exp,
    })
}
pub fn verify_prepared(
    b: &Backend,
    s: &Statement,
    z_root: &Commitment,
    c_root: &Commitment,
    p: &Proof,
) -> Result<(), &'static str> {
    if &p.z != z_root {
        return Err("Z root");
    }
    max::verify_with_c(
        b,
        &max::Statement {
            x: s.x.clone(),
            z: z_root.clone(),
        },
        c_root,
        &p.max,
    )?;
    exp::verify(
        b,
        &exp::Statement {
            z: z_root.clone(),
            t: s.t.clone(),
            table: s.table.clone(),
        },
        &p.exp,
    )
}
pub fn verify(b: &Backend, s: &Statement, p: &Proof) -> Result<(), &'static str> {
    max::verify(
        b,
        &max::Statement {
            x: s.x.clone(),
            z: p.z.clone(),
        },
        &p.max,
    )?;
    exp::verify(
        b,
        &exp::Statement {
            z: p.z.clone(),
            t: s.t.clone(),
            table: s.table.clone(),
        },
        &p.exp,
    )
}
