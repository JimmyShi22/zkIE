#![cfg(feature = "legacy-research")]
//! Restricted 256-item full-row Softmax relation research proof.
//! No causal mask or complete attention Model.
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use zkie_graph::{
    node::op_node::exp_tail as tail, node::op_node::maximum as max,
    node::op_node::maximum_exp as exp, node::op_node::normalize as norm,
};
pub struct Statement {
    pub x: Commitment,
    pub y: Commitment,
    pub table: Commitment,
}
pub struct Data {
    pub x: ProverData,
    pub y: ProverData,
    pub table: ProverData,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    t: Commitment,
    exp: exp::Proof,
    norm: norm::Proof,
}
pub fn compute(x: &[i64], table: &[u64]) -> Result<Vec<i64>, &'static str> {
    let (_, t) = exp::compute(x, table)?;
    let (_, y) = norm::compute(&t)?;
    Ok(y)
}
pub fn prove(
    b: &Backend,
    s: &Statement,
    d: &Data,
    x: &[i64],
    table: &[u64],
) -> Result<Proof, &'static str> {
    let (_, t) = exp::compute(x, table)?;
    let ts: Vec<_> = t.iter().copied().map(Scalar::new).collect();
    let (t_root, t_data) = b.commit(&ts, &mut b.context()).map_err(|_| "commit T")?;
    let exp = exp::prove(
        b,
        &exp::Statement {
            x: s.x.clone(),
            t: t_root.clone(),
            table: s.table.clone(),
        },
        &exp::Data {
            x: d.x.clone(),
            t: t_data.clone(),
            table: d.table.clone(),
        },
        x,
        table,
    )?;
    let norm = norm::prove(
        b,
        &norm::Statement {
            t: t_root.clone(),
            y: s.y.clone(),
        },
        &norm::Data {
            t: t_data,
            y: d.y.clone(),
        },
        &t,
    )?;
    Ok(Proof {
        t: t_root,
        exp,
        norm,
    })
}
pub fn prove_prepared(
    b: &Backend,
    s: &Statement,
    d: &Data,
    x: &[i64],
    table: &[u64],
    t_root: &Commitment,
    t_data: &ProverData,
    z_root: &Commitment,
    z_data: &ProverData,
    c_root: &Commitment,
    c_data: &ProverData,
    max_witness: &max::Witness,
    exp_witness: &tail::Witness,
    norm_witness: &norm::Witness,
) -> Result<Proof, &'static str> {
    let exp = exp::prove_prepared(
        b,
        &exp::Statement {
            x: s.x.clone(),
            t: t_root.clone(),
            table: s.table.clone(),
        },
        &exp::Data {
            x: d.x.clone(),
            t: t_data.clone(),
            table: d.table.clone(),
        },
        x,
        table,
        z_root,
        z_data,
        c_root,
        c_data,
        max_witness,
        exp_witness,
    )?;
    let norm = norm::prove_prepared(
        b,
        &norm::Statement {
            t: t_root.clone(),
            y: s.y.clone(),
        },
        &norm::Data {
            t: t_data.clone(),
            y: d.y.clone(),
        },
        norm_witness,
    )?;
    Ok(Proof {
        t: t_root.clone(),
        exp,
        norm,
    })
}
pub fn verify_prepared(
    b: &Backend,
    s: &Statement,
    t_root: &Commitment,
    z_root: &Commitment,
    c_root: &Commitment,
    p: &Proof,
) -> Result<(), &'static str> {
    if &p.t != t_root {
        return Err("T root");
    }
    exp::verify_prepared(
        b,
        &exp::Statement {
            x: s.x.clone(),
            t: t_root.clone(),
            table: s.table.clone(),
        },
        z_root,
        c_root,
        &p.exp,
    )?;
    norm::verify(
        b,
        &norm::Statement {
            t: t_root.clone(),
            y: s.y.clone(),
        },
        &p.norm,
    )
}
pub fn verify(b: &Backend, s: &Statement, p: &Proof) -> Result<(), &'static str> {
    exp::verify(
        b,
        &exp::Statement {
            x: s.x.clone(),
            t: p.t.clone(),
            table: s.table.clone(),
        },
        &p.exp,
    )?;
    norm::verify(
        b,
        &norm::Statement {
            t: p.t.clone(),
            y: s.y.clone(),
        },
        &p.norm,
    )
}
