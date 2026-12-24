use crate::node::support::*;

pub(crate) fn prove_static_port(
    s: &mut State<'_>,
    slot: Slot,
    root: &Commitment,
    point: &Vec<Scalar>,
) -> Result<(Opening, Scalar), &'static str> {
    if s.roots.get(&slot) != Some(root) {
        return Err("static table root");
    }
    let data = s
        .witness
        .as_ref()
        .and_then(|w| w.openings.get(&slot))
        .cloned()
        .ok_or("static table witness")?;
    let b = s.backend;
    let ctx = s.transcript()?;
    b.bind_commitment(root, ctx)
        .map_err(|_| "bind static table")?;
    let (opening, value) =
        crate::node::data_node::whir_open(b, DataKind::Static, root, data, point, ctx)?;
    s.put(
        slot,
        C {
            point: point.to_vec(),
            value,
        },
    )?;
    Ok((opening, value))
}
pub(crate) fn verify_static_port(
    s: &mut State<'_>,
    slot: Slot,
    root: &Commitment,
    point: &Vec<Scalar>,
    opening: &(Opening, Scalar),
) -> Result<(), &'static str> {
    if s.roots.get(&slot) != Some(root) {
        return Err("static table root");
    }
    let b = s.backend;
    let ctx = s.transcript()?;
    b.bind_commitment(root, ctx)
        .map_err(|_| "bind static table")?;
    crate::node::data_node::whir_verify(
        b,
        DataKind::Static,
        root,
        point,
        &opening.1,
        &opening.0,
        ctx,
    )?;
    s.put(
        slot,
        C {
            point: point.to_vec(),
            value: opening.1,
        },
    )
}
