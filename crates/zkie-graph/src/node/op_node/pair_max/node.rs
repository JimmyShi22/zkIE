use crate::node::support::*;

/// Signed lane-wise maximum within the component's fixed integer range.
pub struct PairMax {
    pub out: Slot,
    pub left: Slot,
    pub right: Slot,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct PairMaxProof {
    roots: crate::node::op_node::pair_max::Roots,
    component: crate::node::op_node::pair_max::Proof,
    left_open: Opening,
    right_open: Opening,
    output_open: Opening,
    left_value: Scalar,
    right_value: Scalar,
}
impl Relation for PairMax {
    fn infer_numeric_bounds(
        &self,
        inputs: &[crate::numeric::bounds::Bound],
        same_input: bool,
    ) -> Result<crate::numeric::bounds::Bound, &'static str> {
        use crate::numeric::bounds::{validate_inputs, validate_output, Bound};
        validate_inputs(inputs, same_input)?;
        let a = *inputs.first().ok_or("input metadata")?;
        let b = *inputs.get(1).ok_or("input metadata")?;
        if a.frac != b.frac {
            return Err("max precision");
        }
        validate_output(Bound {
            lo: a.lo.max(b.lo),
            hi: a.hi.max(b.hi),
            frac: a.frac,
        })
    }

    fn kind(&self) -> NodeKind {
        NodeKind::Op
    }
    fn output(&self) -> Slot {
        self.out
    }
    fn inputs(&self) -> Vec<Slot> {
        vec![self.left, self.right]
    }
    fn numeric_version(&self) -> Option<&'static [u8]> {
        Some(b"pair-max-bounded-research-v1")
    }
    fn bind(&self, c: &mut Context) {
        c.append(b"node-type", b"pair-max-bounded-research-v1");
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
        let a: Vec<_> = s.input(self.left)?.iter().copied().map(to_signed).collect();
        let b: Vec<_> = s
            .input(self.right)?
            .iter()
            .copied()
            .map(to_signed)
            .collect();
        let w = crate::node::op_node::pair_max::compute(&a, &b)?;
        s.output(
            self.out,
            w.columns[crate::node::op_node::pair_max::OUTPUT]
                .iter()
                .copied()
                .map(signed_field)
                .collect(),
        )
    }
    fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str> {
        let claim = s.take(self.out)?;
        let a: Vec<_> = s.table(self.left)?.iter().copied().map(to_signed).collect();
        let c: Vec<_> = s
            .table(self.right)?
            .iter()
            .copied()
            .map(to_signed)
            .collect();
        let y = s.table(self.out)?.to_vec();
        let w = crate::node::op_node::pair_max::compute(&a, &c)?;
        if y != w.columns[crate::node::op_node::pair_max::OUTPUT]
            .iter()
            .copied()
            .map(signed_field)
            .collect::<Vec<_>>()
        {
            return Err("maximum compute");
        }
        let b = s.backend;
        let (roots, data) = crate::node::op_node::pair_max::commit_witness(b, &w)?;
        let component = crate::node::op_node::pair_max::prove(b, &roots, &data, &w)?;
        let ai = crate::node::op_node::pair_max::LEFT;
        let ci = crate::node::op_node::pair_max::RIGHT;
        let yi = crate::node::op_node::pair_max::OUTPUT;
        let ctx = s.transcript()?;
        for i in [ai, ci, yi] {
            b.bind_commitment(&roots.columns[i], ctx)
                .map_err(|_| "bind")?;
        }
        let (output_open, ov) = crate::node::data_node::whir_open(
            b,
            DataKind::Dynamic,
            &roots.columns[yi],
            data.columns[yi].clone(),
            &claim.point,
            ctx,
        )?;
        if ov != claim.value {
            return Err("output claim");
        }
        let (left_open, left_value) = crate::node::data_node::whir_open(
            b,
            DataKind::Dynamic,
            &roots.columns[ai],
            data.columns[ai].clone(),
            &claim.point,
            ctx,
        )?;
        let (right_open, right_value) = crate::node::data_node::whir_open(
            b,
            DataKind::Dynamic,
            &roots.columns[ci],
            data.columns[ci].clone(),
            &claim.point,
            ctx,
        )?;
        s.put(
            self.left,
            C {
                point: claim.point.clone(),
                value: left_value,
            },
        )?;
        s.put(
            self.right,
            C {
                point: claim.point,
                value: right_value,
            },
        )?;
        Ok(Rc::new(PairMaxProof {
            roots,
            component,
            left_open,
            right_open,
            output_open,
            left_value,
            right_value,
        }))
    }
    fn verify(&self, s: &mut State<'_>, proof: &dyn Any) -> Result<(), &'static str> {
        let p = proof
            .downcast_ref::<PairMaxProof>()
            .ok_or("maximum proof")?;
        let claim = s.take(self.out)?;
        let b = s.backend;
        crate::node::op_node::pair_max::verify(b, &p.roots, &p.component)?;
        let ai = crate::node::op_node::pair_max::LEFT;
        let ci = crate::node::op_node::pair_max::RIGHT;
        let yi = crate::node::op_node::pair_max::OUTPUT;
        let ctx = s.transcript()?;
        for i in [ai, ci, yi] {
            b.bind_commitment(&p.roots.columns[i], ctx)
                .map_err(|_| "bind")?;
        }
        crate::node::data_node::whir_verify(
            b,
            DataKind::Dynamic,
            &p.roots.columns[yi],
            &claim.point,
            &claim.value,
            &p.output_open,
            ctx,
        )?;
        crate::node::data_node::whir_verify(
            b,
            DataKind::Dynamic,
            &p.roots.columns[ai],
            &claim.point,
            &p.left_value,
            &p.left_open,
            ctx,
        )?;
        crate::node::data_node::whir_verify(
            b,
            DataKind::Dynamic,
            &p.roots.columns[ci],
            &claim.point,
            &p.right_value,
            &p.right_open,
            ctx,
        )?;
        s.put(
            self.left,
            C {
                point: claim.point.clone(),
                value: p.left_value,
            },
        )?;
        s.put(
            self.right,
            C {
                point: claim.point,
                value: p.right_value,
            },
        )
    }
}
