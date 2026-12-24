use crate::node::support::*;

/// Bounded integer floor-root relation; input and output are authenticated at
/// the routed point. Its component ranges are narrower than general LayerNorm.
pub struct ISqrt {
    pub out: Slot,
    pub input: Slot,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct ISqrtProof {
    roots: crate::node::op_node::integer_sqrt::Roots,
    component: crate::node::op_node::integer_sqrt::Proof,
    input_open: Opening,
    output_open: Opening,
    input_value: Scalar,
}
impl Relation for ISqrt {
    fn kind(&self) -> NodeKind {
        NodeKind::Op
    }
    fn output(&self) -> Slot {
        self.out
    }
    fn inputs(&self) -> Vec<Slot> {
        vec![self.input]
    }
    fn numeric_version(&self) -> Option<&'static [u8]> {
        Some(b"isqrt-bounded-research-v1")
    }
    fn bind(&self, c: &mut Context) {
        c.append(b"node-type", b"isqrt-bounded-research-v1");
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
        let x: Vec<_> = s
            .input(self.input)?
            .iter()
            .copied()
            .map(to_signed)
            .collect();
        let w = crate::node::op_node::integer_sqrt::compute(&x)?;
        s.output(
            self.out,
            w.columns[crate::node::op_node::integer_sqrt::ROOT_COLUMN]
                .iter()
                .copied()
                .map(signed_field)
                .collect(),
        )
    }
    fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str> {
        let claim = s.take(self.out)?;
        let x: Vec<_> = s
            .table(self.input)?
            .iter()
            .copied()
            .map(to_signed)
            .collect();
        let y = s.table(self.out)?.to_vec();
        let w = crate::node::op_node::integer_sqrt::compute(&x)?;
        if y != w.columns[crate::node::op_node::integer_sqrt::ROOT_COLUMN]
            .iter()
            .copied()
            .map(signed_field)
            .collect::<Vec<_>>()
        {
            return Err("sqrt compute");
        }
        let b = s.backend;
        let (roots, data) = crate::node::op_node::integer_sqrt::commit_witness(b, &w)?;
        let component = crate::node::op_node::integer_sqrt::prove(b, &roots, &data, &w)?;
        let ri = crate::node::op_node::integer_sqrt::RADICAND_COLUMN;
        let ro = crate::node::op_node::integer_sqrt::ROOT_COLUMN;
        let ctx = s.transcript()?;
        b.bind_commitment(&roots.columns[ri], ctx)
            .map_err(|_| "bind")?;
        b.bind_commitment(&roots.columns[ro], ctx)
            .map_err(|_| "bind")?;
        let (output_open, ov) = crate::node::data_node::whir_open(
            b,
            DataKind::Dynamic,
            &roots.columns[ro],
            data.columns[ro].clone(),
            &claim.point,
            ctx,
        )?;
        if ov != claim.value {
            return Err("output claim");
        }
        let (input_open, input_value) = crate::node::data_node::whir_open(
            b,
            DataKind::Dynamic,
            &roots.columns[ri],
            data.columns[ri].clone(),
            &claim.point,
            ctx,
        )?;
        s.put(
            self.input,
            C {
                point: claim.point,
                value: input_value,
            },
        )?;
        Ok(Rc::new(ISqrtProof {
            roots,
            component,
            input_open,
            output_open,
            input_value,
        }))
    }
    fn verify(&self, s: &mut State<'_>, proof: &dyn Any) -> Result<(), &'static str> {
        let p = proof.downcast_ref::<ISqrtProof>().ok_or("sqrt proof")?;
        let claim = s.take(self.out)?;
        let b = s.backend;
        crate::node::op_node::integer_sqrt::verify(b, &p.roots, &p.component)?;
        let ri = crate::node::op_node::integer_sqrt::RADICAND_COLUMN;
        let ro = crate::node::op_node::integer_sqrt::ROOT_COLUMN;
        let ctx = s.transcript()?;
        b.bind_commitment(&p.roots.columns[ri], ctx)
            .map_err(|_| "bind")?;
        b.bind_commitment(&p.roots.columns[ro], ctx)
            .map_err(|_| "bind")?;
        crate::node::data_node::whir_verify(
            b,
            DataKind::Dynamic,
            &p.roots.columns[ro],
            &claim.point,
            &claim.value,
            &p.output_open,
            ctx,
        )?;
        crate::node::data_node::whir_verify(
            b,
            DataKind::Dynamic,
            &p.roots.columns[ri],
            &claim.point,
            &p.input_value,
            &p.input_open,
            ctx,
        )?;
        s.put(
            self.input,
            C {
                point: claim.point,
                value: p.input_value,
            },
        )
    }
}
