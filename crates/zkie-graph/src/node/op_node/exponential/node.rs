use crate::node::support::*;

/// Experimental fixed-Q8 exponential relation. The table commitment is
/// verifier-owned configuration; causal masks and maximum selection are separate.
pub struct Q8Exp {
    pub out: Slot,
    pub input: Slot,
    pub table: Commitment,
    table_slot: Option<Slot>,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct Q8ExpProof {
    pub(crate) input_root: Commitment,
    output_root: Commitment,
    input_open: Opening,
    output_open: Opening,
    input_value: Scalar,
    component: crate::node::op_node::exponential::relation::Proof,
    table_openings: Vec<(Opening, Scalar)>,
}
impl Q8Exp {
    pub fn new(backend: &Backend, out: Slot, input: Slot) -> Result<Self, &'static str> {
        let table = crate::node::op_node::exponential::relation::static_table()
            .into_iter()
            .map(Scalar::new)
            .collect::<Vec<_>>();
        let (root, _) = backend
            .commit(&table, &mut backend.context())
            .map_err(|_| "table")?;
        Ok(Self {
            out,
            input,
            table: root,
            table_slot: None,
        })
    }
    pub fn with_table_slot(mut self, slot: Slot) -> Self {
        self.table_slot = Some(slot);
        self
    }
}
impl Relation for Q8Exp {
    fn kind(&self) -> NodeKind {
        NodeKind::Op
    }
    fn output(&self) -> Slot {
        self.out
    }
    fn inputs(&self) -> Vec<Slot> {
        let mut v = vec![self.input];
        if let Some(slot) = self.table_slot {
            v.push(slot);
        }
        v
    }
    fn numeric_version(&self) -> Option<&'static [u8]> {
        Some(if self.table_slot.is_some() {
            b"exp-q8-linked-v1"
        } else {
            b"exp-q8-research-v1"
        })
    }
    fn numeric_configuration(&self) -> Vec<u8> {
        bincode::serialize(&self.table).expect("table serialization")
    }
    fn bind(&self, c: &mut Context) {
        c.append(b"node-type", b"exp-q8-research-v1");
        c.append(
            b"exp-table",
            &bincode::serialize(&self.table).expect("table serialization"),
        );
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
        let x: Vec<_> = s
            .input(self.input)?
            .iter()
            .copied()
            .map(to_signed)
            .collect();
        if let Some(slot) = self.table_slot {
            if s.input(slot)?
                != crate::node::op_node::exponential::relation::static_table()
                    .into_iter()
                    .map(Scalar::new)
                    .collect::<Vec<_>>()
            {
                return Err("exp table data");
            }
        }
        let w = crate::node::op_node::exponential::relation::prepare(
            &x,
            &crate::node::op_node::exponential::relation::static_table(),
        )?;
        s.output(self.out, w.output.into_iter().map(signed_field).collect())
    }
    fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str> {
        let claim = s.take(self.out)?;
        let x = s.table(self.input)?.to_vec();
        let y = s.table(self.out)?.to_vec();
        let ints: Vec<_> = x.iter().copied().map(to_signed).collect();
        let table = crate::node::op_node::exponential::relation::static_table();
        let w = crate::node::op_node::exponential::relation::prepare(&ints, &table)?;
        if y != w
            .output
            .iter()
            .copied()
            .map(signed_field)
            .collect::<Vec<_>>()
        {
            return Err("exp compute");
        }
        let b = s.backend;
        let (xr, xd) = b.commit(&x, &mut b.context()).map_err(|_| "input")?;
        let (yr, yd) = b.commit(&y, &mut b.context()).map_err(|_| "output")?;
        let (tr, td) = b
            .commit(
                &table.iter().copied().map(Scalar::new).collect::<Vec<_>>(),
                &mut b.context(),
            )
            .map_err(|_| "table")?;
        if tr != self.table {
            return Err("table root");
        }
        let statement = crate::node::op_node::exponential::relation::Statement {
            z: xr.clone(),
            output: yr.clone(),
            table: tr,
        };
        let data = crate::node::op_node::exponential::relation::Data {
            z: xd.clone(),
            output: yd.clone(),
            table: td,
        };
        let component =
            crate::node::op_node::exponential::relation::prove(b, &statement, &data, &table, &w)?;
        let ctx = s.transcript()?;
        b.bind_commitment(&xr, ctx).map_err(|_| "bind input")?;
        b.bind_commitment(&yr, ctx).map_err(|_| "bind output")?;
        let (output_open, output_value) =
            crate::node::data_node::whir_open(b, DataKind::Dynamic, &yr, yd, &claim.point, ctx)?;
        if output_value != claim.value {
            return Err("output claim");
        }
        let (input_open, input_value) =
            crate::node::data_node::whir_open(b, DataKind::Dynamic, &xr, xd, &claim.point, ctx)?;
        s.put(
            self.input,
            C {
                point: claim.point.clone(),
                value: input_value,
            },
        )?;
        let mut table_openings = Vec::new();
        if let Some(slot) = self.table_slot {
            table_openings.push(prove_static_port(s, slot, &self.table, &claim.point)?);
        }
        Ok(Rc::new(Q8ExpProof {
            input_root: xr,
            output_root: yr,
            input_open,
            output_open,
            input_value,
            component,
            table_openings,
        }))
    }
    fn verify(&self, s: &mut State<'_>, proof: &dyn Any) -> Result<(), &'static str> {
        let p = proof.downcast_ref::<Q8ExpProof>().ok_or("exp proof")?;
        let claim = s.take(self.out)?;
        let b = s.backend;
        let statement = crate::node::op_node::exponential::relation::Statement {
            z: p.input_root.clone(),
            output: p.output_root.clone(),
            table: self.table.clone(),
        };
        crate::node::op_node::exponential::relation::verify(b, &statement, &p.component)?;
        let ctx = s.transcript()?;
        b.bind_commitment(&p.input_root, ctx)
            .map_err(|_| "bind input")?;
        b.bind_commitment(&p.output_root, ctx)
            .map_err(|_| "bind output")?;
        crate::node::data_node::whir_verify(
            b,
            DataKind::Dynamic,
            &p.output_root,
            &claim.point,
            &claim.value,
            &p.output_open,
            ctx,
        )?;
        crate::node::data_node::whir_verify(
            b,
            DataKind::Dynamic,
            &p.input_root,
            &claim.point,
            &p.input_value,
            &p.input_open,
            ctx,
        )?;
        s.put(
            self.input,
            C {
                point: claim.point.clone(),
                value: p.input_value,
            },
        )?;
        if p.table_openings.len() != usize::from(self.table_slot.is_some()) {
            return Err("exp table openings");
        }
        if let Some(slot) = self.table_slot {
            verify_static_port(s, slot, &self.table, &claim.point, &p.table_openings[0])?;
        }
        Ok(())
    }
}
