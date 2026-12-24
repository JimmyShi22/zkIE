use crate::node::support::*;

/// Experimental fixed-Q8 GELU graph relation. The two table commitments are
/// verifier-owned node configuration. This does not establish whole-model bounds.
pub struct Gelu {
    pub out: Slot,
    pub input: Slot,
    pub table_a: Commitment,
    pub table_b: Commitment,
    table_slots: Option<(Slot, Slot)>,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct GeluProof {
    input_root: Commitment,
    pub(crate) output_root: Commitment,
    input_open: Opening,
    output_open: Opening,
    input_value: Scalar,
    component: crate::node::op_node::gelu::relation::Proof,
    table_openings: Vec<(Opening, Scalar)>,
}
pub(crate) fn signed_field(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
pub(crate) fn to_signed(v: Scalar) -> i64 {
    use p3_field::PrimeField64;
    let n = v.as_canonical_u64();
    const P: u64 = 18446744069414584321;
    if n > P / 2 {
        (i128::from(n) - i128::from(P)) as i64
    } else {
        n as i64
    }
}
impl Gelu {
    pub fn new(backend: &Backend, out: Slot, input: Slot) -> Result<Self, &'static str> {
        let (a, b) = crate::node::op_node::gelu::relation::tables();
        let commit = |v: Vec<i64>| {
            backend
                .commit(
                    &v.into_iter().map(signed_field).collect::<Vec<_>>(),
                    &mut backend.context(),
                )
                .map_err(|_| "table commitment")
        };
        Ok(Self {
            out,
            input,
            table_a: commit(a)?.0,
            table_b: commit(b)?.0,
            table_slots: None,
        })
    }
    pub fn with_table_slots(mut self, a: Slot, b: Slot) -> Self {
        self.table_slots = Some((a, b));
        self
    }
}
impl Relation for Gelu {
    fn kind(&self) -> NodeKind {
        NodeKind::Op
    }
    fn output(&self) -> Slot {
        self.out
    }
    fn inputs(&self) -> Vec<Slot> {
        let mut v = vec![self.input];
        if let Some((a, b)) = self.table_slots {
            v.extend([a, b]);
        }
        v
    }
    fn numeric_version(&self) -> Option<&'static [u8]> {
        Some(if self.table_slots.is_some() {
            b"gelu-q8-linked-v1"
        } else {
            b"gelu-q8-research-v1"
        })
    }
    fn numeric_configuration(&self) -> Vec<u8> {
        bincode::serialize(&(self.table_a.clone(), self.table_b.clone()))
            .expect("table serialization")
    }
    fn bind(&self, c: &mut Context) {
        c.append(b"node-type", b"gelu-q8-research-v1");
        c.append(
            b"gelu-table-a",
            &bincode::serialize(&self.table_a).expect("table serialization"),
        );
        c.append(
            b"gelu-table-b",
            &bincode::serialize(&self.table_b).expect("table serialization"),
        );
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
        let x: Vec<_> = s
            .input(self.input)?
            .iter()
            .copied()
            .map(to_signed)
            .collect();
        if let Some((a, b)) = self.table_slots {
            let (ta, tb) = crate::node::op_node::gelu::relation::tables();
            if s.input(a)? != ta.into_iter().map(signed_field).collect::<Vec<_>>()
                || s.input(b)? != tb.into_iter().map(signed_field).collect::<Vec<_>>()
            {
                return Err("gelu table data");
            }
        }
        let w = crate::node::op_node::gelu::relation::prepare(&x)?;
        s.output(self.out, w.output.into_iter().map(signed_field).collect())
    }
    fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str> {
        let claim = s.take(self.out)?;
        let x = s.table(self.input)?.to_vec();
        let y = s.table(self.out)?.to_vec();
        let ints: Vec<_> = x.iter().copied().map(to_signed).collect();
        let w = crate::node::op_node::gelu::relation::prepare(&ints)?;
        if y != w
            .output
            .iter()
            .copied()
            .map(signed_field)
            .collect::<Vec<_>>()
        {
            return Err("gelu compute");
        }
        let b = s.backend;
        let (xr, xd) = b.commit(&x, &mut b.context()).map_err(|_| "input commit")?;
        let (yr, yd) = b
            .commit(&y, &mut b.context())
            .map_err(|_| "output commit")?;
        let (a, t) = crate::node::op_node::gelu::relation::tables();
        let (ar, ad) = b
            .commit(
                &a.into_iter().map(signed_field).collect::<Vec<_>>(),
                &mut b.context(),
            )
            .map_err(|_| "table")?;
        let (tr, td) = b
            .commit(
                &t.into_iter().map(signed_field).collect::<Vec<_>>(),
                &mut b.context(),
            )
            .map_err(|_| "table")?;
        if ar != self.table_a || tr != self.table_b {
            return Err("table root");
        }
        let statement = crate::node::op_node::gelu::relation::Statement {
            x: xr.clone(),
            y: yr.clone(),
            table_a: ar,
            table_b: tr,
        };
        let data = crate::node::op_node::gelu::relation::Data {
            x: xd.clone(),
            y: yd.clone(),
            table_a: ad,
            table_b: td,
        };
        let component =
            crate::node::op_node::gelu::relation::prove(b, &statement, &data, &ints, &w)?;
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
        if let Some((a, b)) = self.table_slots {
            table_openings.push(prove_static_port(s, a, &self.table_a, &claim.point)?);
            table_openings.push(prove_static_port(s, b, &self.table_b, &claim.point)?);
        }
        Ok(Rc::new(GeluProof {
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
        let p = proof.downcast_ref::<GeluProof>().ok_or("gelu proof")?;
        let claim = s.take(self.out)?;
        let b = s.backend;
        let statement = crate::node::op_node::gelu::relation::Statement {
            x: p.input_root.clone(),
            y: p.output_root.clone(),
            table_a: self.table_a.clone(),
            table_b: self.table_b.clone(),
        };
        crate::node::op_node::gelu::relation::verify(b, &statement, &p.component)?;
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
        let slots = self
            .table_slots
            .map(|(a, b)| vec![(a, &self.table_a), (b, &self.table_b)])
            .unwrap_or_default();
        if slots.len() != p.table_openings.len() {
            return Err("gelu table openings");
        }
        for ((slot, root), opening) in slots.into_iter().zip(&p.table_openings) {
            verify_static_port(s, slot, root, &claim.point, opening)?;
        }
        Ok(())
    }
}
