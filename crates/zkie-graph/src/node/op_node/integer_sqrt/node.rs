use crate::node::support::*;

/// Bounded integer floor-root relation; input and output are authenticated at
/// the routed point. Its component ranges are narrower than general LayerNorm.
pub struct ISqrt {
    pub out: Slot,
    pub input: Slot,
    pub input_bits: u8,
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
        Some(if self.input_bits == 40 {
            b"isqrt-root-implied-square-v3"
        } else {
            b"isqrt-configured-root-implied-square-v3"
        })
    }
    fn bind(&self, c: &mut Context) {
        if self.input_bits == 40 {
            c.append(b"node-type", b"isqrt-root-implied-square-v3");
        } else {
            c.append(b"node-type", b"isqrt-configured-root-implied-square-v3");
            c.append(b"sqrt-bits", &[self.input_bits]);
        }
    }
    fn numeric_configuration(&self) -> Vec<u8> {
        if self.input_bits == 40 {
            Vec::new()
        } else {
            vec![self.input_bits]
        }
    }
    fn infer_numeric_bounds(
        &self,
        inputs: &[crate::numeric::bounds::Bound],
        same: bool,
    ) -> Result<crate::numeric::bounds::Bound, &'static str> {
        if self.input_bits == 40 {
            return crate::numeric::bounds::infer(b"isqrt-bounded-research-v1", inputs, same);
        }
        use crate::numeric::bounds::{validate_inputs, validate_output, Bound};
        crate::node::op_node::integer_sqrt::ranges(self.input_bits)?;
        validate_inputs(inputs, same)?;
        if inputs.len() != 1 || inputs[0].frac % 2 != 0 {
            return Err("sqrt precision");
        }
        let a = inputs[0];
        let lo = a.lo.max(0);
        let hi = a.hi;
        if lo > hi || hi >= (1i128 << self.input_bits) {
            return Err("sqrt domain");
        }
        let root = |x: i128| {
            let (mut l, mut h) = (0i128, 1i128 << (self.input_bits / 2));
            while l + 1 < h {
                let m = (l + h) / 2;
                if m * m <= x {
                    l = m;
                } else {
                    h = m;
                }
            }
            l
        };
        validate_output(Bound {
            lo: root(lo),
            hi: root(hi),
            frac: a.frac / 2,
        })
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
        let x: Vec<_> = s
            .input(self.input)?
            .iter()
            .copied()
            .map(to_signed)
            .collect();
        let w = crate::node::op_node::integer_sqrt::compute_with_bits(&x, self.input_bits)?;
        let output = w.columns[crate::node::op_node::integer_sqrt::ROOT_COLUMN]
            .iter()
            .copied()
            .map(signed_field)
            .collect();
        let ranges = crate::node::op_node::integer_sqrt::ranges(self.input_bits)?
            .into_iter()
            .filter(|(i, _, _)| *i != zkie_core::protocols::division::integer_sqrt::S2)
            .collect();
        s.remember_witness(
            self.out,
            zkie_core::pcs::witness::IntegerColumns {
                range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
                columns: w.columns,
                ranges,
            },
        )?;
        s.output(self.out, output)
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
        let w = crate::node::op_node::integer_sqrt::compute_with_bits(&x, self.input_bits)?;
        if y != w.columns[crate::node::op_node::integer_sqrt::ROOT_COLUMN]
            .iter()
            .copied()
            .map(signed_field)
            .collect::<Vec<_>>()
        {
            return Err("sqrt compute");
        }
        let b = s.backend;
        let (roots, data) = if let Some(source) = s.witness_source(self.out)? {
            crate::node::op_node::integer_sqrt::commit_witness_named(b, &w, &source)?
        } else {
            crate::node::op_node::integer_sqrt::commit_witness(b, &w)?
        };
        let component = crate::node::op_node::integer_sqrt::prove_with_bits(
            b,
            &roots,
            &data,
            &w,
            self.input_bits,
        )?;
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
        crate::node::op_node::integer_sqrt::verify_with_bits(
            b,
            &p.roots,
            &p.component,
            self.input_bits,
        )?;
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
