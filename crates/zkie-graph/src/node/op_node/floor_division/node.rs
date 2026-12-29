use crate::node::support::*;

/// Bounded signed nearest-even integer division with positive denominator.
pub struct DivFloor {
    pub out: Slot,
    pub numerator: Slot,
    pub denominator: Slot,
    pub denominator_bits: u8,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct DivFloorProof {
    roots: crate::node::op_node::floor_division::Roots,
    component: crate::node::op_node::floor_division::Proof,
    numerator_open: Opening,
    denominator_open: Opening,
    output_open: Opening,
    numerator_value: Scalar,
    denominator_value: Scalar,
}
impl Relation for DivFloor {
    fn infer_numeric_bounds(
        &self,
        inputs: &[crate::numeric::bounds::Bound],
        same_input: bool,
    ) -> Result<crate::numeric::bounds::Bound, &'static str> {
        use crate::numeric::bounds::{validate_inputs, validate_output, Bound};
        crate::node::op_node::floor_division::ranges(self.denominator_bits)?;
        validate_inputs(inputs, same_input)?;
        if inputs.len() != 2 {
            return Err("division inputs");
        }
        let (a, d) = (inputs[0], inputs[1]);
        if d.lo < 1
            || d.hi > (1i128 << self.denominator_bits)
            || a.lo < -(1i128 << 43)
            || a.hi >= (1i128 << 43)
        {
            return Err("floor division domain");
        }
        let v = [
            a.lo.div_euclid(d.lo),
            a.lo.div_euclid(d.hi),
            a.hi.div_euclid(d.lo),
            a.hi.div_euclid(d.hi),
        ];
        let lo = *v.iter().min().ok_or("range")?;
        let hi = *v.iter().max().ok_or("range")?;
        if lo < -(1i128 << 23) || hi >= (1i128 << 23) {
            return Err("floor quotient domain");
        }
        validate_output(Bound {
            lo,
            hi,
            frac: a.frac.checked_sub(d.frac).ok_or("division precision")?,
        })
    }

    fn kind(&self) -> NodeKind {
        NodeKind::Op
    }
    fn output(&self) -> Slot {
        self.out
    }
    fn inputs(&self) -> Vec<Slot> {
        vec![self.numerator, self.denominator]
    }
    fn numeric_version(&self) -> Option<&'static [u8]> {
        Some(if self.denominator_bits == 20 {
            b"division-floor-bounded-v1"
        } else {
            b"division-floor-configured-v2"
        })
    }
    fn numeric_configuration(&self) -> Vec<u8> {
        if self.denominator_bits == 20 {
            Vec::new()
        } else {
            vec![self.denominator_bits]
        }
    }
    fn bind(&self, c: &mut Context) {
        if self.denominator_bits == 20 {
            c.append(b"node-type", b"division-floor-bounded-v1");
        } else {
            c.append(b"node-type", b"division-floor-configured-v2");
            c.append(b"denominator-bits", &[self.denominator_bits]);
        }
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
        let n: Vec<_> = s
            .input(self.numerator)?
            .iter()
            .copied()
            .map(to_signed)
            .collect();
        let d: Vec<_> = s
            .input(self.denominator)?
            .iter()
            .copied()
            .map(to_signed)
            .collect();
        let w =
            crate::node::op_node::floor_division::compute_with_bits(&n, &d, self.denominator_bits)?;
        let output = w.columns[crate::node::op_node::floor_division::QUOTIENT]
            .iter()
            .copied()
            .map(signed_field)
            .collect();
        let ranges = crate::node::op_node::floor_division::ranges(self.denominator_bits)?.to_vec();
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
        let n: Vec<_> = s
            .table(self.numerator)?
            .iter()
            .copied()
            .map(to_signed)
            .collect();
        let d: Vec<_> = s
            .table(self.denominator)?
            .iter()
            .copied()
            .map(to_signed)
            .collect();
        let y = s.table(self.out)?.to_vec();
        let w =
            crate::node::op_node::floor_division::compute_with_bits(&n, &d, self.denominator_bits)?;
        if y != w.columns[crate::node::op_node::floor_division::QUOTIENT]
            .iter()
            .copied()
            .map(signed_field)
            .collect::<Vec<_>>()
        {
            return Err("floor division compute");
        }
        let b = s.backend;
        let (roots, data) = if let Some(source) = s.witness_source(self.out)? {
            crate::node::op_node::floor_division::commit_witness_named(b, &w, &source)?
        } else {
            crate::node::op_node::floor_division::commit_witness(b, &w)?
        };
        let component = crate::node::op_node::floor_division::prove_with_bits(
            b,
            &roots,
            &data,
            &w,
            self.denominator_bits,
        )?;
        let ni = crate::node::op_node::floor_division::NUMERATOR;
        let di = crate::node::op_node::floor_division::DENOMINATOR;
        let qi = crate::node::op_node::floor_division::QUOTIENT;
        let ctx = s.transcript()?;
        for i in [ni, di, qi] {
            b.bind_commitment(&roots.columns[i], ctx)
                .map_err(|_| "bind")?;
        }
        let (output_open, ov) = crate::node::data_node::whir_open(
            b,
            DataKind::Dynamic,
            &roots.columns[qi],
            data.columns[qi].clone(),
            &claim.point,
            ctx,
        )?;
        if ov != claim.value {
            return Err("output claim");
        }
        let (numerator_open, numerator_value) = crate::node::data_node::whir_open(
            b,
            DataKind::Dynamic,
            &roots.columns[ni],
            data.columns[ni].clone(),
            &claim.point,
            ctx,
        )?;
        let (denominator_open, denominator_value) = crate::node::data_node::whir_open(
            b,
            DataKind::Dynamic,
            &roots.columns[di],
            data.columns[di].clone(),
            &claim.point,
            ctx,
        )?;
        s.put(
            self.numerator,
            C {
                point: claim.point.clone(),
                value: numerator_value,
            },
        )?;
        s.put(
            self.denominator,
            C {
                point: claim.point,
                value: denominator_value,
            },
        )?;
        Ok(Rc::new(DivFloorProof {
            roots,
            component,
            numerator_open,
            denominator_open,
            output_open,
            numerator_value,
            denominator_value,
        }))
    }
    fn verify(&self, s: &mut State<'_>, proof: &dyn Any) -> Result<(), &'static str> {
        let p = proof
            .downcast_ref::<DivFloorProof>()
            .ok_or("floor division proof")?;
        let claim = s.take(self.out)?;
        let b = s.backend;
        crate::node::op_node::floor_division::verify_with_bits(
            b,
            &p.roots,
            &p.component,
            self.denominator_bits,
        )?;
        let ni = crate::node::op_node::floor_division::NUMERATOR;
        let di = crate::node::op_node::floor_division::DENOMINATOR;
        let qi = crate::node::op_node::floor_division::QUOTIENT;
        let ctx = s.transcript()?;
        for i in [ni, di, qi] {
            b.bind_commitment(&p.roots.columns[i], ctx)
                .map_err(|_| "bind")?;
        }
        crate::node::data_node::whir_verify(
            b,
            DataKind::Dynamic,
            &p.roots.columns[qi],
            &claim.point,
            &claim.value,
            &p.output_open,
            ctx,
        )?;
        crate::node::data_node::whir_verify(
            b,
            DataKind::Dynamic,
            &p.roots.columns[ni],
            &claim.point,
            &p.numerator_value,
            &p.numerator_open,
            ctx,
        )?;
        crate::node::data_node::whir_verify(
            b,
            DataKind::Dynamic,
            &p.roots.columns[di],
            &claim.point,
            &p.denominator_value,
            &p.denominator_open,
            ctx,
        )?;
        s.put(
            self.numerator,
            C {
                point: claim.point.clone(),
                value: p.numerator_value,
            },
        )?;
        s.put(
            self.denominator,
            C {
                point: claim.point,
                value: p.denominator_value,
            },
        )
    }
}
