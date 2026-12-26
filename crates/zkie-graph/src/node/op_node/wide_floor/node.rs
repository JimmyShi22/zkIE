use crate::node::support::*;

/// Bounded signed Euclidean floor division with a positive denominator.
pub struct WideFloor {
    pub out: Slot,
    pub numerator: Slot,
    pub denominator: Slot,
    pub config: zkie_core::protocols::division::wide_floor::Config,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct WideFloorProof {
    roots: zkie_core::protocols::division::wide_floor::Roots,
    component: zkie_core::protocols::division::wide_floor::Proof,
    numerator_open: Opening,
    denominator_open: Opening,
    output_open: Opening,
    numerator_value: Scalar,
    denominator_value: Scalar,
}
impl Relation for WideFloor {
    fn infer_numeric_bounds(
        &self,
        inputs: &[crate::numeric::bounds::Bound],
        same_input: bool,
    ) -> Result<crate::numeric::bounds::Bound, &'static str> {
        use crate::numeric::bounds::{validate_inputs, validate_output, Bound};
        self.config.validate()?;
        validate_inputs(inputs, same_input)?;
        if inputs.len() != 2 {
            return Err("division inputs");
        }
        let (a, d) = (inputs[0], inputs[1]);
        let nlo = i128::from(self.config.numerator_min);
        let nhi = nlo + (1i128 << self.config.numerator_bits) - 1;
        let qlo = i128::from(self.config.quotient_min);
        let qhi = qlo + (1i128 << self.config.quotient_bits) - 1;
        if a.lo < nlo
            || a.hi > nhi
            || d.lo < i128::from(self.config.denominator_min)
            || d.hi > i128::from(self.config.denominator_max)
        {
            return Err("wide division domain");
        }
        let v = [
            a.lo.div_euclid(d.lo),
            a.lo.div_euclid(d.hi),
            a.hi.div_euclid(d.lo),
            a.hi.div_euclid(d.hi),
        ];
        let lo = *v.iter().min().ok_or("range")?;
        let hi = *v.iter().max().ok_or("range")?;
        if lo < qlo || hi > qhi {
            return Err("wide quotient domain");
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
        Some(b"wide-floor-division-v1")
    }
    fn numeric_configuration(&self) -> Vec<u8> {
        let c = self.config;
        let mut out = Vec::new();
        for v in [
            c.numerator_min,
            c.quotient_min,
            c.product_min,
            c.denominator_min,
            c.denominator_max,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&[c.numerator_bits, c.quotient_bits, c.product_bits]);
        out
    }
    fn bind(&self, c: &mut Context) {
        c.append(b"node-type", b"wide-floor-division-v1");
        c.append(b"numeric-config", &self.numeric_configuration());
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
        let w = zkie_core::protocols::division::wide_floor::compute(&n, &d, self.config)?;
        s.output(
            self.out,
            w.quotient.iter().copied().map(signed_field).collect(),
        )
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
        let w = zkie_core::protocols::division::wide_floor::compute(&n, &d, self.config)?;
        if y != w
            .quotient
            .iter()
            .copied()
            .map(signed_field)
            .collect::<Vec<_>>()
        {
            return Err("floor division compute");
        }
        let b = s.backend;
        let (roots, data) = zkie_core::protocols::division::wide_floor::commit(b, &w)?;
        let component = zkie_core::protocols::division::wide_floor::prove(
            &crate::node::data_node::GraphBoundary,
            b,
            self.config,
            &roots,
            &data,
            &w,
        )?;
        let ni = 0usize;
        let di = 1usize;
        let qi = 2usize;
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
        Ok(Rc::new(WideFloorProof {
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
            .downcast_ref::<WideFloorProof>()
            .ok_or("floor division proof")?;
        let claim = s.take(self.out)?;
        let b = s.backend;
        zkie_core::protocols::division::wide_floor::verify(
            &crate::node::data_node::GraphBoundary,
            b,
            self.config,
            &p.roots,
            &p.component,
        )?;
        let ni = 0usize;
        let di = 1usize;
        let qi = 2usize;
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
