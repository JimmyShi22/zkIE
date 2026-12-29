use crate::node::data_node::GraphBoundary;
use crate::node::support::*;
use zkie_core::protocols::division::constant_floor::{self as core, Config};

/// Euclidean floor division by a fixed power of two.
pub struct ConstantFloor {
    pub out: Slot,
    pub numerator: Slot,
    pub config: Config,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct ConstantFloorProof {
    roots: core::Roots,
    component: core::Proof,
    numerator_open: Opening,
    output_open: Opening,
    numerator_value: Scalar,
}
impl Relation for ConstantFloor {
    fn infer_numeric_bounds(
        &self,
        inputs: &[crate::numeric::bounds::Bound],
        same: bool,
    ) -> Result<crate::numeric::bounds::Bound, &'static str> {
        use crate::numeric::bounds::{validate_inputs, validate_output, Bound};
        validate_inputs(inputs, same)?;
        self.config.validate()?;
        if inputs.len() != 1 {
            return Err("constant floor inputs");
        }
        let a = inputs[0];
        let c = self.config;
        let nhi = i128::from(c.numerator_min) + (1i128 << c.numerator_bits) - 1;
        if a.lo < i128::from(c.numerator_min) || a.hi > nhi {
            return Err("constant floor numerator range");
        }
        let d = 1i128 << c.shift;
        let lo = (a.lo + i128::from(c.offset)).div_euclid(d);
        let hi = (a.hi + i128::from(c.offset)).div_euclid(d);
        let qhi = i128::from(c.quotient_min) + (1i128 << c.quotient_bits) - 1;
        if lo < i128::from(c.quotient_min) || hi > qhi {
            return Err("constant floor quotient range");
        }
        validate_output(Bound {
            lo,
            hi,
            frac: a
                .frac
                .checked_sub(c.shift)
                .ok_or("constant floor precision")?,
        })
    }
    fn kind(&self) -> NodeKind {
        NodeKind::Op
    }
    fn output(&self) -> Slot {
        self.out
    }
    fn inputs(&self) -> Vec<Slot> {
        vec![self.numerator]
    }
    fn numeric_version(&self) -> Option<&'static [u8]> {
        Some(b"rescale-pow2-offset-v2")
    }
    fn numeric_configuration(&self) -> Vec<u8> {
        let c = self.config;
        let mut v = vec![
            c.shift,
            c.numerator_bits,
            c.quotient_bits,
            c.range_strategy as u8,
        ];
        v.extend(c.offset.to_le_bytes());
        v.extend(c.numerator_min.to_le_bytes());
        v.extend(c.quotient_min.to_le_bytes());
        v
    }
    fn bind(&self, c: &mut Context) {
        c.append(b"node-type", b"rescale-pow2-offset-v2");
        c.append(b"config", &self.numeric_configuration());
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
        let n: Vec<_> = s
            .input(self.numerator)?
            .iter()
            .copied()
            .map(to_signed)
            .collect();
        let w = core::compute(&n, self.config)?;
        let output = w.quotient.iter().copied().map(signed_field).collect();
        s.remember_witness(self.out, w.into_prepared(self.config)?)?;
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
        let w = core::compute(&n, self.config)?;
        if s.table(self.out)?
            != w.quotient
                .iter()
                .copied()
                .map(signed_field)
                .collect::<Vec<_>>()
        {
            return Err("constant floor output");
        }
        let b = s.backend;
        let (roots, data) = if let Some(source) = s.witness_source(self.out)? {
            core::commit_named(b, &w, &source)?
        } else {
            core::commit(b, &w)?
        };
        let component = core::prove_named(
            &GraphBoundary,
            b,
            self.config,
            &roots,
            &data,
            &w,
            s.witness_source(self.out)?
                .as_deref()
                .unwrap_or(b"standalone-rescale"),
        )?;
        let ctx = s.transcript()?;
        for root in [&roots.numerator, &roots.quotient] {
            b.bind_commitment(root, ctx).map_err(|_| "bind")?;
        }
        let (output_open, ov) = crate::node::data_node::whir_open(
            b,
            DataKind::Dynamic,
            &roots.quotient,
            data.quotient.clone(),
            &claim.point,
            ctx,
        )?;
        if ov != claim.value {
            return Err("output claim");
        }
        let (numerator_open, numerator_value) = crate::node::data_node::whir_open(
            b,
            DataKind::Dynamic,
            &roots.numerator,
            data.numerator.clone(),
            &claim.point,
            ctx,
        )?;
        s.put(
            self.numerator,
            C {
                point: claim.point,
                value: numerator_value,
            },
        )?;
        Ok(Rc::new(ConstantFloorProof {
            roots,
            component,
            numerator_open,
            output_open,
            numerator_value,
        }))
    }
    fn verify(&self, s: &mut State<'_>, proof: &dyn Any) -> Result<(), &'static str> {
        let p = proof
            .downcast_ref::<ConstantFloorProof>()
            .ok_or("constant floor proof")?;
        let claim = s.take(self.out)?;
        let b = s.backend;
        core::verify_named(
            &GraphBoundary,
            b,
            self.config,
            &p.roots,
            &p.component,
            s.witness_source(self.out)?
                .as_deref()
                .unwrap_or(b"standalone-rescale"),
        )?;
        let ctx = s.transcript()?;
        for root in [&p.roots.numerator, &p.roots.quotient] {
            b.bind_commitment(root, ctx).map_err(|_| "bind")?;
        }
        crate::node::data_node::whir_verify(
            b,
            DataKind::Dynamic,
            &p.roots.quotient,
            &claim.point,
            &claim.value,
            &p.output_open,
            ctx,
        )?;
        crate::node::data_node::whir_verify(
            b,
            DataKind::Dynamic,
            &p.roots.numerator,
            &claim.point,
            &p.numerator_value,
            &p.numerator_open,
            ctx,
        )?;
        s.put(
            self.numerator,
            C {
                point: claim.point,
                value: p.numerator_value,
            },
        )
    }
}
