//! Exact field-linear tensor relation y = left + factor * right.
//! Integer ranges and absence of wrap are separate caller obligations.
use crate::node::support::*;

pub struct WeightedAdd {
    pub out: Slot,
    pub left: Slot,
    pub right: Slot,
    pub factor: u64,
}
impl Relation for WeightedAdd {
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
        Some(b"weighted-add-v1")
    }
    fn numeric_configuration(&self) -> Vec<u8> {
        self.factor.to_le_bytes().to_vec()
    }
    fn bind(&self, ctx: &mut Context) {
        ctx.append(b"node-type", b"weighted-add-v1");
        ctx.append(b"factor", &self.factor.to_le_bytes());
    }
    fn infer_numeric_bounds(
        &self,
        inputs: &[crate::numeric::bounds::Bound],
        same_input: bool,
    ) -> Result<crate::numeric::bounds::Bound, &'static str> {
        use crate::numeric::bounds::{validate_inputs, validate_output, Bound};
        validate_inputs(inputs, same_input)?;
        if inputs.len() != 2
            || inputs[0].frac != inputs[1].frac
            || self.factor == 0
            || self.factor > i64::MAX as u64
        {
            return Err("weighted add configuration");
        }
        let factor = i128::from(self.factor);
        let lo = inputs[1]
            .lo
            .checked_mul(factor)
            .and_then(|v| v.checked_add(inputs[0].lo))
            .ok_or("weighted add bounds")?;
        let hi = inputs[1]
            .hi
            .checked_mul(factor)
            .and_then(|v| v.checked_add(inputs[0].hi))
            .ok_or("weighted add bounds")?;
        validate_output(Bound {
            lo,
            hi,
            frac: inputs[0].frac,
        })
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
        if self.factor == 0 || self.factor > i64::MAX as u64 {
            return Err("weighted add factor");
        }
        let a = s.input(self.left)?;
        let b = s.input(self.right)?;
        if a.len() != b.len() {
            return Err("weighted add shape");
        }
        let f = Scalar::new(self.factor);
        s.output(
            self.out,
            a.iter().zip(b).map(|(x, y)| *x + f * *y).collect(),
        )
    }
    fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str> {
        let claim = s.take(self.out)?;
        let a = eval(s.table(self.left)?, &claim.point)?;
        let b = eval(s.table(self.right)?, &claim.point)?;
        self.apply(s, claim, a, b)?;
        Ok(Rc::new((a, b)))
    }
    fn verify(&self, s: &mut State<'_>, proof: &dyn Any) -> Result<(), &'static str> {
        let &(a, b) = proof
            .downcast_ref::<(Scalar, Scalar)>()
            .ok_or("weighted add proof")?;
        let claim = s.take(self.out)?;
        self.apply(s, claim, a, b)
    }
}
impl WeightedAdd {
    fn apply(&self, s: &mut State<'_>, claim: C, a: Scalar, b: Scalar) -> Result<(), &'static str> {
        if self.factor == 0 || self.factor > i64::MAX as u64 {
            return Err("weighted add factor");
        }
        if claim.value != a + Scalar::new(self.factor) * b {
            return Err("weighted add relation");
        }
        bind_pair(s.transcript()?, self.left, a);
        bind_pair(s.transcript()?, self.right, b);
        s.put(
            self.left,
            C {
                point: claim.point.clone(),
                value: a,
            },
        )?;
        s.put(
            self.right,
            C {
                point: claim.point,
                value: b,
            },
        )
    }
}
