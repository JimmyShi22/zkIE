use crate::node::support::*;

/// Exact elementwise subtraction in Goldilocks. This is a field relation;
/// signed interpretation, integer range and absence of wraparound require
/// separate authenticated checks and are not established by this node.
pub struct Sub {
    pub out: Slot,
    pub left: Slot,
    pub right: Slot,
}
impl Relation for Sub {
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
            return Err("addition precision");
        }
        validate_output(Bound {
            lo: a.lo - b.hi,
            hi: a.hi - b.lo,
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
        Some(b"sub-field-v1")
    }
    fn bind(&self, c: &mut Context) {
        c.append(b"node-type", b"sub-field-v1");
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
        let a = s.input(self.left)?;
        let b = s.input(self.right)?;
        if a.len() != b.len() {
            return Err("sub shape");
        }
        let out = a.iter().zip(b).map(|(x, y)| *x - *y).collect();
        s.output(self.out, out)
    }
    fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str> {
        let c = s.take(self.out)?;
        let a = eval(s.table(self.left)?, &c.point)?;
        let b = eval(s.table(self.right)?, &c.point)?;
        self.apply(s, c, a, b)?;
        Ok(Rc::new((a, b)))
    }
    fn verify(&self, s: &mut State<'_>, p: &dyn Any) -> Result<(), &'static str> {
        let &(a, b) = p.downcast_ref::<(Scalar, Scalar)>().ok_or("sub proof")?;
        let c = s.take(self.out)?;
        self.apply(s, c, a, b)
    }
}
impl Sub {
    fn apply(&self, s: &mut State<'_>, c: C, a: Scalar, b: Scalar) -> Result<(), &'static str> {
        if c.value != a - b {
            return Err("sub relation");
        }
        bind_pair(s.transcript()?, self.left, a);
        bind_pair(s.transcript()?, self.right, b);
        s.put(
            self.left,
            C {
                point: c.point.clone(),
                value: a,
            },
        )?;
        s.put(
            self.right,
            C {
                point: c.point,
                value: b,
            },
        )
    }
}
