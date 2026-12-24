use crate::node::support::*;

/// Exact elementwise linear relation; both child values are bound before any
/// later node can draw challenges.
pub struct Add {
    pub out: Slot,
    pub left: Slot,
    pub right: Slot,
}
pub(crate) fn infer_bounds(
    inputs: &[crate::numeric::bounds::Bound],
    same_input: bool,
) -> Result<crate::numeric::bounds::Bound, &'static str> {
    use crate::numeric::bounds::{validate_inputs, validate_output, Bound};
    validate_inputs(inputs, same_input)?;
    if inputs.len() != 2 {
        return Err("addition inputs");
    }
    let (a, b) = (inputs[0], inputs[1]);
    if a.frac != b.frac {
        return Err("addition precision");
    }
    validate_output(Bound {
        lo: a.lo + b.lo,
        hi: a.hi + b.hi,
        frac: a.frac,
    })
}
impl Relation for Add {
    fn infer_numeric_bounds(
        &self,
        inputs: &[crate::numeric::bounds::Bound],
        same_input: bool,
    ) -> Result<crate::numeric::bounds::Bound, &'static str> {
        infer_bounds(inputs, same_input)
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
        Some(b"add-v1")
    }
    fn bind(&self, c: &mut Context) {
        c.append(b"node-type", b"add-v1");
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
        let out = crate::node::op_node::add::relation::AddNode::compute::<F>(
            s.input(self.left)?,
            s.input(self.right)?,
        )
        .map_err(|_| "add compute")?;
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
        let &(a, b) = p.downcast_ref::<(Scalar, Scalar)>().ok_or("add proof")?;
        let c = s.take(self.out)?;
        self.apply(s, c, a, b)
    }
}
impl Add {
    fn apply(&self, s: &mut State<'_>, c: C, a: Scalar, b: Scalar) -> Result<(), &'static str> {
        let ca = C {
            point: c.point.clone(),
            value: a,
        };
        let cb = C {
            point: c.point.clone(),
            value: b,
        };
        crate::node::op_node::add::relation::AddNode::verify::<F>(&c, &ca, &cb)
            .map_err(|_| "add relation")?;
        bind_pair(s.transcript()?, self.left, a);
        bind_pair(s.transcript()?, self.right, b);
        s.put(self.left, ca)?;
        s.put(self.right, cb)
    }
}
