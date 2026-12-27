use crate::node::support::*;

pub struct Mul {
    pub out: Slot,
    pub left: Slot,
    pub right: Slot,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct MulProof {
    proof: mul_reduction::Proof<Scalar>,
    left: Scalar,
    right: Scalar,
}
pub(crate) fn infer_bounds(
    inputs: &[crate::numeric::bounds::Bound],
    same_input: bool,
) -> Result<crate::numeric::bounds::Bound, &'static str> {
    use crate::numeric::bounds::{validate_inputs, validate_output, Bound};
    validate_inputs(inputs, same_input)?;
    if inputs.len() != 2 {
        return Err("multiplication inputs");
    }
    let (a, b) = (inputs[0], inputs[1]);
    let (lo, hi) = if same_input {
        let lo = if a.lo <= 0 && a.hi >= 0 {
            0
        } else {
            (a.lo * a.lo).min(a.hi * a.hi)
        };
        (lo, (a.lo * a.lo).max(a.hi * a.hi))
    } else {
        let v = [a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi];
        (
            *v.iter().min().ok_or("input metadata")?,
            *v.iter().max().ok_or("input metadata")?,
        )
    };
    validate_output(Bound {
        lo,
        hi,
        frac: a.frac.checked_add(b.frac).ok_or("precision")?,
    })
}
impl Relation for Mul {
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
        Some(b"mul-cubic-v1")
    }
    fn bind(&self, c: &mut Context) {
        c.append(b"node-type", b"mul-cubic-v1");
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
        let out = crate::node::op_node::multiply::relation::MulNode::compute::<F>(
            s.input(self.left)?,
            s.input(self.right)?,
        )
        .map_err(|_| "mul compute")?;
        s.output(self.out, out)
    }
    fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str> {
        let c = s.take(self.out)?;
        let a = s.table(self.left)?.to_vec();
        let b = s.table(self.right)?.to_vec();
        let (v, p, end) = crate::node::op_node::multiply::relation::MulNode::prove::<F, Context>(
            &a,
            &b,
            &c.point,
            s.transcript()?,
        )
        .map_err(|_| "mul prove")?;
        if v != c.value {
            return Err("mul output");
        }
        let l = end.left;
        let r = end.right;
        self.apply(s, end.claim, l, r)?;
        Ok(Rc::new(MulProof {
            proof: p,
            left: l,
            right: r,
        }))
    }
    fn verify(&self, s: &mut State<'_>, p: &dyn Any) -> Result<(), &'static str> {
        let p = p.downcast_ref::<MulProof>().ok_or("mul proof")?;
        let c = s.take(self.out)?;
        let end = crate::node::op_node::multiply::relation::MulNode::verify::<F, Context>(
            &c.point,
            &c.value,
            &p.proof,
            s.transcript()?,
        )
        .map_err(|_| "mul verify")?;
        self.apply(s, end, p.left, p.right)
    }
}
impl Mul {
    fn apply(
        &self,
        s: &mut State<'_>,
        end: mul_reduction::Terminal<Scalar>,
        left: Scalar,
        right: Scalar,
    ) -> Result<(), &'static str> {
        if end.claim != end.weight * left * right {
            return Err("mul terminal");
        }
        bind_pair(s.transcript()?, self.left, left);
        bind_pair(s.transcript()?, self.right, right);
        s.put(
            self.left,
            C {
                point: end.point.clone(),
                value: left,
            },
        )?;
        s.put(
            self.right,
            C {
                point: end.point,
                value: right,
            },
        )
    }
}
