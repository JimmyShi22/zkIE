//! Field-linear relation: factor * output = left - right.
//! Callers separately enforce any integer divisibility and range obligations.
use crate::node::support::*;
use p3_field::Field as _;

pub struct ScaledDifference {
    pub out: Slot,
    pub left: Slot,
    pub right: Slot,
    pub factor: u64,
}
impl Relation for ScaledDifference {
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
        Some(b"scaled-difference-field-v1")
    }
    fn numeric_configuration(&self) -> Vec<u8> {
        self.factor.to_le_bytes().to_vec()
    }
    fn bind(&self, c: &mut Context) {
        c.append(b"node-type", b"scaled-difference-field-v1");
        c.append(b"factor", &self.factor.to_le_bytes());
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
        if self.factor == 0 || self.factor > i64::MAX as u64 {
            return Err("scaled difference factor");
        }
        let a = s.input(self.left)?;
        let b = s.input(self.right)?;
        if a.len() != b.len() {
            return Err("scaled difference shape");
        }
        let inv = Scalar::new(self.factor).inverse();
        s.output(
            self.out,
            a.iter().zip(b).map(|(x, y)| (*x - *y) * inv).collect(),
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
            .ok_or("scaled difference proof")?;
        let claim = s.take(self.out)?;
        self.apply(s, claim, a, b)
    }
}
impl ScaledDifference {
    fn apply(&self, s: &mut State<'_>, claim: C, a: Scalar, b: Scalar) -> Result<(), &'static str> {
        if self.factor == 0 || self.factor > i64::MAX as u64 {
            return Err("scaled difference factor");
        }
        if Scalar::new(self.factor) * claim.value != a - b {
            return Err("scaled difference relation");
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
