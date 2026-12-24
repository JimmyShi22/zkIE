use crate::node::support::*;

/// Sum the two values differing at a fixed index bit and broadcast the sum.
/// Both resulting claims are routed independently to the same upstream slot.
pub struct SumBit {
    pub out: Slot,
    pub input: Slot,
    bit: u8,
}
impl SumBit {
    pub fn new(out: Slot, input: Slot, bit: u8) -> Result<Self, &'static str> {
        if bit >= 20 {
            return Err("bit");
        }
        Ok(Self { out, input, bit })
    }
    fn apply(&self, s: &mut State<'_>, claim: C, a: Scalar, b: Scalar) -> Result<(), &'static str> {
        if self.bit as usize >= claim.point.len() || a + b != claim.value {
            return Err("sum-bit relation");
        }
        bind_pair(s.transcript()?, self.input, a);
        bind_pair(s.transcript()?, self.input, b);
        let mut p = claim.point;
        p[self.bit as usize] = Scalar::new(0);
        s.put(
            self.input,
            C {
                point: p.clone(),
                value: a,
            },
        )?;
        p[self.bit as usize] = Scalar::new(1);
        s.put(self.input, C { point: p, value: b })
    }
}
impl Relation for SumBit {
    fn infer_numeric_bounds(
        &self,
        inputs: &[crate::numeric::bounds::Bound],
        same_input: bool,
    ) -> Result<crate::numeric::bounds::Bound, &'static str> {
        use crate::numeric::bounds::{validate_inputs, validate_output, Bound};
        validate_inputs(inputs, same_input)?;
        let a = *inputs.first().ok_or("input metadata")?;
        validate_output(Bound {
            lo: a.lo * 2,
            hi: a.hi * 2,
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
        vec![self.input, self.input]
    }
    fn numeric_version(&self) -> Option<&'static [u8]> {
        Some(b"sum-bit-256-v1")
    }
    fn numeric_configuration(&self) -> Vec<u8> {
        vec![self.bit]
    }
    fn bind(&self, c: &mut Context) {
        c.append(b"node-type", b"sum-bit-256-v1");
        c.append(b"bit", &[self.bit]);
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
        let x = s.input(self.input)?;
        if !x.len().is_power_of_two() || ((self.bit as usize) >= x.len().trailing_zeros() as usize)
        {
            return Err("shape");
        }
        let mask = 1usize << self.bit;
        s.output(
            self.out,
            (0..x.len()).map(|i| x[i & !mask] + x[i | mask]).collect(),
        )
    }
    fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str> {
        let c = s.take(self.out)?;
        if self.bit as usize >= c.point.len() {
            return Err("point");
        }
        let mut p = c.point.clone();
        p[self.bit as usize] = Scalar::new(0);
        let a = eval(s.table(self.input)?, &p)?;
        p[self.bit as usize] = Scalar::new(1);
        let b = eval(s.table(self.input)?, &p)?;
        self.apply(s, c, a, b)?;
        Ok(Rc::new((a, b)))
    }
    fn verify(&self, s: &mut State<'_>, proof: &dyn Any) -> Result<(), &'static str> {
        let &(a, b) = proof
            .downcast_ref::<(Scalar, Scalar)>()
            .ok_or("sum proof")?;
        let c = s.take(self.out)?;
        self.apply(s, c, a, b)
    }
}
