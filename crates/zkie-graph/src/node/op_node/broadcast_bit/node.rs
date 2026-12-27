use crate::node::support::*;

/// Replicate the selected half of a 256-lane table along one index bit.
pub struct BroadcastBit {
    pub out: Slot,
    pub input: Slot,
    bit: u8,
    value: bool,
}
impl BroadcastBit {
    pub fn new(out: Slot, input: Slot, bit: u8, value: bool) -> Result<Self, &'static str> {
        if bit >= 20 {
            return Err("bit");
        }
        Ok(Self {
            out,
            input,
            bit,
            value,
        })
    }
    fn route(&self, s: &mut State<'_>) -> Result<(), &'static str> {
        let mut claim = s.take(self.out)?;
        if self.bit as usize >= claim.point.len() {
            return Err("point");
        }
        claim.point[self.bit as usize] = Scalar::new(u64::from(self.value));
        s.put(self.input, claim)
    }
}
impl Relation for BroadcastBit {
    fn infer_numeric_bounds(
        &self,
        inputs: &[crate::numeric::bounds::Bound],
        same_input: bool,
    ) -> Result<crate::numeric::bounds::Bound, &'static str> {
        use crate::numeric::bounds::{validate_inputs, validate_output};
        validate_inputs(inputs, same_input)?;
        let a = *inputs.first().ok_or("input metadata")?;
        validate_output(a)
    }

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
        Some(b"broadcast-bit-256-v1")
    }
    fn numeric_configuration(&self) -> Vec<u8> {
        vec![self.bit, self.value as u8]
    }
    fn bind(&self, c: &mut Context) {
        c.append(b"node-type", b"broadcast-bit-256-v1");
        c.append(b"bit-value", &[self.bit, self.value as u8]);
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
            (0..x.len())
                .map(|i| x[(i & !mask) | if self.value { mask } else { 0 }])
                .collect(),
        )
    }
    fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str> {
        self.route(s)?;
        Ok(Rc::new(()))
    }
    fn verify(&self, s: &mut State<'_>, proof: &dyn Any) -> Result<(), &'static str> {
        proof.downcast_ref::<()>().ok_or("broadcast proof")?;
        self.route(s)
    }
}
