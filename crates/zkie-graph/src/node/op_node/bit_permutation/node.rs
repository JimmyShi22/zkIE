use crate::node::support::*;

/// 256-lane bit-coordinate permutation. Each input bit position takes one
/// output index bit, optionally inverted. The verifier owns this mapping.
pub struct BitPermute {
    pub out: Slot,
    pub input: Slot,
    source: [u8; 8],
    flip: u8,
}
impl BitPermute {
    pub fn new(out: Slot, input: Slot, source: [u8; 8], flip: u8) -> Result<Self, &'static str> {
        let mut seen = 0u16;
        for &v in &source {
            if v >= 8 || seen & (1 << v) != 0 {
                return Err("permutation");
            }
            seen |= 1 << v;
        }
        Ok(Self {
            out,
            input,
            source,
            flip,
        })
    }
    fn map_index(&self, i: usize) -> usize {
        let mut out = 0usize;
        for j in 0..8 {
            let bit = ((i >> self.source[j]) & 1) ^ ((self.flip as usize >> j) & 1);
            out |= bit << j;
        }
        out
    }
    fn map_point(&self, p: &[Scalar]) -> Result<Vec<Scalar>, &'static str> {
        if p.len() != 8 {
            return Err("point");
        }
        Ok((0..8)
            .map(|j| {
                let x = p[self.source[j] as usize];
                if (self.flip >> j) & 1 == 0 {
                    x
                } else {
                    Scalar::new(1) - x
                }
            })
            .collect())
    }
    fn route(&self, s: &mut State<'_>) -> Result<(), &'static str> {
        let claim = s.take(self.out)?;
        let point = self.map_point(&claim.point)?;
        s.put(
            self.input,
            C {
                point,
                value: claim.value,
            },
        )
    }
}
impl Relation for BitPermute {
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
        Some(b"bit-permutation-256-v1")
    }
    fn numeric_configuration(&self) -> Vec<u8> {
        let mut v = self.source.to_vec();
        v.push(self.flip);
        v
    }
    fn bind(&self, c: &mut Context) {
        c.append(b"node-type", b"bit-permutation-256-v1");
        c.append(b"bit-source", &self.source);
        c.append(b"bit-flip", &[self.flip]);
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
        let x = s.input(self.input)?;
        if x.len() != 256 {
            return Err("shape");
        }
        s.output(self.out, (0..256).map(|i| x[self.map_index(i)]).collect())
    }
    fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str> {
        self.route(s)?;
        Ok(Rc::new(()))
    }
    fn verify(&self, s: &mut State<'_>, p: &dyn Any) -> Result<(), &'static str> {
        p.downcast_ref::<()>().ok_or("permutation proof")?;
        self.route(s)
    }
}
