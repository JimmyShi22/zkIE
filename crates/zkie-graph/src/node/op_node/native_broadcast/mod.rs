//! Full broadcast from a native-dimension source. Masking is a separate relation.
use crate::node::support::*;
use zkie_core::protocols::tensor::tensor_broadcast::AxisMap;

pub struct NativeBroadcast {
    pub out: Slot,
    pub input: Slot,
    pub map: AxisMap,
}
impl NativeBroadcast {
    fn route(&self, s: &mut State<'_>) -> Result<(), &'static str> {
        let mut claim = s.take(self.out)?;
        claim.point = self.map.source_point(&claim.point)?;
        s.put(self.input, claim)
    }
}
impl Relation for NativeBroadcast {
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
        Some(b"native-broadcast-v1")
    }
    fn numeric_configuration(&self) -> Vec<u8> {
        let mut out = (self.map.tensor_variables() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&(self.map.fixed_zero_variables() as u64).to_le_bytes());
        for &axis in self.map.axes() {
            out.extend((axis as u64).to_le_bytes());
        }
        out
    }
    fn infer_numeric_bounds(
        &self,
        inputs: &[crate::numeric::bounds::Bound],
        same_input: bool,
    ) -> Result<crate::numeric::bounds::Bound, &'static str> {
        crate::numeric::bounds::validate_inputs(inputs, same_input)?;
        crate::numeric::bounds::validate_output(*inputs.first().ok_or("input metadata")?)
    }
    fn bind(&self, c: &mut Context) {
        c.append(b"node-type", b"native-broadcast-v1");
        c.append(b"native-broadcast-map", &self.numeric_configuration());
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
        let input = s.input(self.input)?;
        if input.len()
            != 1usize
                .checked_shl(self.map.source_variables() as u32)
                .ok_or("shape")?
        {
            return Err("native broadcast source shape");
        }
        let lanes = 1usize
            .checked_shl(self.map.tensor_variables() as u32)
            .ok_or("shape")?;
        let mut out = Vec::with_capacity(lanes);
        for i in 0..lanes {
            let mut j = 0usize;
            for (source_bit, &tensor_bit) in self.map.axes().iter().enumerate() {
                j |= ((i >> tensor_bit) & 1) << source_bit;
            }
            out.push(input[j]);
        }
        s.output(self.out, out)
    }
    fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str> {
        self.route(s)?;
        Ok(Rc::new(()))
    }
    fn verify(&self, s: &mut State<'_>, p: &dyn Any) -> Result<(), &'static str> {
        p.downcast_ref::<()>().ok_or("native broadcast proof")?;
        self.route(s)
    }
}
