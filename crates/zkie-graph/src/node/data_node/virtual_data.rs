use crate::node::support::*;

/// Single-use virtual edge; no commitment is created or claimed here.
pub struct Virtual {
    pub out: Slot,
    pub upstream: Slot,
}
impl Relation for Virtual {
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
        NodeKind::Data
    }
    fn output(&self) -> Slot {
        self.out
    }
    fn inputs(&self) -> Vec<Slot> {
        vec![self.upstream]
    }
    fn numeric_version(&self) -> Option<&'static [u8]> {
        Some(b"virtual-v1")
    }
    fn bind(&self, c: &mut Context) {
        c.append(b"node-type", b"virtual-v1");
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
        let v = s.input(self.upstream)?.to_vec();
        s.output(self.out, v)
    }
    fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str> {
        let c = s.take(self.out)?;
        let node = DataNode::<Commitment>::new(DataKind::Virtual, Precision::new(1).unwrap(), None)
            .map_err(|_| "virtual")?;
        let pending = node.forward_virtual(&c).map_err(|_| "virtual")?;
        s.put(self.upstream, pending)?;
        Ok(Rc::new(()))
    }
    fn verify(&self, s: &mut State<'_>, p: &dyn Any) -> Result<(), &'static str> {
        p.downcast_ref::<()>().ok_or("virtual proof")?;
        let c = s.take(self.out)?;
        let node = DataNode::<Commitment>::new(DataKind::Virtual, Precision::new(1).unwrap(), None)
            .map_err(|_| "virtual")?;
        let pending = node.forward_virtual(&c).map_err(|_| "virtual")?;
        s.put(self.upstream, pending)
    }
}
