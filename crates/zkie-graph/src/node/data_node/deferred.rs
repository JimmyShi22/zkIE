//! A terminal whose pending evaluation must be routed by the enclosing proof.
//! This node is not an authentication and cannot close a standalone Plan.
use crate::node::support::*;

pub struct DeferredTerminal {
    pub slot: Slot,
}
impl Relation for DeferredTerminal {
    fn kind(&self) -> NodeKind {
        NodeKind::Data
    }
    fn output(&self) -> Slot {
        self.slot
    }
    fn inputs(&self) -> Vec<Slot> {
        vec![]
    }
    fn numeric_version(&self) -> Option<&'static [u8]> {
        Some(b"deferred-terminal-v1")
    }
    fn bind(&self, ctx: &mut Context) {
        ctx.append(b"node-type", b"deferred-terminal-v1");
    }
    fn compute(&self, _: &mut ComputeState) -> Result<(), &'static str> {
        Err("missing deferred terminal")
    }
    fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str> {
        if s.take_claims(self.slot)?.is_empty() {
            return Err("missing deferred claim");
        }
        Ok(Rc::new(()))
    }
    fn verify(&self, s: &mut State<'_>, proof: &dyn Any) -> Result<(), &'static str> {
        proof
            .downcast_ref::<()>()
            .ok_or("deferred terminal proof")?;
        if s.take_claims(self.slot)?.is_empty() {
            return Err("missing deferred claim");
        }
        Ok(())
    }
}
