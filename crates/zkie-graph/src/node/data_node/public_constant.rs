//! Verifier-owned constant terminal; no witness or commitment is required.
use crate::node::support::*;

pub struct PublicConstant {
    pub slot: Slot,
    pub value: Scalar,
}
impl Relation for PublicConstant {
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
        Some(b"public-constant-v1")
    }
    fn numeric_configuration(&self) -> Vec<u8> {
        use zkie_core::protocols::sumcheck::sumcheck::Field;
        F::encode(&self.value)
    }
    fn bind(&self, c: &mut Context) {
        c.append(b"node-type", b"public-constant-v1");
        c.append(b"public-constant", &self.numeric_configuration());
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
        s.output(self.slot, vec![self.value; s.lanes()])
    }
    fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str> {
        let claims = s.take_claims(self.slot)?;
        if claims.is_empty() || claims.iter().any(|c| c.value != self.value) {
            return Err("public constant claim");
        }
        Ok(Rc::new(()))
    }
    fn verify(&self, s: &mut State<'_>, p: &dyn Any) -> Result<(), &'static str> {
        p.downcast_ref::<()>().ok_or("public constant proof")?;
        let claims = s.take_claims(self.slot)?;
        if claims.is_empty() || claims.iter().any(|c| c.value != self.value) {
            return Err("public constant claim");
        }
        Ok(())
    }
}
