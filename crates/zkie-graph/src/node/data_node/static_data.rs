use crate::node::support::*;

/// Verifier-owned static committed terminal. It opens every pending claim.
pub struct StaticTerminal {
    pub slot: Slot,
}
impl Relation for StaticTerminal {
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
        Some(b"whir-static-terminal-v1")
    }
    fn bind(&self, c: &mut Context) {
        c.append(b"node-type", b"whir-static-terminal-v1");
    }
    fn compute(&self, _: &mut ComputeState) -> Result<(), &'static str> {
        Err("missing static terminal")
    }
    fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str> {
        let claims = s
            .claims
            .remove(&self.slot)
            .ok_or("missing terminal claims")?;
        if claims.is_empty() {
            return Err("empty terminal claims");
        }
        let root = s.roots.get(&self.slot).ok_or("root")?.clone();
        let data = s
            .witness
            .as_mut()
            .ok_or("witness")?
            .openings
            .remove(&self.slot)
            .ok_or("opening data")?;
        let n = DataNode::new(DataKind::Static, Precision::new(1).unwrap(), Some(root))
            .map_err(|_| "node")?;
        let backend = s.backend;
        let mut proofs = Vec::with_capacity(claims.len());
        for (i, c) in claims.iter().enumerate() {
            bind_slot(s.transcript()?, b"terminal-slot", self.slot);
            s.transcript()?
                .append(b"terminal-opening-index", &(i as u64).to_le_bytes());
            let DataProof::Opening(p) = n
                .prove(backend, Some(data.clone()), c, s.transcript()?)
                .map_err(|_| "opening")?
            else {
                return Err("opening");
            };
            proofs.push(p);
        }
        Ok(Rc::new(proofs))
    }
    fn verify(&self, s: &mut State<'_>, p: &dyn Any) -> Result<(), &'static str> {
        let claims = s
            .claims
            .remove(&self.slot)
            .ok_or("missing terminal claims")?;
        let proofs = p.downcast_ref::<Vec<Opening>>().ok_or("opening proofs")?;
        if claims.is_empty() || claims.len() != proofs.len() {
            return Err("opening count");
        }
        let n = DataNode::new(
            DataKind::Static,
            Precision::new(1).unwrap(),
            Some(s.roots.get(&self.slot).ok_or("root")?.clone()),
        )
        .map_err(|_| "node")?;
        let backend = s.backend;
        for (i, (c, p)) in claims.iter().zip(proofs).enumerate() {
            bind_slot(s.transcript()?, b"terminal-slot", self.slot);
            s.transcript()?
                .append(b"terminal-opening-index", &(i as u64).to_le_bytes());
            n.verify_committed(backend, c, p, s.transcript()?)
                .map_err(|_| "opening")?;
        }
        Ok(())
    }
}
