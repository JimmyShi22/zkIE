use super::*;
/// Per-node restricted computation state. Only terminal data is preloaded;
/// every nonterminal output must be computed by its relation.
pub struct ComputeState {
    pub(crate) tables: HashMap<Slot, Vec<Scalar>>,
    pub(crate) prepared: std::collections::BTreeMap<Slot, zkie_core::pcs::witness::IntegerColumns>,
    pub(crate) active: Option<(Slot, Vec<Slot>)>,
    pub(crate) cursor: usize,
    pub(crate) bad: bool,
    pub(crate) lanes: usize,
}
impl ComputeState {
    pub fn remember_witness(
        &mut self,
        slot: Slot,
        w: zkie_core::pcs::witness::IntegerColumns,
    ) -> Result<(), &'static str> {
        if self.active.as_ref().map(|x| x.0) != Some(slot)
            || self.prepared.insert(slot, w).is_some()
        {
            return Err("duplicate protocol witness");
        }
        Ok(())
    }

    pub fn lanes(&self) -> usize {
        self.lanes
    }
    pub fn input(&self, slot: Slot) -> Result<&[Scalar], &'static str> {
        if !self.active.as_ref().is_some_and(|x| x.1.contains(&slot)) {
            return Err("wrong input port");
        }
        self.tables
            .get(&slot)
            .map(Vec::as_slice)
            .ok_or("missing input")
    }
    pub fn output(&mut self, slot: Slot, value: Vec<Scalar>) -> Result<(), &'static str> {
        if self.active.as_ref().map(|x| x.0) != Some(slot)
            || value.len() != self.lanes
            || self.tables.contains_key(&slot)
        {
            return Err("invalid output");
        }
        self.tables.insert(slot, value);
        Ok(())
    }
}
pub(crate) struct ComputeNode {
    pub(crate) index: usize,
    pub(crate) rel: Rc<dyn Relation>,
    pub(crate) ports: Vec<(PortId, Slot)>,
}
impl ExecutableNode<ComputeState> for ComputeNode {
    type Error = &'static str;
    fn kind(&self) -> NodeKind {
        self.rel.kind()
    }
    fn claim_ports(&self) -> Vec<(PortId, Slot)> {
        self.ports.clone()
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), Self::Error> {
        if s.bad || s.cursor != self.index {
            s.bad = true;
            return Err("compute order");
        }
        if !s.tables.contains_key(&self.rel.output()) {
            s.active = Some((self.rel.output(), self.rel.inputs()));
            let result = self.rel.compute(s);
            s.active = None;
            if let Err(e) = result {
                s.bad = true;
                return Err(e);
            }
            if !s.tables.contains_key(&self.rel.output()) {
                s.bad = true;
                return Err("missing computed output");
            }
        }
        s.cursor += 1;
        Ok(())
    }
    fn prove(&self, _: &mut ComputeState) -> Result<(), Self::Error> {
        Err("compute only")
    }
    fn verify(&self, _: &mut ComputeState) -> Result<(), Self::Error> {
        Err("compute only")
    }
}
pub(crate) struct Adapter {
    pub(crate) index: usize,
    pub(crate) rel: Rc<dyn Relation>,
    pub(crate) ports: Vec<(PortId, Slot)>,
    pub(crate) transcript: bool,
    pub(crate) next: Option<usize>,
    pub(crate) merge: bool,
    pub(crate) terminal_merge: bool,
    pub(crate) inactive: bool,
}
#[derive(Clone)]
pub(crate) struct Skipped;
pub(crate) struct BatchedProof {
    pub(crate) merge: crate::claim::merge::Proof,
    pub(crate) child: Item,
}
impl Adapter {
    pub(crate) fn enter(&self, s: &mut State<'_>) -> Result<(), &'static str> {
        if s.bad || s.cursor != self.index {
            s.bad = true;
            return Err("node order");
        }
        if self.transcript {
            if s.target != Some(self.index) {
                s.bad = true;
                return Err("transcript edge");
            }
            s.ctx = Some(s.handoff.take().ok_or("transcript missing")?);
        }
        Ok(())
    }
    pub(crate) fn leave(&self, s: &mut State<'_>) -> Result<(), &'static str> {
        if self.transcript {
            s.handoff = Some(s.ctx.take().ok_or("transcript missing")?);
            s.target = self.next;
        }
        Ok(())
    }
}
impl<'a> ExecutableNode<State<'a>> for Adapter {
    type Error = &'static str;
    fn kind(&self) -> NodeKind {
        self.rel.kind()
    }
    fn claim_ports(&self) -> Vec<(PortId, Slot)> {
        self.ports.clone()
    }
    fn compute(&self, _: &mut State<'a>) -> Result<(), Self::Error> {
        Err("compute unavailable")
    }
    fn prove(&self, s: &mut State<'a>) -> Result<(), Self::Error> {
        self.enter(s)?;
        let r = (|| {
            let slot = self.rel.output();
            let count = s.pending_count(slot);
            if count == 0 {
                if !self.inactive {
                    return Err("missing claim");
                }
                if self.transcript {
                    bind_slot(s.transcript()?, b"inactive-node", slot);
                }
                self.leave(s)?;
                return Ok(Rc::new(Skipped) as Item);
            }
            let batch = if self.merge
                && count > 1
                && (self.rel.kind() == NodeKind::Op
                    || (self.terminal_merge && self.rel.permits_terminal_claim_merge()))
            {
                let claims = s.take_claims(slot)?;
                let table = s.table(slot)?.to_vec();
                let (claim, proof) =
                    crate::claim::merge::prove(s.transcript()?, slot, &claims, &table)?;
                s.trace.merge(slot, &claims, claim.clone())?;
                s.set_claims(slot, vec![claim])?;
                Some(proof)
            } else {
                None
            };
            let before = s.claims_snapshot();
            let n = before.get(&slot).map(Vec::len).ok_or("missing claim")?;
            let rounds = if self.rel.inputs().is_empty() { 1 } else { n };
            let mut items = Vec::with_capacity(rounds);
            let mut emitted = Vec::new();
            for _ in 0..rounds {
                if !self.rel.inputs().is_empty() {
                    s.begin_ports(self.rel.as_ref());
                }
                items.push(self.rel.prove(s)?);
                if !self.rel.inputs().is_empty() {
                    emitted.extend(s.finish_ports()?);
                }
            }
            check_transition(&before, &s.claims_snapshot(), self.rel.as_ref(), &emitted)?;
            if self.rel.inputs().is_empty() {
                let claims = before.get(&slot).ok_or("terminal claims")?;
                if self.rel.as_ref().type_id() == std::any::TypeId::of::<DeferredTerminal>() {
                    s.trace.defer_terminal(slot, claims)?;
                } else {
                    s.trace.close_terminal(slot, claims)?;
                }
            }
            self.leave(s)?;
            let child: Item = if items.len() == 1 {
                items.remove(0)
            } else {
                Rc::new(items)
            };
            if let Some(merge) = batch {
                Ok(Rc::new(BatchedProof { merge, child }) as Item)
            } else {
                Ok(child)
            }
        })();
        s.active = None;
        match r {
            Ok(p) => {
                s.proof.push(Some(p));
                s.cursor += 1;
                Ok(())
            }
            Err(e) => {
                s.bad = true;
                Err(e)
            }
        }
    }
    fn verify(&self, s: &mut State<'a>) -> Result<(), Self::Error> {
        self.enter(s)?;
        let p = s
            .proof
            .get_mut(s.cursor)
            .and_then(Option::take)
            .ok_or("proof length")?;
        let r = (|| {
            let slot = self.rel.output();
            let count = s.pending_count(slot);
            if count == 0 {
                if !self.inactive || !p.is::<Skipped>() {
                    return Err("missing claim");
                }
                if self.transcript {
                    bind_slot(s.transcript()?, b"inactive-node", slot);
                }
                return self.leave(s);
            }
            let child = if self.merge
                && count > 1
                && (self.rel.kind() == NodeKind::Op
                    || (self.terminal_merge && self.rel.permits_terminal_claim_merge()))
            {
                let batch = p.downcast_ref::<BatchedProof>().ok_or("batch proof")?;
                let claims = s.take_claims(slot)?;
                let claim =
                    crate::claim::merge::verify(s.transcript()?, slot, &claims, &batch.merge)?;
                s.trace.merge(slot, &claims, claim.clone())?;
                s.set_claims(slot, vec![claim])?;
                batch.child.clone()
            } else {
                p.clone()
            };
            let before = s.claims_snapshot();
            let n = before.get(&slot).map(Vec::len).ok_or("missing claim")?;
            let rounds = if self.rel.inputs().is_empty() { 1 } else { n };
            let mut emitted = Vec::new();
            if rounds == 1 {
                if !self.rel.inputs().is_empty() {
                    s.begin_ports(self.rel.as_ref());
                }
                self.rel.verify(s, child.as_ref())?;
                if !self.rel.inputs().is_empty() {
                    emitted.extend(s.finish_ports()?);
                }
            } else {
                let items = child
                    .downcast_ref::<Vec<Item>>()
                    .ok_or("multiple proof items")?;
                if items.len() != rounds {
                    return Err("proof item count");
                }
                for item in items {
                    s.begin_ports(self.rel.as_ref());
                    self.rel.verify(s, item.as_ref())?;
                    emitted.extend(s.finish_ports()?);
                }
            }
            check_transition(&before, &s.claims_snapshot(), self.rel.as_ref(), &emitted)?;
            if self.rel.inputs().is_empty() {
                let claims = before.get(&slot).ok_or("terminal claims")?;
                if self.rel.as_ref().type_id() == std::any::TypeId::of::<DeferredTerminal>() {
                    s.trace.defer_terminal(slot, claims)?;
                } else {
                    s.trace.close_terminal(slot, claims)?;
                }
            }
            self.leave(s)
        })();
        s.active = None;
        if r.is_err() {
            s.bad = true;
        }
        s.cursor += 1;
        r
    }
}

fn check_transition(
    before: &HashMap<Slot, Vec<C>>,
    after: &HashMap<Slot, Vec<C>>,
    node: &dyn Relation,
    emitted: &[Slot],
) -> Result<(), &'static str> {
    let mut expected: HashMap<Slot, usize> = before.iter().map(|(k, v)| (*k, v.len())).collect();
    let count = expected.remove(&node.output()).ok_or("output missing")?;
    if count == 0 {
        return Err("empty claims");
    }
    for &child in emitted {
        *expected.entry(child).or_default() += 1;
    }
    if expected.len() != after.len()
        || expected
            .iter()
            .any(|(k, n)| after.get(k).map(Vec::len) != Some(*n))
    {
        return Err("claim coverage");
    }
    for (k, v) in before {
        if *k != node.output() && after.get(k).is_none_or(|x| !x.starts_with(v)) {
            return Err("unrelated claim changed");
        }
    }
    Ok(())
}

/// Request-owned output trace plus deterministic protocol data made by Compute.
#[derive(Clone)]
pub struct ComputedTrace {
    pub tables: HashMap<Slot, Vec<Scalar>>,
    pub prepared: std::collections::BTreeMap<Slot, zkie_core::pcs::witness::IntegerColumns>,
    pub identity: Option<crate::numeric::contract::ProofDagId>,
}
impl std::ops::Deref for ComputedTrace {
    type Target = HashMap<Slot, Vec<Scalar>>;
    fn deref(&self) -> &Self::Target {
        &self.tables
    }
}
impl std::ops::DerefMut for ComputedTrace {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.tables
    }
}
pub(crate) fn witness_source(
    identity: crate::numeric::contract::ProofDagId,
    slot: Slot,
) -> Result<Vec<u8>, &'static str> {
    bincode::serialize(&(b"graph-forward-witness-v1", identity.0, slot.0 as u64))
        .map_err(|_| "graph witness identity")
}
impl ComputedTrace {
    pub fn collect_witnesses(&self, backend: &Backend) -> Result<(), &'static str> {
        let id = self.identity.ok_or("unfrozen witness plan")?;
        for (&slot, w) in &self.prepared {
            w.register(backend, &witness_source(id, slot)?)?;
        }
        Ok(())
    }
}

impl<'a> IntoIterator for &'a ComputedTrace {
    type Item = (&'a Slot, &'a Vec<Scalar>);
    type IntoIter = std::collections::hash_map::Iter<'a, Slot, Vec<Scalar>>;
    fn into_iter(self) -> Self::IntoIter {
        self.tables.iter()
    }
}
