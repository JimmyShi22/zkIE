use super::*;
pub(crate) type C = Claim<Vec<Scalar>, Scalar>;
pub type Item = Rc<dyn Any>;

/// Node logic and statement metadata are verifier-owned; proof objects cannot
/// choose a node implementation, ordering, roots, or a wiring configuration.
pub trait Relation: Any {
    fn kind(&self) -> NodeKind;
    fn output(&self) -> Slot;
    fn inputs(&self) -> Vec<Slot>;
    fn bind(&self, ctx: &mut Context);
    /// Reviewed implementation version; legacy nodes without one are rejected.
    fn numeric_version(&self) -> Option<&'static [u8]> {
        None
    }
    /// Verifier-owned per-relation parameters used in merged numeric identity.
    fn numeric_configuration(&self) -> Vec<u8> {
        Vec::new()
    }
    /// An operator can own its numeric range propagation; legacy relations use
    /// the explicitly limited shared fallback until individually migrated.
    fn infer_numeric_bounds(
        &self,
        inputs: &[crate::numeric::bounds::Bound],
        same_input: bool,
    ) -> Result<crate::numeric::bounds::Bound, &'static str> {
        crate::numeric::bounds::infer(
            self.numeric_version().ok_or("missing numeric version")?,
            inputs,
            same_input,
        )
    }
    /// Validate operator-specific configuration against frozen instance ports.
    fn validate_numeric_instance(
        &self,
        _config: &crate::node::config::NodeConfig,
    ) -> Result<(), &'static str> {
        Ok(())
    }
    /// Only a reviewed relation that proves its branch condition may opt in.
    /// Whether this terminal is committed over the plan's full MLE domain.
    fn permits_terminal_claim_merge(&self) -> bool {
        false
    }
    fn permits_inactive(&self) -> bool {
        false
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str>;
    fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str>;
    fn verify(&self, s: &mut State<'_>, proof: &dyn Any) -> Result<(), &'static str>;
}
/// Prover-only tables and opening data never enter the verifier's state.
pub struct Witness<'a> {
    pub tables: HashMap<Slot, &'a [Scalar]>,
    pub openings: HashMap<Slot, ProverData>,
}
#[derive(Clone, Debug)]
enum ClaimDisposition {
    Pending,
    Processing,
    Reduced(Vec<usize>),
    Merged(usize),
    Closed,
    Deferred,
}
#[derive(Clone)]
struct ClaimRecord {
    slot: Slot,
    source: Option<(Slot, usize)>,
    claim: C,
    disposition: ClaimDisposition,
}
#[derive(Default)]
pub(crate) struct ClaimTrace {
    pending: HashMap<Slot, Vec<usize>>,
    records: Vec<ClaimRecord>,
}
impl ClaimTrace {
    fn push(
        &mut self,
        slot: Slot,
        source: Option<(Slot, usize)>,
        claim: C,
    ) -> Result<usize, &'static str> {
        if self
            .records
            .iter()
            .any(|r| r.slot == slot && r.claim.point == claim.point && r.claim.value != claim.value)
        {
            return Err("conflicting claim at same point");
        }
        let id = self.records.len();
        self.records.push(ClaimRecord {
            slot,
            source,
            claim,
            disposition: ClaimDisposition::Pending,
        });
        self.pending.entry(slot).or_default().push(id);
        Ok(id)
    }
    pub(crate) fn multi_roots(claims: &[(Slot, C)]) -> Result<Self, &'static str> {
        if claims.is_empty() {
            return Err("missing root claims");
        }
        let mut trace = Self::default();
        for (slot, claim) in claims {
            trace.push(*slot, None, claim.clone())?;
        }
        Ok(trace)
    }
    fn take(&mut self, slot: Slot, claim: &C) -> Result<usize, &'static str> {
        let ids = self.pending.get_mut(&slot).ok_or("missing claim record")?;
        if ids.is_empty() {
            return Err("missing claim record");
        }
        let id = ids.remove(0);
        if ids.is_empty() {
            self.pending.remove(&slot);
        }
        let record = self.records.get_mut(id).ok_or("claim record")?;
        if record.slot != slot
            || record.claim.point != claim.point
            || record.claim.value != claim.value
            || !matches!(record.disposition, ClaimDisposition::Pending)
        {
            return Err("claim record mismatch");
        }
        record.disposition = ClaimDisposition::Processing;
        Ok(id)
    }
    fn reduced(&mut self, id: usize, children: Vec<usize>) -> Result<(), &'static str> {
        let record = self.records.get_mut(id).ok_or("claim record")?;
        if !matches!(record.disposition, ClaimDisposition::Processing) {
            return Err("claim disposition");
        }
        record.disposition = ClaimDisposition::Reduced(children);
        Ok(())
    }
    pub(crate) fn merge(
        &mut self,
        slot: Slot,
        inputs: &[C],
        result: C,
    ) -> Result<(), &'static str> {
        let mut ids = Vec::with_capacity(inputs.len());
        for claim in inputs {
            ids.push(self.take(slot, claim)?);
        }
        let merged = self.push(slot, None, result)?;
        for id in ids {
            self.records[id].disposition = ClaimDisposition::Merged(merged);
        }
        Ok(())
    }
    pub(crate) fn close_terminal(&mut self, slot: Slot, inputs: &[C]) -> Result<(), &'static str> {
        for claim in inputs {
            let id = self.take(slot, claim)?;
            self.records[id].disposition = ClaimDisposition::Closed;
        }
        Ok(())
    }
    pub(crate) fn defer_terminal(&mut self, slot: Slot, inputs: &[C]) -> Result<(), &'static str> {
        for claim in inputs {
            let id = self.take(slot, claim)?;
            self.records[id].disposition = ClaimDisposition::Deferred;
        }
        Ok(())
    }
    pub(crate) fn deferred_claims(&self) -> Result<HashMap<Slot, Vec<C>>, &'static str> {
        if !self.complete_inner(true) {
            return Err("incomplete claim trace");
        }
        let mut result = HashMap::<Slot, Vec<C>>::new();
        for record in &self.records {
            if matches!(record.disposition, ClaimDisposition::Deferred) {
                result
                    .entry(record.slot)
                    .or_default()
                    .push(record.claim.clone());
            }
        }
        Ok(result)
    }
    /// Return terminal evaluations only after the complete trace has passed.
    pub(crate) fn closed_claims(&self) -> Result<HashMap<Slot, Vec<C>>, &'static str> {
        if !self.complete() {
            return Err("incomplete claim trace");
        }
        let mut result = HashMap::<Slot, Vec<C>>::new();
        for record in &self.records {
            if matches!(record.disposition, ClaimDisposition::Closed) {
                result
                    .entry(record.slot)
                    .or_default()
                    .push(record.claim.clone());
            }
        }
        Ok(result)
    }
    pub(crate) fn complete(&self) -> bool {
        self.complete_inner(false)
    }
    pub(crate) fn complete_with_deferred(&self) -> bool {
        self.complete_inner(true)
    }
    fn complete_inner(&self, allow_deferred: bool) -> bool {
        if !self.pending.is_empty() || self.records.is_empty() {
            return false;
        }
        self.records
            .iter()
            .enumerate()
            .all(|(id, record)| match &record.disposition {
                ClaimDisposition::Closed => true,
                ClaimDisposition::Deferred => allow_deferred,
                ClaimDisposition::Reduced(children) => children.iter().all(|child| {
                    *child > id
                        && self
                            .records
                            .get(*child)
                            .and_then(|r| r.source)
                            .is_some_and(|(source, _)| source == record.slot)
                }),
                ClaimDisposition::Merged(next) => *next > id && *next < self.records.len(),
                ClaimDisposition::Pending | ClaimDisposition::Processing => false,
            })
    }
}
pub(crate) struct ActivePorts {
    output: Slot,
    inputs: Vec<Slot>,
    next: usize,
    taken: bool,
    allow_inactive: bool,
    emitted: Vec<Slot>,
    parent: Option<usize>,
    children: Vec<usize>,
}
/// Per-request state, indexed by the frozen logical data slot.
#[derive(Default)]
pub(crate) struct DataState<'a> {
    pub(crate) tensor: Option<&'a [Scalar]>,
    pub(crate) commitment: Option<&'a Commitment>,
    pub(crate) opening: Option<ProverData>,
    pub(crate) claims: Vec<C>,
}
pub(crate) fn data_states<'a>(
    roots: &'a HashMap<Slot, Commitment>,
    witness: Option<Witness<'a>>,
) -> HashMap<Slot, DataState<'a>> {
    let mut data = HashMap::<Slot, DataState<'a>>::new();
    for (&slot, root) in roots {
        data.entry(slot).or_default().commitment = Some(root);
    }
    if let Some(w) = witness {
        for (slot, table) in w.tables {
            data.entry(slot).or_default().tensor = Some(table);
        }
        for (slot, opening) in w.openings {
            data.entry(slot).or_default().opening = Some(opening);
        }
    }
    data
}
pub struct State<'a> {
    pub(crate) pcs_identity: Option<crate::numeric::contract::ProofDagId>,
    pub backend: &'a Backend,
    pub(crate) ctx: Option<Context>,
    pub(crate) handoff: Option<Context>,
    pub(crate) target: Option<usize>,
    pub(crate) data: HashMap<Slot, DataState<'a>>,
    pub(crate) trace: ClaimTrace,
    pub(crate) proof: Vec<Option<Item>>,
    pub(crate) cursor: usize,
    pub(crate) bad: bool,
    pub(crate) active: Option<ActivePorts>,
    pub(crate) terminal_merge: bool,
}
impl State<'_> {
    pub fn witness_source(&self, slot: Slot) -> Result<Option<Vec<u8>>, &'static str> {
        self.pcs_identity
            .map(|id| super::execution::witness_source(id, slot))
            .transpose()
    }

    pub fn transcript(&mut self) -> Result<&mut Context, &'static str> {
        self.ctx.as_mut().ok_or("no transcript ownership")
    }
    pub fn take(&mut self, slot: Slot) -> Result<C, &'static str> {
        let active = self.active.as_mut().ok_or("inactive operator")?;
        if active.output != slot || active.taken {
            return Err("wrong output port");
        }
        let claims = &mut self.data.get_mut(&slot).ok_or("missing claim")?.claims;
        if claims.is_empty() {
            return Err("missing claim");
        }
        let claim = claims.remove(0);
        let id = self.trace.take(slot, &claim)?;
        active.parent = Some(id);
        active.taken = true;
        Ok(claim)
    }
    pub fn put(&mut self, slot: Slot, claim: C) -> Result<(), &'static str> {
        let active = self.active.as_mut().ok_or("inactive operator")?;
        if !active.taken || active.inputs.get(active.next) != Some(&slot) {
            return Err("wrong input port");
        }
        let position = active.next;
        let id = self
            .trace
            .push(slot, Some((active.output, position)), claim.clone())?;
        active.children.push(id);
        active.next += 1;
        active.emitted.push(slot);
        self.data.entry(slot).or_default().claims.push(claim);
        Ok(())
    }
    /// A reviewed relation may mark only its next port inactive after verifying
    /// the relation-specific condition authorizing the omission.
    pub fn inactive(&mut self, slot: Slot) -> Result<(), &'static str> {
        let active = self.active.as_mut().ok_or("inactive operator")?;
        if !active.allow_inactive || !active.taken || active.inputs.get(active.next) != Some(&slot)
        {
            return Err("inactive port");
        }
        active.next += 1;
        Ok(())
    }
    pub(crate) fn begin_ports(&mut self, node: &dyn Relation) {
        self.active = Some(ActivePorts {
            output: node.output(),
            inputs: node.inputs(),
            next: 0,
            taken: false,
            allow_inactive: node.permits_inactive(),
            emitted: Vec::new(),
            parent: None,
            children: Vec::new(),
        });
    }
    pub(crate) fn finish_ports(&mut self) -> Result<Vec<Slot>, &'static str> {
        let p = self.active.take().ok_or("inactive operator")?;
        if !p.taken || p.next != p.inputs.len() {
            return Err("unclosed claim ports");
        }
        self.trace
            .reduced(p.parent.ok_or("claim parent")?, p.children)?;
        Ok(p.emitted)
    }
    pub fn table(&self, slot: Slot) -> Result<&[Scalar], &'static str> {
        self.data
            .get(&slot)
            .and_then(|d| d.tensor)
            .ok_or("missing witness")
    }
    pub(crate) fn root(&self, slot: Slot) -> Option<&Commitment> {
        self.data.get(&slot).and_then(|d| d.commitment)
    }
    pub(crate) fn opening(&self, slot: Slot) -> Option<&ProverData> {
        self.data.get(&slot).and_then(|d| d.opening.as_ref())
    }
    pub(crate) fn take_opening(&mut self, slot: Slot) -> Option<ProverData> {
        self.data.get_mut(&slot).and_then(|d| d.opening.take())
    }
    pub(crate) fn take_claims(&mut self, slot: Slot) -> Result<Vec<C>, &'static str> {
        let data = self.data.get_mut(&slot).ok_or("missing claims")?;
        if data.claims.is_empty() {
            return Err("missing claims");
        }
        Ok(std::mem::take(&mut data.claims))
    }
    pub(crate) fn set_claims(&mut self, slot: Slot, claims: Vec<C>) -> Result<(), &'static str> {
        let data = self.data.entry(slot).or_default();
        if !data.claims.is_empty() {
            return Err("claims already pending");
        }
        data.claims = claims;
        Ok(())
    }
    pub(crate) fn claims_snapshot(&self) -> HashMap<Slot, Vec<C>> {
        self.data
            .iter()
            .filter(|(_, d)| !d.claims.is_empty())
            .map(|(slot, d)| (*slot, d.claims.clone()))
            .collect()
    }
    pub(crate) fn pending_count(&self, slot: Slot) -> usize {
        self.data.get(&slot).map(|d| d.claims.len()).unwrap_or(0)
    }
    pub(crate) fn no_pending_claims(&self) -> bool {
        self.data.values().all(|d| d.claims.is_empty())
    }
}
pub(crate) fn bind_slot(ctx: &mut Context, label: &'static [u8], slot: Slot) {
    ctx.append(label, &(slot.0 as u64).to_le_bytes());
}
pub(crate) fn bind_pair(ctx: &mut Context, slot: Slot, value: Scalar) {
    bind_slot(ctx, b"claim-slot", slot);
    ctx.append(b"claim-value", &F::encode(&value));
}
pub(crate) fn eval(table: &[Scalar], p: &[Scalar]) -> Result<Scalar, &'static str> {
    if table.len() != 1usize.checked_shl(p.len() as u32).ok_or("size")? {
        return Err("shape");
    }
    Ok(table
        .iter()
        .enumerate()
        .fold(Scalar::new(0), |sum, (i, v)| {
            sum + *v
                * p.iter().enumerate().fold(Scalar::new(1), |w, (j, r)| {
                    w * if (i >> j) & 1 == 1 {
                        *r
                    } else {
                        Scalar::new(1) - *r
                    }
                })
        }))
}
