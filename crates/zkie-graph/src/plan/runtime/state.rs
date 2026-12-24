use super::*;
pub(super) type C = Claim<Vec<Scalar>, Scalar>;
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
    /// Only a reviewed relation that proves its branch condition may opt in.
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
pub(super) struct ActivePorts {
    output: Slot,
    inputs: Vec<Slot>,
    next: usize,
    taken: bool,
    allow_inactive: bool,
    emitted: Vec<Slot>,
}
pub struct State<'a> {
    pub backend: &'a Backend,
    pub(super) ctx: Option<Context>,
    pub(super) handoff: Option<Context>,
    pub(super) target: Option<usize>,
    pub(super) claims: HashMap<Slot, Vec<C>>,
    pub(super) roots: &'a HashMap<Slot, Commitment>,
    pub(super) witness: Option<Witness<'a>>,
    pub(super) proof: Vec<Option<Item>>,
    pub(super) cursor: usize,
    pub(super) bad: bool,
    pub(super) active: Option<ActivePorts>,
}
impl State<'_> {
    pub fn transcript(&mut self) -> Result<&mut Context, &'static str> {
        self.ctx.as_mut().ok_or("no transcript ownership")
    }
    pub fn take(&mut self, slot: Slot) -> Result<C, &'static str> {
        let active = self.active.as_mut().ok_or("inactive operator")?;
        if active.output != slot || active.taken {
            return Err("wrong output port");
        }
        let claims = self.claims.get_mut(&slot).ok_or("missing claim")?;
        if claims.is_empty() {
            return Err("missing claim");
        }
        let claim = claims.remove(0);
        if claims.is_empty() {
            self.claims.remove(&slot);
        }
        active.taken = true;
        Ok(claim)
    }
    pub fn put(&mut self, slot: Slot, claim: C) -> Result<(), &'static str> {
        let active = self.active.as_mut().ok_or("inactive operator")?;
        if !active.taken || active.inputs.get(active.next) != Some(&slot) {
            return Err("wrong input port");
        }
        active.next += 1;
        active.emitted.push(slot);
        self.claims.entry(slot).or_default().push(claim);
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
    pub(super) fn begin_ports(&mut self, node: &dyn Relation) {
        self.active = Some(ActivePorts {
            output: node.output(),
            inputs: node.inputs(),
            next: 0,
            taken: false,
            allow_inactive: node.permits_inactive(),
            emitted: Vec::new(),
        });
    }
    pub(super) fn finish_ports(&mut self) -> Result<Vec<Slot>, &'static str> {
        let p = self.active.take().ok_or("inactive operator")?;
        if !p.taken || p.next != p.inputs.len() {
            return Err("unclosed claim ports");
        }
        Ok(p.emitted)
    }
    pub fn table(&self, slot: Slot) -> Result<&[Scalar], &'static str> {
        self.witness
            .as_ref()
            .and_then(|w| w.tables.get(&slot).copied())
            .ok_or("missing witness")
    }
}
pub(super) fn bind_slot(ctx: &mut Context, label: &'static [u8], slot: Slot) {
    ctx.append(label, &(slot.0 as u64).to_le_bytes());
}
pub(super) fn bind_pair(ctx: &mut Context, slot: Slot, value: Scalar) {
    bind_slot(ctx, b"claim-slot", slot);
    ctx.append(b"claim-value", &F::encode(&value));
}
pub(super) fn eval(table: &[Scalar], p: &[Scalar]) -> Result<Scalar, &'static str> {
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
