use crate::node::support::*;

/// Uniform Boolean guard with a dynamically inactive input edge. The guard is
/// proven constant and its opened claim must still route to its own producer.
pub struct GuardedSelect {
    pub out: Slot,
    pub guard: Slot,
    pub left: Slot,
    pub right: Slot,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct GuardProof {
    root: Commitment,
    pub(crate) bit: u8,
    constant: crate::node::data_node::affine_adapter::Proof,
    opening: Opening,
}
impl GuardedSelect {
    fn constant_statement(
        root: &Commitment,
        bit: u8,
    ) -> crate::node::data_node::affine_adapter::Statement {
        crate::node::data_node::affine_adapter::Statement {
            roots: vec![root.clone()],
            coefficients: vec![Scalar::new(1)],
            constant: Scalar::new(0) - Scalar::new(bit as u64),
        }
    }
    fn route(
        &self,
        s: &mut State<'_>,
        claim: C,
        bit: u8,
        point: Vec<Scalar>,
    ) -> Result<(), &'static str> {
        s.put(
            self.guard,
            C {
                point,
                value: Scalar::new(bit as u64),
            },
        )?;
        if bit == 1 {
            s.put(self.left, claim)?;
            s.inactive(self.right)
        } else {
            s.inactive(self.left)?;
            s.put(self.right, claim)
        }
    }
}
impl Relation for GuardedSelect {
    fn kind(&self) -> NodeKind {
        NodeKind::Op
    }
    fn output(&self) -> Slot {
        self.out
    }
    fn inputs(&self) -> Vec<Slot> {
        vec![self.guard, self.left, self.right]
    }
    fn numeric_version(&self) -> Option<&'static [u8]> {
        Some(b"guarded-select-uniform-bit-v1")
    }
    fn permits_inactive(&self) -> bool {
        true
    }
    fn bind(&self, c: &mut Context) {
        c.append(b"node-type", b"guarded-select-uniform-bit-v1");
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
        let guard = s.input(self.guard)?;
        if guard.len() != 256 {
            return Err("guard shape");
        }
        let bit = guard[0];
        if (bit != Scalar::new(0) && bit != Scalar::new(1)) || guard.iter().any(|&v| v != bit) {
            return Err("guard value");
        }
        let out = if bit == Scalar::new(1) {
            s.input(self.left)?
        } else {
            s.input(self.right)?
        }
        .to_vec();
        s.output(self.out, out)
    }
    fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str> {
        let claim = s.take(self.out)?;
        let guard = s.table(self.guard)?.to_vec();
        if guard.len() != 256 {
            return Err("guard shape");
        }
        let bit = if guard[0] == Scalar::new(0) {
            0
        } else if guard[0] == Scalar::new(1) {
            1
        } else {
            return Err("guard bit");
        };
        if guard.iter().any(|&v| v != Scalar::new(bit as u64)) {
            return Err("guard not uniform");
        }
        let b = s.backend;
        let (root, data) = b
            .commit(&guard, &mut b.context())
            .map_err(|_| "guard commit")?;
        let constant = crate::node::data_node::affine_adapter::prove(
            b,
            &Self::constant_statement(&root, bit),
            &[data.clone()],
        )?;
        let ctx = s.transcript()?;
        b.bind_commitment(&root, ctx).map_err(|_| "guard bind")?;
        ctx.append(b"guard-bit", &[bit]);
        let point: Vec<_> = (0..8).map(|_| ctx.challenge(b"guard-point")).collect();
        let (opening, value) =
            crate::node::data_node::whir_open(b, DataKind::Dynamic, &root, data, &point, ctx)?;
        if value != Scalar::new(bit as u64) {
            return Err("guard opening");
        }
        self.route(s, claim, bit, point)?;
        Ok(Rc::new(GuardProof {
            root,
            bit,
            constant,
            opening,
        }))
    }
    fn verify(&self, s: &mut State<'_>, p: &dyn Any) -> Result<(), &'static str> {
        let p = p.downcast_ref::<GuardProof>().ok_or("guard proof")?;
        if p.bit > 1 {
            return Err("guard bit");
        }
        let claim = s.take(self.out)?;
        let b = s.backend;
        crate::node::data_node::affine_adapter::verify(
            b,
            &Self::constant_statement(&p.root, p.bit),
            &p.constant,
        )?;
        let ctx = s.transcript()?;
        b.bind_commitment(&p.root, ctx).map_err(|_| "guard bind")?;
        ctx.append(b"guard-bit", &[p.bit]);
        let point: Vec<_> = (0..8).map(|_| ctx.challenge(b"guard-point")).collect();
        crate::node::data_node::whir_verify(
            b,
            DataKind::Dynamic,
            &p.root,
            &point,
            &Scalar::new(p.bit as u64),
            &p.opening,
            ctx,
        )?;
        self.route(s, claim, p.bit, point)
    }
}
