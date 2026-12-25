//! Native-dimension terminal for a full broadcast or a zero-padded slice.
use crate::node::data_node::GraphBoundary;
use crate::node::support::*;
use p3_field::PrimeField64;
use zkie_core::protocols::opening::OpeningRole;
use zkie_core::protocols::tensor::{axis_map::AxisMap, broadcast as tensor_broadcast};

pub struct NativeTerminal {
    pub slot: Slot,
    pub is_static: bool,
    pub map: AxisMap,
    /// Omitted coordinates constrained to zero for a sparse embedding.
    pub zero_axes: Vec<usize>,
}
impl NativeTerminal {
    fn validate_claim(&self, claim: &C) -> Result<(), &'static str> {
        self.map.source_point(&claim.point)?;
        if self
            .zero_axes
            .iter()
            .any(|&i| claim.point.get(i) != Some(&Scalar::new(0)))
        {
            return Err("native sparse coordinate");
        }
        Ok(())
    }
    fn role(&self) -> OpeningRole {
        if self.is_static {
            OpeningRole::Static
        } else {
            OpeningRole::Dynamic
        }
    }
    fn bind_opening(s: &mut State<'_>, slot: Slot, i: usize) -> Result<Vec<u8>, &'static str> {
        bind_slot(s.transcript()?, b"native-terminal-slot", slot);
        s.transcript()?
            .append(b"native-opening-index", &(i as u64).to_le_bytes());
        Ok(s.transcript()?
            .challenge(b"native-opening-binding")
            .as_canonical_u64()
            .to_le_bytes()
            .to_vec())
    }
    fn absorb(s: &mut State<'_>, opening: &Opening) -> Result<(), &'static str> {
        let encoded = bincode::serialize(opening).map_err(|_| "native opening encoding")?;
        s.transcript()?.append(b"native-opening-proof", &encoded);
        Ok(())
    }
}
impl Relation for NativeTerminal {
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
        Some(b"whir-native-broadcast-terminal-v1")
    }
    fn numeric_configuration(&self) -> Vec<u8> {
        let mut out = vec![u8::from(self.is_static)];
        out.extend_from_slice(&(self.map.tensor_variables() as u64).to_le_bytes());
        for &a in self.map.axes() {
            out.extend_from_slice(&(a as u64).to_le_bytes());
        }
        out.extend_from_slice(&(Backend::minimum_num_variables() as u64).to_le_bytes());
        out.push(255);
        for &a in &self.zero_axes {
            out.extend_from_slice(&(a as u64).to_le_bytes());
        }
        out
    }
    fn bind(&self, c: &mut Context) {
        c.append(b"node-type", b"whir-native-broadcast-terminal-v1");
        c.append(b"native-configuration", &self.numeric_configuration());
    }
    fn compute(&self, _: &mut ComputeState) -> Result<(), &'static str> {
        Err("missing terminal input")
    }
    fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str> {
        let claims = s.take_claims(self.slot)?;
        if claims.is_empty() {
            return Err("empty terminal claims");
        }
        let root = s.root(self.slot).ok_or("root")?.clone();
        let data = s.take_opening(self.slot).ok_or("opening data")?;
        let n = self
            .map
            .source_variables()
            .max(Backend::minimum_num_variables());
        let b = s
            .backend
            .with_num_variables(n)
            .map_err(|_| "native backend")?;
        let backend_map = AxisMap::new(n, (0..n).collect())?;
        let mut proofs = Vec::with_capacity(claims.len());
        for (i, claim) in claims.iter().enumerate() {
            self.validate_claim(claim)?;
            let binding = Self::bind_opening(s, self.slot, i)?;
            let mut point = self.map.source_point(&claim.point)?;
            point.resize(n, Scalar::new(0));
            let (value, opening) = tensor_broadcast::prove_native(
                &GraphBoundary,
                &b,
                self.role(),
                &root,
                &data,
                &backend_map,
                &point,
                &binding,
            )?;
            if value != claim.value {
                return Err("native claim mismatch");
            }
            Self::absorb(s, &opening)?;
            proofs.push(opening);
        }
        Ok(Rc::new(proofs))
    }
    fn verify(&self, s: &mut State<'_>, p: &dyn Any) -> Result<(), &'static str> {
        let claims = s.take_claims(self.slot)?;
        let proofs = p.downcast_ref::<Vec<Opening>>().ok_or("opening proofs")?;
        if claims.is_empty() || claims.len() != proofs.len() {
            return Err("opening count");
        }
        let root = s.root(self.slot).ok_or("root")?.clone();
        let n = self
            .map
            .source_variables()
            .max(Backend::minimum_num_variables());
        let b = s
            .backend
            .with_num_variables(n)
            .map_err(|_| "native backend")?;
        let backend_map = AxisMap::new(n, (0..n).collect())?;
        for (i, (claim, opening)) in claims.iter().zip(proofs).enumerate() {
            self.validate_claim(claim)?;
            let binding = Self::bind_opening(s, self.slot, i)?;
            let mut point = self.map.source_point(&claim.point)?;
            point.resize(n, Scalar::new(0));
            tensor_broadcast::verify_native(
                &GraphBoundary,
                &b,
                self.role(),
                &root,
                &backend_map,
                &point,
                claim.value,
                &binding,
                opening,
            )?;
            Self::absorb(s, opening)?;
        }
        Ok(())
    }
}
