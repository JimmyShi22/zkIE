mod compute;
mod prove;
mod verify;
// Each feature chunk contains 256 features across the entire token batch.
use crate::{
    builder::Builder, numeric::contract::CompiledSpec, plan::execution::Slot, plan::runtime::Plan,
};
use std::collections::BTreeMap;
/// A design-time quality budget. It is not a proof of FP32 equivalence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortBudget {
    pub reference: &'static str,
    pub metric: &'static str,
    pub aggregation: &'static str,
    pub domain: &'static str,
    pub numerator: u64,
    pub denominator: u64,
    pub worst_case: bool,
}
/// Frozen per-instance numerical contracts for the six logical tensor ports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortPrecision {
    pub fraction_bits: u8,
    pub total_bits: u8,
    pub min: i64,
    pub max: i64,
    pub zero_point: i64,
    pub budget: PortBudget,
}
impl PortPrecision {
    fn validate(self) -> Result<(), &'static str> {
        if self.zero_point != 0
            || self.budget.denominator == 0
            || self.budget.reference.is_empty()
            || self.budget.metric.is_empty()
            || self.budget.aggregation.is_empty()
            || self.budget.domain.is_empty()
            || self.total_bits == 0
            || self.total_bits > 62
            || self.fraction_bits >= self.total_bits
        {
            return Err("tensor port precision");
        }
        let limit = 1i128 << (self.total_bits - 1);
        if self.min > self.max || i128::from(self.min) < -limit || i128::from(self.max) >= limit {
            return Err("tensor port range");
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortPrecisions {
    pub x: PortPrecision,
    pub a: PortPrecision,
    pub b: PortPrecision,
    pub gamma: PortPrecision,
    pub beta: PortPrecision,
    pub y: PortPrecision,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub ports: PortPrecisions,
    pub floor: zkie_core::protocols::division::constant_floor::Config,
    pub mean: zkie_core::protocols::division::constant_divisor::Config,
    pub sqrt_bits: u8,
    pub epsilon: u128,
    pub target: u128,
    pub l_min: u128,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub tokens: usize,
    pub lanes: usize,
    pub feature_bits: u8,
    pub features_per_chunk: usize,
    pub chunks: usize,
}
impl Layout {
    pub fn new(tokens: usize, features: usize) -> Result<Self, &'static str> {
        if !tokens.is_power_of_two() || !(2..=1024).contains(&tokens) {
            return Err("unsupported token batch");
        }
        let features_per_chunk = 256;
        let lanes = tokens
            .checked_mul(features_per_chunk)
            .ok_or("shape overflow")?;
        if features == 0 || features % features_per_chunk != 0 || lanes > (1 << 20) {
            return Err("unsupported feature layout");
        }
        Ok(Self {
            tokens,
            lanes,
            feature_bits: features_per_chunk.trailing_zeros() as u8,
            features_per_chunk,
            chunks: features / features_per_chunk,
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Mean,
    Scale,
    MeanRows,
    ScaleRows,
    Squares(usize),
    Output(usize),
}
pub struct Built {
    pub plan: Plan,
    pub slots: BTreeMap<String, Slot>,
    pub root: Slot,
}
/// The existing PCS needs at least 32 lanes. Smaller row batches retain the
/// already validated feature-domain path; this is not an alternate model.
pub fn relation_kinds(layout: Layout, virtual_inputs: bool) -> Vec<Kind> {
    let mut v = if virtual_inputs && layout.tokens >= 32 {
        let mut v = vec![Kind::MeanRows, Kind::ScaleRows];
        v.extend((0..layout.chunks).map(Kind::Squares));
        v
    } else {
        vec![Kind::Mean, Kind::Scale]
    };
    v.extend((0..layout.chunks).map(Kind::Output));
    v
}
impl Kind {
    pub fn is_row_domain(self) -> bool {
        matches!(self, Self::MeanRows | Self::ScaleRows)
    }
}
mod relations;
pub use relations::build;
/// One tensor relation, internally composed from mean, scale and feature
/// proofs. All subproofs share the caller's named terminal commitments.
/// The verifier must authenticate the supplied terminal roots and public output.
pub struct LayerNorm {
    layout: Layout,
    config: Config,
    virtual_inputs: bool,
}
/// A receipt is issued only after all internal plans finish successfully.
pub struct Coverage {
    ports: [bool; 6],
}
impl Coverage {
    pub fn has(&self, port: TensorPort) -> bool {
        let i = match port {
            TensorPort::X => 0,
            TensorPort::A => 1,
            TensorPort::B => 2,
            TensorPort::Gamma => 3,
            TensorPort::Beta => 4,
            TensorPort::Y => 5,
        };
        self.ports[i]
    }
}
impl LayerNorm {
    pub fn new(layout: Layout, config: Config) -> Result<Self, &'static str> {
        let features = layout
            .chunks
            .checked_mul(layout.features_per_chunk)
            .ok_or("feature shape")?;
        if Layout::new(layout.tokens, features)? != layout {
            return Err("tensor shape");
        }
        if config.mean.divisor as usize != features {
            return Err("mean divisor");
        }
        config.floor.validate()?;
        config.mean.validate()?;
        zkie_core::protocols::division::integer_sqrt::ranges(config.sqrt_bits)?;
        for precision in [
            config.ports.x,
            config.ports.a,
            config.ports.b,
            config.ports.gamma,
            config.ports.beta,
            config.ports.y,
        ] {
            precision.validate()?;
        }
        if config.ports.x != config.ports.a {
            return Err("mean port precision");
        }
        if config.epsilon == 0
            || config.target == 0
            || config.l_min == 0
            || [config.epsilon, config.target, config.l_min]
                .iter()
                .any(|&v| v > i64::MAX as u128)
        {
            return Err("tensor configuration");
        }
        Ok(Self {
            layout,
            config,
            virtual_inputs: false,
        })
    }

    /// Defer all input chunks to their enclosing producer or public terminal.
    pub fn with_virtual_inputs(mut self) -> Self {
        self.virtual_inputs = true;
        self
    }

    /// Canonical logical port shape, data role and instance precision.
    pub fn canonical_port_specs(&self) -> Vec<u8> {
        let mut out = b"layer-norm-tensor-port-spec-v1".to_vec();
        let features = self.layout.chunks * self.layout.features_per_chunk;
        for (tag, shape, precision, kind) in [
            (
                0u8,
                vec![self.layout.tokens, features],
                self.config.ports.x,
                0u8,
            ),
            (1, vec![self.layout.tokens], self.config.ports.a, 0),
            (2, vec![self.layout.tokens], self.config.ports.b, 0),
            (3, vec![features], self.config.ports.gamma, 1),
            (4, vec![features], self.config.ports.beta, 1),
            (
                5,
                vec![self.layout.tokens, features],
                self.config.ports.y,
                0,
            ),
        ] {
            out.extend([tag, kind, precision.fraction_bits, precision.total_bits]);
            out.extend(precision.min.to_le_bytes());
            out.extend(precision.max.to_le_bytes());
            out.extend(precision.zero_point.to_le_bytes());
            let budget = precision.budget;
            for field in [
                budget.reference,
                budget.metric,
                budget.aggregation,
                budget.domain,
            ] {
                out.extend((field.len() as u64).to_le_bytes());
                out.extend(field.as_bytes());
            }
            out.extend(budget.numerator.to_le_bytes());
            out.extend(budget.denominator.to_le_bytes());
            out.push(u8::from(budget.worst_case));
            out.extend((shape.len() as u64).to_le_bytes());
            for n in shape {
                out.extend((n as u64).to_le_bytes());
            }
        }
        out
    }
    fn coverage(
        &self,
        specs: &[CompiledSpec],
        completed: &[Kind],
    ) -> Result<Coverage, &'static str> {
        let kinds = self.kinds();
        if specs.len() != kinds.len() || completed != kinds {
            return Err("tensor coverage shape");
        }
        let mut ports = [false; 6];
        let mut output_chunks = vec![false; self.layout.chunks];
        for (i, kind) in kinds.into_iter().enumerate() {
            let built = self.plan(kind, Some(&specs[i]))?;
            let positions = built.plan.numeric_port_slots()?;
            if !built
                .plan
                .numeric_nodes()?
                .iter()
                .any(|(slot, inputs, _)| *slot == built.root && !inputs.is_empty())
            {
                return Err("tensor output coverage");
            }
            let mut expected = std::collections::BTreeSet::new();
            match kind {
                Kind::Mean | Kind::MeanRows => {
                    for c in 0..self.layout.chunks {
                        expected.insert(format!("x{c}"));
                    }
                    expected.insert("a".into());
                }
                Kind::Scale | Kind::ScaleRows => {
                    for c in 0..self.layout.chunks {
                        expected.insert(format!("x{c}"));
                    }
                    if !relations::lower_max_is_redundant(self.layout, self.config) {
                        expected.insert("lmin".into());
                    }
                    for n in ["b", "epsilon", "one", "target"] {
                        expected.insert(n.into());
                    }
                    if kind == Kind::Scale {
                        expected.insert("a".into());
                    }
                }
                Kind::Squares(c) => {
                    expected.insert(format!("x{c}"));
                    expected.insert("a".into());
                }
                Kind::Output(c) => {
                    for n in [
                        format!("x{c}"),
                        "a".into(),
                        "b".into(),
                        format!("gamma{c}"),
                        format!("beta{c}"),
                    ] {
                        expected.insert(n);
                    }
                }
            }
            if built
                .slots
                .keys()
                .cloned()
                .collect::<std::collections::BTreeSet<_>>()
                != expected
            {
                return Err("tensor terminal coverage");
            }
            for (name, slot) in &built.slots {
                if !positions.iter().any(|(_, _, candidate)| candidate == slot) {
                    return Err("tensor terminal port coverage");
                }
                if name.starts_with('x') {
                    ports[0] = true;
                }
                if name == "a" {
                    ports[1] = true;
                }
                if name == "b" {
                    ports[2] = true;
                }
                if name.starts_with("gamma") {
                    ports[3] = true;
                }
                if name.starts_with("beta") {
                    ports[4] = true;
                }
            }
            if let Kind::Output(chunk) = kind {
                output_chunks[chunk] = true;
            }
        }
        ports[5] = output_chunks.iter().all(|covered| *covered);
        if ports.iter().any(|covered| !covered) {
            return Err("tensor port coverage");
        }
        Ok(Coverage { ports })
    }
    pub fn kinds(&self) -> Vec<Kind> {
        relation_kinds(self.layout, self.virtual_inputs)
    }
    pub fn plan(&self, kind: Kind, spec: Option<&CompiledSpec>) -> Result<Built, &'static str> {
        if !self.kinds().contains(&kind) {
            return Err("unselected layer norm relation");
        }
        relations::build_mode(self.layout, kind, self.config, spec, self.virtual_inputs)
    }
}
fn signed(x: i64) -> zkie_core::pcs::whir::Scalar {
    use zkie_core::pcs::whir::Scalar;
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
pub fn is_public_constant(name: &str) -> bool {
    matches!(name, "epsilon" | "one" | "lmin" | "target")
}

fn roots(
    slots: &BTreeMap<String, Slot>,
    dynamic: &BTreeMap<String, zkie_core::pcs::whir::Commitment>,
    statics: &BTreeMap<String, zkie_core::pcs::whir::Commitment>,
) -> Result<std::collections::HashMap<Slot, zkie_core::pcs::whir::Commitment>, &'static str> {
    slots
        .iter()
        .filter(|(name, _)| !is_public_constant(name))
        .map(|(n, s)| {
            Ok((
                *s,
                dynamic
                    .get(n)
                    .or_else(|| statics.get(n))
                    .ok_or("tensor root")?
                    .clone(),
            ))
        })
        .collect()
}

/// Logical boundary of the tensor relation. The inner plans authenticate
/// the actual data claims; these six ports group their committed chunks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorPort {
    X,
    A,
    B,
    Gamma,
    Beta,
    Y,
}
const TENSOR_PORTS: [TensorPort; 6] = [
    TensorPort::X,
    TensorPort::A,
    TensorPort::B,
    TensorPort::Gamma,
    TensorPort::Beta,
    TensorPort::Y,
];
/// A verifier-owned execution context must invoke the fixed tensor relation
/// and account for each logical data port after all internal claims close.
pub trait TensorRuntime {
    fn tensor(
        &mut self,
        op: &LayerNorm,
        phase: crate::plan::execution::Phase,
    ) -> Result<(), &'static str>;
    fn data(
        &mut self,
        port: TensorPort,
        phase: crate::plan::execution::Phase,
    ) -> Result<(), &'static str>;
}
struct TensorOpNode {
    op: LayerNorm,
    ports: Vec<(crate::PortId, Slot)>,
}
struct TensorDataNode {
    port: TensorPort,
    id: crate::PortId,
    slot: Slot,
}
impl<C: TensorRuntime> crate::plan::execution::ExecutableNode<C> for TensorOpNode {
    type Error = &'static str;
    fn kind(&self) -> crate::NodeKind {
        crate::NodeKind::Op
    }
    fn claim_ports(&self) -> Vec<(crate::PortId, Slot)> {
        self.ports.clone()
    }
    fn compute(&self, c: &mut C) -> Result<(), Self::Error> {
        c.tensor(&self.op, crate::plan::execution::Phase::Compute)
    }
    fn prove(&self, c: &mut C) -> Result<(), Self::Error> {
        c.tensor(&self.op, crate::plan::execution::Phase::Prove)
    }
    fn verify(&self, c: &mut C) -> Result<(), Self::Error> {
        c.tensor(&self.op, crate::plan::execution::Phase::Verify)
    }
}
impl<C: TensorRuntime> crate::plan::execution::ExecutableNode<C> for TensorDataNode {
    type Error = &'static str;
    fn kind(&self) -> crate::NodeKind {
        crate::NodeKind::Data
    }
    fn claim_ports(&self) -> Vec<(crate::PortId, Slot)> {
        vec![(self.id, self.slot)]
    }
    fn compute(&self, c: &mut C) -> Result<(), Self::Error> {
        c.data(self.port, crate::plan::execution::Phase::Compute)
    }
    fn prove(&self, c: &mut C) -> Result<(), Self::Error> {
        c.data(self.port, crate::plan::execution::Phase::Prove)
    }
    fn verify(&self, c: &mut C) -> Result<(), Self::Error> {
        c.data(self.port, crate::plan::execution::Phase::Verify)
    }
}
fn parent_graph() -> Result<
    (
        crate::Graph,
        crate::NodeId,
        Vec<(crate::NodeId, crate::PortId, crate::PortId, Slot)>,
    ),
    &'static str,
> {
    use crate::{Direction, Edge, EdgeKind, Graph, NodeKind, Port};
    let mut g = Graph::default();
    let op = g.add_node(NodeKind::Op);
    let mut edges = Vec::new();
    for i in 0..TENSOR_PORTS.len() {
        let data = g.add_node(NodeKind::Data);
        let from = g
            .add_port(Port {
                node: op,
                kind: EdgeKind::Claim,
                direction: Direction::Output,
            })
            .map_err(|_| "op port")?;
        let to = g
            .add_port(Port {
                node: data,
                kind: EdgeKind::Claim,
                direction: Direction::Input,
            })
            .map_err(|_| "data port")?;
        g.add_edge(Edge {
            from,
            to,
            kind: EdgeKind::Claim,
        })
        .map_err(|_| "tensor edge")?;
        g.add_numeric_binding(crate::port::NumericBinding {
            op_port: from,
            data,
            role: match TENSOR_PORTS[i] {
                TensorPort::X | TensorPort::Gamma | TensorPort::Beta => {
                    crate::port::ComputeRole::Read
                }
                TensorPort::A | TensorPort::B | TensorPort::Y => crate::port::ComputeRole::Write,
            },
        })
        .map_err(|_| "tensor binding")?;
        edges.push((data, from, to, Slot(i)));
    }
    Ok((g, op, edges))
}
/// Canonical outer topology is bound into the model's ProofDAGId.
pub fn topology() -> Result<Vec<u8>, &'static str> {
    Ok(parent_graph()?.0.canonical_topology())
}
/// Build a one-operator tensor program; relation subprotocols stay internal.
pub fn program<C: TensorRuntime>(
    op: LayerNorm,
) -> Result<crate::plan::execution::Program<C, &'static str>, &'static str> {
    use crate::plan::execution::{ExecutableNode, Program};
    let (g, id, ports) = parent_graph()?;
    let mut order = vec![id];
    let op_ports = ports
        .iter()
        .map(|(_, from, _, slot)| (*from, *slot))
        .collect();
    let mut nodes: Vec<(
        crate::NodeId,
        Box<dyn ExecutableNode<C, Error = &'static str>>,
    )> = vec![(
        id,
        Box::new(TensorOpNode {
            op,
            ports: op_ports,
        }),
    )];
    for (i, (id, _, to, slot)) in ports.into_iter().enumerate() {
        order.push(id);
        nodes.push((
            id,
            Box::new(TensorDataNode {
                port: TENSOR_PORTS[i],
                id: to,
                slot,
            }),
        ));
    }
    Program::new(g, order, nodes).map_err(|_| "tensor program")
}

pub mod virtual_input;

/// Consequence of the existing scale relation: q=sum(delta²)+epsilon,
/// l=max(floor(sqrt(q))+1,l_min), b=floor(target/l).
/// Thus |delta*b| < target for epsilon>0. Two Euclidean floors
/// contribute at most one integer unit each. This changes no relation.
pub fn normalized_affine_bound(
    target: u128,
    shift: u32,
    gamma_abs: u128,
    beta_abs: u128,
) -> Result<i64, &'static str> {
    let scale = 1u128.checked_shl(shift).ok_or("LN bound scale")?;
    let z = target.checked_add(scale - 1).ok_or("LN bound")? / scale;
    let y = z
        .checked_mul(gamma_abs)
        .and_then(|v| v.checked_add(scale - 1))
        .ok_or("LN bound")?
        / scale;
    i64::try_from(y.checked_add(beta_abs).ok_or("LN bound")?).map_err(|_| "LN bound")
}
