//! Real WHIR proof composition; this is not a production proof encoding.
use std::{cell::Cell, collections::HashMap, rc::Rc};
use zkie_core::pcs::whir::{Backend, Commitment, GoldilocksSumcheckField as F, Parameters, Scalar};
use zkie_core::{protocols::sumcheck::sumcheck::Field, Transcript};
use zkie_graph::node::{Add, Mul, Terminal, Virtual};
use zkie_graph::plan::execution::{Phase, Program, Slot};
use zkie_graph::plan::runtime::{ComputeState, Item, Plan, Relation, State, Witness};
use zkie_graph::{Claim, NodeKind};

#[derive(Clone)]
enum Expr {
    Leaf(u64),
    Add(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    Double(Box<Expr>),
}
fn add(a: Expr, b: Expr) -> Expr {
    Expr::Add(Box::new(a), Box::new(b))
}
fn mul(a: Expr, b: Expr) -> Expr {
    Expr::Mul(Box::new(a), Box::new(b))
}
fn double(a: Expr) -> Expr {
    Expr::Double(Box::new(a))
}
fn leaf(i: u64) -> Expr {
    Expr::Leaf(i)
}
fn drive<'a>(
    p: &Program<State<'a>, &'static str>,
    s: &mut State<'a>,
    phase: Phase,
) -> Result<(), &'static str> {
    zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
}
fn drive_compute(
    p: &Program<ComputeState, &'static str>,
    s: &mut ComputeState,
    phase: Phase,
) -> Result<(), &'static str> {
    zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
}
fn fresh(next: &mut usize) -> Slot {
    let s = Slot(*next);
    *next += 1;
    s
}
/// This extra relation is defined only in the model/test assembly layer. The
/// generic Graph and Engine do not need a new match arm or a proof structure.
struct Double {
    out: Slot,
    input: Slot,
}
impl Relation for Double {
    fn kind(&self) -> NodeKind {
        NodeKind::Op
    }
    fn output(&self) -> Slot {
        self.out
    }
    fn inputs(&self) -> Vec<Slot> {
        vec![self.input]
    }
    fn bind(&self, c: &mut zkie_core::pcs::whir::Context) {
        c.append(b"node-type", b"test-double-v1");
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
        let v = s.input(self.input)?.iter().map(|x| *x + *x).collect();
        s.output(self.out, v)
    }
    fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str> {
        let c = s.take(self.out)?;
        let a = eval(s.table(self.input)?, &c.point);
        if c.value != a + a {
            return Err("double");
        }
        s.transcript()?.append(b"test-double-input", &F::encode(&a));
        s.put(
            self.input,
            Claim {
                point: c.point,
                value: a,
            },
        )?;
        Ok(Rc::new(a))
    }
    fn verify(&self, s: &mut State<'_>, p: &dyn std::any::Any) -> Result<(), &'static str> {
        let &a = p.downcast_ref::<Scalar>().ok_or("double proof")?;
        let c = s.take(self.out)?;
        if c.value != a + a {
            return Err("double");
        }
        s.transcript()?.append(b"test-double-input", &F::encode(&a));
        s.put(
            self.input,
            Claim {
                point: c.point,
                value: a,
            },
        )
    }
}
fn eval(table: &[Scalar], p: &[Scalar]) -> Scalar {
    table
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
        })
}
fn plan(nodes: Vec<Box<dyn Relation>>) -> Plan {
    let ops: Vec<_> = nodes
        .iter()
        .filter(|n| n.kind() == NodeKind::Op)
        .map(|n| n.output())
        .collect();
    let links = ops.windows(2).map(|w| (w[0], w[1])).collect();
    Plan::new(nodes, Slot(0), links).unwrap()
}
fn skeleton(e: &Expr, out: Slot, next: &mut usize, nodes: &mut Vec<Box<dyn Relation>>) {
    match e {
        Expr::Leaf(_) => nodes.push(Box::new(Terminal { slot: out })),
        Expr::Add(a, b) | Expr::Mul(a, b) => {
            let l = fresh(next);
            let r = fresh(next);
            if matches!(e, Expr::Add(..)) {
                nodes.push(Box::new(Add {
                    out,
                    left: l,
                    right: r,
                }));
            } else {
                nodes.push(Box::new(Mul {
                    out,
                    left: l,
                    right: r,
                }));
            }
            skeleton_child(a, l, next, nodes);
            skeleton_child(b, r, next, nodes);
        }
        Expr::Double(a) => {
            let i = fresh(next);
            nodes.push(Box::new(Double { out, input: i }));
            skeleton_child(a, i, next, nodes);
        }
    }
}
fn skeleton_child(e: &Expr, port: Slot, next: &mut usize, nodes: &mut Vec<Box<dyn Relation>>) {
    if matches!(e, Expr::Leaf(_)) {
        skeleton(e, port, next, nodes)
    } else {
        let upstream = fresh(next);
        nodes.push(Box::new(Virtual {
            out: port,
            upstream,
        }));
        skeleton(e, upstream, next, nodes);
    }
}
fn verifier_plan(e: &Expr) -> Plan {
    let mut nodes: Vec<Box<dyn Relation>> = vec![];
    let mut next = 1;
    skeleton(e, Slot(0), &mut next, &mut nodes);
    plan(nodes)
}
fn run_case(e: Expr, alter_output: bool) -> bool {
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let plan = verifier_plan(&e);
    let tables = only_leaves(&e);
    let mut output: Vec<_> = native(&e)
        .into_iter()
        .map(|x| Scalar::new(x as u64))
        .collect();
    let mut roots: HashMap<Slot, Commitment> = HashMap::new();
    let mut openings = HashMap::new();
    for (slot, table) in &tables {
        let (r, d) = backend.commit(table, &mut backend.context()).unwrap();
        roots.insert(*slot, r);
        openings.insert(*slot, d);
    }
    let inputs: Vec<_> = roots.keys().map(|s| (*s, tables[s].as_slice())).collect();
    let computed = plan.compute_from_terminals(&inputs, drive_compute).unwrap();
    let witness = Witness {
        tables: computed.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
        openings,
    };
    let proof = plan
        .prove(&backend, &roots, witness, &output, drive)
        .unwrap();
    if alter_output {
        output[0] += Scalar::new(1);
    }
    let verifier = verifier_plan(&e);
    verifier
        .verify(&backend, &roots, &output, &proof, drive)
        .is_ok()
}
#[test]
fn different_real_trees_and_independently_constructed_verifiers() {
    let cases = [
        mul(mul(leaf(1), leaf(2)), leaf(3)),
        add(mul(add(leaf(1), leaf(2)), leaf(3)), leaf(4)),
        mul(add(mul(leaf(1), leaf(2)), leaf(3)), leaf(4)),
        add(mul(leaf(1), leaf(2)), mul(leaf(3), leaf(4))),
        double(mul(leaf(1), leaf(2))),
    ];
    for e in cases {
        assert!(run_case(e.clone(), false));
        assert!(!run_case(e, true));
    }
}
struct FakeLeaf;
impl Relation for FakeLeaf {
    fn kind(&self) -> NodeKind {
        NodeKind::Data
    }
    fn output(&self) -> Slot {
        Slot(0)
    }
    fn inputs(&self) -> Vec<Slot> {
        vec![]
    }
    fn bind(&self, _: &mut zkie_core::pcs::whir::Context) {}
    fn compute(&self, _: &mut ComputeState) -> Result<(), &'static str> {
        Ok(())
    }
    fn prove(&self, _: &mut State<'_>) -> Result<Item, &'static str> {
        Ok(Rc::new(()))
    }
    fn verify(&self, _: &mut State<'_>, _: &dyn std::any::Any) -> Result<(), &'static str> {
        Ok(())
    }
}
#[test]
fn untrusted_leaf_cannot_replace_a_committed_terminal() {
    assert!(Plan::new(vec![Box::new(FakeLeaf)], Slot(0), vec![]).is_err());
}
// Exactly representable nonnegative integers for this small test only; not a
// rounding policy or a general float-to-field soundness claim.
fn native(e: &Expr) -> Vec<f64> {
    match e {
        Expr::Leaf(i) => (0..256).map(|j| (*i + j as u64 + 1) as f64).collect(),
        Expr::Add(a, b) => native(a)
            .iter()
            .zip(native(b))
            .map(|(a, b)| a + b)
            .collect(),
        Expr::Mul(a, b) => native(a)
            .iter()
            .zip(native(b))
            .map(|(a, b)| a * b)
            .collect(),
        Expr::Double(a) => native(a).iter().map(|a| a + a).collect(),
    }
}
fn leaf_hints(e: &Expr, out: Slot, next: &mut usize, leaves: &mut HashMap<Slot, Vec<Scalar>>) {
    match e {
        Expr::Leaf(i) => {
            leaves.insert(
                out,
                (0..256).map(|j| Scalar::new(*i + j as u64 + 1)).collect(),
            );
        }
        Expr::Add(a, b) | Expr::Mul(a, b) => {
            let l = fresh(next);
            let r = fresh(next);
            leaf_child(a, l, next, leaves);
            leaf_child(b, r, next, leaves);
        }
        Expr::Double(a) => {
            let i = fresh(next);
            leaf_child(a, i, next, leaves);
        }
    }
}
fn leaf_child(e: &Expr, slot: Slot, next: &mut usize, leaves: &mut HashMap<Slot, Vec<Scalar>>) {
    let s = if matches!(e, Expr::Leaf(_)) {
        slot
    } else {
        fresh(next)
    };
    leaf_hints(e, s, next, leaves);
}
fn only_leaves(e: &Expr) -> HashMap<Slot, Vec<Scalar>> {
    let mut values = HashMap::new();
    leaf_hints(e, Slot(0), &mut 1, &mut values);
    values
}
#[test]
fn missing_transcript_edges_rejected_and_shared_claim_allowed() {
    let expr = mul(mul(leaf(1), leaf(2)), leaf(3));
    let mut nodes: Vec<Box<dyn Relation>> = vec![];
    let mut next = 1;
    skeleton(&expr, Slot(0), &mut next, &mut nodes);
    assert!(Plan::new(nodes, Slot(0), vec![]).is_err());
    let mut nodes: Vec<Box<dyn Relation>> = vec![];
    let mut next = 1;
    skeleton(&expr, Slot(0), &mut next, &mut nodes);
    let ops: Vec<_> = nodes
        .iter()
        .filter(|n| n.kind() == NodeKind::Op)
        .map(|n| n.output())
        .collect();
    assert!(Plan::new(nodes, Slot(0), vec![(ops[1], ops[0])]).is_err());
    let nodes: Vec<Box<dyn Relation>> = vec![
        Box::new(Add {
            out: Slot(0),
            left: Slot(1),
            right: Slot(1),
        }),
        Box::new(Virtual {
            out: Slot(1),
            upstream: Slot(2),
        }),
        Box::new(Terminal { slot: Slot(2) }),
    ];
    assert!(Plan::new(nodes, Slot(0), vec![]).is_ok());
}

// Test-only identity operators: the first appends an actual proof message;
// the second samples a challenge from the context received over TranscriptEdge.
// They retain the input claim and finish with a real committed WHIR terminal.
struct MessageNode {
    message: u64,
}
impl Relation for MessageNode {
    fn kind(&self) -> NodeKind {
        NodeKind::Op
    }
    fn output(&self) -> Slot {
        Slot(0)
    }
    fn inputs(&self) -> Vec<Slot> {
        vec![Slot(1)]
    }
    fn bind(&self, c: &mut zkie_core::pcs::whir::Context) {
        c.append(b"node-type", b"test-message-v1");
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
        let x = s.input(Slot(1))?.to_vec();
        s.output(Slot(0), x)
    }
    fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str> {
        let claim = s.take(Slot(0))?;
        s.transcript()?
            .append(b"test-upstream-message", &self.message.to_le_bytes());
        s.put(Slot(1), claim)?;
        Ok(Rc::new(self.message))
    }
    fn verify(&self, s: &mut State<'_>, p: &dyn std::any::Any) -> Result<(), &'static str> {
        let message = p.downcast_ref::<u64>().ok_or("message")?;
        let claim = s.take(Slot(0))?;
        s.transcript()?
            .append(b"test-upstream-message", &message.to_le_bytes());
        s.put(Slot(1), claim)
    }
}
struct ChallengeNode {
    observed: Rc<Cell<Option<Scalar>>>,
}
impl Relation for ChallengeNode {
    fn kind(&self) -> NodeKind {
        NodeKind::Op
    }
    fn output(&self) -> Slot {
        Slot(2)
    }
    fn inputs(&self) -> Vec<Slot> {
        vec![Slot(3)]
    }
    fn bind(&self, c: &mut zkie_core::pcs::whir::Context) {
        c.append(b"node-type", b"test-challenge-v1");
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
        let x = s.input(Slot(3))?.to_vec();
        s.output(Slot(2), x)
    }
    fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str> {
        let claim = s.take(Slot(2))?;
        let challenge = s.transcript()?.challenge(b"test-downstream-challenge");
        self.observed.set(Some(challenge));
        s.put(Slot(3), claim)?;
        Ok(Rc::new(()))
    }
    fn verify(&self, s: &mut State<'_>, p: &dyn std::any::Any) -> Result<(), &'static str> {
        p.downcast_ref::<()>().ok_or("challenge proof")?;
        let claim = s.take(Slot(2))?;
        let challenge = s.transcript()?.challenge(b"test-downstream-challenge");
        self.observed.set(Some(challenge));
        s.put(Slot(3), claim)
    }
}
fn edge_plan(message: u64, observed: Rc<Cell<Option<Scalar>>>) -> Plan {
    let nodes: Vec<Box<dyn Relation>> = vec![
        Box::new(MessageNode { message }),
        Box::new(Virtual {
            out: Slot(1),
            upstream: Slot(2),
        }),
        Box::new(ChallengeNode { observed }),
        Box::new(Terminal { slot: Slot(3) }),
    ];
    Plan::new(nodes, Slot(0), vec![(Slot(0), Slot(2))]).unwrap()
}
#[test]
fn transcript_edge_transfers_upstream_message_into_real_downstream_challenge() {
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let table: Vec<_> = (0..256).map(|i| Scalar::new(i + 1)).collect();
    let (root, data) = backend.commit(&table, &mut backend.context()).unwrap();
    let roots = HashMap::from([(Slot(3), root)]);
    let run = |message| {
        let prover_challenge = Rc::new(Cell::new(None));
        let plan = edge_plan(message, prover_challenge.clone());
        let computed = plan
            .compute_from_terminals(&[(Slot(3), &table)], drive_compute)
            .unwrap();
        let witness = Witness {
            tables: computed.iter().map(|(k, v)| (*k, v.as_slice())).collect(),
            openings: HashMap::from([(Slot(3), data.clone())]),
        };
        let proof = plan
            .prove(&backend, &roots, witness, &table, drive)
            .unwrap();
        let verifier_challenge = Rc::new(Cell::new(None));
        let verifier = edge_plan(0, verifier_challenge.clone());
        verifier
            .verify(&backend, &roots, &table, &proof, drive)
            .unwrap();
        assert_eq!(prover_challenge.get(), verifier_challenge.get());
        prover_challenge.get().unwrap()
    };
    assert_ne!(run(17), run(18));
}

#[test]
fn substituted_virtual_witness_is_rejected_after_terminal_compute() {
    let expr = mul(add(leaf(1), leaf(2)), leaf(3));
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let plan = verifier_plan(&expr);
    let tables = only_leaves(&expr);
    let inputs: Vec<_> = tables
        .iter()
        .map(|(slot, table)| (*slot, table.as_slice()))
        .collect();
    let mut computed = plan.compute_from_terminals(&inputs, drive_compute).unwrap();
    let output = computed[&Slot(0)].clone();
    let mut roots = HashMap::new();
    let mut openings = HashMap::new();
    for (slot, table) in &tables {
        let (root, data) = backend.commit(table, &mut backend.context()).unwrap();
        roots.insert(*slot, root);
        openings.insert(*slot, data);
    }
    computed.insert(Slot(1), vec![Scalar::new(0); 256]);
    let witness = Witness {
        tables: computed
            .iter()
            .map(|(slot, table)| (*slot, table.as_slice()))
            .collect(),
        openings,
    };
    let result = plan.prove(&backend, &roots, witness, &output, drive);
    if let Ok(proof) = result {
        assert!(verifier_plan(&expr)
            .verify(&backend, &roots, &output, &proof, drive)
            .is_err());
    }
}

#[test]
fn terminal_only_compute_rejects_injected_intermediates() {
    let expr = mul(add(leaf(1), leaf(2)), leaf(3));
    let plan = verifier_plan(&expr);
    let leaves = only_leaves(&expr);
    let inputs: Vec<_> = leaves.iter().map(|(s, v)| (*s, v.as_slice())).collect();
    let values = plan.compute_from_terminals(&inputs, drive_compute).unwrap();
    let expected: Vec<_> = native(&expr)
        .into_iter()
        .map(|v| Scalar::new(v as u64))
        .collect();
    assert_eq!(values[&Slot(0)], expected);
    let mut injected = inputs.clone();
    injected.push((Slot(0), expected.as_slice()));
    assert!(matches!(
        plan.compute_from_terminals(&injected, drive_compute),
        Err("input is not a terminal")
    ));
    let mut missing = inputs;
    missing.pop();
    assert!(plan
        .compute_from_terminals(&missing, drive_compute)
        .is_err());
}

#[test]
fn configured_plan_binds_metadata_and_rejects_legacy_injection() {
    use zkie_graph::numeric::contract::{
        CompiledSpec, Conversion, ErrorBudget, NumericPort, Rounding,
    };
    let e = mul(leaf(1), leaf(2));
    let nodes = verifier_plan(&e).numeric_nodes().unwrap();
    use zkie_graph::node::config::{FrozenNodeConfigs, NodeConfig, Parameter};
    let fixed = || Parameter::Fixed {
        total_bits: 16,
        fraction_bits: 0,
        min: 0,
        max: 1000,
        rounding: Rounding::Exact,
    };
    let configs = nodes
        .iter()
        .map(|(slot, inputs, version)| {
            let mut parameters = vec![("output".to_string(), fixed())];
            parameters.extend((0..inputs.len()).map(|i| (format!("input-{i}"), fixed())));
            NodeConfig {
                instance: slot.0 as u64,
                relation: String::from_utf8(version.to_vec()).unwrap(),
                parameters,
            }
        })
        .collect();
    let spec = CompiledSpec {
        shape_authority: None,
        approved_graph: vec![1],
        model: vec![2],
        relation_versions: vec![9],
        static_commitments: vec![3],
        rules: vec![4],
        node_configs: FrozenNodeConfigs::compile(configs).unwrap(),
        data_nodes: Vec::new(),
        ports: vec![NumericPort {
            node: 0,
            port: 0,
            shape: vec![256],
            valid_shape: vec![256],
            encoding: "mle-little-endian".into(),
            min: 0,
            max: 1000,
            total_bits: 16,
            fraction_bits: 0,
            zero_point: 0,
            rounding: Rounding::Exact,
            conversion: Conversion::Identity,
            budget: ErrorBudget {
                reference: "integer".into(),
                metric: "exact".into(),
                aggregation: "item".into(),
                domain: "test".into(),
                numerator: 0,
                denominator: 1,
                worst_case: true,
            },
            evidence: "fixture".into(),
        }],
    };
    let mut spec = spec;
    spec.approved_graph = verifier_plan(&e).topology_bytes().unwrap();
    spec.relation_versions = verifier_plan(&e).relation_versions().unwrap();
    let template = spec.ports[0].clone();
    for (node, port) in [(1, 1), (0, 2), (2, 3)] {
        let mut p = template.clone();
        p.node = node;
        p.port = port;
        spec.ports.push(p);
    }
    spec.data_nodes = verifier_plan(&e).data_specs(&spec.ports).unwrap();
    let make_plan = |s: &CompiledSpec| {
        let mut nodes: Vec<Box<dyn Relation>> = vec![];
        let mut next = 1;
        skeleton(&e, Slot(0), &mut next, &mut nodes);
        Plan::new_numeric_experimental(nodes, Slot(0), vec![], s).unwrap()
    };
    let mut invalid = spec.clone();
    invalid.ports.pop();
    let mut invalid_nodes: Vec<Box<dyn Relation>> = vec![];
    let mut next = 1;
    skeleton(&e, Slot(0), &mut next, &mut invalid_nodes);
    assert!(Plan::new_numeric_experimental(invalid_nodes, Slot(0), vec![], &invalid).is_err());
    let mut invalid = spec.clone();
    invalid.ports[1].fraction_bits = 1;
    let mut invalid_nodes: Vec<Box<dyn Relation>> = vec![];
    let mut next = 1;
    skeleton(&e, Slot(0), &mut next, &mut invalid_nodes);
    assert!(Plan::new_numeric_experimental(invalid_nodes, Slot(0), vec![], &invalid).is_err());
    let mut missing_node = spec.clone();
    let mut nodes = missing_node.node_configs.nodes().to_vec();
    nodes.pop();
    missing_node.node_configs = FrozenNodeConfigs::compile(nodes).unwrap();
    let mut invalid_nodes: Vec<Box<dyn Relation>> = vec![];
    let mut next = 1;
    skeleton(&e, Slot(0), &mut next, &mut invalid_nodes);
    assert!(Plan::new_numeric_experimental(invalid_nodes, Slot(0), vec![], &missing_node).is_err());
    let mut wrong_relation = spec.clone();
    let mut nodes = wrong_relation.node_configs.nodes().to_vec();
    nodes[0].relation = "not-the-relation".into();
    wrong_relation.node_configs = FrozenNodeConfigs::compile(nodes).unwrap();
    let mut invalid_nodes: Vec<Box<dyn Relation>> = vec![];
    let mut next = 1;
    skeleton(&e, Slot(0), &mut next, &mut invalid_nodes);
    assert!(
        Plan::new_numeric_experimental(invalid_nodes, Slot(0), vec![], &wrong_relation).is_err()
    );
    let mut changed_node = spec.clone();
    let mut nodes = changed_node.node_configs.nodes().to_vec();
    let n = nodes
        .iter_mut()
        .find(|n| n.relation == "mul-cubic-v1")
        .unwrap();
    if let Parameter::Fixed { fraction_bits, .. } = &mut n
        .parameters
        .iter_mut()
        .find(|(name, _)| name == "input-0")
        .unwrap()
        .1
    {
        *fraction_bits = 1;
    } else {
        panic!("fixed input");
    }
    changed_node.node_configs = FrozenNodeConfigs::compile(nodes).unwrap();
    assert_ne!(changed_node.id().unwrap(), spec.id().unwrap());
    let mut invalid_nodes: Vec<Box<dyn Relation>> = vec![];
    let mut next = 1;
    skeleton(&e, Slot(0), &mut next, &mut invalid_nodes);
    assert!(Plan::new_numeric_experimental(invalid_nodes, Slot(0), vec![], &changed_node).is_err());
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let tables = only_leaves(&e);
    let inputs: Vec<_> = tables.iter().map(|(s, v)| (*s, v.as_slice())).collect();
    let p = make_plan(&spec);
    let values = p.compute_from_terminals(&inputs, drive_compute).unwrap();
    let output = values[&Slot(0)].clone();
    let mut roots = HashMap::new();
    let mut openings = HashMap::new();
    for (slot, table) in &tables {
        let (r, d) = backend.commit(table, &mut backend.context()).unwrap();
        roots.insert(*slot, r);
        openings.insert(*slot, d);
    }
    let witness = Witness {
        tables: values.iter().map(|(s, v)| (*s, v.as_slice())).collect(),
        openings,
    };
    let proof = p.prove(&backend, &roots, witness, &output, drive).unwrap();
    assert!(make_plan(&spec)
        .verify(&backend, &roots, &output, &proof, drive)
        .is_ok());
    let mut changed = spec.clone();
    changed.ports[0].budget.numerator = 1;
    assert!(make_plan(&changed)
        .verify(&backend, &roots, &output, &proof, drive)
        .is_err());
}

mod support;
