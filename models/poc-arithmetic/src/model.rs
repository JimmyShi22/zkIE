//! Exact u16 arithmetic Model experiment. The verifier owns the full inputs
//! and registered weights. This POC does not establish private input bounds.
use p3_field::PrimeField64;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use zkie_core::pcs::whir::{Backend, Commitment, Parameters, ProverData, Scalar};
use zkie_engine::{execution::context::RequestKey, Model, ProvingInput};
use zkie_graph::{
    node::{Add, Mul, Terminal, Virtual},
    numeric::contract::{CompiledSpec, Conversion, ErrorBudget, NumericPort, ProofDagId, Rounding},
    plan::execution::Slot,
    plan::runtime::{self as composable, Plan, Relation},
};

/// Signed-port width with a nonnegative public input domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FixedPrecision {
    pub total_bits: u8,
    pub fraction_bits: u8,
}
/// Instance configuration for the optional addition relation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AddConfig {
    pub input: FixedPrecision,
}
/// Instance configuration for the multiplication relation. The weight and
/// input have the same scale; its output is the exact double-scale product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MulConfig {
    pub input: FixedPrecision,
    pub weight: FixedPrecision,
}
/// Full per-instance configuration, supplied by the model before compilation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArithmeticConfig {
    pub add: Option<AddConfig>,
    pub mul: MulConfig,
}
impl ArithmeticConfig {
    pub fn exact_u16(op: Op) -> Self {
        let p = FixedPrecision {
            total_bits: 17,
            fraction_bits: 0,
        };
        Self {
            add: if op == Op::AddMul {
                Some(AddConfig { input: p })
            } else {
                None
            },
            mul: MulConfig {
                input: p,
                weight: p,
            },
        }
    }
    fn validate(self, op: Op) -> Result<(), &'static str> {
        let p = self.mul.input;
        if !(2..=30).contains(&p.total_bits) || p.fraction_bits >= p.total_bits {
            return Err("invalid precision");
        }
        let w = self.mul.weight;
        if !(2..=30).contains(&w.total_bits) || w.fraction_bits >= w.total_bits {
            return Err("invalid weight precision");
        }
        if u16::from(p.fraction_bits) + u16::from(w.fraction_bits)
            >= u16::from(p.total_bits) + u16::from(w.total_bits)
        {
            return Err("output precision");
        }
        match (op, self.add) {
            (Op::Mul, None) => {}
            (Op::AddMul, Some(a)) if a.input == p => {}
            _ => return Err("missing or incompatible node precision"),
        }
        Ok(())
    }
    fn limit(self) -> u64 {
        (1u64 << (self.mul.input.total_bits - 1)) - 1
    }
    fn weight_limit(self) -> u64 {
        (1u64 << (self.mul.weight.total_bits - 1)) - 1
    }
    fn encode(self) -> [u8; 7] {
        let a = self.add.map(|x| x.input);
        [
            self.mul.input.total_bits,
            self.mul.input.fraction_bits,
            self.mul.weight.total_bits,
            self.mul.weight.fraction_bits,
            u8::from(a.is_some()),
            a.map_or(0, |x| x.total_bits),
            a.map_or(0, |x| x.fraction_bits),
        ]
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Mul,
    AddMul,
}
#[derive(Clone)]
pub struct Input {
    pub a: Vec<u64>,
    pub b: Vec<u64>,
}
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Output(pub Vec<u64>);
pub struct Statement {
    pub input: Input,
    pub output: Output,
}
pub struct Witness {
    tables: HashMap<Slot, Vec<Scalar>>,
}
pub struct Commitments {
    root: Commitment,
    data: Option<ProverData>,
    identity: Vec<u8>,
    dag: ProofDagId,
}
impl Commitments {
    pub fn dag_id(&self) -> ProofDagId {
        self.dag
    }
    pub fn public(&self) -> Self {
        Self {
            root: self.root.clone(),
            data: None,
            identity: self.identity.clone(),
            dag: self.dag,
        }
    }
}
pub struct Arithmetic {
    frozen: zkie_graph::node::config::FrozenNodeConfigs,
    scheduler: Box<
        dyn zkie_engine::scheduler::Scheduler<
            zkie_graph::plan::execution::DispatchError<&'static str>,
        >,
    >,
    config: ArithmeticConfig,
    backend: Backend,
    op: Op,
    weights: Vec<u64>,
    identity: Vec<u8>,
    approved: Option<ProofDagId>,
    calls: std::cell::Cell<usize>,
}
fn nodes(op: Op) -> (Vec<Box<dyn Relation>>, Slot, Vec<(Slot, Slot)>) {
    let (w, a, b, mid, out, sum) = (Slot(0), Slot(1), Slot(2), Slot(3), Slot(4), Slot(5));
    match op {
        Op::Mul => (
            vec![
                Box::new(Mul {
                    out,
                    left: w,
                    right: a,
                }),
                Box::new(Terminal { slot: w }),
                Box::new(Terminal { slot: a }),
            ],
            out,
            vec![],
        ),
        Op::AddMul => (
            vec![
                Box::new(Mul {
                    out,
                    left: mid,
                    right: w,
                }),
                Box::new(Virtual {
                    out: mid,
                    upstream: sum,
                }),
                Box::new(Add {
                    out: sum,
                    left: a,
                    right: b,
                }),
                Box::new(Terminal { slot: w }),
                Box::new(Terminal { slot: a }),
                Box::new(Terminal { slot: b }),
            ],
            out,
            vec![(out, sum)],
        ),
    }
}
fn configured(
    op: Op,
    config: ArithmeticConfig,
    frozen: &zkie_graph::node::config::FrozenNodeConfigs,
    identity: &[u8],
    root: Option<&Commitment>,
) -> Result<(Plan, ProofDagId), &'static str> {
    let (n, r, l) = nodes(op);
    let template = Plan::new(n, r, l)?;
    let graph = template.proof_graph_layout()?;
    config.validate(op)?;
    let bits = config.mul.input.total_bits;
    let frac = config.mul.input.fraction_bits;
    let limit = config.limit() as i64;
    let mut ports = Vec::new();
    for (node, port, slot) in template.numeric_port_slots()? {
        let sum = op == Op::AddMul && (slot == Slot(3) || slot == Slot(5));
        let weight = slot == Slot(0);
        let w = config.mul.weight;
        let maximum = if weight {
            config.weight_limit() as i64
        } else if sum {
            limit * 2
        } else {
            limit
        };
        ports.push(NumericPort {
            node,
            port,
            shape: vec![256],
            valid_shape: vec![256],
            encoding: "mle-little-endian".into(),
            min: 0,
            max: maximum,
            total_bits: if weight {
                w.total_bits
            } else {
                bits + u8::from(sum)
            },
            fraction_bits: if weight { w.fraction_bits } else { frac },
            zero_point: 0,
            rounding: Rounding::Exact,
            conversion: Conversion::Identity,
            budget: ErrorBudget {
                reference: "exact fixed-point execution".into(),
                metric: "exact".into(),
                aggregation: "item".into(),
                domain: "public nonnegative bounded inputs and registered weights".into(),
                numerator: 0,
                denominator: 1,
                worst_case: true,
            },
            evidence: "public inputs and registered static weights".into(),
        });
    }
    let mut static_data = identity.to_vec();
    if let Some(root) = root {
        static_data.extend(bincode::serialize(root).map_err(|_| "root encoding")?);
    }
    let mut rules = b"bounded-fixed;256;exact-product;no-wrap;wire-v2".to_vec();
    rules.extend(config.encode());
    let spec = CompiledSpec {
        shape_authority: None,
        approved_graph: graph.canonical_topology(),
        model: vec![match op {
            Op::Mul => 0,
            Op::AddMul => 1,
        }],
        relation_versions: template.relation_versions()?,
        static_commitments: static_data,
        rules,
        node_configs: frozen.clone(),
        data_nodes: template.data_specs(&ports)?,
        ports,
    };
    let id = spec.id().map_err(|_| "numeric spec")?;
    let (n, r, l) = nodes(op);
    Ok((Plan::new_numeric_experimental(n, r, l, &spec)?, id))
}
fn freeze(
    op: Op,
    c: ArithmeticConfig,
) -> Result<zkie_graph::node::config::FrozenNodeConfigs, &'static str> {
    use zkie_graph::node::config::{FrozenNodeConfigs, NodeConfig, Parameter};
    c.validate(op)?;
    let i = c.mul.input;
    let w = c.mul.weight;
    let sum = op == Op::AddMul;
    let fixed = |p: FixedPrecision, max: i64| Parameter::Fixed {
        total_bits: p.total_bits,
        fraction_bits: p.fraction_bits,
        min: 0,
        max,
        rounding: Rounding::Exact,
    };
    let xlim = c.limit() as i64;
    let wlim = c.weight_limit() as i64;
    let summed = FixedPrecision {
        total_bits: i.total_bits + u8::from(sum),
        fraction_bits: i.fraction_bits,
    };
    let result = FixedPrecision {
        total_bits: i.total_bits + w.total_bits + u8::from(sum),
        fraction_bits: i.fraction_bits + w.fraction_bits,
    };
    let mut configured_nodes = vec![NodeConfig {
        instance: 4,
        relation: "mul-cubic-v1".into(),
        parameters: vec![
            (
                "input-0".into(),
                if sum {
                    fixed(summed, xlim * 2)
                } else {
                    fixed(w, wlim)
                },
            ),
            (
                "input-1".into(),
                if sum { fixed(w, wlim) } else { fixed(i, xlim) },
            ),
            (
                "output".into(),
                fixed(result, xlim * wlim * if sum { 2 } else { 1 }),
            ),
        ],
    }];
    if sum {
        configured_nodes.push(NodeConfig {
            instance: 5,
            relation: "add-v1".into(),
            parameters: vec![
                ("input-0".into(), fixed(i, xlim)),
                ("input-1".into(), fixed(i, xlim)),
                ("output".into(), fixed(summed, xlim * 2)),
            ],
        });
    }
    configured_nodes.push(NodeConfig {
        instance: 0,
        relation: "whir-terminal-v1".into(),
        parameters: vec![("output".into(), fixed(w, wlim))],
    });
    configured_nodes.push(NodeConfig {
        instance: 1,
        relation: "whir-terminal-v1".into(),
        parameters: vec![("output".into(), fixed(i, xlim))],
    });
    if sum {
        configured_nodes.push(NodeConfig {
            instance: 2,
            relation: "whir-terminal-v1".into(),
            parameters: vec![("output".into(), fixed(i, xlim))],
        });
        configured_nodes.push(NodeConfig {
            instance: 3,
            relation: "virtual-v1".into(),
            parameters: vec![
                ("input-0".into(), fixed(summed, xlim * 2)),
                ("output".into(), fixed(summed, xlim * 2)),
            ],
        });
    }
    let frozen = FrozenNodeConfigs::compile(configured_nodes).map_err(|_| "node configuration")?;
    let (relations, _, _) = nodes(op);
    let expected: Vec<_> = relations
        .iter()
        .map(|node| node.output().0 as u64)
        .collect();
    frozen
        .require_instances(&expected)
        .map_err(|_| "node coverage")?;
    Ok(frozen)
}
fn scalar(v: &[u64]) -> Vec<Scalar> {
    v.iter().copied().map(Scalar::new).collect()
}
fn valid(v: &[u64], config: ArithmeticConfig) -> bool {
    v.len() == 256 && v.iter().all(|&x| x <= config.limit())
}
fn valid_weight(v: &[u64], config: ArithmeticConfig) -> bool {
    v.len() == 256 && v.iter().all(|&x| x <= config.weight_limit())
}
impl Arithmetic {
    pub fn new(p: Parameters, op: Op, weights: Vec<u64>) -> Result<Self, &'static str> {
        Self::new_with_config(p, op, weights, ArithmeticConfig::exact_u16(op))
    }
    pub fn new_with_config(
        p: Parameters,
        op: Op,
        weights: Vec<u64>,
        config: ArithmeticConfig,
    ) -> Result<Self, &'static str> {
        config.validate(op)?;
        let frozen = freeze(op, config)?;
        if p.num_variables != 8 || !valid_weight(&weights, config) {
            return Err("weights");
        }
        let mut h = Sha256::new();
        h.update(b"v13-arithmetic-u16-v1");
        h.update([match op {
            Op::Mul => 0,
            Op::AddMul => 1,
        }]);
        h.update(p.version.to_le_bytes());
        h.update((p.security_bits as u64).to_le_bytes());
        h.update((p.pow_bits as u64).to_le_bytes());
        h.update(config.encode());
        for v in &weights {
            h.update(v.to_le_bytes());
        }
        Ok(Self {
            frozen,
            scheduler: Box::new(zkie_engine::scheduler::Sequential),
            config,
            backend: zkie_engine::execution::resources::serial_backend(
                Backend::new(p).map_err(|_| "backend")?,
            )?,
            op,
            weights,
            identity: h.finalize().to_vec(),
            approved: None,
            calls: std::cell::Cell::new(0),
        })
    }
    pub fn new_verifier(
        p: Parameters,
        op: Op,
        weights: Vec<u64>,
        approved: ProofDagId,
    ) -> Result<Self, &'static str> {
        let mut model = Self::new(p, op, weights)?;
        model.approved = Some(approved);
        Ok(model)
    }
    pub fn new_verifier_with_config(
        p: Parameters,
        op: Op,
        weights: Vec<u64>,
        config: ArithmeticConfig,
        approved: ProofDagId,
    ) -> Result<Self, &'static str> {
        let mut model = Self::new_with_config(p, op, weights, config)?;
        model.approved = Some(approved);
        Ok(model)
    }
    pub fn config(&self) -> ArithmeticConfig {
        self.config
    }
    pub fn with_scheduler(
        mut self,
        scheduler: Box<
            dyn zkie_engine::scheduler::Scheduler<
                zkie_graph::plan::execution::DispatchError<&'static str>,
            >,
        >,
    ) -> Self {
        self.scheduler = scheduler;
        self
    }
    fn drive<C>(
        &self,
        p: &zkie_graph::plan::execution::Program<C, &'static str>,
        s: &mut C,
        phase: zkie_graph::plan::execution::Phase,
    ) -> Result<(), &'static str> {
        zkie_engine::scheduler::execute(&*self.scheduler, p, phase, s, None)
            .map_err(|_| "graph traversal")
    }
    pub fn calls(&self) -> usize {
        self.calls.get()
    }
    fn check(&self, input: &Input, c: &Commitments) -> Result<(), &'static str> {
        if !valid(&input.a, self.config)
            || (self.op == Op::AddMul && !valid(&input.b, self.config))
            || (self.op == Op::Mul && !input.b.is_empty())
        {
            return Err("input range");
        }
        if c.identity != self.identity
            || configured(
                self.op,
                self.config,
                &self.frozen,
                &c.identity,
                Some(&c.root),
            )?
            .1 != c.dag
        {
            return Err("configuration");
        }
        Ok(())
    }
}
mod commit;
mod inference;
mod prover;
mod verifier;

impl Model for Arithmetic {
    type Input = Input;
    type Output = Output;
    type Statement = Statement;
    type Witness = Witness;
    type Commitments = Commitments;
    type Proof = composable::Proof;
    type Error = &'static str;

    fn commit(&self) -> Result<Self::Commitments, Self::Error> {
        self.commit_model()
    }
    fn request_key(
        &self,
        input: &Self::Input,
        c: &Self::Commitments,
    ) -> Result<RequestKey, Self::Error> {
        self.request_key_model(input, c)
    }
    fn compute(
        &self,
        input: &Self::Input,
        c: &Self::Commitments,
    ) -> Result<(Self::Output, Self::Witness), Self::Error> {
        self.compute_model(input, c)
    }
    fn prove_witness(
        &self,
        input: &Self::Input,
        c: &Self::Commitments,
        execution: ProvingInput<'_, Self::Output, Self::Witness>,
    ) -> Result<Self::Proof, Self::Error> {
        self.prove_witness_model(input, c, execution)
    }
    fn verify(
        &self,
        statement: &Self::Statement,
        c: &Self::Commitments,
        proof: &Self::Proof,
    ) -> Result<(), Self::Error> {
        self.verify_model(statement, c, proof)
    }
}

#[cfg(test)]
mod same_data_config_tests {
    use super::*;
    #[test]
    fn configuration_alone_changes_identity_and_proofs_are_not_cross_accepted() {
        let p = Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        };
        let first = FixedPrecision {
            total_bits: 9,
            fraction_bits: 4,
        };
        let second = FixedPrecision {
            total_bits: 9,
            fraction_bits: 3,
        };
        let weight = FixedPrecision {
            total_bits: 9,
            fraction_bits: 5,
        };
        let make = |input| ArithmeticConfig {
            add: Some(AddConfig { input }),
            mul: MulConfig { input, weight },
        };
        let weights = vec![16u64; 256];
        let a = Arithmetic::new_with_config(p, Op::AddMul, weights.clone(), make(first)).unwrap();
        let b = Arithmetic::new_with_config(p, Op::AddMul, weights.clone(), make(second)).unwrap();
        let ca = a.commit().unwrap();
        let cb = b.commit().unwrap();
        assert!(ca.root == cb.root, "static data and backend are identical");
        assert_ne!(ca.dag, cb.dag, "only the numerical configuration differs");
        let input = Input {
            a: vec![16; 256],
            b: vec![8; 256],
        };
        let ctx = a.inference(&input, &ca).unwrap();
        let (out, proof) = a.prove(&input, &ca, Some(&ctx)).unwrap();
        let stmt = Statement { input, output: out };
        let a_verifier = Arithmetic::new_verifier_with_config(
            p,
            Op::AddMul,
            weights.clone(),
            make(first),
            ca.dag,
        )
        .unwrap();
        assert!(a_verifier.verify(&stmt, &ca.public(), &proof).is_ok());
        let b_verifier =
            Arithmetic::new_verifier_with_config(p, Op::AddMul, weights, make(second), cb.dag)
                .unwrap();
        assert!(b_verifier.verify(&stmt, &cb.public(), &proof).is_err());
    }
}
