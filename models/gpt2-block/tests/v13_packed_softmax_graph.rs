//  Small causal Softmax graph over genuine deterministic block scores.
//  This is a subgraph experiment, not an end-to-end Transformer Model.
use std::collections::HashMap;
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_gpt2_block::numeric::run;
use zkie_graph::{
    plan::execution::Slot,
    plan::runtime::{self as c, Relation},
    NodeKind,
};
fn scalar(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
struct Build {
    nodes: Vec<Option<Box<dyn Relation>>>,
    kind: HashMap<Slot, NodeKind>,
    next: usize,
}
impl Build {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            kind: HashMap::new(),
            next: 0,
        }
    }
    fn slot(&mut self) -> Slot {
        let s = Slot(self.next);
        self.next += 1;
        s
    }
    fn add(&mut self, n: Box<dyn Relation>) -> Slot {
        let s = n.output();
        assert!(self.kind.insert(s, n.kind()).is_none());
        self.nodes.push(Some(n));
        s
    }
    fn terminal(&mut self) -> Slot {
        let s = self.slot();
        self.add(Box::new(zkie_graph::node::Terminal { slot: s }))
    }
    fn edge(&mut self, s: Slot) -> Slot {
        if self.kind[&s] == NodeKind::Op {
            let v = self.slot();
            self.add(Box::new(zkie_graph::node::Virtual {
                out: v,
                upstream: s,
            }))
        } else {
            s
        }
    }
    fn binary(&mut self, kind: u8, a: Slot, b: Slot) -> Slot {
        let a = self.edge(a);
        let b = self.edge(b);
        let out = self.slot();
        self.add(match kind {
            0 => Box::new(zkie_graph::node::Add {
                out,
                left: a,
                right: b,
            }),
            1 => Box::new(zkie_graph::node::Sub {
                out,
                left: a,
                right: b,
            }),
            2 => Box::new(zkie_graph::node::Mul {
                out,
                left: a,
                right: b,
            }),
            3 => Box::new(zkie_graph::node::PairMax {
                out,
                left: a,
                right: b,
            }),
            4 => Box::new(zkie_graph::node::DivRne {
                out,
                numerator: a,
                denominator: b,
            }),
            _ => panic!("kind"),
        })
    }
    fn broadcast(&mut self, a: Slot, bit: u8, value: bool) -> Slot {
        let input = self.edge(a);
        let out = self.slot();
        self.add(Box::new(
            zkie_graph::node::BroadcastBit::new(out, input, bit, value).unwrap(),
        ))
    }
    fn sum(&mut self, a: Slot, bit: u8) -> Slot {
        let input = self.edge(a);
        let out = self.slot();
        self.add(Box::new(
            zkie_graph::node::SumBit::new(out, input, bit).unwrap(),
        ))
    }
    fn exp(&mut self, a: Slot, b: &Backend) -> Slot {
        let input = self.edge(a);
        let out = self.slot();
        self.add(Box::new(
            zkie_graph::node::Q8Exp::new(b, out, input).unwrap(),
        ))
    }
    fn finish(mut self, root: Slot) -> c::Plan {
        let mut count: HashMap<Slot, usize> = self.kind.keys().map(|&s| (s, 0)).collect();
        for n in self.nodes.iter().flatten() {
            for i in n.inputs() {
                *count.get_mut(&i).unwrap() += 1;
            }
        }
        let mut sorted = Vec::new();
        while sorted.len() < self.nodes.len() {
            let idx = self
                .nodes
                .iter()
                .position(|n| n.as_ref().is_some_and(|n| count[&n.output()] == 0))
                .expect("acyclic");
            let n = self.nodes[idx].take().unwrap();
            count.remove(&n.output());
            for i in n.inputs() {
                *count.get_mut(&i).unwrap() -= 1;
            }
            sorted.push(n);
        }
        let ops: Vec<_> = sorted
            .iter()
            .filter(|n| n.kind() == NodeKind::Op)
            .map(|n| n.output())
            .collect();
        let links = ops.windows(2).map(|w| (w[0], w[1])).collect();
        c::Plan::new(sorted, root, links).unwrap()
    }
}
fn build(b: &Backend, merge: bool) -> (c::Plan, [Slot; 3], Slot) {
    let mut g = Build::new();
    let x = g.terminal();
    let mask = g.terminal();
    let scale = g.terminal();
    let base0 = g.broadcast(x, 0, false);
    let base = g.broadcast(base0, 1, false);
    let diff = g.binary(1, x, base);
    let selected = g.binary(2, mask, diff);
    let masked = g.binary(0, base, selected);
    let a = g.broadcast(masked, 0, false);
    let c = g.broadcast(masked, 0, true);
    let pair = g.binary(3, a, c);
    let a = g.broadcast(pair, 1, false);
    let c = g.broadcast(pair, 1, true);
    let max = g.binary(3, a, c);
    let z = g.binary(1, masked, max);
    let exp = g.exp(z, b);
    let terms = g.binary(2, exp, mask);
    let sum0 = g.sum(terms, 0);
    let sum = g.sum(sum0, 1);
    let numerator = g.binary(2, terms, scale);
    let out = g.binary(4, numerator, sum);
    let plan = g.finish(out);
    (
        if merge {
            plan.with_claim_merging().unwrap()
        } else {
            plan
        },
        [x, mask, scale],
        out,
    )
}
fn graph_case(merge: bool) {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let trace = run(7).unwrap();
    let mut scores = vec![scalar(0); 256];
    let mut mask = vec![scalar(0); 256];
    // Layout: key bits 0..1, query bits 2..3, head bits 4..5; bits 6..7 are copies.
    for i in 0..256 {
        let k = i & 3;
        let row = (i >> 2) & 3;
        let head = (i >> 4) & 3;
        let active = if head < 2 && row < 3 {
            k <= row
        } else {
            k == 0
        };
        mask[i] = scalar(i64::from(active));
        if head < 2 && row < 3 && k <= row {
            let r = trace
                .attention_rows
                .iter()
                .find(|r| r.head == head && r.token == row)
                .unwrap();
            scores[i] = scalar(r.scores[k] as i64);
        }
    }
    let scale = vec![scalar(256); 256];
    let (p, slots, root) = build(&b, merge);
    let entries = [scores, mask, scale];
    let mut roots = HashMap::new();
    let mut openings = HashMap::new();
    for (slot, table) in slots.into_iter().zip(&entries) {
        let (r, d) = b.commit(table, &mut b.context()).unwrap();
        roots.insert(slot, r);
        openings.insert(slot, d);
    }
    let terminals: Vec<_> = slots
        .into_iter()
        .zip(entries.iter().map(Vec::as_slice))
        .collect();
    let t = std::time::Instant::now();
    let tables = p
        .compute_from_terminals(&terminals, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let compute = t.elapsed();
    let out = tables[&root].clone();
    for h in 0..2 {
        for row in 0..3 {
            let r = trace
                .attention_rows
                .iter()
                .find(|r| r.head == h && r.token == row)
                .unwrap();
            for k in 0..4 {
                let expected = if k <= row {
                    r.probabilities[k] as i64
                } else {
                    0
                };
                assert_eq!(
                    out[(h << 4) | (row << 2) | k],
                    scalar(expected),
                    "head {h}, row {row}, key {k}"
                );
            }
        }
    }
    eprintln!("compute={compute:?}; numerical trace matches six causal rows");
    let witness = c::Witness {
        tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
        openings,
    };
    let t = std::time::Instant::now();
    let proof = p
        .prove(&b, &roots, witness, &out, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    eprintln!("prove={:?}", t.elapsed());
    let (p, _, _) = build(&b, merge);
    let t = std::time::Instant::now();
    p.verify(&b, &roots, &out, &proof, |p, s, phase| {
        zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
    })
    .unwrap();
    eprintln!("verify={:?}", t.elapsed());
    let bytes = proof.to_bytes().unwrap();
    eprintln!("proof_bytes={}", bytes.len());
    let decoded = c::Proof::from_bytes(&bytes).unwrap();
    let (p, _, _) = build(&b, merge);
    p.verify(&b, &roots, &out, &decoded, |p, s, phase| {
        zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
    })
    .unwrap();
    let mut wrong = out.clone();
    wrong[0] += Scalar::new(1);
    let (p, _, _) = build(&b, merge);
    assert!(p
        .verify(&b, &roots, &wrong, &decoded, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_err());
}

#[test]
fn real_block_causal_softmax_graph_unmerged() {
    graph_case(false)
}
#[test]
fn real_block_causal_softmax_graph_merged() {
    graph_case(true)
}

mod support;
