use super::*;
use crate::node::op_node::{broadcast_sum::BroadcastSumProof, guarded_select::GuardProof};
use crate::node::support::signed_field;
use crate::node::*;
use zkie_core::pcs::whir::Opening;
#[cfg(test)]
mod shared_terminal_tests {
    use super::*;
    use crate::plan::execution::Phase;
    use std::{cell::RefCell, rc::Rc};
    use zkie_core::pcs::whir::Parameters;

    fn drive<'a>(
        p: &Program<State<'a>, &'static str>,
        s: &mut State<'a>,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    fn compute(
        p: &Program<ComputeState, &'static str>,
        s: &mut ComputeState,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    // Observe the actual claims produced by the existing Mul relation without
    // changing its mathematics, challenges, or proof.
    struct ObservedMul {
        node: Mul,
        points: Rc<RefCell<Vec<Vec<Scalar>>>>,
        mutate: u8,
    }
    impl Relation for ObservedMul {
        fn kind(&self) -> NodeKind {
            self.node.kind()
        }
        fn output(&self) -> Slot {
            self.node.output()
        }
        fn inputs(&self) -> Vec<Slot> {
            self.node.inputs()
        }
        fn bind(&self, c: &mut Context) {
            self.node.bind(c)
        }
        fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
            self.node.compute(s)
        }
        fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str> {
            let p = self.node.prove(s)?;
            self.points
                .borrow_mut()
                .push(s.data[&Slot(3)].claims.last().ok_or("claim")?.point.clone());
            Ok(p)
        }
        fn verify(&self, s: &mut State<'_>, p: &dyn Any) -> Result<(), &'static str> {
            self.node.verify(s, p)?;
            let claim = s
                .data
                .get_mut(&self.node.left)
                .and_then(|v| v.claims.last_mut())
                .ok_or("claim")?;
            if self.mutate == 1 {
                claim.value += Scalar::new(1);
            }
            if self.mutate == 2 {
                claim.point[0] += Scalar::new(1);
            }
            self.points.borrow_mut().push(claim.point.clone());
            Ok(())
        }
    }
    fn plan(points: Rc<RefCell<Vec<Vec<Scalar>>>>) -> Plan {
        plan_with(points, 0, false)
    }
    fn plan_with(points: Rc<RefCell<Vec<Vec<Scalar>>>>, mutate: u8, wrong_branch: bool) -> Plan {
        let nodes: Vec<Box<dyn Relation>> = vec![
            Box::new(Add {
                out: Slot(0),
                left: Slot(1),
                right: Slot(2),
            }),
            Box::new(Virtual {
                out: Slot(1),
                upstream: Slot(6),
            }),
            Box::new(ObservedMul {
                node: Mul {
                    out: Slot(6),
                    left: Slot(3),
                    right: Slot(4),
                },
                points: points.clone(),
                mutate: 0,
            }),
            Box::new(Virtual {
                out: Slot(2),
                upstream: Slot(7),
            }),
            Box::new(ObservedMul {
                node: Mul {
                    out: Slot(7),
                    left: if wrong_branch { Slot(4) } else { Slot(3) },
                    right: Slot(5),
                },
                points,
                mutate,
            }),
            Box::new(Terminal { slot: Slot(3) }),
            Box::new(Terminal { slot: Slot(4) }),
            Box::new(Terminal { slot: Slot(5) }),
        ];
        Plan::new(nodes, Slot(0), vec![(Slot(0), Slot(6)), (Slot(6), Slot(7))]).unwrap()
    }
    #[test]
    fn shared_committed_node_has_two_independently_authenticated_claims() {
        let backend = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let table = |n: u64| (0..256).map(|i| Scalar::new(n + i)).collect::<Vec<_>>();
        let a = table(1);
        let b = table(2);
        let c = table(3);
        let output: Vec<_> = a
            .iter()
            .zip(&b)
            .zip(&c)
            .map(|((x, y), z)| *x * *y + *x * *z)
            .collect();
        let mut roots = HashMap::new();
        let mut openings = HashMap::new();
        for (slot, t) in [(Slot(3), &a), (Slot(4), &b), (Slot(5), &c)] {
            let (root, data) = backend.commit(t, &mut backend.context()).unwrap();
            roots.insert(slot, root);
            openings.insert(slot, data);
        }
        let points = Rc::new(RefCell::new(Vec::new()));
        let p = plan(points.clone());
        let tables = p
            .compute_from_terminals(&[(Slot(3), &a), (Slot(4), &b), (Slot(5), &c)], compute)
            .unwrap();
        let witness = Witness {
            tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
            openings,
        };
        let mut proof = p.prove(&backend, &roots, witness, &output, drive).unwrap();
        let seen = points.borrow();
        assert_eq!(seen.len(), 2);
        assert_ne!(seen[0], seen[1]);
        drop(seen);
        let verifier_points = Rc::new(RefCell::new(Vec::new()));
        plan(verifier_points.clone())
            .verify(&backend, &roots, &output, &proof, drive)
            .unwrap();
        assert_eq!(*points.borrow(), *verifier_points.borrow());
        let (wrong, _) = backend.commit(&b, &mut backend.context()).unwrap();
        let mut wrong_roots = roots.clone();
        wrong_roots.insert(Slot(3), wrong);
        assert!(plan(Rc::new(RefCell::new(Vec::new())))
            .verify(&backend, &wrong_roots, &output, &proof, drive)
            .is_err());
        // Each branch claim is individually authenticated at its own point.
        for mutation in [1, 2] {
            assert!(
                plan_with(Rc::new(RefCell::new(Vec::new())), mutation, false)
                    .verify(&backend, &roots, &output, &proof, drive)
                    .is_err()
            );
        }
        // A different verifier-owned branch wiring is a different statement.
        assert!(plan_with(Rc::new(RefCell::new(Vec::new())), 0, true)
            .verify(&backend, &roots, &output, &proof, drive)
            .is_err());
        // The single shared terminal's two openings cannot be reordered or omitted.
        let shared = proof.items[5].as_mut().unwrap();
        let values = Rc::get_mut(shared)
            .unwrap()
            .downcast_mut::<Vec<Opening>>()
            .unwrap();
        assert_eq!(values.len(), 2);
        values.swap(0, 1);
        assert!(plan(Rc::new(RefCell::new(Vec::new())))
            .verify(&backend, &roots, &output, &proof, drive)
            .is_err());
        // Even if a caller ignores dispatch errors, the final completeness check
        // must reject the failed terminal opening.
        fn ignore_errors<'a>(
            p: &Program<State<'a>, &'static str>,
            s: &mut State<'a>,
            phase: Phase,
        ) -> Result<(), &'static str> {
            for &id in p.order() {
                let _ = p.run_node(id, phase, s);
            }
            Ok(())
        }
        assert!(plan(Rc::new(RefCell::new(Vec::new())))
            .verify(&backend, &roots, &output, &proof, ignore_errors)
            .is_err());
        let shared = proof.items[5].as_mut().unwrap();
        let values = Rc::get_mut(shared)
            .unwrap()
            .downcast_mut::<Vec<Opening>>()
            .unwrap();
        values.pop();
        assert!(plan(Rc::new(RefCell::new(Vec::new())))
            .verify(&backend, &roots, &output, &proof, drive)
            .is_err());
    }
}

#[cfg(test)]
mod transcript_handoff_tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;

    fn state<'a>(backend: &'a Backend, roots: &'a HashMap<Slot, Commitment>) -> State<'a> {
        State {
            pcs_identity: None,
            backend,
            ctx: Some(backend.context()),
            handoff: None,
            target: None,
            data: super::super::state::data_states(roots, None),
            trace: super::super::state::ClaimTrace::default(),
            proof: Vec::new(),
            cursor: 0,
            bad: false,
            active: None,
            terminal_merge: false,
        }
    }
    fn adapter(index: usize, next: Option<usize>) -> Adapter {
        Adapter {
            index,
            rel: Rc::new(Add {
                out: Slot(index),
                left: Slot(10),
                right: Slot(11),
            }),
            ports: Vec::new(),
            transcript: true,
            next,
            merge: false,
            terminal_merge: false,
            inactive: false,
        }
    }
    #[test]
    fn edge_handoff_is_required_and_only_target_can_receive_it() {
        let backend = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let roots = HashMap::new();
        let mut s = state(&backend, &roots);
        s.transcript()
            .unwrap()
            .append(b"upstream-message", b"bound-before-challenge");
        adapter(0, Some(1)).leave(&mut s).unwrap();
        s.cursor = 1;
        let exact_handoff = s.handoff.take().unwrap();
        assert_eq!(adapter(1, None).enter(&mut s), Err("transcript missing"));
        assert!(s.ctx.is_none());
        s.handoff = Some(exact_handoff);
        adapter(1, None).enter(&mut s).unwrap();
        let actual = s.transcript().unwrap().challenge(b"downstream");
        let mut independently_replayed = backend.context();
        independently_replayed.append(b"upstream-message", b"bound-before-challenge");
        assert_eq!(actual, independently_replayed.challenge(b"downstream"));

        let mut wrong = state(&backend, &roots);
        adapter(0, Some(1)).leave(&mut wrong).unwrap();
        wrong.cursor = 2;
        assert_eq!(adapter(2, None).enter(&mut wrong), Err("transcript edge"));
        assert!(wrong.handoff.is_some());
        assert!(wrong.ctx.is_none());
        assert!(wrong.bad);
    }
}

#[cfg(test)]
mod broadcast_sum_tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;

    fn drive<'a>(
        p: &Program<State<'a>, &'static str>,
        s: &mut State<'a>,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    fn compute(
        p: &Program<ComputeState, &'static str>,
        s: &mut ComputeState,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    fn plan() -> Plan {
        Plan::new(
            vec![
                Box::new(Add {
                    out: Slot(0),
                    left: Slot(1),
                    right: Slot(3),
                }),
                Box::new(Virtual {
                    out: Slot(1),
                    upstream: Slot(4),
                }),
                Box::new(BroadcastSum {
                    out: Slot(4),
                    input: Slot(2),
                }),
                Box::new(Terminal { slot: Slot(2) }),
                Box::new(Terminal { slot: Slot(3) }),
            ],
            Slot(0),
            vec![(Slot(0), Slot(4))],
        )
        .unwrap()
    }
    #[test]
    fn broadcast_sum_authenticates_terminal_and_rejects_invalid_proofs() {
        let backend = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let input: Vec<_> = (0..256).map(Scalar::new).collect();
        let offset: Vec<_> = (0..256).map(|i| Scalar::new(i + 1)).collect();
        let sum = input.iter().fold(Scalar::new(0), |a, v| a + *v);
        let output: Vec<_> = offset.iter().map(|v| sum + *v).collect();
        let (root, data) = backend.commit(&input, &mut backend.context()).unwrap();
        let (offset_root, offset_data) = backend.commit(&offset, &mut backend.context()).unwrap();
        let roots = HashMap::from([(Slot(2), root), (Slot(3), offset_root)]);
        let openings = HashMap::from([(Slot(2), data), (Slot(3), offset_data)]);
        let p = plan();
        let tables = p
            .compute_from_terminals(&[(Slot(2), &input), (Slot(3), &offset)], compute)
            .unwrap();
        assert_eq!(tables[&Slot(0)], output);
        assert!(tables[&Slot(1)].iter().all(|v| *v == sum));
        let witness = Witness {
            tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
            openings,
        };
        let mut proof = p.prove(&backend, &roots, witness, &output, drive).unwrap();
        plan()
            .verify(&backend, &roots, &output, &proof, drive)
            .unwrap();
        let mut wrong_output = output.clone();
        wrong_output[0] += Scalar::new(1);
        assert!(plan()
            .verify(&backend, &roots, &wrong_output, &proof, drive)
            .is_err());
        let (wrong_root, _) = backend.commit(&offset, &mut backend.context()).unwrap();
        let mut wrong_roots = roots.clone();
        wrong_roots.insert(Slot(2), wrong_root);
        assert!(plan()
            .verify(&backend, &wrong_roots, &output, &proof, drive)
            .is_err());
        let saved = proof.items[2].take().unwrap();
        let original = saved.downcast_ref::<BroadcastSumProof>().unwrap();
        let mut bad = original.reduction.clone();
        bad.rounds[0].at_zero += Scalar::new(1);
        proof.items[2] = Some(Rc::new(BroadcastSumProof { reduction: bad }));
        assert!(plan()
            .verify(&backend, &roots, &output, &proof, drive)
            .is_err());
        proof.items[2] = Some(saved);
        proof.items.pop();
        assert!(plan()
            .verify(&backend, &roots, &output, &proof, drive)
            .is_err());
    }
}

#[cfg(test)]
mod sub_relation_tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;

    fn drive<'a>(
        p: &Program<State<'a>, &'static str>,
        s: &mut State<'a>,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    fn compute(
        p: &Program<ComputeState, &'static str>,
        s: &mut ComputeState,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    fn plan(swap: bool) -> Plan {
        Plan::new(
            vec![
                Box::new(Sub {
                    out: Slot(0),
                    left: if swap { Slot(2) } else { Slot(1) },
                    right: if swap { Slot(1) } else { Slot(2) },
                }),
                Box::new(Terminal { slot: Slot(1) }),
                Box::new(Terminal { slot: Slot(2) }),
            ],
            Slot(0),
            vec![],
        )
        .unwrap()
    }
    #[test]
    fn field_subtraction_binds_ordered_inputs_and_output_to_whir_terminals() {
        let backend = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let left: Vec<_> = (0..256).map(Scalar::new).collect();
        // Includes negative integer differences, represented as field elements;
        // this is not a proof of signed interpretation or no modular wraparound.
        let right: Vec<_> = (0..256).map(|i| Scalar::new(255 - i)).collect();
        let output: Vec<_> = left.iter().zip(&right).map(|(a, b)| *a - *b).collect();
        let (left_root, left_data) = backend.commit(&left, &mut backend.context()).unwrap();
        let (right_root, right_data) = backend.commit(&right, &mut backend.context()).unwrap();
        let roots = HashMap::from([(Slot(1), left_root), (Slot(2), right_root)]);
        let openings = HashMap::from([(Slot(1), left_data), (Slot(2), right_data)]);
        let p = plan(false);
        let tables = p
            .compute_from_terminals(&[(Slot(1), &left), (Slot(2), &right)], compute)
            .unwrap();
        assert_eq!(tables[&Slot(0)], output);
        let witness = Witness {
            tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
            openings,
        };
        let mut proof = p.prove(&backend, &roots, witness, &output, drive).unwrap();
        plan(false)
            .verify(&backend, &roots, &output, &proof, drive)
            .unwrap();
        let mut wrong_output = output.clone();
        wrong_output[0] += Scalar::new(1);
        assert!(plan(false)
            .verify(&backend, &roots, &wrong_output, &proof, drive)
            .is_err());
        let mut wrong_roots = roots.clone();
        wrong_roots.insert(Slot(1), roots[&Slot(2)].clone());
        assert!(plan(false)
            .verify(&backend, &wrong_roots, &output, &proof, drive)
            .is_err());
        assert!(plan(true)
            .verify(&backend, &roots, &output, &proof, drive)
            .is_err());
        let saved = proof.items[0].take().unwrap();
        let &(a, b) = saved.downcast_ref::<(Scalar, Scalar)>().unwrap();
        proof.items[0] = Some(Rc::new((a + Scalar::new(1), b)));
        assert!(plan(false)
            .verify(&backend, &roots, &output, &proof, drive)
            .is_err());
        proof.items[0] = Some(saved);
        proof.items.pop();
        assert!(plan(false)
            .verify(&backend, &roots, &output, &proof, drive)
            .is_err());
    }
}

#[cfg(test)]
mod shared_virtual_dag_tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;

    fn drive<'a>(
        p: &Program<State<'a>, &'static str>,
        s: &mut State<'a>,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    fn compute(
        p: &Program<ComputeState, &'static str>,
        s: &mut ComputeState,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    struct InspectedVirtual {
        points: Rc<std::cell::RefCell<Vec<Vec<Scalar>>>>,
    }
    impl Relation for InspectedVirtual {
        fn kind(&self) -> NodeKind {
            NodeKind::Data
        }
        fn output(&self) -> Slot {
            Slot(5)
        }
        fn inputs(&self) -> Vec<Slot> {
            vec![Slot(8)]
        }
        fn bind(&self, c: &mut Context) {
            Virtual {
                out: Slot(5),
                upstream: Slot(8),
            }
            .bind(c)
        }
        fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
            Virtual {
                out: Slot(5),
                upstream: Slot(8),
            }
            .compute(s)
        }
        fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str> {
            self.points.borrow_mut().push(
                s.data
                    .get(&Slot(5))
                    .and_then(|v| v.claims.first())
                    .ok_or("claim")?
                    .point
                    .clone(),
            );
            Virtual {
                out: Slot(5),
                upstream: Slot(8),
            }
            .prove(s)
        }
        fn verify(&self, s: &mut State<'_>, p: &dyn Any) -> Result<(), &'static str> {
            self.points.borrow_mut().push(
                s.data
                    .get(&Slot(5))
                    .and_then(|v| v.claims.first())
                    .ok_or("claim")?
                    .point
                    .clone(),
            );
            Virtual {
                out: Slot(5),
                upstream: Slot(8),
            }
            .verify(s, p)
        }
    }
    fn plan(points: Rc<std::cell::RefCell<Vec<Vec<Scalar>>>>) -> Plan {
        Plan::new(
            vec![
                Box::new(Add {
                    out: Slot(0),
                    left: Slot(1),
                    right: Slot(2),
                }),
                Box::new(Virtual {
                    out: Slot(1),
                    upstream: Slot(3),
                }),
                Box::new(Mul {
                    out: Slot(3),
                    left: Slot(5),
                    right: Slot(6),
                }),
                Box::new(Virtual {
                    out: Slot(2),
                    upstream: Slot(4),
                }),
                Box::new(Mul {
                    out: Slot(4),
                    left: Slot(5),
                    right: Slot(7),
                }),
                Box::new(InspectedVirtual { points }),
                Box::new(Add {
                    out: Slot(8),
                    left: Slot(9),
                    right: Slot(10),
                }),
                Box::new(Terminal { slot: Slot(6) }),
                Box::new(Terminal { slot: Slot(7) }),
                Box::new(Terminal { slot: Slot(9) }),
                Box::new(Terminal { slot: Slot(10) }),
            ],
            Slot(0),
            vec![(Slot(0), Slot(3)), (Slot(3), Slot(4)), (Slot(4), Slot(8))],
        )
        .unwrap()
    }
    #[test]
    fn shared_virtual_intermediate_reduces_each_claim_and_roundtrips() {
        let backend = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let table = |n: u64| (0..256).map(|i| Scalar::new(n + i)).collect::<Vec<_>>();
        let a = table(1);
        let b = table(2);
        let c = table(3);
        let d = table(4);
        let mut roots = HashMap::new();
        let mut openings = HashMap::new();
        for (slot, t) in [(Slot(6), &a), (Slot(7), &b), (Slot(9), &c), (Slot(10), &d)] {
            let (root, data) = backend.commit(t, &mut backend.context()).unwrap();
            roots.insert(slot, root);
            openings.insert(slot, data);
        }
        let prover_points = Rc::new(std::cell::RefCell::new(Vec::new()));
        let p = plan(prover_points.clone());
        let tables = p
            .compute_from_terminals(
                &[(Slot(6), &a), (Slot(7), &b), (Slot(9), &c), (Slot(10), &d)],
                compute,
            )
            .unwrap();
        let output = tables[&Slot(0)].clone();
        let expected: Vec<_> = a
            .iter()
            .zip(&b)
            .zip(&c)
            .zip(&d)
            .map(|(((a, b), c), d)| (*c + *d) * (*a + *b))
            .collect();
        assert_eq!(output, expected);
        let witness = Witness {
            tables: tables
                .iter()
                .map(|(slot, t)| (*slot, t.as_slice()))
                .collect(),
            openings,
        };
        let proof = p.prove(&backend, &roots, witness, &output, drive).unwrap();
        let verifier_points = Rc::new(std::cell::RefCell::new(Vec::new()));
        plan(verifier_points.clone())
            .verify(&backend, &roots, &output, &proof, drive)
            .unwrap();
        let points = prover_points.borrow();
        assert_eq!(points.len(), 2);
        assert_ne!(points[0], points[1]);
        assert_eq!(*points, *verifier_points.borrow());
        drop(points);
        let serialized = proof.to_bytes().unwrap();
        let decoded = Proof::from_bytes(&serialized).unwrap();
        plan(Rc::new(std::cell::RefCell::new(Vec::new())))
            .verify(&backend, &roots, &output, &decoded, drive)
            .unwrap();
        let mut incomplete = Proof::from_bytes(&serialized).unwrap();
        let items = Rc::get_mut(incomplete.items[5].as_mut().unwrap())
            .unwrap()
            .downcast_mut::<Vec<Item>>()
            .unwrap();
        assert_eq!(items.len(), 2);
        items.pop();
        assert!(plan(Rc::new(std::cell::RefCell::new(Vec::new())))
            .verify(&backend, &roots, &output, &incomplete, drive)
            .is_err());
        let mut wrong_output = output.clone();
        wrong_output[0] += Scalar::new(1);
        assert!(plan(Rc::new(std::cell::RefCell::new(Vec::new())))
            .verify(&backend, &roots, &wrong_output, &decoded, drive)
            .is_err());
        let mut reused = Proof::from_bytes(&serialized).unwrap();
        let items = Rc::get_mut(reused.items[6].as_mut().unwrap())
            .unwrap()
            .downcast_mut::<Vec<Item>>()
            .unwrap();
        assert_eq!(items.len(), 2);
        items[1] = items[0].clone();
        assert!(plan(Rc::new(std::cell::RefCell::new(Vec::new())))
            .verify(&backend, &roots, &output, &reused, drive)
            .is_err());
        let mut reordered = Proof::from_bytes(&serialized).unwrap();
        let items = Rc::get_mut(reordered.items[6].as_mut().unwrap())
            .unwrap()
            .downcast_mut::<Vec<Item>>()
            .unwrap();
        items.swap(0, 1);
        assert!(plan(Rc::new(std::cell::RefCell::new(Vec::new())))
            .verify(&backend, &roots, &output, &reordered, drive)
            .is_err());
    }
    #[test]
    fn native_terminal_merges_multiple_projected_claims() {
        let backend = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let make_plan = || {
            let mut g = crate::builder::Builder::new();
            let native = g.native_terminal(5, false).unwrap();
            let a = g.terminal();
            let b = g.terminal();
            let x = g.native_broadcast(native, 8, (3..8).collect()).unwrap();
            let y = g.native_broadcast(native, 8, (3..8).collect()).unwrap();
            let p = g.mul(x, a).unwrap();
            let q = g.mul(y, b).unwrap();
            let out = g.add_op(p, q).unwrap();
            (
                g.finish(out, true)
                    .unwrap()
                    .with_terminal_claim_merging()
                    .unwrap(),
                native,
                a,
                b,
                out,
            )
        };
        let (plan, native, a, b, out_slot) = make_plan();
        let nt: Vec<_> = (0..32).map(|i| Scalar::new(i + 3)).collect();
        let at: Vec<_> = (0..256).map(|i| Scalar::new(i + 5)).collect();
        let bt: Vec<_> = (0..256).map(|i| Scalar::new(i + 9)).collect();
        let nb = backend.with_num_variables(5).unwrap();
        let (nr, nd) = nb.commit(&nt, &mut nb.context()).unwrap();
        let (ar, ad) = backend.commit(&at, &mut backend.context()).unwrap();
        let (br, bd) = backend.commit(&bt, &mut backend.context()).unwrap();
        let roots = HashMap::from([(native, nr), (a, ar), (b, br)]);
        let tables = plan
            .compute_from_terminals(&[(native, &nt), (a, &at), (b, &bt)], compute)
            .unwrap();
        let out = tables[&out_slot].clone();
        let witness = Witness {
            tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
            openings: HashMap::from([(native, nd), (a, ad), (b, bd)]),
        };
        let proof = plan.prove(&backend, &roots, witness, &out, drive).unwrap();
        let merged = proof
            .items
            .iter()
            .flatten()
            .filter_map(|item| item.downcast_ref::<BatchedProof>())
            .filter(|batch| {
                batch
                    .child
                    .downcast_ref::<Vec<Opening>>()
                    .is_some_and(|o| o.len() == 1)
            })
            .count();
        assert_eq!(merged, 1);
        let bytes = proof.to_bytes().unwrap();
        let decoded = Proof::from_bytes(&bytes).unwrap();
        make_plan()
            .0
            .verify(&backend, &roots, &out, &decoded, drive)
            .unwrap();
        let index = decoded
            .items
            .iter()
            .position(|item| {
                item.as_ref()
                    .and_then(|item| item.downcast_ref::<BatchedProof>())
                    .is_some_and(|batch| batch.child.downcast_ref::<Vec<Opening>>().is_some())
            })
            .unwrap();
        let mut omitted = Proof::from_bytes(&bytes).unwrap();
        omitted.items[index] = None;
        assert!(make_plan()
            .0
            .verify(&backend, &roots, &out, &omitted, drive)
            .is_err());
        let mut wrong = out.clone();
        wrong[0] += Scalar::new(1);
        assert!(make_plan()
            .0
            .verify(&backend, &roots, &wrong, &decoded, drive)
            .is_err());
    }

    #[test]
    fn scaled_difference_binds_factor_and_both_sources() {
        use crate::node::op_node::scaled_difference::ScaledDifference;
        let backend = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let plan = |factor| {
            Plan::new(
                vec![
                    Box::new(ScaledDifference {
                        out: Slot(0),
                        left: Slot(1),
                        right: Slot(2),
                        factor,
                    }),
                    Box::new(Terminal { slot: Slot(1) }),
                    Box::new(Terminal { slot: Slot(2) }),
                ],
                Slot(0),
                vec![],
            )
            .unwrap()
        };
        let a: Vec<_> = (0..256).map(|i| Scalar::new(i * 256 + 7)).collect();
        let b: Vec<_> = (0..256).map(|_| Scalar::new(7)).collect();
        let (ar, ad) = backend.commit(&a, &mut backend.context()).unwrap();
        let (br, bd) = backend.commit(&b, &mut backend.context()).unwrap();
        let roots = HashMap::from([(Slot(1), ar), (Slot(2), br)]);
        let tables = plan(256)
            .compute_from_terminals(&[(Slot(1), &a), (Slot(2), &b)], compute)
            .unwrap();
        let output = tables[&Slot(0)].clone();
        assert_eq!(output[27], Scalar::new(27));
        let witness = Witness {
            tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
            openings: HashMap::from([(Slot(1), ad), (Slot(2), bd)]),
        };
        let proof = plan(256)
            .prove(&backend, &roots, witness, &output, drive)
            .unwrap();
        plan(256)
            .verify(&backend, &roots, &output, &proof, drive)
            .unwrap();
        assert!(plan(128)
            .verify(&backend, &roots, &output, &proof, drive)
            .is_err());
        let mut wrong = output.clone();
        wrong[0] += Scalar::new(1);
        assert!(plan(256)
            .verify(&backend, &roots, &wrong, &proof, drive)
            .is_err());
        assert!(crate::builder::Builder::new()
            .scaled_difference(Slot(0), Slot(0), 0)
            .is_err());
    }

    #[test]
    fn weighted_add_binds_factor_and_both_sources() {
        use crate::node::op_node::weighted_add::WeightedAdd;
        let backend = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let plan = |factor| {
            Plan::new(
                vec![
                    Box::new(WeightedAdd {
                        out: Slot(0),
                        left: Slot(1),
                        right: Slot(2),
                        factor,
                    }),
                    Box::new(Terminal { slot: Slot(1) }),
                    Box::new(Terminal { slot: Slot(2) }),
                ],
                Slot(0),
                vec![],
            )
            .unwrap()
        };
        let a: Vec<_> = (0..256).map(|i| Scalar::new(i)).collect();
        let b: Vec<_> = (0..256).map(|i| Scalar::new(i + 9)).collect();
        let (ar, ad) = backend.commit(&a, &mut backend.context()).unwrap();
        let (br, bd) = backend.commit(&b, &mut backend.context()).unwrap();
        let roots = HashMap::from([(Slot(1), ar), (Slot(2), br)]);
        let tables = plan(4096)
            .compute_from_terminals(&[(Slot(1), &a), (Slot(2), &b)], compute)
            .unwrap();
        let output = tables[&Slot(0)].clone();
        assert_eq!(output[27], a[27] + Scalar::new(4096) * b[27]);
        let witness = Witness {
            tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
            openings: HashMap::from([(Slot(1), ad), (Slot(2), bd)]),
        };
        let proof = plan(4096)
            .prove(&backend, &roots, witness, &output, drive)
            .unwrap();
        plan(4096)
            .verify(&backend, &roots, &output, &proof, drive)
            .unwrap();
        assert!(plan(2048)
            .verify(&backend, &roots, &output, &proof, drive)
            .is_err());
        let mut wrong = output.clone();
        wrong[0] += Scalar::new(1);
        assert!(plan(4096)
            .verify(&backend, &roots, &wrong, &proof, drive)
            .is_err());
    }

    #[test]
    fn deferred_terminal_remains_an_explicit_obligation() {
        let backend = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let make_plan = || {
            Plan::new(
                vec![
                    Box::new(Sub {
                        out: Slot(0),
                        left: Slot(1),
                        right: Slot(2),
                    }),
                    Box::new(DeferredTerminal { slot: Slot(1) }),
                    Box::new(Terminal { slot: Slot(2) }),
                ],
                Slot(0),
                vec![],
            )
            .unwrap()
        };
        let x: Vec<_> = (0..256).map(|i| Scalar::new(i + 3)).collect();
        let y: Vec<_> = (0..256).map(|i| Scalar::new(i + 5)).collect();
        let (y_root, y_data) = backend.commit(&y, &mut backend.context()).unwrap();
        let roots = HashMap::from([(Slot(2), y_root)]);
        let plan = make_plan();
        let tables = plan
            .compute_from_terminals(&[(Slot(1), &x), (Slot(2), &y)], compute)
            .unwrap();
        let point = vec![Scalar::new(7); 8];
        let claim = Claim {
            value: zkie_core::protocols::tensor::public::evaluate(&point, |i| tables[&Slot(0)][i])
                .unwrap(),
            point,
        };
        let witness = || Witness {
            tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
            openings: HashMap::from([(Slot(2), y_data.clone())]),
        };
        assert!(make_plan()
            .prove_multi_claims(
                &backend,
                &roots,
                witness(),
                &[(Slot(0), claim.clone())],
                drive
            )
            .is_err());
        let (proof, pending) = plan
            .prove_multi_claims_deferred(
                &backend,
                &roots,
                witness(),
                &[(Slot(0), claim.clone())],
                drive,
            )
            .unwrap();
        assert!(make_plan()
            .verify_multi_claims(&backend, &roots, &[(Slot(0), claim.clone())], &proof, drive)
            .is_err());
        let verified = make_plan()
            .verify_multi_claims_deferred(
                &backend,
                &roots,
                &[(Slot(0), claim.clone())],
                &proof,
                drive,
            )
            .unwrap();
        assert_eq!(pending[&Slot(1)], verified[&Slot(1)]);
        let obligation = &verified[&Slot(1)][0];
        assert_eq!(
            obligation.value,
            zkie_core::protocols::tensor::public::evaluate(&obligation.point, |i| x[i]).unwrap()
        );
        let mut wrong = claim;
        wrong.value += Scalar::new(1);
        assert!(make_plan()
            .verify_multi_claims_deferred(&backend, &roots, &[(Slot(0), wrong)], &proof, drive)
            .is_err());
    }

    #[test]
    fn full_domain_terminal_claims_merge_and_verify() {
        let backend = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let make_plan = || {
            Plan::new(
                vec![
                    Box::new(Add {
                        out: Slot(0),
                        left: Slot(1),
                        right: Slot(2),
                    }),
                    Box::new(Virtual {
                        out: Slot(1),
                        upstream: Slot(3),
                    }),
                    Box::new(Mul {
                        out: Slot(3),
                        left: Slot(5),
                        right: Slot(6),
                    }),
                    Box::new(Virtual {
                        out: Slot(2),
                        upstream: Slot(4),
                    }),
                    Box::new(Mul {
                        out: Slot(4),
                        left: Slot(5),
                        right: Slot(7),
                    }),
                    Box::new(Terminal { slot: Slot(5) }),
                    Box::new(Terminal { slot: Slot(6) }),
                    Box::new(Terminal { slot: Slot(7) }),
                ],
                Slot(0),
                vec![(Slot(0), Slot(3)), (Slot(3), Slot(4))],
            )
            .unwrap()
            .with_claim_merging()
            .unwrap()
            .with_terminal_claim_merging()
            .unwrap()
        };
        let mut roots = HashMap::new();
        let mut openings = HashMap::new();
        let input: Vec<_> = (5..=7)
            .map(|slot| {
                let table = (0..256)
                    .map(|i| Scalar::new(i + slot as u64))
                    .collect::<Vec<_>>();
                let (root, data) = backend.commit(&table, &mut backend.context()).unwrap();
                roots.insert(Slot(slot), root);
                openings.insert(Slot(slot), data);
                (Slot(slot), table)
            })
            .collect();
        let plan = make_plan();
        let borrowed: Vec<_> = input
            .iter()
            .map(|(slot, table)| (*slot, table.as_slice()))
            .collect();
        let tables = plan.compute_from_terminals(&borrowed, compute).unwrap();
        let output = tables[&Slot(0)].clone();
        let witness = Witness {
            tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
            openings: openings.clone(),
        };
        let proof = plan
            .prove(&backend, &roots, witness, &output, drive)
            .unwrap();
        let merged_terminal = proof
            .items
            .iter()
            .flatten()
            .filter_map(|item| item.downcast_ref::<BatchedProof>())
            .filter(|batch| {
                batch
                    .child
                    .downcast_ref::<Vec<Opening>>()
                    .is_some_and(|openings| openings.len() == 1)
            })
            .count();
        assert_eq!(merged_terminal, 1);
        let bytes = proof.to_bytes().unwrap();
        let decoded = Proof::from_bytes(&bytes).unwrap();
        make_plan()
            .verify(&backend, &roots, &output, &decoded, drive)
            .unwrap();
        let point = vec![Scalar::new(7); 8];
        let root = Claim {
            value: zkie_core::protocols::tensor::public::evaluate(&point, |i| output[i]).unwrap(),
            point,
        };
        let witness = Witness {
            tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
            openings,
        };
        let (routed, proved) = make_plan()
            .prove_multi_claims_with_closed(
                &backend,
                &roots,
                witness,
                &[(Slot(0), root.clone())],
                drive,
            )
            .unwrap();
        let checked = make_plan()
            .verify_multi_claims_with_closed(&backend, &roots, &[(Slot(0), root)], &routed, drive)
            .unwrap();
        assert_eq!(proved[&Slot(5)], checked[&Slot(5)]);
        let input_claim = &checked[&Slot(5)][0];
        let expected =
            zkie_core::protocols::tensor::public::evaluate(&input_claim.point, |i| input[0].1[i])
                .unwrap();
        assert_eq!(input_claim.value, expected);
        let mut wrong_output = output.clone();
        wrong_output[0] += Scalar::new(1);
        assert!(make_plan()
            .verify(&backend, &roots, &wrong_output, &decoded, drive)
            .is_err());
        let mut wrong_opening = Proof::from_bytes(&bytes).unwrap();
        wrong_opening.research_replace_terminal_opening().unwrap();
        assert!(make_plan()
            .verify(&backend, &roots, &output, &wrong_opening, drive)
            .is_err());
    }

    #[test]
    fn shared_virtual_claims_merge_and_still_close() {
        let backend = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let table = |n: u64| (0..256).map(|i| Scalar::new(n + i)).collect::<Vec<_>>();
        let a = table(1);
        let b = table(2);
        let c = table(3);
        let d = table(4);
        let mut roots = HashMap::new();
        let mut openings = HashMap::new();
        for (slot, t) in [(Slot(6), &a), (Slot(7), &b), (Slot(9), &c), (Slot(10), &d)] {
            let (root, data) = backend.commit(t, &mut backend.context()).unwrap();
            roots.insert(slot, root);
            openings.insert(slot, data);
        }
        let points = Rc::new(std::cell::RefCell::new(Vec::new()));
        let p = plan(points.clone()).with_claim_merging().unwrap();
        let tables = p
            .compute_from_terminals(
                &[(Slot(6), &a), (Slot(7), &b), (Slot(9), &c), (Slot(10), &d)],
                compute,
            )
            .unwrap();
        let output = tables[&Slot(0)].clone();
        let witness = Witness {
            tables: tables
                .iter()
                .map(|(slot, t)| (*slot, t.as_slice()))
                .collect(),
            openings,
        };
        let proof = p.prove(&backend, &roots, witness, &output, drive).unwrap();
        assert_eq!(points.borrow().len(), 2);
        assert_ne!(points.borrow()[0], points.borrow()[1]);
        assert!(proof.items[6].as_ref().unwrap().is::<BatchedProof>());
        let verifier = || {
            plan(Rc::new(std::cell::RefCell::new(Vec::new())))
                .with_claim_merging()
                .unwrap()
        };
        verifier()
            .verify(&backend, &roots, &output, &proof, drive)
            .unwrap();
        let bytes = proof.to_bytes().unwrap();
        let decoded = Proof::from_bytes(&bytes).unwrap();
        verifier()
            .verify(&backend, &roots, &output, &decoded, drive)
            .unwrap();
        assert!(plan(Rc::new(std::cell::RefCell::new(Vec::new())))
            .verify(&backend, &roots, &output, &decoded, drive)
            .is_err());
        let mut wrong = output.clone();
        wrong[0] += Scalar::new(1);
        assert!(verifier()
            .verify(&backend, &roots, &wrong, &decoded, drive)
            .is_err());
        let mut omitted = Proof::from_bytes(&bytes).unwrap();
        omitted.items[6] = None;
        assert!(verifier()
            .verify(&backend, &roots, &output, &omitted, drive)
            .is_err());
        let mut wrong_opening = Proof::from_bytes(&bytes).unwrap();
        wrong_opening.research_replace_terminal_opening().unwrap();
        assert!(verifier()
            .verify(&backend, &roots, &output, &wrong_opening, drive)
            .is_err());
    }
}

#[cfg(test)]
mod gelu_graph_tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    fn plan(b: &Backend) -> Plan {
        Plan::new(
            vec![
                Box::new(Gelu::new(b, Slot(0), Slot(1)).unwrap()),
                Box::new(Terminal { slot: Slot(1) }),
            ],
            Slot(0),
            vec![],
        )
        .unwrap()
    }
    fn drive<'a>(
        p: &Program<State<'a>, &'static str>,
        s: &mut State<'a>,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    fn compute(
        p: &Program<ComputeState, &'static str>,
        s: &mut ComputeState,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    #[test]
    fn gelu_relation_routes_and_opens_graph_claims() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let x: Vec<_> = (0..256)
            .map(|i| signed_field((i as i64 - 128) * 17))
            .collect();
        let (root, data) = b.commit(&x, &mut b.context()).unwrap();
        let roots = HashMap::from([(Slot(1), root)]);
        let openings = HashMap::from([(Slot(1), data)]);
        let p = plan(&b);
        let tables = p.compute_from_terminals(&[(Slot(1), &x)], compute).unwrap();
        let output = tables[&Slot(0)].clone();
        let witness = Witness {
            tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
            openings,
        };
        let proof = p.prove(&b, &roots, witness, &output, drive).unwrap();
        plan(&b).verify(&b, &roots, &output, &proof, drive).unwrap();
        let bytes = proof.to_bytes().unwrap();
        let decoded = Proof::from_bytes(&bytes).unwrap();
        plan(&b)
            .verify(&b, &roots, &output, &decoded, drive)
            .unwrap();
        let mut wrong = output.clone();
        wrong[0] += Scalar::new(1);
        assert!(plan(&b)
            .verify(&b, &roots, &wrong, &decoded, drive)
            .is_err());
    }
}

#[cfg(test)]
mod q8_exp_graph_tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    fn plan(b: &Backend) -> Plan {
        Plan::new(
            vec![
                Box::new(Q8Exp::new(b, Slot(0), Slot(1)).unwrap()),
                Box::new(Terminal { slot: Slot(1) }),
            ],
            Slot(0),
            vec![],
        )
        .unwrap()
    }
    fn drive<'a>(
        p: &Program<State<'a>, &'static str>,
        s: &mut State<'a>,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    fn compute(
        p: &Program<ComputeState, &'static str>,
        s: &mut ComputeState,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    #[test]
    fn exp_relation_routes_and_opens_graph_claims() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let x: Vec<_> = (0..256).map(|i| signed_field(-(i as i64) * 17)).collect();
        let (root, data) = b.commit(&x, &mut b.context()).unwrap();
        let roots = HashMap::from([(Slot(1), root)]);
        let openings = HashMap::from([(Slot(1), data)]);
        let p = plan(&b);
        let tables = p.compute_from_terminals(&[(Slot(1), &x)], compute).unwrap();
        let output = tables[&Slot(0)].clone();
        let witness = Witness {
            tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
            openings,
        };
        let proof = p.prove(&b, &roots, witness, &output, drive).unwrap();
        plan(&b).verify(&b, &roots, &output, &proof, drive).unwrap();
        let bytes = proof.to_bytes().unwrap();
        let decoded = Proof::from_bytes(&bytes).unwrap();
        plan(&b)
            .verify(&b, &roots, &output, &decoded, drive)
            .unwrap();
        let mut wrong = output.clone();
        wrong[0] += Scalar::new(1);
        assert!(plan(&b)
            .verify(&b, &roots, &wrong, &decoded, drive)
            .is_err());
    }
}

#[cfg(test)]
mod root_div_graph_tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    fn plan() -> Plan {
        Plan::new(
            vec![
                Box::new(ISqrt {
                    out: Slot(0),
                    input: Slot(1),
                    input_bits: 40,
                }),
                Box::new(Virtual {
                    out: Slot(1),
                    upstream: Slot(4),
                }),
                Box::new(DivRne {
                    out: Slot(4),
                    numerator: Slot(2),
                    denominator: Slot(3),
                }),
                Box::new(Terminal { slot: Slot(2) }),
                Box::new(Terminal { slot: Slot(3) }),
            ],
            Slot(0),
            vec![(Slot(0), Slot(4))],
        )
        .unwrap()
    }
    fn drive<'a>(
        p: &Program<State<'a>, &'static str>,
        s: &mut State<'a>,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    fn compute(
        p: &Program<ComputeState, &'static str>,
        s: &mut ComputeState,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    #[test]
    fn division_and_root_route_claims() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let n: Vec<_> = (0..256).map(|i| Scalar::new(i * 100)).collect();
        let d = vec![Scalar::new(2); 256];
        let (nr, nd) = b.commit(&n, &mut b.context()).unwrap();
        let (dr, dd) = b.commit(&d, &mut b.context()).unwrap();
        let roots = HashMap::from([(Slot(2), nr), (Slot(3), dr)]);
        let openings = HashMap::from([(Slot(2), nd), (Slot(3), dd)]);
        let p = plan();
        let tables = p
            .compute_from_terminals(&[(Slot(2), &n), (Slot(3), &d)], compute)
            .unwrap();
        let output = tables[&Slot(0)].clone();
        let witness = Witness {
            tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
            openings,
        };
        let proof = p.prove(&b, &roots, witness, &output, drive).unwrap();
        plan().verify(&b, &roots, &output, &proof, drive).unwrap();
        let bytes = proof.to_bytes().unwrap();
        let decoded = Proof::from_bytes(&bytes).unwrap();
        plan().verify(&b, &roots, &output, &decoded, drive).unwrap();
        let mut wrong = output.clone();
        wrong[0] += Scalar::new(1);
        assert!(plan().verify(&b, &roots, &wrong, &decoded, drive).is_err());
    }
}

#[cfg(test)]
mod bit_permutation_tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    fn plan(perm: [u8; 8], flip: u8) -> Plan {
        Plan::new(
            vec![
                Box::new(BitPermute::new(Slot(0), Slot(1), perm, flip).unwrap()),
                Box::new(Terminal { slot: Slot(1) }),
            ],
            Slot(0),
            vec![],
        )
        .unwrap()
    }
    fn drive<'a>(
        p: &Program<State<'a>, &'static str>,
        s: &mut State<'a>,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    fn compute(
        p: &Program<ComputeState, &'static str>,
        s: &mut ComputeState,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    #[test]
    fn permutation_routes_and_binds() {
        assert!(BitPermute::new(Slot(0), Slot(1), [0; 8], 0).is_err());
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let x: Vec<_> = (0..256)
            .map(|i| Scalar::new((i * i + 3 * i) as u64))
            .collect();
        let (root, data) = b.commit(&x, &mut b.context()).unwrap();
        let roots = HashMap::from([(Slot(1), root)]);
        let perm = [7, 2, 1, 5, 0, 4, 6, 3];
        let p = plan(perm, 0x92);
        let tables = p.compute_from_terminals(&[(Slot(1), &x)], compute).unwrap();
        let out = tables[&Slot(0)].clone();
        let witness = Witness {
            tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
            openings: HashMap::from([(Slot(1), data)]),
        };
        let proof = p.prove(&b, &roots, witness, &out, drive).unwrap();
        plan(perm, 0x92)
            .verify(&b, &roots, &out, &proof, drive)
            .unwrap();
        let bytes = proof.to_bytes().unwrap();
        let p = Proof::from_bytes(&bytes).unwrap();
        plan(perm, 0x92)
            .verify(&b, &roots, &out, &p, drive)
            .unwrap();
        assert!(plan(perm, 0x93)
            .verify(&b, &roots, &out, &p, drive)
            .is_err());
    }
}

#[cfg(test)]
mod bit_reduction_tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    fn plan(bit: u8) -> Plan {
        Plan::new(
            vec![
                Box::new(SumBit::new(Slot(0), Slot(1), bit).unwrap()),
                Box::new(Virtual {
                    out: Slot(1),
                    upstream: Slot(2),
                }),
                Box::new(BroadcastBit::new(Slot(2), Slot(3), 1, false).unwrap()),
                Box::new(Terminal { slot: Slot(3) }),
            ],
            Slot(0),
            vec![(Slot(0), Slot(2))],
        )
        .unwrap()
    }
    fn drive<'a>(
        p: &Program<State<'a>, &'static str>,
        s: &mut State<'a>,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    fn compute(
        p: &Program<ComputeState, &'static str>,
        s: &mut ComputeState,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    #[test]
    fn bit_reduction_proves_both_claims() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let x: Vec<_> = (0..256)
            .map(|i| Scalar::new((i * i + 3 * i) as u64))
            .collect();
        let (root, data) = b.commit(&x, &mut b.context()).unwrap();
        let roots = HashMap::from([(Slot(3), root)]);
        let p = plan(4);
        let tables = p.compute_from_terminals(&[(Slot(3), &x)], compute).unwrap();
        let out = tables[&Slot(0)].clone();
        for i in 0..256 {
            let lo = i & !(1 << 4);
            let hi = i | (1 << 4);
            assert_eq!(out[i], x[lo & !2] + x[hi & !2]);
        }
        let witness = Witness {
            tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
            openings: HashMap::from([(Slot(3), data)]),
        };
        let proof = p.prove(&b, &roots, witness, &out, drive).unwrap();
        plan(4).verify(&b, &roots, &out, &proof, drive).unwrap();
        let bytes = proof.to_bytes().unwrap();
        let p = Proof::from_bytes(&bytes).unwrap();
        plan(4).verify(&b, &roots, &out, &p, drive).unwrap();
        assert!(plan(5).verify(&b, &roots, &out, &p, drive).is_err());
    }
}

#[cfg(test)]
mod packed_linear_tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    fn plan() -> Plan {
        let nodes: Vec<Box<dyn Relation>> = vec![
            Box::new(Add {
                out: Slot(0),
                left: Slot(1),
                right: Slot(2),
            }),
            Box::new(Virtual {
                out: Slot(1),
                upstream: Slot(3),
            }),
            Box::new(DivRne {
                out: Slot(3),
                numerator: Slot(4),
                denominator: Slot(5),
            }),
            Box::new(Virtual {
                out: Slot(4),
                upstream: Slot(6),
            }),
            Box::new(SumBit::new(Slot(6), Slot(7), 1).unwrap()),
            Box::new(Virtual {
                out: Slot(7),
                upstream: Slot(8),
            }),
            Box::new(SumBit::new(Slot(8), Slot(9), 0).unwrap()),
            Box::new(Virtual {
                out: Slot(9),
                upstream: Slot(10),
            }),
            Box::new(Mul {
                out: Slot(10),
                left: Slot(11),
                right: Slot(12),
            }),
            Box::new(Virtual {
                out: Slot(11),
                upstream: Slot(13),
            }),
            Box::new(BroadcastBit::new(Slot(13), Slot(14), 5, false).unwrap()),
            Box::new(Virtual {
                out: Slot(14),
                upstream: Slot(15),
            }),
            Box::new(BroadcastBit::new(Slot(15), Slot(16), 4, false).unwrap()),
            Box::new(Virtual {
                out: Slot(16),
                upstream: Slot(17),
            }),
            Box::new(BroadcastBit::new(Slot(17), Slot(18), 3, false).unwrap()),
            Box::new(Virtual {
                out: Slot(18),
                upstream: Slot(19),
            }),
            Box::new(BroadcastBit::new(Slot(19), Slot(20), 2, false).unwrap()),
            Box::new(Virtual {
                out: Slot(12),
                upstream: Slot(21),
            }),
            Box::new(BroadcastBit::new(Slot(21), Slot(22), 7, false).unwrap()),
            Box::new(Virtual {
                out: Slot(22),
                upstream: Slot(23),
            }),
            Box::new(BroadcastBit::new(Slot(23), Slot(24), 6, false).unwrap()),
            Box::new(Virtual {
                out: Slot(2),
                upstream: Slot(25),
            }),
            Box::new(BroadcastBit::new(Slot(25), Slot(26), 7, false).unwrap()),
            Box::new(Virtual {
                out: Slot(26),
                upstream: Slot(27),
            }),
            Box::new(BroadcastBit::new(Slot(27), Slot(28), 6, false).unwrap()),
            Box::new(Virtual {
                out: Slot(28),
                upstream: Slot(29),
            }),
            Box::new(BroadcastBit::new(Slot(29), Slot(30), 1, false).unwrap()),
            Box::new(Virtual {
                out: Slot(30),
                upstream: Slot(31),
            }),
            Box::new(BroadcastBit::new(Slot(31), Slot(32), 0, false).unwrap()),
            Box::new(Terminal { slot: Slot(20) }),
            Box::new(Terminal { slot: Slot(24) }),
            Box::new(Terminal { slot: Slot(32) }),
            Box::new(Terminal { slot: Slot(5) }),
        ];
        let ops: Vec<_> = nodes
            .iter()
            .filter(|n| n.kind() == NodeKind::Op)
            .map(|n| n.output())
            .collect();
        let links = ops.windows(2).map(|w| (w[0], w[1])).collect();
        Plan::new(nodes, Slot(0), links).unwrap()
    }
    fn drive<'a>(
        p: &Program<State<'a>, &'static str>,
        s: &mut State<'a>,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    fn compute(
        p: &Program<ComputeState, &'static str>,
        s: &mut ComputeState,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    fn rnd(n: i64) -> i64 {
        let q = n.div_euclid(256);
        let r = n.rem_euclid(256);
        q + i64::from(r > 128 || (r == 128 && q % 2 != 0))
    }
    #[test]
    fn packed_3_by_4_to_16_linear_reference_and_proof() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let mut x = vec![Scalar::new(0); 256];
        let mut w = x.clone();
        let mut bias = x.clone();
        let xx = |r: usize, k: usize| ((r * 19 + k * 13) % 49) as i64 - 24;
        let ww = |j: usize, k: usize| ((j * 7 + k * 11) % 51) as i64 - 25;
        let bb = |j: usize| j as i64 - 8;
        for r in 0..3 {
            for k in 0..4 {
                x[(r << 6) | k] = signed_field(xx(r, k));
            }
        }
        for j in 0..16 {
            bias[j << 2] = signed_field(bb(j));
            for k in 0..4 {
                w[(j << 2) | k] = signed_field(ww(j, k));
            }
        }
        let denom = vec![Scalar::new(256); 256];
        let entries = [
            (Slot(20), x),
            (Slot(24), w),
            (Slot(32), bias),
            (Slot(5), denom),
        ];
        let mut roots = HashMap::new();
        let mut openings = HashMap::new();
        for (slot, table) in &entries {
            let (r, d) = b.commit(table, &mut b.context()).unwrap();
            roots.insert(*slot, r);
            openings.insert(*slot, d);
        }
        let p = plan();
        let terminals: Vec<_> = entries.iter().map(|(s, t)| (*s, t.as_slice())).collect();
        let tables = p.compute_from_terminals(&terminals, compute).unwrap();
        let out = tables[&Slot(0)].clone();
        for r in 0..3 {
            for j in 0..16 {
                let n: i64 = (0..4).map(|k| xx(r, k) * ww(j, k)).sum();
                let expected = signed_field(rnd(n) + bb(j));
                for k in 0..4 {
                    assert_eq!(out[(r << 6) | (j << 2) | k], expected, "row {r} col {j}");
                }
            }
        }
        let witness = Witness {
            tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
            openings,
        };
        let proof = p.prove(&b, &roots, witness, &out, drive).unwrap();
        plan().verify(&b, &roots, &out, &proof, drive).unwrap();
        let bytes = proof.to_bytes().unwrap();
        eprintln!("packed_linear_proof_bytes={}", bytes.len());
        let decoded = Proof::from_bytes(&bytes).unwrap();
        plan().verify(&b, &roots, &out, &decoded, drive).unwrap();
        let mut wrong = out.clone();
        wrong[0] += Scalar::new(1);
        assert!(plan().verify(&b, &roots, &wrong, &decoded, drive).is_err());
    }
}

#[cfg(test)]
mod pair_max_graph_tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    fn plan() -> Plan {
        Plan::new(
            vec![
                Box::new(PairMax {
                    out: Slot(0),
                    left: Slot(1),
                    right: Slot(2),
                }),
                Box::new(Terminal { slot: Slot(1) }),
                Box::new(Terminal { slot: Slot(2) }),
            ],
            Slot(0),
            vec![],
        )
        .unwrap()
    }
    fn drive<'a>(
        p: &Program<State<'a>, &'static str>,
        s: &mut State<'a>,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    fn compute(
        p: &Program<ComputeState, &'static str>,
        s: &mut ComputeState,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    #[test]
    fn maximum_routes_both_inputs() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let a: Vec<_> = (0..256).map(|i| signed_field(i as i64 - 128)).collect();
        let c: Vec<_> = (0..256).map(|i| signed_field(127 - i as i64)).collect();
        let (ar, ad) = b.commit(&a, &mut b.context()).unwrap();
        let (cr, cd) = b.commit(&c, &mut b.context()).unwrap();
        let roots = HashMap::from([(Slot(1), ar), (Slot(2), cr)]);
        let openings = HashMap::from([(Slot(1), ad), (Slot(2), cd)]);
        let p = plan();
        let tables = p
            .compute_from_terminals(&[(Slot(1), &a), (Slot(2), &c)], compute)
            .unwrap();
        let out = tables[&Slot(0)].clone();
        for i in 0..256 {
            assert_eq!(out[i], signed_field((i as i64 - 128).max(127 - i as i64)));
        }
        let witness = Witness {
            tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
            openings,
        };
        let proof = p.prove(&b, &roots, witness, &out, drive).unwrap();
        plan().verify(&b, &roots, &out, &proof, drive).unwrap();
        let bytes = proof.to_bytes().unwrap();
        let decoded = Proof::from_bytes(&bytes).unwrap();
        plan().verify(&b, &roots, &out, &decoded, drive).unwrap();
        let mut wrong = out.clone();
        wrong[0] += Scalar::new(1);
        assert!(plan().verify(&b, &roots, &wrong, &decoded, drive).is_err());
    }
}

#[cfg(test)]
mod merged_identity_tests {
    use super::*;
    fn plan(bit: u8, value: bool) -> Plan {
        Plan::new(
            vec![
                Box::new(BroadcastBit::new(Slot(0), Slot(1), bit, value).unwrap()),
                Box::new(Terminal { slot: Slot(1) }),
            ],
            Slot(0),
            vec![],
        )
        .unwrap()
        .with_claim_merging()
        .unwrap()
    }
    #[test]
    fn relation_configuration_changes_merged_identity_descriptor() {
        let a = plan(1, false).relation_versions().unwrap();
        assert_ne!(a, plan(2, false).relation_versions().unwrap());
        assert_ne!(a, plan(1, true).relation_versions().unwrap());
    }
    #[test]
    fn relation_configuration_changes_unmerged_identity_descriptor() {
        let unmerged = |bit, value| {
            Plan::new(
                vec![
                    Box::new(BroadcastBit::new(Slot(0), Slot(1), bit, value).unwrap()),
                    Box::new(Terminal { slot: Slot(1) }),
                ],
                Slot(0),
                vec![],
            )
            .unwrap()
            .relation_versions()
            .unwrap()
        };
        let a = unmerged(1, false);
        assert_ne!(a, unmerged(2, false));
        assert_ne!(a, unmerged(1, true));
    }
}

#[cfg(test)]
mod runtime_inactive_tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    fn plan() -> Plan {
        Plan::new(
            vec![
                Box::new(GuardedSelect {
                    out: Slot(0),
                    guard: Slot(1),
                    left: Slot(2),
                    right: Slot(3),
                }),
                Box::new(Virtual {
                    out: Slot(2),
                    upstream: Slot(4),
                }),
                Box::new(Add {
                    out: Slot(4),
                    left: Slot(5),
                    right: Slot(6),
                }),
                Box::new(Virtual {
                    out: Slot(3),
                    upstream: Slot(7),
                }),
                Box::new(Mul {
                    out: Slot(7),
                    left: Slot(5),
                    right: Slot(9),
                }),
                Box::new(Terminal { slot: Slot(1) }),
                Box::new(Terminal { slot: Slot(5) }),
                Box::new(Terminal { slot: Slot(6) }),
                Box::new(Terminal { slot: Slot(9) }),
            ],
            Slot(0),
            vec![(Slot(0), Slot(4)), (Slot(4), Slot(7))],
        )
        .unwrap()
        .with_runtime_inactive()
        .unwrap()
    }
    fn drive<'a>(
        p: &Program<State<'a>, &'static str>,
        s: &mut State<'a>,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    fn compute(
        p: &Program<ComputeState, &'static str>,
        s: &mut ComputeState,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    #[test]
    fn guarded_inactive_edges_and_shared_terminal() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        for bit in [0u64, 1] {
            let guard = vec![Scalar::new(bit); 256];
            let a: Vec<_> = (0..256).map(|i| Scalar::new(i + 1)).collect();
            let c: Vec<_> = (0..256).map(|i| Scalar::new(i + 2)).collect();
            let d: Vec<_> = (0..256).map(|i| Scalar::new(i + 3)).collect();
            let entries = [(Slot(1), guard), (Slot(5), a), (Slot(6), c), (Slot(9), d)];
            let mut roots = HashMap::new();
            let mut openings = HashMap::new();
            for (s, t) in &entries {
                let (r, d) = b.commit(t, &mut b.context()).unwrap();
                roots.insert(*s, r);
                openings.insert(*s, d);
            }
            let p = plan();
            let inputs: Vec<_> = entries.iter().map(|(s, t)| (*s, t.as_slice())).collect();
            let tables = p.compute_from_terminals(&inputs, compute).unwrap();
            let output = tables[&Slot(0)].clone();
            for i in 0..256 {
                let expected = if bit == 1 {
                    entries[1].1[i] + entries[2].1[i]
                } else {
                    entries[1].1[i] * entries[3].1[i]
                };
                assert_eq!(output[i], expected);
            }
            let witness = Witness {
                tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
                openings,
            };
            let proof = p.prove(&b, &roots, witness, &output, drive).unwrap();
            plan().verify(&b, &roots, &output, &proof, drive).unwrap();
            if bit == 0 {
                assert!(proof.items[1].as_ref().unwrap().is::<Skipped>());
                assert!(proof.items[2].as_ref().unwrap().is::<Skipped>());
            } else {
                assert!(proof.items[3].as_ref().unwrap().is::<Skipped>());
                assert!(proof.items[4].as_ref().unwrap().is::<Skipped>());
            }
            let bytes = proof.to_bytes().unwrap();
            let decoded = Proof::from_bytes(&bytes).unwrap();
            plan().verify(&b, &roots, &output, &decoded, drive).unwrap();
            let mut badroots = roots.clone();
            badroots.insert(Slot(5), roots[&Slot(9)].clone());
            assert!(plan()
                .verify(&b, &badroots, &output, &decoded, drive)
                .is_err());
            let mut bad = Proof::from_bytes(&bytes).unwrap();
            let gp = Rc::get_mut(bad.items[0].as_mut().unwrap())
                .unwrap()
                .downcast_mut::<GuardProof>()
                .unwrap();
            gp.bit ^= 1;
            assert!(plan().verify(&b, &roots, &output, &bad, drive).is_err());
            let mut missing = Proof::from_bytes(&bytes).unwrap();
            missing.items[0] = None;
            assert!(plan().verify(&b, &roots, &output, &missing, drive).is_err());
            let mut skipped_active = Proof::from_bytes(&bytes).unwrap();
            skipped_active.items[if bit == 1 { 2 } else { 4 }] = Some(Rc::new(Skipped));
            assert!(plan()
                .verify(&b, &roots, &output, &skipped_active, drive)
                .is_err());
        }
    }
}

#[cfg(all(test, debug_assertions))]
mod intermediate_fixture_tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    fn plan(b: &Backend) -> Plan {
        Plan::new(
            vec![
                Box::new(Gelu::new(b, Slot(0), Slot(1)).unwrap()),
                Box::new(Virtual {
                    out: Slot(1),
                    upstream: Slot(2),
                }),
                Box::new(Q8Exp::new(b, Slot(2), Slot(3)).unwrap()),
                Box::new(Terminal { slot: Slot(3) }),
            ],
            Slot(0),
            vec![(Slot(0), Slot(2))],
        )
        .unwrap()
        .with_claim_merging()
        .unwrap()
    }
    fn drive<'a>(
        p: &Program<State<'a>, &'static str>,
        s: &mut State<'a>,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    fn compute(
        p: &Program<ComputeState, &'static str>,
        s: &mut ComputeState,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    #[test]
    fn substituted_intermediate_root_is_rejected() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let x: Vec<_> = (0..256).map(|i| signed_field(-(i as i64) * 17)).collect();
        let (root, data) = b.commit(&x, &mut b.context()).unwrap();
        let roots = HashMap::from([(Slot(3), root)]);
        let p = plan(&b);
        let tables = p.compute_from_terminals(&[(Slot(3), &x)], compute).unwrap();
        let out = tables[&Slot(0)].clone();
        let witness = Witness {
            tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
            openings: HashMap::from([(Slot(3), data)]),
        };
        let proof = p.prove(&b, &roots, witness, &out, drive).unwrap();
        plan(&b).verify(&b, &roots, &out, &proof, drive).unwrap();
        let bytes = proof.to_bytes().unwrap();
        let mut bad = Proof::from_bytes(&bytes).unwrap();
        bad.research_replace_intermediate_root().unwrap();
        assert!(plan(&b).verify(&b, &roots, &out, &bad, drive).is_err());
    }
}

#[cfg(test)]
mod linked_static_lookup_tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    fn plan(b: &Backend) -> Plan {
        Plan::new(
            vec![
                Box::new(
                    Gelu::new(b, Slot(0), Slot(1))
                        .unwrap()
                        .with_table_slots(Slot(4), Slot(5)),
                ),
                Box::new(Virtual {
                    out: Slot(1),
                    upstream: Slot(2),
                }),
                Box::new(
                    Q8Exp::new(b, Slot(2), Slot(3))
                        .unwrap()
                        .with_table_slot(Slot(6)),
                ),
                Box::new(Terminal { slot: Slot(3) }),
                Box::new(StaticTerminal { slot: Slot(4) }),
                Box::new(StaticTerminal { slot: Slot(5) }),
                Box::new(StaticTerminal { slot: Slot(6) }),
            ],
            Slot(0),
            vec![(Slot(0), Slot(2))],
        )
        .unwrap()
    }
    fn drive<'a>(
        p: &Program<State<'a>, &'static str>,
        s: &mut State<'a>,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    fn compute(
        p: &Program<ComputeState, &'static str>,
        s: &mut ComputeState,
        phase: Phase,
    ) -> Result<(), &'static str> {
        for &id in p.order() {
            p.run_node(id, phase, s).map_err(|_| "dispatch")?;
        }
        Ok(())
    }
    #[test]
    fn lookup_static_ports_are_routed_and_bound() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let (a, c) = crate::node::op_node::gelu::relation::tables();
        let inputs = vec![
            (Slot(3), vec![signed_field(-256); 256]),
            (Slot(4), a.into_iter().map(signed_field).collect()),
            (Slot(5), c.into_iter().map(signed_field).collect()),
            (
                Slot(6),
                crate::node::op_node::exponential::relation::static_table()
                    .into_iter()
                    .map(Scalar::new)
                    .collect(),
            ),
        ];
        let mut roots = HashMap::new();
        let mut openings = HashMap::new();
        for (slot, values) in &inputs {
            let (root, data) = b.commit(values, &mut b.context()).unwrap();
            roots.insert(*slot, root);
            openings.insert(*slot, data);
        }
        let p = plan(&b);
        let refs: Vec<_> = inputs.iter().map(|(s, v)| (*s, v.as_slice())).collect();
        let tables = p.compute_from_terminals(&refs, compute).unwrap();
        let output = tables[&Slot(0)].clone();
        let witness = Witness {
            tables: tables.iter().map(|(s, t)| (*s, t.as_slice())).collect(),
            openings,
        };
        let proof = p.prove(&b, &roots, witness, &output, drive).unwrap();
        plan(&b).verify(&b, &roots, &output, &proof, drive).unwrap();
        let bytes = proof.to_bytes().unwrap();
        let decoded = Proof::from_bytes(&bytes).unwrap();
        plan(&b)
            .verify(&b, &roots, &output, &decoded, drive)
            .unwrap();
        let mut wrong = roots.clone();
        wrong.insert(Slot(6), roots[&Slot(4)].clone());
        assert!(plan(&b)
            .verify(&b, &wrong, &output, &decoded, drive)
            .is_err());
        let mut altered = inputs.clone();
        altered[3].1[0] += Scalar::new(1);
        let badrefs: Vec<_> = altered.iter().map(|(s, v)| (*s, v.as_slice())).collect();
        assert!(plan(&b).compute_from_terminals(&badrefs, compute).is_err());
    }
}

#[cfg(test)]
mod operator_owned_range_tests {
    use super::*;
    struct Custom {
        out: Slot,
        input: Slot,
    }
    impl Relation for Custom {
        fn kind(&self) -> NodeKind {
            NodeKind::Op
        }
        fn output(&self) -> Slot {
            self.out
        }
        fn inputs(&self) -> Vec<Slot> {
            vec![self.input]
        }
        fn bind(&self, _: &mut Context) {}
        fn numeric_version(&self) -> Option<&'static [u8]> {
            Some(b"test-custom-range-v1")
        }
        fn infer_numeric_bounds(
            &self,
            inputs: &[crate::numeric::bounds::Bound],
            same: bool,
        ) -> Result<crate::numeric::bounds::Bound, &'static str> {
            if same || inputs.len() != 1 {
                return Err("custom range inputs");
            }
            Ok(inputs[0])
        }
        fn compute(&self, _: &mut ComputeState) -> Result<(), &'static str> {
            Err("range-only test")
        }
        fn prove(&self, _: &mut State<'_>) -> Result<Item, &'static str> {
            Err("range-only test")
        }
        fn verify(&self, _: &mut State<'_>, _: &dyn Any) -> Result<(), &'static str> {
            Err("range-only test")
        }
    }
    #[test]
    fn new_relation_can_supply_bounds_without_central_type_registration() {
        let p = Plan::new(
            vec![
                Box::new(Custom {
                    out: Slot(0),
                    input: Slot(1),
                }),
                Box::new(Terminal { slot: Slot(1) }),
            ],
            Slot(0),
            vec![],
        )
        .unwrap();
        let b = crate::numeric::bounds::Bound {
            lo: -3,
            hi: 5,
            frac: 2,
        };
        assert_eq!(p.infer_numeric_bound(Slot(0), &[b]), Ok(b));
        assert!(p.infer_numeric_bound(Slot(0), &[]).is_err());
        assert!(p.infer_numeric_bound(Slot(99), &[b]).is_err());
    }
}
