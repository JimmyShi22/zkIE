//! Dispatch only: reviewed implementations must verify the complete relation,
//! statement, graph, transcript, claims and all authenticated terminals.
use std::collections::HashMap;
use std::hash::Hash;

/// Implementations are installed by the verifier, never selected as code by a proof.
pub trait ReviewedVerifier<S, P, E> {
    fn verify(&self, expected_statement: &S, proof: &P) -> Result<(), E>;
}

#[derive(Debug, PartialEq, Eq)]
pub enum DispatchError<E> {
    UnknownProofDag,
    Rejected(E),
}

pub struct VerifierRegistry<I, S, P, E> {
    implementations: HashMap<I, Box<dyn ReviewedVerifier<S, P, E>>>,
}

impl<I: Eq + Hash, S, P, E> Default for VerifierRegistry<I, S, P, E> {
    fn default() -> Self { Self { implementations: HashMap::new() } }
}

impl<I: Eq + Hash, S, P, E> VerifierRegistry<I, S, P, E> {
    /// Only trusted setup may register reviewed implementations. Replacing a
    /// registered identity is rejected rather than silently changing its meaning.
    pub fn register(&mut self, id: I, implementation: Box<dyn ReviewedVerifier<S, P, E>>) -> Result<(), ()> {
        use std::collections::hash_map::Entry;
        match self.implementations.entry(id) {
            Entry::Vacant(entry) => { entry.insert(implementation); Ok(()) }
            Entry::Occupied(_) => Err(()),
        }
    }

    pub fn verify(&self, id: &I, expected_statement: &S, proof: &P) -> Result<(), DispatchError<E>> {
        let verifier = self.implementations.get(id).ok_or(DispatchError::UnknownProofDag)?;
        verifier.verify(expected_statement, proof).map_err(DispatchError::Rejected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // Deliberately not a proof protocol; only exercises dispatch and ownership.
    struct ExactStatement;
    impl ReviewedVerifier<u8, u8, &'static str> for ExactStatement {
        fn verify(&self, statement: &u8, proof: &u8) -> Result<(), &'static str> {
            if statement == proof { Ok(()) } else { Err("statement mismatch") }
        }
    }

    #[test]
    fn dispatch_is_whitelisted_and_uses_verifier_statement() {
        let mut registry = VerifierRegistry::default();
        assert_eq!(registry.register(1_u8, Box::new(ExactStatement)), Ok(()));
        assert_eq!(registry.register(1_u8, Box::new(ExactStatement)), Err(()));
        assert_eq!(registry.verify(&2, &7, &7), Err(DispatchError::UnknownProofDag));
        assert_eq!(registry.verify(&1, &7, &8), Err(DispatchError::Rejected("statement mismatch")));
        assert_eq!(registry.verify(&1, &7, &7), Ok(()));
    }

    // A fully public, deterministic fixture tests plumbing only: it is not a
    // zero-knowledge proof and makes no statement about a private model.
    struct PublicStatement { coefficients: [i64; 2], expected_output: i64 }
    struct PublicProof { claim: zkie_graph::Claim<i64, i64>, output: i64 }
    struct PublicRelation;
    impl ReviewedVerifier<PublicStatement, PublicProof, &'static str> for PublicRelation {
        fn verify(&self, statement: &PublicStatement, proof: &PublicProof) -> Result<(), &'static str> {
            if proof.output != statement.expected_output { return Err("statement"); }
            if proof.claim.value.checked_add(proof.claim.point) != Some(proof.output) { return Err("relation"); }
            let valid = zkie_graph::check_public_terminal(&proof.claim, |point| {
                statement.coefficients[1].checked_mul(*point)
                    .and_then(|v| v.checked_add(statement.coefficients[0])).ok_or("overflow")
            })?;
            if !valid { return Err("terminal"); }
            Ok(())
        }
    }

    #[test]
    fn public_fixture_requires_statement_relation_and_terminal() {
        let mut registry = VerifierRegistry::default();
        registry.register(1_u8, Box::new(PublicRelation)).unwrap();
        let statement = PublicStatement { coefficients: [2, 3], expected_output: 10 };
        let proof = PublicProof { claim: zkie_graph::Claim { point: 2, value: 8 }, output: 10 };
        assert_eq!(registry.verify(&1, &statement, &proof), Ok(()));
        let bad_statement = PublicStatement { coefficients: [2, 3], expected_output: 11 };
        assert_eq!(registry.verify(&1, &bad_statement, &proof), Err(DispatchError::Rejected("statement")));
        let bad_relation = PublicProof { claim: zkie_graph::Claim { point: 3, value: 8 }, output: 10 };
        assert_eq!(registry.verify(&1, &statement, &bad_relation), Err(DispatchError::Rejected("relation")));
        let bad_terminal = PublicStatement { coefficients: [3, 3], expected_output: 10 };
        assert_eq!(registry.verify(&1, &bad_terminal, &proof), Err(DispatchError::Rejected("terminal")));
        assert_eq!(registry.verify(&2, &statement, &proof), Err(DispatchError::UnknownProofDag));
    }


    #[test]
    fn graph_data_and_public_verifier_remain_independent() {
        use crate::witness::{GraphWitness, NodeAccessError, ComputeError, Origin};
        use zkie_graph::{Graph, NodeId, NodeKind};
        let mut graph = Graph::default();
        let data = graph.add_node(NodeKind::Data);
        let op = graph.add_node(NodeKind::Op);
        let mut witness = GraphWitness::new(&graph).unwrap();
        witness.insert_hint(data, 8_i64).unwrap();
        assert_eq!(witness.get(op), Err(NodeAccessError::NotDataNode));
        assert_eq!(witness.get(NodeId(999)), Err(NodeAccessError::UnknownNode));
        assert_eq!(witness.get_or_try_compute(op, || -> Result<i64, ()> { panic!("must not compute") }),
                   Err(ComputeError::Node(NodeAccessError::NotDataNode)));
        let (value, origin) = witness.get(data).unwrap().unwrap();
        assert_eq!(origin, Origin::Hint);
        let proof = PublicProof { claim: zkie_graph::Claim { point: 2, value: *value }, output: 10 };
        let mut registry = VerifierRegistry::default();
        registry.register(1_u8, Box::new(PublicRelation)).unwrap();
        let correct = PublicStatement { coefficients: [2, 3], expected_output: 10 };
        let different_public_data = PublicStatement { coefficients: [3, 3], expected_output: 10 };
        assert_eq!(registry.verify(&1, &correct, &proof), Ok(()));
        assert_eq!(registry.verify(&1, &different_public_data, &proof), Err(DispatchError::Rejected("terminal")));
    }


    #[test]
    fn complete_claim_coverage_is_not_terminal_authentication() {
        use zkie_graph::{AllActiveClaims, Claim, Direction, Edge, EdgeKind, Graph, NodeKind, Port};
        let mut graph = Graph::default();
        let data = graph.add_node(NodeKind::Data); let op = graph.add_node(NodeKind::Op);
        let from = graph.add_port(Port { node: data, kind: EdgeKind::Claim, direction: Direction::Output }).unwrap();
        let to = graph.add_port(Port { node: op, kind: EdgeKind::Claim, direction: Direction::Input }).unwrap();
        let edge = Edge { from, to, kind: EdgeKind::Claim }; graph.add_edge(edge).unwrap();
        let mut claims = AllActiveClaims::new(&graph).unwrap();
        claims.insert(edge, Claim { point: 2, value: 7 }).unwrap();
        let claim = claims.complete().unwrap().remove(&edge).unwrap();
        // Coverage alone accepts this claim; a separately reviewed verifier
        // still has to check both its relation and trusted public terminal.
        let proof = PublicProof { claim, output: 9 };
        let statement = PublicStatement { coefficients: [2, 3], expected_output: 9 };
        let mut registry = VerifierRegistry::default();
        registry.register(1_u8, Box::new(PublicRelation)).unwrap();
        assert_eq!(registry.verify(&1, &statement, &proof), Err(DispatchError::Rejected("terminal")));
    }

}
