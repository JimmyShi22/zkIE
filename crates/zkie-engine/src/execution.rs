//! Scheduling helper for one native inference and its resulting hints.
//! This module does not validate a model's computation or prove soundness.
use crate::witness::{GraphWitness, InsertError};
use zkie_graph::{Graph, GraphError, NodeId};

/// Native output and graph-boundary data from the same inference invocation.
pub struct NativeExecution<O, V> {
    pub output: O,
    pub hints: Vec<(NodeId, V)>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum ExecutionError<I, P, V> {
    Graph(GraphError),
    Inference(I),
    Hint(InsertError<V>),
    Prove(P),
}

/// Structurally validate first, invoke native inference exactly once, then
/// pass its output and hints to the supplied proving implementation. This
/// helper does not authenticate hints or constrain what the prover proves.
pub fn prove_from_native_execution<I, O, V, P, IE, PE>(
    graph: &Graph,
    input: &I,
    inference: impl FnOnce(&I) -> Result<NativeExecution<O, V>, IE>,
    prove: impl FnOnce(&O, &mut GraphWitness<'_, V>) -> Result<P, PE>,
) -> Result<(O, P), ExecutionError<IE, PE, V>> {
    let mut witness = GraphWitness::new(graph).map_err(ExecutionError::Graph)?;
    let native = inference(input).map_err(ExecutionError::Inference)?;
    for (node, value) in native.hints {
        witness.insert_hint(node, value).map_err(ExecutionError::Hint)?;
    }
    let proof = prove(&native.output, &mut witness).map_err(ExecutionError::Prove)?;
    Ok((native.output, proof))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::witness::{NodeAccessError, Origin};
    use std::cell::Cell;
    use zkie_graph::NodeKind;

    #[test]
    fn inference_once_and_hints_feed_prover_without_recompute() {
        let mut graph = Graph::default();
        let boundary = graph.add_node(NodeKind::Data);
        let internal = graph.add_node(NodeKind::Data);
        let calls = Cell::new(0);
        let result = prove_from_native_execution(
            &graph, &3,
            |input| -> Result<_, ()> { calls.set(calls.get()+1); Ok(NativeExecution { output: input+2, hints: vec![(boundary, input*2)] }) },
            |output, witness| -> Result<_, ()> {
                let (hint, origin) = witness.get_or_try_compute(boundary, || -> Result<i32, ()> { panic!("hint must be reused") }).unwrap();
                assert_eq!((*hint, origin), (6, Origin::Hint));
                let (computed, origin) = witness.get_or_try_compute(internal, || -> Result<i32, ()> { Ok(7) }).unwrap();
                assert_eq!((*computed, origin), (7, Origin::Computed));
                Ok(*output + *computed)
            },
        );
        assert_eq!(result, Ok((5, 12)));
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn bad_hint_or_inference_stops_before_prover() {
        let mut graph = Graph::default();
        let data = graph.add_node(NodeKind::Data);
        let op = graph.add_node(NodeKind::Op);
        let prover_calls = Cell::new(0);
        let duplicate = prove_from_native_execution(
            &graph, &(),
            |_| -> Result<_, ()> { Ok(NativeExecution { output: (), hints: vec![(data, 1), (data, 2)] }) },
            |_, _| -> Result<(), ()> { prover_calls.set(prover_calls.get()+1); Ok(()) },
        );
        assert_eq!(duplicate, Err(ExecutionError::Hint(InsertError::Duplicate(2))));
        let invalid = prove_from_native_execution(
            &graph, &(),
            |_| -> Result<_, ()> { Ok(NativeExecution { output: (), hints: vec![(op, 7)] }) },
            |_, _| -> Result<(), ()> { prover_calls.set(prover_calls.get()+1); Ok(()) },
        );
        assert_eq!(invalid, Err(ExecutionError::Hint(InsertError::Node(NodeAccessError::NotDataNode, 7))));
        let failed = prove_from_native_execution(
            &graph, &(),
            |_| -> Result<NativeExecution<(), i32>, _> { Err("inference") },
            |_, _| -> Result<(), ()> { prover_calls.set(prover_calls.get()+1); Ok(()) },
        );
        assert_eq!(failed, Err(ExecutionError::Inference("inference")));
        assert_eq!(prover_calls.get(), 0);
    }

    #[test]
    fn prover_failure_is_not_reported_as_a_proof() {
        let graph = Graph::default();
        let result = prove_from_native_execution(
            &graph, &(),
            |_| -> Result<NativeExecution<(), ()>, ()> { Ok(NativeExecution { output: (), hints: vec![] }) },
            |_, _| -> Result<(), _> { Err("prove") },
        );
        assert_eq!(result, Err(ExecutionError::Prove("prove")));
    }

    // Public deterministic fixture for Model/trace/verification wiring only;
    // the returned vector is not a cryptographic proof or private witness.
    struct PublicModel { graph: Graph, boundary: NodeId, calls: Cell<usize> }
    impl PublicModel {
        fn native(&self, input: &[i64]) -> NativeExecution<Vec<i64>, Vec<i64>> {
            self.calls.set(self.calls.get() + 1);
            NativeExecution { output: input.iter().map(|v| v + 2).collect(), hints: vec![(self.boundary, input.to_vec())] }
        }
    }
    impl crate::Model for PublicModel {
        type Input = Vec<i64>;
        type Statement = (Vec<i64>, Vec<i64>);
        type Output = Vec<i64>;
        type Commitments = ();
        type Proof = Vec<i64>;
        type Error = &'static str;

        fn commit(&self) -> Result<(), Self::Error> { Ok(()) }
        fn inference(&self, input: &Self::Input) -> Result<Self::Output, Self::Error> { Ok(self.native(input).output) }
        fn prove(&self, input: &Self::Input, _: &()) -> Result<(Self::Output, Self::Proof), Self::Error> {
            prove_from_native_execution(&self.graph, input,
                |input| -> Result<_, ()> { Ok(self.native(input)) },
                |_, witness| -> Result<_, ()> {
                    Ok(witness.get(self.boundary).map_err(|_| ())?.ok_or(())?.0.clone())
                },
            ).map_err(|_| "execution")
        }
        fn verify(&self, statement: &Self::Statement, _: &(), proof: &Self::Proof) -> Result<(), Self::Error> {
            if proof != &statement.0 { return Err("input"); }
            let expected: Vec<_> = statement.0.iter().map(|v| v + 2).collect();
            if expected != statement.1 { return Err("output"); }
            Ok(())
        }
    }

    #[test]
    fn model_interface_reuses_one_multi_item_trace_and_verifies_public_statement() {
        use crate::Model;
        let mut graph = Graph::default();
        let boundary = graph.add_node(NodeKind::Data);
        let model = PublicModel { graph, boundary, calls: Cell::new(0) };
        let input = vec![1, 4, 7];
        let commitments = model.commit().unwrap();
        let (output, proof) = model.prove(&input, &commitments).unwrap();
        assert_eq!(model.calls.get(), 1);
        assert_eq!(output, vec![3, 6, 9]);
        assert_eq!(model.verify(&(input.clone(), output.clone()), &commitments, &proof), Ok(()));
        assert_eq!(model.verify(&(vec![1, 4, 8], output.clone()), &commitments, &proof), Err("input"));
        assert_eq!(model.verify(&(input, vec![3, 6, 10]), &commitments, &proof), Err("output"));
        assert_eq!(model.calls.get(), 1);
    }

}
