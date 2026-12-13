//! Per-execution witness preparation. A Hint is untrusted input to proving;
//! preserving it does not establish any computation or binding relation.
use std::collections::{hash_map::Entry, HashMap};
use std::hash::Hash;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Origin { Hint, Computed }

struct Value<V> { value: V, origin: Origin }

/// Owned by one inference/prove execution; no cross-execution cache is implied.
pub struct WitnessStore<K, V> { values: HashMap<K, Value<V>> }

impl<K, V> Default for WitnessStore<K, V> {
    fn default() -> Self { Self { values: HashMap::new() } }
}

impl<K: Eq + Hash, V> WitnessStore<K, V> {
    /// Insert native inference boundary data once. Never replace any existing
    /// value: duplicates or hints arriving after computation require explicit
    /// handling by the caller, not an implicit change of witness.
    pub fn insert_hint(&mut self, key: K, value: V) -> Result<(), V> {
        match self.values.entry(key) {
            Entry::Vacant(entry) => { entry.insert(Value { value, origin: Origin::Hint }); Ok(()) }
            Entry::Occupied(_) => Err(value),
        }
    }

    /// Compute only absent data. If computation fails no entry is installed.
    pub fn get_or_try_compute<E>(
        &mut self, key: K, compute: impl FnOnce() -> Result<V, E>,
    ) -> Result<(&V, Origin), E> {
        let value = match self.values.entry(key) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(Value { value: compute()?, origin: Origin::Computed }),
        };
        Ok((&value.value, value.origin))
    }

    pub fn get(&self, key: &K) -> Option<(&V, Origin)> {
        self.values.get(key).map(|value| (&value.value, value.origin))
    }
}

/// A witness store tied to one structurally valid graph and one execution.
/// Structural validity and node membership are not proof verification.
pub struct GraphWitness<'g, V> {
    graph: &'g zkie_graph::Graph,
    store: WitnessStore<zkie_graph::NodeId, V>,
}

#[derive(Debug, Eq, PartialEq)]
pub enum NodeAccessError { UnknownNode, NotDataNode }

#[derive(Debug, Eq, PartialEq)]
pub enum InsertError<V> { Node(NodeAccessError, V), Duplicate(V) }

#[derive(Debug, Eq, PartialEq)]
pub enum ComputeError<E> { Node(NodeAccessError), Compute(E) }

impl<'g, V> GraphWitness<'g, V> {
    pub fn new(graph: &'g zkie_graph::Graph) -> Result<Self, zkie_graph::GraphError> {
        graph.validate()?;
        Ok(Self { graph, store: WitnessStore::default() })
    }

    fn check_data_node(&self, id: zkie_graph::NodeId) -> Result<(), NodeAccessError> {
        match self.graph.node_kind(id) {
            None => Err(NodeAccessError::UnknownNode),
            Some(zkie_graph::NodeKind::Op) => Err(NodeAccessError::NotDataNode),
            Some(zkie_graph::NodeKind::Data) => Ok(()),
        }
    }

    pub fn insert_hint(&mut self, id: zkie_graph::NodeId, value: V) -> Result<(), InsertError<V>> {
        if let Err(error) = self.check_data_node(id) { return Err(InsertError::Node(error, value)); }
        self.store.insert_hint(id, value).map_err(InsertError::Duplicate)
    }

    pub fn get_or_try_compute<E>(
        &mut self, id: zkie_graph::NodeId, compute: impl FnOnce() -> Result<V, E>,
    ) -> Result<(&V, Origin), ComputeError<E>> {
        self.check_data_node(id).map_err(ComputeError::Node)?;
        self.store.get_or_try_compute(id, compute).map_err(ComputeError::Compute)
    }

    pub fn get(&self, id: zkie_graph::NodeId) -> Result<Option<(&V, Origin)>, NodeAccessError> {
        self.check_data_node(id)?;
        Ok(self.store.get(&id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn hint_is_reused_and_duplicate_never_overwrites() {
        let mut store = WitnessStore::default();
        store.insert_hint(1, 41).unwrap();
        assert_eq!(store.insert_hint(1, 99), Err(99));
        let calls = Cell::new(0);
        let result = store.get_or_try_compute(1, || -> Result<i32, ()> {
            calls.set(calls.get() + 1); Ok(42)
        }).unwrap();
        assert_eq!(result, (&41, Origin::Hint));
        assert_eq!(calls.get(), 0);
    }

    #[test]
    fn missing_values_compute_once_and_failure_leaves_no_entry() {
        let mut store = WitnessStore::default();
        let calls = Cell::new(0);
        assert_eq!(store.get_or_try_compute(2, || -> Result<i32, &str> { Err("missing input") }), Err("missing input"));
        assert_eq!(store.get(&2), None);
        assert_eq!(store.get_or_try_compute(2, || -> Result<i32, &str> {
            calls.set(calls.get() + 1); Ok(7)
        }), Ok((&7, Origin::Computed)));
        assert_eq!(store.get_or_try_compute(2, || -> Result<i32, &str> {
            calls.set(calls.get() + 1); Ok(9)
        }), Ok((&7, Origin::Computed)));
        assert_eq!(store.insert_hint(2, 8), Err(8));
        assert_eq!(store.get(&2), Some((&7, Origin::Computed)));
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn executions_do_not_share_witness_values() {
        let mut first = WitnessStore::default();
        let mut second = WitnessStore::default();
        first.insert_hint(0, 123).unwrap();
        assert_eq!(second.get(&0), None);
        assert_eq!(second.get_or_try_compute(0, || -> Result<i32, ()> { Ok(456) }), Ok((&456, Origin::Computed)));
        assert_eq!(first.get(&0), Some((&123, Origin::Hint)));
    }

    #[test]
    fn graph_witness_rejects_invalid_graph_and_node_ids() {
        use zkie_graph::{Direction, Edge, EdgeKind, Graph, GraphError, NodeId, NodeKind, Port};
        let mut graph = Graph::default();
        let data = graph.add_node(NodeKind::Data); let op = graph.add_node(NodeKind::Op);
        let a = graph.add_port(Port { node: data, kind: EdgeKind::Claim, direction: Direction::Output }).unwrap();
        let b = graph.add_port(Port { node: op, kind: EdgeKind::Claim, direction: Direction::Input }).unwrap();
        let c = graph.add_port(Port { node: op, kind: EdgeKind::Claim, direction: Direction::Output }).unwrap();
        let d = graph.add_port(Port { node: data, kind: EdgeKind::Claim, direction: Direction::Input }).unwrap();
        graph.add_edge(Edge { from: a, to: b, kind: EdgeKind::Claim }).unwrap();
        graph.add_edge(Edge { from: c, to: d, kind: EdgeKind::Claim }).unwrap();
        assert!(matches!(GraphWitness::<i32>::new(&graph), Err(GraphError::Cycle)));
        let mut graph = Graph::default();
        let op = graph.add_node(NodeKind::Op);
        let mut witness = GraphWitness::new(&graph).unwrap();
        assert_eq!(witness.insert_hint(op, 7), Err(InsertError::Node(NodeAccessError::NotDataNode, 7)));
        assert_eq!(witness.insert_hint(NodeId(9), 7), Err(InsertError::Node(NodeAccessError::UnknownNode, 7)));
    }

}
