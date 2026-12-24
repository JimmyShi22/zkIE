use std::cell::Cell;
use zkie_engine::scheduler::{serial, Scheduler, Sequential};
use zkie_graph::plan::execution::{DispatchError, ExecutableNode, Phase, Program};
use zkie_graph::{Graph, NodeKind};

struct Node;
impl ExecutableNode<Vec<Phase>> for Node {
    type Error = ();
    fn kind(&self) -> NodeKind {
        NodeKind::Data
    }
    fn compute(&self, c: &mut Vec<Phase>) -> Result<(), ()> {
        c.push(Phase::Compute);
        Ok(())
    }
    fn prove(&self, c: &mut Vec<Phase>) -> Result<(), ()> {
        c.push(Phase::Prove);
        Ok(())
    }
    fn verify(&self, c: &mut Vec<Phase>) -> Result<(), ()> {
        c.push(Phase::Verify);
        Ok(())
    }
}
struct CountingScheduler(Cell<usize>);
impl Scheduler<DispatchError<()>> for CountingScheduler {
    fn execute(
        &self,
        g: &Graph,
        o: &[zkie_graph::NodeId],
        n: &mut dyn FnMut(zkie_graph::NodeId, NodeKind) -> Result<(), DispatchError<()>>,
    ) -> Result<(), serial::Error<DispatchError<()>>> {
        self.0.set(self.0.get() + 1);
        Sequential.execute(g, o, n)
    }
}
fn drive<S: Scheduler<DispatchError<()>>>(
    strategy: &S,
    p: &Program<Vec<Phase>, ()>,
    context: &mut Vec<Phase>,
) {
    for phase in [Phase::Compute, Phase::Prove, Phase::Verify] {
        zkie_engine::scheduler::execute(strategy, p, phase, context, None).unwrap();
    }
}
#[test]
fn external_strategy_drives_the_same_generic_program() {
    let mut graph = Graph::default();
    let id = graph.add_node(NodeKind::Data);
    let program = Program::new(graph, vec![id], vec![(id, Box::new(Node))]).unwrap();
    let scheduler = CountingScheduler(Cell::new(0));
    let mut phases = Vec::new();
    drive(&scheduler, &program, &mut phases);
    assert_eq!(scheduler.0.get(), 3);
    assert_eq!(phases, [Phase::Compute, Phase::Prove, Phase::Verify]);
}

#[test]
fn observed_dispatch_reports_each_node_without_changing_execution() {
    let mut graph = Graph::default();
    let id = graph.add_node(NodeKind::Data);
    let program = Program::new(graph, vec![id], vec![(id, Box::new(Node))]).unwrap();
    let mut phases = Vec::new();
    let mut events = Vec::new();
    serial::execute_program_observed(&program, Phase::Compute, &mut phases, |event| {
        events.push(event)
    })
    .unwrap();
    assert_eq!(phases, [Phase::Compute]);
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].phase, "inference");
    assert_eq!(events[0].node, id.0 as u64);
}

struct FailingNode;
impl ExecutableNode<()> for FailingNode {
    type Error = &'static str;
    fn kind(&self) -> NodeKind {
        NodeKind::Data
    }
    fn compute(&self, _: &mut ()) -> Result<(), Self::Error> {
        Ok(())
    }
    fn prove(&self, _: &mut ()) -> Result<(), Self::Error> {
        Err("node failure")
    }
    fn verify(&self, _: &mut ()) -> Result<(), Self::Error> {
        Err("node failure")
    }
}
#[test]
fn observed_dispatch_reports_and_propagates_node_failure() {
    let mut graph = Graph::default();
    let id = graph.add_node(NodeKind::Data);
    let program = Program::new(graph, vec![id], vec![(id, Box::new(FailingNode))]).unwrap();
    let mut events = Vec::new();
    let result = serial::execute_program_observed(&program, Phase::Prove, &mut (), |event| {
        events.push(event)
    });
    assert!(result.is_err());
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].phase, "prove");
    assert_eq!(events[0].node, id.0 as u64);
}

#[test]
fn custom_strategy_also_drives_observed_execution() {
    let mut graph = Graph::default();
    let id = graph.add_node(NodeKind::Data);
    let program = Program::new(graph, vec![id], vec![(id, Box::new(Node))]).unwrap();
    let scheduler = CountingScheduler(Cell::new(0));
    let mut phases = Vec::new();
    let mut events = Vec::new();
    zkie_engine::scheduler::execute(
        &scheduler,
        &program,
        Phase::Compute,
        &mut phases,
        Some(&mut |e| events.push(e)),
    )
    .unwrap();
    assert_eq!(scheduler.0.get(), 1);
    assert_eq!(events.len(), 1);
    assert_eq!(phases, [Phase::Compute]);
}
