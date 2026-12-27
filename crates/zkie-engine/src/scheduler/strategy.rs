//! Replaceable graph traversal. Schedulers must respect validated dependencies.
use crate::{
    metrics::timing::{self, NodeTiming},
    scheduler::serial,
};
use zkie_graph::plan::execution::{DispatchError, Phase, Program};
use zkie_graph::{Graph, NodeId, NodeKind};
/// Model-independent scheduling strategy. Implementations validate the graph
/// order and visit each node once, stopping and propagating the first failure.
pub trait Scheduler<E> {
    fn execute(
        &self,
        graph: &Graph,
        order: &[NodeId],
        node: &mut dyn FnMut(NodeId, NodeKind) -> Result<(), E>,
    ) -> Result<(), serial::Error<E>>;
}
#[derive(Default, Clone, Copy)]
pub struct Sequential;
impl<E> Scheduler<E> for Sequential {
    fn execute(
        &self,
        graph: &Graph,
        order: &[NodeId],
        node: &mut dyn FnMut(NodeId, NodeKind) -> Result<(), E>,
    ) -> Result<(), serial::Error<E>> {
        serial::execute(graph, order, node)
    }
}
/// Route both normal and observed execution through the caller's strategy.
pub fn execute<C, E>(
    strategy: &dyn Scheduler<DispatchError<E>>,
    program: &Program<C, E>,
    phase: Phase,
    context: &mut C,
    mut observer: Option<&mut dyn FnMut(NodeTiming)>,
) -> Result<(), serial::Error<DispatchError<E>>> {
    let label = match phase {
        Phase::Compute => "inference",
        Phase::Prove => "prove",
        Phase::Verify => "verify",
    };
    strategy.execute(
        program.graph(),
        program.order(),
        &mut |id, _| match observer.as_mut() {
            Some(sink) => {
                let (result, event) = timing::measure_node(label, id.0 as u64, || {
                    program.run_node(id, phase, context)
                });
                sink(event);
                result
            }
            None => program.run_node(id, phase, context),
        },
    )
}
