//! Sequential graph dispatch. Structural order checking does not authenticate
//! operations or claims; callers must use reviewed node implementations.
use zkie_graph::{Graph,NodeId,NodeKind,OrderError};
#[derive(Debug,PartialEq,Eq)]
pub enum Error<E>{Order(OrderError),Node{node:NodeId,source:E}}
/// Visit every node exactly once in a dependency-respecting caller-owned order.
pub fn execute<E>(graph:&Graph,order:&[NodeId],mut node:impl FnMut(NodeId,NodeKind)->Result<(),E>)->Result<(),Error<E>> {
    graph.validate_verifier_order(order).map_err(Error::Order)?;
    for &id in order {node(id,graph.node_kind(id).expect("validated node")).map_err(|source|Error::Node{node:id,source})?;}
    Ok(())
}
#[cfg(test)] mod tests {
 use super::*;
 #[test] fn rejects_missing_order_and_propagates_failure(){
  let mut g=Graph::default();let a=g.add_node(NodeKind::Data);let b=g.add_node(NodeKind::Op);
  let mut seen=Vec::new();assert!(execute(&g,&[a],|n,_|{seen.push(n);Ok::<(),()>(())}).is_err());assert!(seen.is_empty());
  assert_eq!(execute(&g,&[a,b],|n,_|if n==b {Err("bad")}else{Ok(())}),Err(Error::Node{node:b,source:"bad"}));
 }
}
