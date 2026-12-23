//! Fixed model graph and static numeric contracts. This records the reviewed
//! topology. Compute, Prove and Verify dispatch through the generic Engine;
//! research components still close PCS openings internally.
use zkie_graph::{Graph,NodeId,NodeKind,Port,Edge,EdgeKind,Direction};
use zkie_graph::numeric_contract::{CompiledSpec,NumericPort,ErrorBudget,Conversion,Rounding,ProofDagId};

#[derive(Clone,Copy)]
struct Encoding {min:i64,max:i64,bits:u8,fraction:u8}
fn link(g:&mut Graph,ports:&mut Vec<NumericPort>,from:NodeId,to:NodeId,e:Encoding)->Result<(),&'static str>{
 let a=g.add_port(Port{node:from,kind:EdgeKind::Claim,direction:Direction::Output}).map_err(|_|"port")?;
 let b=g.add_port(Port{node:to,kind:EdgeKind::Claim,direction:Direction::Input}).map_err(|_|"port")?;
 g.add_edge(Edge{from:a,to:b,kind:EdgeKind::Claim}).map_err(|_|"edge")?;
 for (node,port) in [(from,a),(to,b)] {
  ports.push(NumericPort{node:node.0 as u64,port:port.0 as u64,min:e.min,max:e.max,total_bits:e.bits,
   fraction_bits:e.fraction,zero_point:0,rounding:Rounding::Exact,conversion:Conversion::Identity,
   budget:ErrorBudget{reference:"approved integer execution".into(),metric:"exact".into(),
    aggregation:"item".into(),domain:"declared model inputs".into(),numerator:0,denominator:1,worst_case:true},
   evidence:"static bound or separately authenticated relation".into()});
 }
 Ok(())
}
fn build(identity:&[u8],proof:bool)->Result<(Graph,Vec<NodeId>,ProofDagId),&'static str>{
 if identity.len()!=32{return Err("static identity");}
 let mut g=Graph::default();let mut ports=Vec::new();
 let q=g.add_node(NodeKind::Data);let k=g.add_node(NodeKind::Data);let mask=g.add_node(NodeKind::Data);
 let table=g.add_node(NodeKind::Data);let v=g.add_node(NodeKind::Data);
 let score=g.add_node(NodeKind::Op);let x=g.add_node(NodeKind::Data);let mx=g.add_node(NodeKind::Data);
 let masking=g.add_node(NodeKind::Op);let xm=g.add_node(NodeKind::Data);
 let c=g.add_node(NodeKind::Data);let z=g.add_node(NodeKind::Data);let t=g.add_node(NodeKind::Data);
 let softmax=g.add_node(NodeKind::Op);let y=g.add_node(NodeKind::Data);
 let dot=g.add_node(NodeKind::Op);let output=g.add_node(NodeKind::Data);
 let qspec=Encoding{min:-8,max:8,bits:5,fraction:0};
 let kspec=Encoding{min:-(1i64<<35)+1,max:(1i64<<35)-1,bits:36,fraction:27};
 let xspec=Encoding{min:-(1i64<<38)+1,max:(1i64<<38)-1,bits:40,fraction:27};
 let masksp=Encoding{min:0,max:1,bits:2,fraction:0};
 let xmsp=Encoding{min:-(1i64<<40),max:(1i64<<38)-1,bits:42,fraction:27};
 let csp=Encoding{min:-(1i64<<38)+1,max:(1i64<<38)-1,bits:40,fraction:27};
 let zsp=Encoding{min:-((1i64<<40)+(1i64<<38)),max:0,bits:42,fraction:27};
 let psp=Encoding{min:0,max:1i64<<22,bits:24,fraction:22};
 let vsp=Encoding{min:-(1i64<<15)+1,max:(1i64<<15)-1,bits:16,fraction:12};
 let osp=Encoding{min:-(1i64<<45),max:1i64<<45,bits:47,fraction:34};
 for (a,b,e) in [
  (q,score,qspec),(k,score,kspec),(score,x,xspec),(x,masking,xspec),(mask,masking,masksp),
  (masking,xm,xmsp),(xm,softmax,xmsp),(c,softmax,csp),(z,softmax,zsp),
  (t,softmax,psp),(table,softmax,psp),(softmax,y,psp),(y,dot,psp),(v,dot,vsp),(dot,output,osp)
 ] {link(&mut g,&mut ports,a,b,e)?;}
 let transcript=g.add_node(NodeKind::Data);
 let source=g.add_port(Port{node:transcript,kind:EdgeKind::Transcript,direction:Direction::Output}).map_err(|_|"transcript source")?;
 for node in [score,masking,softmax,dot] {
  let input=g.add_port(Port{node,kind:EdgeKind::Transcript,direction:Direction::Input}).map_err(|_|"transcript input")?;
  g.add_port(Port{node,kind:EdgeKind::Transcript,direction:Direction::Output}).map_err(|_|"transcript output")?;
  g.add_edge(Edge{from:source,to:input,kind:EdgeKind::Transcript}).map_err(|_|"transcript edge")?;
 }
 g.validate().map_err(|_|"graph")?;
 let order=vec![transcript,q,k,mask,table,v,score,x,mx,masking,xm,c,z,t,softmax,y,dot,output];
 let compute_topology=g.canonical_topology();
 let order=if proof {
  let (oriented,map,order)=g.committed_claim_orientation().map_err(|_|"claim orientation")?;
  for p in &mut ports {p.port=map.get(&zkie_graph::PortId(p.port as usize)).ok_or("port mapping")?.0 as u64;}
  g=oriented;order
 } else {order};

 let spec=CompiledSpec{approved_graph:g.canonical_topology(),model:b"attention-1d-causal-row-v3".to_vec(),
  relation_versions:b"score-product;mask-product-affine;max;rescale-rne;exp4-22-tail;norm22;dot-output-commit-v2;claim-audit-v1;router-v1".to_vec(),
  static_commitments:identity.to_vec(),
  rules:{let mut rules=b"goldilocks;256;causal-prefix;S=-2^40;q=-8..8;X27;I4;T22;Y22;V12;RNE".to_vec();rules.extend((compute_topology.len() as u64).to_le_bytes());rules.extend(&compute_topology);rules},ports};
 g.validate_numeric_ports(&spec).map_err(|_|"numeric contracts")?;
 let id=spec.id().map_err(|_|"proof dag id")?;

 g.validate_verifier_order(&order).map_err(|_|"order")?;
 Ok((g,order,id))
}

#[cfg(test)]
mod tests {
 use super::*;
 #[test]
 fn approved_graph_id_binds_static_identity(){
  let (_,_,a)=compile(&[1;32]).unwrap();let (_,_,b)=compile(&[2;32]).unwrap();
  assert_ne!(a,b);assert!(compile(&[]).is_err());
  let (g,_,proof_id)=compile(&[1;32]).unwrap();let (_,_,compute_id)=compile_compute(&[1;32]).unwrap();
  assert_ne!(proof_id,compute_id);
  for e in g.edges().filter(|e|e.kind==EdgeKind::Claim) {
   assert_eq!(g.node_kind(g.port(e.from).unwrap().node),Some(NodeKind::Op));
   assert_eq!(g.node_kind(g.port(e.to).unwrap().node),Some(NodeKind::Data));
  }
 }
}

pub fn compile(identity:&[u8])->Result<(Graph,Vec<NodeId>,ProofDagId),&'static str>{build(identity,true)}
pub fn compile_compute(identity:&[u8])->Result<(Graph,Vec<NodeId>,ProofDagId),&'static str>{build(identity,false)}
