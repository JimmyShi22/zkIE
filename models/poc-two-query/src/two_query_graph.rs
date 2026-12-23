//! Fixed two-row topology and exact integer port budgets.
use zkie_graph::{Graph,NodeId,NodeKind,Port,Edge,EdgeKind,Direction};
use zkie_graph::numeric_contract::{CompiledSpec,NumericPort,ErrorBudget,Conversion,Rounding,ProofDagId};
#[derive(Clone,Copy)] struct E {min:i64,max:i64,bits:u8,frac:u8}
fn edge(g:&mut Graph,ports:&mut Vec<NumericPort>,a:NodeId,b:NodeId,e:E)->Result<(),&'static str>{
 let p=g.add_port(Port{node:a,kind:EdgeKind::Claim,direction:Direction::Output}).map_err(|_|"port")?;
 let q=g.add_port(Port{node:b,kind:EdgeKind::Claim,direction:Direction::Input}).map_err(|_|"port")?;
 g.add_edge(Edge{from:p,to:q,kind:EdgeKind::Claim}).map_err(|_|"edge")?;
 for (node,port) in [(a,p),(b,q)] {
  ports.push(NumericPort{node:node.0 as u64,port:port.0 as u64,min:e.min,max:e.max,total_bits:e.bits,fraction_bits:e.frac,
   zero_point:0,rounding:Rounding::Exact,conversion:Conversion::Identity,
   budget:ErrorBudget{reference:"approved integer execution".into(),metric:"exact".into(),aggregation:"item".into(),
    domain:"two-row model inputs".into(),numerator:0,denominator:1,worst_case:true},
   evidence:"static range or separately authenticated relation".into()});
 }
 Ok(())
}
fn build(identity:&[u8],proof:bool)->Result<(Graph,Vec<NodeId>,ProofDagId),&'static str>{
 if identity.len()!=32{return Err("static identity");}
 let mut g=Graph::default();let mut ports=Vec::new();
 let q=g.add_node(NodeKind::Data);let k=g.add_node(NodeKind::Data);let mask=g.add_node(NodeKind::Data);
 let table=g.add_node(NodeKind::Data);let v=g.add_node(NodeKind::Data);
 let score=g.add_node(NodeKind::Op);let scores=g.add_node(NodeKind::Data);let _mx=g.add_node(NodeKind::Data);
 let masking=g.add_node(NodeKind::Op);let masked=g.add_node(NodeKind::Data);
 let link0=g.add_node(NodeKind::Op);let x0=g.add_node(NodeKind::Data);
 let c0=g.add_node(NodeKind::Data);let z0=g.add_node(NodeKind::Data);let t0=g.add_node(NodeKind::Data);
 let sm0=g.add_node(NodeKind::Op);let y0=g.add_node(NodeKind::Data);let dot0=g.add_node(NodeKind::Op);let out0=g.add_node(NodeKind::Data);
 let link1=g.add_node(NodeKind::Op);let x1=g.add_node(NodeKind::Data);
 let c1=g.add_node(NodeKind::Data);let z1=g.add_node(NodeKind::Data);let t1=g.add_node(NodeKind::Data);
 let sm1=g.add_node(NodeKind::Op);let y1=g.add_node(NodeKind::Data);let dot1=g.add_node(NodeKind::Op);let out1=g.add_node(NodeKind::Data);
 let qsp=E{min:-8,max:8,bits:5,frac:0};
 let ksp=E{min:-(1i64<<35)+1,max:(1i64<<35)-1,bits:36,frac:27};
 let xsp=E{min:-(1i64<<38)+1,max:(1i64<<38)-1,bits:40,frac:27};
 let msp=E{min:0,max:1,bits:2,frac:0};
 let xmsp=E{min:-(1i64<<40),max:(1i64<<38)-1,bits:42,frac:27};
 let csp=E{min:-(1i64<<38)+1,max:(1i64<<38)-1,bits:40,frac:27};
 let zsp=E{min:-((1i64<<40)+(1i64<<38)),max:0,bits:42,frac:27};
 let psp=E{min:0,max:1i64<<22,bits:24,frac:22};
 let vsp=E{min:-(1i64<<15)+1,max:(1i64<<15)-1,bits:16,frac:12};
 let osp=E{min:-(1i64<<45),max:1i64<<45,bits:47,frac:34};
 for (a,b,e) in [
  (q,score,qsp),(k,score,ksp),(score,scores,xsp),(scores,masking,xsp),(mask,masking,msp),(masking,masked,xmsp),
  (masked,link0,xmsp),(link0,x0,xmsp),(x0,sm0,xmsp),(c0,sm0,csp),(z0,sm0,zsp),(t0,sm0,psp),(table,sm0,psp),(sm0,y0,psp),(y0,dot0,psp),(v,dot0,vsp),(dot0,out0,osp),
  (masked,link1,xmsp),(link1,x1,xmsp),(x1,sm1,xmsp),(c1,sm1,csp),(z1,sm1,zsp),(t1,sm1,psp),(table,sm1,psp),(sm1,y1,psp),(y1,dot1,psp),(v,dot1,vsp),(dot1,out1,osp)
 ] {edge(&mut g,&mut ports,a,b,e)?;}
 let transcript=g.add_node(NodeKind::Data);
 let source=g.add_port(Port{node:transcript,kind:EdgeKind::Transcript,direction:Direction::Output}).map_err(|_|"transcript source")?;
 for node in [score,masking,link0,sm0,dot0,link1,sm1,dot1] {
  let input=g.add_port(Port{node,kind:EdgeKind::Transcript,direction:Direction::Input}).map_err(|_|"transcript input")?;
  g.add_port(Port{node,kind:EdgeKind::Transcript,direction:Direction::Output}).map_err(|_|"transcript output")?;
  g.add_edge(Edge{from:source,to:input,kind:EdgeKind::Transcript}).map_err(|_|"transcript edge")?;
 }
 g.validate().map_err(|_|"graph")?;
 let mut order=vec![transcript];order.extend((0..28).map(NodeId));
 let compute_topology=g.canonical_topology();
 let order=if proof {
  let (oriented,map,order)=g.committed_claim_orientation().map_err(|_|"claim orientation")?;
  for p in &mut ports {p.port=map.get(&zkie_graph::PortId(p.port as usize)).ok_or("port mapping")?.0 as u64;}
  g=oriented;order
 } else {order};

 let spec=CompiledSpec{approved_graph:g.canonical_topology(),model:b"attention-1d-two-causal-rows-v1".to_vec(),
  relation_versions:b"score512;mask512;projection512to256;softmax-row;dot-output-commit-v2;claim-audit-v1;router-v1".to_vec(),
  static_commitments:identity.to_vec(),
  rules:{let mut rules=b"goldilocks;2x256;causal-prefix;S=-2^40;q=-8..8;X27;I4;T22;Y22;V12;RNE".to_vec();rules.extend((compute_topology.len() as u64).to_le_bytes());rules.extend(&compute_topology);rules},ports};
 g.validate_numeric_ports(&spec).map_err(|_|"numeric")?;
 let id=spec.id().map_err(|_|"dag")?;

 g.validate_verifier_order(&order).map_err(|_|"order")?;
 Ok((g,order,id))
}

pub fn compile(identity:&[u8])->Result<(Graph,Vec<NodeId>,ProofDagId),&'static str>{build(identity,true)}
pub fn compile_compute(identity:&[u8])->Result<(Graph,Vec<NodeId>,ProofDagId),&'static str>{build(identity,false)}
