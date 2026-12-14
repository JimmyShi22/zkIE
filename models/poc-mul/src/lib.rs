//! Experimental field multiplication Model with a fixed public-output graph.
//! Input and weight commitments must be trusted independently by the verifier.
//! Not a floating-point model, token proof, or production security claim.
use p3_field::PrimeField64;
use std::collections::HashMap;
use zkie_core::{mul_reduction, Transcript};
use zkie_engine::verifier::AllActivePlan;
use zkie_graph::{Claim, Direction, Edge, EdgeKind, Graph, NodeId, NodeKind, Port};
use zkie_core::pcs::whir::{Backend, Commitment, Context, GoldilocksSumcheckField as F, Opening, Parameters, Scalar};

type C = Claim<Vec<Scalar>, Scalar>;
struct Statement<'a> { roots: [&'a Commitment; 2], output: &'a [Scalar] }
enum NodeProof<'a> { Mul(&'a mul_reduction::Proof<Scalar>), Input(&'a Opening), Output }

fn bind_and_sample(ctx: &mut Context, output: &[Scalar]) -> Vec<Scalar> {
    ctx.append(b"fixed-mul-public-output-v1", &(output.len() as u64).to_le_bytes());
    for value in output { ctx.append(b"output-element", &value.as_canonical_u64().to_le_bytes()); }
    (0..8).map(|_| ctx.challenge(b"output-point")).collect()
}
fn eval(table: &[Scalar], point: &[Scalar]) -> Scalar {
    table.iter().enumerate().fold(Scalar::new(0), |sum, (index, value)| {
        let weight = point.iter().enumerate().fold(Scalar::new(1), |w, (bit, r)| {
            w * if (index >> bit) & 1 == 1 { *r } else { Scalar::new(1) - *r }
        });
        sum + *value * weight
    })
}
fn verify<'a>(backend: &Backend, s: &Statement<'a>, proof: &'a mul_reduction::Proof<Scalar>,
              openings: [&'a Opening; 2], input_claims: [C; 2], output_claim: C) -> bool {
    if s.output.len() != 256 { return false; }
    let mut graph=Graph::default();
    let op=graph.add_node(NodeKind::Op);
    let nodes=[graph.add_node(NodeKind::Data),graph.add_node(NodeKind::Data),graph.add_node(NodeKind::Data)];
    let mut edges=Vec::new();
    for node in nodes {
        let from=graph.add_port(Port{node:op,kind:EdgeKind::Claim,direction:Direction::Output}).unwrap();
        let to=graph.add_port(Port{node,kind:EdgeKind::Claim,direction:Direction::Input}).unwrap();
        let edge=Edge{from,to,kind:EdgeKind::Claim}; graph.add_edge(edge).unwrap(); edges.push(edge);
    }
    let plan=AllActivePlan::new(&graph,vec![op,nodes[0],nodes[1],nodes[2]]).unwrap();
    let mut ctx=backend.context();
    for root in s.roots { if backend.bind_commitment(root,&mut ctx).is_err() {return false;} }
    let output_point=bind_and_sample(&mut ctx,s.output);
    let proofs=vec![(op,NodeProof::Mul(proof)),(nodes[0],NodeProof::Input(openings[0])),
        (nodes[1],NodeProof::Input(openings[1])),(nodes[2],NodeProof::Output)];
    let claims=vec![(edges[0],input_claims[0].clone()),(edges[1],input_claims[1].clone()),(edges[2],output_claim)];
    plan.verify(s,proofs,claims,&mut ctx,
        |node:NodeId, _kind:NodeKind, expected:&Statement<'_>, proof:&NodeProof<'_>, claims:&HashMap<Edge,C>, ctx:&mut Context| -> Result<(),()> {
            let a=claims.get(&edges[0]).ok_or(())?; let b=claims.get(&edges[1]).ok_or(())?; let out=claims.get(&edges[2]).ok_or(())?;
            if node==op {
                let NodeProof::Mul(proof)=proof else {return Err(());};
                if out.point!=output_point || out.value!=eval(expected.output,&output_point) {return Err(());}
                let end=zkie_graph::mul_node::MulNode::verify::<F,_>(&out.point,&out.value,proof,ctx).map_err(|_|())?;
                if a.point!=end.point || b.point!=end.point || end.claim!=end.weight*a.value*b.value {return Err(());}
                Ok(())
            } else if node==nodes[0] || node==nodes[1] {
                let NodeProof::Input(opening)=proof else {return Err(());};
                let i=usize::from(node==nodes[1]); let c=if i==0 {a} else {b};
                zkie_graph::data_node::DataNode::new(if i==0 {zkie_graph::DataKind::Static} else {zkie_graph::DataKind::Dynamic},zkie_graph::data_node::Precision::new(1).ok_or(())?,Some(expected.roots[i].clone())).map_err(|_|())?.verify_committed(backend,c,opening,ctx).map_err(|_|())
            } else if node==nodes[2] {
                if !matches!(proof,NodeProof::Output) || out.point!=output_point || out.value!=eval(expected.output,&out.point) {return Err(());}
                Ok(())
            } else {Err(())}
        }).is_ok()
}


// Fixed computation graphs; structural dispatch is not proof acceptance.
fn compute_graph(add:bool)->(Graph,Vec<NodeId>,Vec<NodeId>){
    let mut g=Graph::default();
    let w=g.add_node(NodeKind::Data);let a=g.add_node(NodeKind::Data);
    let b=if add {Some(g.add_node(NodeKind::Data))} else {None};
    let plus=if add {Some(g.add_node(NodeKind::Op))} else {None};
    let mid=if add {Some(g.add_node(NodeKind::Data))} else {None};
    let mul=g.add_node(NodeKind::Op);let out=g.add_node(NodeKind::Data);
    fn edge(g:&mut Graph,from:NodeId,to:NodeId){
        let a=g.add_port(Port{node:from,kind:EdgeKind::Claim,direction:Direction::Output}).unwrap();
        let b=g.add_port(Port{node:to,kind:EdgeKind::Claim,direction:Direction::Input}).unwrap();
        g.add_edge(Edge{from:a,to:b,kind:EdgeKind::Claim}).unwrap();
    }
    if let (Some(b),Some(plus),Some(mid))=(b,plus,mid) {edge(&mut g,a,plus);edge(&mut g,b,plus);edge(&mut g,plus,mid);edge(&mut g,mid,mul);} else {edge(&mut g,a,mul);}
    edge(&mut g,w,mul);edge(&mut g,mul,out);
    let mut order=vec![w,a];if let (Some(b),Some(plus),Some(mid))=(b,plus,mid){order.extend([b,plus,mid]);}order.extend([mul,out]);
    let ops=if let Some(plus)=plus {vec![plus,mul]} else {vec![mul]};(g,order,ops)
}
fn execute_compute(graph:&Graph,order:&[NodeId],ops:&[NodeId],weights:&[Scalar],inputs:&[&[Scalar]])->Result<(Vec<Scalar>,Option<Vec<Scalar>>),&'static str>{
    let mut intermediate:Option<Vec<Scalar>>=None;let mut output=None;
    zkie_engine::serial::execute(graph,order,|id,kind|->Result<(),&'static str>{
        if kind==NodeKind::Op {
            if ops.len()==2 && id==ops[0] {intermediate=Some(inputs[0].iter().zip(inputs[1]).map(|(a,b)|*a+*b).collect());}
            else if id==*ops.last().ok_or("missing op")? {
                let left=if ops.len()==2 {intermediate.as_deref().ok_or("missing add")?} else {inputs[0]};
                use zkie_graph::op_node::OpNode;
                let mul=zkie_graph::mul_node::ConfiguredMul::new(zkie_graph::data_node::Precision::new(1).ok_or("precision")?);
                output=Some(<zkie_graph::mul_node::ConfiguredMul as OpNode<F,Context>>::compute(&mul,left,weights).map_err(|_|"mul shape")?);
            } else {return Err("unexpected op");}
        }
        Ok(())
    }).map_err(|_|"graph compute")?;
    Ok((output.ok_or("missing output")?,intermediate))
}

// This field-valued test model exercises the common Model API; it does not
// establish a float-to-field conversion or a general commitment publication.
pub struct MulModel {
    backend: Backend,
    weights: Option<Vec<Scalar>>,
    graph: Graph,
    input_node: NodeId,
    compute: (Graph,Vec<NodeId>,Vec<NodeId>),
}
pub struct ModelCommitments { weight_root: Commitment, weight_data: Option<zkie_core::pcs::whir::ProverData> }
impl ModelCommitments {
    /// The root must be obtained and authenticated outside this POC.
    pub fn from_trusted_weight(weight_root: Commitment) -> Self { Self { weight_root, weight_data: None } }
    pub fn weight_root(&self) -> &Commitment { &self.weight_root }
}
/// Both values are selected by the verifier, not accepted from a proof.
pub struct ModelStatement { pub input_root: Commitment, pub output: Vec<Scalar> }
pub struct ModelProof {
    reduction: mul_reduction::Proof<Scalar>,
    openings: [Opening; 2],
    inputs: [C; 2],
    output: C,
}
impl MulModel {
    /// Prover instance. This POC accepts exactly 256 field elements.
    pub fn new_prover(params: Parameters, weights: Vec<Scalar>) -> Result<Self, &'static str> {
        if params.num_variables != 8 || weights.len() != 256 { return Err("shape"); }
        Self::construct(params, Some(weights))
    }
    /// Verifier instance: no weight or input witness is required.
    pub fn new_verifier(params: Parameters) -> Result<Self, &'static str> {
        if params.num_variables != 8 { return Err("shape"); }
        Self::construct(params, None)
    }
    fn construct(params: Parameters, weights: Option<Vec<Scalar>>) -> Result<Self, &'static str> {
        let backend = Backend::new(params).map_err(|_| "backend")?;
        let mut graph = Graph::default();
        let input_node = graph.add_node(NodeKind::Data);
        Ok(Self { backend, weights, graph, input_node, compute:compute_graph(false) })
    }
    fn native(&self, input: &[Scalar]) -> Result<zkie_engine::execution::NativeExecution<Vec<Scalar>, Vec<Scalar>>, &'static str> {
        let weights = self.weights.as_ref().ok_or("no prover weights")?;
        if input.len() != weights.len() { return Err("input shape"); }
        Ok(zkie_engine::execution::NativeExecution {
            output: execute_compute(&self.compute.0,&self.compute.1,&self.compute.2,weights,&[input])?.0,
            hints: vec![(self.input_node,input.to_vec())],
        })
    }
}
impl zkie_engine::Model for MulModel {
    type Input=Vec<Scalar>; type Output=Vec<Scalar>; type Statement=ModelStatement;
    type Commitments=ModelCommitments; type Proof=ModelProof; type Error=&'static str;
    fn commit(&self) -> Result<Self::Commitments,Self::Error> {
        let weights = self.weights.as_ref().ok_or("no prover weights")?;
        let (weight_root,weight_data)=self.backend.commit(weights,&mut self.backend.context()).map_err(|_|"commit")?;
        Ok(ModelCommitments{weight_root,weight_data: Some(weight_data)})
    }
    fn inference(&self,input:&Self::Input)->Result<Self::Output,Self::Error> {Ok(self.native(input)?.output)}
    fn prove_observed(&self,input:&Self::Input, commitments:&Self::Commitments,
        observer:Option<&mut dyn FnMut(zkie_engine::execution::Event)>) -> Result<(Self::Output,Self::Proof),Self::Error> {
        zkie_engine::execution::prove_from_native_execution_observed(&self.graph,input,
            |input| self.native(input),
            |output,witness| -> Result<ModelProof,&'static str> {
                let weights = self.weights.as_ref().ok_or("no prover weights")?;
                let weight_data = commitments.weight_data.as_ref().ok_or("no prover commitment data")?;
                let input=witness.get(self.input_node).map_err(|_|"hint")?.ok_or("missing hint")?.0;
                let mut ctx=self.backend.context();
                self.backend.bind_commitment(&commitments.weight_root,&mut ctx).map_err(|_|"bind")?;
                let (_,data)=self.backend.commit(input,&mut ctx).map_err(|_|"input commit")?;
                let point=bind_and_sample(&mut ctx,output);
                let (value,reduction,end)=zkie_graph::mul_node::MulNode::prove::<F,_>(weights,input,&point,&mut ctx).map_err(|_|"reduce")?;
                if value!=eval(output,&point) {return Err("output");}
                let (oa,va)=self.backend.open(weight_data.clone(),&end.claim.point,&mut ctx).map_err(|_|"open weight")?;
                let (ob,vb)=self.backend.open(data,&end.claim.point,&mut ctx).map_err(|_|"open input")?;
                Ok(ModelProof { reduction, openings:[oa,ob], inputs:[
                    Claim{point:end.claim.point.clone(),value:va},Claim{point:end.claim.point.clone(),value:vb}],
                    output:Claim{point,value} })
            },observer).map_err(|_|"prove")
    }
    fn verify(&self, statement:&Self::Statement, commitments:&Self::Commitments, proof:&Self::Proof)->Result<(),Self::Error> {
        let expected=Statement{roots:[&commitments.weight_root,&statement.input_root],output:&statement.output};
        if verify(&self.backend,&expected,&proof.reduction,[&proof.openings[0],&proof.openings[1]],proof.inputs.clone(),proof.output.clone()) {Ok(())} else {Err("verification")}
    }
}

/// Fixed `(a+b)*weight` field POC, using the same Model interface.
pub mod add_mul {
    use super::{bind_and_sample, eval, F, ModelCommitments, compute_graph, execute_compute};
    use zkie_core::{mul_reduction, Transcript};
    use zkie_engine::{execution::{Event, NativeExecution, prove_from_native_execution_observed}, Model};
    use zkie_graph::{Graph, NodeId, NodeKind};
    use zkie_core::pcs::whir::{Backend, Commitment, Opening, Parameters, Scalar};

    pub struct AddMulModel {
        backend: Backend,
        weights: Option<Vec<Scalar>>,
        graph: Graph,
        nodes: [NodeId; 3],
        compute: (Graph,Vec<NodeId>,Vec<NodeId>),
    }
    /// Verifier-owned, externally authenticated input roots and public output.
    pub struct Statement { pub input_roots: [Commitment; 2], pub output: Vec<Scalar> }
    pub struct Proof {
        reduction: mul_reduction::Proof<Scalar>,
        intermediate: Scalar,
        values: [Scalar; 3], // weight, a, b
        openings: [Opening; 3],
    }
    impl AddMulModel {
        pub fn new_prover(params: Parameters, weights: Vec<Scalar>) -> Result<Self, &'static str> {
            if weights.len()!=256 {return Err("shape");}
            Self::new(params,Some(weights))
        }
        pub fn new_verifier(params: Parameters) -> Result<Self, &'static str> {Self::new(params,None)}
        fn new(params: Parameters, weights: Option<Vec<Scalar>>) -> Result<Self, &'static str> {
            if params.num_variables!=8 {return Err("shape");}
            let backend=Backend::new(params).map_err(|_|"backend")?;
            let mut graph=Graph::default();
            let nodes=[graph.add_node(NodeKind::Data),graph.add_node(NodeKind::Data),graph.add_node(NodeKind::Data)];
            Ok(Self{backend,weights,graph,nodes,compute:compute_graph(true)})
        }
        fn native(&self, input: &[Vec<Scalar>;2]) -> Result<NativeExecution<Vec<Scalar>,Vec<Scalar>>, &'static str> {
            let weights=self.weights.as_ref().ok_or("no prover weights")?;
            if input.iter().any(|x|x.len()!=weights.len()) {return Err("input shape");}
            let (output,sum)=execute_compute(&self.compute.0,&self.compute.1,&self.compute.2,weights,&[&input[0],&input[1]])?;
            let sum=sum.ok_or("missing add hint")?;
            Ok(NativeExecution{output,hints:vec![(self.nodes[0],input[0].clone()),(self.nodes[1],input[1].clone()),(self.nodes[2],sum)]})
        }
    }
    impl Model for AddMulModel {
        type Input=[Vec<Scalar>;2]; type Output=Vec<Scalar>; type Statement=Statement;
        type Commitments=ModelCommitments; type Proof=Proof; type Error=&'static str;
        fn commit(&self)->Result<ModelCommitments,Self::Error> {
            let weights=self.weights.as_ref().ok_or("no prover weights")?;
            let (weight_root,weight_data)=self.backend.commit(weights,&mut self.backend.context()).map_err(|_|"commit")?;
            Ok(ModelCommitments{weight_root,weight_data:Some(weight_data)})
        }
        fn inference(&self,input:&Self::Input)->Result<Self::Output,Self::Error>{Ok(self.native(input)?.output)}
        fn prove_observed(&self,input:&Self::Input,committed:&ModelCommitments,observer:Option<&mut dyn FnMut(Event)>)->Result<(Self::Output,Proof),Self::Error>{
            prove_from_native_execution_observed(&self.graph,input,|input|self.native(input),|output,witness|->Result<Proof,&'static str>{
                let weights=self.weights.as_ref().ok_or("no prover weights")?;
                let weight_data=committed.weight_data.as_ref().ok_or("no prover commitment data")?;
                let a=witness.get(self.nodes[0]).map_err(|_|"hint")?.ok_or("missing a")?.0;
                let b=witness.get(self.nodes[1]).map_err(|_|"hint")?.ok_or("missing b")?.0;
                let sum=witness.get(self.nodes[2]).map_err(|_|"hint")?.ok_or("missing sum")?.0;
                let mut ctx=self.backend.context();
                self.backend.bind_commitment(&committed.weight_root,&mut ctx).map_err(|_|"bind")?;
                let (_,da)=self.backend.commit(a,&mut ctx).map_err(|_|"commit a")?;
                let (_,db)=self.backend.commit(b,&mut ctx).map_err(|_|"commit b")?;
                ctx.append(b"zkie-add-mul-model-v1",b"");
                let point=bind_and_sample(&mut ctx,output);
                let (value,reduction,end)=zkie_graph::mul_node::MulNode::prove::<F,_>(sum,weights,&point,&mut ctx).map_err(|_|"reduce")?;
                if value!=eval(output,&point){return Err("output");}
                let (ow,vw)=self.backend.open(weight_data.clone(),&end.claim.point,&mut ctx).map_err(|_|"open weight")?;
                let (oa,va)=self.backend.open(da,&end.claim.point,&mut ctx).map_err(|_|"open a")?;
                let (ob,vb)=self.backend.open(db,&end.claim.point,&mut ctx).map_err(|_|"open b")?;
                Ok(Proof{reduction,intermediate:end.left,values:[vw,va,vb],openings:[ow,oa,ob]})
            },observer).map_err(|_|"prove")
        }
        fn verify(&self,statement:&Statement,committed:&ModelCommitments,proof:&Proof)->Result<(),Self::Error>{
            if statement.output.len()!=256{return Err("output shape");}
            let roots=[&committed.weight_root,&statement.input_roots[0],&statement.input_roots[1]];
            let mut ctx=self.backend.context();
            for root in roots {self.backend.bind_commitment(root,&mut ctx).map_err(|_|"bind")?;}
            ctx.append(b"zkie-add-mul-model-v1",b"");
            let point=bind_and_sample(&mut ctx,&statement.output);
            let end=zkie_graph::mul_node::MulNode::verify::<F,_>(&point,&eval(&statement.output,&point),&proof.reduction,&mut ctx).map_err(|_|"reduction")?;
            if end.claim!=end.weight*proof.intermediate*proof.values[0] || proof.intermediate!=proof.values[1]+proof.values[2] {return Err("relation");}
            for i in 0..3 {
                let node=zkie_graph::data_node::DataNode::new(if i==0 {zkie_graph::DataKind::Static} else {zkie_graph::DataKind::Dynamic},zkie_graph::data_node::Precision::new(1).ok_or("precision")?,Some(roots[i].clone())).map_err(|_|"node")?;
                node.verify_committed(&self.backend,&zkie_graph::Claim{point:end.point.clone(),value:proof.values[i]},&proof.openings[i],&mut ctx).map_err(|_|"opening")?;
            }
            Ok(())
        }
    }
}

/// Fixed-size, independently verifiable Goldilocks dot-product component.
pub mod dot_product;

/// Transparent, verifier-owned intermediate linear-to-lookup POC.
pub mod public_linear_lookup;

/// Public exactly representable dyadic conversion experiment.
pub mod exact_dyadic_lookup;

// Restricted native-first float Model.
pub mod native_float_model;
