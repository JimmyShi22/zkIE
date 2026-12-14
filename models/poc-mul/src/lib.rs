//! Experimental field multiplication Model with a fixed public-output graph.
//! Input and weight commitments must be trusted independently by the verifier.
//! Not a floating-point model, token proof, or production security claim.
use zkie_graph::{Direction, Edge, EdgeKind, Graph, NodeId, NodeKind, Port};
use zkie_core::pcs::whir::{Backend, Commitment, Context, GoldilocksSumcheckField as F, Parameters, Scalar};

fn eval(table: &[Scalar], point: &[Scalar]) -> Scalar {
    table.iter().enumerate().fold(Scalar::new(0), |sum, (index, value)| {
        let weight = point.iter().enumerate().fold(Scalar::new(1), |w, (bit, r)| {
            w * if (index >> bit) & 1 == 1 { *r } else { Scalar::new(1) - *r }
        });
        sum + *value * weight
    })
}
// The Model specifies the reviewed proof graph; the engine validates its
// fixed topology and executes the configured operator/data nodes in order.
fn proof_plan(mode:zkie_engine::fixed_mul::Mode)->Result<zkie_engine::fixed_mul::Plan,&'static str>{
    let mut g=Graph::default();let op=g.add_node(NodeKind::Op);
    let count=if mode==zkie_engine::fixed_mul::Mode::Mul {2}else{3};
    let mut nodes=Vec::new();
    for _ in 0..count {
        let node=g.add_node(NodeKind::Data);
        let from=g.add_port(Port{node:op,kind:EdgeKind::Claim,direction:Direction::Output}).map_err(|_|"port")?;
        let to=g.add_port(Port{node,kind:EdgeKind::Claim,direction:Direction::Input}).map_err(|_|"port")?;
        g.add_edge(Edge{from,to,kind:EdgeKind::Claim}).map_err(|_|"edge")?;nodes.push(node);
    }
    let mut order=vec![op];order.extend(nodes.iter().copied());
    zkie_engine::fixed_mul::Plan::new(mode,g,order,op,nodes)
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
    proof_plan: zkie_engine::fixed_mul::Plan,
    field_native_calls: std::cell::Cell<usize>,
}
pub struct ModelCommitments { weight_root: Commitment, weight_data: Option<zkie_core::pcs::whir::ProverData> }
impl ModelCommitments {
    /// The root must be obtained and authenticated outside this POC.
    pub fn from_trusted_weight(weight_root: Commitment) -> Self { Self { weight_root, weight_data: None } }
    pub fn weight_root(&self) -> &Commitment { &self.weight_root }
}
/// Both values are selected by the verifier, not accepted from a proof.
pub struct ModelStatement { pub input_root: Commitment, pub output: Vec<Scalar> }
pub type ModelProof = zkie_engine::fixed_mul::Proof;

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
        Ok(Self { backend, weights, graph, input_node, compute:compute_graph(false),proof_plan:proof_plan(zkie_engine::fixed_mul::Mode::Mul)?, field_native_calls:std::cell::Cell::new(0) })
    }
    fn native(&self, input: &[Scalar]) -> Result<zkie_engine::execution::NativeExecution<Vec<Scalar>, Vec<Scalar>>, &'static str> {
        self.field_native_calls.set(self.field_native_calls.get()+1);
        let weights = self.weights.as_ref().ok_or("no prover weights")?;
        if input.len() != weights.len() { return Err("input shape"); }
        Ok(zkie_engine::execution::NativeExecution {
            output: execute_compute(&self.compute.0,&self.compute.1,&self.compute.2,weights,&[input])?.0,
            hints: vec![(self.input_node,input.to_vec())],
        })
    }
    /// Consume the captured native boundary; no field forward pass is run.
    pub(crate) fn prove_from_boundary(&self,input:&[Scalar],output:&[Scalar],commitments:&ModelCommitments)->Result<ModelProof,&'static str>{
        let weights=self.weights.as_ref().ok_or("no prover weights")?;
        let data=commitments.weight_data.as_ref().ok_or("no prover commitment data")?;
        zkie_engine::fixed_mul::prove(&self.backend,&self.proof_plan,weights,&commitments.weight_root,data,&[input],input,output)
    }
    pub(crate) fn field_native_calls(&self)->usize{self.field_native_calls.get()}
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
                zkie_engine::fixed_mul::prove(&self.backend,&self.proof_plan,weights,&commitments.weight_root,weight_data,&[input],input,output)
            },observer).map_err(|_|"prove")
    }
    fn verify(&self, statement:&Self::Statement, commitments:&Self::Commitments, proof:&Self::Proof)->Result<(),Self::Error> {
        zkie_engine::fixed_mul::verify(&self.backend,&self.proof_plan,&commitments.weight_root,&[&statement.input_root],&statement.output,proof)
    }
}

/// Fixed `(a+b)*weight` field POC, using the same Model interface.
pub mod add_mul {
    use super::{ModelCommitments, compute_graph, execute_compute, proof_plan};
    use zkie_engine::{execution::{Event, NativeExecution, prove_from_native_execution_observed}, Model};
    use zkie_graph::{Graph, NodeId, NodeKind};
    use zkie_core::pcs::whir::{Backend, Commitment, Parameters, Scalar};

    pub struct AddMulModel {
        backend: Backend,
        weights: Option<Vec<Scalar>>,
        graph: Graph,
        nodes: [NodeId; 3],
        compute: (Graph,Vec<NodeId>,Vec<NodeId>),
        proof_plan: zkie_engine::fixed_mul::Plan,
    }
    /// Verifier-owned, externally authenticated input roots and public output.
    pub struct Statement { pub input_roots: [Commitment; 2], pub output: Vec<Scalar> }
    pub type Proof = zkie_engine::fixed_mul::Proof;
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
            Ok(Self{backend,weights,graph,nodes,compute:compute_graph(true),proof_plan:proof_plan(zkie_engine::fixed_mul::Mode::AddMul)?})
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
                zkie_engine::fixed_mul::prove(&self.backend,&self.proof_plan,weights,&committed.weight_root,weight_data,&[a,b],sum,output)
            },observer).map_err(|_|"prove")
        }
        fn verify(&self,statement:&Statement,committed:&ModelCommitments,proof:&Proof)->Result<(),Self::Error>{
            zkie_engine::fixed_mul::verify(&self.backend,&self.proof_plan,&committed.weight_root,&[&statement.input_roots[0],&statement.input_roots[1]],&statement.output,proof)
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
