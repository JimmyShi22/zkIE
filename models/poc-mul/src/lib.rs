//! Experimental field multiplication Model with a fixed public-output graph.
//! Input and weight commitments must be trusted independently by the verifier.
//! Not a floating-point model, token proof, or production security claim.
use zkie_graph::{Graph, NodeId, NodeKind};
use zkie_core::pcs::whir::{Backend, Commitment, Parameters, Scalar};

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
fn proof_plan(add:bool)->Result<zkie_graph::arithmetic_program::Plan,&'static str>{
    use zkie_graph::arithmetic_program::{NodeSpec as N,Plan,Wire};
    use zkie_graph::executable::Slot;
    let (w,a,b,mid)=(Slot(0),Slot(1),Slot(2),Slot(3));
    if add {
        Plan::new(vec![N::Mul{weight:w,input:mid,weight_root:0,weight_left:false},N::Terminal{slot:w,root:0},
            N::Virtual{slot:mid},N::Add{output:mid,left:a,right:b},N::Terminal{slot:a,root:1},N::Terminal{slot:b,root:2}],
            vec![Wire{from:0,to:1,slot:w},Wire{from:0,to:2,slot:mid},Wire{from:2,to:3,slot:mid},
            Wire{from:3,to:4,slot:a},Wire{from:3,to:5,slot:b}],vec![w,a,b],Some(b"zkie-add-mul-model-v1"))
    } else {
        Plan::new(vec![N::Mul{weight:w,input:a,weight_root:0,weight_left:true},N::Terminal{slot:w,root:0},N::Terminal{slot:a,root:1}],
            vec![Wire{from:0,to:1,slot:w},Wire{from:0,to:2,slot:a}],vec![w,a],None)
    }
}
fn execute_compute(add:bool,weights:&[Scalar],inputs:&[&[Scalar]])->Result<(Vec<Scalar>,Option<Vec<Scalar>>),&'static str>{
    use zkie_graph::arithmetic_program::{ComputePlan,ComputeSpec as N,Wire};
    use zkie_graph::executable::{Phase,Slot};
    let (w,a,b,mid,out)=(Slot(0),Slot(1),Slot(2),Slot(3),Slot(4));
    let (plan,bindings,intermediate)=if add {
        if inputs.len()!=2{return Err("input");}
        (ComputePlan::new(vec![N::Data{slot:w},N::Data{slot:a},N::Data{slot:b},N::Add{left:a,right:b,output:mid},
            N::Data{slot:mid},N::Mul{left:mid,right:w,output:out},N::Data{slot:out}],
            vec![Wire{from:1,to:3,slot:a},Wire{from:2,to:3,slot:b},Wire{from:3,to:4,slot:mid},
            Wire{from:4,to:5,slot:mid},Wire{from:0,to:5,slot:w},Wire{from:5,to:6,slot:out}])?,
            vec![(w,weights),(a,inputs[0]),(b,inputs[1])],Some(mid))
    } else {
        if inputs.len()!=1{return Err("input");}
        (ComputePlan::new(vec![N::Data{slot:w},N::Data{slot:a},N::Mul{left:a,right:w,output:out},N::Data{slot:out}],
            vec![Wire{from:0,to:2,slot:w},Wire{from:1,to:2,slot:a},Wire{from:2,to:3,slot:out}])?,
            vec![(w,weights),(a,inputs[0])],None)
    };
    zkie_graph::arithmetic_program::compute(&plan,&bindings,out,intermediate,|p,s|
        zkie_engine::serial::execute_program(p,Phase::Compute,s).map_err(|_|"compute traversal"))
}

// This field-valued test model exercises the common Model API; it does not
// establish a float-to-field conversion or a general commitment publication.
pub struct MulModel {
    backend: Backend,
    weights: Option<Vec<Scalar>>,
    graph: Graph,
    input_node: NodeId,
    proof_plan: zkie_graph::arithmetic_program::Plan,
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
pub type ModelProof = zkie_graph::arithmetic_program::Proof;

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
        Ok(Self { backend, weights, graph, input_node, proof_plan:proof_plan(false)?, field_native_calls:std::cell::Cell::new(0) })
    }
    fn native(&self, input: &[Scalar]) -> Result<zkie_engine::execution::NativeExecution<Vec<Scalar>, Vec<Scalar>>, &'static str> {
        self.field_native_calls.set(self.field_native_calls.get()+1);
        let weights = self.weights.as_ref().ok_or("no prover weights")?;
        if input.len() != weights.len() { return Err("input shape"); }
        Ok(zkie_engine::execution::NativeExecution {
            output: execute_compute(false,weights,&[input])?.0,
            hints: vec![(self.input_node,input.to_vec())],
        })
    }
    /// Consume the captured native boundary; no field forward pass is run.
    pub(crate) fn prove_from_boundary(&self,input:&[Scalar],output:&[Scalar],commitments:&ModelCommitments)->Result<ModelProof,&'static str>{
        let weights=self.weights.as_ref().ok_or("no prover weights")?;
        let data=commitments.weight_data.as_ref().ok_or("no prover commitment data")?;
        zkie_graph::arithmetic_program::prove(&self.backend,&self.proof_plan,weights,&commitments.weight_root,data,&[input],input,output,|p,s|zkie_engine::serial::execute_program(p,zkie_graph::executable::Phase::Prove,s).map_err(|_|"proof traversal"))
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
                zkie_graph::arithmetic_program::prove(&self.backend,&self.proof_plan,weights,&commitments.weight_root,weight_data,&[input],input,output,|p,s|zkie_engine::serial::execute_program(p,zkie_graph::executable::Phase::Prove,s).map_err(|_|"proof traversal"))
            },observer).map_err(|_|"prove")
    }
    fn verify(&self, statement:&Self::Statement, commitments:&Self::Commitments, proof:&Self::Proof)->Result<(),Self::Error> {
        zkie_graph::arithmetic_program::verify(&self.backend,&self.proof_plan,&commitments.weight_root,&[&statement.input_root],&statement.output,proof,|p,s|zkie_engine::serial::execute_program(p,zkie_graph::executable::Phase::Verify,s).map_err(|_|"verify traversal"))
    }
}

/// Fixed `(a+b)*weight` field POC, using the same Model interface.
pub mod add_mul {
    use super::{ModelCommitments, execute_compute, proof_plan};
    use zkie_engine::{execution::{Event, NativeExecution, prove_from_native_execution_observed}, Model};
    use zkie_graph::{Graph, NodeId, NodeKind};
    use zkie_core::pcs::whir::{Backend, Commitment, Parameters, Scalar};

    pub struct AddMulModel {
        backend: Backend,
        weights: Option<Vec<Scalar>>,
        graph: Graph,
        nodes: [NodeId; 3],
            proof_plan: zkie_graph::arithmetic_program::Plan,
    }
    /// Verifier-owned, externally authenticated input roots and public output.
    pub struct Statement { pub input_roots: [Commitment; 2], pub output: Vec<Scalar> }
    pub type Proof = zkie_graph::arithmetic_program::Proof;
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
            Ok(Self{backend,weights,graph,nodes,proof_plan:proof_plan(true)?})
        }
        fn native(&self, input: &[Vec<Scalar>;2]) -> Result<NativeExecution<Vec<Scalar>,Vec<Scalar>>, &'static str> {
            let weights=self.weights.as_ref().ok_or("no prover weights")?;
            if input.iter().any(|x|x.len()!=weights.len()) {return Err("input shape");}
            let (output,sum)=execute_compute(true,weights,&[&input[0],&input[1]])?;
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
                zkie_graph::arithmetic_program::prove(&self.backend,&self.proof_plan,weights,&committed.weight_root,weight_data,&[a,b],sum,output,|p,s|zkie_engine::serial::execute_program(p,zkie_graph::executable::Phase::Prove,s).map_err(|_|"proof traversal"))
            },observer).map_err(|_|"prove")
        }
        fn verify(&self,statement:&Statement,committed:&ModelCommitments,proof:&Proof)->Result<(),Self::Error>{
            zkie_graph::arithmetic_program::verify(&self.backend,&self.proof_plan,&committed.weight_root,&[&statement.input_roots[0],&statement.input_roots[1]],&statement.output,proof,|p,s|zkie_engine::serial::execute_program(p,zkie_graph::executable::Phase::Verify,s).map_err(|_|"verify traversal"))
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
