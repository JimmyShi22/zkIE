//! Fixed test graph, with verifier-owned public output and input commitments.
//! Not a general graph protocol or a private-output Model proof.
use p3_field::PrimeField64;
use std::collections::HashMap;
use zkie_core::{mul_reduction, OpeningVerifier, Transcript};
use zkie_engine::verifier::AllActivePlan;
use zkie_graph::{Claim, Direction, Edge, EdgeKind, Graph, NodeId, NodeKind, Port};
use zkie_whir::{Backend, Commitment, Context, GoldilocksSumcheckField as F, Opening, Parameters, Scalar};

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
                let end=mul_reduction::verify::<F,_>(&out.point,&out.value,proof,ctx).map_err(|_|())?;
                if a.point!=end.point || b.point!=end.point || end.claim!=end.weight*a.value*b.value {return Err(());}
                Ok(())
            } else if node==nodes[0] || node==nodes[1] {
                let NodeProof::Input(opening)=proof else {return Err(());};
                let i=usize::from(node==nodes[1]); let c=if i==0 {a} else {b};
                backend.verify_opening(expected.roots[i],&c.point,&c.value,opening,ctx).map_err(|_|())
            } else if node==nodes[2] {
                if !matches!(proof,NodeProof::Output) || out.point!=output_point || out.value!=eval(expected.output,&out.point) {return Err(());}
                Ok(())
            } else {Err(())}
        }).is_ok()
}

#[test]
fn fixed_multiplication_graph_verifies_real_openings_and_public_output() {
    let backend=Backend::new(Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10}).unwrap();
    let a:Vec<_>=(0..256).map(|i|Scalar::new((i*3+2) as u64)).collect();
    let b:Vec<_>=(0..256).map(|i|Scalar::new((i*i+7) as u64)).collect();
    let output:Vec<_>=a.iter().zip(&b).map(|(x,y)|*x**y).collect();
    let mut ctx=backend.context(); let (ra,da)=backend.commit(&a,&mut ctx).unwrap(); let (rb,db)=backend.commit(&b,&mut ctx).unwrap();
    let point=bind_and_sample(&mut ctx,&output);
    let (value,proof,end)=mul_reduction::prove::<F,_>(&a,&b,&point,&mut ctx).unwrap();
    assert_eq!(value,eval(&output,&point));
    let (oa,va)=backend.open(da,&end.claim.point,&mut ctx).unwrap(); let (ob,vb)=backend.open(db,&end.claim.point,&mut ctx).unwrap();
    let inputs=[Claim{point:end.claim.point.clone(),value:va},Claim{point:end.claim.point.clone(),value:vb}];
    let out=Claim{point,value}; let statement=Statement{roots:[&ra,&rb],output:&output};
    assert!(verify(&backend,&statement,&proof,[&oa,&ob],inputs.clone(),out.clone()));
    let mut wrong=inputs.clone(); wrong[1].value+=Scalar::new(1);
    assert!(!verify(&backend,&statement,&proof,[&oa,&ob],wrong,out.clone()));
    let mut wrong=out.clone(); wrong.value+=Scalar::new(1);
    assert!(!verify(&backend,&statement,&proof,[&oa,&ob],inputs.clone(),wrong));
    let mut other=output.clone(); other[1]+=Scalar::new(1);
    let wrong_statement=Statement{roots:[&ra,&rb],output:&other};
    assert!(!verify(&backend,&wrong_statement,&proof,[&oa,&ob],inputs.clone(),out.clone()));
    let wrong_roots=Statement{roots:[&rb,&ra],output:&output};
    assert!(!verify(&backend,&wrong_roots,&proof,[&oa,&ob],inputs.clone(),out.clone()));
    let mut wrong_proof=proof.clone(); wrong_proof.rounds[1].values[2]+=Scalar::new(1);
    assert!(!verify(&backend,&statement,&wrong_proof,[&oa,&ob],inputs,out));
}
