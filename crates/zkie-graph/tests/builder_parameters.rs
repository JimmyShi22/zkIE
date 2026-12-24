use zkie_core::pcs::whir::{Backend,Parameters,Scalar};
use zkie_graph::{builder::Builder,composable::ComputeState,executable::{Phase,Program}};

fn compute(p:&Program<ComputeState,&'static str>,s:&mut ComputeState,phase:Phase)->Result<(),&'static str>{
 for &id in p.order(){p.run_node(id,phase,s).map_err(|_|"dispatch")?;}Ok(())
}
#[test]
fn feature_axis_width_controls_layernorm(){
 let mut g=Builder::new();
 let x=g.terminal();let gamma=g.terminal();let beta=g.terminal();
 let count=g.terminal();let q=g.terminal();let epsilon=g.terminal();
 assert!(g.layernorm_with_feature_bits(x,gamma,beta,count,q,epsilon,0).is_err());
 let out=g.layernorm_with_feature_bits(x,gamma,beta,count,q,epsilon,1).unwrap();
 let p=g.finish(out,true).unwrap();
 let v:Vec<_>=(0..256).map(|i|Scalar::new((i&1)*2)).collect();
 let gm=vec![Scalar::new(256);256];let zero=vec![Scalar::new(0);256];
 let two=vec![Scalar::new(2);256];let scale=vec![Scalar::new(256);256];
 let tables=p.compute_from_terminals(&[(x,&v),(gamma,&gm),(beta,&zero),(count,&two),(q,&scale),(epsilon,&scale)],compute).unwrap();
 for (i,v) in tables[&out].iter().enumerate(){
  let expected=if i&1==0{Scalar::new(0)-Scalar::new(16)}else{Scalar::new(16)};
  assert_eq!(*v,expected);
 }
}
#[test]
fn key_axis_width_controls_softmax(){
 let b=Backend::new(Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10}).unwrap();
 let mut g=Builder::new();let x=g.terminal();let mask=g.terminal();let q=g.terminal();let table=g.static_terminal();
 assert!(g.softmax_with_key_bits(x,mask,q,&b,table,0).is_err());
 let out=g.softmax_with_key_bits(x,mask,q,&b,table,1).unwrap();let p=g.finish(out,true).unwrap();
 let zero=vec![Scalar::new(0);256];let ones=vec![Scalar::new(1);256];let scale=vec![Scalar::new(256);256];
 let lut:Vec<_>=zkie_graph::exp_q8::static_table().into_iter().map(Scalar::new).collect();
 let tables=p.compute_from_terminals(&[(x,&zero),(mask,&ones),(q,&scale),(table,&lut)],compute).unwrap();
 assert!(tables[&out].iter().all(|v|*v==Scalar::new(128)));
}

#[test]
fn unsupported_linear_layout_returns_error(){
 let mut g=Builder::new();let x=g.terminal();let w=g.terminal();let b=g.terminal();let q=g.terminal();
 assert!(matches!(g.linear(x,w,b,q,3,2),Err("unsupported linear dimensions")));
 assert!(matches!(g.linear(zkie_graph::executable::Slot(9999),w,b,q,2,2),Err("unknown slot")));
}
