//! Graph adapter for the fixed-size indexed lookup protocol.
use crate::{DataKind,data_node::{whir_open,whir_verify}};
use zkie_core::pcs::whir::{Backend,Commitment,Context,Opening,ProverData,Scalar};
use zkie_core::protocols::logup_indexed::{self as core,OpeningBoundary,OpeningRole};
pub use zkie_core::protocols::logup_indexed::{Proof,Roots,Data};

struct GraphBoundary;
fn kind(role:OpeningRole)->DataKind{match role{OpeningRole::Static=>DataKind::Static,OpeningRole::Dynamic=>DataKind::Dynamic}}
impl OpeningBoundary for GraphBoundary {
 fn open(&self,b:&Backend,role:OpeningRole,root:&Commitment,data:ProverData,p:&Vec<Scalar>,ctx:&mut Context)->Result<(Opening,Scalar),&'static str>{
  whir_open(b,kind(role),root,data,p,ctx)
 }
 fn verify(&self,b:&Backend,role:OpeningRole,root:&Commitment,p:&Vec<Scalar>,value:&Scalar,opening:&Opening,ctx:&mut Context)->Result<(),&'static str>{
  whir_verify(b,kind(role),root,p,value,opening,ctx)
 }
}
pub fn prove(b:&Backend,roots:&Roots,data:&Data,indices:&[u8],values:&[Scalar],table:&[Scalar])->Result<Proof,&'static str>{
 core::prove(&GraphBoundary,b,roots,data,indices,values,table)
}
pub fn verify(b:&Backend,roots:&Roots,proof:&Proof)->Result<(),&'static str>{
 core::verify(&GraphBoundary,b,roots,proof)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    fn committed(b:&Backend,v:&[Scalar])->(Commitment,ProverData){b.commit(v,&mut b.context()).unwrap()}
    #[test]
    fn indexed_pairs_bind_to_all_three_commitments(){
        let b=Backend::new(Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10}).unwrap();
        let table:Vec<_>=(0..256).map(|i|Scalar::new((i*i+7) as u64)).collect();
        let indices:Vec<_>=(0..256).map(|i|((i*17)%256) as u8).collect();
        let index:Vec<_>=indices.iter().map(|i|Scalar::new(*i as u64)).collect();
        let values:Vec<_>=indices.iter().map(|i|table[*i as usize]).collect();
        let (ir,id)=committed(&b,&index);let (vr,vd)=committed(&b,&values);let (tr,td)=committed(&b,&table);
        let roots=Roots{index:ir,value:vr,table:tr};let data=Data{index:id,value:vd,table:td};
        let mut p=prove(&b,&roots,&data,&indices,&values,&table).unwrap();
        assert!(verify(&b,&roots,&p).is_ok());
        p.research_shift_query_value(Scalar::new(1));
        assert!(verify(&b,&roots,&p).is_err());
        p.research_shift_query_value(Scalar::new(0)-Scalar::new(1));
        let mut wrong=values.clone();wrong[0]+=Scalar::new(1);
        assert!(prove(&b,&roots,&data,&indices,&wrong,&table).is_err());
        let mut other=table.clone();other[0]+=Scalar::new(1);
        let (bad,_)=committed(&b,&other);
        let bad_roots=Roots{index:roots.index.clone(),value:roots.value.clone(),table:bad};
        assert!(verify(&b,&bad_roots,&p).is_err());
        let (wrong_root,wrong_data)=committed(&b,&wrong);
        let wrong_roots=Roots{index:roots.index.clone(),value:wrong_root,table:roots.table.clone()};
        let wrong_data=Data{index:data.index.clone(),value:wrong_data,table:data.table.clone()};
        assert!(prove(&b,&wrong_roots,&wrong_data,&indices,&wrong,&table).is_err());
        let repeated=vec![42u8;256];
        let repeated_index=vec![Scalar::new(42);256];
        let repeated_value=vec![table[42];256];
        let (ir,id)=committed(&b,&repeated_index);let (vr,vd)=committed(&b,&repeated_value);
        let repeated_roots=Roots{index:ir,value:vr,table:roots.table.clone()};
        let repeated_data=Data{index:id,value:vd,table:data.table.clone()};
        let repeated_proof=prove(&b,&repeated_roots,&repeated_data,&repeated,&repeated_value,&table).unwrap();
        assert!(verify(&b,&repeated_roots,&repeated_proof).is_ok());
    }
}
