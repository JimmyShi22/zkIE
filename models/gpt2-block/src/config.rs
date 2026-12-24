//! Explicit per-instance numeric configuration of the reduced research block.
//! Only the listed Q8 operators and table version are currently implemented.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct LayerNormPrecision {
 pub input_fraction_bits:u8, pub variance_fraction_bits:u8,
 pub output_fraction_bits:u8, pub accumulator_bits:u8,
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct LinearPrecision {
 pub input_fraction_bits:u8, pub weight_fraction_bits:u8,
 pub accumulator_fraction_bits:u8, pub output_fraction_bits:u8,
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct SoftmaxPrecision {
 pub input_fraction_bits:u8, pub index_fraction_bits:u8,
 pub exp_output_fraction_bits:u8, pub output_fraction_bits:u8,
 pub minimum_nonzero_input:i64, pub table_entries:usize,
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct GeluPrecision {pub input_fraction_bits:u8,pub output_fraction_bits:u8,pub table_entries:usize}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct AttentionPrecision {pub query_fraction_bits:u8,pub key_fraction_bits:u8,pub value_fraction_bits:u8,pub score_fraction_bits:u8,pub output_fraction_bits:u8}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct ResidualPrecision {pub input_fraction_bits:u8,pub output_fraction_bits:u8}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct NodePrecision {
 pub ln1:LayerNormPrecision, pub ln2:LayerNormPrecision,
 pub q:LinearPrecision, pub k:LinearPrecision, pub v:LinearPrecision,
 pub output_projection:LinearPrecision, pub expansion:LinearPrecision, pub contraction:LinearPrecision,
 pub softmax:SoftmaxPrecision, pub gelu:GeluPrecision, pub attention:AttentionPrecision,
 pub residual1:ResidualPrecision, pub residual2:ResidualPrecision,
}
impl NodePrecision {
 /// The only Block configuration backed by the existing table and relations.
 pub fn experimental_q8()->Self {
  let ln=LayerNormPrecision{input_fraction_bits:8,variance_fraction_bits:16,output_fraction_bits:8,accumulator_bits:62};
  let linear=LinearPrecision{input_fraction_bits:8,weight_fraction_bits:8,accumulator_fraction_bits:16,output_fraction_bits:8};
  Self{ln1:ln,ln2:ln,q:linear,k:linear,v:linear,output_projection:linear,expansion:linear,contraction:linear,
   softmax:SoftmaxPrecision{input_fraction_bits:8,index_fraction_bits:4,exp_output_fraction_bits:16,output_fraction_bits:8,minimum_nonzero_input:-2048,table_entries:256},
   gelu:GeluPrecision{input_fraction_bits:8,output_fraction_bits:8,table_entries:256},
   attention:AttentionPrecision{query_fraction_bits:8,key_fraction_bits:8,value_fraction_bits:8,score_fraction_bits:8,output_fraction_bits:8},
   residual1:ResidualPrecision{input_fraction_bits:8,output_fraction_bits:8},
   residual2:ResidualPrecision{input_fraction_bits:8,output_fraction_bits:8}}
 }
 fn validate(self)->Result<(),&'static str>{
  let supported=Self::experimental_q8();
  if self.ln1!=supported.ln1||self.ln2!=supported.ln2{return Err("unsupported layernorm precision");}
  if [self.q,self.k,self.v,self.output_projection,self.expansion,self.contraction].iter().any(|v|*v!=supported.q){return Err("unsupported linear precision");}
  if self.softmax!=supported.softmax{return Err("unsupported softmax precision or table");}
  if self.gelu!=supported.gelu{return Err("unsupported gelu precision or table");}
  if self.attention!=supported.attention{return Err("unsupported attention precision");}
  if self.residual1!=supported.residual1||self.residual2!=supported.residual2{return Err("unsupported residual precision");}
  Ok(())
 }
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct BlockConfig {
 pub sequence_len:usize,pub hidden:usize,pub heads:usize,pub mlp_width:usize,pub lanes:usize,
 pub nodes:NodePrecision,
}
impl Default for BlockConfig {
 fn default()->Self {Self{sequence_len:3,hidden:4,heads:2,mlp_width:16,lanes:256,nodes:NodePrecision::experimental_q8()}}
}
impl BlockConfig {
 pub fn validate(&self)->Result<(),&'static str>{
  if (self.sequence_len,self.hidden,self.heads,self.mlp_width,self.lanes)!=(3,4,2,16,256){return Err("unsupported block dimensions");}
  self.nodes.validate()
 }
}
