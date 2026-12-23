//! Supported fixed-point experimental block shape. Other layouts are rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockConfig {
 pub sequence_len:usize, pub hidden:usize, pub heads:usize,
 pub mlp_width:usize, pub fraction_bits:u8, pub lanes:usize,
}
impl Default for BlockConfig {
 fn default()->Self {Self{sequence_len:3,hidden:4,heads:2,mlp_width:16,fraction_bits:8,lanes:256}}
}
impl BlockConfig {
 pub fn validate(&self)->Result<(),&'static str>{
  if *self!=Self::default(){return Err("unsupported block configuration");}Ok(())
 }
}
