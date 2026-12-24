//! GPT-2 parameter adapter for the reusable tensor LayerNorm relation.
pub use zkie_graph::tensor_layernorm::{Layout,Kind,Built};
use zkie_graph::numeric_contract::CompiledSpec;
use crate::Config;
pub fn op(layout:Layout,config:Config)->Result<zkie_graph::tensor_layernorm::TensorLayerNorm,&'static str>{
 let floor=crate::model::floor_config(config)?;
 let mean=zkie_core::protocols::constant_divisor::Config{divisor:768,numerator_min:-(1i64<<43),numerator_bits:44,quotient_min:-(1i64<<23),quotient_bits:24};
 zkie_graph::tensor_layernorm::TensorLayerNorm::new(layout,zkie_graph::tensor_layernorm::Config{floor,mean,epsilon:config.epsilon,target:config.target,l_min:config.l_min})
}
pub fn build(layout:Layout,kind:Kind,config:Config,spec:Option<&CompiledSpec>)->Result<Built,&'static str>{op(layout,config)?.plan(kind,spec)}
