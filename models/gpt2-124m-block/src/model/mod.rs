//! GPT-2 model lifecycle and operator composition.
pub(crate) mod attention_score;
pub mod block;
pub(crate) mod causal_softmax;
pub(crate) mod layer_norm;
mod linear;
mod ln2;
mod mlp;
pub(crate) mod output_projection;
mod publication;
pub(crate) mod qkv;
pub(crate) mod residual;

/// Component interfaces exposed solely for standalone research tests.
/// They are not Model implementations or stable external entry points.
#[cfg(feature = "component-test-support")]
#[doc(hidden)]
pub mod component_test_support {
    pub mod attention_score {
        pub use super::super::attention_score::*;
    }
    pub mod causal_softmax {
        pub use super::super::causal_softmax::*;
    }
    pub mod layer_norm {
        pub use super::super::layer_norm::*;
    }
    pub mod qkv {
        pub use super::super::qkv::*;
    }
}

mod gelu;

mod block_output;
