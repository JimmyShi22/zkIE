//! Reusable tensor relations.
pub mod axis_map;
pub mod bit_view;
pub mod broadcast;
pub mod projection;
pub mod public;
pub mod repeated_prefix;
pub mod row_sum;

pub mod limbs;

pub mod weighted_bits;

#[cfg(feature = "research-test-hooks")]
pub mod bounded_broadcast;
#[cfg(feature = "research-test-hooks")]
pub mod bounded_signed_limb;
pub mod row_product;
