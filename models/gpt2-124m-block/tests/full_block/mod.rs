//! Captured fixtures, full lifecycle checks, saved-proof replay, and configuration contracts.
use crate::common::io::read;
use std::path::Path;
use zkie_engine::Model;
use zkie_gpt2_124m_block::model::block::Input;

mod contracts;
mod fixture;
mod lifecycle;
mod replay;
#[cfg(feature = "research-test-hooks")]
use fixture::check_pcs_parameters;
use fixture::published_fixture;
