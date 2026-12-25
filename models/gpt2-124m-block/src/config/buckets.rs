//! Published token-capacity build inputs for this model version.
pub const TOKEN_BUCKETS: &[usize] = &[16, 64, 512];
pub const POSITION_CAPACITY: usize = 1024;
pub fn bucket_set() -> Result<zkie_engine::execution::buckets::BucketSet, &'static str> {
    zkie_engine::execution::buckets::BucketSet::new(TOKEN_BUCKETS, POSITION_CAPACITY)
}
