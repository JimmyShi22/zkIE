//! Challenge-independent integer witness columns and authenticated bit recipes.
use super::whir::{Backend, Commitment, ProverData};
use crate::protocols::range;
#[derive(Clone)]
pub struct IntegerColumns {
    pub columns: Vec<Vec<i64>>,
    pub range_strategy: range::strategy::Strategy,
    pub ranges: Vec<(usize, i64, u8)>,
}
impl IntegerColumns {
    pub fn register(&self, b: &Backend, source: &[u8]) -> Result<(), &'static str> {
        let fields: Vec<_> = self
            .columns
            .iter()
            .map(|v| v.iter().copied().map(range::signed).collect())
            .collect();
        b.register_ready(source, &fields)
            .map_err(|_| "integer witness registration")?;
        for &(part, min, width) in &self.ranges {
            self.range_strategy.register(
                b,
                source,
                u32::try_from(part).map_err(|_| "witness part")?,
                self.columns.get(part).ok_or("witness part")?,
                min,
                width,
                &range::strategy::column_binding(source, part as u32, min, width)?,
            )?;
        }
        Ok(())
    }
    pub fn commit(
        &self,
        b: &Backend,
        source: &[u8],
    ) -> Result<Vec<(Commitment, ProverData)>, &'static str> {
        let fields: Vec<_> = self
            .columns
            .iter()
            .map(|v| v.iter().copied().map(range::signed).collect())
            .collect();
        b.commit_ready_named(source, &fields)
            .map_err(|_| "integer witness commitment")
    }
}
