use super::*;
impl TensorLayerNorm {
    /// Compute one shared mean and scale per row using checked integers.
    pub fn auxiliary(&self, input: &[Vec<i64>]) -> Result<(Vec<i64>, Vec<i64>), &'static str> {
        if input.len() != self.layout.tokens {
            return Err("token count");
        }
        let features = self.layout.chunks * self.layout.features_per_chunk;
        let (mut means, mut scales) = (Vec::new(), Vec::new());
        for row in input {
            if row.len() != features {
                return Err("feature count");
            }
            let sum = row.iter().try_fold(0i128, |a, &v| {
                a.checked_add(v as i128).ok_or("sum overflow")
            })?;
            let mean = sum.div_euclid(features as i128);
            let mut q = self.config.epsilon;
            for &x in row {
                let d = (x as i128).checked_sub(mean).ok_or("delta")?;
                let d2 = d.checked_mul(d).ok_or("square")?;
                q = q.checked_add(d2 as u128).ok_or("variance")?;
            }
            let (mut lo, mut hi) = (0u128, 1u128 << 64);
            while lo + 1 < hi {
                let m = lo + (hi - lo) / 2;
                if m.checked_mul(m).is_some_and(|v| v <= q) {
                    lo = m
                } else {
                    hi = m
                }
            }
            let denominator = lo
                .checked_add(1)
                .ok_or("root overflow")?
                .max(self.config.l_min);
            let scale = self.config.target / denominator;
            if scale == 0 {
                return Err("zero scale");
            }
            means.push(i64::try_from(mean).map_err(|_| "mean range")?);
            scales.push(i64::try_from(scale).map_err(|_| "scale range")?);
        }
        Ok((means, scales))
    }
    pub fn compute<F>(
        &self,
        specs: &[CompiledSpec],
        dynamic: &BTreeMap<String, Vec<i64>>,
        statics: &BTreeMap<String, Vec<i64>>,
        mut drive: F,
    ) -> Result<
        (
            Vec<std::collections::HashMap<Slot, Vec<zkie_core::pcs::whir::Scalar>>>,
            Coverage,
        ),
        &'static str,
    >
    where
        F: FnMut(
            Kind,
            &crate::plan::execution::Program<crate::plan::runtime::ComputeState, &'static str>,
            &mut crate::plan::runtime::ComputeState,
            crate::plan::execution::Phase,
        ) -> Result<(), &'static str>,
    {
        let kinds = self.kinds();
        if kinds.len() != specs.len() {
            return Err("tensor shape");
        }
        let mut result = Vec::new();
        for (i, kind) in kinds.into_iter().enumerate() {
            let built = self.plan(kind, Some(&specs[i]))?;
            let entries: std::collections::HashMap<_, Vec<_>> = built
                .slots
                .iter()
                .map(|(name, slot)| {
                    Ok((
                        *slot,
                        dynamic
                            .get(name)
                            .or_else(|| statics.get(name))
                            .ok_or("tensor input")?
                            .iter()
                            .map(|&v| signed(v))
                            .collect(),
                    ))
                })
                .collect::<Result<_, &'static str>>()?;
            let inputs: Vec<_> = entries.iter().map(|(s, v)| (*s, v.as_slice())).collect();
            let tables = built
                .plan
                .compute_from_terminals(&inputs, |p, s, phase| drive(kind, p, s, phase))?;
            if matches!(kind, Kind::Mean | Kind::Scale)
                && tables
                    .get(&built.root)
                    .is_none_or(|v| v.iter().any(|x| *x != zkie_core::pcs::whir::Scalar::new(0)))
            {
                return Err("tensor auxiliary constraint");
            }
            result.push(tables);
        }
        Ok((result, self.coverage(specs)?))
    }
    /// Reassemble the exact signed tensor emitted by the feature relations.
    pub fn output(
        &self,
        specs: &[CompiledSpec],
        tables: &[std::collections::HashMap<Slot, Vec<zkie_core::pcs::whir::Scalar>>],
    ) -> Result<Vec<Vec<i64>>, &'static str> {
        use p3_field::PrimeField64;
        if specs.len() != self.layout.chunks + 2 || tables.len() != specs.len() {
            return Err("tensor shape");
        }
        let f = self.layout.features_per_chunk;
        let mut out = vec![vec![0; self.layout.chunks * f]; self.layout.tokens];
        for i in 0..self.layout.chunks {
            let b = self.plan(Kind::Output(i), Some(&specs[i + 2]))?;
            let values = tables[i + 2].get(&b.root).ok_or("tensor output")?;
            if values.len() != self.layout.lanes {
                return Err("tensor output shape");
            }
            for (j, v) in values.iter().enumerate() {
                let n = v.as_canonical_u64();
                const P: u64 = 18446744069414584321;
                out[j / f][i * f + j % f] = if n > P / 2 {
                    (n as i128 - P as i128) as i64
                } else {
                    n as i64
                };
            }
        }
        Ok(out)
    }
}
