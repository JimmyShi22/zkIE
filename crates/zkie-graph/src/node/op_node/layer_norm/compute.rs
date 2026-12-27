use super::*;
impl LayerNorm {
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
            if row
                .iter()
                .any(|&v| v < self.config.ports.x.min || v > self.config.ports.x.max)
            {
                return Err("tensor input range");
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
            let mean = i64::try_from(mean).map_err(|_| "mean range")?;
            let scale = i64::try_from(scale).map_err(|_| "scale range")?;
            if mean < self.config.ports.a.min
                || mean > self.config.ports.a.max
                || scale < self.config.ports.b.min
                || scale > self.config.ports.b.max
            {
                return Err("tensor auxiliary range");
            }
            means.push(mean);
            scales.push(scale);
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
        for (name, values) in dynamic.iter().chain(statics.iter()) {
            let range = if name.starts_with('x') {
                Some(self.config.ports.x)
            } else if name == "a" {
                Some(self.config.ports.a)
            } else if name == "b" {
                Some(self.config.ports.b)
            } else if name.starts_with("gamma") {
                Some(self.config.ports.gamma)
            } else if name.starts_with("beta") {
                Some(self.config.ports.beta)
            } else {
                None
            };
            if range.is_some_and(|r| values.iter().any(|&v| v < r.min || v > r.max)) {
                return Err("tensor input range");
            }
        }
        let mut result = Vec::new();
        let mut completed = Vec::new();
        for (i, kind) in kinds.into_iter().enumerate() {
            let built = self.plan(kind, Some(&specs[i]))?;
            let entries: std::collections::HashMap<_, Vec<_>> = built
                .slots
                .iter()
                .filter(|(name, _)| !is_public_constant(name))
                .map(|(name, slot)| {
                    Ok((*slot, {
                        let source = dynamic
                            .get(name)
                            .or_else(|| statics.get(name))
                            .ok_or("tensor input")?;
                        if kind.is_row_domain() && name.starts_with('x') {
                            if source.len() != self.layout.lanes {
                                return Err("row source shape");
                            }
                            let a = dynamic.get("a").ok_or("row mean")?;
                            source
                                .chunks_exact(self.layout.features_per_chunk)
                                .enumerate()
                                .map(|(row, values)| {
                                    let sum = values.iter().try_fold(0i128, |sum, &x| {
                                        let term = if kind == Kind::MeanRows {
                                            i128::from(x)
                                        } else {
                                            let d = i128::from(x)
                                                - i128::from(*a.get(row).ok_or("row mean")?);
                                            d.checked_mul(d).ok_or("row square")?
                                        };
                                        sum.checked_add(term).ok_or("row sum")
                                    })?;
                                    Ok(signed(i64::try_from(sum).map_err(|_| "row capacity")?))
                                })
                                .collect::<Result<Vec<_>, &'static str>>()?
                        } else {
                            source.iter().map(|&v| signed(v)).collect()
                        }
                    }))
                })
                .collect::<Result<_, &'static str>>()?;
            let inputs: Vec<_> = entries.iter().map(|(s, v)| (*s, v.as_slice())).collect();
            let tables = built
                .plan
                .compute_from_terminals(&inputs, |p, s, phase| drive(kind, p, s, phase))?;
            if matches!(
                kind,
                Kind::Mean | Kind::Scale | Kind::MeanRows | Kind::ScaleRows
            ) && tables
                .get(&built.root)
                .is_none_or(|v| v.iter().any(|x| *x != zkie_core::pcs::whir::Scalar::new(0)))
            {
                return Err("tensor auxiliary constraint");
            }
            result.push(tables);
            completed.push(kind);
        }
        Ok((result, self.coverage(specs, &completed)?))
    }
    /// Reassemble the exact signed tensor emitted by the feature relations.
    pub fn output(
        &self,
        specs: &[CompiledSpec],
        tables: &[std::collections::HashMap<Slot, Vec<zkie_core::pcs::whir::Scalar>>],
    ) -> Result<Vec<Vec<i64>>, &'static str> {
        use p3_field::PrimeField64;
        if specs.len() != self.kinds().len() || tables.len() != specs.len() {
            return Err("tensor shape");
        }
        let f = self.layout.features_per_chunk;
        let mut out = vec![vec![0; self.layout.chunks * f]; self.layout.tokens];
        for i in 0..self.layout.chunks {
            let index = self
                .kinds()
                .iter()
                .position(|k| *k == Kind::Output(i))
                .ok_or("output kind")?;
            let b = self.plan(Kind::Output(i), Some(&specs[index]))?;
            let values = tables[index].get(&b.root).ok_or("tensor output")?;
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
        if out
            .iter()
            .flatten()
            .any(|&v| v < self.config.ports.y.min || v > self.config.ports.y.max)
        {
            return Err("tensor output range");
        }
        Ok(out)
    }
}
