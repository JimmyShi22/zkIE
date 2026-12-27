//! Explicit per-instance numeric configuration of the reduced research block.
//! Only the listed Q8 operators and table version are currently implemented.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerNormPrecision {
    pub input_fraction_bits: u8,
    pub variance_fraction_bits: u8,
    pub output_fraction_bits: u8,
    pub accumulator_bits: u8,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearPrecision {
    pub input_fraction_bits: u8,
    pub weight_fraction_bits: u8,
    pub accumulator_fraction_bits: u8,
    pub output_fraction_bits: u8,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SoftmaxPrecision {
    pub input_fraction_bits: u8,
    pub index_fraction_bits: u8,
    pub exp_output_fraction_bits: u8,
    pub output_fraction_bits: u8,
    pub minimum_nonzero_input: i64,
    pub table_entries: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeluPrecision {
    pub input_fraction_bits: u8,
    pub output_fraction_bits: u8,
    pub table_entries: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionPrecision {
    pub query_fraction_bits: u8,
    pub key_fraction_bits: u8,
    pub value_fraction_bits: u8,
    pub score_fraction_bits: u8,
    pub output_fraction_bits: u8,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidualPrecision {
    pub input_fraction_bits: u8,
    pub output_fraction_bits: u8,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodePrecision {
    pub ln1: LayerNormPrecision,
    pub ln2: LayerNormPrecision,
    pub q: LinearPrecision,
    pub k: LinearPrecision,
    pub v: LinearPrecision,
    pub output_projection: LinearPrecision,
    pub expansion: LinearPrecision,
    pub contraction: LinearPrecision,
    pub softmax: SoftmaxPrecision,
    pub gelu: GeluPrecision,
    pub attention: AttentionPrecision,
    pub residual1: ResidualPrecision,
    pub residual2: ResidualPrecision,
}
impl NodePrecision {
    /// The only Block configuration backed by the existing table and relations.
    pub fn experimental_q8() -> Self {
        let ln = LayerNormPrecision {
            input_fraction_bits: 8,
            variance_fraction_bits: 16,
            output_fraction_bits: 8,
            accumulator_bits: 62,
        };
        let linear = LinearPrecision {
            input_fraction_bits: 8,
            weight_fraction_bits: 8,
            accumulator_fraction_bits: 16,
            output_fraction_bits: 8,
        };
        Self {
            ln1: ln,
            ln2: ln,
            q: linear,
            k: linear,
            v: linear,
            output_projection: linear,
            expansion: linear,
            contraction: linear,
            softmax: SoftmaxPrecision {
                input_fraction_bits: 8,
                index_fraction_bits: 4,
                exp_output_fraction_bits: 16,
                output_fraction_bits: 8,
                minimum_nonzero_input: -2048,
                table_entries: 256,
            },
            gelu: GeluPrecision {
                input_fraction_bits: 8,
                output_fraction_bits: 8,
                table_entries: 256,
            },
            attention: AttentionPrecision {
                query_fraction_bits: 8,
                key_fraction_bits: 8,
                value_fraction_bits: 8,
                score_fraction_bits: 8,
                output_fraction_bits: 8,
            },
            residual1: ResidualPrecision {
                input_fraction_bits: 8,
                output_fraction_bits: 8,
            },
            residual2: ResidualPrecision {
                input_fraction_bits: 8,
                output_fraction_bits: 8,
            },
        }
    }
    /// Scale of the shared constant, after checking every consumer.
    pub fn shared_scale_bits(&self) -> Result<u8, &'static str> {
        let v = [
            self.ln1.input_fraction_bits,
            self.ln2.input_fraction_bits,
            self.q.weight_fraction_bits,
            self.k.weight_fraction_bits,
            self.v.weight_fraction_bits,
            self.output_projection.weight_fraction_bits,
            self.expansion.weight_fraction_bits,
            self.contraction.weight_fraction_bits,
            self.softmax.output_fraction_bits,
            self.attention.output_fraction_bits,
        ];
        if v.iter().any(|x| *x != v[0]) {
            return Err("shared scale precision");
        }
        Ok(v[0])
    }
    /// Each static tensor obtains its scale from the instance that owns it.
    pub fn terminal_fraction_bits(&self, name: &str) -> Result<u8, &'static str> {
        Ok(match name {
            "input" => self.ln1.input_fraction_bits,
            "q" => self.shared_scale_bits()?,
            "epsilon" => {
                if self.ln1.variance_fraction_bits != self.ln2.variance_fraction_bits {
                    return Err("shared epsilon precision");
                }
                self.ln1.variance_fraction_bits
            }
            "scale_rad" => self
                .attention
                .query_fraction_bits
                .checked_add(self.attention.key_fraction_bits)
                .and_then(|v| v.checked_sub(self.attention.score_fraction_bits))
                .and_then(|v| v.checked_mul(2))
                .ok_or("attention scale precision")?,
            "exp_lut" => self.softmax.exp_output_fraction_bits,
            "gelu_a" | "gelu_b" => self.gelu.output_fraction_bits,
            "g1" | "n1" => self.ln1.output_fraction_bits,
            "g2" | "n2" => self.ln2.output_fraction_bits,
            "wq" => self.q.weight_fraction_bits,
            "bq" => self.q.output_fraction_bits,
            "wk" => self.k.weight_fraction_bits,
            "bk" => self.k.output_fraction_bits,
            "wv" => self.v.weight_fraction_bits,
            "bv" => self.v.output_fraction_bits,
            "wo" => self.output_projection.weight_fraction_bits,
            "bo" => self.output_projection.output_fraction_bits,
            "w1" => self.expansion.weight_fraction_bits,
            "bf" => self.expansion.output_fraction_bits,
            "w2" => self.contraction.weight_fraction_bits,
            "b2" => self.contraction.output_fraction_bits,
            "four" | "mask" => 0,
            _ => return Err("terminal precision"),
        })
    }
    /// Canonical encoding binds every independently supplied instance parameter.
    pub fn encode(&self) -> Vec<u8> {
        let mut b = Vec::new();
        for x in [self.ln1, self.ln2] {
            b.extend([
                x.input_fraction_bits,
                x.variance_fraction_bits,
                x.output_fraction_bits,
                x.accumulator_bits,
            ]);
        }
        for x in [
            self.q,
            self.k,
            self.v,
            self.output_projection,
            self.expansion,
            self.contraction,
        ] {
            b.extend([
                x.input_fraction_bits,
                x.weight_fraction_bits,
                x.accumulator_fraction_bits,
                x.output_fraction_bits,
            ]);
        }
        b.extend([
            self.attention.query_fraction_bits,
            self.attention.key_fraction_bits,
            self.attention.value_fraction_bits,
            self.attention.score_fraction_bits,
            self.attention.output_fraction_bits,
        ]);
        b.extend([
            self.softmax.input_fraction_bits,
            self.softmax.index_fraction_bits,
            self.softmax.exp_output_fraction_bits,
            self.softmax.output_fraction_bits,
        ]);
        b.extend(self.softmax.minimum_nonzero_input.to_le_bytes());
        b.extend((self.softmax.table_entries as u64).to_le_bytes());
        b.extend([
            self.gelu.input_fraction_bits,
            self.gelu.output_fraction_bits,
        ]);
        b.extend((self.gelu.table_entries as u64).to_le_bytes());
        for x in [self.residual1, self.residual2] {
            b.extend([x.input_fraction_bits, x.output_fraction_bits]);
        }
        b
    }
    fn validate(self) -> Result<(), &'static str> {
        let scale = self.shared_scale_bits()?;
        let edges = [
            (self.ln1.output_fraction_bits, self.q.input_fraction_bits),
            (self.ln1.output_fraction_bits, self.k.input_fraction_bits),
            (self.ln1.output_fraction_bits, self.v.input_fraction_bits),
            (
                self.q.output_fraction_bits,
                self.attention.query_fraction_bits,
            ),
            (
                self.k.output_fraction_bits,
                self.attention.key_fraction_bits,
            ),
            (
                self.v.output_fraction_bits,
                self.attention.value_fraction_bits,
            ),
            (
                self.attention.score_fraction_bits,
                self.softmax.input_fraction_bits,
            ),
            (
                self.attention.output_fraction_bits,
                self.output_projection.input_fraction_bits,
            ),
            (
                self.ln1.input_fraction_bits,
                self.residual1.input_fraction_bits,
            ),
            (
                self.output_projection.output_fraction_bits,
                self.residual1.input_fraction_bits,
            ),
            (
                self.residual1.output_fraction_bits,
                self.ln2.input_fraction_bits,
            ),
            (
                self.ln2.output_fraction_bits,
                self.expansion.input_fraction_bits,
            ),
            (
                self.expansion.output_fraction_bits,
                self.gelu.input_fraction_bits,
            ),
            (
                self.gelu.output_fraction_bits,
                self.contraction.input_fraction_bits,
            ),
            (
                self.residual1.output_fraction_bits,
                self.residual2.input_fraction_bits,
            ),
            (
                self.contraction.output_fraction_bits,
                self.residual2.input_fraction_bits,
            ),
        ];
        if edges.iter().any(|(a, b)| a != b) {
            return Err("node port precision mismatch");
        }
        for x in [
            self.q,
            self.k,
            self.v,
            self.output_projection,
            self.expansion,
            self.contraction,
        ] {
            if x.input_fraction_bits.checked_add(x.weight_fraction_bits)
                != Some(x.accumulator_fraction_bits)
                || x.accumulator_fraction_bits.checked_sub(scale) != Some(x.output_fraction_bits)
            {
                return Err("linear precision relation");
            }
        }
        if self
            .softmax
            .output_fraction_bits
            .checked_add(self.attention.value_fraction_bits)
            .and_then(|v| v.checked_sub(scale))
            != Some(self.attention.output_fraction_bits)
        {
            return Err("attention precision relation");
        }
        let supported = Self::experimental_q8();
        if self.ln1 != supported.ln1 || self.ln2 != supported.ln2 {
            return Err("unsupported layernorm precision");
        }
        if [
            self.q,
            self.k,
            self.v,
            self.output_projection,
            self.expansion,
            self.contraction,
        ]
        .iter()
        .any(|v| *v != supported.q)
        {
            return Err("unsupported linear precision");
        }
        if self.softmax != supported.softmax {
            return Err("unsupported softmax precision or table");
        }
        if self.gelu != supported.gelu {
            return Err("unsupported gelu precision or table");
        }
        if self.attention != supported.attention {
            return Err("unsupported attention precision");
        }
        if self.residual1 != supported.residual1 || self.residual2 != supported.residual2 {
            return Err("unsupported residual precision");
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockConfig {
    pub sequence_len: usize,
    pub hidden: usize,
    pub heads: usize,
    pub mlp_width: usize,
    pub lanes: usize,
    pub nodes: NodePrecision,
}
impl Default for BlockConfig {
    fn default() -> Self {
        Self {
            sequence_len: 3,
            hidden: 4,
            heads: 2,
            mlp_width: 16,
            lanes: 256,
            nodes: NodePrecision::experimental_q8(),
        }
    }
}
impl BlockConfig {
    pub fn validate(&self) -> Result<(), &'static str> {
        if (
            self.sequence_len,
            self.hidden,
            self.heads,
            self.mlp_width,
            self.lanes,
        ) != (3, 4, 2, 16, 256)
        {
            return Err("unsupported block dimensions");
        }
        self.nodes.validate()
    }
}

#[cfg(test)]
mod instance_tests {
    use super::*;
    #[test]
    fn instance_sources_are_independent_and_unsupported_mixes_are_rejected() {
        let base = BlockConfig::default();
        let mut changed = base;
        changed.nodes.ln1.input_fraction_bits = 7;
        assert_eq!(changed.nodes.terminal_fraction_bits("input"), Ok(7));
        for name in [
            "wq", "bq", "wk", "bk", "wv", "bv", "g2", "n2", "wo", "w1", "w2",
        ] {
            assert_eq!(
                changed.nodes.terminal_fraction_bits(name),
                base.nodes.terminal_fraction_bits(name),
                "{name}"
            );
        }
        assert_ne!(changed.nodes.encode(), base.nodes.encode());
        assert!(changed.validate().is_err());
        let mut changed = base;
        changed.nodes.q.weight_fraction_bits = 7;
        assert_eq!(changed.nodes.terminal_fraction_bits("wq"), Ok(7));
        for name in ["wk", "wv", "wo", "w1", "w2", "g1", "g2"] {
            assert_eq!(
                changed.nodes.terminal_fraction_bits(name),
                base.nodes.terminal_fraction_bits(name),
                "{name}"
            );
        }
        assert!(changed.validate().is_err());
        let mut changed = base;
        changed.nodes.ln2.variance_fraction_bits = 15;
        assert!(changed.nodes.terminal_fraction_bits("epsilon").is_err());
        assert!(changed.validate().is_err());
    }
    #[test]
    fn individually_changed_instances_are_never_silently_accepted() {
        let b = BlockConfig::default();
        let mut cases = Vec::new();
        let mut c = b;
        c.nodes.ln1.output_fraction_bits = 7;
        cases.push(c);
        let mut c = b;
        c.nodes.ln2.output_fraction_bits = 7;
        cases.push(c);
        let mut c = b;
        c.nodes.q.output_fraction_bits = 7;
        cases.push(c);
        let mut c = b;
        c.nodes.k.output_fraction_bits = 7;
        cases.push(c);
        let mut c = b;
        c.nodes.v.output_fraction_bits = 7;
        cases.push(c);
        let mut c = b;
        c.nodes.output_projection.output_fraction_bits = 7;
        cases.push(c);
        let mut c = b;
        c.nodes.expansion.output_fraction_bits = 7;
        cases.push(c);
        let mut c = b;
        c.nodes.contraction.output_fraction_bits = 7;
        cases.push(c);
        let mut c = b;
        c.nodes.attention.score_fraction_bits = 7;
        cases.push(c);
        let mut c = b;
        c.nodes.softmax.index_fraction_bits = 3;
        cases.push(c);
        let mut c = b;
        c.nodes.gelu.output_fraction_bits = 7;
        cases.push(c);
        let mut c = b;
        c.nodes.residual1.output_fraction_bits = 7;
        cases.push(c);
        let mut c = b;
        c.nodes.residual2.output_fraction_bits = 7;
        cases.push(c);
        for c in cases {
            assert!(c.validate().is_err());
            assert_ne!(c.nodes.encode(), b.nodes.encode());
        }
    }
}
