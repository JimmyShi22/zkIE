//! Experimental graph construction helper for fixed-size tensor research.
//! It does not certify a complete Model, numeric ranges, or static parameters.
use crate::{
    plan::execution::Slot,
    plan::runtime::{self as c, Relation},
    NodeKind,
};
use std::collections::HashMap;
use zkie_core::pcs::whir::Backend;
pub struct Builder {
    nodes: Vec<Option<Box<dyn Relation>>>,
    kind: HashMap<Slot, NodeKind>,
    virtual_outputs: HashMap<Slot, Slot>,
    rescales: Vec<(
        Slot,
        u8,
        u8,
        crate::node::op_node::rescale::Conversion,
        Slot,
    )>,
    next: usize,
}
impl Builder {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            kind: HashMap::new(),
            virtual_outputs: HashMap::new(),
            rescales: Vec::new(),
            next: 0,
        }
    }
    fn slot(&mut self) -> Slot {
        let s = Slot(self.next);
        self.next += 1;
        s
    }
    fn add(&mut self, n: Box<dyn Relation>) -> Slot {
        let s = n.output();
        assert!(self.kind.insert(s, n.kind()).is_none());
        self.nodes.push(Some(n));
        s
    }
    pub fn terminal(&mut self) -> Slot {
        let s = self.slot();
        self.add(Box::new(crate::node::Terminal { slot: s }))
    }
    /// A virtual leaf; its evaluation must be closed by the enclosing graph.
    pub fn deferred_terminal(&mut self) -> Slot {
        let s = self.slot();
        self.add(Box::new(crate::node::DeferredTerminal { slot: s }))
    }
    pub fn static_terminal(&mut self) -> Slot {
        let s = self.slot();
        self.add(Box::new(crate::node::StaticTerminal { slot: s }))
    }
    /// A verifier-owned scalar, broadcast over the current tensor domain.
    pub fn public_constant(&mut self, value: zkie_core::pcs::whir::Scalar) -> Slot {
        let slot = self.slot();
        self.add(Box::new(crate::node::PublicConstant { slot, value }))
    }
    /// A committed source with its own native MLE dimension.
    pub fn native_terminal(
        &mut self,
        variables: usize,
        is_static: bool,
    ) -> Result<Slot, &'static str> {
        let map = zkie_core::protocols::tensor::axis_map::AxisMap::new(
            variables,
            (0..variables).collect(),
        )?;
        let slot = self.slot();
        Ok(self.add(Box::new(crate::node::NativeTerminal {
            slot,
            is_static,
            map,
            zero_axes: Vec::new(),
        })))
    }
    /// Full broadcast with an explicit bit-axis mapping.
    pub fn native_broadcast(
        &mut self,
        source: Slot,
        tensor_variables: usize,
        axes: Vec<usize>,
    ) -> Result<Slot, &'static str> {
        if !self.kind.contains_key(&source) {
            return Err("unknown slot");
        }
        let map = zkie_core::protocols::tensor::axis_map::AxisMap::new(tensor_variables, axes)?;
        let input = self.edge(source)?;
        let out = self.slot();
        Ok(
            self.add(Box::new(crate::node::op_node::broadcast::Broadcast {
                out,
                input,
                map,
            })),
        )
    }
    fn edge(&mut self, s: Slot) -> Result<Slot, &'static str> {
        let kind = *self.kind.get(&s).ok_or("unknown slot")?;
        if kind == NodeKind::Op {
            if let Some(&existing) = self.virtual_outputs.get(&s) {
                return Ok(existing);
            }
            let v = self.slot();
            let data = self.add(Box::new(crate::node::Virtual {
                out: v,
                upstream: s,
            }));
            self.virtual_outputs.insert(s, data);
            Ok(data)
        } else {
            Ok(s)
        }
    }
    pub fn add_op(&mut self, a: Slot, b: Slot) -> Result<Slot, &'static str> {
        self.binary(0, a, b)
    }
    /// Exact linear relation left + factor * right; ranges remain caller obligations.
    pub fn weighted_add(
        &mut self,
        left: Slot,
        right: Slot,
        factor: u64,
    ) -> Result<Slot, &'static str> {
        if factor == 0 || factor > i64::MAX as u64 {
            return Err("weighted add factor");
        }
        let left = self.edge(left)?;
        let right = self.edge(right)?;
        let out = self.slot();
        Ok(
            self.add(Box::new(crate::node::op_node::weighted_add::WeightedAdd {
                out,
                left,
                right,
                factor,
            })),
        )
    }
    /// Field relation factor * output = left - right; callers enforce integer bounds.
    pub fn scaled_difference(
        &mut self,
        left: Slot,
        right: Slot,
        factor: u64,
    ) -> Result<Slot, &'static str> {
        if factor == 0 || factor > i64::MAX as u64 {
            return Err("scaled difference factor");
        }
        let left = self.edge(left)?;
        let right = self.edge(right)?;
        let out = self.slot();
        Ok(self.add(Box::new(
            crate::node::op_node::scaled_difference::ScaledDifference {
                out,
                left,
                right,
                factor,
            },
        )))
    }
    pub fn sub(&mut self, a: Slot, b: Slot) -> Result<Slot, &'static str> {
        self.binary(1, a, b)
    }
    pub fn mul(&mut self, a: Slot, b: Slot) -> Result<Slot, &'static str> {
        self.binary(2, a, b)
    }
    pub fn max(&mut self, a: Slot, b: Slot) -> Result<Slot, &'static str> {
        self.binary(3, a, b)
    }
    pub fn div(&mut self, a: Slot, b: Slot) -> Result<Slot, &'static str> {
        self.binary(4, a, b)
    }
    /// Explicitly convert one source representation. Identical conversion
    /// requests reuse the same result; distinct sources or rules do not.
    pub fn rescale(
        &mut self,
        source: Slot,
        source_fraction_bits: u8,
        target_fraction_bits: u8,
        conversion: crate::node::op_node::rescale::Conversion,
    ) -> Result<Slot, &'static str> {
        use crate::node::op_node::rescale::Rescale;
        if !self.kind.contains_key(&source) {
            return Err("unknown slot");
        }
        let probe = Rescale {
            out: source,
            input: source,
            source_fraction_bits,
            target_fraction_bits,
            conversion,
        };
        probe.validate()?;
        if let Some((_, _, _, _, out)) = self.rescales.iter().find(|(s, from, to, rule, _)| {
            *s == source
                && *from == source_fraction_bits
                && *to == target_fraction_bits
                && *rule == conversion
        }) {
            return Ok(*out);
        }
        let input = self.edge(source)?;
        let out = self.slot();
        self.add(Box::new(Rescale {
            out,
            input,
            source_fraction_bits,
            target_fraction_bits,
            conversion,
        }));
        self.rescales.push((
            source,
            source_fraction_bits,
            target_fraction_bits,
            conversion,
            out,
        ));
        Ok(out)
    }
    pub fn floor_div_const(
        &mut self,
        a: Slot,
        config: zkie_core::protocols::division::constant_floor::Config,
    ) -> Result<Slot, &'static str> {
        config.validate()?;
        if !self.kind.contains_key(&a) {
            return Err("unknown slot");
        }
        let numerator = self.edge(a)?;
        let out = self.slot();
        Ok(self.add(Box::new(crate::node::ConstantFloor {
            out,
            numerator,
            config,
        })))
    }
    pub fn floor_divisor(
        &mut self,
        a: Slot,
        config: zkie_core::protocols::division::constant_divisor::Config,
    ) -> Result<Slot, &'static str> {
        config.validate()?;
        if !self.kind.contains_key(&a) {
            return Err("unknown slot");
        }
        let numerator = self.edge(a)?;
        let out = self.slot();
        Ok(self.add(Box::new(crate::node::ConstantDivisor {
            out,
            numerator,
            config,
        })))
    }
    pub fn floor_div(&mut self, a: Slot, b: Slot) -> Result<Slot, &'static str> {
        self.floor_div_with_bits(a, b, 20)
    }
    pub fn wide_floor_div(
        &mut self,
        numerator: Slot,
        denominator: Slot,
        config: zkie_core::protocols::division::wide_floor::Config,
    ) -> Result<Slot, &'static str> {
        config.validate()?;
        if !self.kind.contains_key(&numerator) || !self.kind.contains_key(&denominator) {
            return Err("unknown slot");
        }
        let numerator = self.edge(numerator)?;
        let denominator = self.edge(denominator)?;
        let out = self.slot();
        Ok(
            self.add(Box::new(crate::node::op_node::wide_floor::WideFloor {
                out,
                numerator,
                denominator,
                config,
            })),
        )
    }
    pub fn floor_div_with_bits(
        &mut self,
        a: Slot,
        b: Slot,
        denominator_bits: u8,
    ) -> Result<Slot, &'static str> {
        crate::node::op_node::floor_division::ranges(denominator_bits)?;
        if !self.kind.contains_key(&a) || !self.kind.contains_key(&b) {
            return Err("unknown slot");
        }
        let numerator = self.edge(a)?;
        let denominator = self.edge(b)?;
        let out = self.slot();
        Ok(self.add(Box::new(crate::node::DivFloor {
            out,
            numerator,
            denominator,
            denominator_bits,
        })))
    }
    fn binary(&mut self, kind: u8, a: Slot, b: Slot) -> Result<Slot, &'static str> {
        if !self.kind.contains_key(&a) || !self.kind.contains_key(&b) {
            return Err("unknown slot");
        }
        let a = self.edge(a)?;
        let b = self.edge(b)?;
        let out = self.slot();
        Ok(self.add(match kind {
            0 => Box::new(crate::node::Add {
                out,
                left: a,
                right: b,
            }),
            1 => Box::new(crate::node::Sub {
                out,
                left: a,
                right: b,
            }),
            2 => Box::new(crate::node::Mul {
                out,
                left: a,
                right: b,
            }),
            3 => Box::new(crate::node::PairMax {
                out,
                left: a,
                right: b,
            }),
            4 => Box::new(crate::node::DivRne {
                out,
                numerator: a,
                denominator: b,
            }),
            _ => return Err("unknown relation"),
        }))
    }
    pub fn broadcast(&mut self, a: Slot, bit: u8, value: bool) -> Result<Slot, &'static str> {
        if !self.kind.contains_key(&a) {
            return Err("unknown slot");
        }
        if bit >= 20 {
            return Err("bit");
        }
        let input = self.edge(a)?;
        let out = self.slot();
        Ok(self.add(Box::new(crate::node::BroadcastBit::new(
            out, input, bit, value,
        )?)))
    }
    pub fn sum(&mut self, a: Slot, bit: u8) -> Result<Slot, &'static str> {
        if !self.kind.contains_key(&a) {
            return Err("unknown slot");
        }
        if bit >= 20 {
            return Err("bit");
        }
        let input = self.edge(a)?;
        let out = self.slot();
        Ok(self.add(Box::new(crate::node::SumBit::new(out, input, bit)?)))
    }
    pub fn permute(&mut self, a: Slot, source: [u8; 8]) -> Result<Slot, &'static str> {
        if !self.kind.contains_key(&a) {
            return Err("unknown slot");
        }
        let mut seen = [false; 8];
        for &bit in &source {
            if bit >= 8 || seen[bit as usize] {
                return Err("permutation");
            }
            seen[bit as usize] = true;
        }
        let input = self.edge(a)?;
        let out = self.slot();
        Ok(self.add(Box::new(crate::node::BitPermute::new(
            out, input, source, 0,
        )?)))
    }
    /// Canonical layout: features in bits 0..3 and rows in bits 4..5.
    pub fn layernorm(
        &mut self,
        x: Slot,
        gamma: Slot,
        beta: Slot,
        four: Slot,
        q: Slot,
        epsilon: Slot,
    ) -> Result<Slot, &'static str> {
        self.layernorm_with_feature_bits(x, gamma, beta, four, q, epsilon, 2)
    }
    /// The caller must bind count to 2^feature_bits and supply a compatible layout.
    pub fn layernorm_with_feature_bits(
        &mut self,
        x: Slot,
        gamma: Slot,
        beta: Slot,
        count: Slot,
        q: Slot,
        epsilon: Slot,
        feature_bits: u8,
    ) -> Result<Slot, &'static str> {
        if !(1..=8).contains(&feature_bits) {
            return Err("feature bits");
        }
        if [x, gamma, beta, count, q, epsilon]
            .iter()
            .any(|s| !self.kind.contains_key(s))
        {
            return Err("unknown slot");
        }
        let mut sum = x;
        for bit in 0..feature_bits {
            sum = self.sum(sum, bit)?;
        }
        let mean = self.div(sum, count)?;
        let delta = self.sub(x, mean)?;
        let square = self.mul(delta, delta)?;
        let mut variance_sum = square;
        for bit in 0..feature_bits {
            variance_sum = self.sum(variance_sum, bit)?;
        }
        let var = self.div(variance_sum, count)?;
        let rad = self.add_op(var, epsilon)?;
        let sd = self.sqrt(rad)?;
        let numerator = self.mul(delta, q)?;
        let norm = self.div(numerator, sd)?;
        let num = self.mul(norm, gamma)?;
        let affine = self.div(num, q)?;
        Ok(self.add_op(affine, beta)?)
    }
    /// Dimensions (4,4), (4,16), (16,4) with packed weights and bias.
    pub fn linear(
        &mut self,
        x: Slot,
        w: Slot,
        bias: Slot,
        q: Slot,
        input_bits: u8,
        output_bits: u8,
    ) -> Result<Slot, &'static str> {
        if [x, w, bias, q].iter().any(|s| !self.kind.contains_key(s)) {
            return Err("unknown slot");
        }
        let packed = match (input_bits, output_bits) {
            (2, 2) => x,
            (2, 4) | (4, 2) => self.permute(x, [0, 1, 2, 3, 6, 7, 4, 5])?,
            _ => return Err("unsupported linear dimensions"),
        };
        let mut sum = self.mul(packed, w)?;
        for bit in 0..input_bits {
            sum = self.sum(sum, bit)?;
        }
        let rounded = self.div(sum, q)?;
        let biased = self.add_op(rounded, bias)?;
        Ok(match (input_bits, output_bits) {
            (2, 2) => self.permute(biased, [2, 3, 0, 1, 4, 5, 6, 7])?,
            (2, 4) => self.permute(biased, [6, 7, 0, 1, 2, 3, 4, 5])?,
            (4, 2) => self.permute(biased, [2, 3, 6, 7, 0, 1, 4, 5])?,
            _ => return Err("unsupported linear dimensions"),
        })
    }
    /// Scores layout: key bits 0..1, query bits 2..3, head bit 4.
    #[cfg(feature = "legacy-research")]
    pub fn softmax(
        &mut self,
        x: Slot,
        mask: Slot,
        q: Slot,
        b: &Backend,
    ) -> Result<Slot, &'static str> {
        self.softmax_impl(x, mask, q, b, None, 2)
    }
    #[cfg(feature = "legacy-research")]
    pub fn softmax_with_table(
        &mut self,
        x: Slot,
        mask: Slot,
        q: Slot,
        b: &Backend,
        table: Slot,
    ) -> Result<Slot, &'static str> {
        self.softmax_impl(x, mask, q, b, Some(table), 2)
    }
    /// The caller is responsible for binding a compatible mask and packed layout.
    #[cfg(feature = "legacy-research")]
    pub fn softmax_with_key_bits(
        &mut self,
        x: Slot,
        mask: Slot,
        q: Slot,
        b: &Backend,
        table: Slot,
        key_bits: u8,
    ) -> Result<Slot, &'static str> {
        self.softmax_impl(x, mask, q, b, Some(table), key_bits)
    }
    #[cfg(feature = "legacy-research")]
    fn softmax_impl(
        &mut self,
        x: Slot,
        mask: Slot,
        q: Slot,
        b: &Backend,
        table: Option<Slot>,
        key_bits: u8,
    ) -> Result<Slot, &'static str> {
        if !(1..=8).contains(&key_bits) {
            return Err("key bits");
        }
        if b.num_variables() != 8 {
            return Err("unsupported lookup dimensions");
        }
        if [Some(x), Some(mask), Some(q), table]
            .into_iter()
            .flatten()
            .any(|s| !self.kind.contains_key(&s))
        {
            return Err("unknown slot");
        }
        let mut base = x;
        for bit in 0..key_bits {
            base = self.broadcast(base, bit, false)?;
        }
        let diff = self.sub(x, base)?;
        let selected = self.mul(mask, diff)?;
        let masked = self.add_op(base, selected)?;
        let mut max = masked;
        for bit in 0..key_bits {
            let a = self.broadcast(max, bit, false)?;
            let z = self.broadcast(max, bit, true)?;
            max = self.max(a, z)?;
        }
        let centered = self.sub(masked, max)?;
        let e = if let Some(t) = table {
            self.exp_with_table(centered, b, t)?
        } else {
            self.exp(centered, b)?
        };
        let terms = self.mul(e, mask)?;
        let mut total = terms;
        for bit in 0..key_bits {
            total = self.sum(total, bit)?;
        }
        let num = self.mul(terms, q)?;
        Ok(self.div(num, total)?)
    }
    pub fn sqrt(&mut self, a: Slot) -> Result<Slot, &'static str> {
        self.sqrt_with_bits(a, 40)
    }
    pub fn sqrt_with_bits(&mut self, a: Slot, input_bits: u8) -> Result<Slot, &'static str> {
        crate::node::op_node::integer_sqrt::ranges(input_bits)?;
        let input = self.edge(a)?;
        let out = self.slot();
        Ok(self.add(Box::new(crate::node::ISqrt {
            out,
            input,
            input_bits,
        })))
    }
    #[cfg(feature = "legacy-research")]
    pub fn exp(&mut self, a: Slot, b: &Backend) -> Result<Slot, &'static str> {
        if b.num_variables() != 8 || !self.kind.contains_key(&a) {
            return Err("unsupported exp configuration");
        }
        let input = self.edge(a)?;
        let out = self.slot();
        Ok(self.add(Box::new(crate::node::Q8Exp::new(b, out, input)?)))
    }
    #[cfg(feature = "legacy-research")]
    pub fn exp_with_table(
        &mut self,
        a: Slot,
        b: &Backend,
        table: Slot,
    ) -> Result<Slot, &'static str> {
        if b.num_variables() != 8 || [a, table].iter().any(|s| !self.kind.contains_key(s)) {
            return Err("unsupported exp configuration");
        }
        let input = self.edge(a)?;
        let out = self.slot();
        Ok(self.add(Box::new(
            crate::node::Q8Exp::new(b, out, input)?.with_table_slot(table),
        )))
    }
    #[cfg(feature = "legacy-research")]
    pub fn gelu_with_tables(
        &mut self,
        a: Slot,
        b: &Backend,
        ta: Slot,
        tb: Slot,
    ) -> Result<Slot, &'static str> {
        if b.num_variables() != 8 || [a, ta, tb].iter().any(|s| !self.kind.contains_key(s)) {
            return Err("unsupported gelu configuration");
        }
        let input = self.edge(a)?;
        let out = self.slot();
        Ok(self.add(Box::new(
            crate::node::Gelu::new(b, out, input)?.with_table_slots(ta, tb),
        )))
    }
    #[cfg(feature = "legacy-research")]
    pub fn gelu(&mut self, a: Slot, b: &Backend) -> Result<Slot, &'static str> {
        if b.num_variables() != 8 || !self.kind.contains_key(&a) {
            return Err("unsupported gelu configuration");
        }
        let input = self.edge(a)?;
        let out = self.slot();
        Ok(self.add(Box::new(crate::node::Gelu::new(b, out, input)?)))
    }
    fn ordered(mut self) -> Result<(Vec<Box<dyn Relation>>, Vec<(Slot, Slot)>), &'static str> {
        let mut count: HashMap<Slot, usize> = self.kind.keys().map(|&s| (s, 0)).collect();
        for n in self.nodes.iter().flatten() {
            for i in n.inputs() {
                *count.get_mut(&i).ok_or("unknown input")? += 1;
            }
        }
        let mut sorted = Vec::new();
        while sorted.len() < self.nodes.len() {
            let idx = self
                .nodes
                .iter()
                .position(|n| n.as_ref().is_some_and(|n| count[&n.output()] == 0))
                .ok_or("cycle")?;
            let n = self.nodes[idx].take().ok_or("node")?;
            count.remove(&n.output());
            for i in n.inputs() {
                *count.get_mut(&i).ok_or("input order")? -= 1;
            }
            sorted.push(n);
        }
        let ops: Vec<_> = sorted
            .iter()
            .filter(|n| n.kind() == NodeKind::Op)
            .map(|n| n.output())
            .collect();
        let links = ops.windows(2).map(|w| (w[0], w[1])).collect();
        Ok((sorted, links))
    }
    pub fn finish(self, root: Slot, merge: bool) -> Result<c::Plan, &'static str> {
        let (nodes, links) = self.ordered()?;
        let p = c::Plan::new(nodes, root, links)?;
        if merge {
            p.with_claim_merging()
        } else {
            Ok(p)
        }
    }
    pub fn finish_multi(self, roots: Vec<Slot>, merge: bool) -> Result<c::Plan, &'static str> {
        let (nodes, links) = self.ordered()?;
        let p = c::Plan::new_multi(nodes, roots, links)?;
        if merge {
            p.with_claim_merging()
        } else {
            Ok(p)
        }
    }
    pub fn finish_numeric(
        self,
        root: Slot,
        spec: &crate::numeric::contract::CompiledSpec,
    ) -> Result<c::Plan, &'static str> {
        let (nodes, links) = self.ordered()?;
        c::Plan::new_numeric_experimental_with_merging(nodes, root, links, spec)
    }
}
impl Default for Builder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod data_identity_tests {
    use super::*;

    #[test]
    fn repeated_uses_have_distinct_ports_and_shared_data() {
        use crate::port::ComputeRole;
        let mut builder = Builder::new();
        let x = builder.terminal();
        let y = builder.terminal();
        let a = builder.add_op(x, y).unwrap();
        let out = builder.add_op(a, a).unwrap();
        let plan = builder.finish(out, false).unwrap();
        let graph = plan.proof_graph_layout().unwrap();
        let bindings: Vec<_> = graph.numeric_bindings().collect();
        let reads: Vec<_> = bindings
            .iter()
            .filter(|b| b.role == ComputeRole::Read && graph.port(b.op_port).unwrap().node.0 == 0)
            .collect();
        assert_eq!(reads.len(), 2);
        assert_ne!(reads[0].op_port, reads[1].op_port);
        assert_eq!(reads[0].data, reads[1].data);
    }
    #[test]
    fn same_operator_output_uses_one_virtual_value() {
        let mut builder = Builder::new();
        let x = builder.terminal();
        let y = builder.terminal();
        let a = builder.add_op(x, y).unwrap();
        let first = builder.edge(a).unwrap();
        let second = builder.edge(a).unwrap();
        assert_eq!(first, second);
        let other = builder.add_op(x, y).unwrap();
        assert_ne!(first, builder.edge(other).unwrap());
        let _consumer = builder.add_op(a, a).unwrap();
        assert_eq!(builder.virtual_outputs.len(), 2);
    }
}
