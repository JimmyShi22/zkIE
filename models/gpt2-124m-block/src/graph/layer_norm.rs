//! LayerNorm graph and frozen numerical specification.
use crate::{
    config::{b_width, input_min, input_width, output_limit},
    graph::{self, Kind, Layout},
    Config,
};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use zkie_core::pcs::whir::{Commitment, Parameters};
use zkie_graph::node::config::{FrozenNodeConfigs, NodeConfig, Parameter};
use zkie_graph::numeric::contract::{
    CompiledSpec, Conversion, ErrorBudget, NumericPort, ProofDagId, Rounding,
};
use zkie_graph::{numeric::bounds::Bound, plan::execution::Slot};
pub(crate) fn spec(
    layout: Layout,
    config: Config,
    params: Parameters,
    kind: Kind,
    roots: &BTreeMap<String, Commitment>,
    values: &BTreeMap<String, Vec<i64>>,
    virtual_inputs: bool,
) -> Result<CompiledSpec, &'static str> {
    let built = graph::build_with_input_mode(layout, kind, config, None, virtual_inputs)?;
    let mut bounds = HashMap::<Slot, Bound>::new();
    for (name, slot) in &built.slots {
        let bound = if name.starts_with('x') && kind.is_row_domain() {
            let lo = i128::from(input_min(config));
            let hi = -lo - 1;
            let f = layout.features_per_chunk as i128;
            if kind == Kind::MeanRows {
                Bound {
                    lo: lo * f,
                    hi: hi * f,
                    frac: config.fx as u8,
                }
            } else {
                Bound {
                    lo: 0,
                    hi: (hi - lo) * (hi - lo) * f,
                    frac: (2 * config.fx) as u8,
                }
            }
        } else if name.starts_with('x') || name == "a" {
            Bound {
                lo: input_min(config) as i128,
                hi: (-input_min(config) - 1) as i128,
                frac: config.fx as u8,
            }
        } else if name == "b" {
            Bound {
                lo: 0,
                hi: ((1i64 << b_width(config)) - 1) as i128,
                frac: config.fb as u8,
            }
        } else {
            let v = values.get(name).ok_or("static metadata")?;
            let frac = if name == "count" {
                0
            } else if name == "epsilon" {
                2 * config.fx
            } else if name == "target" {
                config.fx + config.fb
            } else if name.starts_with("gamma") {
                config.fg
            } else if name.starts_with("beta") {
                config.fy
            } else {
                config.fx
            } as u8;
            Bound {
                lo: *v.iter().min().ok_or("empty")? as i128,
                hi: *v.iter().max().ok_or("empty")? as i128,
                frac,
            }
        };
        bounds.insert(*slot, bound);
    }
    for (out, ins, _) in built.plan.numeric_nodes()? {
        if ins.is_empty() {
            if !bounds.contains_key(&out) {
                return Err("terminal metadata");
            }
            continue;
        }
        let b = ins
            .iter()
            .map(|s| bounds.get(s).copied().ok_or("bound"))
            .collect::<Result<Vec<_>, _>>()?;
        bounds.insert(out, built.plan.infer_numeric_bound(out, &b)?);
    }
    let fixed = |b: Bound| Parameter::Fixed {
        total_bits: 62,
        fraction_bits: b.frac,
        min: b.lo as i64,
        max: b.hi as i64,
        rounding: Rounding::Exact,
    };
    let mut ns = Vec::new();
    for (slot, ins, version) in built.plan.numeric_nodes()? {
        let mut ps = vec![(
            "output".to_string(),
            fixed(*bounds.get(&slot).ok_or("bound")?),
        )];
        for (i, s) in ins.iter().enumerate() {
            ps.push((format!("input-{i}"), fixed(*bounds.get(s).ok_or("bound")?)));
        }
        if slot == built.root {
            let c = config;
            for (name, value) in [
                ("tokens", layout.tokens as u64),
                ("features", layout.features_per_chunk as u64),
                ("fx", c.fx as u64),
                ("fg", c.fg as u64),
                ("fb", c.fb as u64),
                ("fy", c.fy as u64),
                ("k", c.k as u64),
                ("requantization", c.requantization as u64),
                ("epsilon", c.epsilon as u64),
                ("target", c.target as u64),
                ("lmin", c.l_min as u64),
            ] {
                ps.push((name.into(), Parameter::Unsigned(value)));
            }
        }
        ns.push(NodeConfig {
            instance: slot.0 as u64,
            relation: String::from_utf8(version.to_vec()).map_err(|_| "version")?,
            parameters: ps,
        });
    }
    let node_configs = FrozenNodeConfigs::compile(ns).map_err(|_| "configs")?;
    let mut ports = Vec::new();
    for (node, port, slot) in built.plan.numeric_port_slots()? {
        let b = *bounds.get(&slot).ok_or("port")?;
        let name = built
            .slots
            .iter()
            .find(|(_, value)| **value == slot)
            .map(|(name, _)| name.as_str());
        let shape = match name {
            Some("a" | "b") => vec![layout.tokens as u64],
            Some(n) if n.starts_with("gamma") || n.starts_with("beta") => {
                vec![layout.features_per_chunk as u64]
            }
            _ if kind.is_row_domain() => vec![layout.tokens as u64],
            _ => vec![layout.tokens as u64, layout.features_per_chunk as u64],
        };
        ports.push(NumericPort {
            node,
            port,
            shape: shape.clone(),
            valid_shape: shape,
            encoding: "mle-feature-lsb".into(),
            min: b.lo as i64,
            max: b.hi as i64,
            total_bits: 62,
            fraction_bits: b.frac,
            zero_point: 0,
            rounding: Rounding::Exact,
            conversion: Conversion::Identity,
            budget: ErrorBudget {
                reference: "native FP32 quality".into(),
                metric: "absolute".into(),
                aggregation: "item".into(),
                domain: format!("bounded Q{} layer norm", config.fx),
                numerator: 1,
                denominator: 1,
                worst_case: false,
            },
            evidence: "static bounds and authenticated runtime inputs".into(),
        });
    }
    let mut static_commitments = b"tensor-static-roots-v1".to_vec();
    for name in built.slots.keys().filter(|name| {
        values.contains_key(*name)
            && !zkie_graph::node::op_node::layer_norm::is_public_constant(name)
    }) {
        let r = roots.get(name).ok_or("static root")?;
        let bytes = bincode::serialize(r).map_err(|_| "root")?;
        static_commitments.extend((name.len() as u64).to_le_bytes());
        static_commitments.extend(name.as_bytes());
        static_commitments.extend((bytes.len() as u64).to_le_bytes());
        static_commitments.extend(bytes);
    }
    let mut model = b"gpt2-layer-norm-tensor-op-v4-native".to_vec();
    model.extend(zkie_graph::node::op_node::layer_norm::topology()?);
    model.extend(graph::op_with_input_mode(layout, config, virtual_inputs)?.canonical_port_specs());
    for n in [
        params.version as u64,
        params.num_variables as u64,
        params.security_bits as u64,
        params.pow_bits as u64,
        layout.tokens as u64,
    ] {
        model.extend(n.to_le_bytes());
    }
    let c = config;
    let rules=format!("kind={kind:?};tokens={};features={};N={};fx={};fg={};fb={};fy={};k={};E={};T={};Lmin={};input-width={};B-width={};output-limit={};requantization={:?};native-row-feature-roots-v2",layout.tokens,layout.features_per_chunk,layout.features_per_chunk*layout.chunks,c.fx,c.fg,c.fb,c.fy,c.k,c.epsilon,c.target,c.l_min,input_width(c),b_width(c),output_limit(c),c.requantization).into_bytes();
    let mut spec = CompiledSpec {
        shape_authority: None,
        approved_graph: built.plan.topology_bytes()?,
        model,
        relation_versions: built.plan.relation_versions()?,
        static_commitments,
        rules,
        node_configs,
        data_nodes: built.plan.data_specs(&ports)?,
        ports,
    };
    built
        .plan
        .proof_graph_layout()?
        .freeze_data_shapes(&mut spec)
        .map_err(|_| "ln numeric shapes")?;
    Ok(spec)
}
pub(crate) fn dag(specs: &[CompiledSpec]) -> Result<ProofDagId, &'static str> {
    let mut h = Sha256::new();
    h.update(b"gpt2-layer-norm-tensor-op-v4-native");
    h.update(zkie_graph::node::op_node::layer_norm::topology()?);
    for s in specs {
        h.update(s.id().map_err(|_| "spec")?.0);
    }
    Ok(ProofDagId(h.finalize().into()))
}

use zkie_graph::node::op_node::layer_norm::Built;
pub fn op(
    layout: Layout,
    config: Config,
) -> Result<zkie_graph::node::op_node::layer_norm::LayerNorm, &'static str> {
    let features = layout
        .chunks
        .checked_mul(layout.features_per_chunk)
        .ok_or("feature shape")?;
    crate::config::validate_layer_norm(config, features)?;
    let floor = crate::config::floor_config(config)?;
    let mean = zkie_core::protocols::division::constant_divisor::Config::for_signed_mean(
        crate::config::input_width(config),
        u32::try_from(features).map_err(|_| "mean divisor")?,
    )?;
    zkie_graph::node::op_node::layer_norm::LayerNorm::new(
        layout,
        zkie_graph::node::op_node::layer_norm::Config {
            ports: {
                use zkie_graph::node::op_node::layer_norm::{
                    PortBudget, PortPrecision, PortPrecisions,
                };
                let budget = PortBudget {
                    reference: "fixed-point design",
                    metric: "absolute",
                    aggregation: "element",
                    domain: "bounded inputs",
                    numerator: 1,
                    denominator: 1,
                    worst_case: false,
                };
                let w = 4096i64 << (config.fg - 8);
                let input = PortPrecision {
                    fraction_bits: config.fx as u8,
                    total_bits: crate::config::input_width(config),
                    min: crate::config::input_min(config),
                    max: -crate::config::input_min(config) - 1,
                    zero_point: 0,
                    budget,
                };
                let beta = PortPrecision {
                    fraction_bits: config.fy as u8,
                    total_bits: 62,
                    min: -w,
                    max: w,
                    zero_point: 0,
                    budget,
                };
                PortPrecisions {
                    x: input,
                    a: input,
                    b: PortPrecision {
                        fraction_bits: config.fb as u8,
                        total_bits: 62,
                        min: 0,
                        max: (1i64 << crate::config::b_width(config)) - 1,
                        zero_point: 0,
                        budget,
                    },
                    gamma: PortPrecision {
                        fraction_bits: config.fg as u8,
                        ..beta
                    },
                    beta,
                    y: PortPrecision {
                        fraction_bits: config.fy as u8,
                        total_bits: 62,
                        min: -crate::config::output_limit(config),
                        max: crate::config::output_limit(config),
                        zero_point: 0,
                        budget,
                    },
                }
            },
            floor,
            mean,
            sqrt_bits: config.sqrt_bits,
            epsilon: config.epsilon,
            target: config.target,
            l_min: config.l_min,
        },
    )
}
pub fn build(
    layout: Layout,
    kind: Kind,
    config: Config,
    spec: Option<&CompiledSpec>,
) -> Result<Built, &'static str> {
    op(layout, config)?.plan(kind, spec)
}
pub(crate) fn op_with_input_mode(
    layout: Layout,
    config: Config,
    virtual_inputs: bool,
) -> Result<zkie_graph::node::op_node::layer_norm::LayerNorm, &'static str> {
    let op = op(layout, config)?;
    Ok(if virtual_inputs {
        op.with_virtual_inputs()
    } else {
        op
    })
}
pub(crate) fn build_with_input_mode(
    layout: Layout,
    kind: Kind,
    config: Config,
    spec: Option<&CompiledSpec>,
    virtual_inputs: bool,
) -> Result<Built, &'static str> {
    op_with_input_mode(layout, config, virtual_inputs)?.plan(kind, spec)
}

#[cfg(test)]
mod static_max_tests {
    use super::*;
    #[test]
    fn epsilon_selects_static_max_path_and_fallback() {
        use zkie_graph::node::op_node::layer_norm::Kind;
        for config in [crate::config::q12_config(), crate::config::ln2_q12_config()] {
            let layout = Layout::new(64, 768).unwrap();
            let operator = op(layout, config).unwrap();
            assert!(!operator
                .plan(Kind::Scale, None)
                .unwrap()
                .slots
                .contains_key("lmin"));
            let mut fallback = config;
            fallback.l_min = 1024;
            let operator = op(layout, fallback).unwrap();
            assert!(operator
                .plan(Kind::Scale, None)
                .unwrap()
                .slots
                .contains_key("lmin"));
        }
    }
}
