use super::*;
fn terminal(
    g: &mut Builder,
    m: &mut BTreeMap<String, Slot>,
    name: String,
    is_static: bool,
    virtual_input: bool,
) -> Slot {
    let s = if is_static {
        g.static_terminal()
    } else if virtual_input {
        g.deferred_terminal()
    } else {
        g.terminal()
    };
    m.insert(name, s);
    s
}
fn public_value(g: &mut Builder, m: &mut BTreeMap<String, Slot>, name: &str, value: u64) -> Slot {
    let slot = g.public_constant(zkie_core::pcs::whir::Scalar::new(value));
    m.insert(name.into(), slot);
    slot
}
fn row_value(
    g: &mut Builder,
    m: &mut BTreeMap<String, Slot>,
    name: &str,
    layout: Layout,
) -> Result<Slot, &'static str> {
    let row_bits = layout.tokens.trailing_zeros() as usize;
    let input = g.native_terminal(row_bits, false)?;
    m.insert(name.into(), input);
    let feature_bits = layout.feature_bits as usize;
    g.native_broadcast(
        input,
        feature_bits + row_bits,
        (feature_bits..feature_bits + row_bits).collect(),
    )
}
fn feature_value(
    g: &mut Builder,
    m: &mut BTreeMap<String, Slot>,
    name: String,
    layout: Layout,
) -> Result<Slot, &'static str> {
    let feature_bits = layout.feature_bits as usize;
    let row_bits = layout.tokens.trailing_zeros() as usize;
    let input = g.native_terminal(feature_bits, true)?;
    m.insert(name, input);
    g.native_broadcast(input, feature_bits + row_bits, (0..feature_bits).collect())
}
pub fn build(
    layout: Layout,
    kind: Kind,
    config: Config,
    spec: Option<&CompiledSpec>,
) -> Result<Built, &'static str> {
    build_mode(layout, kind, config, spec, false)
}
pub(super) fn build_mode(
    layout: Layout,
    kind: Kind,
    config: Config,
    spec: Option<&CompiledSpec>,
    virtual_inputs: bool,
) -> Result<Built, &'static str> {
    if let Kind::Output(i) | Kind::Squares(i) = kind {
        if i >= layout.chunks {
            return Err("chunk");
        }
    }
    let mut g = Builder::new();
    let mut slots = BTreeMap::new();
    let chunks: Vec<Slot> = match kind {
        Kind::Mean | Kind::Scale | Kind::MeanRows | Kind::ScaleRows => (0..layout.chunks)
            .map(|i| terminal(&mut g, &mut slots, format!("x{i}"), false, virtual_inputs))
            .collect(),
        Kind::Output(i) | Kind::Squares(i) => vec![terminal(
            &mut g,
            &mut slots,
            format!("x{i}"),
            false,
            virtual_inputs,
        )],
    };
    let a = if kind == Kind::ScaleRows {
        None
    } else if kind == Kind::MeanRows {
        let s = g.native_terminal(layout.tokens.trailing_zeros() as usize, false)?;
        slots.insert("a".into(), s);
        Some(s)
    } else {
        Some(row_value(&mut g, &mut slots, "a", layout)?)
    };
    let root = match kind {
        Kind::Mean | Kind::MeanRows => {
            let mut total = None;
            for mut x in chunks {
                if kind == Kind::Mean {
                    for bit in 0..layout.feature_bits {
                        x = g.sum(x, bit)?;
                    }
                }
                total = Some(match total {
                    Some(v) => g.add_op(v, x)?,
                    None => x,
                });
            }
            if config.mean.divisor as usize != layout.chunks * layout.features_per_chunk {
                return Err("mean divisor");
            }
            let mean = g.floor_divisor(total.ok_or("chunks")?, config.mean)?;
            g.sub(mean, a.ok_or("mean input")?)?
        }
        Kind::Scale | Kind::ScaleRows => {
            let mut total = None;
            for x in chunks {
                let mut sq = x;
                if kind == Kind::Scale {
                    let d = g.sub(x, a.ok_or("scale input")?)?;
                    sq = g.mul(d, d)?;
                    for bit in 0..layout.feature_bits {
                        sq = g.sum(sq, bit)?;
                    }
                }
                total = Some(match total {
                    Some(v) => g.add_op(v, sq)?,
                    None => sq,
                });
            }
            let e = public_value(&mut g, &mut slots, "epsilon", config.epsilon as u64);
            let q = g.add_op(total.ok_or("chunks")?, e)?;
            let r = g.sqrt_with_bits(q, config.sqrt_bits)?;
            let one = public_value(&mut g, &mut slots, "one", 1);
            let rp = g.add_op(r, one)?;
            let l = if lower_max_is_redundant(layout, config) {
                rp
            } else {
                let min = public_value(&mut g, &mut slots, "lmin", config.l_min as u64);
                g.max(rp, min)?
            };
            let t = public_value(&mut g, &mut slots, "target", config.target as u64);
            let expected = g.floor_div_with_bits(t, l, config.sqrt_bits / 2)?;
            let b = if kind == Kind::ScaleRows {
                let s = g.native_terminal(layout.tokens.trailing_zeros() as usize, false)?;
                slots.insert("b".into(), s);
                s
            } else {
                row_value(&mut g, &mut slots, "b", layout)?
            };
            g.sub(expected, b)?
        }
        Kind::Squares(_) => {
            let d = g.sub(chunks[0], a.ok_or("square mean")?)?;
            let mut square = g.mul(d, d)?;
            for bit in 0..layout.feature_bits {
                square = g.sum(square, bit)?;
            }
            square
        }
        Kind::Output(i) => {
            let b = row_value(&mut g, &mut slots, "b", layout)?;
            let delta = g.sub(chunks[0], a.ok_or("output mean")?)?;
            let n = g.mul(delta, b)?;
            let floor_config = config.floor;
            let z = g.floor_div_const(n, floor_config)?;
            let gamma = feature_value(&mut g, &mut slots, format!("gamma{i}"), layout)?;
            let beta = feature_value(&mut g, &mut slots, format!("beta{i}"), layout)?;
            let prod = g.mul(z, gamma)?;
            let y = g.floor_div_const(prod, floor_config)?;
            g.add_op(y, beta)?
        }
    };
    let plan = match spec {
        Some(s) => g.finish_numeric(root, s)?,
        None => g.finish(root, true)?,
    };
    Ok(Built { plan, slots, root })
}

/// Static producer-contract implication, never a sampled range. Input and A
/// ports are authenticated by the enclosing numeric graph/public terminal.
pub(super) fn lower_max_is_redundant(layout: Layout, config: Config) -> bool {
    let d = (i128::from(config.ports.x.max) - i128::from(config.ports.a.min))
        .unsigned_abs()
        .max((i128::from(config.ports.x.min) - i128::from(config.ports.a.max)).unsigned_abs());
    let n = (layout.chunks * layout.features_per_chunk) as u128;
    let Some(total) = d
        .checked_mul(d)
        .and_then(|v| v.checked_mul(n))
        .and_then(|v| v.checked_add(config.epsilon))
    else {
        return false;
    };
    let center = ((1u128 << 64) - (1u128 << 32)) / 2;
    if total > center || config.epsilon == 0 {
        return false;
    }
    // isqrt(epsilon)+1 >= l_min iff epsilon >= (l_min-1)^2.
    config
        .l_min
        .checked_sub(1)
        .and_then(|v| v.checked_mul(v))
        .is_some_and(|minimum| config.epsilon >= minimum)
}
