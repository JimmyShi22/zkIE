use super::*;
fn terminal(
    g: &mut Builder,
    m: &mut BTreeMap<String, Slot>,
    name: String,
    is_static: bool,
) -> Slot {
    let s = if is_static {
        g.static_terminal()
    } else {
        g.terminal()
    };
    m.insert(name, s);
    s
}
fn row_value(
    g: &mut Builder,
    m: &mut BTreeMap<String, Slot>,
    name: &str,
    features: u8,
) -> Result<Slot, &'static str> {
    let mut x = terminal(g, m, name.into(), false);
    for bit in 0..features {
        x = g.broadcast(x, bit, false)?;
    }
    Ok(x)
}
pub fn build(
    layout: Layout,
    kind: Kind,
    config: Config,
    spec: Option<&CompiledSpec>,
) -> Result<Built, &'static str> {
    if let Kind::Output(i) = kind {
        if i >= layout.chunks {
            return Err("chunk");
        }
    }
    let mut g = Builder::new();
    let mut slots = BTreeMap::new();
    let chunks: Vec<Slot> = match kind {
        Kind::Mean | Kind::Scale => (0..layout.chunks)
            .map(|i| terminal(&mut g, &mut slots, format!("x{i}"), false))
            .collect(),
        Kind::Output(i) => vec![terminal(&mut g, &mut slots, format!("x{i}"), false)],
    };
    let a = row_value(&mut g, &mut slots, "a", layout.feature_bits)?;
    let root = match kind {
        Kind::Mean => {
            let mut total = None;
            for mut x in chunks {
                for bit in 0..layout.feature_bits {
                    x = g.sum(x, bit)?;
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
            g.sub(mean, a)?
        }
        Kind::Scale => {
            let mut total = None;
            for x in chunks {
                let d = g.sub(x, a)?;
                let mut sq = g.mul(d, d)?;
                for bit in 0..layout.feature_bits {
                    sq = g.sum(sq, bit)?;
                }
                total = Some(match total {
                    Some(v) => g.add_op(v, sq)?,
                    None => sq,
                });
            }
            let e = terminal(&mut g, &mut slots, "epsilon".into(), true);
            let q = g.add_op(total.ok_or("chunks")?, e)?;
            let r = g.sqrt(q)?;
            let one = terminal(&mut g, &mut slots, "one".into(), true);
            let rp = g.add_op(r, one)?;
            let min = terminal(&mut g, &mut slots, "lmin".into(), true);
            let l = g.max(rp, min)?;
            let t = terminal(&mut g, &mut slots, "target".into(), true);
            let expected = g.floor_div(t, l)?;
            let b = row_value(&mut g, &mut slots, "b", layout.feature_bits)?;
            g.sub(expected, b)?
        }
        Kind::Output(i) => {
            let b = row_value(&mut g, &mut slots, "b", layout.feature_bits)?;
            let delta = g.sub(chunks[0], a)?;
            let n = g.mul(delta, b)?;
            let floor_config = config.floor;
            let z = g.floor_div_const(n, floor_config)?;
            let gamma = terminal(&mut g, &mut slots, format!("gamma{i}"), true);
            let beta = terminal(&mut g, &mut slots, format!("beta{i}"), true);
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
