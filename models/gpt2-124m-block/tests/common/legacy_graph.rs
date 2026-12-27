//! Single-row-pair graphs over 256 lanes: each lane table packs 128 features
//! from each token. Six chunks cover all 768 features of both tokens.
use std::collections::HashMap;
use zkie_graph::{builder::Builder, plan::execution::Slot, plan::runtime::Plan};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphKind {
    Mean,
    Scale,
    Output(usize),
}
pub struct Built {
    pub plan: Plan,
    pub slots: HashMap<&'static str, Slot>,
    pub root: Slot,
}
const XN: [&str; 6] = ["x0", "x1", "x2", "x3", "x4", "x5"];
fn terminal(
    g: &mut Builder,
    m: &mut HashMap<&'static str, Slot>,
    name: &'static str,
    static_data: bool,
) -> Slot {
    let s = if static_data {
        g.static_terminal()
    } else {
        g.terminal()
    };
    m.insert(name, s);
    s
}
fn scalar_from_commit(g: &mut Builder, mut x: Slot) -> Result<Slot, &'static str> {
    for bit in 0..8 {
        x = g.broadcast(x, bit, false)?;
    }
    Ok(x)
}
fn shared(
    g: &mut Builder,
    m: &mut HashMap<&'static str, Slot>,
    n0: &'static str,
    n1: &'static str,
    mask0: Slot,
    mask1: Slot,
) -> Result<Slot, &'static str> {
    let a = terminal(g, m, n0, false);
    let b = terminal(g, m, n1, false);
    let a = scalar_from_commit(g, a)?;
    let b = scalar_from_commit(g, b)?;
    let a = g.mul(a, mask0)?;
    let b = g.mul(b, mask1)?;
    g.add_op(a, b)
}
pub fn build(kind: GraphKind) -> Result<Built, &'static str> {
    build_for_config(kind, None, archived_floor_config())
}
pub fn build_with_spec(
    kind: GraphKind,
    spec: Option<&zkie_graph::numeric::contract::CompiledSpec>,
) -> Result<Built, &'static str> {
    build_for_config(kind, spec, archived_floor_config())
}
pub fn build_for_config(
    kind: GraphKind,
    spec: Option<&zkie_graph::numeric::contract::CompiledSpec>,
    config: zkie_gpt2_124m_block::Config,
) -> Result<Built, &'static str> {
    if let GraphKind::Output(i) = kind {
        if i >= 6 {
            return Err("chunk");
        }
    }
    let mut g = Builder::new();
    let mut m = HashMap::new();
    let chunks: Vec<Slot> = match kind {
        GraphKind::Mean | GraphKind::Scale => XN
            .iter()
            .map(|n| terminal(&mut g, &mut m, n, false))
            .collect(),
        GraphKind::Output(i) => vec![terminal(&mut g, &mut m, XN[i], false)],
    };
    let mask0 = terminal(&mut g, &mut m, "mask0", true);
    let mask1 = terminal(&mut g, &mut m, "mask1", true);
    let a = shared(&mut g, &mut m, "a0", "a1", mask0, mask1)?;
    let root = match kind {
        GraphKind::Mean => {
            let mut total = None;
            for mut x in chunks {
                for bit in 0..7 {
                    x = g.sum(x, bit)?;
                }
                total = Some(match total {
                    Some(v) => g.add_op(v, x)?,
                    None => x,
                });
            }
            let count = terminal(&mut g, &mut m, "count", true);
            let expected = g.floor_div(total.ok_or("chunks")?, count)?;
            g.sub(expected, a)?
        }
        GraphKind::Scale => {
            let mut total = None;
            for x in chunks {
                let d = g.sub(x, a)?;
                let mut sq = g.mul(d, d)?;
                for bit in 0..7 {
                    sq = g.sum(sq, bit)?;
                }
                total = Some(match total {
                    Some(v) => g.add_op(v, sq)?,
                    None => sq,
                });
            }
            let e = terminal(&mut g, &mut m, "epsilon", true);
            let q = g.add_op(total.ok_or("chunks")?, e)?;
            let r = g.sqrt(q)?;
            let one = terminal(&mut g, &mut m, "one", true);
            let rp = g.add_op(r, one)?;
            let min = terminal(&mut g, &mut m, "lmin", true);
            let l = g.max(rp, min)?;
            let t = terminal(&mut g, &mut m, "target", true);
            let expected = g.floor_div(t, l)?;
            let b = shared(&mut g, &mut m, "b0", "b1", mask0, mask1)?;
            g.sub(expected, b)?
        }
        GraphKind::Output(_) => {
            let b = shared(&mut g, &mut m, "b0", "b1", mask0, mask1)?;
            let delta = g.sub(chunks[0], a)?;
            let n = g.mul(delta, b)?;
            let floor_config = zkie_gpt2_124m_block::config::floor_config(config)?;
            let z = g.floor_div_const(n, floor_config)?;
            let gamma = terminal(&mut g, &mut m, "gamma", true);
            let b = terminal(&mut g, &mut m, "beta", true);
            let prod = g.mul(z, gamma)?;
            let y = g.floor_div_const(prod, floor_config)?;
            g.add_op(y, b)?
        }
    };
    let plan = match spec {
        Some(s) => g.finish_numeric(root, s)?,
        None => g.finish(root, true)?,
    };
    Ok(Built {
        plan,
        slots: m,
        root,
    })
}

fn archived_floor_config() -> zkie_gpt2_124m_block::Config {
    let mut config = zkie_gpt2_124m_block::config::q8_config();
    config.requantization = zkie_core::protocols::division::constant_floor::Rounding::Floor;
    config
}
