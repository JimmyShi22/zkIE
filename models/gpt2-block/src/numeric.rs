//! Fixed Q8 numerical research only: no proof, proof DAG or approved Model.
use std::time::Instant;

const Q: i128 = 256;
const LIMIT: i128 = 1 << 30;
const GELU: [i128; 17] = [
    0, 0, -1, -3, -6, -14, -41, -39, 0, 89, 215, 370, 506, 637, 767, 896, 1024,
];

fn div_rne(n: i128, d: i128) -> Result<i128, &'static str> {
    if d <= 0 {
        return Err("nonpositive divisor");
    }
    let sign = if n < 0 { -1 } else { 1 };
    let a = n.checked_abs().ok_or("absolute overflow")?;
    let q = a / d;
    let r = a % d;
    let twice = r.checked_mul(2).ok_or("round overflow")?;
    Ok(sign * (q + i128::from(twice > d || (twice == d && q % 2 == 1))))
}
/// An integer division and its signed truncation remainder, before RNE.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoundWitness {
    pub operation: &'static str,
    pub numerator: i128,
    pub denominator: i128,
    pub truncated: i128,
    pub remainder: i128,
    pub rounded: i128,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SqrtWitness {
    pub operation: &'static str,
    pub radicand: i128,
    pub root: i128,
}
fn round_witness(
    n: i128,
    d: i128,
    operation: &'static str,
    w: &mut Vec<RoundWitness>,
) -> Result<i128, &'static str> {
    let rounded = div_rne(n, d)?;
    w.push(RoundWitness {
        operation,
        numerator: n,
        denominator: d,
        truncated: n / d,
        remainder: n % d,
        rounded,
    });
    Ok(rounded)
}
fn sqrt(n: i128) -> Result<i128, &'static str> {
    if n < 0 {
        return Err("negative square root");
    }
    let mut lo = 0i128;
    let mut hi = 1i128 << 48;
    while lo + 1 < hi {
        let m = (lo + hi) / 2;
        if m * m <= n {
            lo = m
        } else {
            hi = m
        }
    }
    Ok(lo)
}
fn checked(x: i128) -> Result<i128, &'static str> {
    if x.abs() > LIMIT {
        Err("numerical bound")
    } else {
        Ok(x)
    }
}
fn linear(
    x: &[Vec<i128>],
    w: &[Vec<i128>],
    b: &[i128],
    rounds: &mut Vec<RoundWitness>,
) -> Result<Vec<Vec<i128>>, &'static str> {
    x.iter()
        .map(|row| {
            w.iter()
                .zip(b)
                .map(|(wr, &bias)| {
                    if wr.len() != row.len() {
                        return Err("linear shape");
                    }
                    checked(
                        round_witness(
                            row.iter().zip(wr).map(|(a, b)| a * b).sum(),
                            Q,
                            "linear",
                            rounds,
                        )? + bias,
                    )
                })
                .collect()
        })
        .collect()
}
fn layernorm(
    x: &[Vec<i128>],
    gamma: &[i128],
    beta: &[i128],
    rounds: &mut Vec<RoundWitness>,
    roots: &mut Vec<SqrtWitness>,
) -> Result<Vec<Vec<i128>>, &'static str> {
    x.iter()
        .map(|r| {
            if r.is_empty() || r.len() != gamma.len() || r.len() != beta.len() {
                return Err("layernorm shape");
            }
            let mean = round_witness(r.iter().sum(), r.len() as i128, "layernorm-mean", rounds)?;
            let var = round_witness(
                r.iter().map(|v| (v - mean) * (v - mean)).sum(),
                r.len() as i128,
                "layernorm-variance",
                rounds,
            )?;
            let sd = sqrt(var + 256)?;
            roots.push(SqrtWitness {
                operation: "layernorm-sqrt",
                radicand: var + 256,
                root: sd,
            });
            r.iter()
                .enumerate()
                .map(|(i, v)| {
                    let normalized =
                        round_witness((v - mean) * Q, sd, "layernorm-normalize", rounds)?;
                    checked(
                        round_witness(normalized * gamma[i], Q, "layernorm-affine", rounds)?
                            + beta[i],
                    )
                })
                .collect()
        })
        .collect()
}
fn add(a: &[Vec<i128>], b: &[Vec<i128>]) -> Result<Vec<Vec<i128>>, &'static str> {
    if a.len() != b.len() {
        return Err("add shape");
    }
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            if x.len() != y.len() {
                return Err("add shape");
            }
            x.iter().zip(y).map(|(u, v)| checked(u + v)).collect()
        })
        .collect()
}
fn gelu(v: i128, rounds: &mut Vec<RoundWitness>) -> Result<i128, &'static str> {
    if v <= -1024 {
        return Ok(0);
    }
    if v >= 1024 {
        return Ok(v);
    }
    let shifted = v + 1024;
    let i = (shifted / 128) as usize;
    let rem = shifted % 128;
    round_witness(
        GELU[i] * (128 - rem) + GELU[i + 1] * rem,
        128,
        "gelu-interpolation",
        rounds,
    )
}
fn exp_table() -> Result<Vec<i128>, &'static str> {
    let mut t = vec![65536];
    for i in 1..=128 {
        t.push(div_rne(t[i - 1] * 61566, 65536)?);
    }
    Ok(t)
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttentionRowWitness {
    pub head: usize,
    pub token: usize,
    pub scores: Vec<i128>,
    pub maximum: i128,
    pub terms: Vec<i128>,
    pub probabilities: Vec<i128>,
}
fn softmax(
    scores: &[i128],
    table: &[i128],
    rounds: &mut Vec<RoundWitness>,
) -> Result<(i128, Vec<i128>, Vec<i128>), &'static str> {
    let c = *scores.iter().max().ok_or("empty scores")?;
    let terms: Vec<i128> = scores
        .iter()
        .map(|v| {
            let distance = c - v;
            if distance > 2048 {
                Ok(0)
            } else {
                let index = round_witness(distance, 16, "exp-grid", rounds)? as usize;
                Ok(table[index])
            }
        })
        .collect::<Result<_, &str>>()?;
    let total: i128 = terms.iter().sum();
    let probabilities = terms
        .iter()
        .map(|v| round_witness(v * Q, total, "softmax-division", rounds))
        .collect::<Result<_, _>>()?;
    Ok((c, terms, probabilities))
}
fn mat(n: usize, m: usize, rng: &mut Rng) -> Vec<Vec<i128>> {
    (0..n)
        .map(|_| (0..m).map(|_| rng.next()).collect())
        .collect()
}
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> i128 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 32) % 65) as i128 - 32
    }
}
#[derive(Debug)]
pub struct Trace {
    pub seed: u64,
    pub input: Vec<Vec<i128>>,
    pub stages: Vec<(&'static str, Vec<Vec<i128>>)>,
    pub nanos: Vec<(&'static str, u128)>,
    pub rounds: Vec<RoundWitness>,
    pub square_roots: Vec<SqrtWitness>,
    pub attention_rows: Vec<AttentionRowWitness>,
}
impl Trace {
    /// Checks these numerical inputs only. This is not an Engine request
    /// binding, proof, approved graph identity, or static-data commitment.
    pub fn matches_numeric_inputs(&self, seed: u64, input: &[Vec<i128>]) -> bool {
        self.seed == seed && self.input == input
    }
}
fn stage<T>(
    times: &mut Vec<(&'static str, u128)>,
    name: &'static str,
    f: impl FnOnce() -> Result<T, &'static str>,
) -> Result<T, &'static str> {
    let t = Instant::now();
    let v = f()?;
    times.push((name, t.elapsed().as_nanos()));
    Ok(v)
}
/// Experimental parameters: sequence 3, hidden 4, 2 heads, expansion 16.
/// Generated integers and all intermediate calculations are deterministic.
pub fn run(seed: u64) -> Result<Trace, &'static str> {
    run_internal(seed, None)
}
/// The random seed fixes the weights; an explicit Q8 input must have
/// shape 3 x 4 and each integer component in [-32,32].
pub fn run_with_input(seed: u64, input: &[Vec<i128>]) -> Result<Trace, &'static str> {
    run_internal(seed, Some(input))
}
fn run_internal(seed: u64, input: Option<&[Vec<i128>]>) -> Result<Trace, &'static str> {
    let (seq, d, heads, ff) = (3, 4, 2, 16);
    let mut rng = Rng(seed);
    let generated = mat(seq, d, &mut rng);
    let x = if let Some(x) = input {
        if x.len() != seq
            || x.iter()
                .any(|r| r.len() != d || r.iter().any(|&v| !(-32..=32).contains(&v)))
        {
            return Err("input shape or range");
        }
        x.to_vec()
    } else {
        generated
    };
    let wq = mat(d, d, &mut rng);
    let wk = mat(d, d, &mut rng);
    let wv = mat(d, d, &mut rng);
    let wo = mat(d, d, &mut rng);
    let w1 = mat(ff, d, &mut rng);
    let w2 = mat(d, ff, &mut rng);
    let g1: Vec<_> = (0..d).map(|_| Q + rng.next()).collect();
    let n1: Vec<_> = (0..d).map(|_| rng.next()).collect();
    let g2: Vec<_> = (0..d).map(|_| Q + rng.next()).collect();
    let n2: Vec<_> = (0..d).map(|_| rng.next()).collect();
    let bq: Vec<_> = (0..d).map(|_| rng.next()).collect();
    let bk: Vec<_> = (0..d).map(|_| rng.next()).collect();
    let bv: Vec<_> = (0..d).map(|_| rng.next()).collect();
    let bo: Vec<_> = (0..d).map(|_| rng.next()).collect();
    let bf: Vec<_> = (0..ff).map(|_| rng.next()).collect();
    let b2: Vec<_> = (0..d).map(|_| rng.next()).collect();
    let mut times = Vec::new();
    let mut stages = Vec::new();
    let mut rounds = Vec::new();
    let mut square_roots = Vec::new();
    let mut attention_rows = Vec::new();
    let request_input = x.clone();

    // A compute-only dataflow graph: these edges describe the integer forward
    // dependencies. It is not an approved proof DAG or claim closure check.
    use zkie_graph::{Direction, Edge, EdgeKind, Graph, NodeKind, Port};
    let mut graph = Graph::default();
    let data: Vec<_> = (0..13).map(|_| graph.add_node(NodeKind::Data)).collect();
    let ops: Vec<_> = (0..10).map(|_| graph.add_node(NodeKind::Op)).collect();
    let dependencies: Vec<(Vec<usize>, Vec<usize>)> = vec![
        (vec![0], vec![1]),
        (vec![1], vec![2, 3, 4]),
        (vec![2, 3, 4], vec![5]),
        (vec![5], vec![6]),
        (vec![0, 6], vec![7]),
        (vec![7], vec![8]),
        (vec![8], vec![9]),
        (vec![9], vec![10]),
        (vec![10], vec![11]),
        (vec![7, 11], vec![12]),
    ];
    let mut order = vec![data[0]];
    for (i, (inputs, outputs)) in dependencies.iter().enumerate() {
        order.push(ops[i]);
        for &index in inputs {
            let from = graph
                .add_port(Port {
                    node: data[index],
                    kind: EdgeKind::Claim,
                    direction: Direction::Output,
                })
                .map_err(|_| "graph port")?;
            let to = graph
                .add_port(Port {
                    node: ops[i],
                    kind: EdgeKind::Claim,
                    direction: Direction::Input,
                })
                .map_err(|_| "graph port")?;
            graph
                .add_edge(Edge {
                    from,
                    to,
                    kind: EdgeKind::Claim,
                })
                .map_err(|_| "graph edge")?;
        }
        for &index in outputs {
            let from = graph
                .add_port(Port {
                    node: ops[i],
                    kind: EdgeKind::Claim,
                    direction: Direction::Output,
                })
                .map_err(|_| "graph port")?;
            let to = graph
                .add_port(Port {
                    node: data[index],
                    kind: EdgeKind::Claim,
                    direction: Direction::Input,
                })
                .map_err(|_| "graph port")?;
            graph
                .add_edge(Edge {
                    from,
                    to,
                    kind: EdgeKind::Claim,
                })
                .map_err(|_| "graph edge")?;
            order.push(data[index]);
        }
    }
    let mut slots: Vec<Option<Vec<Vec<i128>>>> = vec![None; 13];
    slots[0] = Some(x);
    let table = exp_table()?;
    zkie_engine::scheduler::serial::execute(
        &graph,
        &order,
        |id, kind| -> Result<(), &'static str> {
            if kind == NodeKind::Data {
                let index = data
                    .iter()
                    .position(|&node| node == id)
                    .ok_or("unknown data")?;
                return if slots[index].is_some() {
                    Ok(())
                } else {
                    Err("missing data")
                };
            }
            let op = ops
                .iter()
                .position(|&node| node == id)
                .ok_or("unknown operator")?;
            for &i in &dependencies[op].0 {
                if slots[i].is_none() {
                    return Err("missing input");
                }
            }
            let value = |i: usize| slots[i].as_ref().ok_or("missing input");
            let outputs: Vec<Vec<Vec<i128>>> = match op {
                0 => vec![stage(&mut times, "layernorm1", || {
                    layernorm(value(0)?, &g1, &n1, &mut rounds, &mut square_roots)
                })?],
                1 => stage(&mut times, "qkv", || {
                    Ok(vec![
                        linear(value(1)?, &wq, &bq, &mut rounds)?,
                        linear(value(1)?, &wk, &bk, &mut rounds)?,
                        linear(value(1)?, &wv, &bv, &mut rounds)?,
                    ])
                })?,
                2 => vec![stage(&mut times, "causal_attention", || {
                    let q = value(2)?;
                    let k = value(3)?;
                    let v = value(4)?;
                    let mut out = vec![vec![0; d]; seq];
                    let hd = d / heads;
                    let scale = sqrt((hd as i128) * Q * Q)?;
                    square_roots.push(SqrtWitness {
                        operation: "attention-scale",
                        radicand: (hd as i128) * Q * Q,
                        root: scale,
                    });
                    for h in 0..heads {
                        for i in 0..seq {
                            let mut scores = Vec::new();
                            for j in 0..=i {
                                let sum: i128 =
                                    (0..hd).map(|p| q[i][h * hd + p] * k[j][h * hd + p]).sum();
                                scores.push(round_witness(
                                    sum,
                                    scale,
                                    "attention-score",
                                    &mut rounds,
                                )?);
                            }
                            let (maximum, terms, probs) = softmax(&scores, &table, &mut rounds)?;
                            for p in 0..hd {
                                out[i][h * hd + p] = checked(round_witness(
                                    (0..=i).map(|j| probs[j] * v[j][h * hd + p]).sum(),
                                    Q,
                                    "attention-value",
                                    &mut rounds,
                                )?)?;
                            }
                            attention_rows.push(AttentionRowWitness {
                                head: h,
                                token: i,
                                scores,
                                maximum,
                                terms,
                                probabilities: probs,
                            });
                        }
                    }
                    Ok(out)
                })?],
                3 => vec![stage(&mut times, "output_projection", || {
                    linear(value(5)?, &wo, &bo, &mut rounds)
                })?],
                4 => vec![stage(&mut times, "residual1", || {
                    add(value(0)?, value(6)?)
                })?],
                5 => vec![stage(&mut times, "layernorm2", || {
                    layernorm(value(7)?, &g2, &n2, &mut rounds, &mut square_roots)
                })?],
                6 => vec![stage(&mut times, "expansion", || {
                    linear(value(8)?, &w1, &bf, &mut rounds)
                })?],
                7 => vec![stage(&mut times, "gelu", || {
                    value(9)?
                        .iter()
                        .map(|r| r.iter().map(|&v| gelu(v, &mut rounds)).collect())
                        .collect()
                })?],
                8 => vec![stage(&mut times, "mlp_projection", || {
                    linear(value(10)?, &w2, &b2, &mut rounds)
                })?],
                9 => vec![stage(&mut times, "residual2", || {
                    add(value(7)?, value(11)?)
                })?],
                _ => return Err("unknown operator"),
            };
            if outputs.len() != dependencies[op].1.len() {
                return Err("output count");
            }
            for (&slot, value) in dependencies[op].1.iter().zip(outputs) {
                if slots[slot].replace(value).is_some() {
                    return Err("duplicate output");
                }
            }
            Ok(())
        },
    )
    .map_err(|_| "compute graph")?;
    let names = [
        "input",
        "layernorm1",
        "q",
        "k",
        "v",
        "attention",
        "projection",
        "residual1",
        "layernorm2",
        "expansion",
        "gelu",
        "mlp_projection",
        "output",
    ];
    for (name, value) in names.into_iter().zip(slots) {
        stages.push((name, value.ok_or("missing output")?));
    }
    Ok(Trace {
        seed,
        input: request_input,
        stages,
        nanos: times,
        rounds,
        square_roots,
        attention_rows,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rne_sign_and_ties() {
        assert_eq!(div_rne(1, 2), Ok(0));
        assert_eq!(div_rne(3, 2), Ok(2));
        assert_eq!(div_rne(-3, 2), Ok(-2));
        assert!(div_rne(1, 0).is_err());
    }
    #[test]
    fn deterministic() {
        let a = run(7).unwrap();
        let b = run(7).unwrap();
        assert_eq!(a.stages, b.stages);
        assert_eq!(a.stages.last().unwrap().1.len(), 3);
    }
    #[test]
    fn explicit_input_is_checked() {
        assert!(run_with_input(7, &vec![vec![0; 4]; 3]).is_ok());
        assert!(run_with_input(7, &vec![vec![-32; 4]; 3]).is_ok());
        assert!(run_with_input(7, &vec![vec![32; 4]; 3]).is_ok());
        assert!(run_with_input(7, &vec![vec![33; 4]; 3]).is_err());
        assert!(run_with_input(7, &vec![vec![0; 4]; 2]).is_err());
    }
    #[test]
    fn softmax_is_causal_and_valid() {
        let table = exp_table().unwrap();
        assert_eq!(
            softmax(&[10], &table, &mut Vec::new()).unwrap().2,
            vec![256]
        );
        assert_eq!(
            softmax(&[0, 0], &table, &mut Vec::new()).unwrap().2,
            vec![128, 128]
        );
        assert_eq!(
            softmax(&[0, -2049], &table, &mut Vec::new()).unwrap().2,
            vec![256, 0]
        );
        assert!(softmax(&[], &table, &mut Vec::new()).is_err());
    }
    #[test]
    fn recorded_integer_witness_matches_numeric_inputs_and_is_consistent() {
        let input = vec![vec![1, -2, 3, -4]; 3];
        let trace = run_with_input(7, &input).unwrap();
        assert!(trace.matches_numeric_inputs(7, &input));
        assert!(!trace.matches_numeric_inputs(8, &input));
        let mut other = input.clone();
        other[0][0] += 1;
        assert!(!trace.matches_numeric_inputs(7, &other));
        assert!(!trace.rounds.is_empty());
        assert_eq!(trace.square_roots.len(), 7);
        assert_eq!(trace.attention_rows.len(), 6);
        for r in &trace.rounds {
            assert!(r.denominator > 0);
            assert_eq!(r.numerator, r.truncated * r.denominator + r.remainder);
            assert!(r.remainder.abs() < r.denominator);
            assert_eq!(r.rounded, div_rne(r.numerator, r.denominator).unwrap());
        }
        for r in &trace.square_roots {
            assert!(r.root * r.root <= r.radicand && (r.root + 1) * (r.root + 1) > r.radicand);
        }
        for row in &trace.attention_rows {
            assert_eq!(row.scores.len(), row.token + 1);
            assert_eq!(row.maximum, *row.scores.iter().max().unwrap());
            assert_eq!(row.terms.len(), row.scores.len());
            assert_eq!(row.probabilities.len(), row.scores.len());
        }
    }
    #[test]
    fn later_input_does_not_change_earlier_attention() {
        let a = vec![vec![0; 4]; 3];
        let mut b = a.clone();
        b[2] = vec![32, -32, 32, -32];
        let a = run_with_input(7, &a).unwrap();
        let b = run_with_input(7, &b).unwrap();
        let a = &a.stages.iter().find(|x| x.0 == "attention").unwrap().1;
        let b = &b.stages.iter().find(|x| x.0 == "attention").unwrap().1;
        assert_eq!(&a[..2], &b[..2]);
    }
}
