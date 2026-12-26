//! Real T16 component proof including the backend-minimum row padding.
use std::{collections::HashMap, env, fs, process};
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::node::op_node::layer_norm::{
    reciprocal_instance::{Config, Frozen},
    reciprocal_tensor_commit, reciprocal_tensor_execute, reciprocal_tensor_plan,
    reciprocal_tensor_proof,
    reciprocal_tensor_sources::Source,
    reciprocal_tensor_witness, PortBudget, PortPrecision, PortPrecisions,
};
fn read(path: &str) -> Result<Vec<i64>, String> {
    let b = fs::read(path).map_err(|e| e.to_string())?;
    if b.len() % 8 != 0 {
        return Err("format".into());
    }
    Ok(b.chunks_exact(8)
        .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
        .collect())
}
fn drive<'a>(
    p: &zkie_graph::plan::execution::Program<zkie_graph::plan::runtime::State<'a>, &'static str>,
    s: &mut zkie_graph::plan::runtime::State<'a>,
    phase: zkie_graph::plan::execution::Phase,
) -> Result<(), &'static str> {
    zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
}
fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 6 {
        return Err("expected shift source gamma beta expected".into());
    }
    let shift: u8 = args[1].parse().map_err(|_| "shift")?;
    let (fx, fb, width, bmax) = match shift {
        12 => (12, 12, 16, 1295268),
        58 => (51, 19, 58, 165794422),
        _ => return Err("unsupported test fixture".into()),
    };
    let budget = PortBudget {
        reference: "experimental",
        metric: "absolute",
        aggregation: "element",
        domain: "bounded inputs",
        numerator: 1,
        denominator: 1,
        worst_case: false,
    };
    let port = |fraction_bits, total_bits, min, max| PortPrecision {
        fraction_bits,
        total_bits,
        min,
        max,
        zero_point: 0,
        budget,
    };
    let limit = 1i64 << (width - 1);
    let x = port(fx, width, -limit, limit - 1);
    let affine = port(12, 14, -(1 << 13), (1 << 13) - 1);
    let output = port(12, 21, -(1 << 20), (1 << 20) - 1);
    let cfg = Config {
        features: 768,
        ports: PortPrecisions {
            x,
            a: x,
            b: port(fb, 29, 1, bmax),
            gamma: affine,
            beta: affine,
            y: output,
        },
        normalized_fraction_bits: 12,
        normalized_total_bits: 18,
        limb_bits: 20,
        epsilon_numerator: 1,
        epsilon_denominator: 100000,
    };
    let frozen = Frozen::new(cfg).map_err(|e| e.to_string())?;
    let profile = frozen.profile().map_err(|e| e.to_string())?;
    if profile.product_shift != shift {
        return Err("profile shift".into());
    }

    let source = read(&args[2])?;
    let gamma = read(&args[3])?;
    let beta = read(&args[4])?;
    let expected = read(&args[5])?;
    let count = if shift == 12 { 17 } else { 10 };
    if source.len() != count * 16384
        || gamma.len() != 768
        || beta.len() != 768
        || expected.len() != 64 * 768
    {
        return Err("fixture shape".into());
    }
    let mut x = vec![0i64; 16 * 768];
    for row in 0..16 {
        for k in 0..3 {
            let t = if shift == 12 { 12 + k } else { k };
            x[row * 768 + k * 256..row * 768 + (k + 1) * 256]
                .copy_from_slice(&source[t * 16384 + row * 256..t * 16384 + (row + 1) * 256]);
        }
    }
    let w = reciprocal_tensor_witness::compute(&frozen, &x, &gamma, &beta, 16, 16)
        .map_err(|e| e.to_string())?;
    if w.output != expected[..16 * 768] || w.pcs_padding_row.is_none() {
        return Err("T16 witness mismatch".into());
    }
    let plan = reciprocal_tensor_plan::build(&frozen, 4, 8).map_err(|e| e.to_string())?;
    let tables = reciprocal_tensor_execute::compute(&plan, &w, &x, &gamma, &beta, |p, s, phase| {
        zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
    })
    .map_err(|e| format!("prepare: {e}"))?;
    let resources = zkie_engine::execution::resources::ExecutionResources::new(16)
        .map_err(|e| format!("{e:?}"))?;
    let mut backend = Backend::new(Parameters {
        version: 1,
        num_variables: 12,
        security_bits: 32,
        pow_bits: 10,
    })
    .map_err(|e| format!("{e:?}"))?;
    backend.set_execution_pool(resources.pool());
    let fb = backend
        .with_num_variables(8)
        .map_err(|e| format!("{e:?}"))?;
    let mut statics = HashMap::new();
    for k in 0..3 {
        for (src, v) in [(Source::Gamma(k), &gamma), (Source::Beta(k), &beta)] {
            let vals: Vec<_> = v[k * 256..(k + 1) * 256]
                .iter()
                .copied()
                .map(zkie_core::protocols::range::signed)
                .collect();
            let (c, d) = fb
                .commit(&vals, &mut fb.context())
                .map_err(|e| format!("{e:?}"))?;
            statics.insert(src, (c, d));
        }
    }
    let committed = reciprocal_tensor_commit::prepare(
        &backend, &plan, &frozen, &w, &x, &gamma, &beta, &statics,
    )
    .map_err(|e| format!("commit: {e}"))?;
    let static_roots: HashMap<_, _> = statics.iter().map(|(&s, (c, _))| (s, c.clone())).collect();
    let binding = b"reciprocal-T16-component-test";
    let claims = reciprocal_tensor_proof::public_output_claims(
        &backend,
        &plan,
        &frozen,
        &committed.roots,
        binding,
        &w.output,
        &beta,
        16,
    )
    .map_err(|e| e.to_string())?;
    let now = std::time::Instant::now();
    let (proof, input) = reciprocal_tensor_proof::prove(
        &backend, &plan, &frozen, &w, &tables, &x, &gamma, &beta, &committed, binding, &claims,
        drive,
    )
    .map_err(|e| format!("prove: {e}"))?;
    let bytes = bincode::serialize(&proof).map_err(|e| e.to_string())?;
    let decoded = bincode::deserialize(&bytes).map_err(|e| e.to_string())?;
    let got = reciprocal_tensor_proof::verify(
        &backend,
        &plan,
        &frozen,
        &committed.roots,
        &static_roots,
        binding,
        &claims,
        &decoded,
        drive,
    )
    .map_err(|e| format!("verify: {e}"))?;
    if input != got {
        return Err("input claim mismatch".into());
    }
    for (k, c) in got.iter().enumerate() {
        let v = zkie_core::protocols::tensor::public::evaluate(&c.point, |i| {
            zkie_core::protocols::range::signed(x[(i / 256) * 768 + k * 256 + i % 256])
        })
        .map_err(|e| e.to_string())?;
        if v != c.value {
            return Err("input evaluation".into());
        }
    }
    let mut wrong = claims.clone();
    wrong[0].value += Scalar::new(1);
    if reciprocal_tensor_proof::verify(
        &backend,
        &plan,
        &frozen,
        &committed.roots,
        &static_roots,
        binding,
        &wrong,
        &decoded,
        drive,
    )
    .is_ok()
    {
        return Err("wrong claim accepted".into());
    }
    println!("T16 real component proof verified; 12288 outputs match, PCS extra rows use zero-input witness, wrong claim rejected; {} bytes {:.3}s; no Model acceptance",bytes.len(),now.elapsed().as_secs_f64());
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1)
    }
}
