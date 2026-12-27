//! Instance-derived tensor relation compute check, without proof or Model binding.
use std::{collections::HashMap, env, fs, process};
use zkie_core::pcs::whir::Scalar;
use zkie_graph::{
    node::op_node::layer_norm::{
        reciprocal_instance::{Config, Frozen},
        reciprocal_tensor_plan, reciprocal_tensor_witness, PortBudget, PortPrecision,
        PortPrecisions,
    },
    plan::{execution::Slot, runtime::Plan},
};
fn read(path: &str) -> Result<Vec<i64>, String> {
    let b = fs::read(path).map_err(|e| e.to_string())?;
    if b.len() % 8 != 0 {
        return Err("input format".into());
    }
    Ok(b.chunks_exact(8)
        .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
        .collect())
}
fn field(v: &[i64]) -> Vec<Scalar> {
    v.iter()
        .copied()
        .map(zkie_core::protocols::range::signed)
        .collect()
}
fn pack(v: &[i64], k: usize) -> Vec<i64> {
    (0..64)
        .flat_map(|r| {
            v[r * 768 + k * 256..r * 768 + (k + 1) * 256]
                .iter()
                .copied()
        })
        .collect()
}
fn add_feature(
    m: &mut HashMap<Slot, Vec<Scalar>>,
    f: &reciprocal_tensor_plan::FeatureInputs,
    w: &reciprocal_tensor_witness::TensorWitness,
) {
    for k in 0..3 {
        m.insert(f.normalized[k], field(&pack(&w.normalized, k)));
        for r in 0..w.remainder_limbs.len() {
            m.insert(f.remainders[r][k], field(&pack(&w.remainder_limbs[r], k)));
        }
    }
}
fn run_plan(
    p: &Plan,
    m: &HashMap<Slot, Vec<Scalar>>,
) -> Result<HashMap<Slot, Vec<Scalar>>, String> {
    let a: Vec<_> = m.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    p.compute_from_terminals(&a, |p, s, phase| {
        zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
    })
    .map_err(|e| e.to_string())
}
fn zeros(t: &HashMap<Slot, Vec<Scalar>>, roots: &[Slot]) -> Result<(), String> {
    if roots
        .iter()
        .any(|s| t[s].iter().any(|&v| v != Scalar::new(0)))
    {
        return Err("nonzero root".into());
    }
    Ok(())
}
fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 6 {
        return Err("expected shift, source, gamma, beta, reference".into());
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
    let tables = if shift == 12 { 17 } else { 10 };
    if source.len() != tables * 16384
        || gamma.len() != 768
        || beta.len() != 768
        || expected.len() != 64 * 768
    {
        return Err("fixture shape".into());
    }
    let mut x = vec![0i64; 64 * 768];
    for row in 0..60 {
        for k in 0..3 {
            let t = if shift == 12 { 12 + k } else { k };
            x[row * 768 + k * 256..row * 768 + (k + 1) * 256]
                .copy_from_slice(&source[t * 16384 + row * 256..t * 16384 + (row + 1) * 256]);
        }
    }
    let mut w = reciprocal_tensor_witness::compute(&frozen, &x, &gamma, &beta, 64, 60)
        .map_err(|e| e.to_string())?;
    let plan =
        reciprocal_tensor_plan::build(&frozen, 6, 8).map_err(|e| format!("build T64: {e}"))?;
    let id = plan.frozen_identity(&frozen).map_err(|e| e.to_string())?;
    let drive = |p: &zkie_graph::plan::execution::Program<
        zkie_graph::plan::runtime::ComputeState,
        &'static str,
    >,
                 s: &mut zkie_graph::plan::runtime::ComputeState,
                 phase| {
        zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
    };
    let prepared = zkie_graph::node::op_node::layer_norm::reciprocal_tensor_execute::compute(
        &plan, &w, &x, &gamma, &beta, drive,
    )
    .map_err(|e| format!("prepared tensor relations: {e}"))?;
    let layout =
        zkie_graph::node::op_node::layer_norm::reciprocal_tensor_sources::Layout::new(&plan)
            .map_err(|e| e.to_string())?;
    for (mapping, tables) in [
        (&layout.row, &prepared.row),
        (&layout.statistics, &prepared.statistics),
        (&layout.mean, &prepared.mean),
        (&layout.product, &prepared.product),
        (&layout.affine, &prepared.affine),
    ] {
        for (&slot, &source) in mapping {
            let values = zkie_graph::node::op_node::layer_norm::reciprocal_tensor_sources::values(
                &plan, &w, &x, &gamma, &beta, source,
            )
            .map_err(|e| e.to_string())?;
            let spec =
                zkie_graph::node::op_node::layer_norm::reciprocal_tensor_sources::specification(
                    &plan, &frozen, source,
                )
                .map_err(|e| format!("{source:?}: {e}"))?;
            if values.len() != 1usize << spec.variables {
                return Err(format!("source domain {source:?}"));
            }
            if let Some((min, bits)) = spec.range {
                use p3_field::PrimeField64;
                const P: u64 = 18446744069414584321;
                for v in &values {
                    let n = v.as_canonical_u64();
                    let signed = if n > P / 2 {
                        i128::from(n) - i128::from(P)
                    } else {
                        i128::from(n)
                    };
                    if signed < i128::from(min) || signed >= i128::from(min) + (1i128 << bits) {
                        return Err(format!("source range {source:?}"));
                    }
                }
            }
            if tables.get(&slot) != Some(&values) {
                return Err(format!("source mapping mismatch {source:?}"));
            }
        }
    }
    if prepared.row.len() == 0 || prepared.product.len() == 0 {
        return Err("prepared tables".into());
    }
    // Test-only static roots simulate the model-supplied commitments; they are not real model authentication.
    use zkie_core::pcs::whir::{Backend, Parameters};
    use zkie_graph::node::op_node::layer_norm::{
        reciprocal_tensor_commit, reciprocal_tensor_sources::Source,
    };
    let resources = zkie_engine::execution::resources::ExecutionResources::new(16)
        .map_err(|e| format!("{e:?}"))?;
    let mut backend = Backend::new(Parameters {
        version: 1,
        num_variables: 14,
        security_bits: 32,
        pow_bits: 10,
    })
    .map_err(|e| format!("{e:?}"))?;
    backend.set_execution_pool(resources.pool());
    let static_backend = backend
        .with_num_variables(8)
        .map_err(|e| format!("{e:?}"))?;
    let mut static_data = HashMap::new();
    for k in 0..3 {
        for (source, data) in [(Source::Gamma(k), &gamma), (Source::Beta(k), &beta)] {
            let v = field(&data[k * 256..(k + 1) * 256]);
            let (root, opening) = static_backend
                .commit(&v, &mut static_backend.context())
                .map_err(|e| format!("{e:?}"))?;
            static_data.insert(source, (root, opening));
        }
    }
    if reciprocal_tensor_commit::prepare(
        &backend,
        &plan,
        &frozen,
        &w,
        &x,
        &gamma,
        &beta,
        &HashMap::new(),
    )
    .is_ok()
    {
        return Err("missing static accepted".into());
    }
    let committed = reciprocal_tensor_commit::prepare(
        &backend,
        &plan,
        &frozen,
        &w,
        &x,
        &gamma,
        &beta,
        &static_data,
    )
    .map_err(|e| e.to_string())?;
    if committed.roots.len()
        != layout
            .all_sources()
            .iter()
            .filter(|s| {
                !matches!(
                    s,
                    Source::Input(_) | Source::Normalized(_) | Source::Remainder(_, _)
                ) && !(plan.statistics.virtualized && matches!(s, Source::Statistic(_)))
            })
            .count()
        || committed.data.len() != committed.roots.len()
    {
        return Err("source commitment count".into());
    }
    for (&source, (root, _)) in &static_data {
        if bincode::serialize(root).map_err(|e| e.to_string())?
            != bincode::serialize(&committed.roots[&source]).map_err(|e| e.to_string())?
        {
            return Err("static root changed".into());
        }
    }
    // Test-only public affine claims; caller-owned claims and inputs must be closed by the model.
    fn prove_drive<'a>(
        p: &zkie_graph::plan::execution::Program<
            zkie_graph::plan::runtime::State<'a>,
            &'static str,
        >,
        s: &mut zkie_graph::plan::runtime::State<'a>,
        phase: zkie_graph::plan::execution::Phase,
    ) -> Result<(), &'static str> {
        zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
    }
    let binding = b"reciprocal-unified-tensor-component-test-v1";
    let output =
        zkie_graph::node::op_node::layer_norm::reciprocal_tensor_proof::public_output_claims(
            &backend,
            &plan,
            &frozen,
            &committed.roots,
            binding,
            &w.output,
            &beta,
            60,
        )
        .map_err(|e| e.to_string())?;
    let order = zkie_graph::node::op_node::layer_norm::reciprocal_tensor_commit::ordered_roots(
        &plan,
        &committed.roots,
    )
    .map_err(|e| e.to_string())?;
    let wire = bincode::serialize(&order).map_err(|e| e.to_string())?;
    let order: Vec<zkie_core::pcs::whir::Commitment> =
        bincode::deserialize(&wire).map_err(|e| e.to_string())?;
    let mapped =
        zkie_graph::node::op_node::layer_norm::reciprocal_tensor_commit::map_roots(&plan, &order)
            .map_err(|e| e.to_string())?;
    if bincode::serialize(
        &zkie_graph::node::op_node::layer_norm::reciprocal_tensor_commit::ordered_roots(
            &plan, &mapped,
        )
        .map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?
        != wire
    {
        return Err("root ordering".into());
    }
    let mut wrong_padding = w.output.clone();
    wrong_padding[60 * 768] = 1;
    if zkie_graph::node::op_node::layer_norm::reciprocal_tensor_proof::public_output_claims(
        &backend,
        &plan,
        &frozen,
        &mapped,
        binding,
        &wrong_padding,
        &beta,
        60,
    )
    .is_ok()
    {
        return Err("public padding accepted".into());
    }
    let static_roots: HashMap<_, _> = static_data
        .iter()
        .map(|(&s, (r, _))| (s, r.clone()))
        .collect();
    let start = std::time::Instant::now();
    let (proof, input) = zkie_graph::node::op_node::layer_norm::reciprocal_tensor_proof::prove(
        &backend,
        &plan,
        &frozen,
        &w,
        &prepared,
        &x,
        &gamma,
        &beta,
        &committed,
        binding,
        &output,
        prove_drive,
    )
    .map_err(|e| format!("tensor prove: {e}"))?;
    let bytes = bincode::serialize(&proof).map_err(|e| e.to_string())?;
    let proof = bincode::deserialize(&bytes).map_err(|e| e.to_string())?;
    let checked = zkie_graph::node::op_node::layer_norm::reciprocal_tensor_proof::verify(
        &backend,
        &plan,
        &frozen,
        &committed.roots,
        &static_roots,
        binding,
        &output,
        &proof,
        prove_drive,
    )
    .map_err(|e| format!("tensor verify: {e}"))?;
    if input != checked {
        return Err("returned input claims differ".into());
    }
    for (k, claim) in checked.iter().enumerate() {
        let value = zkie_core::protocols::tensor::public::evaluate(&claim.point, |i| {
            zkie_core::protocols::range::signed(x[(i / 256) * 768 + k * 256 + i % 256])
        })
        .map_err(|e| e.to_string())?;
        if value != claim.value {
            return Err("standalone input closure".into());
        }
    }
    let mut bad = output.clone();
    bad[0].value += Scalar::new(1);
    if zkie_graph::node::op_node::layer_norm::reciprocal_tensor_proof::verify(
        &backend,
        &plan,
        &frozen,
        &committed.roots,
        &static_roots,
        binding,
        &bad,
        &proof,
        prove_drive,
    )
    .is_ok()
    {
        return Err("wrong tensor output accepted".into());
    }
    let mut bad_static = static_roots.clone();
    bad_static.insert(Source::Gamma(0), static_roots[&Source::Beta(0)].clone());
    if zkie_graph::node::op_node::layer_norm::reciprocal_tensor_proof::verify(
        &backend,
        &plan,
        &frozen,
        &committed.roots,
        &bad_static,
        binding,
        &output,
        &proof,
        prove_drive,
    )
    .is_ok()
    {
        return Err("wrong tensor static accepted".into());
    }
    if zkie_graph::node::op_node::layer_norm::reciprocal_tensor_proof::verify(
        &backend,
        &plan,
        &frozen,
        &committed.roots,
        &static_roots,
        b"wrong",
        &output,
        &proof,
        prove_drive,
    )
    .is_ok()
    {
        return Err("wrong tensor binding accepted".into());
    }
    println!("composed tensor proof serialized; public output and root ordering checked; standalone input evaluation closed; output/static/binding changes rejected; {} bytes, {:.3}s",bytes.len(),start.elapsed().as_secs_f64());
    let mut grouped = Vec::new();
    for k in 0..3 {
        let point: Vec<_> = (0..14).map(|i| Scalar::new((i + k + 17) as u64)).collect();
        let value = zkie_core::protocols::tensor::public::evaluate(&point, |i| {
            zkie_core::protocols::range::signed(
                w.unmasked_output[(i / 256) * 768 + k * 256 + i % 256],
            )
        })
        .map_err(|e| e.to_string())?;
        grouped.push(vec![output[k].clone(), zkie_graph::Claim { point, value }]);
    }
    let (gp, gi) = zkie_graph::node::op_node::layer_norm::reciprocal_tensor_proof::prove_grouped(
        &backend,
        &plan,
        &frozen,
        &w,
        &prepared,
        &x,
        &gamma,
        &beta,
        &committed,
        binding,
        &grouped,
        prove_drive,
    )
    .map_err(|e| format!("grouped prove: {e}"))?;
    let encoded = bincode::serialize(&gp).map_err(|e| e.to_string())?;
    let gp = bincode::deserialize(&encoded).map_err(|e| e.to_string())?;
    let verified = zkie_graph::node::op_node::layer_norm::reciprocal_tensor_proof::verify_grouped(
        &backend,
        &plan,
        &frozen,
        &committed.roots,
        &static_roots,
        binding,
        &grouped,
        &gp,
        prove_drive,
    )
    .map_err(|e| format!("grouped verify: {e}"))?;
    if gi != verified {
        return Err("grouped input mismatch".into());
    }
    let mut omitted = grouped.clone();
    omitted[0].pop();
    if zkie_graph::node::op_node::layer_norm::reciprocal_tensor_proof::verify_grouped(
        &backend,
        &plan,
        &frozen,
        &committed.roots,
        &static_roots,
        binding,
        &omitted,
        &gp,
        prove_drive,
    )
    .is_ok()
    {
        return Err("missing grouped claim accepted".into());
    }
    let mut wrong = grouped.clone();
    wrong[1][1].value += Scalar::new(1);
    if zkie_graph::node::op_node::layer_norm::reciprocal_tensor_proof::verify_grouped(
        &backend,
        &plan,
        &frozen,
        &committed.roots,
        &static_roots,
        binding,
        &wrong,
        &gp,
        prove_drive,
    )
    .is_ok()
    {
        return Err("wrong grouped claim accepted".into());
    }
    println!(
        "two output claims per chunk verified; missing/wrong claim rejected; {} bytes",
        encoded.len()
    );
    w.normalized[0] += 1;
    if zkie_graph::node::op_node::layer_norm::reciprocal_tensor_execute::compute(
        &plan, &w, &x, &gamma, &beta, drive,
    )
    .is_ok()
    {
        return Err("changed normalized witness accepted".into());
    }
    w.normalized[0] -= 1;

    for bits in [4, 9] {
        let other = reciprocal_tensor_plan::build(&frozen, bits, 8)
            .map_err(|e| format!("build bucket {bits}: {e}"))?;
        if id == other.frozen_identity(&frozen).map_err(|e| e.to_string())? {
            return Err("identity bucket".into());
        }
    }
    let mut values = HashMap::new();
    for (i, t) in plan.row.terminals.iter().enumerate() {
        values.insert(t.slot, field(&w.row_terminals[i]));
    }
    zeros(&run_plan(&plan.row.plan, &values)?, &plan.row.roots)?;
    let mut values = HashMap::new();
    add_feature(&mut values, &plan.statistics.feature, &w);
    for (s, src) in plan.statistics.statistics.iter().zip(&plan.row.statistics) {
        let i = plan
            .row
            .terminals
            .iter()
            .position(|t| t.slot == *src)
            .ok_or("statistics slot")?;
        values.insert(*s, field(&w.row_terminals[i]));
    }
    zeros(
        &run_plan(&plan.statistics.plan, &values)?,
        &plan.statistics.roots,
    )?;
    let mut values = HashMap::new();
    add_feature(&mut values, &plan.mean.feature, &w);
    values.insert(plan.mean.reciprocal, field(&w.reciprocal));
    values.insert(plan.mean.mean_remainder, field(&w.mean_remainder));
    for (&s, v) in plan.mean.rhs.iter().zip(&w.mean_rhs) {
        values.insert(s, field(v));
    }
    for (&s, v) in plan.mean.carries.iter().zip(&w.mean_carries) {
        values.insert(s, field(v));
    }
    zeros(&run_plan(&plan.mean.plan, &values)?, &plan.mean.roots)?;
    let mut values = HashMap::new();
    add_feature(&mut values, &plan.product.feature, &w);
    for k in 0..3 {
        values.insert(plan.product.input[k], field(&pack(&x, k)));
    }
    values.insert(plan.product.mean, field(&w.mean));
    values.insert(plan.product.reciprocal, field(&w.reciprocal));
    match (&plan.product.middle, &w.split_fragments) {
        (None, None) => {}
        (Some(s), Some(v)) => {
            for k in 0..3 {
                for j in 0..2 {
                    values.insert(s[j][k], field(&pack(&v[j], k)));
                }
            }
        }
        _ => return Err("split shape".into()),
    }
    zeros(&run_plan(&plan.product.plan, &values)?, &plan.product.roots)?;
    let mut values = HashMap::new();
    for k in 0..3 {
        values.insert(plan.affine.normalized[k], field(&pack(&w.normalized, k)));
        values.insert(plan.affine.gamma[k], field(&gamma[k * 256..(k + 1) * 256]));
        values.insert(plan.affine.beta[k], field(&beta[k * 256..(k + 1) * 256]));
    }
    let out = run_plan(&plan.affine.plan, &values)?;
    for k in 0..3 {
        if out[&plan.affine.output[k]] != field(&pack(&w.unmasked_output, k)) {
            return Err("affine output".into());
        }
    }
    if w.output[..60 * 768] != expected[..60 * 768] || w.output[60 * 768..].iter().any(|&v| v != 0)
    {
        return Err("output mismatch".into());
    }
    println!("instance tensor plans T16/T64/T512 constructed; T64 row/statistics/mean/product roots zero and 46080 outputs match; source mappings/ranges, deduplicated test commitments, prepared relation execution and changed witness rejection passed; compute only, no proof or model binding");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1);
    }
}
