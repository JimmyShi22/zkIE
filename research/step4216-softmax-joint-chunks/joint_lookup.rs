//! Research-only packed membership cost probe. It is NOT a complete Softmax
//! proof: the source reconstruction, row/endpoint binding, valid prefix and
//! padding constraints must be implemented before this could be used.
use std::{collections::BTreeMap, fs, sync::Arc, time::Instant};
use zkie_core::{
    pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar},
    protocols::{
        arithmetic::affine,
        lookup::logup_indexed as lookup,
        opening::{OpeningBoundary, OpeningRole},
        range,
        tensor::projection,
    },
    OpeningProver, OpeningVerifier,
};
struct Direct;
impl OpeningBoundary for Direct {
    fn open(
        &self,
        b: &Backend,
        _: OpeningRole,
        _: &Commitment,
        d: ProverData,
        p: &Vec<Scalar>,
        c: &mut Context,
    ) -> Result<(Opening, Scalar), &'static str> {
        b.prove_opening(d, p, c).map_err(|_| "open")
    }
    fn verify(
        &self,
        b: &Backend,
        _: OpeningRole,
        r: &Commitment,
        p: &Vec<Scalar>,
        v: &Scalar,
        o: &Opening,
        c: &mut Context,
    ) -> Result<(), &'static str> {
        b.verify_opening(r, p, v, o, c).map_err(|_| "verify")
    }
}
fn read(path: &str) -> Vec<i64> {
    let data = fs::read(path).unwrap();
    assert_eq!(data.len() % 8, 0);
    data.chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
fn main() {
    let input = std::env::var("JOINT_INPUT_DIR").unwrap();
    let exp = read(&std::env::var("JOINT_EXP_TABLE").unwrap());
    let index = read(&format!("{input}/index.i64le"));
    let rem = read(&format!("{input}/remainder.i64le"));
    let low = read(&format!("{input}/tail-low.i64le"));
    assert!(index.len().is_power_of_two() && rem.len() == index.len() && low.len() == index.len());
    assert_eq!(exp.len(), (12 << 14) + 1);
    let config = std::env::var("JOINT_LAYOUT").unwrap();
    let (rbits, tbits): (&[usize], &[usize]) = match config.as_str() {
        "16-16-5" => (&[16, 16, 5], &[16, 9]),
        "13-12-12" => (&[13, 12, 12], &[13, 12]),
        _ => panic!("unknown experimental layout"),
    };
    assert_eq!(rbits.iter().sum::<usize>(), 37);
    assert_eq!(tbits.iter().sum::<usize>(), 25);
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(16)
            .build()
            .unwrap(),
    );
    let mk = |n| {
        let mut b = Backend::new(Parameters {
            version: 1,
            num_variables: n,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        b.set_execution_pool(pool.clone());
        b
    };
    let mut table: Vec<Scalar> = exp.iter().map(|&v| Scalar::new(v as u64)).collect();
    let mut offsets = BTreeMap::new();
    for &bits in rbits.iter().chain(tbits) {
        offsets.entry(bits).or_insert_with(|| {
            let offset = table.len();
            table.extend(
                (0..1usize << bits).map(|v| Scalar::new(((bits as u64 + 1) << 32) + v as u64)),
            );
            offset
        });
    }
    let valid_len = table.len();
    table.resize(valid_len.next_power_of_two(), Scalar::new(0));
    let n = index.len();
    let mut indices = vec![0usize; n * 8];
    for (i, &v) in index.iter().enumerate() {
        assert!(v >= 0 && (v as usize) < exp.len());
        indices[i] = v as usize;
    }
    let mut lane = 1;
    for (src, widths) in [(&rem, rbits), (&low, tbits)] {
        let mut shift = 0;
        for &bits in widths {
            let offset = offsets[&bits];
            let mask = (1u64 << bits) - 1;
            for (i, &v) in src.iter().enumerate() {
                assert!(v >= 0);
                indices[lane * n + i] = offset + (((v as u64) >> shift) & mask) as usize;
            }
            lane += 1;
            shift += bits;
        }
    }
    assert_eq!(lane, 6);
    let values: Vec<Scalar> = indices.iter().map(|&i| table[i]).collect();
    let qbackend = mk(indices.len().trailing_zeros() as usize);
    let tbackend = mk(table.len().trailing_zeros() as usize);
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let start = Instant::now();
    let (tr, td) = tbackend.commit(&table, &mut tbackend.context()).unwrap();
    let table_seconds = start.elapsed().as_secs_f64();
    let qi: Vec<Scalar> = indices.iter().map(|&i| Scalar::new(i as u64)).collect();
    let start = Instant::now();
    let (ir, id) = qbackend.commit(&qi, &mut qbackend.context()).unwrap();
    let (vr, vd) = qbackend.commit(&values, &mut qbackend.context()).unwrap();
    let query_commit = start.elapsed().as_secs_f64();
    drop(qi);
    zkie_core::metrics::reset();
    let roots = lookup::Roots {
        index: ir,
        value: vr,
        table: tr,
    };
    let data = lookup::Data {
        index: id,
        value: vd,
        table: td,
    };
    let start = Instant::now();
    let proof = lookup::prove_heterogeneous(
        &Direct,
        &qbackend,
        &tbackend,
        &roots,
        &data,
        &indices,
        &values,
        &table,
        b"joint-chunk-cost-only-v1",
    )
    .unwrap();
    let prove = start.elapsed().as_secs_f64();
    let metrics = zkie_core::metrics::snapshot();
    let size = bincode::serialized_size(&(&roots, &proof)).unwrap();
    let start = Instant::now();
    lookup::verify_heterogeneous(
        &Direct,
        &qbackend,
        &tbackend,
        &roots,
        &proof,
        b"joint-chunk-cost-only-v1",
    )
    .unwrap();

    let lookup_verify = start.elapsed().as_secs_f64();
    // Bind the five packed query slices to separate source-domain limbs, then
    // reconstruct both R and tail-low. This remains only a component probe:
    // the query-value class, valid-prefix, endpoint, high-tail and row/source
    // bindings are not established here.
    let srcbackend = mk(n.trailing_zeros() as usize);
    zkie_core::metrics::reset();
    let start = Instant::now();
    let mut limb_roots = Vec::new();
    let mut limb_data = Vec::new();
    let mut projections = Vec::new();
    for lane in 1..6 {
        let v: Vec<_> = indices[lane * n..(lane + 1) * n]
            .iter()
            .map(|&x| Scalar::new(x as u64))
            .collect();
        let (root, d) = srcbackend.commit(&v, &mut srcbackend.context()).unwrap();
        let proof = projection::prove(
            &Direct,
            &srcbackend,
            &qbackend,
            &roots.index,
            &root,
            &data.index,
            &d,
            lane,
            b"chunk-projection-cost-v1",
        )
        .unwrap();
        limb_roots.push(root);
        limb_data.push(d);
        projections.push(proof);
    }
    let mut statements = Vec::new();
    let mut proofs = Vec::new();
    let mut source_roots = Vec::new();
    for (source, widths, first) in [(&rem, rbits, 0usize), (&low, tbits, 3usize)] {
        let vals: Vec<_> = source.iter().map(|&x| Scalar::new(x as u64)).collect();
        let (source_root, source_data) =
            srcbackend.commit(&vals, &mut srcbackend.context()).unwrap();
        let mut roots_v = vec![source_root.clone()];
        let mut data_v = vec![source_data];
        let mut coefficients = vec![Scalar::new(1)];
        let mut shift = 0;
        let mut constant = Scalar::new(0);
        for (i, &bits) in widths.iter().enumerate() {
            let factor = Scalar::new(1u64 << shift);
            roots_v.push(limb_roots[first + i].clone());
            data_v.push(limb_data[first + i].clone());
            coefficients.push(Scalar::new(0) - factor);
            constant += factor * Scalar::new(offsets[&bits] as u64);
            shift += bits;
        }
        let stmt = affine::Statement {
            roots: roots_v,
            coefficients,
            constant,
        };
        let pr = affine::prove(
            &Direct,
            affine::Version::Variables(srcbackend.num_variables()),
            &srcbackend,
            &stmt,
            &data_v,
        )
        .unwrap();
        source_roots.push(source_root);
        statements.push(stmt);
        proofs.push(pr);
    }
    let bind_prove = start.elapsed().as_secs_f64();
    let bind_metrics = zkie_core::metrics::snapshot();
    let bind_bytes =
        bincode::serialized_size(&(&limb_roots, &source_roots, &projections, &proofs)).unwrap();
    let start = Instant::now();
    for (i, p) in projections.iter().enumerate() {
        projection::verify(
            &Direct,
            &srcbackend,
            &qbackend,
            &roots.index,
            &limb_roots[i],
            i + 1,
            b"chunk-projection-cost-v1",
            p,
        )
        .unwrap();
    }
    for (s, p) in statements.iter().zip(&proofs) {
        affine::verify(
            &Direct,
            affine::Version::Variables(srcbackend.num_variables()),
            &srcbackend,
            s,
            p,
        )
        .unwrap();
    }
    // A wrong packed-slice index or wrong reconstruction coefficient must fail.
    assert!(projection::verify(
        &Direct,
        &srcbackend,
        &qbackend,
        &roots.index,
        &limb_roots[0],
        2,
        b"chunk-projection-cost-v1",
        &projections[0]
    )
    .is_err());
    let mut wrong = affine::Statement {
        roots: statements[0].roots.clone(),
        coefficients: statements[0].coefficients.clone(),
        constant: statements[0].constant,
    };
    wrong.constant += Scalar::new(1);
    assert!(affine::verify(
        &Direct,
        affine::Version::Variables(srcbackend.num_variables()),
        &srcbackend,
        &wrong,
        &proofs[0]
    )
    .is_err());
    let bind_verify = start.elapsed().as_secs_f64();

    // Conservative class binding: each chunk output must be its indexed
    // value plus a width-specific tag. The EXP lane is independently bounded
    // to 16 bits so it cannot masquerade as a chunk row. A valid-prefix proof,
    // original masked-score/C relation and endpoint/remainder connection are
    // still missing; this experiment must not be used in production.
    zkie_core::metrics::reset();
    let start = Instant::now();
    let mut value_roots = Vec::new();
    let mut value_projections = Vec::new();
    let mut class_statements = Vec::new();
    let mut class_proofs = Vec::new();
    let widths: Vec<usize> = rbits.iter().chain(tbits).copied().collect();
    for lane in 1..6 {
        let v = &values[lane * n..(lane + 1) * n];
        let (root, d) = srcbackend.commit(v, &mut srcbackend.context()).unwrap();
        let proj = projection::prove(
            &Direct,
            &srcbackend,
            &qbackend,
            &roots.value,
            &root,
            &data.value,
            &d,
            lane,
            b"chunk-value-projection-v1",
        )
        .unwrap();
        let bits = widths[lane - 1];
        let stmt = affine::Statement {
            roots: vec![root.clone(), limb_roots[lane - 1].clone()],
            coefficients: vec![Scalar::new(1), Scalar::new(0) - Scalar::new(1)],
            constant: Scalar::new(offsets[&bits] as u64) - Scalar::new(((bits as u64 + 1) << 32)),
        };
        let cp = affine::prove(
            &Direct,
            affine::Version::Variables(srcbackend.num_variables()),
            &srcbackend,
            &stmt,
            &[d, limb_data[lane - 1].clone()],
        )
        .unwrap();
        value_roots.push(root);
        value_projections.push(proj);
        class_statements.push(stmt);
        class_proofs.push(cp);
    }
    let exp_values: Vec<i64> = index.iter().map(|&i| exp[i as usize]).collect();
    let exp_field: Vec<Scalar> = exp_values.iter().map(|&x| Scalar::new(x as u64)).collect();
    let (exp_root, exp_data) = srcbackend
        .commit(&exp_field, &mut srcbackend.context())
        .unwrap();
    let exp_projection = projection::prove(
        &Direct,
        &srcbackend,
        &qbackend,
        &roots.value,
        &exp_root,
        &data.value,
        &exp_data,
        0,
        b"chunk-value-projection-v1",
    )
    .unwrap();
    let exp_range = range::prove_bound(
        &Direct,
        &srcbackend,
        &exp_root,
        exp_data,
        &exp_values,
        0,
        16,
        b"chunk-exp-class-range-v1",
    )
    .unwrap();
    let class_prove = start.elapsed().as_secs_f64();
    let class_metrics = zkie_core::metrics::snapshot();
    let class_bytes = bincode::serialized_size(&(
        &value_roots,
        &value_projections,
        &class_proofs,
        &exp_root,
        &exp_projection,
        &exp_range,
    ))
    .unwrap();
    let start = Instant::now();
    for (i, p) in value_projections.iter().enumerate() {
        projection::verify(
            &Direct,
            &srcbackend,
            &qbackend,
            &roots.value,
            &value_roots[i],
            i + 1,
            b"chunk-value-projection-v1",
            p,
        )
        .unwrap();
    }
    for (s, p) in class_statements.iter().zip(&class_proofs) {
        affine::verify(
            &Direct,
            affine::Version::Variables(srcbackend.num_variables()),
            &srcbackend,
            s,
            p,
        )
        .unwrap();
    }
    projection::verify(
        &Direct,
        &srcbackend,
        &qbackend,
        &roots.value,
        &exp_root,
        0,
        b"chunk-value-projection-v1",
        &exp_projection,
    )
    .unwrap();
    range::verify_bound(
        &Direct,
        &srcbackend,
        &exp_root,
        0,
        16,
        &exp_range,
        b"chunk-exp-class-range-v1",
    )
    .unwrap();
    let class_verify = start.elapsed().as_secs_f64();
    println!("layout={config} source_n={n} query_n={} table_valid={valid_len} table_domain={} table_commit={table_seconds:.9} query_commit={query_commit:.9} lookup_prove={prove:.9} lookup_verify={lookup_verify:.9} bytes={size} metrics={metrics:?} partial_binding_prove={bind_prove:.9} partial_binding_verify={bind_verify:.9} partial_binding_bytes={bind_bytes} binding_metrics={bind_metrics:?} class_prove={class_prove:.9} class_verify={class_verify:.9} class_bytes={class_bytes} class_metrics={class_metrics:?} binding=INCOMPLETE",indices.len(),table.len());
}
