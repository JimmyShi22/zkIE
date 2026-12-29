//! Research composition of existing protocols; not a production replacement.
use std::{path::Path, time::Instant};
use zkie_core::{
    pcs::whir::{layout, Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar},
    protocols::{
        arithmetic::affine,
        lookup::logup_indexed as lookup,
        opening::{OpeningBoundary, OpeningRole},
        range,
    },
    OpeningProver, OpeningVerifier,
};
use zkie_engine::{
    execution::resources::ExecutionResources,
    pcs::{PcsConfig, PcsEngine},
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
struct Piece {
    source: Vec<u8>,
    binding: Vec<u8>,
    width: u8,
    shift: u8,
    input: usize,
    values: Vec<Scalar>,
    indices: Vec<usize>,
    flags: Vec<Scalar>,
}
#[derive(serde::Serialize)]
struct PieceProof {
    roots: lookup::Roots,
    flag: Commitment,
    proof: lookup::TaggedProof,
}
fn read(p: &Path) -> Vec<i64> {
    let b = std::fs::read(p).unwrap();
    assert_eq!(b.len() % 8, 0);
    b.chunks_exact(8)
        .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
        .collect()
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let dir = Path::new(&args[1]);
    let bits: u8 = args[2].parse().unwrap();
    assert!([0, 8, 12, 16].contains(&bits));
    let inputs: Vec<_> = [37u8, 25]
        .into_iter()
        .map(|w| (w, read(&dir.join(format!("range{w}.i64le")))))
        .collect();
    let n = inputs[0].1.len().trailing_zeros() as usize;
    assert!(inputs.iter().all(|(_, x)| x.len() == 1usize << n));
    for (w, x) in &inputs {
        range::check_values(x, 0, *w).unwrap();
    }
    let resources = ExecutionResources::new(64).unwrap();
    let mk = |v| {
        let mut b = Backend::new(Parameters {
            version: 1,
            num_variables: v,
            security_bits: 90,
            pow_bits: 17,
        })
        .unwrap();
        b.set_execution_pool(resources.pool());
        b
    };
    let b = mk(n);
    let config = PcsConfig {
        max_stacked_variables: 26,
    };
    let binding = format!("step42178/component/{n}/{bits}").into_bytes();
    let pcs = PcsEngine::with_config(binding.clone(), config).unwrap();
    let fields: Vec<Vec<_>> = inputs
        .iter()
        .map(|(_, x)| x.iter().map(|v| Scalar::new(*v as u64)).collect())
        .collect();
    let sources: Vec<_> = (0..2)
        .map(|i| format!("step42178/input/{i}").into_bytes())
        .collect();
    let tb = mk((bits as usize).max(Backend::minimum_num_variables()));
    let table: Vec<_> = (0..1usize << tb.num_variables())
        .map(|i| Scalar::new(i as u64))
        .collect();
    let t = Instant::now();
    let static_data = if bits > 0 {
        Some(tb.commit(&table, &mut tb.context()).unwrap())
    } else {
        None
    };
    let static_s = t.elapsed().as_secs_f64();
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let begin = Instant::now();
    let mut pieces = Vec::new();
    let scope = pcs.enter();
    for (i, (width, x)) in inputs.iter().enumerate() {
        b.register_ready(&sources[i], &[fields[i].clone()]).unwrap();
        if bits == 0 {
            range::register_prepared_bits(&b, &sources[i], 0, x, 0, *width).unwrap();
        } else {
            for shift in (0..*width).step_by(bits as usize) {
                let w = bits.min(width - shift);
                let mask = (1u64 << w) - 1;
                let indices: Vec<_> = x
                    .iter()
                    .map(|v| ((*v as u64 >> shift) & mask) as usize)
                    .collect();
                let values: Vec<_> = indices.iter().map(|v| Scalar::new(*v as u64)).collect();
                let flags: Vec<_> = indices
                    .iter()
                    .map(|v| Scalar::new(u64::from(*v == mask as usize)))
                    .collect();
                let source = format!("step42178/piece/{i}/{shift}/{bits}").into_bytes();
                let lb = format!("step42178/lookup/{i}/{shift}/{bits}/{w}").into_bytes();
                b.register_ready(&source, &[values.clone(), flags.clone()])
                    .unwrap();
                lookup::register_multiplicity(&b, &tb, &indices, &lb).unwrap();
                pieces.push(Piece {
                    source,
                    binding: lb,
                    width: w,
                    shift,
                    input: i,
                    values,
                    indices,
                    flags,
                });
            }
        }
    }
    drop(scope);
    let prepare_s = begin.elapsed().as_secs_f64();
    let t = Instant::now();
    pcs.seal_registered().unwrap();
    let seal_s = t.elapsed().as_secs_f64();
    let manifest = pcs.manifest().unwrap();
    let native: usize = manifest
        .iter()
        .map(|g| {
            g.group
                .root
                .shapes()
                .iter()
                .map(|s| s.elements().unwrap())
                .sum::<usize>()
        })
        .sum();
    let physical: usize = manifest
        .iter()
        .map(|g| 1usize << zkie_core::pcs::whir::batch::variables(g.group.root.shapes()).unwrap())
        .sum();
    let t = Instant::now();
    let scope = pcs.enter();
    let views: Vec<_> = sources
        .iter()
        .map(|s| pcs.registered_views(s, 1).unwrap().pop().unwrap())
        .collect();
    let mut rp = Vec::new();
    let mut lp = Vec::new();
    let mut aps = Vec::new();
    let mut statements = Vec::new();
    let mut roots: Vec<Vec<Commitment>> = views.iter().map(|(r, _)| vec![r.clone()]).collect();
    let mut data: Vec<Vec<ProverData>> = views.iter().map(|(_, d)| vec![d.clone()]).collect();
    let mut coeff = vec![vec![Scalar::new(1)]; 2];
    if bits == 0 {
        for (i, (width, x)) in inputs.iter().enumerate() {
            rp.push(
                range::prove_bound(
                    &Direct,
                    &b,
                    &views[i].0,
                    views[i].1.clone(),
                    x,
                    0,
                    *width,
                    &binding,
                )
                .unwrap(),
            );
        }
    } else {
        let (tr, td) = static_data.as_ref().unwrap();
        for piece in &pieces {
            let pd = pcs.registered_views(&piece.source, 2).unwrap();
            let lr = lookup::Roots {
                index: pd[0].0.clone(),
                value: pd[0].0.clone(),
                table: tr.clone(),
            };
            let ld = lookup::Data {
                index: pd[0].1.clone(),
                value: pd[0].1.clone(),
                table: td.clone(),
            };
            let tag = lookup::TaggedWitness {
                statement: lookup::TaggedStatement {
                    flag: &pd[1].0,
                    valid_length: 1usize << piece.width,
                    endpoint: (1usize << piece.width) - 1,
                },
                flag_data: &pd[1].1,
                flag_values: &piece.flags,
            };
            let proof = lookup::prove_tagged_heterogeneous(
                &Direct,
                &b,
                &tb,
                &lr,
                &ld,
                &piece.indices,
                &piece.values,
                &table,
                &piece.binding,
                &tag,
            )
            .unwrap();
            roots[piece.input].push(pd[0].0.clone());
            data[piece.input].push(pd[0].1.clone());
            coeff[piece.input].push(Scalar::new(0) - Scalar::new(1u64 << piece.shift));
            lp.push(PieceProof {
                roots: lr,
                flag: pd[1].0.clone(),
                proof,
            });
        }
        for i in 0..2 {
            let s = affine::Statement {
                roots: roots[i].clone(),
                coefficients: coeff[i].clone(),
                constant: Scalar::new(0),
            };
            aps.push(
                affine::prove(&Direct, affine::Version::Variables(n), &b, &s, &data[i]).unwrap(),
            );
            statements.push(s);
        }
    }
    drop(scope);
    let relation_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let (batches, counts) = pcs.finish_prover().unwrap();
    let open_s = t.elapsed().as_secs_f64();
    let metrics = zkie_core::metrics::snapshot();
    let scopes = zkie_core::metrics::scoped_snapshot();
    let prove_s = begin.elapsed().as_secs_f64();
    let input_roots: Vec<_> = views.iter().map(|v| &v.0).collect();
    let bytes = layout::encode(&(&manifest, &input_roots, &rp, &lp, &aps, &batches))
        .unwrap()
        .len();
    let (mut categories, dictionary) = layout::collect(|| {
        zkie_core::serialization_audit::measure(
            &(&manifest, &input_roots, &rp, &lp, &aps, &batches),
            None,
        )
        .map_err(|_| "accounting")
    })
    .unwrap();
    categories.other += bincode::serialized_size(&dictionary).unwrap() + 8;
    assert_eq!(categories.total(), bytes as u64);
    let verifier = PcsEngine::with_config(binding.clone(), config).unwrap();
    verifier.install_manifest(&manifest).unwrap();
    let scope = verifier.enter();
    let t = Instant::now();
    if bits == 0 {
        for (i, (w, _)) in inputs.iter().enumerate() {
            range::verify_bound(&Direct, &b, &views[i].0, 0, *w, &rp[i], &binding).unwrap();
        }
    } else {
        for (piece, p) in pieces.iter().zip(&lp) {
            let tag = lookup::TaggedStatement {
                flag: &p.flag,
                valid_length: 1usize << piece.width,
                endpoint: (1usize << piece.width) - 1,
            };
            lookup::verify_tagged_heterogeneous(
                &Direct,
                &b,
                &tb,
                &p.roots,
                &p.proof,
                &piece.binding,
                &tag,
            )
            .unwrap();
        }
        for (s, p) in statements.iter().zip(&aps) {
            affine::verify(&Direct, affine::Version::Variables(n), &b, s, p).unwrap();
        }
    }
    drop(scope);
    verifier.finish_verifier(&batches).unwrap();
    let verify_s = t.elapsed().as_secs_f64();
    println!("categories={categories:?} scopes={scopes:?}");
    println!("component bits={bits} variables={n} static_s={static_s:.9} prepare_s={prepare_s:.9} seal_s={seal_s:.9} relation_s={relation_s:.9} opening_s={open_s:.9} prove_s={prove_s:.9} verify_s={verify_s:.9} bytes={bytes} native={native} physical={physical} table_elements={} pieces={} metrics={metrics:?} counts={counts:?}",if bits==0{0}else{table.len()},pieces.len());
}
