//! Measurement only: observe existing forward registration; never seal or prove.
//! Raw values stay in memory unless the explicit internal .8 export is requested.
//! Published output is aggregate metadata.
use super::*;
use p3_field::PrimeField64;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    path::Path,
    sync::{Arc, Mutex},
};
use zkie_core::pcs::whir::{
    batch,
    deferred::{ImmediateEvent, ReceiptEvent, Runtime, Scope},
    Backend, Commitment, Error, ProverData, Scalar,
};
mod fixture;
mod wire;

fn read(path: &Path) -> Vec<i64> {
    let b = std::fs::read(path).unwrap();
    assert_eq!(b.len() % 8, 0);
    b.chunks_exact(8)
        .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
        .collect()
}
fn hash(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn tags(b: &[u8]) -> Vec<String> {
    b.split(|c| !(c.is_ascii_alphanumeric() || b"-_".contains(c)))
        .filter(|s| s.len() >= 5 && s.iter().any(u8::is_ascii_alphabetic))
        .map(|s| String::from_utf8_lossy(s).into_owned())
        .collect()
}
struct Column {
    meta: Value,
    values: Arc<Vec<u64>>,
}
#[derive(Default)]
struct Observations {
    label: String,
    columns: Vec<Column>,
    events: usize,
    sources: BTreeMap<String, Vec<String>>,
}
#[derive(Default)]
struct Census(Mutex<Observations>);
impl Census {
    fn label(&self, s: &str) {
        self.0.lock().unwrap().label = s.into();
    }
}
impl Runtime for Census {
    fn identity_for_source(&self, source: &[u8]) -> Result<Vec<u8>, Error> {
        let id = hash(source);
        self.0
            .lock()
            .unwrap()
            .sources
            .insert(id.clone(), tags(source));
        Ok(id.into_bytes())
    }
    fn register_ready(
        &self,
        base: &Backend,
        source: &[u8],
        tables: &[Vec<Scalar>],
    ) -> Result<(), Error> {
        let mut out = self.0.lock().unwrap();
        out.events += 1;
        let owner = hash(source);
        let source_tags = tags(source);
        out.sources.insert(owner.clone(), source_tags.clone());
        let range = source.starts_with(b"range-prepared-source-v1");
        let range_config: Option<([u8; 24], Vec<u8>, u32, i64, u8, usize)> = if range {
            Some(bincode::deserialize(source).expect("range metadata encoding"))
        } else {
            None
        };
        // Explicit research-only export for the two .8 component inputs.
        if out.label == "score_and_softmax" {
            if let (Some((_, _, _, minimum, width, n)), Ok(dir)) =
                (&range_config, std::env::var("ZKIE_CHUNK_RANGE_EXPORT"))
            {
                if [37, 25].contains(width) && *n == 22 {
                    use std::io::Write;
                    assert_eq!(*minimum, 0);
                    assert_eq!(tables.len(), *width as usize);
                    assert!(tables.iter().all(|v| v.len() == 1usize << n));
                    let file = std::fs::OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(Path::new(&dir).join(format!("range{width}.i64le")))
                        .unwrap();
                    let mut file = std::io::BufWriter::new(file);
                    for i in 0..1usize << n {
                        let mut value = 0u64;
                        for (bit, table) in tables.iter().enumerate() {
                            let v = table[i].as_canonical_u64();
                            assert!(v <= 1);
                            value |= v << bit;
                        }
                        file.write_all(&(value as i64).to_le_bytes()).unwrap();
                    }
                    file.flush().unwrap();
                    eprintln!("chunk_range_export width={width} variables={n} source={owner}");
                }
            }
        }
        for (part, table) in tables.iter().enumerate() {
            let values: Vec<u64> = table.iter().map(PrimeField64::as_canonical_u64).collect();
            let mut h = Sha256::new();
            for v in &values {
                h.update(v.to_le_bytes());
            }
            let digest = format!("{:x}", h.finalize());
            let equal = out
                .columns
                .iter()
                .position(|c| c.meta["digest"] == digest && *c.values == values);
            let duplicate_id = out
                .columns
                .iter()
                .position(|c| c.meta["owner"] == owner && c.meta["part"] == part);
            if let Some(i) = duplicate_id {
                assert_eq!(
                    *out.columns[i].values, values,
                    "same source registered with different data"
                );
            }
            let constant = values
                .first()
                .copied()
                .filter(|v| values.iter().all(|x| x == v));
            let meta = json!({"ordinal":out.columns.len(),"component":out.label,"owner":owner,"part":part,
                "source_tags":source_tags,"variables":values.len().trailing_zeros(),"elements":values.len(),
                "backend_variables":base.num_variables(),"digest":digest,"constant":constant,
                "equal_to":equal,"repeat_registration_of":duplicate_id,
                "range":range_config.as_ref().map(|(_,o,p,m,w,n)|json!({"owner":String::from_utf8_lossy(o),"part":p,"minimum":m,"width":w,"input_variables":n}))});
            let values = equal
                .map(|i| out.columns[i].values.clone())
                .unwrap_or_else(|| Arc::new(values));
            out.columns.push(Column { meta, values });
        }
        Ok(())
    }
    fn prover_terminal(
        &self,
        _: Backend,
        _: ProverData,
        _: Vec<Scalar>,
        _: Scalar,
        _: Vec<u8>,
    ) -> Result<Vec<u8>, Error> {
        panic!("census must not prove")
    }
    fn verifier_terminal(
        &self,
        _: Backend,
        _: Commitment,
        _: Vec<Scalar>,
        _: Scalar,
        _: Vec<u8>,
        _: Vec<u8>,
    ) -> Result<(), Error> {
        panic!("census must not verify")
    }
    fn named_ready(
        &self,
        _: &Backend,
        _: &[u8],
        _: &[Vec<Scalar>],
    ) -> Result<Vec<(Commitment, ProverData)>, Error> {
        panic!("census must not commit")
    }
    fn group_ready(&self, _: &[batch::Shape]) -> Result<Vec<usize>, Error> {
        panic!("census must not stack")
    }
    fn stacked(&self, _: &[batch::Shape]) {
        panic!("census must not stack")
    }
    fn finalized(&self) -> bool {
        false
    }
    fn context_opened(&self) {}
    fn context_closed(&self) {}
    fn immediate(&self, _: ImmediateEvent) {
        panic!("unexpected opening")
    }
    fn receipt(&self, _: ReceiptEvent) {
        panic!("unexpected receipt")
    }
    fn failed(&self) {
        panic!("unexpected PCS failure")
    }
}

fn collect(m: &Gpt2Block, input: &Input, w: &Witness, bind: &[u8]) -> Arc<Census> {
    let obs = Arc::new(Census::default());
    let _scope = Scope::enter(obs.clone());
    // Same six collection calls and order as Gpt2Block::collect_dynamic.
    obs.label("attention_value");
    m.attention
        .collect_witnesses(m.frontend().score.value_backend(), &w.values, bind)
        .unwrap();
    obs.label("ln1");
    m.ln1
        .collect_witnesses(w.inner.score.ln1_witness().unwrap())
        .unwrap();
    obs.label("block_output_rescale");
    m.block_output
        .collect_witnesses(&w.block_output, bind)
        .unwrap();
    obs.label("ln2_and_input_rescale");
    m.ln2.collect_witnesses(&w.ln2, bind).unwrap();
    obs.label("gelu");
    m.gelu
        .collect_witnesses(&w.gelu, input.0.len(), bind)
        .unwrap();
    obs.label("score_and_softmax");
    m.frontend()
        .collect_witnesses(&w.inner, input.0.len(), bind)
        .unwrap();
    obs
}

fn output(obs: &Census, baseline: Option<&Census>, name: &str, dir: &Path) {
    let o = obs.0.lock().unwrap();
    let b = baseline.map(|x| x.0.lock().unwrap());
    let mut rows = Vec::new();
    // Chunk equality is exact after hashing; references avoid another value copy.
    let mut chunks: BTreeMap<String, Vec<(usize, usize)>> = BTreeMap::new();
    let mut unique_chunk_elements = 0usize;
    for (i, c) in o.columns.iter().enumerate() {
        let mut row = c.meta.clone();
        row["same_ordinal_as_baseline"] = b
            .as_ref()
            .and_then(|b| b.columns.get(i))
            .map(|p| json!(*p.values == *c.values))
            .unwrap_or(Value::Null);
        let mut repeated = 0;
        for (j, chunk) in c.values.chunks(4096).enumerate() {
            let mut h = Sha256::new();
            for v in chunk {
                h.update(v.to_le_bytes());
            }
            let candidates = chunks.entry(format!("{:x}", h.finalize())).or_default();
            if candidates.iter().any(|&(a, z)| {
                o.columns[a].values[z..(z + 4096).min(o.columns[a].values.len())] == *chunk
            }) {
                repeated += chunk.len();
            } else {
                unique_chunk_elements += chunk.len();
                candidates.push((i, j * 4096));
            }
        }
        row["repeated_chunk_elements"] = json!(repeated);
        rows.push(row);
    }
    let report = json!({"sample":name,"registration_calls":o.events,"columns":rows,"source_tags":o.sources,"chunk_elements":4096,"unique_chunk_elements":unique_chunk_elements,
        "cross_sample_comparison":"exact canonical field values at same registration ordinal; not a static-data proof"});
    std::fs::write(
        dir.join(format!("{name}.json")),
        serde_json::to_vec_pretty(&report).unwrap(),
    )
    .unwrap();
}

#[test]
#[ignore = "requires preserved real inputs, explicit census output directory and lease"]
fn real_forward_census() {
    let dir = std::env::var("ZKIE_CENSUS_OUT").unwrap();
    let dir = Path::new(&dir);
    std::fs::create_dir_all(dir).unwrap();
    let (p, input) = fixture::published_fixture();
    let m = Gpt2Block::new(&p, input.0.len()).unwrap();
    let c = m.commit().unwrap();
    let ctx = m.inference(&input, &c).unwrap();
    let (y, w) = ctx
        .for_request(&m.request_key(&input, &c).unwrap())
        .unwrap();
    assert_eq!(
        y.0,
        read(Path::new(&std::env::var("ZKIE_REFERENCE60").unwrap()))
    );
    let original = collect(&m, &input, w, &request_binding(&input, y, &c));
    let saved =
        Proof::from_bytes(&std::fs::read(std::env::var("ZKIE_PUBLISHED_PROOF").unwrap()).unwrap())
            .unwrap();
    let observed = original
        .0
        .lock()
        .unwrap()
        .columns
        .iter()
        .map(|x| {
            (
                x.meta["owner"].as_str().unwrap().to_owned(),
                x.meta["part"].as_u64().unwrap() as u32,
                x.values.len().trailing_zeros() as usize,
            )
        })
        .collect::<std::collections::BTreeSet<_>>();
    let expected = saved
        .pcs_manifest
        .iter()
        .flat_map(|g| {
            g.group
                .members
                .iter()
                .map(|(id, r)| (id.owner.clone(), id.part, r.variables))
        })
        .collect();
    assert_eq!(
        observed, expected,
        "census must match actual saved proof manifest"
    );
    output(&original, None, "original500", dir);
    drop(ctx);
    if std::env::var_os("ZKIE_CENSUS_BASE_ONLY").is_some() {
        return;
    }
    for (name, sample) in [
        ("repeat500", input.clone()),
        ("window499", Input(input.0[1..].to_vec())),
        ("prefix488", Input(input.0[..488].to_vec())),
    ] {
        let ctx = m.inference(&sample, &c).unwrap();
        let (y, w) = ctx
            .for_request(&m.request_key(&sample, &c).unwrap())
            .unwrap();
        let obs = collect(&m, &sample, w, &request_binding(&sample, y, &c));
        output(&obs, Some(&original), name, dir);
    }
}

#[test]
fn source_metadata_encoding() {
    let bytes = bincode::serialize(&(
        b"range-prepared-source-v1",
        b"owner".as_slice(),
        3u32,
        -32i64,
        6u8,
        9usize,
    ))
    .unwrap();
    let (_, owner, part, min, width, n): ([u8; 24], Vec<u8>, u32, i64, u8, usize) =
        bincode::deserialize(&bytes).unwrap();
    assert_eq!(
        (owner, part, min, width, n),
        (b"owner".to_vec(), 3, -32, 6, 9)
    );
}
