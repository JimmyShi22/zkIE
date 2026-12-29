//! Test-only field accounting for already saved Graph wire blobs.
use super::*;
use serde_json::{json, Value};
fn visit(v: &Value, path: &str, in_range: bool, out: &mut Vec<Value>) {
    if let Value::Array(a) = v {
        if a.len() == 2 && a[1].get("shapes").is_some() {
            let c: zkie_core::pcs::whir::Commitment = serde_json::from_value(v.clone()).unwrap();
            let bytes = bincode::serialize(&c).unwrap();
            out.push(json!({"path":path,"inside_range":in_range,"hex":bytes.iter().map(|b|format!("{b:02x}")).collect::<String>()}));
            return;
        }
        if a.iter().all(Value::is_number) {
            return;
        }
        for (i, x) in a.iter().enumerate() {
            visit(x, &format!("{path}[{i}]"), in_range, out);
        }
    } else if let Value::Object(m) = v {
        let range = in_range
            || (m.contains_key("roots") && m.contains_key("chunks") && m.contains_key("value"));
        for (k, x) in m {
            visit(x, &format!("{path}.{k}"), range, out);
        }
    }
}
#[test]
#[ignore = "requires explicit directory of existing saved Graph blobs"]
fn saved_graph_field_census() {
    let dir = std::path::PathBuf::from(std::env::var("ZKIE_CENSUS_OUT").unwrap());
    let mut blobs = Vec::new();
    for entry in std::fs::read_dir(dir.join("graph-blobs")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|s| s.to_str()) != Some("bin") {
            continue;
        }
        let bytes = std::fs::read(&path).unwrap();
        let proof = Proof::from_bytes(&bytes).unwrap();
        assert_eq!(proof.to_bytes().unwrap(), bytes);
        let v = proof
            .with_wire(|wire| serde_json::to_value(wire).map_err(|_| "json accounting"))
            .unwrap();
        let mut rows = Vec::new();
        visit(&v, "graph", false, &mut rows);
        blobs.push(json!({"blob":path.file_stem().unwrap().to_str().unwrap(),"bytes":bytes.len(),"views":rows,"categories":proof.serialization_sizes().unwrap()}));
    }
    std::fs::write(
        dir.join("graph-fields.json"),
        serde_json::to_vec(&blobs).unwrap(),
    )
    .unwrap();
}
