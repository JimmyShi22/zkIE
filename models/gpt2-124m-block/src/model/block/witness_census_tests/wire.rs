//! Read-only export of known public metadata encodings for byte accounting.
use super::*;
fn hex(b: &[u8]) -> String {
    b.iter().map(|v| format!("{v:02x}")).collect()
}
#[test]
#[ignore = "requires saved v34 proofs and explicit census output directory"]
fn saved_wire_metadata() {
    let dir = std::env::var("ZKIE_CENSUS_OUT").unwrap();
    let dir = Path::new(&dir);
    std::fs::create_dir_all(dir).unwrap();
    for (name, var) in [
        ("cap26", "ZKIE_CENSUS_PROOF26"),
        ("cap30", "ZKIE_CENSUS_PROOF30"),
    ] {
        let bytes = std::fs::read(std::env::var(var).unwrap()).unwrap();
        let p = Proof::research_from_v34_bytes(&bytes).unwrap();
        let mut archived = b"zkie-independent-proof-v34-isolated-opening-format".to_vec();
        archived.extend(bincode::serialize(&p).unwrap());
        assert_eq!(archived, bytes);
        let mut dictionaries: BTreeMap<String, BTreeMap<Vec<u8>, usize>> = BTreeMap::new();
        let mut manifest_fields: BTreeMap<String, u64> = BTreeMap::new();
        manifest_fields.insert("groups_vector_length".into(), 8);
        let mut views = Vec::new();
        let mut groups = Vec::new();
        let mut json_views = BTreeMap::new();
        for (g, group) in p.pcs_manifest.iter().enumerate() {
            let root = &group.group.root;
            observe(&mut dictionaries, "backend_config", &group.backend_key);
            for (name, n) in [
                (
                    "backend_config",
                    bincode::serialized_size(&group.backend_key).unwrap(),
                ),
                (
                    "group_event",
                    bincode::serialized_size(&group.group.event).unwrap(),
                ),
                ("root_and_layout", bincode::serialized_size(root).unwrap()),
                ("members_vector_length", 8),
            ] {
                *manifest_fields.entry(name.into()).or_default() += n;
            }
            for (id, representation) in &group.group.members {
                observe(&mut dictionaries, "request_namespace", &id.namespace);
                observe(&mut dictionaries, "logical_slot", &id.slot);
                observe(
                    &mut dictionaries,
                    "representation_frozen",
                    &representation.frozen,
                );
                for (name, n) in [
                    (
                        "namespace",
                        bincode::serialized_size(&id.namespace).unwrap(),
                    ),
                    ("owner", bincode::serialized_size(&id.owner).unwrap()),
                    ("slot", bincode::serialized_size(&id.slot).unwrap()),
                    ("part", 4),
                    ("variables", 8),
                    (
                        "frozen",
                        bincode::serialized_size(&representation.frozen).unwrap(),
                    ),
                ] {
                    *manifest_fields.entry(name.into()).or_default() += n;
                }
            }
            let shapes = bincode::serialize(root.shapes()).unwrap();
            for (t, (id, r)) in group.group.members.iter().enumerate() {
                let view = root.view(t).unwrap();
                let encoded = bincode::serialize(&view).unwrap();
                // The encoding is independently checked against its typed view below.
                let decoded: Commitment = bincode::deserialize(&encoded).unwrap();
                assert!(decoded == view);
                json_views.insert(
                    serde_json::to_string(&serde_json::to_value(&view).unwrap()).unwrap(),
                    json!({"group":g,"table":t,"bytes":encoded.len()}),
                );
                views.push(json!({"group":g,"table":t,"owner":id.owner,"part":id.part,"variables":r.variables,"hex":hex(&encoded),"bytes":encoded.len()}));
            }
            groups.push(json!({"group":g,"members":group.group.members.len(),"shapes":root.shapes(),
                "shapes_hex":hex(&shapes),"backend_bytes":bincode::serialized_size(&group.backend_key).unwrap(),
                "members_bytes":bincode::serialized_size(&group.group.members).unwrap(),"root_bytes":bincode::serialized_size(root).unwrap(),
                "manifest_group_bytes":bincode::serialized_size(group).unwrap()}));
        }
        let mut fields = Vec::new();
        macro_rules! field {($f:ident)=>{fields.push(json!({"field":stringify!($f),"bytes":bincode::serialized_size(&p.$f).unwrap()}));}}
        field!(pcs_manifest);
        field!(pcs_batches);
        field!(bucket);
        field!(length);
        field!(identity);
        field!(inner);
        field!(attention);
        field!(projection);
        field!(ln2);
        field!(mlp);
        field!(gelu);
        field!(mlp_output);
        field!(block_output);
        let total = fields
            .iter()
            .map(|v| v["bytes"].as_u64().unwrap())
            .sum::<u64>()
            + b"zkie-independent-proof-v34-isolated-opening-format".len() as u64;
        assert_eq!(total, bytes.len() as u64);
        let mut graph_blobs = Vec::new();
        export_graphs(
            &serde_json::to_value(&p).unwrap(),
            "proof",
            dir,
            &mut graph_blobs,
        );
        let mut paths = Vec::new();
        locate(
            &serde_json::to_value(&p).unwrap(),
            "proof",
            false,
            &json_views,
            &mut paths,
        );
        let dictionary_stats:Vec<_>=dictionaries.iter().map(|(name,entries)|{
            let count:usize=entries.values().sum();let actual:usize=entries.iter().map(|(b,n)|b.len()*n).sum();
            let simulated=8+entries.keys().map(|b|8+b.len()).sum::<usize>()+4*count;
            json!({"family":name,"occurrences":count,"unique_encodings":entries.len(),"actual_bytes":actual,"offline_dictionary_and_u32_refs_bytes":simulated})
        }).collect();
        assert_eq!(
            manifest_fields.values().sum::<u64>(),
            bincode::serialized_size(&p.pcs_manifest).unwrap()
        );
        let value = json!({"case":name,"proof_bytes":bytes.len(),"sha256":hash(&bytes),"prefix_bytes":Proof::WIRE_PREFIX.len(),"fields":fields,"groups":groups,"views":views,"typed_view_paths":paths,"graph_blobs":graph_blobs,"manifest_fields":manifest_fields,"dictionary_stats":dictionary_stats});
        std::fs::write(
            dir.join(format!("{name}-metadata.json")),
            serde_json::to_vec(&value).unwrap(),
        )
        .unwrap();
    }
}

fn locate(
    v: &Value,
    path: &str,
    in_range: bool,
    known: &BTreeMap<String, Value>,
    out: &mut Vec<Value>,
) {
    if let Value::Array(a) = v {
        if a.len() == 2 && a[1].get("shapes").is_some() {
            if let Some(meta) = known.get(&serde_json::to_string(v).unwrap()) {
                out.push(json!({"path":path,"inside_range":in_range,"view":meta}));
                return;
            }
        }
        // Opaque wire blobs are measured by exact encoded-pattern matching instead.
        if a.iter().all(Value::is_number) {
            return;
        }
        for (i, x) in a.iter().enumerate() {
            locate(x, &format!("{path}[{i}]"), in_range, known, out);
        }
    } else if let Value::Object(m) = v {
        let range = in_range
            || (m.contains_key("roots") && m.contains_key("chunks") && m.contains_key("value"));
        for (k, x) in m {
            locate(x, &format!("{path}.{k}"), range, known, out);
        }
    }
}

fn export_graphs(v: &Value, path: &str, dir: &Path, out: &mut Vec<Value>) {
    if let Value::Array(a) = v {
        if a.len() > 12 && a.iter().all(|x| x.as_u64().is_some_and(|v| v <= 255)) {
            let bytes: Vec<u8> = a.iter().map(|x| x.as_u64().unwrap() as u8).collect();
            if bytes[..4] == zkie_graph::plan::runtime::Proof::WIRE_VERSION.to_le_bytes()
                && zkie_graph::plan::runtime::Proof::from_bytes(&bytes).is_ok()
            {
                let id = hash(&bytes);
                let target = dir.join("graph-blobs");
                std::fs::create_dir_all(&target).unwrap();
                std::fs::write(target.join(format!("{id}.bin")), &bytes).unwrap();
                out.push(json!({"path":path,"blob":id,"bytes":bytes.len()}));
                return;
            }
        }
        if a.iter().all(Value::is_number) {
            return;
        }
        for (i, x) in a.iter().enumerate() {
            export_graphs(x, &format!("{path}[{i}]"), dir, out);
        }
    } else if let Value::Object(m) = v {
        for (k, x) in m {
            export_graphs(x, &format!("{path}.{k}"), dir, out);
        }
    }
}

fn observe<T: serde::Serialize>(
    d: &mut BTreeMap<String, BTreeMap<Vec<u8>, usize>>,
    name: &str,
    value: &T,
) {
    *d.entry(name.into())
        .or_default()
        .entry(bincode::serialize(value).unwrap())
        .or_default() += 1;
}
