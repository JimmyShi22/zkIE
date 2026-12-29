//! Saved-proof transport census; no inference or proving.
use super::*;
use std::collections::BTreeMap;

#[test]
#[ignore = "requires explicit saved proof and census output path"]
fn saved_metadata_census() {
    let original_bytes = std::fs::read(std::env::var("ZKIE_METADATA_PROOF").unwrap()).unwrap();
    let proof = if original_bytes.starts_with(Proof::WIRE_PREFIX) {
        Proof::from_bytes(&original_bytes).unwrap()
    } else {
        assert!(Proof::from_bytes(&original_bytes).is_err());
        Proof::research_from_v38_bytes(&original_bytes).unwrap()
    };
    let baseline_categories =
        if original_bytes.starts_with(b"zkie-independent-proof-v38-configured-range-strategies") {
            let sizes = proof
                .research_serialization_sizes_mode(false, false)
                .unwrap();
            assert_eq!(sizes.total(), original_bytes.len() as u64);
            Some(sizes)
        } else {
            None
        };
    let canonical = bincode::serialize(&proof).unwrap();
    let (encoded, commitment_counts) =
        zkie_core::pcs::whir::commitment_archive::research_counts(|| proof.to_bytes());
    let bytes = encoded.unwrap();
    let restored = Proof::from_bytes(&bytes).unwrap();
    assert_eq!(bincode::serialize(&restored).unwrap(), canonical);
    assert_eq!(restored.to_bytes().unwrap(), bytes);
    if let Ok(path) = std::env::var("ZKIE_METADATA_REENCODED") {
        std::fs::write(path, &bytes).unwrap();
    }

    let sizes = proof.research_serialization_sizes(false).unwrap();
    assert_eq!(sizes.total(), bytes.len() as u64);
    let (fields, layouts) = zkie_core::pcs::whir::commitment_archive::scoped(|| {
        zkie_engine::pcs::manifest_archive::scoped(|| {
            zkie_core::pcs::whir::layout::collect(|| {
                let mut fields = BTreeMap::new();
                let decode = |bytes: &[u8]| Proof::research_graph_sizes(bytes, false);
                macro_rules! field {
                    ($f:ident) => {
                        fields.insert(
                            stringify!($f),
                            zkie_core::serialization_audit::measure(&proof.$f, Some(&decode))
                                .unwrap(),
                        );
                    };
                }
                fields.insert(
                    "pcs_manifest",
                    zkie_core::serialization_audit::measure(
                        &zkie_engine::pcs::manifest_archive::Encoded(&proof.pcs_manifest),
                        None,
                    )
                    .unwrap(),
                );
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
                Ok(fields)
            })
        })
    })
    .unwrap();
    let dictionary = bincode::serialized_size(&layouts).unwrap() + 8;
    assert_eq!(
        fields.values().map(|s| s.total()).sum::<u64>()
            + dictionary
            + Proof::WIRE_PREFIX.len() as u64,
        bytes.len() as u64
    );
    let (manifest, _) = zkie_core::pcs::whir::layout::collect(|| {
        let mut fields: BTreeMap<&str, u64> = BTreeMap::new();
        fields.insert("groups_length", 8);
        for g in &proof.pcs_manifest {
            for (name, n) in [
                ("backend", bincode::serialized_size(&g.backend_key).unwrap()),
                ("event", bincode::serialized_size(&g.group.event).unwrap()),
                (
                    "root",
                    zkie_core::serialization_audit::measure(&g.group.root, None)
                        .unwrap()
                        .total(),
                ),
                ("members_length", 8),
            ] {
                *fields.entry(name).or_default() += n;
            }
            for (id, r) in &g.group.members {
                for (name, n) in [
                    (
                        "namespace",
                        bincode::serialized_size(&id.namespace).unwrap(),
                    ),
                    ("owner", bincode::serialized_size(&id.owner).unwrap()),
                    ("slot", bincode::serialized_size(&id.slot).unwrap()),
                    ("part", 4),
                    ("variables", 8),
                    ("frozen", bincode::serialized_size(&r.frozen).unwrap()),
                ] {
                    *fields.entry(name).or_default() += n;
                }
            }
        }
        Ok(fields)
    })
    .unwrap();
    // Historical full manifest fields are retained as a separate canonical inventory.
    let (compact_fields, _) = zkie_core::pcs::whir::commitment_archive::scoped(|| {
        zkie_core::pcs::whir::layout::collect(|| {
            zkie_engine::pcs::manifest_archive::research_field_sizes(&proof.pcs_manifest)
        })
    })
    .unwrap();
    assert_eq!(
        compact_fields.values().sum::<u64>(),
        fields["pcs_manifest"].total()
    );
    let result = serde_json::json!({"proof_bytes":bytes.len(),"commitment_transport":commitment_counts,"original_bytes":original_bytes.len(),"baseline_categories":baseline_categories,"canonical_manifest_fields":manifest,"compact_manifest_fields":compact_fields,"categories":sizes,"top_level_fields":fields,"layout_dictionary_and_body_length":dictionary,"envelope":Proof::WIRE_PREFIX.len()});
    let out = std::env::var("ZKIE_METADATA_OUT").unwrap();
    std::fs::write(out, serde_json::to_vec_pretty(&result).unwrap()).unwrap();
    eprintln!("metadata_census={result}");
}
