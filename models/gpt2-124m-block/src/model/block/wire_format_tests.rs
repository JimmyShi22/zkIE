//! Ordinary proof archive format compatibility tests.
use super::*;

// Serialization-only fixture: intentionally not a valid model proof.
fn fixture() -> Proof {
    Proof {
        pcs_manifest: vec![],
        pcs_batches: vec![],
        bucket: 64,
        length: 60,
        identity: [0; 32],
        inner: bincode::deserialize(&[0u8; 3]).unwrap(),
        attention: None,
        projection: None,
        ln2: None,
        mlp: None,
        gelu: None,
        mlp_output: None,
        block_output: None,
    }
}

#[test]
fn model_wire_round_trip_and_wrong_headers() {
    let bytes = fixture().to_bytes().unwrap();
    assert_eq!(
        Proof::from_bytes(&bytes).unwrap().to_bytes().unwrap(),
        bytes
    );
    for prefix in [
        b"zkie-independent-proof-v32-pcs-logup-gkr".as_slice(),
        b"zkie-independent-proof-v33-reconstructed-openings".as_slice(),
        b"zkie-independent-proof-v34-isolated-opening-format".as_slice(),
        b"zkie-independent-proof-v35-layout-dictionary".as_slice(),
        b"zkie-independent-proof-v37-chunk-ranges".as_slice(),
        b"zkie-independent-proof-v38-configured-range-strategies".as_slice(),
    ] {
        let mut wrong = prefix.to_vec();
        wrong.extend(bincode::serialize(&fixture()).unwrap());
        assert!(matches!(
            Proof::from_bytes(&wrong),
            Err("bucket proof version")
        ));
    }
    let mut trailing = bytes;
    trailing.push(0);
    assert!(Proof::from_bytes(&trailing).is_err());
}

#[cfg(feature = "research-test-hooks")]
#[test]
#[ignore = "historical v34/v35 codec contract: run this preserved test at c1dca479; current v36 changes range proof schema"]
fn saved_v34_layout_roundtrip() {
    for var in ["ZKIE_CENSUS_PROOF26", "ZKIE_CENSUS_PROOF30"] {
        let old = std::fs::read(std::env::var(var).unwrap()).unwrap();
        assert!(Proof::from_bytes(&old).is_err());
        let original = Proof::research_from_v34_bytes(&old).unwrap();
        let canonical = bincode::serialize(&original).unwrap();
        assert_eq!(
            canonical.as_slice(),
            &old[b"zkie-independent-proof-v34-isolated-opening-format".len()..]
        );
        let compact = original.to_bytes().unwrap();
        assert!(Proof::research_from_v34_bytes(&compact).is_err());
        let restored = Proof::from_bytes(&compact).unwrap();
        assert_eq!(bincode::serialize(&restored).unwrap(), canonical);
        assert_eq!(restored.to_bytes().unwrap(), compact);
        let sizes = restored.research_serialization_sizes(false).unwrap();
        assert_eq!(sizes.total(), compact.len() as u64);
        eprintln!(
            "archive_codec {var} old={} new={} sizes={}",
            old.len(),
            compact.len(),
            serde_json::to_string(&sizes).unwrap()
        );
    }
}
#[cfg(feature = "research-test-hooks")]
#[test]
fn model_v38_reader_is_explicit_and_current_reader_rejects_it() {
    let fixture = fixture();
    let mut old = b"zkie-independent-proof-v38-configured-range-strategies".to_vec();
    old.extend(zkie_core::pcs::whir::layout::encode(&fixture).unwrap());
    assert!(Proof::from_bytes(&old).is_err());
    let decoded = Proof::research_from_v38_bytes(&old).unwrap();
    assert_eq!(
        bincode::serialize(&decoded).unwrap(),
        bincode::serialize(&fixture).unwrap()
    );
    assert!(Proof::research_from_v38_bytes(&fixture.to_bytes().unwrap()).is_err());
    old.push(0);
    assert!(Proof::research_from_v38_bytes(&old).is_err());
}

#[cfg(feature = "research-test-hooks")]
#[test]
fn model_archive_entry_retains_v32_only_contract() {
    let mut old = b"zkie-independent-proof-v32-pcs-logup-gkr".to_vec();
    old.extend(bincode::serialize(&fixture()).unwrap());
    assert!(Proof::research_from_legacy_bytes(&old).is_ok());
    assert!(Proof::from_bytes(&old).is_err());
    assert!(Proof::research_from_legacy_bytes(&fixture().to_bytes().unwrap()).is_err());
    old.push(0);
    assert!(Proof::research_from_legacy_bytes(&old).is_err());
}
