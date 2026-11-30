use glysys::{BuildOptions, ParameterizedSystem, SystemBuilder};

#[test]
fn snapshot_preserves_solvated_topology_and_rejects_invalid_indices() {
    let system = SystemBuilder::new(BuildOptions::default())
        .unwrap()
        .prepare_pdb_str(include_str!("fixtures/dipeptide.pdb"))
        .unwrap();
    let json = system.snapshot_json().unwrap();
    let restored = ParameterizedSystem::from_snapshot_json(&json).unwrap();
    assert_eq!(system.coordinates(), restored.coordinates());
    assert_eq!(system.box_angstrom(), restored.box_angstrom());
    assert_eq!(
        system.bundle_strings().unwrap(),
        restored.bundle_strings().unwrap()
    );
    assert!(restored.report.waters > 0);
    let mut corrupt: serde_json::Value = serde_json::from_str(&json).unwrap();
    corrupt["system"]["bonds"][0]["atoms"][0] = serde_json::json!(system.atom_count());
    let error = ParameterizedSystem::from_snapshot_json(&corrupt.to_string())
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("invalid prepared-system snapshot: bond 0 (atoms ["),
        "{error}"
    );
    let mut corrupt: serde_json::Value = serde_json::from_str(&json).unwrap();
    corrupt["version"] = serde_json::json!(2);
    let error = ParameterizedSystem::from_snapshot_json(&corrupt.to_string())
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("version 2 does not match its contents"),
        "{error}"
    );
}

/// A native reader takes a snapshot of any size (a solvated 2.2M-atom system
/// is about 750 MB of text; the reader refused anything above 256 MiB); a
/// bound, when given, is named in the refusal with the size.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn snapshots_above_256_mib_are_read_and_a_given_bound_is_named() {
    let system = SystemBuilder::new(BuildOptions::default())
        .unwrap()
        .prepare_pdb_str(include_str!("fixtures/dipeptide.pdb"))
        .unwrap();
    let json = system.snapshot_json().unwrap();
    // JSON allows trailing whitespace: the same snapshot, 1 byte above the
    // WebAssembly bound
    let mut large = json.clone();
    large.push_str(&" ".repeat(glysys::WASM_SNAPSHOT_LIMIT_BYTES + 1 - json.len()));
    let restored = ParameterizedSystem::from_snapshot_json(&large).unwrap();
    assert_eq!(system.coordinates(), restored.coordinates());
    let error = ParameterizedSystem::from_snapshot_json_limited(&json, Some(json.len() - 1))
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains(&format!("prepared-system snapshot is {} bytes", json.len()))
            && error.contains(&format!("above the {}-byte", json.len() - 1)),
        "{error}"
    );
    assert!(ParameterizedSystem::from_snapshot_json_limited(&json, Some(json.len())).is_ok());
}
