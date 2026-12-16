use super::*;

#[test]
fn actor_export_preserves_source_and_all_weight_bits_without_copying_private_or_adam_state() {
    let f =
        portable_handoff::tests::full_residual_correction_fixture_with_source(portable_handoff::tests::private_fixture);
    let seeds = CheckpointSeedsV1 {
        historical_freshness: "unknown".into(),
        excluded_ranges: vec![[1, u64::MAX]],
        pending_range: None,
    };
    let ckpt = migrate_current_training_checkpoint(&f.target, seeds).unwrap();
    let orig = ckpt.encode().unwrap();
    let src = f.root.join("disposable-current.alife-checkpoint");
    fs::write(&src, &orig).unwrap();
    let out = f.root.join("actor-export");
    let rep = export_current_actor_asset(&src, &out).unwrap();
    let bytes = fs::read(out.join("actor.alife-foundation")).unwrap();
    let exp = FoundationWeightAsset::decode_canonical(&bytes).unwrap();
    let want = ckpt.handoff.compiler_inputs.n2048_candidate_asset().unwrap();
    assert_eq!(bytes, want.encode_canonical().unwrap());
    assert_eq!(exp.digest(), want.digest());
    assert_eq!(exp.weights().len(), ckpt.handoff.actor.weights.len());
    assert!(exp.weights().iter().zip(&ckpt.handoff.actor.weights).all(|(a, b)| a.to_bits() == b.to_bits()));
    assert_eq!(fs::read(&src).unwrap(), orig);
    assert_eq!(read_current_training_checkpoint(&src).unwrap(), ckpt);
    assert_eq!(rep["source_current_sha256"], sha(&orig));
    assert_eq!(rep["asset_sha256"], sha(&bytes));
    assert_eq!(rep["all_actor_weight_bits_verified"], true);
    assert_eq!(rep["private_state_exported"], false);
    assert_eq!(rep["optimizer_state_exported"], false);
    assert_eq!(serde_json::from_slice::<Value>(&fs::read(out.join("actor-export.json")).unwrap()).unwrap(), rep);
    assert_eq!(fs::read_dir(&out).unwrap().count(), 2);
    assert!(export_current_actor_asset(&src, &out).is_err());
    assert_eq!(fs::read(out.join("actor.alife-foundation")).unwrap(), bytes);
    assert!(export_current_actor_asset(&src, &src).is_err());
    assert!(export_current_actor_asset(&src, &f.root).is_err());
    assert_eq!(fs::read(&src).unwrap(), orig);

    let (bad, rej) = (f.root.join("corrupt-current"), f.root.join("rejected-export"));
    let mut c1 = orig;
    *c1.last_mut().unwrap() ^= 1;
    let mut c2 = ckpt.clone();
    c2.life = None;
    let mut c3 = ckpt;
    c3.life.as_mut().unwrap().insert_asset("private-sidecar.bin".into(), b"corrupt");
    for payload in [c1, c2.encode().unwrap(), c3.encode().unwrap()] {
        fs::write(&bad, payload).unwrap();
        assert!(export_current_actor_asset(&bad, &rej).is_err());
        assert!(!rej.exists());
    }
}
