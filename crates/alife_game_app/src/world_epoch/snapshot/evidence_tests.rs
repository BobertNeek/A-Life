use super::*;

#[test]
fn ordinary_triggers_include_physiological_emergencies_only() {
    use SleepTrigger::*;
    for trigger in [FatigueThreshold, SeizureHyperactivity, CatatoniaEnergyHypoplasia] {
        assert!(matches_trigger(Protocol::Ordinary, Some(trigger), 1));
    }
    for trigger in [ForcedRequest, RecoveryProtocol, ExtremeFatigue, UnsafeActiveState, RestOnsetV1] {
        assert!(!matches_trigger(Protocol::Ordinary, Some(trigger), 1));
    }
    assert!(matches_trigger(Protocol::RestOnsetV1, Some(RestOnsetV1), 1));
    assert!(matches_trigger(Protocol::Ordinary, None, 0));
    assert!(!matches_trigger(Protocol::Ordinary, None, 1));
}

#[test]
fn legacy_and_resumed_execution_are_distinct_and_cannot_be_mixed() -> Result<()> {
    let mut run = json!({"schema":"qualia.world_epoch.run.v1", "start_tick":0,
        "until_tick":20, "continuation_of":null});
    let mut receipt = json!({"schema":LEGACY, "run_blake3":"a".repeat(64), "save_blake3":"b".repeat(64)});
    let mut doc = json!({"tick":12});
    assert!(Segment::verify(&run, &receipt, &doc)?.parent_receipt.is_none());
    run["protocol"] = json!("ordinary");
    run["hold_completed"] = json!(false);
    run["snapshot_schema"] = json!(SCHEMA);
    assert!(Segment::verify(&run, &receipt, &doc).is_err());
    receipt["schema"] = json!(SCHEMA);
    assert!(Segment::verify(&run, &receipt, &doc).is_err());
    let segment =
        Segment { protocol: Protocol::Ordinary, start_tick: 0, parent_receipt: None, run_blake3: "a".repeat(64) };
    doc["execution"] = segment.execution(&"b".repeat(64));
    Segment::verify(&run, &receipt, &doc)?;
    run["continuation_of"] = json!({"snapshot":"do-not-open", "receipt_blake3":"c".repeat(64)});
    assert!(Segment::verify(&run, &receipt, &doc).is_err());
    doc["execution"]["continuation_receipt_blake3"] = json!("c".repeat(64));
    Segment::verify(&run, &receipt, &doc)?;
    run["start_tick"] = json!(7);
    assert!(Segment::verify(&run, &receipt, &doc).is_err());
    doc["execution"]["start_tick"] = json!(7);
    Segment::verify(&run, &receipt, &doc)?;
    doc["execution"]["hold_completed"] = json!(true);
    assert!(Segment::verify(&run, &receipt, &doc).is_err());
    Ok(())
}

#[test]
fn replacing_run_and_receipt_digest_fails_before_copy_or_gpu_restore() -> Result<()> {
    let temp = alife_storage::TemporaryDirectory::new()?;
    let root = temp.path().join("detached");
    fs::create_dir(&root)?;
    let original = json!({"schema": "qualia.world_epoch.run.v2", "snapshot_schema":SCHEMA, "protocol":"matched-control",
        "hold_completed":true,"seed":41, "start_tick":0, "until_tick":80, "continuation_of":null});
    let mut replacement = original.clone();
    replacement["schema"] = json!("qualia.world_epoch.run.v1");
    replacement["protocol"] = json!("ordinary");
    replacement["hold_completed"] = json!(false);
    write_json(&root.join("run.json"), &replacement)?;
    for name in ["save.json", "candidates.json"] {
        fs::write(root.join(name), b"{}")?;
    }
    let save_digest = hash(&root.join("save.json"))?;
    let segment = Segment {
        protocol: Protocol::MatchedControl,
        start_tick: 0,
        parent_receipt: None,
        run_blake3: blake3::hash(&serde_json::to_vec_pretty(&original)?).to_string(),
    };
    write_json(
        &root.join("observations.json"),
        &Publication { observations: &Observations::new(41), execution: segment.execution(&save_digest) },
    )?;
    let mut receipt = json!({"schema":SCHEMA, "snapshot_reopened":true,
        "run_blake3":hash(&root.join("run.json"))?, "observations_blake3":hash(&root.join("observations.json"))?,
        "save_blake3":save_digest, "candidates_blake3":save_digest, "archive_manifests_this_run":1});
    write_json(&root.join("receipt.json"), &receipt)?;
    let work = temp.path().join("work");
    let expected = "snapshot execution binding mismatch";
    assert_eq!(verify_snapshot(&root).unwrap_err().to_string(), expected);
    assert_eq!(resume(&root, &work, 80, Protocol::Ordinary).err().unwrap().to_string(), expected);
    assert!(!work.exists());
    fs::write(root.join("run.json"), serde_json::to_vec_pretty(&original)?)?;
    receipt["run_blake3"] = json!(segment.run_blake3);
    fs::write(root.join("receipt.json"), serde_json::to_vec_pretty(&receipt)?)?;
    assert_eq!(verify_snapshot(&root).unwrap_err().to_string(), "archive inventory mismatch");
    Ok(())
}
