use super::*;

fn meal_event(
    bank: &MemoryBank,
    sequence: u64,
    contact: PhysicalContactKind,
    reward: f32,
    pain: f32,
) -> ExperiencePatch {
    observation_patch(
        bank,
        sequence,
        sequence,
        slot(0, 71, 0.4, [0., 0.8, 0.9]),
        CandidateActionFamily::Ingest,
        reward,
        pain,
        |outcome| {
            // The fixture candidate has index zero and therefore entity9000.
            outcome.physical.target_entity = Some(WorldEntityId(9000));
            outcome.physical.contact = contact;
            // A novel preparation outcome is meaningful independently of harm.
            outcome.prediction_error = NormalizedScalar::new(0.2).unwrap();
        },
    )
}

fn expected_meal(bank: &MemoryBank, tick: u64) -> f32 {
    bank.recall_frame(&probe_for_object(tick, slot(0, 71, 0.4, [0., 0.8, 0.9])))
        .unwrap()
        .context()
        .candidates[0]
        .family_value[0]
}

#[test]
fn painless_ingest_pickup_does_not_reverse_a_harmful_meal() {
    let mut bank = empty_bank();
    let meal = meal_event(&bank, 1, PhysicalContactKind::Consumed, -0.9, 0.9);
    bank.observe_sealed_patch(&meal).unwrap();
    assert!(expected_meal(&bank, 2) < -0.8);
    let pickup = meal_event(&bank, 2, PhysicalContactKind::Touch, 0.01, 0.);
    bank.observe_sealed_patch(&pickup).unwrap();
    assert_eq!(bank.len(), 2);
    assert!(expected_meal(&bank, 3) < -0.8);
    let raw = serde_json::to_vec(&bank).unwrap();
    let mut restored: MemoryBank = serde_json::from_slice(&raw).unwrap();
    assert_eq!(serde_json::to_vec(&restored).unwrap(), raw);
    assert!(expected_meal(&restored, 3) < -0.8);
    let reversal = meal_event(&restored, 3, PhysicalContactKind::Consumed, 0.8, 0.);
    restored.observe_sealed_patch(&reversal).unwrap();
    assert!(expected_meal(&restored, 4) > 0.7);
}

#[test]
fn all_unknown_legacy_bytes_and_digest_streams_are_frozen() {
    let mut bank = empty_bank();
    bank.observe_sealed_patch(&sequenced_patch(1, 1, 71, 0.4, -0.9, 0.9))
        .unwrap();
    let raw = serde_json::to_vec(&bank).unwrap();
    let profile = SensorProfileProvenance::new(
        SensorProfile::GroundedObjectSlotsV1,
        SensoryAbiVersion::CURRENT,
        TICK,
    )
    .unwrap()
    .identity();
    let mut sidecar = MemorySidecarState::new_profiled(
        ORGANISM,
        profile,
        MemoryBankConfig::new(4, 64, 4, 0.72, Confidence::new(0.).unwrap()).unwrap(),
    )
    .unwrap();
    sidecar
        .observe_sealed_patch(&sequenced_patch(1, 1, 71, 0.4, -0.9, 0.9))
        .unwrap();
    let portable = sidecar.export_active_bank().unwrap();
    // Captured before the production change on mainfc7dd78. The old fixture
    // has contact-like floats but no target-bound phase: never infer a phase.
    assert_eq!(
        blake3::hash(&raw).to_hex().as_str(),
        "9e6f708dc1ade591198a2d2e5e99a741a38a89acf70490efb9118dc1875a176c"
    );
    assert_eq!(
        blake3::hash(&serde_json::to_vec(&portable).unwrap())
            .to_hex()
            .as_str(),
        "809f2bd501e991f532cac13f33dd5498c05fbee25b28551e64190538179507cb"
    );
    assert_eq!(
        portable.records[0].canonical_digest,
        [
            5385564082496650174,
            2716643615302296869,
            12791915244069648048,
            16434942257841790803
        ]
    );
    assert_eq!(
        portable.active_bank_digest,
        [
            17353935635923336848,
            11716519859850928482,
            12877535766558527199,
            17377705246078496016
        ]
    );
    assert_eq!(portable.records[0].outcome_contact, None);
    let restored: MemoryBank = serde_json::from_slice(&raw).unwrap();
    assert_eq!(serde_json::to_vec(&restored).unwrap(), raw);
    assert!(expected_meal(&restored, 3) < -0.8);
    let restored = MemorySidecarState::restore_portable(
        profile,
        *sidecar.compaction_checkpoint(),
        portable.clone(),
        None,
    )
    .unwrap();
    assert_eq!(restored.export_active_bank().unwrap(), portable);
}
