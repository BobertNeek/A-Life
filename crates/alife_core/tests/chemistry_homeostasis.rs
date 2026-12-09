use alife_core::{
    ChemistryModulation, Confidence, DriveDelta, DriveSnapshot, EndocrineDelta, EndocrineSnapshot,
    HomeostaticDelta, HomeostaticParameters, HomeostaticSnapshot, RecoveryTrigger,
    ScaffoldContractError, Tick, Validate,
};

#[test]
fn snapshots_reject_nan_and_out_of_range_learning_values() {
    let drives = DriveSnapshot::baseline();
    let hormones = EndocrineSnapshot::baseline();

    assert!(drives.validate_contract().is_ok());
    assert!(hormones.validate_contract().is_ok());

    let mut nan_drive = drives;
    nan_drive.hunger = f32::NAN;
    assert_eq!(
        nan_drive.validate_contract(),
        Err(ScaffoldContractError::NonFiniteFloat)
    );

    let mut high_atp = drives;
    high_atp.brain_atp = 1.01;
    assert_eq!(
        high_atp.validate_contract(),
        Err(ScaffoldContractError::OutOfRangeDriveHormone)
    );

    let mut low_atp = drives;
    low_atp.brain_atp = -0.01;
    assert_eq!(
        low_atp.validate_contract(),
        Err(ScaffoldContractError::OutOfRangeDriveHormone)
    );

    let mut invalid_hormone = hormones;
    invalid_hormone.dopamine = f32::INFINITY;
    assert_eq!(
        invalid_hormone.validate_contract(),
        Err(ScaffoldContractError::NonFiniteFloat)
    );

    let mut high_hormone = hormones;
    high_hormone.learning_modulator = 1.2;
    assert_eq!(
        high_hormone.validate_contract(),
        Err(ScaffoldContractError::OutOfRangeDriveHormone)
    );
}

#[test]
fn recovery_triggers_cover_hyperactivity_catatonia_sleep_pain_and_safe_idle() {
    let params = HomeostaticParameters::reference();

    let hyper = HomeostaticSnapshot::new(
        Tick::new(1),
        DriveSnapshot {
            fear: 0.95,
            ..DriveSnapshot::baseline()
        },
        EndocrineSnapshot {
            adrenaline: 0.98,
            cortisol: 0.96,
            ..EndocrineSnapshot::baseline()
        },
    )
    .unwrap();
    let hyper_recovery = ChemistryModulation::recovery_triggers(&hyper, params).unwrap();
    assert!(hyper_recovery.contains(RecoveryTrigger::SeizureHyperactivity));

    let depleted = HomeostaticSnapshot::new(
        Tick::new(2),
        DriveSnapshot {
            brain_atp: 0.03,
            ..DriveSnapshot::baseline()
        },
        EndocrineSnapshot::baseline(),
    )
    .unwrap();
    let depleted_recovery = ChemistryModulation::recovery_triggers(&depleted, params).unwrap();
    assert!(depleted_recovery.contains(RecoveryTrigger::CatatoniaEnergyHypoplasia));
    assert!(depleted_recovery.contains(RecoveryTrigger::SafeIdleFallback));

    let exhausted = HomeostaticSnapshot::new(
        Tick::new(3),
        DriveSnapshot {
            fatigue: 0.94,
            ..DriveSnapshot::baseline()
        },
        EndocrineSnapshot {
            sleep_pressure: 0.9,
            ..EndocrineSnapshot::baseline()
        },
    )
    .unwrap();
    let sleep_recovery = ChemistryModulation::recovery_triggers(&exhausted, params).unwrap();
    assert!(sleep_recovery.contains(RecoveryTrigger::FatigueSleepEntry));

    let injured = HomeostaticSnapshot::new(
        Tick::new(4),
        DriveSnapshot {
            pain: 0.91,
            ..DriveSnapshot::baseline()
        },
        EndocrineSnapshot {
            cortisol: 0.88,
            ..EndocrineSnapshot::baseline()
        },
    )
    .unwrap();
    let pain_recovery = ChemistryModulation::recovery_triggers(&injured, params).unwrap();
    assert!(pain_recovery.contains(RecoveryTrigger::PainFrustrationSpike));
}

#[test]
fn deterministic_finite_inputs_never_produce_nan_or_out_of_range_outputs() {
    let params = HomeostaticParameters::reference();
    let mut seed = 0xA17E_5EED_u64;

    for step in 1..=128 {
        let drives = DriveSnapshot {
            hunger: unit_value(&mut seed),
            fatigue: unit_value(&mut seed),
            fear: unit_value(&mut seed),
            pain: unit_value(&mut seed),
            loneliness: unit_value(&mut seed),
            curiosity: unit_value(&mut seed),
            brain_atp: unit_value(&mut seed),
            temperature_stress: unit_value(&mut seed),
            reproductive_drive: unit_value(&mut seed),
            extension: [unit_value(&mut seed), unit_value(&mut seed)],
        };
        let hormones = EndocrineSnapshot {
            adrenaline: unit_value(&mut seed),
            cortisol: unit_value(&mut seed),
            dopamine: unit_value(&mut seed),
            oxytocin: unit_value(&mut seed),
            serotonin: unit_value(&mut seed),
            acetylcholine: unit_value(&mut seed),
            learning_modulator: unit_value(&mut seed),
            developmental_hormone: unit_value(&mut seed),
            sleep_pressure: unit_value(&mut seed),
            extension: [unit_value(&mut seed), unit_value(&mut seed)],
        };
        let delta = HomeostaticDelta {
            drives: DriveDelta {
                hunger: signed_small_value(&mut seed),
                fatigue: signed_small_value(&mut seed),
                fear: signed_small_value(&mut seed),
                pain: signed_small_value(&mut seed),
                loneliness: signed_small_value(&mut seed),
                curiosity: signed_small_value(&mut seed),
                brain_atp: signed_small_value(&mut seed),
                temperature_stress: signed_small_value(&mut seed),
                reproductive_drive: signed_small_value(&mut seed),
                extension: [signed_small_value(&mut seed), signed_small_value(&mut seed)],
            },
            hormones: EndocrineDelta {
                adrenaline: signed_small_value(&mut seed),
                cortisol: signed_small_value(&mut seed),
                dopamine: signed_small_value(&mut seed),
                oxytocin: signed_small_value(&mut seed),
                serotonin: signed_small_value(&mut seed),
                acetylcholine: signed_small_value(&mut seed),
                learning_modulator: signed_small_value(&mut seed),
                developmental_hormone: signed_small_value(&mut seed),
                sleep_pressure: signed_small_value(&mut seed),
                extension: [signed_small_value(&mut seed), signed_small_value(&mut seed)],
            },
        };

        let state = HomeostaticSnapshot::new(Tick::new(step), drives, hormones).unwrap();
        let next = state
            .advance(Tick::new(step + 1), delta, params)
            .expect("finite bounded input should update");

        next.validate_contract().unwrap();
        assert!((0.0..=1.0).contains(&ChemistryModulation::learning_rate_scale(&next).unwrap()));
        assert!((0.0..=1.0).contains(&ChemistryModulation::salience_weight(&next).unwrap()));
        ChemistryModulation::motor_confidence(Confidence::new(0.5).unwrap(), &next).unwrap();
    }
}

fn unit_value(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    ((*seed >> 40) as f32) / ((1_u64 << 24) as f32)
}

fn signed_small_value(seed: &mut u64) -> f32 {
    unit_value(seed) * 0.4 - 0.2
}
