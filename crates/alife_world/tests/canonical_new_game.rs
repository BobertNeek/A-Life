use alife_core::{
    BrainCapacityClass, FoundationGeneticIdentity, FoundationWeightAsset,
    N512FounderFoundationProjection, PhysicalContactKind, SensorProfile, Tick, Validate,
};
use alife_world::{
    create_canonical_new_game, CanonicalNewGameConfig, HeadlessWorldCommand, WorldObjectKind,
};

fn phase3_game(population: u16) -> alife_world::CanonicalNewGame {
    let foundation =
        FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    create_canonical_new_game(
        &CanonicalNewGameConfig::phase3(240_824, population).unwrap(),
        &foundation,
    )
    .unwrap()
}

fn grab_registered_food(
    world: &mut alife_world::HeadlessWorld,
    organism: alife_core::OrganismId,
    entity: alife_core::WorldEntityId,
    food: alife_core::WorldEntityId,
) {
    let tick = Tick(world.tick().raw() + 1);
    let grab = alife_core::ActionCommand::structured(
        organism,
        alife_world::HeadlessActionIds::GRAB,
        alife_core::ActionKind::Hold,
        alife_core::ActionTarget::new(Some(food), None),
        alife_core::Intensity::new(1.0).unwrap(),
        alife_core::DurationTicks::new(1),
        alife_core::Confidence::new(1.0).unwrap(),
        0,
        None,
        None,
        None,
    )
    .unwrap();
    let receipt = world.apply_registered_command(&grab, entity, tick).unwrap();
    assert!(receipt.action_result.execution.succeeded);
    assert_eq!(world.entity(food).unwrap().carried_by, Some(organism));
    while world.tick() < tick {
        world.try_advance_tick().unwrap();
    }
}

#[test]
fn player_care_is_local_gene_controlled_and_survives_pending_save() {
    let game = phase3_game(1);
    let mut world = game.world;
    let (organism, entity) = world.organism_entity_ids()[0];
    let position = world.entity(entity).unwrap().position;
    let before_signature = world.canonical_signature_digest().unwrap();
    let mut control = world.clone();
    assert!(world
        .queue_player_care(organism, alife_core::Vec3f::new(100.0, 0.0, 0.0), true)
        .is_err());
    assert_eq!(
        world.canonical_signature_digest().unwrap(),
        before_signature
    );
    world.queue_player_care(organism, position, true).unwrap();
    world.queue_player_care(organism, position, true).unwrap();
    world.queue_player_care(organism, position, false).unwrap();
    let mut acting = world.clone();
    let action = HeadlessWorldCommand::idle(organism).unwrap();
    let action_receipt = acting
        .apply_registered_command(&action, entity, Tick(1))
        .unwrap();
    assert_eq!(action_receipt.action_result.body_event.player_reward, 1.0);
    assert!(action_receipt.biology_after.homeostasis.hormones.extension[0] > 0.0);
    acting.try_advance_tick().unwrap();
    let next = acting
        .apply_registered_command(&action, entity, Tick(2))
        .unwrap();
    assert_eq!(next.action_result.body_event.player_reward, 0.0);
    let before = *world
        .organism_registry()
        .get(organism)
        .unwrap()
        .biochemistry();
    let save = alife_world::PortableSaveFile::from_headless_world(
        "care",
        &world,
        alife_world::RuntimeConfig::deterministic_default(
            world.seed(),
            alife_core::BrainScaleTier::Nano512,
        ),
        alife_world::AssetManifest::empty(),
        game.creatures,
    )
    .unwrap();
    let mut restored =
        alife_world::PortableSaveFile::from_json_str(&serde_json::to_string(&save).unwrap())
            .unwrap()
            .restore_headless_world()
            .unwrap();
    world.try_advance_tick().unwrap();
    control.try_advance_tick().unwrap();
    restored.try_advance_tick().unwrap();
    assert_eq!(
        world.canonical_signature_digest().unwrap(),
        restored.canonical_signature_digest().unwrap()
    );
    let after = *world
        .organism_registry()
        .get(organism)
        .unwrap()
        .biochemistry();
    assert!(after.homeostasis.hormones.extension[0] > before.homeostasis.hormones.extension[0]);
    let untouched = control
        .organism_registry()
        .get(organism)
        .unwrap()
        .biochemistry();
    assert!(after.homeostasis.drives.loneliness <= untouched.homeostasis.drives.loneliness);
    assert!(after.homeostasis.hormones.oxytocin > untouched.homeostasis.hormones.oxytocin);
    assert!(
        alife_core::MeasuredPhysiologyTransition::new(before, after)
            .unwrap()
            .homeostatic_improvement()
            > 0.0
    );
    world.try_advance_tick().unwrap();
    let faded = *world
        .organism_registry()
        .get(organism)
        .unwrap()
        .biochemistry();
    assert!(faded.homeostasis.hormones.extension[0] < after.homeostasis.hormones.extension[0]);
    let mut neutral = alife_core::HomeostaticDelta::zero();
    neutral.hormones.extension[0] = -0.5;
    assert_eq!(after.value_profile().value_change(neutral, 0.0), 0.0);
}

#[test]
fn player_care_receipt_records_pet_and_praise_on_tick_and_survives_save() {
    use alife_world::{PlayerCareKind, PlayerCareKindSet, PresentationEvidence};
    let game = phase3_game(1);
    let mut world = game.world;
    let (organism, entity) = world.organism_entity_ids()[0];
    let position = world.entity(entity).unwrap().position;
    // No receipt before any care is unknown, not a confirmed absence:
    // a save from before receipts existed reads exactly the same way.
    assert_eq!(world.last_player_care(organism), None);
    assert!(matches!(
        world
            .presentation_snapshot()
            .organisms
            .remove(0)
            .last_player_care,
        PresentationEvidence::Unknown
    ));
    // A pet is felt on the tick that consumes it, not on the queue.
    let mut control = world.clone();
    world.queue_player_care(organism, position, false).unwrap();
    assert_eq!(world.last_player_care(organism), None);
    let tick = world.try_advance_tick().unwrap();
    control.try_advance_tick().unwrap();
    let receipt = world.last_player_care(organism).expect("pet receipt");
    assert_eq!(
        receipt.kinds,
        PlayerCareKindSet::single(PlayerCareKind::Pet)
    );
    assert_eq!(receipt.applied_tick, tick);
    let untouched_loneliness = control
        .organism_registry()
        .get(organism)
        .unwrap()
        .biochemistry()
        .homeostasis
        .drives
        .loneliness;
    assert!(receipt.loneliness_after <= untouched_loneliness);
    match world
        .presentation_snapshot()
        .organisms
        .remove(0)
        .last_player_care
    {
        PresentationEvidence::Observed {
            value,
            tick: observed_tick,
        } => {
            assert_eq!(value, receipt);
            assert_eq!(observed_tick, receipt.applied_tick);
        }
        PresentationEvidence::Unknown => panic!("expected an observed care receipt"),
    }
    // A praise overwrites the pet receipt: last only.
    world.queue_player_care(organism, position, true).unwrap();
    let tick = world.try_advance_tick().unwrap();
    let receipt = world.last_player_care(organism).expect("praise receipt");
    assert_eq!(
        receipt.kinds,
        PlayerCareKindSet::single(PlayerCareKind::Praise)
    );
    assert_eq!(receipt.applied_tick, tick);
    assert!(receipt.praise_signal_after > receipt.praise_signal_before);
    // Both queued before one tick record the {Pet, Praise} set.
    world.queue_player_care(organism, position, false).unwrap();
    world.queue_player_care(organism, position, true).unwrap();
    world.try_advance_tick().unwrap();
    let kinds = world.last_player_care(organism).unwrap().kinds;
    assert!(kinds.contains(PlayerCareKind::Pet));
    assert!(kinds.contains(PlayerCareKind::Praise));
    assert_eq!(kinds.iter().count(), 2);
    // A rejected queue records nothing and leaves the last receipt alone.
    let before = world.last_player_care(organism).unwrap();
    assert!(world
        .queue_player_care(organism, alife_core::Vec3f::new(100.0, 0.0, 0.0), true)
        .is_err());
    world.try_advance_tick().unwrap();
    assert_eq!(world.last_player_care(organism).unwrap(), before);
    // The receipt survives a save/load round trip.
    let mut creatures = game.creatures;
    for creature in &mut creatures {
        let record = world.organism_registry().get(creature.organism_id).unwrap();
        creature.mind.tick = record.biochemistry().tick;
        creature.mind.homeostasis = record.biochemistry().homeostasis;
        creature.development_tick = record.biochemistry().development.last_update_tick;
    }
    let save = alife_world::PortableSaveFile::from_headless_world(
        "care-receipt",
        &world,
        alife_world::RuntimeConfig::deterministic_default(
            world.seed(),
            alife_core::BrainScaleTier::Nano512,
        ),
        alife_world::AssetManifest::empty(),
        creatures,
    )
    .unwrap();
    let restored =
        alife_world::PortableSaveFile::from_json_str(&serde_json::to_string(&save).unwrap())
            .unwrap()
            .restore_headless_world()
            .unwrap();
    assert_eq!(restored.last_player_care(organism), Some(before));
}

/// A canonical world whose creature has no hearing port, mirroring the
/// zero-hearing case in `player_interaction_v1.rs`: a scold there is an
/// accepted input with no received dose.
fn deaf_game() -> alife_world::CanonicalNewGame {
    let mut game = phase3_game(1);
    let (id, _) = game.world.organism_entity_ids()[0];
    let mut record = game.world.organism_registry().get(id).unwrap().clone();
    // Test-only construction of an alternate validated embodiment, not a
    // production creature/save migration or acquired-state edit.
    let mut value = serde_json::to_value(record.embodiment()).unwrap();
    value["revision"] = serde_json::json!(record.embodiment().revision() + 1);
    let ports = value["sensors"].as_array().unwrap().clone();
    let old = value["sensor_calibration"].as_array().unwrap();
    let mut offset = 0;
    let mut sensors = vec![];
    let mut calibration = vec![];
    for port in ports {
        let width = port["value_lanes"].as_u64().unwrap() as usize;
        let is_hearing = port["capability"] == "Hearing";
        if !is_hearing {
            sensors.push(port);
            calibration.extend((offset..offset + width).map(|i| old[i].clone()));
        }
        offset += width;
    }
    value["sensors"] = serde_json::json!(sensors);
    value["sensor_calibration"] = serde_json::json!(calibration);
    record
        .replace_embodiment_state(serde_json::from_value(value).unwrap())
        .unwrap();
    assert_eq!(
        record
            .embodiment()
            .sensor_gain(alife_core::SensorCapability::Hearing),
        0.0
    );
    game.world.replace_organism_record_exact(record).unwrap();
    game
}

#[test]
fn player_care_receipt_records_scold_and_slap_kinds_and_mixed_sets() {
    use alife_world::{
        PlayerCareKind, PlayerCareKindSet, PlayerInteractionQueueOutcomeV1, PlayerInteractionV1,
    };
    let game = phase3_game(1);
    let mut world = game.world;
    let (organism, entity) = world.organism_entity_ids()[0];
    let position = world.entity(entity).unwrap().position;
    // A scold records the Scold kind and moves fear, never damage.
    let mut control = world.clone();
    assert_eq!(
        world
            .queue_player_interaction_v1(organism, position, PlayerInteractionV1::Scold)
            .unwrap(),
        PlayerInteractionQueueOutcomeV1::Queued
    );
    let tick = world.try_advance_tick().unwrap();
    control.try_advance_tick().unwrap();
    let receipt = world.last_player_care(organism).expect("scold receipt");
    assert_eq!(
        receipt.kinds,
        PlayerCareKindSet::single(PlayerCareKind::Scold)
    );
    assert_eq!(receipt.applied_tick, tick);
    let fear = |w: &alife_world::HeadlessWorld| {
        w.organism_registry()
            .get(organism)
            .unwrap()
            .biochemistry()
            .homeostasis
            .drives
            .fear
    };
    assert!(fear(&world) > fear(&control));
    // A slap records the Slap kind and injures, where the scold did not.
    let mut control = world.clone();
    assert_eq!(
        world
            .queue_player_interaction_v1(organism, position, PlayerInteractionV1::Slap)
            .unwrap(),
        PlayerInteractionQueueOutcomeV1::Queued
    );
    world.try_advance_tick().unwrap();
    control.try_advance_tick().unwrap();
    let receipt = world.last_player_care(organism).expect("slap receipt");
    assert_eq!(
        receipt.kinds,
        PlayerCareKindSet::single(PlayerCareKind::Slap)
    );
    let injury = |w: &alife_world::HeadlessWorld| {
        w.organism_registry()
            .get(organism)
            .unwrap()
            .biochemistry()
            .body
            .injury
    };
    assert!(injury(&world) > injury(&control));
    // Pet + scold in one tick record both kinds; the display is the scold.
    world
        .queue_player_interaction_v1(organism, position, PlayerInteractionV1::Pet)
        .unwrap();
    world
        .queue_player_interaction_v1(organism, position, PlayerInteractionV1::Scold)
        .unwrap();
    world.try_advance_tick().unwrap();
    let receipt = world.last_player_care(organism).expect("mixed receipt");
    assert!(receipt.kinds.contains(PlayerCareKind::Pet));
    assert!(receipt.kinds.contains(PlayerCareKind::Scold));
    assert_eq!(receipt.kinds.iter().count(), 2);
    assert_eq!(receipt.display_kind(), Some(PlayerCareKind::Scold));
    // Scold + slap record both; the display is the slap.
    world
        .queue_player_interaction_v1(organism, position, PlayerInteractionV1::Scold)
        .unwrap();
    world
        .queue_player_interaction_v1(organism, position, PlayerInteractionV1::Slap)
        .unwrap();
    world.try_advance_tick().unwrap();
    let receipt = world
        .last_player_care(organism)
        .expect("negative mix receipt");
    assert!(receipt.kinds.contains(PlayerCareKind::Scold));
    assert!(receipt.kinds.contains(PlayerCareKind::Slap));
    assert_eq!(receipt.display_kind(), Some(PlayerCareKind::Slap));
    // The mixed receipt survives a save/load round trip as a set.
    let mut creatures = game.creatures;
    for creature in &mut creatures {
        let record = world.organism_registry().get(creature.organism_id).unwrap();
        creature.mind.tick = record.biochemistry().tick;
        creature.mind.homeostasis = record.biochemistry().homeostasis;
        creature.development_tick = record.biochemistry().development.last_update_tick;
    }
    let save = alife_world::PortableSaveFile::from_headless_world(
        "care-receipt-mixed",
        &world,
        alife_world::RuntimeConfig::deterministic_default(
            world.seed(),
            alife_core::BrainScaleTier::Nano512,
        ),
        alife_world::AssetManifest::empty(),
        creatures,
    )
    .unwrap();
    let restored =
        alife_world::PortableSaveFile::from_json_str(&serde_json::to_string(&save).unwrap())
            .unwrap()
            .restore_headless_world()
            .unwrap();
    assert_eq!(
        restored.last_player_care(organism),
        world.last_player_care(organism)
    );
}

#[test]
fn player_familiarity_builds_on_pet_and_praise_erodes_on_scold_and_slap_and_survives_save() {
    use alife_world::{PlayerFamiliarityBand, PlayerInteractionV1, PresentationEvidence};
    let game = phase3_game(1);
    let mut world = game.world;
    let (organism, entity) = world.organism_entity_ids()[0];
    let position = world.entity(entity).unwrap().position;
    // No record before any care is unknown, not a confirmed absence:
    // a save from before familiarity existed reads exactly the same way.
    assert_eq!(world.last_player_familiarity(organism), None);
    assert!(matches!(
        world
            .presentation_snapshot()
            .organisms
            .remove(0)
            .familiarity,
        PresentationEvidence::Unknown
    ));
    // A pet is felt on the tick that consumes it, not on the queue.
    world
        .queue_player_interaction_v1(organism, position, PlayerInteractionV1::Pet)
        .unwrap();
    assert_eq!(world.last_player_familiarity(organism), None);
    let tick = world.try_advance_tick().unwrap();
    let record = world
        .last_player_familiarity(organism)
        .expect("pet familiarity");
    // The ticks between interactions decay the stored value by ~1e-5
    // per tick; the 1e-4 tolerance absorbs that without hiding a delta.
    assert!((record.value - 0.06).abs() < 1e-4);
    assert_eq!(record.last_interaction_tick, tick);
    assert_eq!(record.interactions, 1);
    assert_eq!(record.band(), PlayerFamiliarityBand::Stranger);
    // Praise adds on top of the pet.
    world
        .queue_player_interaction_v1(organism, position, PlayerInteractionV1::Praise)
        .unwrap();
    world.try_advance_tick().unwrap();
    let record = world
        .last_player_familiarity(organism)
        .expect("praise familiarity");
    assert!((record.value - 0.10).abs() < 1e-4);
    assert_eq!(record.interactions, 2);
    // A scold costs more than a praise built: the asymmetry is the point.
    world
        .queue_player_interaction_v1(organism, position, PlayerInteractionV1::Scold)
        .unwrap();
    world.try_advance_tick().unwrap();
    let record = world
        .last_player_familiarity(organism)
        .expect("scold familiarity");
    assert!((record.value - 0.0).abs() < 1e-4);
    assert_eq!(record.band(), PlayerFamiliarityBand::Stranger);
    // A slap drives it negative. The snapshot carries the same record
    // decayed to the snapshot tick (here the last interaction tick, so
    // the value is unchanged) and stamps the last interaction, not the
    // observation time.
    world
        .queue_player_interaction_v1(organism, position, PlayerInteractionV1::Slap)
        .unwrap();
    let tick = world.try_advance_tick().unwrap();
    let record = world
        .last_player_familiarity(organism)
        .expect("slap familiarity");
    assert!((record.value - -0.15).abs() < 1e-4);
    assert_eq!(record.band(), PlayerFamiliarityBand::Uneasy);
    assert_eq!(record.interactions, 4);
    match world
        .presentation_snapshot()
        .organisms
        .remove(0)
        .familiarity
    {
        PresentationEvidence::Observed {
            value,
            tick: observed_tick,
        } => {
            assert_eq!(value, record);
            assert_eq!(observed_tick, record.last_interaction_tick);
            assert_eq!(observed_tick, tick);
        }
        PresentationEvidence::Unknown => panic!("expected an observed familiarity record"),
    }
    // The record survives a save/load round trip with its tick and
    // count intact.
    let mut creatures = game.creatures;
    for creature in &mut creatures {
        let record = world.organism_registry().get(creature.organism_id).unwrap();
        creature.mind.tick = record.biochemistry().tick;
        creature.mind.homeostasis = record.biochemistry().homeostasis;
        creature.development_tick = record.biochemistry().development.last_update_tick;
    }
    let save = alife_world::PortableSaveFile::from_headless_world(
        "familiarity",
        &world,
        alife_world::RuntimeConfig::deterministic_default(
            world.seed(),
            alife_core::BrainScaleTier::Nano512,
        ),
        alife_world::AssetManifest::empty(),
        creatures,
    )
    .unwrap();
    let restored =
        alife_world::PortableSaveFile::from_json_str(&serde_json::to_string(&save).unwrap())
            .unwrap()
            .restore_headless_world()
            .unwrap();
    assert_eq!(restored.last_player_familiarity(organism), Some(record));
}

#[test]
fn player_familiarity_records_nothing_for_a_zero_hearing_scold() {
    use alife_world::{PlayerInteractionQueueOutcomeV1, PlayerInteractionV1};
    let game = deaf_game();
    let mut world = game.world;
    let (organism, entity) = world.organism_entity_ids()[0];
    let position = world.entity(entity).unwrap().position;
    assert_eq!(
        world
            .queue_player_interaction_v1(organism, position, PlayerInteractionV1::Scold)
            .unwrap(),
        PlayerInteractionQueueOutcomeV1::NoReceivedDose
    );
    world.try_advance_tick().unwrap();
    assert_eq!(world.last_player_familiarity(organism), None);
}

#[test]
fn player_familiarity_decays_toward_neutral_with_a_one_hour_half_life() {
    use alife_world::PlayerFamiliarity;
    let record = PlayerFamiliarity {
        value: 0.8,
        last_interaction_tick: Tick::new(100),
        interactions: 3,
    };
    // No time passed: the value is current.
    assert!((record.at_tick(Tick::new(100)).value - 0.8).abs() < 1e-6);
    // One half-life later: halved, tick and count unchanged.
    let halved = record.at_tick(Tick::new(100 + PlayerFamiliarity::HALF_LIFE_TICKS));
    assert!((halved.value - 0.4).abs() < 1e-6);
    assert_eq!(halved.last_interaction_tick, Tick::new(100));
    assert_eq!(halved.interactions, 3);
    // Two half-lives: quartered. Negative values decay toward zero too.
    let quartered = record.at_tick(Tick::new(100 + 2 * PlayerFamiliarity::HALF_LIFE_TICKS));
    assert!((quartered.value - 0.2).abs() < 1e-6);
    let wary = PlayerFamiliarity {
        value: -0.8,
        last_interaction_tick: Tick::new(100),
        interactions: 1,
    };
    assert!(
        (wary
            .at_tick(Tick::new(100 + PlayerFamiliarity::HALF_LIFE_TICKS))
            .value
            - -0.4)
            .abs()
            < 1e-6
    );
    // A tick before the last interaction never moves the value backwards.
    assert!((record.at_tick(Tick::new(99)).value - 0.8).abs() < 1e-6);
}

#[test]
fn player_familiarity_bands_split_trust_from_wariness_with_stranger_in_the_middle() {
    use alife_world::{PlayerFamiliarity, PlayerFamiliarityBand};
    let band = |value: f32| {
        PlayerFamiliarity {
            value,
            last_interaction_tick: Tick::new(0),
            interactions: 0,
        }
        .band()
    };
    assert_eq!(band(1.0), PlayerFamiliarityBand::Trusting);
    assert_eq!(band(0.5), PlayerFamiliarityBand::Trusting);
    assert_eq!(band(0.49), PlayerFamiliarityBand::Familiar);
    assert_eq!(band(0.15), PlayerFamiliarityBand::Familiar);
    assert_eq!(band(0.14), PlayerFamiliarityBand::Stranger);
    assert_eq!(band(0.0), PlayerFamiliarityBand::Stranger);
    assert_eq!(band(-0.14), PlayerFamiliarityBand::Stranger);
    assert_eq!(band(-0.15), PlayerFamiliarityBand::Uneasy);
    assert_eq!(band(-0.49), PlayerFamiliarityBand::Uneasy);
    assert_eq!(band(-0.5), PlayerFamiliarityBand::Wary);
    assert_eq!(band(-1.0), PlayerFamiliarityBand::Wary);
}

#[test]
fn player_familiarity_clamps_at_both_ends_of_the_scale() {
    use alife_world::PlayerInteractionV1;
    let game = phase3_game(1);
    let mut world = game.world;
    let (organism, entity) = world.organism_entity_ids()[0];
    let position = world.entity(entity).unwrap().position;
    // Seventeen pets would build 1.02 without the clamp.
    for _ in 0..17 {
        world
            .queue_player_interaction_v1(organism, position, PlayerInteractionV1::Pet)
            .unwrap();
        world.try_advance_tick().unwrap();
    }
    assert_eq!(world.last_player_familiarity(organism).unwrap().value, 1.0);
    // Fourteen slaps from full trust would erode to -1.10.
    for _ in 0..14 {
        world
            .queue_player_interaction_v1(organism, position, PlayerInteractionV1::Slap)
            .unwrap();
        world.try_advance_tick().unwrap();
    }
    assert_eq!(world.last_player_familiarity(organism).unwrap().value, -1.0);
}

#[test]
fn player_care_receipt_records_nothing_for_a_zero_hearing_scold() {
    use alife_world::{PlayerInteractionQueueOutcomeV1, PlayerInteractionV1};
    let game = deaf_game();
    let mut world = game.world;
    let (organism, entity) = world.organism_entity_ids()[0];
    let position = world.entity(entity).unwrap().position;
    // The queue is accepted but receives no dose, and changes nothing.
    let before = world.canonical_signature_digest().unwrap();
    assert_eq!(
        world
            .queue_player_interaction_v1(organism, position, PlayerInteractionV1::Scold)
            .unwrap(),
        PlayerInteractionQueueOutcomeV1::NoReceivedDose
    );
    assert_eq!(world.canonical_signature_digest().unwrap(), before);
    world.try_advance_tick().unwrap();
    assert_eq!(world.last_player_care(organism), None);
    // Praise is not hearing-gated: the same creature still queues it.
    assert_eq!(
        world
            .queue_player_interaction_v1(organism, position, PlayerInteractionV1::Praise)
            .unwrap(),
        PlayerInteractionQueueOutcomeV1::Queued
    );
}

#[test]
fn player_care_receipt_loads_slice2_single_kind_strings() {
    use alife_world::{PlayerCareKind, PlayerCareKindSet, PlayerCareReceipt};
    let game = phase3_game(1);
    let mut world = game.world;
    let (organism, entity) = world.organism_entity_ids()[0];
    let position = world.entity(entity).unwrap().position;
    world.queue_player_care(organism, position, false).unwrap();
    world.try_advance_tick().unwrap();
    let receipt = world.last_player_care(organism).unwrap();
    // Rewrite to the slice-2 shape: one kind string under "kind".
    let mut value = serde_json::to_value(receipt).unwrap();
    value.as_object_mut().unwrap().remove("kinds");
    value
        .as_object_mut()
        .unwrap()
        .insert("kind".into(), serde_json::json!("Pet"));
    let loaded: PlayerCareReceipt = serde_json::from_value(value).unwrap();
    assert_eq!(loaded, receipt);
    // The removed pair loads as both kinds.
    let mut value = serde_json::to_value(receipt).unwrap();
    value.as_object_mut().unwrap().remove("kinds");
    value
        .as_object_mut()
        .unwrap()
        .insert("kind".into(), serde_json::json!("TouchAndPraise"));
    let loaded: PlayerCareReceipt = serde_json::from_value(value).unwrap();
    assert!(loaded.kinds.contains(PlayerCareKind::Pet));
    assert!(loaded.kinds.contains(PlayerCareKind::Praise));
    assert_eq!(loaded.kinds.iter().count(), 2);
    let mut expected = PlayerCareKindSet::empty();
    expected.insert(PlayerCareKind::Pet);
    expected.insert(PlayerCareKind::Praise);
    assert_eq!(loaded.kinds, expected);
    // And the new shape round-trips as written.
    let round: PlayerCareReceipt =
        serde_json::from_str(&serde_json::to_string(&receipt).unwrap()).unwrap();
    assert_eq!(round, receipt);
}
#[test]
fn food_and_toy_variants_have_physical_gene_controlled_and_persistent_effects() {
    use alife_core::{
        ActionCommand, ActionKind, ActionTarget, AlleleSide, BiochemicalSourceLocus,
        BodyEventDelta, Confidence, DurationTicks, Intensity, Vec3f,
    };
    use alife_world::{FoodVariety, HeadlessActionIds};
    let game = phase3_game(1);
    let mut world = game.world;
    let (organism, entity) = world.organism_entity_ids()[0];
    let position = world.entity(entity).unwrap().position;
    let food = world.entity_id("food-01").unwrap();
    assert_eq!(
        FoodVariety::from_seed(world.seed() / 12),
        FoodVariety::Fruit,
        "the scenario recipe changes this world's initial Seed food to Fruit"
    );
    assert_eq!(
        world.entity(food).unwrap().nutrition,
        FoodVariety::Seed.nutrition()
    );
    let mut foods = Vec::new();
    for variety in [FoodVariety::Fruit, FoodVariety::Root, FoodVariety::Seed] {
        let mut trial = world.clone();
        trial.set_food_variety(food, variety).unwrap();
        trial.editor_move_object(food, position).unwrap();
        grab_registered_food(&mut trial, organism, entity, food);
        let object = trial.entity(food).unwrap().clone();
        let command = ActionCommand::structured(
            organism,
            HeadlessActionIds::EAT,
            ActionKind::Interact,
            ActionTarget::new(Some(food), None),
            Intensity::new(1.0).unwrap(),
            DurationTicks::new(1),
            Confidence::new(1.0).unwrap(),
            0,
            None,
            None,
            None,
        )
        .unwrap();
        let receipt = trial
            .apply_registered_command(&command, entity, Tick(2))
            .unwrap();
        assert!(receipt.action_result.execution.succeeded);
        assert_eq!(
            receipt.action_result.body_event.nutrition,
            variety.nutrition()
        );
        assert!(trial.entity(food).unwrap().consumed);
        let first_body_event = receipt.action_result.body_event;
        trial.try_advance_tick().unwrap();
        // Reload while consumed: regrowth must retain the changed recipe too.
        let mut creatures = game.creatures.clone();
        for creature in &mut creatures {
            let record = trial.organism_registry().get(creature.organism_id).unwrap();
            creature.mind.tick = record.biochemistry().tick;
            creature.mind.homeostasis = record.biochemistry().homeostasis;
            creature.development_tick = record.biochemistry().development.last_update_tick;
        }
        let save = alife_world::PortableSaveFile::from_headless_world(
            "regrowing-variety",
            &trial,
            alife_world::RuntimeConfig::deterministic_default(
                trial.seed(),
                alife_core::BrainScaleTier::Nano512,
            ),
            alife_world::AssetManifest::empty(),
            creatures,
        )
        .unwrap();
        let mut restored =
            alife_world::PortableSaveFile::from_json_str(&serde_json::to_string(&save).unwrap())
                .unwrap()
                .restore_headless_world()
                .unwrap();
        let resource = trial
            .ecology()
            .resources
            .iter()
            .find(|r| r.object_id == food)
            .unwrap();
        let regrow_tick =
            resource.consumed_at_tick.unwrap().raw() + u64::from(resource.regrow_after_ticks);
        while trial.tick().raw() < regrow_tick {
            trial.try_advance_tick().unwrap();
            restored.try_advance_tick().unwrap();
        }
        assert!(!trial.entity(food).unwrap().consumed);
        assert_eq!(trial.entity(food).unwrap().nutrition, variety.nutrition());
        assert_eq!(
            trial.entity(food).unwrap().grounded_physical,
            object.grounded_physical
        );
        assert_eq!(
            trial.canonical_signature_digest().unwrap(),
            restored.canonical_signature_digest().unwrap()
        );
        grab_registered_food(&mut trial, organism, entity, food);
        grab_registered_food(&mut restored, organism, entity, food);
        let next_tick = Tick(trial.tick().raw() + 1);
        let second = trial
            .apply_registered_command(&command, entity, next_tick)
            .unwrap();
        let loaded_second = restored
            .apply_registered_command(&command, entity, next_tick)
            .unwrap();
        assert!(second.action_result.execution.succeeded);
        assert!(loaded_second.action_result.execution.succeeded);
        assert_eq!(
            second.action_result.execution.physical,
            loaded_second.action_result.execution.physical
        );
        assert_eq!(
            second.action_result.body_event,
            loaded_second.action_result.body_event
        );
        assert_eq!(
            second.action_result.body_event.nutrition,
            variety.nutrition()
        );
        assert_eq!(
            second.action_result.body_event.energy,
            first_body_event.energy
        );
        assert_eq!(second.biology_after, loaded_second.biology_after);
        foods.push((object.nutrition, object.grounded_physical));
    }
    assert!(foods.windows(2).all(|pair| pair[0].0 != pair[1].0
        && pair[0].1.color != pair[1].1.color
        && pair[0].1.chemical != pair[1].1.chemical));
    let ball = world.spawn_toy("test-ball", position, true).unwrap();
    let station = world
        .spawn_toy(
            "test-station",
            Vec3f::new(position.x + 0.1, position.y, position.z),
            false,
        )
        .unwrap();
    let command = |action, target| {
        ActionCommand::structured(
            organism,
            action,
            ActionKind::Interact,
            ActionTarget::new(Some(target), None),
            Intensity::new(1.0).unwrap(),
            DurationTicks::new(1),
            Confidence::new(1.0).unwrap(),
            0,
            None,
            None,
            None,
        )
        .unwrap()
    };
    let baseline = world.clone();
    let get = world
        .apply_registered_command(&command(HeadlessActionIds::GRAB, ball), entity, Tick(1))
        .unwrap();
    assert!(get.action_result.execution.succeeded);
    assert_eq!(world.entity(ball).unwrap().carried_by, Some(organism));
    world.try_advance_tick().unwrap();
    let release = world
        .apply_registered_command(&command(HeadlessActionIds::GRAB, ball), entity, Tick(2))
        .unwrap();
    assert!(release.action_result.execution.succeeded);
    assert_eq!(world.entity(ball).unwrap().carried_by, None);
    world.try_advance_tick().unwrap();
    for toy in [ball, station] {
        let mut trial = baseline.clone();
        let play = trial
            .apply_registered_command(&command(HeadlessActionIds::PLAY, toy), entity, Tick(1))
            .unwrap();
        assert!(play.action_result.execution.succeeded);
        if toy == ball {
            assert_eq!(
                play.action_result.phase,
                alife_world::ActionPhase::Preparation
            );
            assert_eq!(play.action_result.body_event.play_stimulation, 0.0);
            assert_eq!(trial.entity(toy).unwrap().carried_by, Some(organism));
            trial.try_advance_tick().unwrap();
            let activation = trial
                .apply_registered_command(&command(HeadlessActionIds::PLAY, toy), entity, Tick(2))
                .unwrap();
            assert_eq!(
                activation.action_result.phase,
                alife_world::ActionPhase::Completed
            );
            assert_eq!(activation.action_result.body_event.play_stimulation, 1.0);
        } else {
            assert_eq!(play.action_result.body_event.play_stimulation, 1.0);
            assert_eq!(
                trial.entity(toy).unwrap().position,
                baseline.entity(toy).unwrap().position
            );
            assert_eq!(trial.entity(toy).unwrap().carried_by, None);
        }
        assert!(!trial.entity(toy).unwrap().consumed);
        let mut trial = baseline.clone();
        assert!(
            !trial
                .apply_registered_command(&command(HeadlessActionIds::EAT, toy), entity, Tick(1))
                .unwrap()
                .action_result
                .execution
                .succeeded
        );
    }
    let mut trial = baseline.clone();
    assert!(
        !trial
            .apply_registered_command(&command(HeadlessActionIds::GRAB, station), entity, Tick(1))
            .unwrap()
            .action_result
            .execution
            .succeeded
    );
    trial.try_advance_tick().unwrap();
    trial
        .editor_move_object(
            station,
            Vec3f::new(position.x + 10.0, position.y, position.z),
        )
        .unwrap();
    assert!(
        !trial
            .apply_registered_command(&command(HeadlessActionIds::PLAY, station), entity, Tick(2))
            .unwrap()
            .action_result
            .execution
            .succeeded
    );
    // Same physical play: new toys satisfy curiosity, familiar toys relieve boredom.
    let channel = alife_core::ChannelCommand::new(
        alife_core::MotorChannel::Manipulation,
        HeadlessActionIds::PLAY,
        Some(ActionTarget::new(Some(ball), None)),
        Vec3f::ZERO,
        Intensity::new(1.0).unwrap(),
        DurationTicks::new(1),
        0.0,
        Confidence::new(1.0).unwrap(),
        0,
    )
    .unwrap();
    let mut bundle = alife_core::MotorCommandBundle::new(
        organism,
        alife_core::ExperienceSequenceId(1),
        baseline.tick(),
        vec![channel],
    )
    .unwrap();
    let neural_at = |tick| {
        alife_core::NeuralEmissionFrame::new(
            tick,
            1,
            vec![alife_core::NeuralEmission::new(
                alife_core::NeuralEmissionClass::ExecutiveSustain,
                0.0,
                1.0,
            )
            .unwrap()],
        )
        .unwrap()
    };
    let neural = neural_at(baseline.tick());
    let mut new_toy = baseline.clone();
    let mut familiar_toy = baseline.clone();
    for (world, novelty) in [(&mut new_toy, 1.0), (&mut familiar_toy, 0.0)] {
        let preparation = world
            .apply_registered_motor_bundle_with_perceived_novelty_in_staged_tick(
                &bundle,
                entity,
                &neural,
                novelty,
                &[(ball, novelty)],
            )
            .unwrap();
        assert_eq!(
            preparation.channel_receipts[0].phase,
            alife_world::ActionPhase::Preparation
        );
        assert_eq!(preparation.body_event.play_stimulation, 0.0);
        assert_eq!(preparation.body_event.investigation, 0.0);
        world.try_advance_tick().unwrap();
    }
    bundle.tick = new_toy.tick();
    bundle.sequence_id = alife_core::ExperienceSequenceId(2);
    let active_neural = neural_at(new_toy.tick());
    let new_play = new_toy
        .apply_registered_motor_bundle_with_perceived_novelty_in_staged_tick(
            &bundle,
            entity,
            &active_neural,
            1.0,
            &[(ball, 1.0)],
        )
        .unwrap();
    let familiar_play = familiar_toy
        .apply_registered_motor_bundle_with_perceived_novelty_in_staged_tick(
            &bundle,
            entity,
            &active_neural,
            0.0,
            &[(ball, 0.0)],
        )
        .unwrap();
    assert_eq!(new_play.body_event.play_stimulation, 0.0);
    assert_eq!(new_play.body_event.investigation, 1.0);
    assert_eq!(familiar_play.body_event.play_stimulation, 1.0);
    assert_eq!(
        new_toy.entity(ball).unwrap().position,
        familiar_toy.entity(ball).unwrap().position
    );
    // Looking at a familiar ball must not make a different, new station
    // relieve boredom. Each channel uses its own physical interaction target.
    let inspect = alife_core::ChannelCommand::new(
        alife_core::MotorChannel::Posture,
        ActionKind::Inspect.canonical_id(),
        Some(ActionTarget::new(Some(ball), None)),
        Vec3f::ZERO,
        Intensity::new(1.0).unwrap(),
        DurationTicks::new(1),
        0.0,
        Confidence::new(1.0).unwrap(),
        0,
    )
    .unwrap();
    let mut play = bundle.channels[0].clone();
    play.target = Some(ActionTarget::new(Some(station), None));
    let mixed = alife_core::MotorCommandBundle::new(
        organism,
        alife_core::ExperienceSequenceId(1),
        baseline.tick(),
        vec![inspect, play],
    )
    .unwrap();
    let mut mixed_world = baseline.clone();
    let mixed_play = mixed_world
        .apply_registered_motor_bundle_with_perceived_novelty_in_staged_tick(
            &mixed,
            entity,
            &neural,
            0.0,
            &[(ball, 0.0), (station, 1.0)],
        )
        .unwrap();
    assert!(mixed_play.succeeded);
    assert_eq!(mixed_play.body_event.play_stimulation, 0.0);
    assert_eq!(mixed_play.body_event.investigation, 1.0);
    // The chemical response is inherited and can be silenced by its gene.
    let record = baseline.organism_registry().get(organism).unwrap();
    let mut genome = record.genome().clone();
    let index = genome
        .chemistry
        .graph
        .expressed()
        .emitters()
        .iter()
        .position(|row| row.source == BiochemicalSourceLocus::PlayStimulation)
        .unwrap();
    for side in [AlleleSide::Maternal, AlleleSide::Paternal] {
        genome.chemistry.graph = genome
            .chemistry
            .graph
            .clone()
            .with_emitter_gain(side, index, 0.0)
            .unwrap();
    }
    let no_play = genome.express().unwrap();
    let mut chemistry = *record.biochemistry();
    for tick in 1..=600 {
        chemistry = chemistry
            .advance(Tick(tick), BodyEventDelta::zero(), record.phenotype())
            .unwrap();
    }
    let stimulus = BodyEventDelta {
        play_stimulation: 1.0,
        ..BodyEventDelta::zero()
    };
    let pleased = chemistry
        .advance(Tick(601), stimulus, record.phenotype())
        .unwrap();
    let unchanged = chemistry.advance(Tick(601), stimulus, &no_play).unwrap();
    assert!(pleased.homeostasis.drives.extension[0] < unchanged.homeostasis.drives.extension[0]);
    let relief = alife_core::MeasuredPhysiologyTransition::new(chemistry, pleased)
        .unwrap()
        .homeostatic_improvement();
    assert!(relief > 0.0);
    // Novel stimuli raise curiosity; investigation relieves it through genes.
    let novelty = BodyEventDelta {
        perceived_novelty: 1.0,
        ..BodyEventDelta::zero()
    };
    let curious = chemistry
        .advance(Tick(601), novelty, record.phenotype())
        .unwrap();
    let neutral = chemistry
        .advance(Tick(601), BodyEventDelta::zero(), record.phenotype())
        .unwrap();
    assert!(curious.homeostasis.drives.curiosity > neutral.homeostasis.drives.curiosity);
    let investigated = curious
        .advance(
            Tick(602),
            BodyEventDelta {
                investigation: 1.0,
                ..BodyEventDelta::zero()
            },
            record.phenotype(),
        )
        .unwrap();
    let uninvolved = curious
        .advance(Tick(602), BodyEventDelta::zero(), record.phenotype())
        .unwrap();
    assert!(investigated.homeostasis.drives.curiosity < uninvolved.homeostasis.drives.curiosity);
    let mut genome = record.genome().clone();
    let index = genome
        .chemistry
        .graph
        .expressed()
        .emitters()
        .iter()
        .position(|row| row.source == BiochemicalSourceLocus::PerceivedNovelty)
        .unwrap();
    for side in [AlleleSide::Maternal, AlleleSide::Paternal] {
        genome.chemistry.graph = genome
            .chemistry
            .graph
            .clone()
            .with_emitter_gain(side, index, 0.0)
            .unwrap();
    }
    let silenced = chemistry
        .advance(Tick(601), novelty, &genome.express().unwrap())
        .unwrap();
    assert_eq!(
        silenced.homeostasis.drives.curiosity,
        neutral.homeostasis.drives.curiosity
    );
    // Save summaries describe the current authoritative biology after play.
    let mut creatures = game.creatures;
    for creature in &mut creatures {
        let record = world.organism_registry().get(creature.organism_id).unwrap();
        creature.mind.tick = record.biochemistry().tick;
        creature.mind.homeostasis = record.biochemistry().homeostasis;
        creature.development_tick = record.biochemistry().development.last_update_tick;
    }
    let save = alife_world::PortableSaveFile::from_headless_world(
        "variety",
        &world,
        alife_world::RuntimeConfig::deterministic_default(
            world.seed(),
            alife_core::BrainScaleTier::Nano512,
        ),
        alife_world::AssetManifest::empty(),
        creatures,
    )
    .unwrap();
    let restored =
        alife_world::PortableSaveFile::from_json_str(&serde_json::to_string(&save).unwrap())
            .unwrap()
            .restore_headless_world()
            .unwrap();
    assert_eq!(world.object_snapshots(), restored.object_snapshots());
    assert_eq!(
        world.canonical_signature_digest().unwrap(),
        restored.canonical_signature_digest().unwrap()
    );
}

#[test]
fn canonical_new_game_creates_exact_requested_population() {
    let foundation =
        FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();

    for population in [1, 4, 6, 8] {
        let game = create_canonical_new_game(
            &CanonicalNewGameConfig::phase3(240_824, population).unwrap(),
            &foundation,
        )
        .unwrap();

        assert_eq!(game.receipt.requested_population, population);
        assert_eq!(
            game.world.organism_registry().len(),
            usize::from(population)
        );
        assert_eq!(game.creatures.len(), usize::from(population));
        assert_eq!(game.receipt.founders.len(), usize::from(population));
    }
}

#[test]
fn canonical_new_game_rejects_population_outside_phase3_bounds() {
    assert!(CanonicalNewGameConfig::phase3(1, 0).is_err());
    assert!(CanonicalNewGameConfig::phase3(1, 9).is_err());
    assert!(CanonicalNewGameConfig::phase3(0, 6).is_err());
}

#[test]
fn rendered_performance_cohort_admits_distinct_founders_on_the_shared_island() {
    let foundation =
        FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    for population in [1, 10, 25, 50] {
        let config = CanonicalNewGameConfig::rendered_performance(11, population).unwrap();
        let mut game =
            alife_world::create_canonical_rendered_performance_cohort(&config, &foundation, None)
                .unwrap();
        if population > 8 {
            assert!(create_canonical_new_game(&config, &foundation).is_err());
        }
        game.world.enable_island_for_new_game().unwrap();
        assert_eq!(game.creatures.len(), usize::from(population));
        assert_eq!(
            game.world.organism_registry().len(),
            usize::from(population)
        );
        let mut positions: Vec<alife_core::Vec3f> = Vec::new();
        for founder in &game.receipt.founders {
            let position = game.world.entity(founder.world_entity_id).unwrap().position;
            assert!(game
                .world
                .terrain()
                .unwrap()
                .walkable(position.x, position.z));
            assert!(positions.iter().all(|other| {
                (other.x - position.x).powi(2) + (other.z - position.z).powi(2) >= 1.0
            }));
            positions.push(position);
        }
        assert_eq!(positions.len(), usize::from(population));
    }
    assert!(CanonicalNewGameConfig::rendered_performance(11, 51).is_err());
}

#[test]
fn canonical_new_game_binds_every_subsystem_before_admission() {
    let game = phase3_game(6);

    for founder in &game.receipt.founders {
        let record = game
            .world
            .organism_registry()
            .get(founder.organism_id)
            .unwrap();
        record.validate_contract().unwrap();
        assert_eq!(record.genome().id, founder.genome_id);
        assert_eq!(record.phenotype().source_genome_id, founder.genome_id);
        assert!(record
            .phenotype()
            .chemistry
            .biochemical
            .emitters()
            .iter()
            .any(|emitter| emitter.source == alife_core::BiochemicalSourceLocus::HealthDeficit));
        assert_eq!(record.state_graph().organism_id, founder.organism_id);
        assert_eq!(record.embodiment().entity_id(), founder.world_entity_id);
        assert!(game
            .world
            .habitat_authority()
            .membership(founder.organism_id)
            .is_some());
    }
}

#[test]
fn canonical_new_game_contains_live_ecology_not_frontend_fixtures() {
    let game = phase3_game(6);
    let objects = game.world.object_snapshots();

    assert_eq!(
        objects
            .iter()
            .filter(|object| object.kind == WorldObjectKind::Food)
            .count(),
        1
    );
    assert_eq!(
        objects
            .iter()
            .filter(|object| object.kind == WorldObjectKind::Hazard)
            .count(),
        1
    );
    assert_eq!(
        objects
            .iter()
            .filter(|object| object.kind == WorldObjectKind::Obstacle)
            .count(),
        2
    );
    assert_eq!(game.world.ecology().resources.len(), 1);
    assert!(!game.world.ecology().zones.is_empty());
}

#[test]
fn canonical_new_game_meadow_is_safe_until_actual_hazard_contact() {
    // Every supported founder slot starts clear of danger, on both the flat
    // fixture and the terrain used by ordinary New Game. Food has a clear route.
    for elevated in [false, true] {
        let mut nursery = phase3_game(8);
        if elevated {
            nursery.world.enable_island_for_new_game().unwrap();
        }
        let hazard_id = nursery.world.entity_id("hazard-01").unwrap();
        let hazard = nursery.world.entity(hazard_id).unwrap().position;
        let food_id = nursery.world.entity_id("food-01").unwrap();
        let food = nursery.world.entity(food_id).unwrap().position;
        for founder in &nursery.receipt.founders {
            let position = nursery
                .world
                .entity(founder.world_entity_id)
                .unwrap()
                .position;
            let separation = ((position.x - hazard.x).powi(2)
                + (position.y - hazard.y).powi(2)
                + (position.z - hazard.z).powi(2))
            .sqrt();
            assert!(separation > 6.0, "hazard encroaches on a founder spawn");
            if let Some(terrain) = nursery.world.terrain() {
                assert!(terrain.walkable(position.x, position.z));
                assert!(
                    terrain.resolve_move(position, food).is_some(),
                    "food route blocked"
                );
            }
            let idle = HeadlessWorldCommand::idle(founder.organism_id).unwrap();
            let receipt = nursery
                .world
                .apply_registered_command(&idle, founder.world_entity_id, Tick(1))
                .unwrap();
            assert_eq!(receipt.action_result.body_event.damage, 0.0);
            assert_eq!(receipt.biology_after.body.health, 1.0);
        }
    }

    let mut game = phase3_game(1);
    let founder = &game.receipt.founders[0];
    let hazard = game.world.entity_id("hazard-01").unwrap();
    // This safety fixture supplies its chosen endpoint; it does not infer a
    // hidden destination from an entity ID or exercise navigation competence.
    let command = alife_core::ActionCommand::structured(
        founder.organism_id,
        alife_world::HeadlessActionIds::APPROACH,
        alife_core::ActionKind::Move,
        alife_core::ActionTarget::new(
            Some(hazard),
            Some(game.world.entity(hazard).unwrap().position),
        ),
        alife_core::Intensity::new(1.0).unwrap(),
        alife_core::DurationTicks::new(1),
        alife_core::Confidence::new(1.0).unwrap(),
        0,
        None,
        None,
        None,
    )
    .unwrap();

    let meadow_step = game
        .world
        .apply_registered_command(&command, founder.world_entity_id, Tick(1))
        .unwrap();
    assert!(meadow_step.action_result.execution.succeeded);
    assert_eq!(
        meadow_step.action_result.execution.physical.contact,
        PhysicalContactKind::Moved
    );
    assert_eq!(meadow_step.action_result.body_event.damage, 0.0);
    assert_eq!(meadow_step.biology_after.body.health, 1.0);
    // Bound the journey by its measured physical interval, rather than assuming
    // a command moves one world unit regardless of the simulation tick rate.
    let displacement = meadow_step.action_result.execution.physical.displacement;
    let interval_distance =
        (displacement.x.powi(2) + displacement.y.powi(2) + displacement.z.powi(2)).sqrt();
    assert!(interval_distance > 0.0);
    let position = game.world.entity(founder.world_entity_id).unwrap().position;
    let hazard_position = game.world.entity(hazard).unwrap().position;
    let remaining_distance = ((position.x - hazard_position.x).powi(2)
        + (position.y - hazard_position.y).powi(2)
        + (position.z - hazard_position.z).powi(2))
    .sqrt();
    let final_tick = 2 + (remaining_distance / interval_distance).ceil() as u64;
    game.world.try_advance_tick().unwrap();

    let mut hazard_step = None;
    for tick in 2..=final_tick {
        let step = game
            .world
            .apply_registered_command(&command, founder.world_entity_id, Tick(tick))
            .unwrap();
        assert!(step.action_result.execution.succeeded);
        if step.action_result.body_event.damage > 0.0 {
            hazard_step = Some(step);
            break;
        }
        assert_eq!(step.biology_after.body.health, 1.0);
        game.world.try_advance_tick().unwrap();
    }
    let hazard_step = hazard_step.expect("the remote hazard remains reachable");
    assert!(hazard_step.action_result.execution.succeeded);
    assert_eq!(
        hazard_step.action_result.execution.physical.contact,
        PhysicalContactKind::Collision
    );
    assert_eq!(hazard_step.action_result.body_event.damage, 0.12);
    assert!(hazard_step.biology_after.body.health < hazard_step.biology_before.body.health);
    game.world.try_advance_tick().unwrap();

    // Contact has a real consequence, but it does not trap the creature there.
    let food = game.world.entity_id("food-01").unwrap();
    let retreat = alife_core::ActionCommand::structured(
        founder.organism_id,
        alife_world::HeadlessActionIds::APPROACH,
        alife_core::ActionKind::Move,
        alife_core::ActionTarget::new(Some(food), Some(game.world.entity(food).unwrap().position)),
        alife_core::Intensity::new(1.0).unwrap(),
        alife_core::DurationTicks::new(1),
        alife_core::Confidence::new(1.0).unwrap(),
        0,
        None,
        None,
        None,
    )
    .unwrap();
    for _ in 0..3 {
        let next_tick = Tick(game.world.tick().raw() + 1);
        let step = game
            .world
            .apply_registered_command(&retreat, founder.world_entity_id, next_tick)
            .unwrap();
        assert!(step.action_result.execution.succeeded);
        game.world.try_advance_tick().unwrap();
    }
    let idle = HeadlessWorldCommand::idle(founder.organism_id).unwrap();
    let next_tick = Tick(game.world.tick().raw() + 1);
    let recovered = game
        .world
        .apply_registered_command(&idle, founder.world_entity_id, next_tick)
        .unwrap();
    assert_eq!(recovered.action_result.body_event.damage, 0.0);
}

#[test]
fn canonical_new_game_is_deterministic_and_rejects_the_wrong_foundation() {
    let first = phase3_game(6);
    let second = phase3_game(6);
    assert_eq!(first.receipt, second.receipt);
    assert_eq!(first.creatures, second.creatures);
    assert_eq!(
        first.world.canonical_signature_digest().unwrap(),
        second.world.canonical_signature_digest().unwrap()
    );

    let privileged =
        FoundationWeightAsset::builtin_nano512_v1(SensorProfile::PrivilegedAffordanceV1).unwrap();
    let config = CanonicalNewGameConfig::phase3(240_824, 6).unwrap();
    assert!(create_canonical_new_game(&config, &privileged).is_err());
}

#[test]
fn canonical_new_game_founders_compile_against_the_checked_nano512_foundation() {
    let game = phase3_game(6);
    let foundation =
        FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();

    for founder in &game.receipt.founders {
        let record = game
            .world
            .organism_registry()
            .get(founder.organism_id)
            .unwrap();
        assert_eq!(
            record.phenotype().foundation,
            FoundationGeneticIdentity::new(
                0x004E_3531_325F_5631,
                1,
                0x4E35_3132_5F00_FA11,
                BrainCapacityClass::N512_ID,
            )
            .unwrap()
        );
        assert_eq!(
            record.phenotype().source_genome_id,
            record.phenotype().brain_genome.id
        );
        assert_eq!(
            record.phenotype().brain_genome.lineage_id,
            Some(record.phenotype().lineage_id)
        );
        record.phenotype().brain_genome.validate_contract().unwrap();
        record
            .phenotype()
            .development_state_at(alife_core::Tick::ZERO)
            .unwrap();
        let projection = N512FounderFoundationProjection::compile(
            record.phenotype(),
            SensorProfile::GroundedObjectSlotsV1,
            &foundation,
        )
        .unwrap();
        assert_eq!(projection.source_genome_id(), founder.genome_id);
        assert_eq!(projection.lineage_id(), founder.lineage_id);
    }
}
