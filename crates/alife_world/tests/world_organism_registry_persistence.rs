use alife_core::{
    BiochemistryState, Blake3Digest, BodyEventDelta, BrainCapacityClass, CreatureGenome,
    FoundationGeneticIdentity, GenomeId, HomeostaticSnapshot, OrganismId, Tick, Vec3f,
    WorldEntityId,
};
use alife_world::{
    persistence::{
        AssetManifest, CreatureMindSaveSummary, CreatureSaveState, LearningTraceSaveSummary,
        PortableSaveFile, RuntimeConfig, WeightLayerSaveSummary,
    },
    CreatureAppearanceGenome, Habitat, HabitatAuthority, HabitatId, HabitatMode,
    HeadlessScenarioBuilder, HeadlessWorld, WorldOrganismRecord,
};

type JsonCorruptionCase = (&'static str, Box<dyn Fn(&mut serde_json::Value)>);

fn record(organism_id: u64, world_entity_id: u64) -> WorldOrganismRecord {
    let genome = CreatureGenome::early_mammal_founder(
        0xE10_3200 + organism_id,
        FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    let biochemistry = BiochemistryState::new(&phenotype, Tick::ZERO).unwrap();
    WorldOrganismRecord::new(
        OrganismId(organism_id),
        WorldEntityId(world_entity_id),
        genome,
        phenotype,
        biochemistry,
        Tick::ZERO,
    )
    .unwrap()
}

fn world_with_nontrivial_registry() -> HeadlessWorld {
    let mut world = HeadlessScenarioBuilder::new(73_201)
        .agent("agent-a", OrganismId(7), Vec3f::ZERO)
        .agent("agent-b", OrganismId(8), Vec3f::new(4.0, 0.0, 0.0))
        .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.5)
        .build()
        .unwrap();
    let agent_a = world.entity_id("agent-a").unwrap();
    let agent_b = world.entity_id("agent-b").unwrap();

    let mut dead = record(7, agent_a.raw());
    dead.advance_biology(Tick(2), BodyEventDelta::zero())
        .unwrap();
    dead.mark_dead(Tick(2)).unwrap();
    dead.link_birth_manifest(Blake3Digest::from_bytes([1; 32]))
        .unwrap();
    dead.link_life_manifest(Blake3Digest::from_bytes([2; 32]))
        .unwrap();

    world
        .replace_organism_registry_exact([dead, record(8, agent_b.raw())])
        .unwrap();
    world
}

fn save(world: &HeadlessWorld) -> PortableSaveFile {
    save_with_creatures(world, Vec::new())
}

fn save_with_creatures(
    world: &HeadlessWorld,
    creatures: Vec<CreatureSaveState>,
) -> PortableSaveFile {
    PortableSaveFile::from_headless_world(
        "task-3-2b3c1-round-trip",
        world,
        RuntimeConfig::deterministic_default(world.seed(), alife_core::BrainScaleTier::Nano512),
        AssetManifest::empty(),
        creatures,
    )
    .unwrap()
}

fn creature_save_state() -> CreatureSaveState {
    CreatureSaveState {
        organism_id: OrganismId(7),
        genome_id: GenomeId(17),
        brain_class: alife_core::BrainScaleTier::Nano512,
        development_tick: Tick::new(3),
        appearance: CreatureAppearanceGenome::default(),
        mind: CreatureMindSaveSummary {
            tick: Tick::new(3),
            homeostasis: HomeostaticSnapshot::baseline(Tick::new(3)),
            memory_record_count: 2,
            memory_source_ids: Vec::new(),
            concept_count: 1,
            edge_count: 0,
            simplex_count: 0,
            unresolved_gap_count: 0,
            sleep_state_label: "awake".to_string(),
            diagnostics: vec!["fixture".to_string()],
        },
        weights: WeightLayerSaveSummary {
            generated_weight_asset_id: Some("task-3-2b3c1-generated".to_string()),
            genetic_fixed_digest: "fnv1a64:0000000000000001".to_string(),
            genetic_layer_mutable: false,
            lifetime_consolidated_entries: 3,
            h_operational_entries: 1,
            h_shadow_entries: 1,
        },
        learning: LearningTraceSaveSummary {
            lifetime_learning_enabled: true,
            lamarckian_mode_enabled: false,
            last_consolidated_tick: Some(Tick::new(2)),
        },
        composite_genetics: None,
        lifetime_state_asset: None,
        gpu_brain: None,
    }
}

fn bound_creature_save_state(world: &HeadlessWorld) -> CreatureSaveState {
    bound_creature_save_state_for(world, OrganismId(7))
}

fn bound_creature_save_state_for(
    world: &HeadlessWorld,
    organism_id: OrganismId,
) -> CreatureSaveState {
    let record = world.organism_registry().get(organism_id).unwrap();
    let biochemistry = record.biochemistry();
    CreatureSaveState {
        organism_id: record.organism_id(),
        genome_id: record.genome().id,
        brain_class: alife_core::BrainScaleTier::Nano512,
        development_tick: biochemistry.development.last_update_tick,
        appearance: CreatureAppearanceGenome::default(),
        mind: CreatureMindSaveSummary {
            tick: biochemistry.tick,
            homeostasis: biochemistry.homeostasis,
            memory_record_count: 2,
            memory_source_ids: Vec::new(),
            concept_count: 1,
            edge_count: 0,
            simplex_count: 0,
            unresolved_gap_count: 0,
            sleep_state_label: "awake".to_string(),
            diagnostics: vec!["fixture".to_string()],
        },
        weights: WeightLayerSaveSummary {
            generated_weight_asset_id: None,
            genetic_fixed_digest: "fnv1a64:0000000000000001".to_string(),
            genetic_layer_mutable: false,
            lifetime_consolidated_entries: 3,
            h_operational_entries: 1,
            h_shadow_entries: 1,
        },
        learning: LearningTraceSaveSummary {
            lifetime_learning_enabled: true,
            lamarckian_mode_enabled: false,
            last_consolidated_tick: Some(Tick::new(2)),
        },
        composite_genetics: None,
        lifetime_state_asset: None,
        gpu_brain: None,
    }
}

fn registry_records(world: &HeadlessWorld) -> Vec<WorldOrganismRecord> {
    let mut records: Vec<_> = world.organism_registry().iter().cloned().collect();
    records.sort_by_key(|record| record.organism_id().raw());
    records
}

fn world_with_agents() -> HeadlessWorld {
    HeadlessScenarioBuilder::new(73_201)
        .agent("agent-a", OrganismId(7), Vec3f::ZERO)
        .agent("agent-b", OrganismId(8), Vec3f::new(4.0, 0.0, 0.0))
        .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.5)
        .build()
        .unwrap()
}

fn serialized_world(world: &HeadlessWorld) -> serde_json::Value {
    serde_json::to_value(save(world)).unwrap()
}

fn serialized_world_with_registry() -> serde_json::Value {
    let world = world_with_nontrivial_registry();
    let creatures = world
        .organism_registry()
        .iter()
        .map(|record| bound_creature_save_state_for(&world, record.organism_id()))
        .collect();
    serde_json::to_value(save_with_creatures(&world, creatures)).unwrap()
}

fn serialized_registry_ids(value: &serde_json::Value) -> Option<Vec<u64>> {
    value["world"]["organism_records"]
        .as_array()
        .map(|records| {
            records
                .iter()
                .map(|record| record["organism_id"].as_u64().unwrap())
                .collect()
        })
}

fn assert_rejected(value: serde_json::Value, label: &str) {
    let text = serde_json::to_string(&value).unwrap();
    assert!(
        PortableSaveFile::from_json_str(&text).is_err(),
        "JSON decoder accepted corruption case: {label}"
    );
}

fn assert_validation_rejected(value: serde_json::Value, label: &str) {
    let text = serde_json::to_string(&value).unwrap();
    let save = PortableSaveFile::from_json_str(&text).unwrap();
    assert!(
        save.restore_headless_world().is_err(),
        "corruption case {label} unexpectedly restored"
    );
    let error = save
        .validate_with_asset_root(".")
        .expect_err("JSON corruption unexpectedly passed portable validation");
    assert!(
        error.to_string().contains("world organism record"),
        "corruption case {label} failed outside the creature/world binding seam: {error}"
    );
    let restore_error = save
        .restore_headless_world()
        .expect_err("corrupt creature summary unexpectedly restored");
    assert!(
        restore_error.to_string().contains("world organism record"),
        "corruption case {label} failed outside the restore binding seam: {restore_error}"
    );
}

#[test]
fn portable_save_round_trip_binds_creature_summary_to_world_record() {
    let world = world_with_nontrivial_registry();
    let valid_save = save_with_creatures(&world, vec![bound_creature_save_state(&world)]);
    let encoded = serde_json::to_string(&valid_save).unwrap();
    PortableSaveFile::from_json_str(&encoded)
        .unwrap()
        .validate_with_asset_root(".")
        .unwrap();

    let cases: [JsonCorruptionCase; 6] = [
        (
            "missing matching organism record",
            Box::new(|value| {
                value["creatures"][0]["organism_id"] = serde_json::json!(99);
            }),
        ),
        (
            "genome ID disagreement",
            Box::new(|value| {
                value["creatures"][0]["genome_id"] = serde_json::json!(18);
            }),
        ),
        (
            "brain class disagreement",
            Box::new(|value| {
                value["creatures"][0]["brain_class"] = serde_json::json!("Small1024");
            }),
        ),
        (
            "mind tick disagreement",
            Box::new(|value| {
                value["creatures"][0]["mind"]["tick"] = serde_json::json!(3);
                value["creatures"][0]["mind"]["homeostasis"]["tick"] = serde_json::json!(3);
            }),
        ),
        (
            "homeostasis disagreement",
            Box::new(|value| {
                let hunger = value["creatures"][0]["mind"]["homeostasis"]["drives"]["hunger"]
                    .as_f64()
                    .unwrap();
                value["creatures"][0]["mind"]["homeostasis"]["drives"]["hunger"] =
                    serde_json::json!(if hunger == 0.0 { 0.5 } else { 0.0 });
            }),
        ),
        (
            "development tick disagreement",
            Box::new(|value| {
                value["creatures"][0]["development_tick"] = serde_json::json!(1);
            }),
        ),
    ];

    for (label, mutate) in cases {
        let mut value: serde_json::Value = serde_json::from_str(&encoded).unwrap();
        mutate(&mut value);
        assert_validation_rejected(value, label);
    }
}

#[test]
fn registered_agents_survive_portable_json_restore_with_exact_identity_and_signature() {
    let mut world = world_with_nontrivial_registry();
    world.enable_island_for_new_game().unwrap();
    let expected_records = registry_records(&world);
    let expected_signature = world.canonical_signature_digest().unwrap();

    let encoded = serde_json::to_string_pretty(&save(&world)).unwrap();
    let json: serde_json::Value = serde_json::from_str(&encoded).unwrap();
    let serialized_ids = serialized_registry_ids(&json);
    assert_eq!(serialized_ids, Some(vec![7, 8]));

    let mut restored = PortableSaveFile::from_json_str(&encoded)
        .unwrap()
        .restore_headless_world()
        .unwrap();
    assert_eq!(registry_records(&restored), expected_records);
    assert_eq!(
        restored.canonical_signature_digest().unwrap(),
        expected_signature
    );
    world.try_advance_tick().unwrap();
    restored.try_advance_tick().unwrap();
    assert_eq!(registry_records(&restored), registry_records(&world));
    assert_eq!(
        restored.canonical_signature_digest().unwrap(),
        world.canonical_signature_digest().unwrap()
    );
}

#[test]
fn rename_round_trip_preserves_identity_and_acquired_world_state() {
    use alife_core::MemoryId;
    use alife_world::{
        persist_creature_lifetime_state_asset, CreatureLifetimeMemoryRecord,
        CreatureLifetimeStateAsset, CreatureLifetimeWeightValue,
    };

    let mut world = world_with_nontrivial_registry();
    let mut habitats = HabitatAuthority::default();
    for organism in [OrganismId(7), OrganismId(8)] {
        habitats
            .register_creature(organism, HabitatId::DEFAULT_WILD, Tick::ZERO)
            .unwrap();
    }
    world.replace_habitat_authority(habitats).unwrap();
    let id = world.entity_id("agent-b").unwrap();
    let position = world.entity(id).unwrap().position;
    assert_eq!(
        world
            .queue_player_interaction_v1(
                OrganismId(8),
                position,
                alife_world::PlayerInteractionV1::Praise,
            )
            .unwrap(),
        alife_world::PlayerInteractionQueueOutcomeV1::Queued
    );
    world.try_advance_tick().unwrap();
    world
        .emit_player_tokens(
            Some(OrganismId(8)),
            position,
            vec![alife_core::LanguageTokenId::new(73).unwrap()],
        )
        .unwrap();
    let expected_records = registry_records(&world);
    let root = std::env::temp_dir().join(format!(
        "alife-agent-rename-lifetime-{}",
        std::process::id()
    ));
    // Synthetic acquired values exercise file persistence, not live GPU learning.
    let lifetime = CreatureLifetimeStateAsset {
        schema_version: 1,
        organism_id: OrganismId(8),
        memory_records: vec![
            CreatureLifetimeMemoryRecord {
                memory_id: MemoryId(41),
                source_organism_id: OrganismId(8),
                value_q16: 41_001,
            },
            CreatureLifetimeMemoryRecord {
                memory_id: MemoryId(42),
                source_organism_id: OrganismId(7),
                value_q16: 17_003,
            },
        ],
        lifetime_weight_values: [(17, 0.125), (29, -0.25), (31, 0.375)]
            .into_iter()
            .map(|(synapse_index, value)| CreatureLifetimeWeightValue {
                synapse_index,
                value,
            })
            .collect(),
    };
    let (lifetime_ref, lifetime_entry) =
        persist_creature_lifetime_state_asset(&root, &lifetime).unwrap();
    let mut creature = bound_creature_save_state_for(&world, OrganismId(8));
    creature.mind.memory_source_ids = vec![MemoryId(41), MemoryId(42)];
    creature.learning.last_consolidated_tick = Some(world.tick());
    creature.lifetime_state_asset = Some(lifetime_ref);
    let mut portable = save_with_creatures(
        &world,
        vec![
            bound_creature_save_state_for(&world, OrganismId(7)),
            creature,
        ],
    );
    portable.assets.entries.push(lifetime_entry);
    portable.validate_with_asset_root(&root).unwrap();
    assert_eq!(
        portable
            .load_creature_lifetime_state(OrganismId(8), &root)
            .unwrap(),
        lifetime
    );
    let mut expected = serde_json::to_value(&portable).unwrap();
    let object = expected["world"]["objects"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|object| object["id"] == serde_json::json!(id.raw()))
        .unwrap();
    object["label"] = serde_json::json!("猫 Élan");

    // Dead registered agents remain unavailable, with no partial name update.
    let dead = world.entity_id("agent-a").unwrap();
    let before_failure = world.canonical_signature_digest().unwrap();
    assert_eq!(
        world.rename_agent(dead, "Late Pip"),
        Err(alife_world::RenameAgentError::InvalidTarget)
    );
    assert_eq!(world.canonical_signature_digest().unwrap(), before_failure);
    assert_eq!(world.entity_id("agent-a"), Some(dead));
    assert_eq!(world.entity_id("Late Pip"), None);

    world.rename_agent(id, "  猫 Élan  ").unwrap();
    portable.replace_headless_world_snapshot(&world).unwrap();
    // Only the label may change across the complete save, including acquired
    // biology, speech, learning summaries, and content-addressed lifetime state.
    assert_eq!(serde_json::to_value(&portable).unwrap(), expected);
    assert_eq!(registry_records(&world), expected_records);

    let path = root.join("renamed-creature.alife.json");
    portable.to_json_file(&path).unwrap();
    let loaded = PortableSaveFile::from_json_file(&path).unwrap();
    loaded.validate_with_asset_root(&root).unwrap();
    assert_eq!(loaded, portable);
    assert_eq!(
        loaded
            .load_creature_lifetime_state(OrganismId(8), &root)
            .unwrap(),
        lifetime
    );
    let mut restored = loaded.restore_headless_world().unwrap();
    assert_eq!(restored.entity_id("猫 Élan"), Some(id));
    assert_eq!(restored.entity_id("agent-b"), None);
    assert_eq!(
        restored.entity(id).unwrap().organism_id,
        Some(OrganismId(8))
    );
    assert_eq!(registry_records(&restored), expected_records);
    assert_eq!(
        restored.canonical_signature_digest().unwrap(),
        world.canonical_signature_digest().unwrap()
    );

    world.try_advance_tick().unwrap();
    restored.try_advance_tick().unwrap();
    assert_eq!(registry_records(&restored), registry_records(&world));
    assert_eq!(
        restored.canonical_signature_digest().unwrap(),
        world.canonical_signature_digest().unwrap()
    );
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn external_actor_cohort_roundtrips_without_permitting_missing_biology() {
    let mut world = world_with_nontrivial_registry();
    world
        .spawn_social_agent(
            "external-teacher",
            OrganismId(9),
            Vec3f::new(8.0, 0.0, 0.0),
            0.5,
        )
        .unwrap();
    let value = serialized_world(&world);
    assert_eq!(value["world"]["external_actor_ids"], serde_json::json!([9]));
    let restored = PortableSaveFile::from_json_str(&value.to_string())
        .unwrap()
        .restore_headless_world()
        .unwrap();
    assert_eq!(restored.object_snapshots(), world.object_snapshots());
    assert_eq!(registry_records(&restored), registry_records(&world));
    assert!(restored.organism_registry().get(OrganismId(9)).is_none());
    restored
        .grounded_teacher_actor(restored.entity_id("external-teacher").unwrap())
        .unwrap();
    assert_eq!(
        restored.canonical_signature_digest().unwrap(),
        world.canonical_signature_digest().unwrap()
    );

    let mut missing_life = value.clone();
    missing_life["world"]["organism_records"]
        .as_array_mut()
        .unwrap()
        .pop();
    assert_rejected(missing_life, "missing life beside an external teacher");
    let mut directly_corrupted = save(&world);
    directly_corrupted
        .world
        .organism_records
        .as_mut()
        .unwrap()
        .pop();
    assert!(directly_corrupted.restore_headless_world().is_err());
    for (label, external_ids) in [
        ("duplicate external identity", serde_json::json!([9, 9])),
        (
            "biological and external identity overlap",
            serde_json::json!([7, 9]),
        ),
        ("unknown external identity", serde_json::json!([9, 99])),
    ] {
        let mut malformed = value.clone();
        malformed["world"]["external_actor_ids"] = external_ids;
        assert_rejected(malformed, label);
    }
    let mut null_seal_with_missing_life = value.clone();
    null_seal_with_missing_life["world"]["external_actor_ids"] = serde_json::Value::Null;
    null_seal_with_missing_life["world"]["organism_records"]
        .as_array_mut()
        .unwrap()
        .pop();
    assert_rejected(
        null_seal_with_missing_life,
        "null actor seal with missing biology",
    );
    let mut missing_registry = value.clone();
    missing_registry["world"]
        .as_object_mut()
        .unwrap()
        .remove("organism_records");
    assert_rejected(missing_registry, "sealed cohort without its registry");
    let mut ambiguous_legacy = value;
    ambiguous_legacy["world"]
        .as_object_mut()
        .unwrap()
        .remove("external_actor_ids");
    assert_rejected(
        ambiguous_legacy,
        "legacy partial cohort lacks actor provenance",
    );
}

#[test]
fn old_complete_registry_remains_restorable_without_external_actor_metadata() {
    let world = world_with_nontrivial_registry();
    let mut legacy = serialized_world(&world);
    legacy["world"]
        .as_object_mut()
        .unwrap()
        .remove("external_actor_ids");
    let decoded = PortableSaveFile::from_json_str(&legacy.to_string()).unwrap();
    assert_eq!(serde_json::to_value(&decoded).unwrap(), legacy);
    assert!(decoded.world.external_actor_ids.is_none());
    let restored = decoded.restore_headless_world().unwrap();
    assert_eq!(registry_records(&restored), registry_records(&world));
    assert_eq!(
        restored.canonical_signature_digest().unwrap(),
        world.canonical_signature_digest().unwrap()
    );
    legacy["world"]["external_actor_ids"] = serde_json::Value::Null;
    let null_marker = PortableSaveFile::from_json_str(&legacy.to_string()).unwrap();
    assert_eq!(null_marker.world, decoded.world);
}

#[test]
fn registry_insertion_order_has_identical_json_and_restored_identity() {
    let base = world_with_agents();
    let agent_a = base.entity_id("agent-a").unwrap();
    let agent_b = base.entity_id("agent-b").unwrap();
    let mut forward = base.clone();
    let mut reverse = base;

    forward
        .replace_organism_registry_exact([record(7, agent_a.raw()), record(8, agent_b.raw())])
        .unwrap();
    reverse
        .replace_organism_registry_exact([record(8, agent_b.raw()), record(7, agent_a.raw())])
        .unwrap();

    let forward_json = serde_json::to_string(&save(&forward)).unwrap();
    let reverse_json = serde_json::to_string(&save(&reverse)).unwrap();
    assert_eq!(forward_json, reverse_json);

    let forward_json_value: serde_json::Value = serde_json::from_str(&forward_json).unwrap();
    assert_eq!(
        serialized_registry_ids(&forward_json_value),
        Some(vec![7, 8])
    );
    let forward_restored = PortableSaveFile::from_json_str(&forward_json)
        .unwrap()
        .restore_headless_world()
        .unwrap();
    let reverse_restored = PortableSaveFile::from_json_str(&reverse_json)
        .unwrap()
        .restore_headless_world()
        .unwrap();
    assert_eq!(
        registry_records(&forward_restored),
        registry_records(&reverse_restored)
    );
    assert_eq!(
        forward_restored.canonical_signature_digest().unwrap(),
        reverse_restored.canonical_signature_digest().unwrap()
    );
}

#[test]
fn replacing_headless_world_snapshot_retains_registry_records_and_archive_links() {
    let empty_world = world_with_agents();
    let registered_world = world_with_nontrivial_registry();
    let expected_records = registry_records(&registered_world);

    let mut save = save(&empty_world);
    save.replace_headless_world_snapshot(&registered_world)
        .unwrap();

    assert_eq!(
        serialized_registry_ids(&serde_json::to_value(&save).unwrap()),
        Some(vec![7, 8])
    );
    let restored = save.restore_headless_world().unwrap();
    assert_eq!(registry_records(&restored), expected_records);
}

#[test]
fn failed_snapshot_replacement_leaves_the_entire_save_unchanged() {
    let initial_world = world_with_agents();
    let mut save = save_with_creatures(&initial_world, vec![creature_save_state()]);
    let mut replacement_world = world_with_agents();
    let custom_habitat = Habitat::new(
        HabitatId::new(2).unwrap(),
        "Replacement Reserve",
        HabitatMode::Reserve,
    )
    .unwrap();
    replacement_world
        .replace_habitat_authority(HabitatAuthority::new(vec![custom_habitat]).unwrap())
        .unwrap();
    let before = save.clone();

    assert!(save
        .replace_headless_world_snapshot(&replacement_world)
        .is_err());
    assert_eq!(save, before);
}

#[test]
fn absent_registry_field_is_legacy_empty_without_changing_world_object_identity() {
    let world = world_with_nontrivial_registry();
    let expected_objects = world.object_snapshots();
    let mut value = serialized_world(&world);
    value["world"]
        .as_object_mut()
        .unwrap()
        .remove("organism_records");
    value["world"]
        .as_object_mut()
        .unwrap()
        .remove("external_actor_ids");

    let restored = PortableSaveFile::from_json_str(&serde_json::to_string(&value).unwrap())
        .unwrap()
        .restore_headless_world()
        .unwrap();
    assert_eq!(restored.object_snapshots(), expected_objects);
    assert!(restored.organism_registry().is_empty());
}

#[test]
fn present_empty_registry_is_authoritative_and_rejects_declared_creatures() {
    let mut value = serialized_world_with_registry();
    value["world"]["organism_records"] = serde_json::json!([]);
    assert_rejected(value, "present empty registry with declared creatures");
}

#[test]
fn registered_creatures_restore_with_an_unregistered_embodied_teacher() {
    let mut world = world_with_nontrivial_registry();
    let teacher_id = world
        .spawn_social_agent("teacher", OrganismId(9), Vec3f::new(6.0, 0.0, 0.0), 0.5)
        .unwrap();
    world.grounded_teacher_actor(teacher_id).unwrap();
    let creatures = [OrganismId(7), OrganismId(8)]
        .map(|id| bound_creature_save_state_for(&world, id))
        .to_vec();
    let original = save_with_creatures(&world, creatures);
    let restored = PortableSaveFile::from_json_str(&serde_json::to_string(&original).unwrap())
        .unwrap()
        .restore_headless_world()
        .unwrap();

    assert_eq!(restored.object_snapshots(), world.object_snapshots());
    assert_eq!(registry_records(&restored), registry_records(&world));
    assert!(restored.organism_registry().get(OrganismId(9)).is_none());
    restored.grounded_teacher_actor(teacher_id).unwrap();
    assert_eq!(restored.habitat_authority(), &original.world.habitats);
}

#[test]
fn declared_creatures_cannot_lose_records_through_typed_restore_or_legacy_habitat_migration() {
    let world = world_with_nontrivial_registry();
    let creatures = [OrganismId(7), OrganismId(8)]
        .map(|id| bound_creature_save_state_for(&world, id))
        .to_vec();
    let mut typed = save_with_creatures(&world, creatures);
    typed.world.organism_records.as_mut().unwrap().pop();
    assert!(typed.restore_headless_world().is_err());

    let mut value = serde_json::to_value(typed).unwrap();
    value["world"].as_object_mut().unwrap().remove("habitats");
    assert_rejected(value, "missing record after legacy habitat migration");
}

#[test]
fn malformed_present_registry_records_are_rejected_before_restore() {
    let valid = serialized_world_with_registry();
    let cases: [JsonCorruptionCase; 11] = [
        (
            "explicit null registry field",
            Box::new(|value| {
                value["world"]["organism_records"] = serde_json::Value::Null;
            }),
        ),
        (
            "malformed genome",
            Box::new(|value| {
                value["world"]["organism_records"][0]["genome"]["id"] = serde_json::json!(0);
            }),
        ),
        (
            "genome phenotype mismatch",
            Box::new(|value| {
                value["world"]["organism_records"][0]["phenotype"]["source_genome_id"] =
                    serde_json::json!(0);
            }),
        ),
        (
            "invalid biochemistry",
            Box::new(|value| {
                value["world"]["organism_records"][0]["biochemistry"]["homeostasis"]["tick"] =
                    serde_json::json!(0);
            }),
        ),
        (
            "invalid lifecycle",
            Box::new(|value| {
                value["world"]["organism_records"][0]["lifecycle"]["Dead"]["death_tick"] =
                    serde_json::json!(1);
            }),
        ),
        (
            "invalid archive links",
            Box::new(|value| {
                value["world"]["organism_records"][0]["archive"]["birth_manifest_digest"] =
                    serde_json::Value::Null;
            }),
        ),
        (
            "duplicate organism id",
            Box::new(|value| {
                let first = value["world"]["organism_records"][0].clone();
                value["world"]["organism_records"]
                    .as_array_mut()
                    .unwrap()
                    .push(first);
            }),
        ),
        (
            "duplicate entity id",
            Box::new(|value| {
                let entity_id = value["world"]["organism_records"][0]["world_entity_id"].clone();
                value["world"]["organism_records"][1]["world_entity_id"] = entity_id;
            }),
        ),
        (
            "missing Agent binding",
            Box::new(|value| {
                value["world"]["organism_records"]
                    .as_array_mut()
                    .unwrap()
                    .pop();
            }),
        ),
        (
            "extra Agent binding",
            Box::new(|value| {
                let extra = serde_json::to_value(record(99, 9_999)).unwrap();
                value["world"]["organism_records"]
                    .as_array_mut()
                    .unwrap()
                    .push(extra);
            }),
        ),
        (
            "entity identity mismatch",
            Box::new(|value| {
                value["world"]["organism_records"][0]["world_entity_id"] = serde_json::json!(9_999);
            }),
        ),
    ];

    for (label, mutate) in cases {
        let mut value = valid.clone();
        mutate(&mut value);
        assert_rejected(value, label);
    }
}
