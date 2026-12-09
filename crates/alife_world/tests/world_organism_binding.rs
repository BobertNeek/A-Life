use alife_core::{
    BiochemistryState, BrainCapacityClass, CreatureGenome, FoundationGeneticIdentity, OrganismId,
    Tick, Vec3f, WorldEntityId,
};
use alife_world::{
    HeadlessScenarioBuilder, HeadlessWorld, HeadlessWorldSignatureDigest, WorldEditorSpawnSpec,
    WorldObject, WorldObjectKind, WorldOrganismRecord,
};

#[derive(Debug, PartialEq)]
struct WorldReceipt {
    objects: Vec<WorldObject>,
    registry: Vec<(
        WorldOrganismRecord,
        Option<WorldOrganismRecord>,
        Option<WorldOrganismRecord>,
    )>,
    tick: Tick,
    signature: HeadlessWorldSignatureDigest,
}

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

fn malformed_record(record: WorldOrganismRecord) -> WorldOrganismRecord {
    let mut value = serde_json::to_value(record).unwrap();
    value["phenotype"]["source_genome_id"] = serde_json::json!(0);
    serde_json::from_value(value).unwrap()
}

fn world_with_agent_and_food() -> (HeadlessWorld, WorldEntityId, WorldEntityId) {
    let world = HeadlessScenarioBuilder::new(3_101)
        .agent("agent", OrganismId(7), Vec3f::ZERO)
        .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.5)
        .build()
        .unwrap();
    let agent = world.entity_id("agent").unwrap();
    let food = world.entity_id("food").unwrap();
    (world, agent, food)
}

fn world_with_two_agents_and_food() -> (HeadlessWorld, WorldEntityId, WorldEntityId, WorldEntityId)
{
    let world = HeadlessScenarioBuilder::new(3_104)
        .agent("agent-a", OrganismId(7), Vec3f::ZERO)
        .agent("agent-b", OrganismId(8), Vec3f::new(4.0, 0.0, 0.0))
        .food("food", Vec3f::new(1.0, 0.0, 0.0), 0.5)
        .build()
        .unwrap();
    let agent_a = world.entity_id("agent-a").unwrap();
    let agent_b = world.entity_id("agent-b").unwrap();
    let food = world.entity_id("food").unwrap();
    (world, agent_a, agent_b, food)
}

fn world_with_six_agents() -> HeadlessWorld {
    let mut world = HeadlessScenarioBuilder::new(3_106)
        .agent("agent-1", OrganismId(1), Vec3f::ZERO)
        .agent("agent-2", OrganismId(2), Vec3f::new(1.0, 0.0, 0.0))
        .agent("agent-3", OrganismId(3), Vec3f::new(2.0, 0.0, 0.0))
        .agent("agent-4", OrganismId(4), Vec3f::new(3.0, 0.0, 0.0))
        .agent("agent-5", OrganismId(5), Vec3f::new(4.0, 0.0, 0.0))
        .agent("agent-6", OrganismId(6), Vec3f::new(5.0, 0.0, 0.0))
        .build()
        .unwrap();
    let records = (1..=6)
        .map(|organism_id| {
            let world_entity_id = world.entity_id(&format!("agent-{organism_id}")).unwrap();
            record(organism_id, world_entity_id.raw())
        })
        .collect::<Vec<_>>();
    world.replace_organism_registry_exact(records).unwrap();
    world
}

fn registry_receipt(
    world: &HeadlessWorld,
) -> Vec<(
    WorldOrganismRecord,
    Option<WorldOrganismRecord>,
    Option<WorldOrganismRecord>,
)> {
    let mut records: Vec<_> = world.organism_registry().iter().cloned().collect();
    records.sort_by_key(|record| record.organism_id().raw());
    records
        .into_iter()
        .map(|record| {
            let by_organism = world.organism_registry().get(record.organism_id()).cloned();
            let by_entity = world
                .organism_registry()
                .get_by_world_entity_id(record.world_entity_id())
                .cloned();
            (record, by_organism, by_entity)
        })
        .collect()
}

fn receipt(world: &HeadlessWorld) -> WorldReceipt {
    WorldReceipt {
        objects: world.object_snapshots(),
        registry: registry_receipt(world),
        tick: world.tick(),
        signature: world.canonical_signature_digest().unwrap(),
    }
}

fn assert_unchanged(world: &HeadlessWorld, before: &WorldReceipt) {
    assert_eq!(
        receipt(world),
        *before,
        "failed exact replacement must not publish partial state"
    );
}

#[test]
fn replace_registry_accepts_the_exact_complete_agent_set() {
    let (mut world, agent_a, agent_b, food) = world_with_two_agents_and_food();
    let empty_signature = world.canonical_signature_digest().unwrap();

    world
        .replace_organism_registry_exact([record(7, agent_a.raw()), record(8, agent_b.raw())])
        .unwrap();

    assert_eq!(world.organism_registry().len(), 2);
    assert_eq!(
        world
            .organism_registry()
            .get(OrganismId(7))
            .unwrap()
            .world_entity_id(),
        agent_a
    );
    assert_eq!(
        world
            .organism_registry()
            .get_by_world_entity_id(agent_b)
            .unwrap()
            .organism_id(),
        OrganismId(8)
    );
    assert_eq!(world.entity(food).unwrap().kind, WorldObjectKind::Food);
    assert_ne!(world.canonical_signature_digest().unwrap(), empty_signature);
}

#[test]
fn replace_registry_rejects_missing_object_wrong_kind_and_wrong_binding_atomically() {
    let (mut world, _, agent_b, food) = world_with_two_agents_and_food();
    let before = receipt(&world);

    for invalid in [
        [record(7, 999)],
        [record(7, food.raw())],
        [record(7, agent_b.raw())],
    ] {
        assert!(world
            .replace_organism_registry_exact(invalid.into_iter())
            .is_err());
        assert_unchanged(&world, &before);
    }
}

#[test]
fn replace_one_organism_record_is_atomic_and_binding_exact() {
    let mut world = world_with_six_agents();
    let organism_id = OrganismId(3);
    let original = world.organism_registry().get(organism_id).unwrap().clone();
    let mut replacement = original.clone();
    replacement
        .seal_cognitive_subsystems(Tick::ZERO, [1; 4], [2; 4])
        .unwrap();

    world
        .replace_organism_record_exact(replacement.clone())
        .unwrap();

    assert_eq!(world.organism_registry().len(), 6);
    assert_eq!(
        world.organism_registry().get(organism_id),
        Some(&replacement)
    );
    assert_eq!(
        world
            .organism_registry()
            .get_by_world_entity_id(replacement.world_entity_id()),
        Some(&replacement)
    );
    let after_valid_replacement = receipt(&world);

    let changed_organism = record(99, replacement.world_entity_id().raw());
    assert!(world
        .replace_organism_record_exact(changed_organism)
        .is_err());
    assert_unchanged(&world, &after_valid_replacement);

    let changed_world_entity = record(organism_id.raw(), original.world_entity_id().raw() + 1);
    assert!(world
        .replace_organism_record_exact(changed_world_entity)
        .is_err());
    assert_unchanged(&world, &after_valid_replacement);

    assert!(world
        .replace_organism_record_exact(malformed_record(replacement))
        .is_err());
    assert_unchanged(&world, &after_valid_replacement);
}

#[test]
fn registered_agent_cannot_be_removed_through_world_or_editor_paths() {
    let (mut world, agent, _) = world_with_agent_and_food();
    world
        .register_organism_record(record(7, agent.raw()))
        .unwrap();
    let before_objects = world.object_snapshots();
    let before_record = world
        .organism_registry()
        .get(OrganismId(7))
        .unwrap()
        .clone();

    assert!(world.remove_organism(OrganismId(7)).is_err());
    assert_eq!(world.object_snapshots(), before_objects);
    assert_eq!(
        world.organism_registry().get(OrganismId(7)),
        Some(&before_record)
    );

    assert!(world.remove_agent_entity(agent).is_err());
    assert_eq!(world.object_snapshots(), before_objects);
    assert_eq!(
        world.organism_registry().get(OrganismId(7)),
        Some(&before_record)
    );

    assert!(world.editor_remove_object(agent).is_err());
    assert_eq!(world.object_snapshots(), before_objects);
    assert_eq!(
        world.organism_registry().get(OrganismId(7)),
        Some(&before_record)
    );
    world.validate_organism_bindings().unwrap();
}

#[test]
fn duplicate_agent_spawns_reject_without_consuming_world_or_spawn_identity() {
    let mut world = HeadlessScenarioBuilder::new(3_103)
        .agent("agent", OrganismId(7), Vec3f::ZERO)
        .build()
        .unwrap();
    let before_objects = world.object_snapshots();
    let before_signature = world.canonical_signature_digest().unwrap();

    assert!(world
        .spawn_social_agent(
            "duplicate-raw",
            OrganismId(7),
            Vec3f::new(1.0, 0.0, 0.0),
            0.0
        )
        .is_err());
    assert!(world
        .editor_spawn_object(WorldEditorSpawnSpec {
            label: "duplicate-editor".to_string(),
            kind: WorldObjectKind::Agent,
            organism_id: Some(OrganismId(7)),
            position: Vec3f::new(2.0, 0.0, 0.0),
            nutrition: 0.0,
            hazard_pain: 0.0,
            radius: 1.0,
            token_id: None,
        })
        .is_err());

    assert_eq!(world.object_snapshots(), before_objects);
    assert_eq!(
        world.canonical_signature_digest().unwrap(),
        before_signature
    );

    let next_agent = world
        .spawn_social_agent("next-agent", OrganismId(8), Vec3f::new(1.0, 0.0, 0.0), 0.0)
        .unwrap();
    assert_eq!(next_agent, WorldEntityId(2));
    assert_eq!(
        world
            .entity(next_agent)
            .unwrap()
            .tracking_provenance
            .spawn_sequence,
        2
    );

    let food = world
        .editor_spawn_object(WorldEditorSpawnSpec {
            label: "editor-food".to_string(),
            kind: WorldObjectKind::Food,
            organism_id: None,
            position: Vec3f::new(2.0, 0.0, 0.0),
            nutrition: 0.5,
            hazard_pain: 0.0,
            radius: 1.0,
            token_id: None,
        })
        .unwrap();
    assert_eq!(food, WorldEntityId(3));
}
