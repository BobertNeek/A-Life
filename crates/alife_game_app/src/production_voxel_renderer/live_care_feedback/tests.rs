//! CPU/ECS coverage of live care truth, identity, display following and cleanup.
use super::*;
use alife_core::{BrainCapacityClass, CreatureGenome, FoundationGeneticIdentity, FoundationWeightAsset, SensorProfile};
use alife_world::{
    create_canonical_new_game, CanonicalNewGameConfig, HeadlessScenarioBuilder, HeadlessWorld, OrganismLifecycle,
    WorldOrganismRecord,
};
use std::time::Duration;

fn cared_game() -> HeadlessWorld {
    let foundation = FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    create_canonical_new_game(&CanonicalNewGameConfig::phase3(240_824, 1).unwrap(), &foundation).unwrap().world
}

fn receipt_row(kind: PlayerCareKind, tick: u64) -> WorldOrganismPresentationRow {
    let mut world = HeadlessScenarioBuilder::new(21).agent("agent", OrganismId(1), Vec3f::ZERO).build().unwrap();
    let entity = world.entity_id("agent").unwrap();
    let genome = CreatureGenome::early_mammal_founder(
        21,
        FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    let chemistry = alife_core::BiochemistryState::new(&phenotype, Tick::ZERO).unwrap();
    world
        .register_organism_record(
            WorldOrganismRecord::new(OrganismId(1), entity, genome, phenotype, chemistry, Tick::ZERO).unwrap(),
        )
        .unwrap();
    let mut row = world.presentation_snapshot().organisms.remove(0);
    row.last_player_care = alife_world::PresentationEvidence::Observed {
        value: alife_world::PlayerCareReceipt {
            kinds: alife_world::PlayerCareKindSet::single(kind),
            applied_tick: Tick::new(tick),
            praise_signal_before: 0.10,
            praise_signal_after: 0.42,
            loneliness_before: 0.61,
            loneliness_after: 0.55,
        },
        tick: Tick::new(tick),
    };
    row
}

fn root_and_visual(
    row: &WorldOrganismPresentationRow,
) -> (ProductionCreatureAssemblyRoot, Fvr04ProductionCreatureVisualMarker) {
    (
        ProductionCreatureAssemblyRoot {
            stable_id: row.world_entity_id,
            organism_id: row.organism_id,
            display_only: true,
        },
        Fvr04ProductionCreatureVisualMarker {
            stable_id: row.world_entity_id,
            organism_id: row.organism_id,
            tile: VoxelTileCoord::new(0, 0),
            expression: CreatureExpressionState::Neutral,
            animation: CreatureAnimationState::Idle,
            lod: Fvr04CreatureLod::CompactVoxel,
            base_translation: Vec3::ZERO,
            local_offset: Vec3::ZERO,
            base_scale: Vec3::ONE,
            local_bounds: hearthling::LOCAL_BOUNDS,
            surface_height: 0.0,
            body_yaw: 0.0,
            head_yaw: 0.0,
            phase: 0.0,
        },
    )
}

#[test]
fn care_receipt_validation_display_expiry_and_replacement_work() {
    let row = receipt_row(PlayerCareKind::Pet, 3);
    let (root, visual) = root_and_visual(&row);
    assert_eq!(
        cared_row(&root, &visual, Some(&row.object), Some(&row)).map(|r| r.display_kind()),
        Some(Some(PlayerCareKind::Pet))
    );
    assert!(
        cared_row(&root, &visual, None, Some(&row)).is_none()
            && cared_row(&root, &visual, Some(&row.object), None).is_none()
    );

    let bad_row_cases: [fn(&mut WorldOrganismPresentationRow, &ProductionCreatureAssemblyRoot); 8] = [
        |r, rt| r.world_entity_id = WorldEntityId(rt.stable_id.raw() + 1),
        |r, rt| r.organism_id = OrganismId(rt.organism_id.raw() + 1),
        |r, rt| r.object.id = WorldEntityId(rt.stable_id.raw() + 1),
        |r, _| r.object.kind = WorldObjectKind::Food,
        |r, _| r.object.organism_id = None,
        |r, rt| r.object.organism_id = Some(OrganismId(rt.organism_id.raw() + 1)),
        |r, _| r.lifecycle = OrganismLifecycle::Dead { death_tick: Tick::ZERO },
        |r, _| r.last_player_care = alife_world::PresentationEvidence::Unknown,
    ];
    for mutate in bad_row_cases {
        let mut bad = row.clone();
        mutate(&mut bad, &root);
        assert!(cared_row(&root, &visual, Some(&row.object), Some(&bad)).is_none());
    }
    let bad_obj_cases: [fn(&mut alife_world::WorldObject, &ProductionCreatureAssemblyRoot); 4] = [
        |o, rt| o.id = WorldEntityId(rt.stable_id.raw() + 1),
        |o, _| o.kind = WorldObjectKind::Food,
        |o, _| o.organism_id = None,
        |o, rt| o.organism_id = Some(OrganismId(rt.organism_id.raw() + 1)),
    ];
    for mutate in bad_obj_cases {
        let mut obj = row.object.clone();
        mutate(&mut obj, &root);
        assert!(cared_row(&root, &visual, Some(&obj), Some(&row)).is_none());
    }
    assert!(cared_row(
        &root,
        &Fvr04ProductionCreatureVisualMarker { stable_id: WorldEntityId(root.stable_id.raw() + 1), ..visual },
        Some(&row.object),
        Some(&row)
    )
    .is_none());
    assert!(cared_row(
        &root,
        &Fvr04ProductionCreatureVisualMarker { organism_id: OrganismId(root.organism_id.raw() + 1), ..visual },
        Some(&row.object),
        Some(&row)
    )
    .is_none());
    assert!(cared_row(
        &ProductionCreatureAssemblyRoot { organism_id: OrganismId(2), ..root },
        &visual,
        Some(&row.object),
        Some(&row)
    )
    .is_none());
    let empty = LiveBrainPresentationFrame::try_new(Vec::new(), Tick::ZERO, Vec::new()).unwrap();
    assert!(cared_receipt(&empty, &root, &visual).is_none());

    // End-to-end receipt -> glyph spawn -> expiry -> no replay -> fresh receipt replacement
    let mut world = cared_game();
    let (organism, entity) = world.organism_entity_ids()[0];
    let pos = world.entity(entity).unwrap().position;
    world.queue_player_care(organism, pos, false).unwrap();
    let tick = world.try_advance_tick().unwrap();
    assert_eq!(world.last_player_care(organism).unwrap().applied_tick, tick);
    let frame = LiveBrainPresentationFrame::from_authoritative_world(Vec::new(), &world).unwrap();
    let frame_row = frame.organism_snapshots().remove(0);
    let (fr, fv) = root_and_visual(&frame_row);
    assert_eq!(cared_receipt(&frame, &fr, &fv).map(|r| r.display_kind()), Some(Some(PlayerCareKind::Pet)));

    let mut app = App::new();
    app.insert_resource(Time::<()>::default())
        .insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&world).unwrap())
        .add_systems(Update, sync);
    let spawned_root = app.world_mut().spawn((fr, fv, Transform::default(), Fvr04ProductionRuntimeSceneRoot)).id();
    let advance = |app: &mut App, ms: u64| {
        app.world_mut().resource_mut::<Time>().advance_by(Duration::from_millis(ms));
        app.update();
    };
    let cues = |app: &mut App| -> Vec<Entity> {
        app.world_mut().query_filtered::<Entity, With<CareCue>>().iter(app.world()).collect()
    };
    let icon = |app: &App, cue: Entity| -> &'static str {
        let child = app.world().get::<Children>(cue).unwrap()[0];
        assert!(app.world().get::<bevy::prelude::Text2d>(child).is_none());
        app.world().get::<CareGlyph>(child).unwrap().icon()
    };

    advance(&mut app, 0);
    let c = cues(&mut app);
    assert!(
        c.len() == 1
            && app.world().get::<ChildOf>(c[0]).unwrap().parent() == spawned_root
            && icon(&app, c[0]) == "touch"
    );
    advance(&mut app, 4_000);
    assert!(cues(&mut app).is_empty());
    advance(&mut app, 5_000);
    assert!(cues(&mut app).is_empty());

    world.queue_player_care(organism, pos, true).unwrap();
    world.try_advance_tick().unwrap();
    app.world_mut().resource_mut::<LiveBrainPresentationFrameResource>().reseed_from_loaded_world(&world).unwrap();
    advance(&mut app, 0);
    let c = cues(&mut app);
    assert!(c.len() == 1 && icon(&app, c[0]) == "praise");

    // Tick reversal / world reload resets badge history so lower-tick care displays again.
    let mut earlier = cared_game();
    let (org2, ent2) = earlier.organism_entity_ids()[0];
    let pos2 = earlier.entity(ent2).unwrap().position;
    app.world_mut().resource_mut::<LiveBrainPresentationFrameResource>().reseed_from_loaded_world(&earlier).unwrap();
    advance(&mut app, 0);
    assert!(cues(&mut app).is_empty());

    earlier.queue_player_care(org2, pos2, false).unwrap();
    earlier.try_advance_tick().unwrap();
    app.world_mut().resource_mut::<LiveBrainPresentationFrameResource>().reseed_from_loaded_world(&earlier).unwrap();
    advance(&mut app, 0);
    let c = cues(&mut app);
    assert!(c.len() == 1 && icon(&app, c[0]) == "touch");

    // Explicit reload epoch reset also clears active cues and allows fresh replay at same tick.
    advance(&mut app, 4_000);
    assert!(cues(&mut app).is_empty());
    reset(app.world_mut());
    advance(&mut app, 0);
    let c = cues(&mut app);
    assert!(c.len() == 1 && icon(&app, c[0]) == "touch");
}
