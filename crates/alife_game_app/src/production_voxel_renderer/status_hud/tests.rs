use super::*;
use alife_core::{BrainCapacityClass, CreatureGenome, FoundationGeneticIdentity, Tick, Vec3f};
use alife_world::{HeadlessScenarioBuilder, PlayerCareKindSet, WorldOrganismRecord};

#[test]
fn portrait_shows_only_the_selected_rig_without_hiding_anything_in_the_world() {
    use bevy::camera::visibility::VisibleEntities;
    use std::any::TypeId;

    let mut app = App::new();
    app.add_systems(PostUpdate, isolate_portrait);
    let world = app.world_mut();
    let first = world.spawn_empty().id();
    let rig = world.spawn(ChildOf(first)).id();
    let face = world.spawn(ChildOf(rig)).id();
    let second = world.spawn_empty().id();
    let other_face = world.spawn(ChildOf(second)).id();
    let foliage = world.spawn_empty().id();
    let meshes = TypeId::of::<Mesh3d>();
    let scene = [foliage, other_face, face, first];
    let mut all = VisibleEntities::default();
    all.get_mut(meshes).extend(scene);
    let main = world.spawn(all.clone()).id();
    let portrait = world.spawn((PortraitCamera(None), VisibleEntities::default())).id();
    for (subject, expected) in [(Some(first), &[face, first][..]), (Some(second), &[other_face][..]), (None, &[][..])] {
        app.world_mut().entity_mut(portrait).insert((PortraitCamera(subject), all.clone()));
        app.update();
        assert_eq!(app.world().get::<VisibleEntities>(portrait).unwrap().get(meshes), expected);
        assert_eq!(app.world().get::<VisibleEntities>(main).unwrap().get(meshes), &scene);
    }
}

fn authoritative_world() -> HeadlessWorld {
    with_needs(|_, _| {})
}

fn with_needs(set: impl Fn(OrganismId, &mut alife_core::BiochemistryState)) -> HeadlessWorld {
    let mut world = HeadlessScenarioBuilder::new(21)
        .agent("agent", OrganismId(1), Vec3f::ZERO)
        .agent("other", OrganismId(2), Vec3f::new(3.0, 0.0, 0.0))
        .food("food", Vec3f::new(0.0, 0.0, 0.5), 0.8)
        .build()
        .unwrap();
    for (label, id) in [("agent", OrganismId(1)), ("other", OrganismId(2))] {
        let entity = world.entity_id(label).unwrap();
        let genome = CreatureGenome::early_mammal_founder(
            21,
            FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
        )
        .unwrap();
        let phenotype = genome.express().unwrap();
        let mut chemistry = alife_core::BiochemistryState::new_with_age(&phenotype, Tick::ZERO, Tick::ZERO).unwrap();
        set(id, &mut chemistry);
        world
            .register_organism_record(
                WorldOrganismRecord::new(id, entity, genome, phenotype, chemistry, Tick::ZERO).unwrap(),
            )
            .unwrap();
    }
    world
}

fn sample_row() -> WorldOrganismPresentationRow {
    authoritative_world().presentation_snapshot().organisms.remove(0)
}

#[test]
fn need_meters_urgent_alert_pregnancy_and_debug_lines_preserve_truth() {
    let mut row = sample_row();
    row.pregnancy_due = Some(Tick::new(601));
    assert_eq!(stage_and_age(&row, Tick::new(1)), ("Pregnant", "Due in 30s".into()));
    assert_eq!(stage_and_age(&row, Tick::new(601)), ("Pregnant", "Due now".into()));

    assert_eq!(Quantity::Hunger.meter_label(), "Fullness");
    row.biochemistry.homeostasis.drives.hunger = 0.11;
    row.body.energy = 0.22;
    row.body.health = 0.47;
    assert_eq!(QUANTITIES.map(|q| q.value(&row)), [Some(1.0 - 0.11), Some(0.22), None, Some(0.47), None]);
    row.body.energy = f32::NAN;
    assert_eq!(Quantity::Energy.value(&row), None);

    row.biochemistry.homeostasis.drives.hunger = 0.87;
    assert_eq!(urgent_need(&row), Some((Quantity::Hunger, 0.87)));
    row.biochemistry.homeostasis.drives.pain = 0.92;
    assert_eq!(urgent_need(&row), Some((Quantity::Health, 0.92)));
    row.object.consumed = true;
    assert_eq!(urgent_need(&row), None);
}

fn sleep_first_resident(world: &mut HeadlessWorld) {
    use alife_core::BodyEventDelta;
    let events = BTreeMap::from([(1, BodyEventDelta { sleep_recovery: 1.0, ..BodyEventDelta::zero() })]);
    world.try_advance_tick_with_body_events(&events).unwrap();
}

#[test]
fn sleep_badge_and_description_follow_the_selected_body_on_each_sync() {
    let mut app = care_dock::tests::layout_app(Vec2::new(640., 360.));
    let mut live = authoritative_world();
    let first = live.entity_id("agent").unwrap();
    let other = live.entity_id("other").unwrap();
    let long_name = "Long name for a wee Hearthling";
    live.rename_agent(first, long_name).unwrap();
    let w = app.world_mut();
    spawn(w);
    let card = w.query_filtered::<Entity, With<Card>>().single(w).unwrap();
    let badge = w.query_filtered::<Entity, With<SleepBadge>>().single(w).unwrap();
    let check = |w: &mut World, id: Option<WorldEntityId>, asleep: bool| {
        w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = id.map(|id| StableVoxelObjectRef {
            kind: StableVoxelRefKind::Creature,
            stable_id: Some(id),
            tile: None,
            chunk: VoxelChunkCoord::for_tile(16, VoxelTileCoord::new(0, 0)),
        });
        sync(w);
        let expected = if asleep { Visibility::Inherited } else { Visibility::Hidden };
        assert_eq!(w.get::<Visibility>(badge), Some(&expected));
        let desc = w.get::<AccessibilityNode>(card).unwrap();
        assert_eq!(desc.is_hidden(), id.is_none());
        assert_eq!(desc.description(), id.map(|_| if asleep { "Baby. Day 1. Asleep." } else { "Baby. Day 1." }));
        if id == Some(first) {
            assert_eq!(w.query_filtered::<&Text, With<NameText>>().single(w).unwrap().0, long_name);
        }
    };

    w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&live).unwrap());
    check(w, Some(first), false);
    sleep_first_resident(&mut live);
    w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&live).unwrap());
    check(w, Some(first), true);
    check(w, Some(first), true);
    check(w, Some(other), false);
    check(w, Some(first), true);
    check(w, None, false);
    check(w, Some(first), true);
    live.try_advance_tick().unwrap();
    w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&live).unwrap());
    check(w, Some(first), false);
}

#[cfg(feature = "gpu-runtime")]
mod find_awake {
    use super::*;
    use care_dock::{Action, Evidence, State};

    fn setup(live: &HeadlessWorld) -> (App, Entity) {
        let mut app = care_dock::tests::layout_app(Vec2::new(640., 360.));
        let w = app.world_mut();
        let id = live.entity_id("other").unwrap();
        let tile = VoxelTileCoord::new(3, 0);
        let root = w
            .spawn((
                ProductionCreatureAssemblyRoot { stable_id: id, organism_id: OrganismId(2), display_only: true },
                Fvr03ProductionVoxelCreatureMarker { stable_id: id, tile },
            ))
            .id();
        w.init_resource::<HudInput>();
        w.init_resource::<ButtonInput<MouseButton>>();
        w.init_resource::<ButtonInput<KeyCode>>();
        w.insert_resource(Fvr04ProductionCreatureFollowResource { enabled: false, target_stable_id: None });
        let selected = Some(StableVoxelObjectRef {
            kind: StableVoxelRefKind::Creature,
            stable_id: live.entity_id("agent"),
            tile: None,
            chunk: VoxelChunkCoord::for_tile(16, tile),
        });
        w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = selected;
        w.resource_mut::<State>().observe_selection(selected);
        w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(live).unwrap());
        (app, root)
    }

    fn record(w: &mut World, action: Action, evidence: Evidence) {
        let selected = w.resource::<Fvr03ProductionVoxelSelectionResource>().selected;
        w.resource_scope(|w, mut dock: Mut<State>| {
            dock.record_targeted(
                action,
                evidence,
                selected,
                &w.resource::<LiveBrainPresentationFrameResource>().current,
            );
        });
        care_dock::sync(w);
    }

    fn button(w: &mut World) -> Option<(Entity, Control)> {
        w.query::<(Entity, &Control)>()
            .iter(w)
            .find_map(|(e, c)| matches!(c, Control::FindAwake(..)).then_some((e, *c)))
    }

}

fn bio_lens_app(size: Vec2) -> App {
    let mut app = care_dock::tests::layout_app(size);
    let mut live = with_needs(|id, bio| {
        bio.homeostasis.drives.hunger = if id == OrganismId(1) { 0.31 } else { 0.64 };
    });
    let id = live.entity_id("agent").unwrap();
    live.rename_agent(id, "Long name for a wee Hearthling").unwrap();
    let w = app.world_mut();
    w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&live).unwrap());
    w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = Some(StableVoxelObjectRef {
        kind: StableVoxelRefKind::Creature,
        stable_id: Some(id),
        tile: None,
        chunk: VoxelChunkCoord::for_tile(16, VoxelTileCoord::new(0, 0)),
    });
    spawn(w);
    w.resource_mut::<HudInput>().bio_lens_open = true;
    sync(w);
    app
}

#[test]
fn gameplay_hud_layout_footprint_and_bio_lens_drawer_work() {
    let size = Vec2::new(1920.0, 1080.0);
    let mut app = care_dock::tests::layout_app(size);
    let world = authoritative_world();
    let id = world.entity_id("agent").unwrap();
    app.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&world).unwrap());
    spawn(app.world_mut());
    sync(app.world_mut());
    app.update();
    let w = app.world_mut();
    let card = w.query_filtered::<Entity, With<Card>>().single(w).unwrap();
    let strip = w.query_filtered::<Entity, With<Strip>>().single(w).unwrap();
    let drawer = w.query_filtered::<Entity, With<BioLensDrawer>>().single(w).unwrap();
    assert_eq!(w.get::<Visibility>(card), Some(&Visibility::Hidden));
    assert_eq!(w.get::<Visibility>(drawer), Some(&Visibility::Hidden));

    w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = Some(StableVoxelObjectRef {
        kind: StableVoxelRefKind::Creature,
        stable_id: Some(id),
        tile: None,
        chunk: VoxelChunkCoord::for_tile(16, VoxelTileCoord::new(0, 0)),
    });
    w.resource_mut::<HudInput>().bio_lens_open = true;
    sync(w);
    app.update();
    let w = app.world_mut();
    let card_size = w.get::<ComputedNode>(card).unwrap().size();
    let strip_size = w.get::<ComputedNode>(strip).unwrap().size();
    let dock = care_dock::dock_size(size);
    assert!(
        card_size.element_product() + strip_size.element_product() + dock.element_product()
            < 0.12 * size.element_product()
    );
    assert_eq!(w.get::<Visibility>(drawer), Some(&Visibility::Inherited));
    assert_eq!(w.query::<&BioLensFill>().iter(w).count(), 15);
}

#[test]
fn strip_corner_buttons_and_shortcut_labels_follow_player_settings() {
    let dir = std::env::temp_dir().join(format!("alife-hud-ps-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (loaded, _) = crate::player_settings::PlayerSettings::load_or_recover(
        &dir.join("player_settings.json"),
        None,
        None,
        None,
        ProductionFrontendProfileId::MinSpecComfort1080p,
    );
    let mut ps = crate::production_voxel_renderer::settings_runtime::PlayerSettingsState {
        path: dir.join("player_settings.json"),
        applied: loaded.clone(),
        draft: loaded,
        dry_run: true,
        ..crate::production_voxel_renderer::settings_runtime::tests::test_state(&dir)
    };
    ps.draft.interface.show_corner_buttons = false;
    ps.draft.kbm.rebind_key(
        crate::player_settings::GameAction::PhotoShutter,
        crate::player_settings::BindingSlotIndex::Primary,
        crate::player_settings::BindableKey::KeyP,
    );

    let mut app = care_dock::tests::layout_app(Vec2::new(1280.0, 720.0));
    app.insert_resource(ps);
    spawn(app.world_mut());
    sync(app.world_mut());
    let w = app.world_mut();
    for (ctrl, node, vis, acc) in w.query::<(&Control, &Node, &Visibility, &AccessibilityNode)>().iter(w) {
        if matches!(ctrl, Control::Menu | Control::Photos | Control::Garden | Control::Map) {
            assert_eq!(node.display, Display::None);
            assert_eq!(*vis, Visibility::Hidden);
            assert!(acc.is_hidden());
        }
        if *ctrl == Control::Photos {
            assert!(acc.label().is_some_and(|l| l.contains("P.")));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn hungry_frame() -> LiveBrainPresentationFrameResource {
    let mut scene = with_needs(|id, bio| {
        bio.homeostasis.drives.hunger = if id == OrganismId(1) { 0.92 } else { 0.84 };
    });
    scene.rename_agent(scene.entity_id("agent").unwrap(), "Long name for a wee Hearthling").unwrap();
    LiveBrainPresentationFrameResource::from_authoritative_world(&scene).unwrap()
}

#[cfg(feature = "gpu-runtime")]
mod compact_care {
    use super::*;
    use care_dock::{Action, Evidence, State};

    fn frame(app: &mut App) -> &mut World {
        let w = app.world_mut();
        care_dock::sync(w);
        sync(w);
        app.update();
        app.world_mut()
    }

    fn check_drawer(w: &mut World, shown: bool) {
        let (node, vis, label) =
            w.query_filtered::<(&Node, &Visibility, &AccessibilityNode), With<BioLensDrawer>>().single(w).unwrap();
        assert_eq!(node.display != Display::None, shown);
        assert_eq!(*vis != Visibility::Hidden, shown);
        assert_eq!(!label.is_hidden(), shown);
    }

    fn check_caption(w: &mut World, matches: impl Fn(&str) -> bool, hidden: bool) -> Entity {
        let (text, label, parent) = w
            .query::<(&Text, &AccessibilityNode, &ChildOf)>()
            .iter(w)
            .find(|(text, ..)| matches(&text.0))
            .expect("care caption");
        assert_eq!(label.label(), Some(text.0.as_str()));
        assert_eq!(label.is_hidden(), hidden);
        let banner = parent.parent();
        let visible = w.get::<Node>(banner).unwrap().display != Display::None
            && *w.get::<Visibility>(banner).unwrap() != Visibility::Hidden;
        assert_eq!(visible, !hidden);
        banner
    }

    fn offer_food(w: &mut World) -> WorldEntityId {
        let frame = &w.resource::<LiveBrainPresentationFrameResource>().current;
        let food = frame.objects().find(|o| o.kind == WorldObjectKind::Food && !o.consumed).unwrap().id;
        w.resource_mut::<State>().record(Action::Food, Evidence::Placed(food));
        food
    }

    fn check_offer(w: &mut World, food: WorldEntityId, hidden: bool) {
        let banner = check_caption(w, |s| s.starts_with("Food placed"), hidden);
        let (_, label, parent) = w
            .query::<(&Control, &AccessibilityNode, &ChildOf)>()
            .iter(w)
            .find(|(control, ..)| **control == Control::FindOffer(food))
            .expect("Find for the placed food");
        assert_eq!(parent.parent(), banner);
        assert_eq!(label.label(), Some("Find food"));
        assert_eq!(label.is_hidden(), hidden);
    }

}
