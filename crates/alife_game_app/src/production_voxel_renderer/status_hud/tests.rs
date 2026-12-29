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

    assert_eq!(debug_care_line(&PresentationEvidence::Unknown), "care: unknown (no receipt recorded)");
    let mut mixed = PlayerCareKindSet::empty();
    mixed.insert(PlayerCareKind::Pet);
    mixed.insert(PlayerCareKind::Praise);
    assert!(debug_care_line(&PresentationEvidence::Observed {
        value: PlayerCareReceipt {
            kinds: mixed,
            applied_tick: Tick::new(7),
            praise_signal_before: 0.1,
            praise_signal_after: 0.4,
            loneliness_before: 0.6,
            loneliness_after: 0.5
        },
        tick: Tick::new(7),
    })
    .contains("Petted and Praised"));
    assert_eq!(debug_familiarity_line(&PresentationEvidence::Unknown), "familiarity: unknown (no interaction history)");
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

    #[test]
    fn missed_care_offers_one_captured_camera_click_without_replaying_care() {
        use bevy::ecs::system::RunSystemOnce;
        let mut live = authoritative_world();
        sleep_first_resident(&mut live);
        let before = live.canonical_signature_digest().unwrap();
        let id = live.entity_id("other").unwrap();
        let (mut app, root) = setup(&live);
        let w = app.world_mut();
        w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = true;
        record(w, Action::Praise, Evidence::Asleep);
        let (entity, control) = button(w).unwrap();
        assert!(matches!(control, Control::FindAwake(target, OrganismId(2), _) if target == id));
        assert_eq!(w.get::<AccessibilityNode>(entity).unwrap().label(), Some("Find awake"));
        assert!(w.query::<&Text>().iter(w).any(|t| t.0.contains("other is awake")));
        let selected = |w: &World| w.resource::<Fvr03ProductionVoxelSelectionResource>().selected.unwrap().stable_id;
        assert_eq!(selected(w), live.entity_id("agent"));
        w.entity_mut(entity).insert((InheritedVisibility::VISIBLE, UiPointer::Pressed));
        w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
        collect_input(w);
        care_dock::collect_input(w);
        assert!(!w.run_system_once(care_dock::world_input_allowed).unwrap());
        assert!(w.resource::<HudInput>().action.is_none());
        assert_eq!(selected(w), live.entity_id("agent"), "capture only when the runtime is absent");
        // Supply the same live CPU world to the admission and camera steps.
        assert!(State::awake_ready(w, &live, control));
        w.get_mut::<ProductionCreatureAssemblyRoot>(root).unwrap().organism_id = OrganismId(1);
        focus_recipient(w, control);
        assert_eq!(selected(w), live.entity_id("agent"));
        w.get_mut::<ProductionCreatureAssemblyRoot>(root).unwrap().organism_id = OrganismId(2);
        focus_recipient(w, control);
        care_dock::sync(w);
        assert_eq!(selected(w), Some(id));
        let follow = w.resource::<Fvr04ProductionCreatureFollowResource>();
        assert!(follow.enabled && follow.target_stable_id == Some(id));
        assert!(w.resource::<Fvr05ProductionUxStateResource>().settings.paused);
        assert!(button(w).is_none() && !State::awake_ready(w, &live, control));
        assert!(w.resource_mut::<State>().take_pending().is_none());
        assert_eq!(live.canonical_signature_digest().unwrap(), before);
    }

    #[test]
    fn only_current_missed_pet_or_praise_can_focus_an_awake_living_body() {
        let mut live = authoritative_world();
        sleep_first_resident(&mut live);
        let (mut app, root) = setup(&live);
        let w = app.world_mut();
        for (action, result) in
            [(Action::Scold, Evidence::Asleep), (Action::Pet, Evidence::Queued), (Action::Praise, Evidence::Unnoticed)]
        {
            record(w, action, result);
            assert!(button(w).is_none());
        }
        record(w, Action::Pet, Evidence::Asleep);
        let (old, stale) = button(w).unwrap();
        record(w, Action::Pet, Evidence::Asleep);
        let (now, control) = button(w).unwrap();
        assert_ne!(old, now);
        assert!(!State::awake_ready(w, &live, stale));
        w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyD);
        assert!(!State::awake_ready(w, &live, control));
        w.resource_mut::<ButtonInput<KeyCode>>().reset_all();
        live.begin_player_hold(live.entity_id("other").unwrap()).unwrap();
        assert!(!State::awake_ready(w, &live, control));
        live.release_player_hold().unwrap();
        assert!(State::awake_ready(w, &live, control));
        let mut dead = live.organism_registry().get(OrganismId(2)).unwrap().clone();
        dead.mark_dead(live.tick()).unwrap();
        live.replace_organism_record_exact(dead).unwrap();
        assert!(!State::awake_ready(w, &live, control));
        w.despawn(root);
        care_dock::sync(w);
        assert!(button(w).is_none());
        assert!(!w.query::<&Text>().iter(w).any(|t| t.0.contains("Everyone is asleep")));
    }

    #[test]
    fn a_replaced_or_expired_notice_revokes_the_click_even_while_paused() {
        let mut live = authoritative_world();
        sleep_first_resident(&mut live);
        let (mut app, _) = setup(&live);
        let w = app.world_mut();
        w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = true;
        record(w, Action::Pet, Evidence::Asleep);
        let (_, old) = button(w).unwrap();
        w.resource_mut::<State>().record(Action::Praise, Evidence::Queued);
        assert!(!State::awake_ready(w, &live, old));
        record(w, Action::Praise, Evidence::Asleep);
        let (_, current) = button(w).unwrap();
        w.init_resource::<Time<Real>>();
        for _ in 0..20 {
            w.resource_mut::<Time<Real>>().advance_by(std::time::Duration::from_millis(250));
            care_dock::sync(w);
        }
        assert!(button(w).is_none() && !State::awake_ready(w, &live, current));
    }

    #[test]
    fn all_asleep_tracks_pause_and_a_closed_notice_cannot_reappear() {
        use alife_core::BodyEventDelta;
        let mut live = authoritative_world();
        sleep_first_resident(&mut live);
        let (mut app, _) = setup(&live);
        let w = app.world_mut();
        record(w, Action::Praise, Evidence::Asleep);
        let (_, control) = button(w).unwrap();
        let sleep = || BodyEventDelta { sleep_recovery: 1., ..BodyEventDelta::zero() };
        live.try_advance_tick_with_body_events(&BTreeMap::from([(1, sleep()), (2, sleep())])).unwrap();
        assert!(!State::awake_ready(w, &live, control), "the frame still shows an awake resident");
        w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&live).unwrap());
        for paused in [true, false] {
            w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = paused;
            care_dock::sync(w);
            assert!(button(w).is_none());
            assert!(w
                .query::<&Text>()
                .iter(w)
                .any(|t| t.0.contains("Everyone is asleep") && t.0.contains("Resume") == paused));
        }
        w.resource_mut::<Fvr05ProductionUxStateResource>().show_help = true;
        care_dock::sync(w);
        w.resource_mut::<Fvr05ProductionUxStateResource>().show_help = false;
        care_dock::sync(w);
        assert!(!w.query::<&Text>().iter(w).any(|t| t.0.contains("Everyone is asleep")));
    }
}

#[test]
fn bio_lens_labels_follow_contract_inputs_and_raw_readings() {
    let mut row = sample_row();
    let d = &mut row.biochemistry.homeostasis.drives;
    d.hunger = 0.01;
    d.pain = 0.02;
    d.temperature_stress = 0.03;
    d.fatigue = 0.04;
    d.fear = 0.05;
    d.loneliness = 0.06;
    d.curiosity = 0.07;
    d.brain_atp = 0.08;
    d.reproductive_drive = 0.09;
    d.extension[0] = 0.10;
    let h = &mut row.biochemistry.homeostasis.hormones;
    h.adrenaline = 0.12;
    h.cortisol = 0.13;
    h.dopamine = 0.14;
    h.oxytocin = 0.15;
    h.serotonin = 0.16;
    // Contract order, independent of the drawer's priority order.
    let expected = [
        ("Hunger", "Drive"),
        ("Pain", "Drive"),
        ("Temperature stress", "Stress"),
        ("Fatigue", "Drive"),
        ("Fear", "Drive"),
        ("Loneliness", "Drive"),
        ("Curiosity", "Drive"),
        ("Brain fuel (ATP)", "Fuel"),
        ("Mating drive", "Drive"),
        ("Boredom", "Drive"),
        ("Retired slot", "Reserved"),
        ("Adrenaline", "Hormone"),
        ("Cortisol", "Hormone"),
        ("Dopamine", "Hormone"),
        ("Oxytocin", "Hormone"),
        ("Serotonin", "Hormone"),
    ];
    for (i, (name, kind)) in expected.into_iter().enumerate() {
        let id = format!("n{}", 256 + i);
        let ch = BIO_CHANNELS.into_iter().find(|ch| ch.label().1 == id).unwrap();
        assert_eq!(ch.label(), (name, id.as_str(), kind));
        let value = ch.value(&row);
        if i == 10 {
            assert_eq!(value, None);
            assert_eq!(ch.reading(value), "n266");
        } else {
            assert_eq!(value, Some((i + 1) as f32 / 100.0));
            assert_eq!(ch.reading(value), format!("0.{:02}", i + 1));
        }
    }
    for v in [f32::NAN, -0.1, 1.1] {
        row.biochemistry.homeostasis.drives.temperature_stress = v;
        assert_eq!(BioChannel::Temp.reading(BioChannel::Temp.value(&row)), "N/A");
    }
    assert_eq!(BioChannel::Temp.reading(Some(0.0)), "0.00");
    assert_eq!(BioChannel::Temp.reading(Some(1.0)), "1.00");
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
fn bio_lens_compact_rows_clear_the_card_strip_and_dock() {
    use bevy::ui::UiGlobalTransform;
    for (size, height, row_height) in
        [(Vec2::new(640., 360.), 198., 19.), (Vec2::new(640., 335.), 182., 17.), (Vec2::new(360., 640.), 198., 19.)]
    {
        let mut app = bio_lens_app(size);
        let w = app.world_mut();
        // UiSurface has no font atlas. Reserve the widest label and a 1.00 reading.
        for (text, mut node, value) in w.query::<(&Text, &mut Node, Has<BioLensValue>)>().iter_mut(w) {
            if value {
                node.min_width = px(27);
            } else if text.0 == "Temperature stress" {
                node.min_width = px(108);
            } else if text.0 == "Mating drive" {
                node.min_width = px(80);
            }
        }
        app.update();
        let w = app.world_mut();
        let bounds = |(n, t): (&ComputedNode, &UiGlobalTransform)| {
            Rect::from_center_size(t.affine().transform_point2(Vec2::ZERO), n.size())
        };
        let drawer =
            bounds(w.query_filtered::<(&ComputedNode, &UiGlobalTransform), With<BioLensDrawer>>().single(w).unwrap());
        let card = bounds(w.query_filtered::<(&ComputedNode, &UiGlobalTransform), With<Card>>().single(w).unwrap());
        assert_eq!(drawer.size(), Vec2::new(268., height));
        assert!(drawer.min.x >= 0. && drawer.max.x <= size.x && drawer.min.y >= 55.);
        assert!(drawer.max.y <= size.y - care_dock::dock_top_from_bottom(w, size));
        assert!(drawer.intersect(card).is_empty());
        assert_eq!(w.query_filtered::<&Text, With<NameText>>().single(w).unwrap().0, "Long name for a wee Hearthling");
        let mut cells = Vec::new();
        for (cell, node, pose) in w.query::<(&BioLensCell, &ComputedNode, &UiGlobalTransform)>().iter(w) {
            let rect = bounds((node, pose));
            assert!(rect.min.cmpge(drawer.min).all() && rect.max.cmple(drawer.max).all());
            assert!(rect.width() >= if cell.0 == BioChannel::Temp { 138. } else { 110. });
            assert_eq!(rect.height(), row_height);
            assert!(cells.iter().all(|other| rect.intersect(*other).is_empty()));
            cells.push(rect);
        }
        assert_eq!(cells.len(), 16);
    }
}

#[test]
fn bio_lens_hover_blocks_world_input_and_clears_on_stale_selection() {
    let mut app = bio_lens_app(Vec2::new(640., 360.));
    let w = app.world_mut();
    w.init_resource::<ButtonInput<MouseButton>>();
    let drawer = w.query_filtered::<Entity, With<BioLensDrawer>>().single(w).unwrap();
    let detail = w.query_filtered::<Entity, With<BioLensDetail>>().single(w).unwrap();
    let cell = w.query::<(Entity, &BioLensCell)>().iter(w).find(|(_, c)| c.0 == BioChannel::Hunger).unwrap().0;
    let value = w.query::<(Entity, &BioLensValue)>().iter(w).find(|(_, c)| c.0 == BioChannel::Hunger).unwrap().0;
    assert_eq!(w.get::<Text>(value).unwrap().0, "0.31");
    w.entity_mut(cell).insert((InheritedVisibility::VISIBLE, UiPointer::Hovered));
    sync(w);
    collect_input(w);
    assert_eq!(w.get::<Text>(detail).unwrap().0, "n256 · Drive");
    assert!(w.resource::<HudInput>().pointer);
    w.entity_mut(cell).insert(UiPointer::None);
    sync(w);
    assert_eq!(w.get::<Text>(detail).unwrap().0, BIO_HINT);
    w.entity_mut(cell).insert(UiPointer::Pressed);
    w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
    collect_input(w);
    let input = w.resource::<HudInput>();
    assert!(input.pointer && input.held && input.action.is_none());
    let other = w
        .resource::<LiveBrainPresentationFrameResource>()
        .current
        .organisms()
        .find(|r| r.organism_id == OrganismId(2))
        .unwrap()
        .world_entity_id;
    w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected.as_mut().unwrap().stable_id = Some(other);
    sync(w);
    assert_eq!(w.get::<Text>(value).unwrap().0, "0.64");
    w.remove_resource::<LiveBrainPresentationFrameResource>();
    sync(w);
    assert_eq!(w.get::<Visibility>(drawer), Some(&Visibility::Hidden));
    assert!(w.get::<AccessibilityNode>(drawer).unwrap().is_hidden());
    assert_eq!(w.get::<UiPointer>(cell), Some(&UiPointer::None));
    assert_eq!(w.get::<Text>(detail).unwrap().0, BIO_HINT);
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
    assert_eq!(w.query::<&BioLensFill>().iter(w).count(), 16);
}

#[test]
fn feed_and_satchel_controls_do_not_share_the_footprint_of_the_creature_card() {
    use bevy::ui::UiGlobalTransform;
    let live = authoritative_world();
    let id = live.entity_id("agent").unwrap();
    for (size, safe) in [
        (Vec2::new(640., 360.), 100),
        (Vec2::new(960., 540.), 100),
        (Vec2::new(1280., 720.), 85),
        (Vec2::new(1280., 720.), 100),
        (Vec2::new(1920., 1080.), 100),
    ] {
        let mut app = care_dock::tests::layout_app(size);
        let mut settings = settings_runtime::tests::test_state(&std::env::temp_dir());
        settings.applied.display.safe_area_percent = safe;
        settings.draft.display.safe_area_percent = safe;
        app.insert_resource(settings);
        app.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&live).unwrap());
        spawn(app.world_mut());
        app.world_mut().resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = Some(StableVoxelObjectRef {
            kind: StableVoxelRefKind::Creature,
            stable_id: Some(id),
            tile: None,
            chunk: VoxelChunkCoord::for_tile(16, VoxelTileCoord::new(0, 0)),
        });
        app.world_mut().resource_mut::<HudInput>().bio_lens_open = true;
        for picker in [Some(true), Some(false), None] {
            care_dock::tests::open_picker(app.world_mut(), picker);
            for _ in 0..3 {
                care_dock::sync(app.world_mut());
                sync(app.world_mut());
                app.update();
            }
            let w = app.world_mut();
            let bounds = |(node, pose): (&ComputedNode, &UiGlobalTransform)| {
                Rect::from_center_size(pose.affine().transform_point2(Vec2::ZERO), node.size())
            };
            let card = bounds(w.query_filtered::<(&ComputedNode, &UiGlobalTransform), With<Card>>().single(w).unwrap());
            if picker.is_none() || size.y >= 540. {
                assert!(card.width() > 200., "portrait missing {size:?} {picker:?}");
            }
            let bio = bounds(
                w.query_filtered::<(&ComputedNode, &UiGlobalTransform), With<BioLensDrawer>>().single(w).unwrap(),
            );
            let label = match picker {
                Some(true) => "Feed basket",
                Some(false) => "Satchel drawer",
                None => continue,
            };
            let popup = w
                .query::<(&Name, &ComputedNode, &UiGlobalTransform)>()
                .iter(w)
                .find_map(|(name, n, t)| (name.as_str() == label).then(|| bounds((n, t))))
                .unwrap();
            assert!(
                popup.width() > 0. && popup.min.cmpge(Vec2::ZERO).all() && popup.max.cmple(size).all(),
                "{size:?} {label}: {popup:?}"
            );
            for panel in [card, bio] {
                assert!(panel.intersect(popup).is_empty(), "{size:?} {label}: {panel:?} overlaps {popup:?}");
            }
        }
    }
}

#[cfg(feature = "production-voxel-frontend")]
#[test]
fn shaper_controls_stay_clear_of_the_selected_creature_and_bio_lens() {
    use bevy::ui::UiGlobalTransform;
    let live = authoritative_world();
    let id = live.entity_id("agent").unwrap();
    for size in [Vec2::new(640., 360.), Vec2::new(960., 540.), Vec2::new(1280., 720.), Vec2::new(1920., 1080.)] {
        let mut app = care_dock::tests::layout_app(size);
        app.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&live).unwrap());
        spawn(app.world_mut());
        app.world_mut().resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = Some(StableVoxelObjectRef {
            kind: StableVoxelRefKind::Creature,
            stable_id: Some(id),
            tile: None,
            chunk: VoxelChunkCoord::for_tile(16, VoxelTileCoord::new(0, 0)),
        });
        app.world_mut().resource_mut::<HudInput>().bio_lens_open = true;
        for paths in [Some(false), Some(true), None] {
            let tiles = if let Some(paths) = paths {
                shaper::Tray::open_for_card_test(app.world_mut(), size, paths)
            } else {
                app.world_mut().remove_resource::<shaper::Tray>();
                vec![]
            };
            for _ in 0..3 {
                care_dock::sync(app.world_mut());
                sync(app.world_mut());
                app.update();
            }
            let w = app.world_mut();
            let bounds = |(node, pose): (&ComputedNode, &UiGlobalTransform)| {
                Rect::from_center_size(pose.affine().transform_point2(Vec2::ZERO), node.size())
            };
            let card = bounds(w.query_filtered::<(&ComputedNode, &UiGlobalTransform), With<Card>>().single(w).unwrap());
            let bio = bounds(
                w.query_filtered::<(&ComputedNode, &UiGlobalTransform), With<BioLensDrawer>>().single(w).unwrap(),
            );
            if size.y >= 540. || paths.is_none() {
                assert!(card.width() > 200., "selected creature did not return at {size:?} {paths:?}");
            }
            if size.y >= 540. {
                assert!(bio.width() > 0., "missing Bio at {size:?} {paths:?}");
            }
            for panel in [card, bio] {
                for tile in &tiles {
                    assert!(panel.intersect(*tile).is_empty(), "{size:?} {paths:?} {panel:?} covers {tile:?}");
                }
            }
            assert_eq!(
                w.resource::<Fvr03ProductionVoxelSelectionResource>().selected.and_then(|s| s.stable_id),
                Some(id)
            );
        }
    }
}

#[test]
fn pregnancy_countdown_leaves_room_to_identify_a_founder() {
    let mut app = care_dock::tests::layout_app(Vec2::new(1280.0, 720.0));
    let mut world = authoritative_world();
    let id = world.entity_id("agent").unwrap();
    world.rename_agent(id, "founder-01").unwrap();
    sleep_first_resident(&mut world);
    app.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&world).unwrap());
    let w = app.world_mut();
    spawn(w);
    w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = Some(StableVoxelObjectRef {
        kind: StableVoxelRefKind::Creature,
        stable_id: Some(id),
        tile: None,
        chunk: VoxelChunkCoord::for_tile(16, VoxelTileCoord::new(0, 0)),
    });
    sync(w);
    set_text::<Stage>(w, "Pregnant");
    set_text::<Age>(w, "Due in 30s");
    // The layout harness has no font atlas. Reserve the two expected label
    // widths so this catches the single-row layout even without text shaping.
    let stage = w.query_filtered::<Entity, With<Stage>>().single(w).unwrap();
    let age = w.query_filtered::<Entity, With<Age>>().single(w).unwrap();
    w.get_mut::<Node>(stage).unwrap().min_width = Val::Px(58.0);
    w.get_mut::<Node>(age).unwrap().min_width = Val::Px(72.0);
    let badge = w.query_filtered::<Entity, With<SleepBadge>>().single(w).unwrap();
    let (text, _, mut label) =
        w.query::<(&Text, &ChildOf, &mut Node)>().iter_mut(w).find(|(_, parent, _)| parent.parent() == badge).unwrap();
    assert_eq!(text.0, "Asleep");
    label.min_width = Val::Px(44.0);
    app.update();
    let w = app.world_mut();
    let (badge, vis, pick) =
        w.query_filtered::<(&ComputedNode, &Visibility, &Pickable), With<SleepBadge>>().single(w).unwrap();
    assert_eq!(*vis, Visibility::Inherited);
    assert!(!pick.should_block_lower && !pick.is_hoverable);
    assert!((44.0..=117.0).contains(&badge.size().x) && (13.0..=20.0).contains(&badge.size().y));
    assert_eq!(w.query::<&Meter>().iter(w).count(), QUANTITIES.len());
    let rename = w.query_filtered::<&ComputedNode, With<RenameButton>>().single(w).unwrap();
    assert!(rename.size().x >= 96.0, "name space {:?}", rename.size());
    assert_eq!(w.query_filtered::<&Text, With<NameText>>().single(w).unwrap().0, "founder-01");
}

#[test]
fn canonical_name_updates_while_paused_and_rejects_stale_targets() {
    let mut canonical = authoritative_world();
    let mut row = canonical.presentation_snapshot().organisms.remove(0);
    let (stable, organism) = (row.world_entity_id, row.organism_id);
    canonical.rename_agent(stable, "Étoile 🌙").unwrap();
    assert_eq!(selected_name(Some(&canonical), stable, organism, Some(&row)), Some("Étoile 🌙".into()));
    assert_eq!(selected_name(Some(&canonical), stable, OrganismId(2), Some(&row)), None);
    assert_eq!(selected_name(Some(&HeadlessWorld::new(21)), stable, organism, Some(&row)), None);
    row.lifecycle = alife_world::OrganismLifecycle::Dead { death_tick: Tick(1) };
    assert_eq!(selected_name(None, stable, organism, Some(&row)), None);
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

#[test]
fn playback_targets_stay_put_and_explain_speed_changes_while_paused() {
    use crate::player_settings::{BindingSlotIndex::Primary, GameAction};
    use crate::production_voxel_renderer::settings_runtime;
    use crate::ProductionRunMode::*;

    let mut app = care_dock::tests::layout_app(Vec2::new(600.0, 480.0));
    app.insert_resource(settings_runtime::tests::test_state(std::path::Path::new(".")));
    let w = app.world_mut();
    spawn(w);
    // Reserve typical text widths in the layout harness without a font atlas.
    w.query_filtered::<&mut Node, With<Day>>().single_mut(w).unwrap().min_width = Val::Px(60.0);
    w.query_filtered::<&mut Node, With<PauseLabel>>().single_mut(w).unwrap().min_width = Val::Px(48.0);
    let mut first = None;
    for (paused, mode, key) in [
        (false, OneX, "Space"),
        (true, OneX, "Space"),
        (true, TwoX, "Space"),
        (true, FourX, "Space"),
        (true, MaxSpeed, "Space"),
        (true, MaxSpeed, "P"),
        (false, MaxSpeed, "P"),
    ] {
        let w = app.world_mut();
        if key == "P" {
            let mut settings = w.resource_mut::<settings_runtime::PlayerSettingsState>();
            settings.draft.kbm.clear_key(GameAction::PlayPause, Primary);
            settings.draft.kbm.rebind_key(GameAction::SpeedMax, Primary, BindableKey::Digit8);
        }
        let mut ux = w.resource_mut::<Fvr05ProductionUxStateResource>();
        ux.settings.paused = paused;
        ux.settings.run_mode = Some(mode);
        sync(w);
        // Exercise the long-name alert alongside the controls even with no live frame.
        let mut alert = w.query_filtered::<&mut Node, With<Alert>>().single_mut(w).unwrap();
        alert.display = Display::Flex;
        alert.width = Val::Px(180.0);
        app.update();

        let w = app.world_mut();
        let (caption, parent) = w.query_filtered::<(&Text, &ChildOf), With<PauseLabel>>().single(w).unwrap();
        let action = if paused { "Resume" } else { "Pause" };
        assert_eq!(caption.0, action);
        let button = parent.parent();
        assert_eq!(w.get::<Control>(button), Some(&Control::Pause));
        let (icon, parent, node) =
            w.query_filtered::<(&ImageNode, &ChildOf, &ComputedNode), With<PauseIcon>>().single(w).unwrap();
        let icons = &w.resource::<Icons>().0;
        assert_eq!(parent.parent(), button);
        assert_eq!(node.size(), Vec2::splat(16.));
        assert_ne!(icons["Pause"], icons["Resume"]);
        assert_eq!(icon.image, icons[action]);
        let mut controls = w.query::<(&Control, &AccessibilityNode, &ComputedNode, &UiGlobalTransform, &BorderColor)>();
        let mut tips = w.query::<(&PlaybackTip, &Text)>();
        let targets = PLAYBACK.map(|(control, _, _)| {
            let (_, acc, node, tf, border) = controls.iter(w).find(|(c, ..)| **c == control).unwrap();
            let (_, tip) = tips.iter(w).find(|(tip, _)| tip.0 == control).unwrap();
            assert!(acc.supports_action(AccessibleAction::Click));
            assert_eq!(acc.label(), Some(tip.0.as_str()));
            let active = if control == Control::Pause {
                assert_eq!(tip.0, format!("{action} ({key})"));
                assert_eq!(acc.description(), Some(if paused { "Paused" } else { "Playing" }));
                paused
            } else {
                if control == Control::Speed(MaxSpeed) {
                    let binding = if key == "P" { "8" } else { "]" };
                    let label = if paused { "Max on resume" } else { "Set Max" };
                    assert_eq!(tip.0, format!("{label} ({binding})"));
                }
                control == Control::Speed(mode)
            };
            assert_eq!(acc.toggled(), Some(if active { accesskit::Toggled::True } else { accesskit::Toggled::False }));
            assert_eq!(*border, BorderColor::all(if active { skin::AMBER } else { Color::NONE }));
            (tf.affine().transform_point2(Vec2::ZERO), node.size())
        });
        assert_eq!(*first.get_or_insert(targets), targets);
        let (_, _, alert, tf, _) = controls.iter(w).find(|(c, ..)| **c == Control::Urgent).unwrap();
        let center = tf.affine().transform_point2(Vec2::ZERO);
        assert!(alert.size().x >= 96.0 && center.x + alert.size().x * 0.5 <= 588.0);
        assert!(center.y + alert.size().y * 0.5 < 68.0);
    }
}

fn hungry_frame() -> LiveBrainPresentationFrameResource {
    let mut scene = with_needs(|id, bio| {
        bio.homeostasis.drives.hunger = if id == OrganismId(1) { 0.92 } else { 0.84 };
    });
    scene.rename_agent(scene.entity_id("agent").unwrap(), "Long name for a wee Hearthling").unwrap();
    LiveBrainPresentationFrameResource::from_authoritative_world(&scene).unwrap()
}

#[test]
fn urgent_tip_tracks_bindings_pause_and_hints_without_repeating_a_long_name() {
    use crate::player_settings::{
        BindingSlotIndex::{Primary, Secondary},
        GameAction::*,
    };
    use settings_runtime::PlayerSettingsState;
    let mut app = care_dock::tests::layout_app(Vec2::new(360., 640.));
    app.add_systems(PostUpdate, parchment::sync_tooltips);
    app.insert_resource(settings_runtime::tests::test_state(std::path::Path::new(".")));
    app.insert_resource(creature_grounding::SelectedTerrain(alife_world::island_v2_terrain()));
    app.insert_resource(hungry_frame());
    let w = app.world_mut();
    spawn(w);
    let pill = w.query_filtered::<Entity, With<Alert>>().single(w).unwrap();
    let tip = w.query_filtered::<Entity, With<AlertTip>>().single(w).unwrap();
    let panel = w.get::<ChildOf>(tip).unwrap().parent();
    w.entity_mut(pill).insert(UiPointer::Hovered);
    w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = true;
    let mut settings = w.resource_mut::<PlayerSettingsState>();
    settings.draft.kbm.clear_key(PlaceFood, Primary);
    settings.draft.kbm.rebind_key(PlaceFood, Secondary, BindableKey::KeyQ);
    settings.draft.kbm.clear_key(PlayPause, Primary);
    settings.draft.kbm.rebind_key(UrgentCreature, Primary, BindableKey::KeyT);
    sync(w);
    let text = &w.get::<Text>(tip).unwrap().0;
    assert!(text.contains("Urgent Hunger. Select (T)") && text.contains("apple (Q)") && text.contains("Resume (P)"));
    assert!(!text.contains("Hearthling"));
    let acc = w.get::<AccessibilityNode>(pill).unwrap();
    assert!(acc.supports_action(AccessibleAction::Click));
    assert!(acc.label().unwrap().starts_with("Long name for a wee Hearthling. Urgent Hunger"));
    assert!(acc.description().unwrap().contains("apple (Q)"));
    // Reserve the text footprint in the atlas-free layout harness.
    w.query_filtered::<&mut Node, With<AlertName>>().single_mut(w).unwrap().width = px(300);
    w.get_mut::<Node>(tip).unwrap().min_height = px(96);
    for show_strip in [true, false] {
        let w = app.world_mut();
        w.resource_mut::<PlayerSettingsState>().draft.interface.show_status_bar = show_strip;
        sync(w);
        app.update();
        let w = app.world();
        assert_eq!(w.get::<Visibility>(panel), Some(&Visibility::Inherited));
        let x = w.get::<UiGlobalTransform>(panel).unwrap().affine().transform_point2(Vec2::ZERO).x;
        let width = w.get::<ComputedNode>(panel).unwrap().size().x;
        assert!(width > 200. && x >= width * 0.5 && x + width * 0.5 <= 360.);
        assert!(w.get::<ComputedNode>(pill).unwrap().size().x <= 96.);
    }
    let w = app.world_mut();
    let mut settings = w.resource_mut::<PlayerSettingsState>();
    for action in [UrgentCreature, PlaceFood, PlayPause] {
        settings.draft.kbm.clear_key(action, Primary);
        settings.draft.kbm.clear_key(action, Secondary);
    }
    sync(w);
    let text = &w.get::<Text>(tip).unwrap().0;
    assert!(text.contains("Select") && text.contains("apple") && text.contains("Resume"));
    assert!(!text.contains('(') && !text.contains("Unbound"));
    w.resource_mut::<PlayerSettingsState>().draft.gameplay.contextual_hints = false;
    sync(w);
    app.update();
    let w = app.world_mut();
    assert_eq!(w.get::<Visibility>(panel), Some(&Visibility::Hidden));
    assert!(w.get::<Text>(tip).unwrap().0.is_empty());
    let acc = w.get::<AccessibilityNode>(pill).unwrap();
    assert!(acc.label().unwrap().contains("Urgent Hunger") && acc.description().is_none());
    w.remove_resource::<LiveBrainPresentationFrameResource>();
    sync(w);
    assert!(w.get::<AccessibilityNode>(pill).unwrap().is_hidden());
    assert!(w.resource::<HudInput>().urgent.is_none());
}

#[test]
fn urgent_health_separates_pain_from_low_health_and_respects_sleep() {
    let mut app = care_dock::tests::layout_app(Vec2::new(640., 360.));
    let w = app.world_mut();
    spawn(w);
    let tip = w.query_filtered::<Entity, With<AlertTip>>().single(w).unwrap();
    for (pain, health, asleep, reason) in [
        (0.93, 1., false, "High pain"),
        (0., 0.16, false, "Low health"),
        (0.93, 0.16, true, "Low health and high pain"),
    ] {
        let scene = with_needs(|id, bio| {
            if id == OrganismId(1) {
                bio.homeostasis.drives.pain = pain;
                bio.body.set_health(health).unwrap();
                bio.body.sleeping = asleep;
            }
        });
        w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&scene).unwrap());
        sync(w);
        let text = &w.get::<Text>(tip).unwrap().0;
        assert!(text.starts_with(&format!("Urgent Health · {reason}. Select")));
        assert_eq!(text.contains("Asleep"), asleep);
        assert_eq!(text.contains("lead"), !asleep);
        assert!(text.contains("hazards"));
    }
}

#[test]
fn urgent_navigation_rejects_a_replaced_winner_or_mismatched_root_and_keeps_the_press() {
    let mut app = care_dock::tests::layout_app(Vec2::new(640., 360.));
    let w = app.world_mut();
    w.init_resource::<ButtonInput<MouseButton>>();
    w.init_resource::<Messages<ActionRequest>>();
    w.insert_resource(hungry_frame());
    spawn(w);
    let id = w
        .resource::<LiveBrainPresentationFrameResource>()
        .current
        .organisms()
        .find(|r| r.organism_id == OrganismId(1))
        .unwrap()
        .world_entity_id;
    let button = w.query_filtered::<Entity, With<Alert>>().single(w).unwrap();
    let root = w
        .spawn((
            ProductionCreatureAssemblyRoot { stable_id: id, organism_id: OrganismId(1), display_only: true },
            Fvr03ProductionVoxelCreatureMarker { stable_id: id, tile: VoxelTileCoord::new(1, 2) },
        ))
        .id();
    sync(w);
    assert_eq!(w.resource::<HudInput>().urgent, Some(id));
    w.entity_mut(button).insert(InheritedVisibility::VISIBLE);
    let click = |w: &mut World| {
        w.write_message(ActionRequest(accesskit::ActionRequest {
            action: AccessibleAction::Click,
            target_tree: accesskit::TreeId::ROOT,
            target_node: accesskit::NodeId(button.to_bits()),
            data: None,
        }));
        collect_input(w);
        assert!(w.resource::<HudInput>().pointer);
        w.resource::<HudInput>().action
    };
    assert_eq!(click(w), Some(Control::Urgent));
    w.get_mut::<ProductionCreatureAssemblyRoot>(root).unwrap().organism_id = OrganismId(2);
    assert_eq!(click(w), None);
    assert!(w.resource::<HudInput>().urgent.is_none());
    sync(w);
    assert!(w.resource::<HudInput>().urgent.is_none());
    w.get_mut::<ProductionCreatureAssemblyRoot>(root).unwrap().organism_id = OrganismId(1);
    sync(w);
    assert_eq!(w.resource::<HudInput>().urgent, Some(id));
    let changed = with_needs(|id, bio| {
        bio.homeostasis.drives.hunger = if id == OrganismId(1) { 0.92 } else { 0.99 };
    });
    let other = changed.entity_id("other").unwrap();
    w.spawn((
        ProductionCreatureAssemblyRoot { stable_id: other, organism_id: OrganismId(2), display_only: true },
        Fvr03ProductionVoxelCreatureMarker { stable_id: other, tile: VoxelTileCoord::new(2, 1) },
    ));
    w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&changed).unwrap());
    w.entity_mut(button).insert(UiPointer::Pressed);
    w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
    collect_input(w);
    let input = w.resource::<HudInput>();
    assert!(input.pointer && input.held && input.urgent.is_none() && input.action.is_none());
    sync(w);
    assert_eq!(w.resource::<HudInput>().urgent, changed.entity_id("other"));
    collect_input(w);
    assert!(w.resource::<HudInput>().action.is_none());
}

#[test]
fn warmth_advice_only_names_a_finished_hearth_and_never_leads_a_sleeper() {
    let config = alife_world::CanonicalNewGameConfig::phase3(2026120804, 1).unwrap();
    let foundation = alife_core::FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
    let mut scene = alife_world::create_canonical_new_game(&config, &foundation).unwrap().world;
    scene.enable_island_v2_for_new_game().unwrap();
    let mut row = scene.presentation_snapshot().organisms.remove(0);
    row.island_vitals.as_mut().unwrap().warmth = 0.02;
    row.biochemistry.homeostasis.drives.hunger = 0.;
    row.biochemistry.homeostasis.drives.pain = 0.;
    row.body.health = 1.;
    let (need, _) = urgent_need(&row).unwrap();
    assert_eq!(need, Quantity::Warmth);
    let mut village = alife_world::Village::default();
    let advice = |village: &alife_world::Village, asleep| {
        AlertKey {
            id: row.world_entity_id,
            organism: row.organism_id,
            tracking: row.object.tracking_key,
            name: row.object.label.clone(),
            need,
            reason: "",
            asleep,
            pavilion: built_pavilion(village),
            basket: true,
            dock_hidden: false,
            paused: false,
            hints: true,
        }
        .guidance("E", "Space")
    };
    assert!(advice(&village, false).contains("dry shelter"));
    village
        .pieces
        .insert(8, alife_world::Piece { kind: "hearth_pavilion".into(), x: 20., z: 16., yaw: 0., scale: 1., born: 0 });
    village.forming.insert(8, 0.7);
    assert!(!advice(&village, false).contains("hearth"));
    village.forming.clear();
    assert!(advice(&village, false).contains("pavilion hearth"));
    assert!(advice(&village, true).contains("Wait until awake"));
    village.pieces.clear();
    assert!(!advice(&village, false).contains("hearth"));
}
