use super::*;
use alife_core::{Tick, Vec3f};
use alife_world::HeadlessScenarioBuilder;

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
    let portrait = world.spawn((PortraitCamera(None), Camera::default(), VisibleEntities::default())).id();
    for (subject, expected) in [(Some(first), &[face, first][..]), (Some(second), &[other_face][..]), (None, &[][..])] {
        app.world_mut().entity_mut(portrait).insert((PortraitCamera(subject), Camera::default(), all.clone()));
        app.update();
        assert_eq!(app.world().get::<VisibleEntities>(portrait).unwrap().get(meshes), expected);
        assert_eq!(app.world().get::<VisibleEntities>(main).unwrap().get(meshes), &scene);
    }
    // Inactive portrait cameras skip isolation work cleanly.
    app.world_mut().entity_mut(portrait).insert((
        PortraitCamera(None),
        Camera { is_active: false, ..default() },
        all.clone(),
    ));
    app.update();
    assert_eq!(app.world().get::<VisibleEntities>(portrait).unwrap().get(meshes), &scene);
}

fn authoritative_world() -> HeadlessWorld {
    let mut world = HeadlessScenarioBuilder::new(21)
        .agent("agent", OrganismId(1), Vec3f::ZERO)
        .agent("other", OrganismId(2), Vec3f::new(3.0, 0.0, 0.0))
        .food("food", Vec3f::new(0.0, 0.0, 0.5), 0.8)
        .build()
        .unwrap();
    for (label, id) in [("agent", OrganismId(1)), ("other", OrganismId(2))] {
        crate::tests::register_founder(&mut world, id, label, 21);
    }
    world
}

fn select_creature(w: &mut World, id: Option<WorldEntityId>) {
    w.resource_mut::<VoxelSelection>().selected =
        id.map(|id| crate::tests::obj_ref(StableVoxelRefKind::Creature, Some(id), 0, 0));
}

#[test]
fn need_meters_urgent_alert_pregnancy_and_debug_lines_preserve_truth() {
    let mut row = authoritative_world().presentation_snapshot().organisms.remove(0);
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

#[test]
fn sleep_badge_and_description_follow_the_selected_body_on_each_sync() {
    let mut app = care_dock::tests::layout_app(Vec2::new(640., 360.));
    let mut live = authoritative_world();
    let (first, other) = (live.entity_id("agent").unwrap(), live.entity_id("other").unwrap());
    let long_name = "Long name for a wee Hearthling";
    live.rename_agent(first, long_name).unwrap();
    let w = app.world_mut();
    spawn(w);
    let card = w.query_filtered::<Entity, With<Card>>().single(w).unwrap();
    let badge = w.query_filtered::<Entity, With<SleepBadge>>().single(w).unwrap();
    let check = |w: &mut World, id: Option<WorldEntityId>, asleep: bool| {
        select_creature(w, id);
        sync(w);
        assert_eq!(w.get::<Visibility>(badge), Some(&if asleep { Visibility::Inherited } else { Visibility::Hidden }));
        let desc = w.get::<AccessibilityNode>(card).unwrap();
        assert_eq!(desc.is_hidden(), id.is_none());
        assert_eq!(desc.description(), id.map(|_| if asleep { "Baby. Day 1. Asleep." } else { "Baby. Day 1." }));
        if id == Some(first) {
            assert_eq!(w.query_filtered::<&Text, With<NameText>>().single(w).unwrap().0, long_name);
        }
    };

    w.insert_resource(PresentationFrames::from_authoritative_world(&live).unwrap());
    check(w, Some(first), false);
    let events =
        BTreeMap::from([(1, alife_core::BodyEventDelta { sleep_recovery: 1.0, ..alife_core::BodyEventDelta::zero() })]);
    live.try_advance_tick_with_body_events(&events).unwrap();
    w.insert_resource(PresentationFrames::from_authoritative_world(&live).unwrap());
    for (id, asleep) in [
        (Some(first), true),
        (Some(first), true),
        (Some(other), false),
        (Some(first), true),
        (None, false),
        (Some(first), true),
    ] {
        check(w, id, asleep);
    }
    live.try_advance_tick().unwrap();
    w.insert_resource(PresentationFrames::from_authoritative_world(&live).unwrap());
    check(w, Some(first), false);
}

#[test]
fn gameplay_hud_layout_footprint_and_bio_lens_drawer_work() {
    let size = Vec2::new(1920.0, 1080.0);
    let mut app = care_dock::tests::layout_app(size);
    let world = authoritative_world();
    let id = world.entity_id("agent").unwrap();
    app.insert_resource(PresentationFrames::from_authoritative_world(&world).unwrap());
    spawn(app.world_mut());
    sync(app.world_mut());
    app.update();
    let w = app.world_mut();
    let (card, strip, drawer) = (
        w.query_filtered::<Entity, With<Card>>().single(w).unwrap(),
        w.query_filtered::<Entity, With<Strip>>().single(w).unwrap(),
        w.query_filtered::<Entity, With<BioLensDrawer>>().single(w).unwrap(),
    );
    assert_eq!(w.get::<Visibility>(card), Some(&Visibility::Hidden));
    assert_eq!(w.get::<Visibility>(drawer), Some(&Visibility::Hidden));

    select_creature(w, Some(id));
    w.resource_mut::<HudInput>().bio_lens_open = true;
    sync(w);
    app.update();
    let w = app.world_mut();
    let (card_size, strip_size) =
        (w.get::<ComputedNode>(card).unwrap().size(), w.get::<ComputedNode>(strip).unwrap().size());
    assert!(
        card_size.element_product() + strip_size.element_product() + care_dock::dock_size(size).element_product()
            < 0.12 * size.element_product()
    );
    assert_eq!(w.get::<Visibility>(drawer), Some(&Visibility::Inherited));
    assert_eq!(w.query::<&BioLensFill>().iter(w).count(), 15);
}

#[test]
fn strip_corner_buttons_and_shortcut_labels_follow_player_settings() {
    let mut ps = settings_runtime::tests::test_state(std::path::Path::new("."));
    ps.dry_run = true;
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
            assert_eq!((node.display, *vis, acc.is_hidden()), (Display::None, Visibility::Hidden, true));
        }
        if *ctrl == Control::Photos {
            assert!(acc.label().is_some_and(|l| l.contains("P.")));
        }
    }
}
