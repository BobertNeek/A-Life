use super::*;
use crate::player_settings::{BindableKey, BindingSlotIndex, GameAction, KeyBindingSlot};

fn tip(world: &mut World, action: Action) -> String {
    let (_, text) = world.query::<(&CareTooltip, &Text)>().iter(world).find(|(t, _)| t.0 == action).unwrap();
    text.0.clone()
}

fn button(world: &mut World, action: Action) -> &AccessibilityNode {
    world.query::<(&Action, &AccessibilityNode)>().iter(world).find(|(a, _)| **a == action).unwrap().1
}

#[test]
fn slap_warns_before_input_and_only_reports_the_recorded_outcome() {
    let mut app = tests::layout_app(Vec2::new(1280., 720.));
    let w = app.world_mut();
    assert_eq!(tip(w, Action::Slap), "Slap (can hurt) · No target");
    assert_eq!(button(w, Action::Slap).description(), Some("Select a creature for this button."));
    assert_eq!(button(w, Action::Slap).value(), None);
    assert_eq!(tip(w, Action::Pet), "Pet");
    assert_eq!(tip(w, Action::Praise), "Praise");
    assert_eq!(tip(w, Action::Scold), "Scold · No target");

    let mut cache = w.resource_mut::<DockLabelCache>();
    cache.button_target = Some("Pip".into());
    cache.evidence = None;
    let mut evidence = [Evidence::None; 7];
    apply_feedback(w, [true; 7], evidence, false, None);
    assert_eq!(tip(w, Action::Slap), "Slap Pip (can hurt)");
    assert_eq!(tip(w, Action::Scold), "Scold Pip");
    assert_eq!(button(w, Action::Slap).description(), Some("Button targets Pip."));
    for (event, status) in [
        (Evidence::Queued, "Queued"),
        (Evidence::Received, "Received"),
        (Evidence::Rejected, "Rejected"),
        (Evidence::Unavailable, "Unavailable"),
    ] {
        evidence[Action::Slap.index()] = event;
        apply_feedback(w, [true; 7], evidence, false, None);
        assert_eq!(tip(w, Action::Slap), format!("Slap (can hurt) · {status}"));
        assert_eq!(button(w, Action::Slap).value(), Some(status));
    }
    evidence[Action::Scold.index()] = Evidence::Unnoticed;
    apply_feedback(w, [true; 7], evidence, false, None);
    assert_eq!(tip(w, Action::Scold), "Scold · Not sensed");
    sync(w);
    assert_eq!(tip(w, Action::Slap), "Slap (can hurt) · No target");
    assert_eq!(button(w, Action::Slap).value(), None);
    assert_eq!(button(w, Action::Slap).description(), Some("Select a creature for this button."));
}

#[test]
fn unbinding_slap_removes_only_the_shortcut_and_secondary_restores_it() {
    let mut app = tests::layout_app(Vec2::new(1280., 720.));
    let w = app.world_mut();
    let mut settings = settings_runtime::tests::test_state(std::path::Path::new("."));
    assert!(button(w, Action::Slap).label().unwrap().contains(" B."));
    settings.draft.kbm.clear_key(GameAction::Slap, BindingSlotIndex::Primary);
    w.insert_resource(settings);
    sync(w);
    assert_eq!(button(w, Action::Slap).label(), Some("Slap. Can hurt even a sleeping creature."));
    let badge = |w: &mut World| {
        let (_, text) = w.query::<(&Hotkey, &Text)>().iter(w).find(|(key, _)| key.0 == GameAction::Slap).unwrap();
        text.0.clone()
    };
    assert_eq!(badge(w), "");
    let mut keys = ButtonInput::default();
    keys.press(KeyCode::KeyB);
    let settings = w.get_resource::<settings_runtime::PlayerSettingsState>();
    assert!(!requested_with_settings(Action::Slap, None, &keys, false, settings));
    assert!(requested_with_settings(Action::Slap, Some(Action::Slap), &keys, false, settings));
    w.resource_mut::<settings_runtime::PlayerSettingsState>()
        .draft
        .kbm
        .keybindings
        .insert(GameAction::Slap, KeyBindingSlot { primary: None, secondary: Some(BindableKey::KeyQ) });
    sync(w);
    assert_eq!(badge(w), "Q");
    let label = button(w, Action::Slap).label().unwrap();
    assert!(label.contains(" Q.") && label.contains("under the pointer") && label.contains("follow"));
}

#[test]
fn toy_button_explains_live_availability_without_faking_a_rejection() {
    let mut app = tests::layout_app(Vec2::new(1280., 720.));
    let w = app.world_mut();
    w.resource_mut::<DockLabelCache>().button_target = Some("Pip".into());
    let evidence = [Evidence::None; 7];
    let mut available = [true; 7];
    available[Action::Toy.index()] = false;
    apply_feedback(w, available, evidence, false, None);
    assert_eq!(tip(w, Action::Toy), "No toy available");
    assert_eq!(button(w, Action::Toy).value(), Some("No toy available"));
    let (_, marker) = w.query::<(&Marker, &Visibility)>().iter(w).find(|(m, _)| m.0 == Action::Toy).unwrap();
    assert_eq!(*marker, Visibility::Hidden);

    // Same creature and receipt. An explicit ball overrides the offer pool.
    apply_feedback(w, available, evidence, false, Some(false));
    assert_eq!(tip(w, Action::Toy), "Roll unavailable");
    assert_eq!(button(w, Action::Toy).value(), Some("Roll unavailable"));
    apply_feedback(w, [true; 7], evidence, false, None);
    assert_eq!(tip(w, Action::Toy), "Toy");
    assert_eq!(button(w, Action::Toy).value(), None);
}

#[test]
fn failed_toy_captions_distinguish_placement_capacity_and_an_explicit_nudge() {
    let size = Vec2::new(1280., 720.);
    let mut app = tests::layout_app(size);
    let w = app.world_mut();
    let mut scene = tests::authoritative_world();
    let id = scene.entity_id("agent").unwrap();
    let target = contextual_target(Action::Toy, None, None, Some(id), &scene).unwrap();
    let ball = scene.spawn_toy("loose", Vec3f::new(4., 0., 0.), true).unwrap();
    let selected = StableVoxelObjectRef { kind: StableVoxelRefKind::Resource, stable_id: Some(ball), ..target };
    w.resource_mut::<State>().record(Action::Toy, Evidence::Placed(ball));
    w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = true;
    let mut check = |scene: &alife_world::HeadlessWorld, aim, expected, hint: &str| {
        let result = rejected_care(Action::Toy, aim, scene);
        assert_eq!(result, expected);
        w.resource_mut::<State>().record(Action::Toy, result);
        notice::sync(w, size, false);
        let text = w.query_filtered::<&Text, With<notice::Caption>>().single(w).unwrap();
        assert!(text.0.contains(hint), "{}", text.0);
        assert_eq!(w.resource::<State>().last_gift, Some(ball));
    };
    check(&scene, Some(target), Evidence::ToyNotPlaced, "clear ground");
    let mut ecology = scene.ecology().clone();
    ecology.config.max_world_objects = scene.object_count();
    scene.configure_ecology(ecology).unwrap();
    check(&scene, Some(target), Evidence::NoToyAvailable, "No toy available");
    let aim = contextual_target(Action::Toy, Some(selected), Some(target), Some(id), &scene);
    assert_eq!(aim, Some(selected));
    check(&scene, aim, Evidence::RollRejected, "Couldn’t roll");
    check(&scene, None, Evidence::Rejected, "Select one");
}
