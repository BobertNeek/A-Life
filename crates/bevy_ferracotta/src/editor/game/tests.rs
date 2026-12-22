use super::*;
use bevy::ecs::system::RunSystemOnce;
use tools::{Command as C, FileAction};

fn host(t: StudioTemplate) -> App {
    let mut app = crate::editor::tests::test_app();
    app.init_resource::<ButtonInput<KeyCode>>();
    t.install(&mut app).unwrap();
    app
}

fn start(world: &mut World) -> Entity {
    world.resource_mut::<StudioSession>().open().unwrap();
    world.run_system_once(begin).unwrap();
    let bank = world.resource::<StudioFormBank>();
    let draft = bank.get_form(bank.active_form);
    world.spawn((Owned, StudioCreatureRoot, CreatureBlueprintComponent::new(draft))).id()
}

#[test]
fn template_starts_with_kiln_and_unbranded_removes_its_starter_icons_and_parts() {
    let mut app = host(StudioTemplate::default());
    let w = app.world_mut();
    assert_eq!(*w.resource::<StudioTheme>(), StudioTheme::kiln());
    let s = w.resource::<StudioSession>();
    assert_eq!(s.starter.name, "Kilnivore");
    assert!(s.menu.slots.contains_key("shell-kiln"));
    assert!(!s.is_open());
    assert!(w.query::<&StudioCreatureRoot>().iter(w).next().is_none());

    let app = host(StudioTemplate::unbranded());
    let w = app.world();
    assert_eq!(*w.resource::<StudioTheme>(), StudioTheme::neutral());
    assert_eq!(w.resource::<StudioIcons>().base, Some(IconSet::Neutral));
    let s = w.resource::<StudioSession>();
    assert!(s.starter.attachments.is_empty());
    assert!(!s.menu.slots.is_empty());
    for p in CreatureBlueprint::preset_kilnivore().attachments {
        assert!(!s.menu.slots.contains_key(&p.part_id));
    }
}

#[test]
fn initial_view_applies_on_open_and_rejects_invalid_angles() {
    let mut menu = StudioTemplate::unbranded();
    menu.rules.initial_view_degrees = Some(f32::NAN);
    assert!(menu.rules.validate().is_err());
    menu.rules.initial_view_degrees = Some(450.);
    let mut app = host(menu);
    start(app.world_mut());
    let camera = app.world().resource::<StudioOrbitCamera>();
    assert!((camera.yaw - std::f32::consts::FRAC_PI_2).abs() < 1e-5);
}

#[test]
fn no_relaxed_fallback_on_bad_config_or_missing_parts() {
    let dir = blender::Temp::new().unwrap();
    let config = dir.0.join("studio.json");
    for bad in [
        r#"{"bradning":false}"#,
        r#"{"layer":0}"#,
        r#"{"build":false,"paint":false,"test_drive":false}"#,
        r#"{"builtin_parts":false,"part_ids":[]}"#,
    ] {
        fs::write(&config, bad).unwrap();
        assert!(StudioTemplate::from_directory(&dir.0).is_err());
    }
    fs::write(&config, r#"{"branding":false,"part_ids":["missing"]}"#).unwrap();
    let t = StudioTemplate::from_directory(&dir.0).unwrap();
    assert_eq!(t.theme, StudioTheme::neutral());
    assert!(t.install(&mut App::new()).is_err());
    fs::remove_file(config).unwrap();
}

#[test]
fn secondary_action_returns_the_edited_initial_form_only() {
    let mut t = StudioTemplate::default();
    t.rules.initial_form = Some(CreatureFormId::Baby);
    t.rules.alternate_accept = Some(("Use now".into(), "Apply immediately".into()));
    let mut app = host(t);
    let w = app.world_mut();
    let e = start(w);
    let bank = w.resource::<StudioFormBank>();
    assert_eq!(bank.active_form, CreatureFormId::Baby);
    let adult = bank.female.coat;
    w.get_mut::<CreatureBlueprintComponent>(e).unwrap().blueprint.coat.primary_rgb = [20, 40, 80];
    w.resource_mut::<StudioState>().tools.finish = Some(tools::Decision::Alternate);
    w.run_system_once(finish).unwrap();
    let Some(StudioOutcome::AcceptedAlternate(bp)) = w.resource_mut::<StudioSession>().take_result() else {
        panic!("expected alternate acceptance")
    };
    assert_eq!(bp.coat, adult);
    assert_eq!(bp.variants.unwrap().baby.coat.primary_rgb, [20, 40, 80]);
}

#[test]
fn host_catalog_and_recipe_are_the_only_new_choices() {
    let registry = CreaturePartRegistry::starter();
    let recipe = PartBlueprint::from_descriptor(registry.catalog.get("mouth-beak").unwrap()).unwrap();
    let id = format!("@{}", recipe.key());
    let rules = StudioRules { part_ids: Some(vec!["eye-round".to_string()]), ..default() };
    let menu = Menu::new(rules.clone(), vec![recipe.clone()], Some(&registry)).unwrap();
    assert_eq!(menu.slots.len(), 2);
    assert!(menu.allows(&StudioAction::SelectPart(id.clone())));
    assert!(menu.allows(&StudioAction::SelectPart("eye-round".into())));
    assert!(!menu.allows(&StudioAction::SelectPart("mouth-beak".into())));
    assert!(!menu.allows(&StudioAction::CycleEndEffector));
    let shelf = library::Shelf { game: Some(Arc::new(menu)), ..default() };
    assert_eq!(shelf.item(&id), Some(&recipe));
    assert_eq!(shelf.descriptor(&registry, &id).unwrap().id, "mouth-beak");
    assert!(shelf.descriptor(&registry, "mouth-beak").is_none());
    assert!(Menu::new(rules, vec![recipe.clone(), recipe], Some(&registry)).is_err());
}

#[test]
fn paint_only_ignores_external_files_catalog_gallery_forms_and_build_shortcuts() {
    let mut t = StudioTemplate::unbranded();
    t.rules.build = false;
    t.rules.test_drive = false;
    t.rules.lighting = false;
    t.rules.forms = false;
    let mut app = host(t);
    let w = app.world_mut();
    let e = start(w);
    assert_eq!(w.resource::<StudioState>().active_tab, StudioTab::Paint);
    let original = w.get::<CreatureBlueprintComponent>(e).unwrap().blueprint.clone();
    assert!(!w.run_system_once(standalone).unwrap());
    let s = w.resource::<StudioSession>();
    for cmd in [C::Light, C::Gallery, C::Breed, C::File(FileAction::Save), C::File(FileAction::AsCreature)] {
        assert!(!s.menu.allows(&StudioAction::Tool(cmd)));
    }
    assert!(s.menu.allows(&StudioAction::PickSwatch([3, 4, 5])));
    assert!(!s.menu.allows(&StudioAction::SwitchForm(CreatureFormId::Baby)));
    assert!(!s.menu.allows(&StudioAction::MutateSlight));
    for k in [
        KeyCode::Digit1,
        KeyCode::Digit3,
        KeyCode::KeyB,
        KeyCode::KeyG,
        KeyCode::Delete,
        KeyCode::KeyS,
        KeyCode::KeyO,
        KeyCode::KeyI,
    ] {
        let mut keys = ButtonInput::default();
        if matches!(k, KeyCode::KeyS | KeyCode::KeyO | KeyCode::KeyI) {
            keys.press(KeyCode::ControlLeft);
        }
        keys.press(k);
        w.insert_resource(keys);
        w.run_system_once(handle_keyboard_shortcuts).unwrap();
        let state = w.resource::<StudioState>();
        assert_eq!(state.active_tab, StudioTab::Paint);
        assert!(!state.tools.gallery);
        assert!(state.tools.pending.is_none());
        assert_eq!(w.get::<CreatureBlueprintComponent>(e).unwrap().blueprint, original);
    }
}

#[test]
fn accept_cancel_and_reopen_are_isolated_from_host_assets_and_each_other() {
    let mut t = StudioTemplate::unbranded();
    t.rules.forms = false;
    t.starter = Some(CreatureBlueprint::preset_biped());
    let mut app = host(t);
    let w = app.world_mut();
    let player = w.spawn(CreatureBlueprintComponent::default()).id();
    let e = start(w);
    let child = w.spawn(ChildOf(e)).id();
    w.run_system_once(isolate).unwrap();
    assert_eq!(w.get::<RenderLayers>(child), Some(&RenderLayers::layer(31)));
    assert!(w.get::<RenderLayers>(player).is_none());
    assert!(w.resource_mut::<StudioSession>().open().is_err());
    w.get_mut::<CreatureBlueprintComponent>(e).unwrap().blueprint.name = "New skin".into();
    w.resource_mut::<StudioSession>().accept();
    w.run_system_once(finish).unwrap();
    assert!(w.get_entity(e).is_err() && w.get_entity(child).is_err());
    let mut s = w.resource_mut::<StudioSession>();
    assert!(!s.is_open());
    assert!(s.open().is_err());
    let Some(StudioOutcome::Accepted(doc)) = s.take_result() else { panic!("no result") };
    assert_eq!(doc.name, "New skin");
    assert!(doc.variants.is_none());
    let draft = start(w);
    assert_ne!(w.get::<CreatureBlueprintComponent>(draft).unwrap().blueprint.name, "New skin");
    w.resource_mut::<StudioSession>().cancel();
    w.run_system_once(finish).unwrap();
    assert!(matches!(w.resource_mut::<StudioSession>().take_result(), Some(StudioOutcome::Cancelled)));
    assert!(w.resource::<StudioHistory>().undo_stack.is_empty());
    assert_eq!(w.get::<CreatureBlueprintComponent>(player).unwrap().blueprint.name, "Kilnivore");
}

#[test]
fn limited_palette_accepts_exact_swatches_without_color_or_material_shortcuts() {
    let color = [7, 151, 49];
    let mut t = StudioTemplate::unbranded();
    t.rules.palette = Some(vec![color]);
    let mut app = host(t);
    let w = app.world_mut();
    let e = start(w);
    let mut bp = w.get::<CreatureBlueprintComponent>(e).unwrap().clone();
    let mut state = w.remove_resource::<StudioState>().unwrap();
    let mut bank = w.remove_resource::<StudioFormBank>().unwrap();
    let mut history = StudioHistory::default();
    let mut driver = CreatureAnimationDriver::default();
    let mut apply = |action| {
        apply_studio_action(&action, &mut state, &mut bank, &mut history, &mut bp, &mut driver);
        bp.blueprint.coat
    };
    apply(StudioAction::SwitchTab(StudioTab::Paint));
    apply(StudioAction::SelectPaintChannel(PaintChannel::Iris));
    let applied = apply(StudioAction::PickSwatch(color));
    assert_eq!(applied.iris_rgb, color);
    for action in [
        StudioAction::PickSwatch([7, 151, 50]),
        StudioAction::Tool(C::SetColor([0, 0, 0])),
        StudioAction::Tool(C::CustomColor),
        StudioAction::Tool(C::Brush(Some(BrushKind::Color))),
        StudioAction::ApplyTheme(0),
        StudioAction::ToggleWhiteBelly,
    ] {
        assert_eq!(apply(action), applied);
    }
    assert!(!state.tools.picker && state.tools.brush.is_none());
    assert_eq!(history.undo_stack.len(), 1);
}
