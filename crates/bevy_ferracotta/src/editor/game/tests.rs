use super::*;
use bevy::ecs::system::RunSystemOnce;
use tools::{Command as C, FileAction};

fn host(t: StudioTemplate) -> App {
    let mut app = crate::editor::tests::test_app();
    app.init_resource::<ButtonInput<KeyCode>>();
    t.install(&mut app).unwrap();
    app
}

pub(in crate::editor) fn start(world: &mut World) -> Entity {
    world.resource_mut::<StudioSession>().open().unwrap();
    begin_session(world)
}

pub(in crate::editor) fn begin_session(world: &mut World) -> Entity {
    world.run_system_once(begin).unwrap();
    let bank = world.resource::<StudioFormBank>();
    let draft = bank.get_form(bank.active_form);
    world.spawn((Owned, StudioCreatureRoot, CreatureBlueprintComponent::new(draft))).id()
}

pub(in crate::editor) fn finish_session(world: &mut World) {
    world.run_system_once(finish).unwrap();
}

#[test]
fn card_io_requires_an_unrestricted_host_opt_in() {
    let mut app = host(StudioTemplate::default());
    assert!(!app.world_mut().run_system_once(file_access).unwrap());
    let menu = &app.world().resource::<StudioSession>().menu;
    for action in [FileAction::Open, FileAction::Card] {
        assert!(!menu.allows(&StudioAction::Tool(C::File(action))));
    }
    let mut limited = StudioTemplate::default();
    limited.rules.palette = Some(vec![[1, 2, 3]]);
    assert!(limited.install_with_cards(&mut crate::editor::tests::test_app()).is_err());
}

#[test]
fn dropped_creature_card_is_an_undoable_draft_and_cancel_discards_pending_reads() {
    use bevy::window::FileDragAndDrop;
    use ferracotta_core::rig::{apply, Change, Primitive};
    let mut app = crate::editor::tests::test_app();
    app.init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<Assets<Image>>()
        .init_resource::<Messages<FileDragAndDrop>>();
    StudioTemplate::default().install_with_cards(&mut app).unwrap();
    let w = app.world_mut();
    let tip = "Update slot 7 with the checkmark or Enter";
    w.resource_mut::<StudioSession>().edit_with_accept_tip(CreatureBlueprint::default(), Some(tip.into())).unwrap();
    let actor = begin_session(w);
    w.entity_mut(actor).insert(CreatureAnimationDriver::default());
    let menu = &w.resource::<StudioSession>().menu;
    for action in [FileAction::Open, FileAction::Card] {
        assert!(menu.allows(&StudioAction::Tool(C::File(action))));
    }
    for action in [C::Gallery, C::File(FileAction::Save), C::File(FileAction::Blend), C::File(FileAction::Stash)] {
        assert!(!menu.allows(&StudioAction::Tool(action)));
    }
    assert!(w.run_system_once(file_access).unwrap());
    let mut family = CreatureBlueprint::preset_blank();
    apply(&mut family, &Change::New { shape: Primitive::Ball }).unwrap();
    family.auto_generate_variants();
    family.variants.as_mut().unwrap().baby.coat.iris_rgb = [7, 22, 43];
    let dir = blender::Temp::new().unwrap();
    let path = dir.0.join("editable.png");
    files::write(&family, &path).unwrap();
    let update = w.register_system(files::update);
    let drop_file = |w: &mut World, path: PathBuf| {
        w.write_message(FileDragAndDrop::DroppedFile { window: actor, path_buf: path });
        w.run_system(update).unwrap();
        w.resource_mut::<Messages<FileDragAndDrop>>().clear();
        assert!(w.resource::<files::Io>().busy());
    };
    let drain = |w: &mut World| {
        let start = std::time::Instant::now();
        while w.resource::<files::Io>().busy() {
            w.run_system(update).unwrap();
            assert!(start.elapsed().as_secs() < 20);
            std::thread::yield_now();
        }
    };
    let edit = |w: &mut World, action| {
        w.run_system_once(
            move |mut ws: Workspace,
                  mut subject: Query<
                (&mut CreatureBlueprintComponent, &mut CreatureAnimationDriver),
                With<StudioCreatureRoot>,
            >| {
                let (mut body, mut driver) = subject.single_mut().unwrap();
                apply_studio_action(&action, &mut ws.state, &mut ws.bank, &mut ws.history, &mut body, &mut driver);
            },
        )
        .unwrap();
    };
    edit(w, StudioAction::SwitchForm(CreatureFormId::Baby));
    let prior = w.resource::<StudioFormBank>().clone();
    drop_file(w, dir.0.join("unrelated.fedit"));
    drain(w);
    assert!(w.resource::<StudioState>().tools.notice.as_ref().unwrap().contains("PNG"));
    assert_eq!(*w.resource::<StudioFormBank>(), prior);
    drop_file(w, path.clone());
    w.get_mut::<CreatureBlueprintComponent>(actor).unwrap().blueprint.name = "Keep my change".into();
    drain(w);
    assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.name, "Keep my change");
    drop_file(w, path.clone());
    drain(w);
    let bank = w.resource::<StudioFormBank>();
    assert_eq!(bank.active_form, CreatureFormId::Baby);
    assert_eq!(bank.pack_for_save(), family);
    assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint, bank.baby);
    assert_eq!(w.resource::<StudioState>().tools.notice, Some(format!("Opened {} • {tip}", bank.baby.name)));
    edit(w, StudioAction::UndoEdit);
    assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.name, "Keep my change");
    assert_eq!(*w.resource::<StudioFormBank>(), prior);
    edit(w, StudioAction::RedoEdit);
    assert_eq!(w.resource::<StudioFormBank>().pack_for_save(), family);
    w.resource_mut::<StudioSession>().accept();
    w.run_system_once(finish).unwrap();
    let Some(StudioOutcome::Accepted(bp)) = w.resource_mut::<StudioSession>().take_result() else {
        panic!("missing edited family")
    };
    assert_eq!(*bp, family);
    let next = start(w);
    assert!(w.resource::<StudioState>().tools.notice.is_none());
    assert!(w.resource::<StudioState>().tools.accept_tip.is_none());
    w.entity_mut(next).insert(CreatureAnimationDriver::default());
    drop_file(w, path.clone());
    w.resource_mut::<StudioSession>().cancel();
    w.run_system_once(finish).unwrap();
    assert!(matches!(w.resource_mut::<StudioSession>().take_result(), Some(StudioOutcome::Cancelled)));
    assert!(!w.resource::<files::Io>().busy());
    let last = start(w);
    assert_ne!(w.get::<CreatureBlueprintComponent>(last).unwrap().blueprint, family);
    assert!(!dir.0.join("Parts").exists() && !dir.0.join("Sculptiary").exists());
    fs::remove_file(path).unwrap();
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
fn transfer_accept_packs_the_edited_baby_without_replacing_the_adult() {
    let mut t = StudioTemplate::default();
    t.rules.initial_form = Some(CreatureFormId::Baby);
    t.rules.transfer_accept = Some(("Continue".into(), "Apply and continue".into()));
    let mut app = host(t);
    let w = app.world_mut();
    let e = start(w);
    let adult = w.resource::<StudioFormBank>().female.coat;
    w.get_mut::<CreatureBlueprintComponent>(e).unwrap().blueprint.coat.primary_rgb = [20, 40, 80];
    w.resource_mut::<StudioState>().tools.finish = Some(tools::Decision::Transfer);
    w.run_system_once(finish).unwrap();
    let Some(StudioOutcome::AcceptedTransfer(bp)) = w.resource_mut::<StudioSession>().take_result() else {
        panic!("expected a transfer")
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
fn host_notice_keeps_unsaved_edits_and_consumes_only_the_current_finish_gesture() {
    let mut app = host(StudioTemplate::default());
    let w = app.world_mut();
    let actor = start(w);
    w.get_mut::<CreatureBlueprintComponent>(actor).unwrap().blueprint.name = "Unsaved".into();
    for decision in [tools::Decision::Accept, tools::Decision::Alternate, tools::Decision::Cancel] {
        w.resource_mut::<StudioState>().tools.finish = Some(decision);
        w.resource_mut::<StudioSession>().keep_open_with_notice("Finish editing first");
        finish_session(w);
        assert_eq!(w.resource_mut::<ui::Hud>().host_notice.take().as_deref(), Some("Finish editing first"));
        finish_session(w);
        assert!(w.resource::<StudioSession>().is_open());
        assert!(w.resource_mut::<StudioSession>().take_result().is_none());
        assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.name, "Unsaved");
    }
    w.resource_mut::<StudioSession>().accept();
    finish_session(w);
    assert!(matches!(w.resource_mut::<StudioSession>().take_result(), Some(StudioOutcome::Accepted(_))));
}

#[test]
fn window_close_returns_a_validated_draft_without_applying_it() {
    let mut app = host(StudioTemplate::unbranded());
    let w = app.world_mut();
    let root = start(w);
    w.get_mut::<CreatureBlueprintComponent>(root).unwrap().blueprint.name = "Clay sketch".into();
    w.resource_mut::<StudioSession>().request_exit_draft();
    finish_session(w);
    let Some(StudioOutcome::ExitDraft(form)) = w.resource_mut::<StudioSession>().take_result() else {
        panic!("no draft")
    };
    assert_eq!(form.name, "Clay sketch");
    form.validate().unwrap();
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
