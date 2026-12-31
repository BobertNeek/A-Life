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
    let dir = crate::editor::tests::Temp::new().unwrap();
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

