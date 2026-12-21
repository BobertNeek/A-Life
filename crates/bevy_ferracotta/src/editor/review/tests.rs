use super::*;
use ferracotta_core::{bake_body_mesh, mesher::MeshConfig, SourceMesh};

pub(crate) fn draft(mode: ImportMode) -> ImportDraft {
    let surface = bake_body_mesh(&CreatureBlueprint::preset_blank(), MeshConfig::INTERACTIVE);
    let mesh = SourceMesh {
        vertices: surface.positions,
        colors: vec![],
        contacts: vec![],
        rest: vec![],
        triangles: surface.indices.as_chunks::<3>().0.to_vec(),
    };
    ImportDraft::from_mesh("Study", mesh, mode).unwrap()
}

#[test]
fn pick_paint_undo_erase_and_reopen_a_reassigned_region() {
    let draft = draft(ImportMode::Creature);
    let mut plan = draft.plan().clone();
    // Start with only the body, as on a model with no useful guesses.
    while plan.groups.len() > 1 {
        plan.remove(1);
    }
    let mut s = Session::new(draft, plan.clone());
    s.view.project(Vec2::new(384., 300.), &StudioTheme::default());
    let center = Vec2::splat(0.5);
    assert!(s.view.pick(center).is_some());
    s.act(Action::New);
    s.entry.as_mut().unwrap().buffer = "Breastplate".into();
    s.act(Action::Category(PartCategory::Shells));
    s.act(Action::Kind("Plate"));
    s.stroke(center, 83., true);
    s.stroke(Vec2::new(0.54, 0.51), 83., false);
    let painted = s.plan.clone();
    let count = painted.assignments.iter().filter(|&&a| a == 1).count();
    assert!(count > 8);
    s.act(Action::Undo);
    assert_eq!(s.plan.assignments, plan.assignments);
    s.act(Action::Redo);
    assert_eq!(s.plan, painted);
    s.act(Action::Pick(0));
    s.act(Action::Brush(Brush::Pick));
    s.stroke(center, 5., true);
    assert_eq!(s.current, 1);
    s.act(Action::Brush(Brush::Erase));
    s.stroke(center, 36., true);
    assert_ne!(s.plan, painted);
    s.act(Action::Undo);
    assert_eq!(s.plan, painted);
    s.act(Action::Through);
    s.act(Action::Brush(Brush::Assign));
    s.stroke(center, 83., true);
    assert!(s.plan.assignments.iter().filter(|&&id| id == 1).count() > count);
    s.act(Action::Undo);
    let blender::Imported::Creature(bp) = s.draft.resolve(&s.plan).unwrap() else { unreachable!() };
    assert_eq!(bp.attachments.len(), 1);
    let tag = bp.attachments[0].design.tag.as_ref().unwrap();
    assert_eq!(tag.label, "Breastplate");
    assert_eq!(tag.kind, "Plate");
    assert_eq!(tag.category, PartCategory::Shells);
    assert_eq!(bp.design.source.as_ref().unwrap().triangles.len(), plan.assignments.len());
    let saved = decode_card(&encode_card(&bp).unwrap()).unwrap();
    assert_eq!(saved, *bp);
    s.act(Action::Remove);
    assert_eq!(s.plan, plan);
    s.act(Action::Undo);
    assert_eq!(s.plan, painted);
}

#[test]
fn edits_cannot_consume_a_different_source_or_an_unpainted_group() {
    let mut review = ImportReview::default();
    let draft = draft(ImportMode::Creature);
    let mut plan = draft.plan().clone();
    plan.source_digest.clear();
    assert!(draft.resolve(&plan).is_err());
    plan = draft.plan().clone();
    plan.assignments[0] = 255;
    assert!(draft.resolve(&plan).is_err());
    review.open(draft, None).unwrap();
    let s = review.current.as_mut().unwrap();
    s.act(Action::New);
    s.act(Action::Commit);
    assert!(s.error.is_some());
    assert!(review.take_request().is_none());
}

#[test]
fn actual_part_window_preserves_the_subject_until_accepted_and_honors_cancel() {
    use bevy::ecs::system::RunSystemOnce;
    let (mut app, win, actor, _) = super::super::tests::pointer_fixture();
    let w = app.world_mut();
    w.init_resource::<Assets<Image>>();
    w.init_resource::<Messages<KeyboardInput>>();
    w.init_resource::<Messages<MouseWheel>>();
    let old = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    w.resource_mut::<ImportReview>().open(draft(ImportMode::Part), None).unwrap();
    w.run_system_once(update).unwrap();
    let click = |w: &mut World, action| {
        let at = w.resource::<ImportReview>().last.iter().find(|e| e.action == Some(action)).unwrap().rect.center();
        for down in [true, false] {
            super::super::tests::pointer(w, win, at, down);
            w.run_system_once(update).unwrap();
        }
    };
    click(w, Action::Toggle(Menu::Category));
    click(w, Action::Category(PartCategory::Ears));
    click(w, Action::Toggle(Menu::Types));
    click(w, Action::Kind("Long"));
    let review = w.resource::<ImportReview>();
    let tag = &review.current.as_ref().unwrap().plan.groups[0];
    assert_eq!(tag.category, PartCategory::Ears);
    assert_eq!(tag.kind, "Long");
    assert!(tag.paired);
    click(w, Action::Pair);
    assert!(!w.resource::<ImportReview>().current.as_ref().unwrap().plan.groups[0].paired);
    click(w, Action::Abort);
    assert!(!w.resource::<ImportReview>().active());
    assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint, old);
    assert!(w.resource::<StudioHistory>().undo_stack.is_empty());
    assert!(!w.resource::<StudioState>().save_path.with_file_name("Parts").exists());
}

#[test]
fn confirming_a_part_and_a_creature_routes_them_to_the_right_shelves() {
    use bevy::{ecs::system::RunSystemOnce, window::FileDragAndDrop};
    let (mut app, _, actor, _) = super::super::tests::pointer_fixture();
    let w = app.world_mut();
    w.init_resource::<Assets<Image>>();
    w.init_resource::<Messages<FileDragAndDrop>>();
    let old = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    let root = w.resource::<StudioState>().save_path.parent().unwrap().to_owned();
    for mode in [ImportMode::Part, ImportMode::Creature] {
        let mut review = w.resource_mut::<ImportReview>();
        review.open(draft(mode), None).unwrap();
        let s = review.current.as_mut().unwrap();
        if mode == ImportMode::Part {
            s.act(Action::Category(PartCategory::Ears));
            s.act(Action::Kind("Long"));
            s.plan.groups[0].label = "Kite".into();
        }
        s.act(Action::Commit);
        let start = std::time::Instant::now();
        while w.resource::<ImportReview>().active() {
            w.run_system_once(files::update).unwrap();
            if let Some(s) = w.resource::<ImportReview>().current.as_ref() {
                assert!(s.error.is_none(), "{:?}", s.error);
            }
            assert!(start.elapsed().as_secs() < 20);
            std::thread::yield_now();
        }
        let state = w.resource::<StudioState>();
        let loaded = &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint;
        if mode == ImportMode::Part {
            let key = state.placing_part_id.as_ref().unwrap();
            let saved = PartLibrary::new(&root).open(key).unwrap();
            let tag = saved.part.design.tag.unwrap();
            assert_eq!((tag.label.as_str(), tag.category, tag.kind.as_str()), ("Kite", PartCategory::Ears, "Long"));
            assert!(state.tools.shelf.item(key).is_some());
            assert_eq!(*loaded, old);
            assert!(w.resource::<StudioHistory>().undo_stack.is_empty());
        } else {
            assert_ne!(*loaded, old);
            assert!(loaded.design.source.is_some());
            assert!(state.placing_part_id.is_none());
            assert_eq!(w.resource::<StudioHistory>().undo_stack.len(), 1);
            let dir = root.join("Sculptiary");
            let card = std::fs::read_dir(&dir).unwrap().next().unwrap().unwrap().path();
            let bp = files::read(&card).unwrap();
            assert_eq!(loaded.design, bp.design);
            std::fs::remove_file(card).unwrap();
            std::fs::remove_dir(dir).unwrap();
        }
    }
}

#[test]
fn quick_drag_assigns_faces_at_both_ends_and_undo_restores_the_whole_region() {
    use bevy::ecs::system::RunSystemOnce;
    let (mut app, win, _, _) = super::super::tests::pointer_fixture();
    let w = app.world_mut();
    w.init_resource::<Assets<Image>>();
    w.init_resource::<Messages<KeyboardInput>>();
    w.init_resource::<Messages<MouseWheel>>();
    let draft = draft(ImportMode::Creature);
    let mut plan = draft.plan().clone();
    while plan.groups.len() > 1 {
        plan.remove(1);
    }
    let mut review = w.resource_mut::<ImportReview>();
    review.open(draft, Some(plan.clone())).unwrap();
    let s = review.current.as_mut().unwrap();
    s.act(Action::New);
    s.act(Action::Brush(Brush::Assign));
    w.run_system_once(update).unwrap();
    let view = &w.resource::<ImportReview>().current.as_ref().unwrap().view;
    let viewport = Layout::new(w.get::<Window>(win).unwrap().size()).viewport;
    let endpoints = [Vec2::new(0.42, 0.5), Vec2::new(0.58, 0.5)];
    let faces = endpoints.map(|p| view.pick(p).expect("sample on the body"));
    assert_ne!(faces[0], faces[1]);
    for (uv, down) in endpoints.into_iter().zip([true, false]) {
        super::super::tests::pointer(w, win, viewport.min + uv * viewport.size(), down);
        w.run_system_once(update).unwrap();
    }
    let mut review = w.resource_mut::<ImportReview>();
    let s = review.current.as_mut().unwrap();
    for index in faces {
        assert_eq!(s.plan.assignments[index], 1);
    }
    assert!(s.last_paint.is_none());
    s.act(Action::Undo);
    assert_eq!(s.plan.assignments, plan.assignments);
}

#[test]
fn both_import_modes_offer_every_category_and_type_inside_the_view() {
    let theme = StudioTheme::default();
    for mode in [ImportMode::Part, ImportMode::Creature] {
        let source = draft(mode);
        let plan = source.plan().clone();
        let mut s = Session::new(source, plan);
        for size in [Vec2::new(480., 320.), Vec2::new(960., 600.), Vec2::new(1280., 760.)] {
            let layout = Layout::new(size);
            let verify = |s: &Session, options: Vec<Action>| {
                let controls = panel::build(&layout, &theme, s, default(), None, None);
                for action in options {
                    let rect = controls.iter().find(|c| c.action == Some(action)).expect("menu option").rect;
                    let hit = controls.iter().rfind(|c| c.action.is_some() && c.rect.contains(rect.center())).unwrap();
                    assert!(hit.action == Some(action));
                    assert!(rect.min.y >= layout.viewport.min.y && rect.max.cmple(size).all());
                }
            };
            s.menu = Some(Menu::Category);
            verify(&s, PartCategory::ALL.map(Action::Category).to_vec());
            for cat in PartCategory::ALL {
                s.act(Action::Category(cat));
                s.act(Action::Toggle(Menu::Types));
                verify(&s, cat.types().iter().copied().map(Action::Kind).collect());
            }
        }
    }
}

#[test]
fn noop_background_stroke_and_category_leave_history_clean_and_reuse_texture() {
    let source = draft(ImportMode::Creature);
    let plan = source.plan().clone();
    let mut s = Session::new(source, plan);
    let mut images = Assets::<Image>::default();
    let theme = StudioTheme::default();
    let rect = Layout::new(Vec2::new(960., 600.)).viewport;
    s.view.project(rect.size(), &theme);
    let first_handle = s.view.texture(&mut images, &s.plan, s.current, &theme);

    // Same-size dirty update mutates the existing Image in place without reallocating Handle<Image>.
    s.view.dirty = true;
    let second_handle = s.view.texture(&mut images, &s.plan, s.current, &theme);
    assert_eq!(first_handle, second_handle);

    // No-op Category / Kind re-selection does not push undo entries.
    let cur_cat = s.plan.groups[s.current].category;
    let cur_kind = cur_cat.types()[0];
    s.act(Action::Category(cur_cat));
    s.act(Action::Kind(cur_kind));
    assert!(s.undo.is_empty(), "re-selecting active category/kind pushed no-op undo");

    // Background click with Assign leaves undo/redo clean and view non-dirty.
    s.tool = Brush::Assign;
    s.view.dirty = false;
    s.stroke(Vec2::new(0.01, 0.01), 0.01, true);
    assert!(s.undo.is_empty(), "background click pushed empty undo");
    assert!(!s.view.dirty, "no-op background stroke dirtied view");
}

fn send_key(w: &mut World, win: Entity, key_code: KeyCode, logical_key: bevy::input::keyboard::Key, repeat: bool) {
    w.write_message(KeyboardInput {
        window: win,
        key_code,
        state: ButtonState::Pressed,
        logical_key,
        text: None,
        repeat,
    });
    w.run_system_cached(update).unwrap();
}

#[test]
fn enter_dismisses_a_menu_tab_ignores_repeat_and_escape_unwinds_in_order() {
    use bevy::input::keyboard::Key;
    let (mut app, win, _, _) = super::super::tests::pointer_fixture();
    let w = app.world_mut();
    w.init_resource::<Assets<Image>>();
    w.init_resource::<Messages<KeyboardInput>>();
    w.init_resource::<Messages<MouseWheel>>();
    w.resource_mut::<ImportReview>().open(draft(ImportMode::Creature), None).unwrap();
    w.run_system_cached(update).unwrap();
    fn session(w: &mut World) -> &mut Session {
        w.resource_mut::<ImportReview>().into_inner().current.as_mut().unwrap()
    }
    session(w).act(Action::New);
    assert!(session(w).entry.as_ref().unwrap().field == Field::Label);
    send_key(w, win, KeyCode::Tab, Key::Tab, true);
    assert!(session(w).entry.as_ref().unwrap().field == Field::Label, "a held Tab must not cycle fields");
    send_key(w, win, KeyCode::Tab, Key::Tab, false);
    assert!(session(w).entry.as_ref().unwrap().field == Field::Kind);
    // Escape closes the text entry first.
    send_key(w, win, KeyCode::Escape, Key::Escape, false);
    assert!(session(w).entry.is_none());
    // Enter with an open menu only dismisses it.
    session(w).menu = Some(Menu::Category);
    send_key(w, win, KeyCode::Enter, Key::Enter, false);
    assert!(session(w).menu.is_none());
    assert!(!session(w).accept);
    // Escape closes a menu before aborting the review.
    session(w).menu = Some(Menu::Types);
    send_key(w, win, KeyCode::Escape, Key::Escape, false);
    assert!(session(w).menu.is_none());
    assert!(w.resource::<ImportReview>().active());
    send_key(w, win, KeyCode::Escape, Key::Escape, false);
    assert!(!w.resource::<ImportReview>().active());
}

#[test]
fn part_mode_ignores_region_actions_and_undo_is_capped() {
    let source = draft(ImportMode::Part);
    let plan = source.plan().clone();
    let mut s = Session::new(source, plan);
    for action in
        [Action::New, Action::Remove, Action::Through, Action::Brush(Brush::Assign), Action::Pick(3), Action::Scroll(2)]
    {
        s.act(action);
    }
    assert_eq!(s.plan.groups.len(), 1);
    assert!(!s.through);
    assert!(s.tool == Brush::Pick);
    assert_eq!((s.current, s.first), (0, 0));
    assert!(s.undo.is_empty());
    for _ in 0..40 {
        s.act(Action::Pair);
    }
    assert_eq!(s.undo.len(), 32);
    s.act(Action::Undo);
    assert_eq!(s.redo.len(), 1);
    s.act(Action::Pair);
    assert!(s.redo.is_empty());
}

#[test]
fn the_list_opens_without_a_blank_row_on_the_last_group() {
    let source = draft(ImportMode::Creature);
    let mut plan = source.plan().clone();
    while plan.groups.len() > 1 {
        plan.remove(1);
    }
    for n in 1..5 {
        plan.groups.push(PartTag::new(&format!("Part {n}"), PartCategory::Other));
    }
    plan.groups.push(PartTag::new("Ear", PartCategory::Ears));
    let mut s = Session::new(source, plan);
    assert_eq!(s.current, 5);
    assert_eq!(s.first, 1);
    s.act(Action::Scroll(9));
    assert_eq!(s.first, 1);
    s.act(Action::Scroll(-9));
    assert_eq!(s.first, 0);
}

#[test]
fn view_rejects_bad_input_clamps_pan_and_redraws_on_a_theme_change() {
    let source = draft(ImportMode::Creature);
    let plan = source.plan().clone();
    let mut s = Session::new(source, plan);
    let size = Vec2::new(384., 300.);
    let theme = StudioTheme::default();
    s.view.project(size, &theme);
    let center = Vec2::splat(0.5);
    assert!(s.view.pick(center).is_some());
    for uv in [Vec2::new(-0.2, 0.5), Vec2::new(0.5, -0.01), Vec2::NAN, Vec2::new(1., 0.5), Vec2::INFINITY] {
        assert!(s.view.pick(uv).is_none(), "{uv}");
    }
    let before = s.view.camera();
    s.view.zoom(f32::NAN, Vec2::ZERO);
    s.view.zoom(1., Vec2::NAN);
    assert_eq!(s.view.camera(), before);
    for _ in 0..20 {
        s.view.zoom(-3., Vec2::splat(40.));
        s.view.zoom(3., Vec2::splat(-40.));
    }
    let (zoom, pan) = s.view.camera();
    assert!(zoom.is_finite() && pan.abs().max_element() <= 3.);
    s.view.reset();
    s.view.project(size, &theme);
    assert!(s.view.pick(center).is_some());
    s.view.dirty = false;
    s.view.project(size, &theme);
    assert!(!s.view.dirty, "an unchanged view is not redrawn");
    let mut other = theme;
    other.ink = [200, 10, 10];
    s.view.project(size, &other);
    assert!(s.view.dirty, "a theme change redraws the backdrop");
}

#[test]
fn brush_ring_hides_while_typing_a_label() {
    let theme = StudioTheme::default();
    let source = draft(ImportMode::Creature);
    let plan = source.plan().clone();
    let mut s = Session::new(source, plan);
    let layout = Layout::new(Vec2::new(960., 600.));
    let at = layout.viewport.center();
    s.tool = Brush::Assign;
    let ring = Rect::from_center_size(at, Vec2::splat(2. * s.radius * layout.scale));
    let has_ring = |s: &Session| {
        panel::build(&layout, &theme, s, default(), None, Some(at)).iter().any(|c| c.action.is_none() && c.rect == ring)
    };
    assert!(has_ring(&s));
    s.focus(Field::Label);
    assert!(!has_ring(&s));
}
