use super::*;
use ferracotta_core::{bake_body_mesh, mesher::MeshConfig, SourceMesh};

pub(crate) fn draft(mode: ImportMode) -> ImportDraft {
    let surface = bake_body_mesh(&CreatureBlueprint::preset_blank(), MeshConfig::INTERACTIVE);
    let mesh = SourceMesh {
        vertices: surface.positions,
        colors: vec![],
        contacts: vec![],
        rest: vec![],
        triangles: surface.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect(),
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
