use super::*;
use crate::editor::tests::{pointer, pointer_fixture, wheel};
use bevy::input::mouse::MouseScrollUnit;

fn blueprint(world: &World, actor: Entity) -> &CreatureBlueprint {
    &world.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint
}

fn joint_pixel(world: &mut World, actor: Entity, index: usize) -> Vec2 {
    let mut cameras = world.query::<(&Camera, &GlobalTransform)>();
    let (camera, view) = cameras.single(world).unwrap();
    let bp = blueprint(world, actor);
    let driver = world.get::<CreatureAnimationDriver>(actor).unwrap();
    let rig = bp.design.rig.as_ref().unwrap();
    let pose = solve_creature_pose(bp, driver.activity, driver.time_sec, driver.speed, driver.ground_y);
    let visual = crate::runtime::visual_transform(driver, &pose);
    let rest = rig.rest(bp.design.source.as_ref().unwrap(), SpineSdf::from_blueprint(bp).nodes());
    let pivot = rig.palette(&rest, driver.activity, driver.time_sec, driver.grip)[index].point(rest[index]);
    camera.world_to_viewport(view, visual.transform_point(Vec3::from_array(pivot))).unwrap()
}

fn items(w: &World, actor: Entity, size: Vec2) -> Vec<Cell> {
    layout(
        size,
        w.resource::<StudioState>(),
        w.resource::<StudioFormBank>(),
        w.resource::<CreaturePartRegistry>(),
        blueprint(w, actor),
        &default(),
    )
}

fn mouse_driver(w: &mut World, win: Entity, actor: Entity) -> impl Fn(&mut World, Vec2, bool) {
    w.init_resource::<Time<Real>>();
    w.init_resource::<Messages<MouseMotion>>();
    w.init_resource::<Messages<MouseWheel>>();
    let input = w.register_system(crate::editor::ui::input);
    let viewport = w.register_system(handle_viewport_sculpt_and_snap);
    let orbit = w.register_system(update_orbit_camera_and_wheel_sculpt);
    let update = w.register_system(rigging::update);
    move |w: &mut World, p: Vec2, pressed: bool| {
        let cells = items(w, actor, Vec2::new(1280., 760.));
        w.resource_mut::<Hud>().items = cells;
        pointer(w, win, p, pressed);
        w.run_system(input).unwrap();
        w.run_system(viewport).unwrap();
        w.run_system(orbit).unwrap();
        // The test chooses exactly when a finished job can publish. This also
        // lets a very small job finish on the worker before the Cancel click.
        if !w.resource::<StudioState>().tools.rig.working() {
            w.run_system(update).unwrap();
        }
    }
}

fn button(w: &World, actor: Entity, action: Act) -> Vec2 {
    let cells = items(w, actor, Vec2::new(1280., 760.));
    cells
        .iter()
        .find(|c| c.action.as_ref() == Some(&action))
        .unwrap_or_else(|| panic!("missing {action:?}"))
        .rect
        .center()
}

#[test]
fn mouse_grows_siblings_bends_by_wheel_and_ring_and_paints_without_changing_pigment() {
    let (mut app, win, actor, _) = pointer_fixture();
    let w = app.world_mut();
    let step = mouse_driver(w, win, actor);
    let click = |w: &mut World, action: Act| {
        let at = button(w, actor, action);
        step(w, at, true);
        step(w, at, false);
    };
    let drag = |w: &mut World, start: Vec2, end: Vec2| {
        step(w, start, true);
        step(w, end, true);
        step(w, end, false);
    };
    let original = blueprint(w, actor).clone();
    let paused = w.get::<CreatureAnimationDriver>(actor).unwrap().paused;
    click(w, act(A::Toggle));
    click(w, act(A::New(Primitive::Ball)));
    assert_eq!(*blueprint(w, actor), original);
    click(w, act(A::Confirm));
    let p = joint_pixel(w, actor, 0);
    click(w, act(A::Gesture(G::Grow)));
    for dx in [-155., 155.] {
        drag(w, p, p + Vec2::new(dx, -94.));
    }
    let bp = blueprint(w, actor);
    let rig = bp.design.rig.as_ref().unwrap();
    assert_eq!(rig.bones.len(), 3);
    assert_eq!(rig.bones[1].parent, Some(0));
    assert_eq!(rig.bones[2].parent, Some(0));
    let before = bp.clone();
    click(w, act(A::Gesture(G::Move)));
    let joint = joint_pixel(w, actor, 2);
    drag(w, joint, joint + Vec2::X * 24.);
    assert_ne!(blueprint(w, actor).design.source, before.design.source);
    click(w, Act::UndoEdit);
    click(w, act(A::Carry(false)));
    drag(w, joint, joint + Vec2::X * 24.);
    assert_eq!(blueprint(w, actor).design.source, before.design.source);
    assert_ne!(blueprint(w, actor).design.rig, before.design.rig);
    click(w, Act::UndoEdit);
    click(w, act(A::Mode(M::Pose)));
    let q = joint_pixel(w, actor, 1);
    let zoom = w.resource::<StudioOrbitCamera>().distance;
    for _ in 0..2 {
        w.write_message(wheel(win, MouseScrollUnit::Line, 1.));
        step(w, q, false);
    }
    let bends =
        |w: &World| blueprint(w, actor).design.rig.as_ref().unwrap().bones.iter().map(|b| b.flex).collect::<Vec<_>>();
    assert_eq!(bends(w), vec![[0.; 3], [0., 0., 10.], [0.; 3]]);
    assert_eq!(w.resource::<StudioOrbitCamera>().distance, zoom);
    click(w, Act::UndoEdit);
    assert_eq!(*blueprint(w, actor), before);
    click(w, act(A::Orient(true)));
    w.write_message(wheel(win, MouseScrollUnit::Line, 1.));
    step(w, q, false);
    assert_eq!(blueprint(w, actor).design.rig.as_ref().unwrap().bones[1].axes, [0., 0., 5.]);
    assert_eq!(bends(w), vec![[0.; 3]; 3]);
    assert_eq!(w.get::<CreatureAnimationDriver>(actor).unwrap().grip, 0.);
    click(w, Act::UndoEdit);
    assert_eq!(*blueprint(w, actor), before);
    click(w, act(A::Orient(false)));
    click(w, act(A::Axis(0)));
    drag(w, q + Vec2::X * 66., q - Vec2::Y * 66.);
    assert_eq!(bends(w), vec![[0.; 3], [90., 0., 0.], [0.; 3]]);
    w.write_message(wheel(win, MouseScrollUnit::Line, -1.));
    step(w, p + Vec2::new(0., -170.), false);
    assert!(w.resource::<StudioOrbitCamera>().distance > zoom);
    assert_eq!(bends(w)[1], [90., 0., 0.]);
    click(w, act(A::Show(rigging::Visibility::Hidden)));
    let zoom = w.resource::<StudioOrbitCamera>().distance;
    w.write_message(wheel(win, MouseScrollUnit::Line, 1.));
    step(w, q, false);
    assert!(w.resource::<StudioOrbitCamera>().distance < zoom);
    assert_eq!(bends(w)[1], [90., 0., 0.]);
    click(w, act(A::Show(rigging::Visibility::All)));
    click(w, act(A::Mode(M::Weights)));
    let src = before.design.source.as_ref().unwrap();
    let overlay = rigging::overlay(w.resource::<StudioState>()).unwrap();
    assert_ne!(overlay.design.source.as_ref().unwrap().colors, src.colors);
    let skin = blueprint(w, actor).design.rig.as_ref().unwrap().skin.clone();
    step(w, p, true);
    step(w, p, false);
    let after = blueprint(w, actor);
    assert_ne!(after.design.rig.as_ref().unwrap().skin, skin);
    assert_eq!(after.design.source.as_ref().unwrap().colors, src.colors);
    after.validate().unwrap();
    click(w, act(A::Mode(M::Finish)));
    click(w, act(A::Mask(rigging::Scope::All)));
    click(w, act(A::Material(Some(SurfaceTexture::Bark))));
    click(w, act(A::Apply));
    assert!(blueprint(w, actor).design.rig.as_ref().unwrap().surfaces.iter().all(|m| *m == Some(SurfaceTexture::Bark)));
    click(w, act(A::Mode(M::Clips)));
    click(w, act(A::Record));
    click(w, act(A::Extend));
    click(w, act(A::Record));
    let clip = &blueprint(w, actor).design.rig.as_ref().unwrap().animations[0];
    assert_eq!(clip.keys.len(), 2);
    assert!(!clip.eyelids);
    for size in [Vec2::new(1280., 760.), Vec2::new(1920., 1080.)] {
        let controls = items(w, actor, size);
        let next = controls.iter().find(|c| c.action == Some(act(A::StepKey(true)))).unwrap();
        let tooltip = Vec2::new(135., 34.) * scale(size);
        let origin = tip_origin(size, next.rect.center(), tooltip, &controls);
        let bounds = Rect::from_corners(origin, origin + tooltip);
        assert!(origin.x > size.x * 0.5 && bounds.max.x < next.rect.min.x);
        assert!(!controls.iter().any(|c| c.action.is_some() && !bounds.intersect(c.rect).is_empty()));
    }
    click(w, act(A::Eyelids));
    assert!(blueprint(w, actor).design.rig.as_ref().unwrap().animations[0].eyelids);
    click(w, act(A::Eyelids));
    assert!(!blueprint(w, actor).design.rig.as_ref().unwrap().animations[0].eyelids);
    click(w, act(A::Walk));
    assert!(blueprint(w, actor).design.rig.as_ref().unwrap().animations[0].walk);
    click(w, act(A::Greet));
    let clip = &blueprint(w, actor).design.rig.as_ref().unwrap().animations[0];
    assert!(clip.greet && !clip.walk && !clip.eyelids);
    click(w, act(A::Greet));
    assert!(!blueprint(w, actor).design.rig.as_ref().unwrap().animations[0].greet);
    click(w, act(A::StepKey(false)));
    assert_eq!(w.get::<crate::runtime::RigPlayback>(actor).unwrap().seconds, 0.);
    click(w, act(A::LoadPose));
    assert!(w.get::<crate::runtime::RigPlayback>(actor).is_none());
    click(w, act(A::Mode(M::Mesh)));
    click(w, act(A::Gesture(G::Place(Primitive::Rod))));
    click(w, act(A::Transform(1)));
    click(w, act(A::Slide(F::Stretch(0))));
    click(w, act(A::Transform(2)));
    click(w, act(A::Center));
    let n = blueprint(w, actor).design.source.as_ref().unwrap().vertices.len();
    click(w, act(A::Mode(M::Reduce)));
    click(w, act(A::Apply));
    click(w, act(A::Confirm));
    let update = w.register_system(rigging::update);
    finish_pending(w, update);
    assert!(blueprint(w, actor).design.source.as_ref().unwrap().vertices.len() < n);
    click(w, Act::UndoEdit);
    assert_eq!(blueprint(w, actor).design.source.as_ref().unwrap().vertices.len(), n);
    click(w, act(A::Toggle));
    assert!(rigging::overlay(w.resource::<StudioState>()).is_none());
    assert_eq!(w.get::<CreatureAnimationDriver>(actor).unwrap().paused, paused);
}

#[test]
fn a_fast_paint_stroke_covers_the_middle_but_one_point_and_lifting_off_the_clay_do_not() {
    let (mut app, win, actor, _) = pointer_fixture();
    let w = app.world_mut();
    let step = mouse_driver(w, win, actor);
    let click = |w: &mut World, action| {
        let at = button(w, actor, action);
        step(w, at, true);
        step(w, at, false);
    };
    click(w, act(A::Toggle));
    click(w, act(A::New(Primitive::Ball)));
    click(w, act(A::Confirm));
    click(w, act(A::Mode(M::Finish)));
    let center = joint_pixel(w, actor, 0);
    step(w, center, false);
    let middle = w.resource::<StudioState>().tools.rig.vertex.unwrap();
    let before = blueprint(w, actor).clone();
    let count = w.resource::<StudioHistory>().undo_stack.len();
    for (one, air) in [(false, false), (false, true), (true, false)] {
        if one {
            click(w, act(A::Point));
        }
        step(w, center - Vec2::X * 95., true);
        if air {
            step(w, center - Vec2::Y * 210., true);
            assert!(w.resource::<StudioState>().tools.rig.vertex.is_none());
        }
        step(w, center + Vec2::X * 95., true);
        step(w, center + Vec2::X * 95., false);
        let surfaces = &blueprint(w, actor).design.rig.as_ref().unwrap().surfaces;
        assert_eq!(surfaces[middle] == Some(SurfaceTexture::Metal), !one && !air);
        if one {
            assert_eq!(surfaces.iter().flatten().count(), 2);
        }
        assert_eq!(w.resource::<StudioHistory>().undo_stack.len(), count + 1);
        click(w, Act::UndoEdit);
        assert_eq!(*blueprint(w, actor), before);
    }
}

#[test]
fn cancelling_a_rebuild_or_changing_the_form_discards_the_result() {
    let (mut app, win, actor, _) = pointer_fixture();
    let w = app.world_mut();
    let step = mouse_driver(w, win, actor);
    let update = w.register_system(rigging::update);
    // Route the actual buttons, then poll separately. Even a job which is
    // already finished must not publish after Cancel or a document switch.
    let click = |w: &mut World, action: A| {
        let at = button(w, actor, act(action));
        step(w, at, true);
        step(w, at, false);
    };
    click(w, A::Toggle);
    click(w, A::New(Primitive::Ball));
    click(w, A::Confirm);
    click(w, A::Mode(M::Mesh));
    click(w, A::Mode(M::Reduce));
    click(w, A::Fuse(false));
    let original = blueprint(w, actor).clone();
    let history_len = w.resource::<StudioHistory>().undo_stack.len();
    for cancel in [true, false] {
        click(w, A::Apply);
        click(w, A::Confirm);
        assert!(w.resource::<StudioState>().tools.rig.working());
        assert_eq!(blueprint(w, actor), &original);
        if cancel {
            click(w, A::Cancel);
        } else {
            w.get_mut::<CreatureBlueprintComponent>(actor).unwrap().blueprint.name = "Changed".into();
        }
        finish_pending(w, update);
        assert_eq!(w.resource::<StudioHistory>().undo_stack.len(), history_len);
        assert_eq!(blueprint(w, actor).design, original.design);
        if !cancel {
            assert_eq!(blueprint(w, actor).name, "Changed");
        }
    }
}

fn finish_pending(w: &mut World, update: bevy::ecs::system::SystemId) {
    let start = std::time::Instant::now();
    while w.resource::<StudioState>().tools.rig.working() {
        assert!(start.elapsed().as_secs() < 60, "the small rebuild did not finish");
        std::thread::sleep(std::time::Duration::from_millis(1));
        w.run_system(update).unwrap();
    }
}

#[test]
fn whole_piece_preview_and_click_rebind_a_small_ornament_without_painting_the_body() {
    let (mut app, win, actor, _) = pointer_fixture();
    let w = app.world_mut();
    let step = mouse_driver(w, win, actor);
    let tap = |w: &mut World, p| {
        step(w, p, true);
        step(w, p, false);
    };
    let click = |w: &mut World, action| tap(w, button(w, actor, action));
    click(w, act(A::Toggle));
    click(w, act(A::New(Primitive::Ball)));
    click(w, act(A::Confirm));
    let p = joint_pixel(w, actor, 0);
    let tip = p + Vec2::new(155., -94.);
    click(w, act(A::Gesture(G::Grow)));
    step(w, p, true);
    step(w, tip, true);
    step(w, tip, false);
    click(w, act(A::Select(0)));
    click(w, act(A::Mode(M::Mesh)));
    let first = blueprint(w, actor).design.source.as_ref().unwrap().vertices.len();
    click(w, act(A::Gesture(G::Place(Primitive::Ball))));
    tap(w, p);
    click(w, act(A::Mode(M::Weights)));
    click(w, act(A::Select(1)));
    click(w, act(A::WholePiece));
    let old = blueprint(w, actor).clone();
    step(w, p, false);
    let state = w.resource::<StudioState>();
    let (points, joints) = state.tools.rig.brush_area().unwrap();
    assert_eq!(points, old.design.source.as_ref().unwrap().vertices.len() - first);
    assert_eq!(joints, &[0]);
    let preview = rigging::overlay(state).unwrap();
    let colors = &preview.design.source.as_ref().unwrap().colors;
    assert!(colors[..first].iter().all(|&c| c == [66, 73, 78]));
    assert!(colors[first..].iter().all(|&c| c != [66, 73, 78]));
    assert_eq!(blueprint(w, actor), &old);
    // Dragging off the ornament must not start a second fill.
    step(w, p, true);
    step(w, p + Vec2::X * 49., true);
    step(w, p + Vec2::X * 49., false);
    let after = blueprint(w, actor).clone();
    let skin = &after.design.rig.as_ref().unwrap().skin;
    assert_eq!(skin[..first], old.design.rig.as_ref().unwrap().skin[..first]);
    assert!(skin[first..].iter().all(|w| w.influence(1) == 1.));
    assert_eq!(old.design.source, after.design.source);
    click(w, Act::UndoEdit);
    assert_eq!(blueprint(w, actor), &old);
    click(w, Act::RedoEdit);
    assert_eq!(blueprint(w, actor), &after);
    click(w, act(A::Point));
    step(w, p, false);
    assert_eq!(w.resource::<StudioState>().tools.rig.brush_area().unwrap().0, 1);
}

#[test]
fn mouse_previews_one_piece_then_fuses_and_undoes_it() {
    let (mut app, win, actor, _) = pointer_fixture();
    let w = app.world_mut();
    let step = mouse_driver(w, win, actor);
    let tap = |w: &mut World, p| {
        step(w, p, true);
        step(w, p, false);
    };
    let click = |w: &mut World, action| tap(w, button(w, actor, action));
    click(w, act(A::Toggle));
    click(w, act(A::New(Primitive::Ball)));
    click(w, act(A::Confirm));
    click(w, act(A::Mode(M::Mesh)));
    let at = joint_pixel(w, actor, 0);
    let original = blueprint(w, actor).clone();
    for keep in [false, true] {
        click(w, act(A::Gesture(G::Reshape)));
        tap(w, at);
        click(w, act(A::Slide(F::Stretch(0))));
        let preview = rigging::overlay(w.resource::<StudioState>()).unwrap().clone();
        assert_ne!(preview.design.source, original.design.source);
        assert_eq!(blueprint(w, actor), &original);
        click(w, act(if keep { A::Apply } else { A::Cancel }));
        assert!(rigging::overlay(w.resource::<StudioState>()).is_none());
        let expected = if keep { &preview.design.source } else { &original.design.source };
        assert_eq!(&blueprint(w, actor).design.source, expected);
    }
    click(w, act(A::Gesture(G::Place(Primitive::Ball))));
    tap(w, at);
    let separate = blueprint(w, actor).clone();
    let vertices = separate.design.source.as_ref().unwrap().vertices.len();
    assert!(vertices > original.design.source.as_ref().unwrap().vertices.len());
    click(w, act(A::Gesture(G::Reshape)));
    tap(w, at);
    click(w, act(A::Fit));
    assert!(w.resource::<StudioState>().tools.rig.fit);
    assert!(w.resource::<StudioState>().tools.rig.preview_error().is_some());
    click(w, act(A::Cancel));
    assert_eq!(blueprint(w, actor), &separate);
    click(w, act(A::Mode(M::Reduce)));
    click(w, act(A::Fuse(true)));
    tap(w, at);
    assert_eq!(w.resource::<StudioState>().tools.rig.pieces.len(), 1);
    assert!(rigging::overlay(w.resource::<StudioState>()).is_some());
    assert_eq!(blueprint(w, actor), &separate);
    tap(w, at);
    assert!(w.resource::<StudioState>().tools.rig.pieces.is_empty());
    tap(w, at);
    click(w, act(A::ClearPieces));
    assert!(rigging::overlay(w.resource::<StudioState>()).is_none());
    tap(w, button(w, actor, act(A::Slide(F::Detail))) - Vec2::new(67., 0.));
    click(w, act(A::Apply));
    assert_eq!(blueprint(w, actor), &separate);
    click(w, act(A::Confirm));
    let update = w.register_system(rigging::update);
    finish_pending(w, update);
    let fused = blueprint(w, actor);
    assert_ne!(fused.design.source.as_ref().unwrap().vertices.len(), vertices);
    assert_eq!(fused.design.rig.as_ref().unwrap().bones, separate.design.rig.as_ref().unwrap().bones);
    let joined = fused.clone();
    let depth = act(A::Slide(F::Vertex(2)));
    let can_move =
        |w: &World| items(w, actor, Vec2::new(1280., 760.)).iter().any(|cell| cell.action.as_ref() == Some(&depth));
    assert!(!can_move(w));
    // This was a depth adjustment of point zero after Fuse returned to Mesh.
    tap(w, Vec2::new(1126., 568.));
    assert_eq!(blueprint(w, actor), &joined);
    tap(w, at);
    assert!(can_move(w));
    assert_eq!(blueprint(w, actor), &joined);
    click(w, Act::UndoEdit);
    assert_eq!(blueprint(w, actor), &separate);
    click(w, act(A::Gesture(G::Place(Primitive::Box))));
    click(w, act(A::ReplaceClay));
    assert_eq!(blueprint(w, actor), &separate);
    click(w, act(A::Confirm));
    let recast = blueprint(w, actor);
    assert_eq!(recast.design.source.as_ref().unwrap().vertices.len(), 8);
    assert_eq!(recast.design.rig.as_ref().unwrap().bones, separate.design.rig.as_ref().unwrap().bones);
    click(w, Act::UndoEdit);
    assert_eq!(blueprint(w, actor), &separate);
}

#[test]
fn five_welded_fingers_can_be_picked_shaped_painted_keyed_and_reopened_by_mouse() {
    let (mut app, win, actor, _) = pointer_fixture();
    let w = app.world_mut();
    let step = mouse_driver(w, win, actor);
    let tap = |w: &mut World, p| {
        step(w, p, true);
        step(w, p, false);
    };
    let click = |w: &mut World, action| tap(w, button(w, actor, action));
    let drag = |w: &mut World, a, b| {
        step(w, a, true);
        step(w, b, true);
        step(w, b, false);
    };
    click(w, act(A::Toggle));
    click(w, act(A::New(Primitive::Ball)));
    click(w, act(A::Confirm));
    let palm = joint_pixel(w, actor, 0);
    click(w, act(A::Gesture(G::Grow)));
    assert!(w.resource::<StudioState>().tools.rig.weld);
    tap(w, palm + Vec2::X * 225.);
    assert_eq!(blueprint(w, actor).design.rig.as_ref().unwrap().bones.len(), 1);
    for offset in [(-208., -75.), (-126., -186.), (-39., -231.), (56., -217.), (143., -163.)] {
        drag(w, palm, palm + Vec2::from(offset));
    }
    let bp = blueprint(w, actor);
    let fingers = &bp.design.rig.as_ref().unwrap().bones[1..];
    assert_eq!(fingers.len(), 5);
    assert!(fingers.iter().all(|b| b.parent == Some(0)));
    let tip = joint_pixel(w, actor, 3);
    drag(w, tip, tip - Vec2::Y * 51.);
    assert_eq!(blueprint(w, actor).design.rig.as_ref().unwrap().bones[6].parent, Some(3));
    // Return from the second page to the parent without looking up its index.
    click(w, act(A::Select(3)));
    assert_eq!(w.resource::<StudioState>().tools.rig.page, 0);
    let q = joint_pixel(w, actor, 6);
    let saved = blueprint(w, actor).clone();
    click(w, act(A::Mode(M::Weights)));
    click(w, act(A::Pick));
    tap(w, q);
    let tools = &w.resource::<StudioState>().tools.rig;
    assert_eq!(tools.selected, 6);
    assert_eq!(tools.page, 1);
    assert!(!tools.picking);
    assert_eq!(*blueprint(w, actor), saved);
    click(w, act(A::Slide(F::Weight)));
    tap(w, q);
    let weighted = blueprint(w, actor).clone();
    assert_ne!(weighted.design.rig, saved.design.rig);
    assert_eq!(weighted.design.source, saved.design.source);
    click(w, Act::UndoEdit);
    assert_eq!(*blueprint(w, actor), saved);
    click(w, Act::RedoEdit);
    assert_eq!(*blueprint(w, actor), weighted);
    click(w, act(A::Gesture(G::Smooth)));
    click(w, act(A::Slide(F::Passes)));
    assert!(w.resource::<StudioState>().tools.rig.passes > 4);
    tap(w, q);
    assert_ne!(blueprint(w, actor).design.rig, weighted.design.rig);
    assert_eq!(blueprint(w, actor).design.source, weighted.design.source);
    click(w, Act::UndoEdit);
    assert_eq!(*blueprint(w, actor), weighted);
    click(w, act(A::WholePiece));
    step(w, q, false);
    let (points, joints) = w.resource::<StudioState>().tools.rig.brush_area().unwrap();
    assert_eq!(points, weighted.design.source.as_ref().unwrap().vertices.len());
    assert!(joints.len() > 1);
    tap(w, q);
    assert_ne!(blueprint(w, actor).design.rig, weighted.design.rig);
    click(w, Act::UndoEdit);
    assert_eq!(*blueprint(w, actor), weighted);
    // A wide brush on the palm reaches the welded fingers. Preview it
    // without clicking, then narrow the same stroke to just the fingertip.
    tap(w, button(w, actor, act(A::Slide(F::Radius))) + Vec2::X * 86.);
    step(w, palm, false);
    let (points, joints) = w.resource::<StudioState>().tools.rig.brush_area().unwrap();
    assert!(points > 1 && joints.len() > 1);
    let hud = items(w, actor, Vec2::new(1280., 760.));
    assert!(hud.iter().any(|cell| matches!(&cell.art, Some(Art::Prompt { body, .. })
        if body.contains(&format!("{points} points · {} joints", joints.len())))));
    click(w, act(A::Point));
    assert!(w.resource::<StudioState>().tools.rig.brush_area().is_none());
    step(w, q, false);
    let (points, joints) = w.resource::<StudioState>().tools.rig.brush_area().unwrap();
    assert_eq!(points, 1);
    assert_eq!(joints, [6]);
    assert_eq!(*blueprint(w, actor), weighted);
    click(w, act(A::Mode(M::Mesh)));
    drag(w, q, q + Vec2::X * 10.);
    assert_ne!(blueprint(w, actor).design.source, weighted.design.source);
    click(w, act(A::Mode(M::Finish)));
    click(w, act(A::Mask(rigging::Scope::Bone)));
    click(w, act(A::Material(Some(SurfaceTexture::Metal))));
    click(w, act(A::Apply));
    let rig = blueprint(w, actor).design.rig.as_ref().unwrap();
    assert!(rig.surfaces.contains(&Some(SurfaceTexture::Metal)));
    for (surface, skin) in rig.surfaces.iter().zip(rig.skin.iter()) {
        assert_eq!(surface.is_some(), skin.dominant().unwrap().0 == 6);
    }
    click(w, act(A::Mode(M::Clips)));
    click(w, act(A::Record));
    click(w, act(A::Extend));
    click(w, act(A::Mode(M::Pose)));
    for _ in 0..6 {
        w.write_message(wheel(win, MouseScrollUnit::Line, 1.));
        step(w, tip, false);
    }
    click(w, act(A::Record));
    click(w, act(A::Mode(M::Clips)));
    click(w, act(A::GoKey(0)));
    assert_eq!(w.get::<crate::runtime::RigPlayback>(actor).unwrap().seconds, 0.);
    click(w, act(A::GoKey(1)));
    assert_eq!(w.get::<crate::runtime::RigPlayback>(actor).unwrap().seconds, 1.);
    for (action, roles) in [(A::Eyelids, (true, false)), (A::Walk, (false, true)), (A::Walk, (false, false))] {
        click(w, act(action));
        let clip = &blueprint(w, actor).design.rig.as_ref().unwrap().animations[0];
        assert_eq!((clip.eyelids, clip.walk), roles);
        assert_eq!(clip.keys.len(), 2);
    }
    click(w, act(A::GoKey(1)));
    click(w, act(A::LoadPose));
    let bent = joint_pixel(w, actor, 6);
    assert!(bent.distance(q) > 15.);
    click(w, act(A::Pick));
    tap(w, bent);
    assert_eq!(w.resource::<StudioState>().tools.rig.selected, 6);
    click(w, act(A::Focus));
    assert!(w.resource::<StudioOrbitCamera>().distance < 1.1);
    assert!(w.resource::<StudioState>().tools.manual_view);
    click(w, tool(Cmd::Frame));
    assert!(w.resource::<StudioState>().tools.frame);
    click(w, tool(Cmd::PromptAutoGen));
    click(w, Act::AutoGenAllForms);
    click(w, file(FileAction::Card));
    assert!(matches!(w.resource::<StudioState>().tools.pending, Some(FileAction::Card)));
    let mut bank = w.resource::<StudioFormBank>().clone();
    bank.store_current(blueprint(w, actor));
    let family = bank.pack_for_save();
    let card = crate::editor::files::encode_card(&family).unwrap();
    let reopened = CreatureBlueprintComponent::from_bytes(&card).unwrap().blueprint;
    assert_eq!(family, reopened);
    for stage in CreatureFormId::ALL {
        let form = bank.get_form(stage);
        let rig = form.design.rig.as_ref().unwrap();
        assert_eq!(rig.animations[0].keys[1].angles[3][2], 30.);
    }
}

#[test]
fn mouse_can_compare_a_held_finger_and_undo_the_whole_clip_in_one_step() {
    use ferracotta_core::rig::apply;

    let (mut app, win, actor, _) = pointer_fixture();
    let w = app.world_mut();
    let mut bp = CreatureBlueprint::preset_blank();
    apply(&mut bp, &Change::New { shape: Primitive::Ball }).unwrap();
    for (name, parent, x) in [("Index", "Root", 0.2), ("Tip", "Index", 0.3), ("Thumb", "Root", -0.2)] {
        apply(
            &mut bp,
            &Change::Add {
                name: name.into(),
                parent: parent.into(),
                position: [x, 0.8, 0.],
                radius: 0.,
                grow: false,
                weld: false,
            },
        )
        .unwrap();
    }
    apply(&mut bp, &Change::Key { name: "Curl".into(), time: 0. }).unwrap();
    for name in ["Index", "Tip", "Thumb"] {
        apply(&mut bp, &Change::Flex { bone: name.into(), degrees: [35., 0., 0.] }).unwrap();
    }
    apply(&mut bp, &Change::Key { name: "Curl".into(), time: 1. }).unwrap();
    w.get_mut::<CreatureBlueprintComponent>(actor).unwrap().blueprint = bp;
    let step = mouse_driver(w, win, actor);
    let click = |w: &mut World, a: Act| {
        let p = button(w, actor, a);
        step(w, p, true);
        step(w, p, false);
    };
    for a in [A::Toggle, A::Mode(M::Clips), A::GoKey(0), A::LoadPose, A::Select(1), A::Hold(false)] {
        click(w, act(a));
    }
    let original = blueprint(w, actor).clone();
    let angles = |bp: &CreatureBlueprint| bp.design.rig.as_ref().unwrap().animations[0].keys[1].angles.clone();
    let preview = |w: &World| angles(rigging::overlay(w.resource::<StudioState>()).unwrap());
    let held = [0.; 3];
    let curled = [35., 0., 0.];
    assert_eq!(preview(w), [held, held, curled, curled]);
    assert_eq!(w.get::<crate::runtime::RigPlayback>(actor).unwrap().seconds, 1.);
    for size in [Vec2::new(480., 320.), Vec2::new(1280., 760.), Vec2::new(1920., 1080.)] {
        let controls = items(w, actor, size);
        for c in controls.iter().filter(|c| c.action.is_some()) {
            assert!(c.rect.min.cmpge(Vec2::ZERO).all() && c.rect.max.cmple(size).all());
            assert_eq!(
                controls.iter().filter(|other| other.action.is_some() && other.rect.contains(c.rect.center())).count(),
                1
            );
        }
    }
    click(w, act(A::Hold(true)));
    assert_eq!(preview(w), [held, held, held, curled]);
    click(w, act(A::Original(true)));
    assert!(rigging::overlay(w.resource::<StudioState>()).is_none());
    click(w, act(A::Original(false)));
    click(w, act(A::StepKey(false)));
    assert_eq!(w.get::<crate::runtime::RigPlayback>(actor).unwrap().seconds, 0.);
    click(w, act(A::Play));
    assert!(w.resource::<StudioState>().tools.rig.playing);
    click(w, act(A::Cancel));
    assert_eq!(w.resource::<StudioState>().tools.rig.mode, M::Pose);
    assert_eq!(w.resource::<StudioState>().tools.rig.seconds, 0.);
    assert!(w.get::<crate::runtime::RigPlayback>(actor).is_none());
    assert!(rigging::overlay(w.resource::<StudioState>()).is_none());
    assert_eq!(blueprint(w, actor), &original);
    click(w, act(A::Hold(false)));
    click(w, act(A::Hold(true)));
    click(w, act(A::Confirm));
    assert_eq!(angles(blueprint(w, actor)), [held, held, held, curled]);
    click(w, Act::UndoEdit);
    assert_eq!(blueprint(w, actor), &original);
    click(w, Act::RedoEdit);
    assert_eq!(angles(blueprint(w, actor)), [held, held, held, curled]);
}

#[test]
fn controls_are_visible_and_clickable_on_both_rails() {
    let (mut app, _, actor, _) = pointer_fixture();
    let w = app.world_mut();
    let mut component = w.get_mut::<CreatureBlueprintComponent>(actor).unwrap();
    ferracotta_core::rig::apply(&mut component.blueprint, &Change::New { shape: Primitive::Ball }).unwrap();
    w.resource_mut::<StudioState>().tools.rig.open = true;
    for size in [Vec2::new(1280., 760.), Vec2::new(480., 320.), Vec2::new(1920., 1080.), Vec2::new(1024., 768.)] {
        for (mode, gesture) in [
            (M::Bones, G::Move),
            (M::Bones, G::Grow),
            (M::Mesh, G::Move),
            (M::Mesh, G::Smooth),
            (M::Mesh, G::Extrude),
            (M::Mesh, G::Place(Primitive::Rod)),
            (M::Mesh, G::Reshape),
            (M::Weights, G::Move),
            (M::Weights, G::Smooth),
            (M::Pose, G::Move),
            (M::Finish, G::Move),
            (M::Clips, G::Move),
            (M::Reduce, G::Move),
        ] {
            let mut state = w.resource_mut::<StudioState>();
            state.tools.rig.mode = mode;
            state.tools.rig.tint = true;
            state.tools.rig.gesture = gesture;
            let cells = items(w, actor, size);
            let mut count = 0;
            for (index, c) in cells.iter().enumerate() {
                if !matches!(c.action, Some(Act::Tool(Cmd::Rig(_) | Cmd::PromptAutoGen))) {
                    continue;
                }
                count += 1;
                assert!(
                    c.rect.min.cmpge(Vec2::ZERO).all() && c.rect.max.cmple(size).all(),
                    "{size} {:?} {:?}",
                    c.action,
                    c.rect
                );
                for other in &cells[index + 1..] {
                    if other.action.is_some() {
                        assert!(
                            !other.rect.contains(c.rect.center()),
                            "{size} {:?} obstructed by {:?}",
                            c.action,
                            other.action
                        );
                    }
                }
            }
            assert!(count >= 10);
        }
    }
}

#[test]
fn game_card_buttons_stay_accessible_once_per_tab_and_outside_the_rig_controls() {
    let (mut app, _, actor, _) = pointer_fixture();
    let w = app.world_mut();
    let mut bp = w.get_mut::<CreatureBlueprintComponent>(actor).unwrap();
    ferracotta_core::rig::apply(&mut bp.blueprint, &Change::New { shape: Primitive::Ball }).unwrap();
    let mut menu =
        game::Menu::new(StudioRules::default(), Vec::new(), Some(w.resource::<CreaturePartRegistry>())).unwrap();
    menu.cards = true;
    w.resource_mut::<StudioState>().tools.shelf.game = Some(Arc::new(menu));
    for size in [Vec2::new(1280., 760.), Vec2::new(480., 320.), Vec2::new(1920., 1080.), Vec2::new(1024., 768.)] {
        for (tab, rig) in [
            (StudioTab::Sculpt, false),
            (StudioTab::Sculpt, true),
            (StudioTab::Paint, false),
            (StudioTab::TestDrive, false),
        ] {
            let mut state = w.resource_mut::<StudioState>();
            state.active_tab = tab;
            state.tools.rig.open = rig;
            let cells = items(w, actor, size);
            let finish = cells.iter().find(|c| c.action.as_ref() == Some(&tool(Cmd::Finish(true)))).unwrap();
            assert!(finish.tip.contains("Export a card"), "the checkmark must distinguish applying from exporting");
            for action in [file(FileAction::Open), file(FileAction::Card)] {
                let mut matches = cells.iter().filter(|c| c.action.as_ref() == Some(&action));
                let button = matches.next().expect("card action").rect;
                assert!(matches.next().is_none(), "duplicate {action:?}");
                assert!(button.min.cmpge(Vec2::ZERO).all() && button.max.cmple(size).all());
                assert!(cells
                    .iter()
                    .filter(|c| c.action.is_some() && c.action.as_ref() != Some(&action))
                    .all(|c| !c.rect.contains(button.center())));
            }
            if tab == StudioTab::Sculpt {
                assert_eq!(cells.iter().filter(|c| c.action == Some(tool(Cmd::PromptAutoGen))).count(), 1);
            }
        }
    }
}

#[test]
fn embedded_baby_can_bind_and_share_its_rig_with_all_ages_or_undo() {
    let (mut app, win, actor, _) = pointer_fixture();
    let w = app.world_mut();
    w.init_resource::<Time<Real>>();
    let rules = StudioRules::default();
    let menu = Arc::new(game::Menu::new(rules, Vec::new(), Some(w.resource::<CreaturePartRegistry>())).unwrap());
    w.resource_mut::<StudioState>().tools.shelf.game = Some(menu.clone());
    let mut bank = StudioFormBank::new(blueprint(w, actor).clone());
    bank.active_form = CreatureFormId::Baby;
    w.get_mut::<CreatureBlueprintComponent>(actor).unwrap().blueprint = bank.baby.clone();
    w.insert_resource(bank);
    let input = w.register_system(crate::editor::ui::input);
    let update = w.register_system(rigging::update);
    let click = |w: &mut World, action: Act| {
        assert!(menu.allows(&action), "{action:?} disallowed");
        let cells = items(w, actor, Vec2::new(1280., 760.));
        let cursor = cells
            .iter()
            .find(|c| c.action.as_ref() == Some(&action))
            .unwrap_or_else(|| panic!("missing {action:?}"))
            .rect
            .center();
        w.resource_mut::<Hud>().items = cells;
        for down in [true, false] {
            pointer(w, win, cursor, down);
            w.run_system(input).unwrap();
            w.run_system(update).unwrap();
        }
    };
    click(w, act(A::Toggle));
    click(w, act(A::Bind(true)));
    click(w, act(A::Confirm));
    let baby = blueprint(w, actor).clone();
    assert!(baby.design.rig.is_some());
    assert!(!baby.attachments.is_empty());
    assert!(w.resource::<StudioFormBank>().female.design.rig.is_none());
    click(w, tool(Cmd::PromptAutoGen));
    click(w, Act::AutoGenAllForms);
    let bank = w.resource::<StudioFormBank>();
    assert_eq!(bank.active_form, CreatureFormId::Baby);
    assert_eq!(bank.baby, baby);
    for form in CreatureFormId::ALL {
        let stage = bank.get_form(form);
        assert_eq!(stage.design.rig, baby.design.rig);
        stage.validate().unwrap();
    }
    bank.pack_for_save().validate().unwrap();
    click(w, Act::UndoEdit);
    assert!(w.resource::<StudioFormBank>().female.design.rig.is_none());
    assert_eq!(blueprint(w, actor), &baby);
    click(w, Act::RedoEdit);
    assert!(w.resource::<StudioFormBank>().female.design.rig.is_some());
}

#[test]
fn mouse_mesh_tools_match_the_command_edit_and_undo_the_whole_stroke() {
    let (mut app, win, actor, _) = pointer_fixture();
    let w = app.world_mut();
    let step = mouse_driver(w, win, actor);
    let tap = |w: &mut World, at: Vec2| {
        step(w, at, true);
        step(w, at, false);
    };
    let click = |w: &mut World, a: Act| tap(w, button(w, actor, a));
    for a in [A::Toggle, A::New(Primitive::Ball), A::Confirm, A::Mode(M::Mesh)] {
        click(w, act(a));
    }

    let at = joint_pixel(w, actor, 0) + Vec2::new(13., -7.);
    let original = blueprint(w, actor).clone();
    for tool in [G::Split, G::Extrude, G::Smooth] {
        click(w, act(A::Gesture(tool)));
        step(w, at, false);
        let rig = &w.resource::<StudioState>().tools.rig;
        let face = rig.face.expect("visible clay under the pointer");
        let change = match tool {
            G::Split => Change::Split { face },
            G::Extrude => Change::Extrude { face, distance: rig.extrusion },
            G::Smooth => Change::Smooth { vertex: rig.vertex.unwrap(), radius: rig.brush(), strength: rig.strength },
            _ => unreachable!(),
        };
        let mut expected = original.clone();
        ferracotta_core::rig::apply(&mut expected, &change).unwrap();
        assert_ne!(expected.design.source, original.design.source, "{tool:?} must alter the mesh");
        tap(w, at);
        assert_eq!(*blueprint(w, actor), expected, "mouse disagrees with {tool:?}");
        click(w, Act::UndoEdit);
        assert_eq!(*blueprint(w, actor), original, "undo after {tool:?}");
    }
}

#[test]
fn key_labels_round_trip_adjacent_times_without_merging_them() {
    for time in [0.0_f32, 0.055, 0.11, 59.] {
        let next = f32::from_bits(time.to_bits() + 1);
        assert_eq!(key_time(time).parse::<f32>().unwrap(), time);
        assert_eq!(key_time(next).parse::<f32>().unwrap(), next);
    }
}

#[test]
fn mouse_distinguishes_nearby_keys_and_leaves_the_playhead_between_keys_after_delete() {
    use ferracotta_core::rig::apply;

    let (mut app, win, actor, _) = pointer_fixture();
    let w = app.world_mut();
    let mut bp = CreatureBlueprint::preset_blank();
    apply(&mut bp, &Change::New { shape: Primitive::Ball }).unwrap();
    for time in [0., 0.055, 0.11] {
        apply(&mut bp, &Change::Key { name: "Step".into(), time }).unwrap();
    }
    w.get_mut::<CreatureBlueprintComponent>(actor).unwrap().blueprint = bp;
    let step = mouse_driver(w, win, actor);
    let click = |w: &mut World, a: A| {
        let p = button(w, actor, act(a));
        step(w, p, true);
        step(w, p, false);
    };
    let controls = |w: &World| items(w, actor, Vec2::new(1280., 760.));
    let check_time = |w: &World, seconds: f32, selected: Option<usize>| {
        assert_eq!(w.resource::<StudioState>().tools.rig.seconds, seconds);
        let cells = controls(w);
        assert!(cells
            .iter()
            .any(|c| matches!(&c.art, Some(Art::Meter(text, _)) if text == &format!("Time   {seconds} s"))));
        assert_eq!(cells.iter().any(|c| c.action == Some(act(A::EraseKey))), selected.is_some());
        for c in &cells {
            if let Some(Act::Tool(Cmd::Rig(A::GoKey(i)))) = c.action {
                assert_eq!(c.active, selected == Some(i));
            }
        }
        if selected.is_none() {
            assert!(cells.iter().any(|c| c.action.is_none() && c.art == Some(Art::Label("No key here".into()))));
        }
    };
    let check_record = |w: &World, label: &str| {
        let cells = controls(w);
        let record = cells.iter().find(|c| c.action == Some(act(A::Record))).unwrap();
        assert_eq!(record.art, Some(choice("check", label)));
    };
    let times = |w: &World| {
        blueprint(w, actor).design.rig.as_ref().unwrap().animations[0].keys.iter().map(|k| k.time).collect::<Vec<_>>()
    };
    for a in [A::Toggle, A::Mode(M::Clips), A::GoKey(1)] {
        click(w, a);
    }
    check_time(w, 0.055, Some(1));
    click(w, A::Edit(F::Seconds));
    assert_eq!(w.resource::<StudioState>().tools.rig.field.as_ref().unwrap().buffer, "0.055");
    w.resource_mut::<StudioState>().tools.rig.field.as_mut().unwrap().buffer = "0.05501".into();
    click(w, A::Confirm);
    check_time(w, 0.05501, None);
    click(w, A::ShowPose);
    check_record(w, "Save key");
    click(w, A::LoadPose);
    check_record(w, "Save at 0.05501 s");
    click(w, A::Record);
    assert_eq!(times(w), [0., 0.055, 0.05501, 0.11]);
    check_record(w, "Replace at 0.05501 s");
    click(w, A::Mode(M::Clips));
    check_record(w, "Replace key");
    let cells = controls(w);
    let near = cells.iter().find(|c| c.action == Some(act(A::GoKey(2)))).unwrap();
    assert_eq!(near.art, Some(choice("rotate", "Key 3    0.05501 s")));
    click(w, A::Record);
    assert_eq!(times(w), [0., 0.055, 0.05501, 0.11]);
    click(w, A::StepKey(false));
    check_time(w, 0.055, Some(1));
    click(w, A::StepKey(true));
    check_time(w, 0.05501, Some(2));
    let delete = button(w, actor, act(A::EraseKey));
    click(w, A::EraseKey);
    check_time(w, 0.05501, None);
    step(w, delete, true);
    step(w, delete, false);
    assert_eq!(times(w), [0., 0.055, 0.11]);
    click(w, A::StepKey(false));
    click(w, A::EraseKey);
    assert_eq!(times(w), [0., 0.11]);
    check_time(w, 0.055, None);
    click(w, A::StepKey(true));
    check_time(w, 0.11, Some(1));
}

#[test]
fn mouse_undo_restores_the_last_key_page_and_redo_exports_the_edited_baby() {
    use ferracotta_core::rig::apply;
    use serde_json::json;

    let mut bank = StudioFormBank::new(CreatureBlueprint::preset_blank());
    let baby = &mut bank.baby;
    apply(baby, &Change::New { shape: Primitive::Ball }).unwrap();
    let last = 2 * PAGE;
    let time = |i: usize| i as f32 * 0.055;
    for i in 0..=last {
        apply(baby, &Change::Flex { bone: "Root".into(), degrees: [0., i as f32, 0.] }).unwrap();
        apply(baby, &Change::Key { name: "Step".into(), time: time(i) }).unwrap();
    }
    apply(baby, &Change::Walk { name: Some("Step".into()) }).unwrap();
    let family = bank.pack_for_save();
    let cli_delete = |source: &CreatureBlueprint, i| {
        let program = json!({
            "version": 1, "form": CreatureFormId::Baby, "expected_digest": source.digest_hex(),
            "operations": [{"op": "rig", "edit": {"op": "delete_key", "name": "Step", "time": time(i)}}]
        });
        ferracotta_core::edit::apply(source, &serde_json::to_vec(&program).unwrap(), |_| unreachable!())
            .unwrap()
            .blueprint
    };
    let deleted = cli_delete(&family, last);

    let mut app = crate::editor::tests::test_app();
    let template = StudioTemplate {
        starter: Some(family.clone()),
        rules: StudioRules {
            initial_form: Some(CreatureFormId::Baby),
            alternate_accept: Some(("Create ball".into(), "Keep the original".into())),
            ..default()
        },
        ..default()
    };
    template.install_with_cards(&mut app).unwrap();
    let w = app.world_mut();
    w.init_resource::<Time<Real>>();
    w.init_resource::<ButtonInput<KeyCode>>();
    w.init_resource::<ButtonInput<MouseButton>>();
    w.insert_resource(CreaturePartRegistry::starter());
    let win = w.spawn(Window { resolution: (1280, 760).into(), ..default() }).id();
    let actor = game::tests::start(w);
    w.entity_mut(actor).insert(CreatureAnimationDriver::default());
    let input = w.register_system(crate::editor::ui::input);
    let update = w.register_system(rigging::update);
    let controls = |w: &World| items(w, actor, Vec2::new(1280., 760.));
    let click = |w: &mut World, action| {
        let at = button(w, actor, action);
        for down in [true, false] {
            let cells = controls(w);
            w.resource_mut::<Hud>().items = cells;
            pointer(w, win, at, down);
            w.run_system(input).unwrap();
            w.run_system(update).unwrap();
        }
    };
    let check = |w: &World, expected: &CreatureBlueprint, restored: bool| {
        let mut bank = w.resource::<StudioFormBank>().clone();
        assert_eq!(bank.active_form, CreatureFormId::Baby);
        bank.store_current(blueprint(w, actor));
        assert_eq!(&bank.pack_for_save(), expected);
        let playback = w.get::<crate::runtime::RigPlayback>(actor).unwrap();
        assert_eq!(playback.name, "Step");
        assert_eq!(playback.seconds, time(last));
        let cells = controls(w);
        assert!(cells.iter().any(|c| c.action == Some(act(A::Walk)) && c.active));
        assert_eq!(cells.iter().any(|c| c.action == Some(act(A::EraseKey))), restored);
        if restored {
            assert!(cells.iter().any(|c| c.action == Some(act(A::GoKey(last))) && c.active));
        } else {
            assert!(cells.iter().any(|c| c.action == Some(act(A::GoKey(last - 1)))));
            assert!(cells.iter().any(|c| c.art == Some(Art::Label("No key here".into()))));
        }
    };
    for a in [A::Toggle, A::Mode(M::Clips), A::KeyPage(1), A::KeyPage(1), A::GoKey(last)] {
        click(w, act(a));
    }
    check(w, &family, true);
    click(w, act(A::EraseKey));
    check(w, &deleted, false);
    click(w, Act::UndoEdit);
    check(w, &family, true);
    click(w, Act::RedoEdit);
    check(w, &deleted, false);

    // One click from the visible second page must get back to the first.
    click(w, act(A::KeyPage(-1)));
    click(w, act(A::GoKey(1)));
    click(w, act(A::EraseKey));
    click(w, tool(Cmd::FinishAlternate));
    game::tests::finish_session(w);
    let Some(StudioOutcome::AcceptedAlternate(ball)) = w.resource_mut::<StudioSession>().take_result() else {
        panic!("expected Create ball")
    };
    assert_eq!(*ball, cli_delete(&deleted, 1));
}

#[test]
fn mouse_changes_parent_removes_a_joint_and_deletes_only_the_selected_key() {
    let (mut app, win, actor, _) = pointer_fixture();
    let w = app.world_mut();
    let step = mouse_driver(w, win, actor);
    let click = |w: &mut World, a: Act| {
        let p = button(w, actor, a);
        step(w, p, true);
        step(w, p, false);
    };
    for a in [A::Toggle, A::New(Primitive::Ball), A::Confirm, A::Gesture(G::Grow)] {
        click(w, act(a));
    }
    let p = joint_pixel(w, actor, 0);
    for dx in [-155., 155.] {
        let q = p + Vec2::new(dx, -94.);
        step(w, p, true);
        step(w, q, true);
        step(w, q, false);
    }
    let mut expected = blueprint(w, actor).clone();
    let bones = &expected.design.rig.as_ref().unwrap().bones;
    assert_eq!(bones.len(), 3);
    let parent = bones[1].name.clone();
    let child = bones[2].name.clone();
    ferracotta_core::rig::apply(&mut expected, &Change::Parent { bone: child, parent: parent.clone() }).unwrap();
    for a in [A::Gesture(G::Move), A::Select(2), A::Gesture(G::Reparent), A::Select(1)] {
        click(w, act(a));
    }
    assert_eq!(*blueprint(w, actor), expected);
    click(w, act(A::Select(1)));
    click(w, act(A::Remove));
    assert_eq!(*blueprint(w, actor), expected);
    click(w, act(A::Confirm));
    let mut removed = expected.clone();
    ferracotta_core::rig::apply(&mut removed, &Change::Remove { bone: parent }).unwrap();
    assert_eq!(*blueprint(w, actor), removed);
    click(w, Act::UndoEdit);
    assert_eq!(*blueprint(w, actor), expected);
    for a in [A::Mode(M::Clips), A::Record, A::Extend, A::Record, A::StepKey(false)] {
        click(w, act(a));
    }
    let original = blueprint(w, actor).clone();
    assert_eq!(original.design.rig.as_ref().unwrap().animations[0].keys.len(), 2);
    let rig = &w.resource::<StudioState>().tools.rig;
    assert_eq!(rig.seconds, 0.);
    let mut remaining = original.clone();
    let change = Change::DeleteKey { name: rig.clip_name.clone(), time: rig.seconds };
    ferracotta_core::rig::apply(&mut remaining, &change).unwrap();
    assert_eq!(remaining.design.rig.as_ref().unwrap().animations[0].keys.len(), 1);
    click(w, act(A::EraseKey));
    assert_eq!(*blueprint(w, actor), remaining);
    click(w, Act::UndoEdit);
    assert_eq!(*blueprint(w, actor), original);
}
