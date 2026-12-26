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

#[test]
fn mouse_grows_siblings_bends_by_wheel_and_ring_and_paints_without_changing_pigment() {
    let (mut app, win, actor, _) = pointer_fixture();
    let w = app.world_mut();
    w.init_resource::<Time<Real>>();
    w.init_resource::<Messages<MouseMotion>>();
    w.init_resource::<Messages<MouseWheel>>();
    let input = w.register_system(crate::editor::ui::input);
    let viewport = w.register_system(handle_viewport_sculpt_and_snap);
    let orbit = w.register_system(update_orbit_camera_and_wheel_sculpt);
    let update = w.register_system(rigging::update);
    let step = |w: &mut World, p: Vec2, pressed: bool| {
        let cells = items(w, actor, Vec2::new(1280., 760.));
        w.resource_mut::<Hud>().items = cells;
        pointer(w, win, p, pressed);
        w.run_system(input).unwrap();
        w.run_system(viewport).unwrap();
        w.run_system(orbit).unwrap();
        w.run_system(update).unwrap();
    };
    let click = |w: &mut World, action: Act| {
        let cells = items(w, actor, Vec2::new(1280., 760.));
        let at = cells
            .iter()
            .find(|c| c.action.as_ref() == Some(&action))
            .unwrap_or_else(|| panic!("missing {action:?}"))
            .rect
            .center();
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
    assert!(blueprint(w, actor).design.source.as_ref().unwrap().vertices.len() < n);
    click(w, Act::UndoEdit);
    assert_eq!(blueprint(w, actor).design.source.as_ref().unwrap().vertices.len(), n);
    click(w, act(A::Toggle));
    assert!(rigging::overlay(w.resource::<StudioState>()).is_none());
    assert_eq!(w.get::<CreatureAnimationDriver>(actor).unwrap().paused, paused);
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
            (M::Weights, G::Move),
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
