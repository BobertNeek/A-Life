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

