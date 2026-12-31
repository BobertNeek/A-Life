use super::*;
use crate::editor::tests::{pointer, pointer_fixture, wheel};
use bevy::input::mouse::MouseScrollUnit;

fn blueprint(world: &World, actor: Entity) -> &CreatureBlueprint {
    &world.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint
}

fn joint_pixel(world: &mut World, actor: Entity, index: usize) -> Vec2 {
    let mut cameras = world.query::<(&Camera, &GlobalTransform)>();
    let (camera, view) = cameras.single(world).unwrap();
    let (bp, driver) = (blueprint(world, actor), world.get::<CreatureAnimationDriver>(actor).unwrap());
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

struct RigHarness {
    app: App,
    win: Entity,
    actor: Entity,
    input: bevy::ecs::system::SystemId,
    viewport: bevy::ecs::system::SystemId,
    orbit: bevy::ecs::system::SystemId,
    update: bevy::ecs::system::SystemId,
}

impl RigHarness {
    fn new() -> Self {
        let (mut app, win, actor, _) = pointer_fixture();
        let w = app.world_mut();
        w.init_resource::<Time<Real>>();
        w.init_resource::<Messages<MouseMotion>>();
        w.init_resource::<Messages<MouseWheel>>();
        let input = w.register_system(crate::editor::ui::input);
        let viewport = w.register_system(handle_viewport_sculpt_and_snap);
        let orbit = w.register_system(update_orbit_camera_and_wheel_sculpt);
        let update = w.register_system(rigging::update);
        Self { app, win, actor, input, viewport, orbit, update }
    }
    fn w(&mut self) -> &mut World {
        self.app.world_mut()
    }
    fn bp(&self) -> &CreatureBlueprint {
        blueprint(self.app.world(), self.actor)
    }
    fn step(&mut self, p: Vec2, pressed: bool) {
        let (win, actor) = (self.win, self.actor);
        let cells = items(self.app.world(), actor, Vec2::new(1280., 760.));
        let w = self.app.world_mut();
        w.resource_mut::<Hud>().items = cells;
        pointer(w, win, p, pressed);
        w.run_system(self.input).unwrap();
        w.run_system(self.viewport).unwrap();
        w.run_system(self.orbit).unwrap();
        if !w.resource::<StudioState>().tools.rig.working() {
            w.run_system(self.update).unwrap();
        }
    }
    fn tap(&mut self, p: Vec2) {
        self.step(p, true);
        self.step(p, false);
    }
    fn drag(&mut self, start: Vec2, end: Vec2) {
        self.step(start, true);
        self.step(end, true);
        self.step(end, false);
    }
    fn click(&mut self, action: Act) {
        let cells = items(self.app.world(), self.actor, Vec2::new(1280., 760.));
        let at = cells
            .iter()
            .find(|c| c.action.as_ref() == Some(&action))
            .unwrap_or_else(|| panic!("missing {action:?}"))
            .rect
            .center();
        self.tap(at);
    }
    fn scroll(&mut self, p: Vec2, lines: f32) {
        let win = self.win;
        self.w().write_message(wheel(win, MouseScrollUnit::Line, lines));
        self.step(p, false);
    }
    fn joint_px(&mut self, index: usize) -> Vec2 {
        let actor = self.actor;
        joint_pixel(self.w(), actor, index)
    }
    fn finish_pending(&mut self) {
        let start = std::time::Instant::now();
        while self.app.world().resource::<StudioState>().tools.rig.working() {
            assert!(start.elapsed().as_secs() < 60, "the small rebuild did not finish");
            std::thread::sleep(std::time::Duration::from_millis(1));
            self.app.world_mut().run_system(self.update).unwrap();
        }
    }
}

#[test]
fn mouse_grows_siblings_bends_by_wheel_and_ring_and_paints_without_changing_pigment() {
    let mut h = RigHarness::new();
    let original = h.bp().clone();
    let paused = h.app.world().get::<CreatureAnimationDriver>(h.actor).unwrap().paused;
    h.click(act(A::Toggle));
    h.click(act(A::New(Primitive::Ball)));
    assert_eq!(*h.bp(), original);
    h.click(act(A::Confirm));
    let p = h.joint_px(0);
    h.click(act(A::Gesture(G::Grow)));
    for dx in [-155., 155.] {
        h.drag(p, p + Vec2::new(dx, -94.));
    }
    let rig = h.bp().design.rig.as_ref().unwrap();
    assert_eq!(rig.bones.len(), 3);
    assert_eq!((rig.bones[1].parent, rig.bones[2].parent), (Some(0), Some(0)));
    let before = h.bp().clone();
    h.click(act(A::Gesture(G::Move)));
    let joint = h.joint_px(2);
    h.drag(joint, joint + Vec2::X * 24.);
    assert_ne!(h.bp().design.source, before.design.source);
    h.click(Act::UndoEdit);
    h.click(act(A::Carry(false)));
    h.drag(joint, joint + Vec2::X * 24.);
    assert_eq!(h.bp().design.source, before.design.source);
    assert_ne!(h.bp().design.rig, before.design.rig);
    h.click(Act::UndoEdit);
    h.click(act(A::Mode(M::Pose)));
    let q = h.joint_px(1);
    let zoom = h.app.world().resource::<StudioOrbitCamera>().distance;
    for _ in 0..2 {
        h.scroll(q, 1.);
    }
    let bends = |h: &RigHarness| h.bp().design.rig.as_ref().unwrap().bones.iter().map(|b| b.flex).collect::<Vec<_>>();
    assert_eq!(bends(&h), vec![[0.; 3], [0., 0., 10.], [0.; 3]]);
    assert_eq!(h.app.world().resource::<StudioOrbitCamera>().distance, zoom);
    h.click(Act::UndoEdit);
    assert_eq!(*h.bp(), before);
    h.click(act(A::Orient(true)));
    h.scroll(q, 1.);
    assert_eq!(h.bp().design.rig.as_ref().unwrap().bones[1].axes, [0., 0., 5.]);
    assert_eq!(bends(&h), vec![[0.; 3]; 3]);
    assert_eq!(h.app.world().get::<CreatureAnimationDriver>(h.actor).unwrap().grip, 0.);
    h.click(Act::UndoEdit);
    assert_eq!(*h.bp(), before);
    h.click(act(A::Orient(false)));
    h.click(act(A::Axis(0)));
    h.drag(q + Vec2::X * 66., q - Vec2::Y * 66.);
    assert_eq!(bends(&h), vec![[0.; 3], [90., 0., 0.], [0.; 3]]);
    h.scroll(p + Vec2::new(0., -170.), -1.);
    assert!(h.app.world().resource::<StudioOrbitCamera>().distance > zoom);
    assert_eq!(bends(&h)[1], [90., 0., 0.]);
    h.click(act(A::Show(rigging::Visibility::Hidden)));
    let zoom = h.app.world().resource::<StudioOrbitCamera>().distance;
    h.scroll(q, 1.);
    assert!(h.app.world().resource::<StudioOrbitCamera>().distance < zoom);
    assert_eq!(bends(&h)[1], [90., 0., 0.]);
    h.click(act(A::Show(rigging::Visibility::All)));
    h.click(act(A::Mode(M::Weights)));
    let src = before.design.source.as_ref().unwrap();
    let overlay = rigging::overlay(h.app.world().resource::<StudioState>()).unwrap();
    assert_ne!(overlay.design.source.as_ref().unwrap().colors, src.colors);
    let skin = h.bp().design.rig.as_ref().unwrap().skin.clone();
    h.tap(p);
    assert_ne!(h.bp().design.rig.as_ref().unwrap().skin, skin);
    assert_eq!(h.bp().design.source.as_ref().unwrap().colors, src.colors);
    h.bp().validate().unwrap();
    for a in [A::Mode(M::Finish), A::Mask(rigging::Scope::All), A::Material(Some(SurfaceTexture::Bark)), A::Apply] {
        h.click(act(a));
    }
    assert!(h.bp().design.rig.as_ref().unwrap().surfaces.iter().all(|m| *m == Some(SurfaceTexture::Bark)));
    for a in [A::Mode(M::Clips), A::Record, A::Extend, A::Record] {
        h.click(act(a));
    }
    let clip = &h.bp().design.rig.as_ref().unwrap().animations[0];
    assert_eq!((clip.keys.len(), clip.eyelids), (2, false));
    for size in [Vec2::new(1280., 760.), Vec2::new(1920., 1080.)] {
        let controls = items(h.app.world(), h.actor, size);
        let next = controls.iter().find(|c| c.action == Some(act(A::StepKey(true)))).unwrap();
        let tooltip = Vec2::new(135., 34.) * scale(size);
        let origin = tip_origin(size, next.rect.center(), tooltip, &controls);
        let bounds = Rect::from_corners(origin, origin + tooltip);
        assert!(origin.x > size.x * 0.5 && bounds.max.x < next.rect.min.x);
        assert!(!controls.iter().any(|c| c.action.is_some() && !bounds.intersect(c.rect).is_empty()));
    }
    h.click(act(A::Eyelids));
    assert!(h.bp().design.rig.as_ref().unwrap().animations[0].eyelids);
    h.click(act(A::Eyelids));
    assert!(!h.bp().design.rig.as_ref().unwrap().animations[0].eyelids);
    h.click(act(A::Walk));
    assert!(h.bp().design.rig.as_ref().unwrap().animations[0].walk);
    h.click(act(A::Greet));
    let clip = &h.bp().design.rig.as_ref().unwrap().animations[0];
    assert!(clip.greet && !clip.walk && !clip.eyelids);
    h.click(act(A::Greet));
    assert!(!h.bp().design.rig.as_ref().unwrap().animations[0].greet);
    h.click(act(A::StepKey(false)));
    assert_eq!(h.app.world().get::<crate::runtime::RigPlayback>(h.actor).unwrap().seconds, 0.);
    h.click(act(A::LoadPose));
    assert!(h.app.world().get::<crate::runtime::RigPlayback>(h.actor).is_none());
    for a in [
        A::Mode(M::Mesh),
        A::Gesture(G::Place(Primitive::Rod)),
        A::Transform(1),
        A::Slide(F::Stretch(0)),
        A::Transform(2),
        A::Center,
    ] {
        h.click(act(a));
    }
    let n = h.bp().design.source.as_ref().unwrap().vertices.len();
    for a in [A::Mode(M::Reduce), A::Apply, A::Confirm] {
        h.click(act(a));
    }
    h.finish_pending();
    assert!(h.bp().design.source.as_ref().unwrap().vertices.len() < n);
    h.click(Act::UndoEdit);
    assert_eq!(h.bp().design.source.as_ref().unwrap().vertices.len(), n);
    h.click(act(A::Toggle));
    assert!(rigging::overlay(h.app.world().resource::<StudioState>()).is_none());
    assert_eq!(h.app.world().get::<CreatureAnimationDriver>(h.actor).unwrap().paused, paused);
}

#[test]
fn whole_piece_preview_and_click_rebind_a_small_ornament_without_painting_the_body() {
    let mut h = RigHarness::new();
    for a in [A::Toggle, A::New(Primitive::Ball), A::Confirm, A::Gesture(G::Grow)] {
        h.click(act(a));
    }
    let p = h.joint_px(0);
    h.drag(p, p + Vec2::new(155., -94.));
    for a in [A::Select(0), A::Mode(M::Mesh)] {
        h.click(act(a));
    }
    let first = h.bp().design.source.as_ref().unwrap().vertices.len();
    h.click(act(A::Gesture(G::Place(Primitive::Ball))));
    h.tap(p);
    for a in [A::Mode(M::Weights), A::Select(1), A::WholePiece] {
        h.click(act(a));
    }
    let old = h.bp().clone();
    h.step(p, false);
    let state = h.app.world().resource::<StudioState>();
    let (points, joints) = state.tools.rig.brush_area().unwrap();
    assert_eq!(points, old.design.source.as_ref().unwrap().vertices.len() - first);
    assert_eq!(joints, &[0]);
    let colors = &rigging::overlay(state).unwrap().design.source.as_ref().unwrap().colors;
    assert!(colors[..first].iter().all(|&c| c == [66, 73, 78]) && colors[first..].iter().all(|&c| c != [66, 73, 78]));
    assert_eq!(h.bp(), &old);
    h.drag(p, p + Vec2::X * 49.);
    let after = h.bp().clone();
    let skin = &after.design.rig.as_ref().unwrap().skin;
    assert_eq!(skin[..first], old.design.rig.as_ref().unwrap().skin[..first]);
    assert!(skin[first..].iter().all(|w| w.influence(1) == 1.));
    assert_eq!(old.design.source, after.design.source);
    h.click(Act::UndoEdit);
    assert_eq!(h.bp(), &old);
    h.click(Act::RedoEdit);
    assert_eq!(h.bp(), &after);
    h.click(act(A::Point));
    h.step(p, false);
    assert_eq!(h.app.world().resource::<StudioState>().tools.rig.brush_area().unwrap().0, 1);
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
            (state.active_tab, state.tools.rig.open) = (tab, rig);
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
    let mut h = RigHarness::new();
    let actor = h.actor;
    let menu = Arc::new(
        game::Menu::new(StudioRules::default(), Vec::new(), Some(h.app.world().resource::<CreaturePartRegistry>()))
            .unwrap(),
    );
    h.w().resource_mut::<StudioState>().tools.shelf.game = Some(menu.clone());
    let mut bank = StudioFormBank::new(h.bp().clone());
    bank.active_form = CreatureFormId::Baby;
    h.w().get_mut::<CreatureBlueprintComponent>(actor).unwrap().blueprint = bank.baby.clone();
    h.w().insert_resource(bank);
    let checked = |h: &mut RigHarness, action: Act| {
        assert!(menu.allows(&action), "{action:?} disallowed");
        h.click(action);
    };
    for a in [act(A::Toggle), act(A::Bind(true)), act(A::Confirm)] {
        checked(&mut h, a);
    }
    let baby = h.bp().clone();
    assert!(baby.design.rig.is_some() && !baby.attachments.is_empty());
    assert!(h.app.world().resource::<StudioFormBank>().female.design.rig.is_none());
    checked(&mut h, tool(Cmd::PromptAutoGen));
    checked(&mut h, Act::AutoGenAllForms);
    let bank = h.app.world().resource::<StudioFormBank>();
    assert_eq!((bank.active_form, &bank.baby), (CreatureFormId::Baby, &baby));
    for form in CreatureFormId::ALL {
        let stage = bank.get_form(form);
        assert_eq!(stage.design.rig, baby.design.rig);
        stage.validate().unwrap();
    }
    bank.pack_for_save().validate().unwrap();
    checked(&mut h, Act::UndoEdit);
    assert!(h.app.world().resource::<StudioFormBank>().female.design.rig.is_none());
    assert_eq!(h.bp(), &baby);
    checked(&mut h, Act::RedoEdit);
    assert!(h.app.world().resource::<StudioFormBank>().female.design.rig.is_some());
}
