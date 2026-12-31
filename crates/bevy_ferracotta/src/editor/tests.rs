use super::*;
use bevy::input::{mouse::MouseScrollUnit, touch::TouchPhase};

pub(super) fn wheel(window: Entity, unit: MouseScrollUnit, y: f32) -> MouseWheel {
    MouseWheel { window, unit, y, x: 0., phase: TouchPhase::Moved }
}

pub(super) struct Temp(pub PathBuf);
impl Temp {
    pub(super) fn new() -> Result<Self, String> {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("ferracotta-test-{}-{id}", std::process::id()));
        std::fs::create_dir_all(&p).map_err(|e| e.to_string())?;
        Ok(Self(p))
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Resource)]
struct TestLibrary(Temp);
impl Drop for TestLibrary {
    fn drop(&mut self) {
        let dir = self.0 .0.join("Parts");
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                if entry.path().extension().is_some_and(|e| e == "fpart") {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
            let _ = std::fs::remove_dir(dir);
        }
    }
}

// The editor now installs its runtime. Give it real asset storage for
// material registration while keeping these tests free of graphics devices.
pub(super) fn test_app() -> App {
    let mut app = App::new();
    app.add_plugins((bevy::app::TaskPoolPlugin::default(), bevy::asset::AssetPlugin::default())).init_asset::<Shader>();
    app
}

// Run the actual picking system without generating desktop input.
pub(super) fn pointer_fixture() -> (App, Entity, Entity, Vec2) {
    let mut app = test_app();
    app.add_plugins(FerracottaEditorPlugin::default());
    let world = app.world_mut();
    let temp = Temp::new().unwrap();
    world.resource_mut::<StudioState>().save_path = temp.0.join("test.json");
    world.insert_resource(TestLibrary(temp));
    world.init_resource::<Assets<Mesh>>();
    world.init_resource::<ButtonInput<MouseButton>>();
    world.init_resource::<ButtonInput<KeyCode>>();
    world.insert_resource(CreaturePartRegistry::starter());
    let mut camera = Camera::default();
    camera.computed.target_info =
        Some(bevy::camera::RenderTargetInfo { physical_size: UVec2::new(1280, 760), scale_factor: 1. });
    camera.computed.clip_from_view = bevy::math::proj::perspective_infinite_reverse(0.8, 1280. / 760., 0.1);
    let view = GlobalTransform::from(Transform::from_xyz(0., 0.7, -3.).looking_at(Vec3::Y * 0.7, Vec3::Y));
    let bp = CreatureBlueprint::preset_biped();
    let driver = CreatureAnimationDriver::default();
    let pose = solve_creature_pose(&bp, driver.activity, driver.time_sec, driver.speed, 0.);
    let p = crate::runtime::visual_transform(&driver, &pose).transform_point(Vec3::from_array(pose.limbs[0].joints[1]));
    let joint = camera.world_to_viewport(&view, p).unwrap();
    let window = world.spawn(Window { resolution: (1280, 760).into(), ..default() }).id();
    world.spawn((camera, view.compute_transform(), view, StudioCamera));
    let actor = world.spawn((StudioCreatureRoot, CreatureBlueprintComponent::new(bp), driver)).id();
    (app, window, actor, joint)
}
pub(super) fn pointer(world: &mut World, window: Entity, p: Vec2, down: bool) {
    world.get_mut::<Window>(window).unwrap().set_cursor_position(Some(p));
    let mut buttons = world.resource_mut::<ButtonInput<MouseButton>>();
    buttons.clear();
    if down {
        buttons.press(MouseButton::Left);
    } else {
        buttons.release(MouseButton::Left);
    }
}
#[test]
fn palette_release_on_body_places_exactly_one_part_and_honors_single_side() {
    let (mut app, win, actor, _) = pointer_fixture();
    let w = app.world_mut();
    let sys = w.register_system(handle_viewport_sculpt_and_snap);
    let before = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.attachments.len();
    let mut state = w.resource_mut::<StudioState>();
    state.placing_part_id = Some("eye-round".into());
    state.tools.pair = false;
    state.tools.palette_start = Some(Vec2::splat(100.));
    state.tools.over_ui = true;
    pointer(w, win, Vec2::splat(100.), true);
    w.run_system(sys).unwrap();
    w.resource_mut::<StudioState>().tools.over_ui = false;
    let p = Vec2::new(665., 260.);
    pointer(w, win, p, true);
    w.run_system(sys).unwrap();
    assert!(w.resource::<StudioState>().hover_snap.is_some());
    pointer(w, win, p, false);
    w.run_system(sys).unwrap();
    let bp = &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint;
    assert_eq!(bp.attachments.len(), before + 1);
    assert_eq!(bp.attachments.last().unwrap().symmetry, SymmetryMode::Single);
    assert_eq!(w.resource::<StudioHistory>().undo_stack.len(), 1);
    bp.validate().unwrap();
}
#[test]
fn undo_across_form_switch_restores_every_form() {
    let (mut app, _, actor, _) = pointer_fixture();
    let w = app.world_mut();
    let mut state = w.remove_resource::<StudioState>().unwrap();
    let mut bank = w.remove_resource::<StudioFormBank>().unwrap();
    let mut bp = w.get::<CreatureBlueprintComponent>(actor).unwrap().clone();
    let before = bank.clone();
    let mut driver = CreatureAnimationDriver::default();
    let mut history = StudioHistory::default();
    for action in [
        StudioAction::SwitchForm(CreatureFormId::Baby),
        StudioAction::PickSwatch([15, 30, 55]),
        StudioAction::SwitchForm(CreatureFormId::AdultMale),
        StudioAction::AutoGenAllForms,
        StudioAction::UndoEdit,
    ] {
        apply_studio_action(&action, &mut state, &mut bank, &mut history, &mut bp, &mut driver);
    }
    assert_eq!(bank.baby.coat.primary_rgb, [15, 30, 55]);
    assert_eq!(bank.male, before.male);
    apply_studio_action(&StudioAction::UndoEdit, &mut state, &mut bank, &mut history, &mut bp, &mut driver);
    assert_eq!(bp.blueprint, before.baby);
    assert_eq!(bank.active_form, CreatureFormId::Baby);
    apply_studio_action(&StudioAction::RedoEdit, &mut state, &mut bank, &mut history, &mut bp, &mut driver);
    assert_eq!(bank.baby.coat.primary_rgb, [15, 30, 55]);
}

#[test]
fn move_edits_arms_legs_and_head_shape_directly_while_background_scroll_zooms() {
    let (mut app, win, actor, joint) = pointer_fixture();
    let w = app.world_mut();
    w.init_resource::<Time<Real>>();
    w.init_resource::<Messages<MouseMotion>>();
    w.init_resource::<Messages<MouseWheel>>();
    let input = w.register_system(handle_viewport_sculpt_and_snap.pipe(update_orbit_camera_and_wheel_sculpt));
    assert_eq!(w.resource::<StudioState>().tools.edit, Tool::Move);

    // Scrolling over empty background zooms the camera without altering the creature.
    let baseline = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    pointer(w, win, Vec2::new(980., 360.), false);
    let dist = w.resource::<StudioOrbitCamera>().distance;
    w.write_message(wheel(win, MouseScrollUnit::Line, 1.));
    w.run_system(input).unwrap();
    assert!(w.resource::<StudioOrbitCamera>().distance < dist);
    assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint, baseline);

    // Dragging an arm joint directly in default Move poses the limb.
    for (delta, held) in [(0., true), (16., true), (30., false)] {
        pointer(w, win, joint + Vec2::Y * delta, held);
        w.run_system(input).unwrap();
    }
    let after_arm = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    assert_ne!(after_arm, baseline, "dragging a limb joint in Move should pose the limb");
    assert_eq!(w.resource_mut::<StudioHistory>().undo(after_arm), Some(baseline.clone()));
    w.get_mut::<CreatureBlueprintComponent>(actor).unwrap().blueprint = baseline.clone();

    // Dragging a leg joint directly in default Move poses the leg too.
    let leg_px = {
        let bp = &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint;
        let driver = w.get::<CreatureAnimationDriver>(actor).unwrap();
        let pose = solve_creature_pose(bp, driver.activity, driver.time_sec, driver.speed, 0.);
        let visual = crate::runtime::visual_transform(driver, &pose);
        let leg = pose.limbs.iter().find(|l| l.role == ferracotta_core::PartRole::LocomotionLimb).unwrap();
        let (camera, view) = w.query_filtered::<(&Camera, &GlobalTransform), With<StudioCamera>>().single(w).unwrap();
        camera.world_to_viewport(view, visual.transform_point(Vec3::from_array(leg.joints[1]))).unwrap()
    };
    for (delta, held) in [(0., true), (14., true), (26., false)] {
        pointer(w, win, leg_px + Vec2::X * delta, held);
        w.run_system(input).unwrap();
    }
    let after_leg = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    assert_ne!(after_leg, baseline, "dragging a leg joint in Move should pose the leg");
    w.resource_mut::<StudioHistory>().undo_stack.clear();
    w.get_mut::<CreatureBlueprintComponent>(actor).unwrap().blueprint = baseline.clone();

    // Clicking the head spine node in default Move selects it and exposes width/height/depth sizing grips.
    let head_px = {
        let bp = &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint;
        let driver = w.get::<CreatureAnimationDriver>(actor).unwrap();
        let pose = solve_creature_pose(bp, driver.activity, driver.time_sec, driver.speed, 0.);
        let visual = crate::runtime::visual_transform(driver, &pose);
        let BodyCore::SdfSpine { nodes, .. } = &bp.core else { panic!("expected spine") };
        let head = nodes.last().unwrap().position;
        let (camera, view) = w.query_filtered::<(&Camera, &GlobalTransform), With<StudioCamera>>().single(w).unwrap();
        camera.world_to_viewport(view, visual.transform_point(Vec3::from_array(head))).unwrap()
    };
    for held in [false, true, false] {
        pointer(w, win, head_px, held);
        w.run_system(input).unwrap();
    }
    assert_eq!(w.resource::<StudioState>().selected_node, Some(4), "clicking the head should select its spine node");
    let before_radius = match &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.core {
        BodyCore::SdfSpine { nodes, .. } => nodes[4].radius,
        _ => panic!(),
    };
    pointer(w, win, head_px, false);
    w.write_message(wheel(win, MouseScrollUnit::Line, 1.));
    w.run_system(input).unwrap();
    let after_radius = match &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.core {
        BodyCore::SdfSpine { nodes, .. } => nodes[4].radius,
        _ => panic!(),
    };
    assert!(after_radius > before_radius, "scrolling on the head should resize its shape");
}

#[test]
fn torso_lift_extends_supporting_legs_and_preserves_the_floor() {
    let (mut app, win, actor, _) = pointer_fixture();
    let w = app.world_mut();
    let sys = w.register_system(handle_viewport_sculpt_and_snap);
    w.resource_mut::<StudioState>().select_tool(StudioTool::Body);
    let bp = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    let p = Vec2::new(655., 361.);
    pointer(w, win, p, true);
    w.run_system(sys).unwrap();
    let state = w.resource::<StudioState>();
    assert!(
        state.tools.drag.is_some(),
        "could not grab the torso at {p:?}: {:?} {:?}",
        state.tools.help,
        state.hovered_attachment
    );
    for dy in [-16., -32., -53.] {
        pointer(w, win, p + Vec2::Y * dy, true);
        w.run_system(sys).unwrap();
    }
    pointer(w, win, p - Vec2::Y * 53., false);
    w.run_system(sys).unwrap();
    let new = &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint;
    let support = |blueprint: &CreatureBlueprint| {
        let pose = solve_creature_pose(blueprint, AnimationActivity::Idle, 0., 0., 0.);
        let leg = pose.limbs.iter().find(|l| l.attachment_id == 5).unwrap();
        (leg.joints[0][1] + pose.root_y_offset, leg.joints.last().unwrap()[1] + pose.root_y_offset)
    };
    let ((hip, foot), (raised, planted)) = (support(&bp), support(new));
    assert!(raised > hip + 0.04);
    assert!((foot - planted).abs() < 0.018);
    assert_eq!(w.resource::<StudioHistory>().undo_stack.len(), 1);
    new.validate().unwrap();
}

#[test]
fn confirm_autogen_keyboard_and_active_form_regeneration() {
    let (mut app, _, actor, _) = pointer_fixture();
    app.add_message::<bevy::input::keyboard::KeyboardInput>();
    let w = app.world_mut();
    let sys = w.register_system(handle_keyboard_shortcuts);
    let actor_bp = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    w.resource_mut::<StudioFormBank>().load_from_blueprint(actor_bp);
    let initial_bank = w.resource::<StudioFormBank>().clone();

    let run = |w: &mut World, action: StudioAction| {
        let mut state = w.remove_resource::<StudioState>().unwrap();
        let mut bank = w.remove_resource::<StudioFormBank>().unwrap();
        let mut history = w.remove_resource::<StudioHistory>().unwrap();
        let mut bp = w.get::<CreatureBlueprintComponent>(actor).unwrap().clone();
        let mut driver = w.get::<CreatureAnimationDriver>(actor).unwrap().clone();
        apply_studio_action(&action, &mut state, &mut bank, &mut history, &mut bp, &mut driver);
        *w.get_mut::<CreatureBlueprintComponent>(actor).unwrap() = bp;
        *w.get_mut::<CreatureAnimationDriver>(actor).unwrap() = driver;
        w.insert_resource(state);
        w.insert_resource(bank);
        w.insert_resource(history);
    };

    // Switch to AdultMale and edit both color and a part scale.
    run(w, StudioAction::SwitchForm(CreatureFormId::AdultMale));
    run(w, StudioAction::SelectPaintChannel(PaintChannel::Primary));
    run(w, StudioAction::PickSwatch([18, 92, 140]));
    {
        let mut bp = w.get_mut::<CreatureBlueprintComponent>(actor).unwrap();
        bp.blueprint.attachments[0].scale = bp.blueprint.attachments[0].scale.map(|s| s * 1.2);
    }
    let edited_male = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    let before_prompt = {
        let mut snap = w.resource::<StudioFormBank>().clone();
        snap.store_current(&edited_male);
        snap
    };

    // Open prompt, then cancel with Escape: nothing overwritten.
    run(w, StudioAction::Tool(ToolCommand::PromptAutoGen));
    assert!(w.resource::<StudioState>().tools.confirm_autogen);
    w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::Escape);
    w.run_system(sys).unwrap();
    w.resource_mut::<ButtonInput<KeyCode>>().reset(KeyCode::Escape);
    assert!(!w.resource::<StudioState>().tools.confirm_autogen);
    assert_eq!(w.resource::<StudioFormBank>().female, initial_bank.female);

    // Reopen prompt, stray hotkey is blocked, then confirm with Enter.
    run(w, StudioAction::Tool(ToolCommand::PromptAutoGen));
    w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyG);
    w.run_system(sys).unwrap();
    w.resource_mut::<ButtonInput<KeyCode>>().reset(KeyCode::KeyG);
    assert!(w.resource::<StudioState>().tools.confirm_autogen);
    assert!(!w.resource::<StudioState>().tools.gallery);

    w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::Enter);
    w.run_system(sys).unwrap();
    w.resource_mut::<ButtonInput<KeyCode>>().reset(KeyCode::Enter);
    assert!(!w.resource::<StudioState>().tools.confirm_autogen);

    let after = w.resource::<StudioFormBank>();
    assert_eq!(after.active_form, CreatureFormId::AdultMale);
    assert_eq!(after.male, edited_male);
    assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint, edited_male);
    let expected_female = edited_male.base_adult_from_form(CreatureFormId::AdultMale);
    assert_eq!(after.female, expected_female);
    assert_eq!(after.baby, expected_female.generate_form(CreatureFormId::Baby));
    assert_eq!(after.pregnant, expected_female.generate_form(CreatureFormId::Pregnant));
    assert_eq!(after.elder, expected_female.generate_form(CreatureFormId::Elder));

    // One undo restores every other form and keeps the edited active form open.
    run(w, StudioAction::UndoEdit);
    let undone = w.resource::<StudioFormBank>();
    assert_eq!(undone.active_form, CreatureFormId::AdultMale);
    assert_eq!(undone.baby, before_prompt.baby);
    assert_eq!(undone.female, before_prompt.female);
    assert_eq!(undone.pregnant, before_prompt.pregnant);
    assert_eq!(undone.elder, before_prompt.elder);
    assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint, edited_male);
}
