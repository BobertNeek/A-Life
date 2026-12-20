use super::*;

#[derive(Resource)]
struct TestLibrary(blender::Temp);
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

// Run the actual picking system without generating desktop input.
pub(super) fn pointer_fixture() -> (App, Entity, Entity, Vec2) {
    let mut app = App::new();
    app.add_plugins(bevy::app::TaskPoolPlugin::default()).add_plugins(FerracottaEditorPlugin::default());
    let world = app.world_mut();
    let temp = blender::Temp::new().unwrap();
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
    world.spawn((camera, view, StudioCamera));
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
fn alt_drag_copies_an_arm_and_drag_back_to_catalog_deletes_just_the_copy() {
    let (mut app, win, actor, joint) = pointer_fixture();
    let w = app.world_mut();
    let sys = w.register_system(handle_viewport_sculpt_and_snap);
    let before = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::AltLeft);
    pointer(w, win, joint, true);
    w.run_system(sys).unwrap();
    assert_eq!(w.resource::<StudioState>().dragging_attachment, Some(4));
    pointer(w, win, joint + Vec2::X * 16., true);
    w.run_system(sys).unwrap();
    assert_eq!(
        w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.attachments.len(),
        before.attachments.len() + 1
    );
    w.resource_mut::<StudioState>().tools.over_ui = true;
    pointer(w, win, Vec2::new(100., 356.), false);
    w.run_system(sys).unwrap();
    assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint, before);
}
#[test]
fn a_failed_transplant_changes_neither_the_document_nor_undo() {
    let mut before = CreatureBlueprint::preset_biped();
    let arm = before.attachments.iter_mut().find(|a| a.id == 4).unwrap().limb_chain.as_mut().unwrap();
    arm.segments.push(arm.segments[0]);
    arm.segments.push(arm.segments[0]);
    let mut comp = CreatureBlueprintComponent::new(before.clone());
    let mut history = StudioHistory::default();
    let res = topology::commit(&mut comp, &mut history, |bp| {
        topology::transplant(
            bp,
            topology::Section { id: 4, index: 1, start: Vec2::ZERO },
            AttachmentAnchor::LimbJoint {
                parent_attachment_id: 5,
                segment_index: 1,
                t: 1.,
                radial_dir: [0., 1., 0.],
                parent_mirrored: false,
            },
        )
    });
    assert!(res.is_err());
    assert_eq!(comp.blueprint, before);
    assert!(history.undo_stack.is_empty());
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
fn drag_one_side_preserves_the_other_arm_and_follows_its_ornaments() {
    let (mut app, win, actor, joint) = pointer_fixture();
    let w = app.world_mut();
    let sys = w.register_system(handle_viewport_sculpt_and_snap);
    let mut original = CreatureBlueprint::preset_biped();
    let mut horn = original.attachments[1].clone();
    horn.id = original.next_attachment_id();
    horn.anchor = AttachmentAnchor::LimbJoint {
        parent_attachment_id: 4,
        segment_index: 1,
        t: 0.68,
        radial_dir: [1., 0., 0.],
        parent_mirrored: false,
    };
    original.attachments.push(horn.clone());
    horn.id = original.next_attachment_id();
    horn.symmetry = SymmetryMode::Single;
    if let AttachmentAnchor::LimbJoint { parent_mirrored, .. } = &mut horn.anchor {
        *parent_mirrored = true;
    }
    original.attachments.push(horn.clone());
    original.validate().unwrap();
    w.get_mut::<CreatureBlueprintComponent>(actor).unwrap().blueprint = original.clone();
    w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyA);
    pointer(w, win, joint, true);
    w.run_system(sys).unwrap();
    assert_eq!(w.resource::<StudioState>().dragging_attachment, Some(4));
    let p = Vec2::new(618., 342.);
    pointer(w, win, p, true);
    w.run_system(sys).unwrap();
    pointer(w, win, p, false);
    w.run_system(sys).unwrap();
    let bp = &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint;
    bp.validate().unwrap();
    let arms: Vec<_> = bp.attachments.iter().filter(|a| a.part_id == "arm-grabber").collect();
    assert_eq!(arms.len(), 2);
    assert!(arms.iter().all(|a| a.symmetry == SymmetryMode::Single));
    let other = arms.iter().find(|a| a.id != 4).unwrap().id;
    let ornaments = |id| {
        bp.attachments
            .iter()
            .filter(
                |a| matches!(a.anchor,AttachmentAnchor::LimbJoint{parent_attachment_id,..} if id==parent_attachment_id),
            )
            .count()
    };
    assert_eq!(ornaments(4), 1);
    assert_eq!(ornaments(other), 2);
    let after = bp.clone();
    assert_eq!(w.resource_mut::<StudioHistory>().undo(after).unwrap(), original);
}

#[test]
fn pulling_a_part_far_off_the_model_deletes_in_one_undo() {
    let (mut app, win, actor, joint) = pointer_fixture();
    let w = app.world_mut();
    let sys = w.register_system(handle_viewport_sculpt_and_snap);
    let before = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    pointer(w, win, joint, true);
    w.run_system(sys).unwrap();
    let clear = Vec2::new(1002., 373.);
    pointer(w, win, clear, true);
    w.run_system(sys).unwrap();
    assert!(w.resource::<StudioState>().tools.trash);
    pointer(w, win, clear, false);
    w.run_system(sys).unwrap();
    let bp = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    assert!(!bp.attachments.iter().any(|p| p.id == 4));
    assert_eq!(w.resource_mut::<StudioHistory>().undo(bp).unwrap(), before);
}

#[test]
fn torso_lift_extends_supporting_legs_and_preserves_the_floor() {
    let (mut app, win, actor, _) = pointer_fixture();
    let w = app.world_mut();
    let sys = w.register_system(handle_viewport_sculpt_and_snap);
    w.resource_mut::<StudioState>().select_tool(StudioTool::Body);
    let bp = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    let p = Vec2::new(673., 379.);
    pointer(w, win, p, true);
    w.run_system(sys).unwrap();
    assert!(w.resource::<StudioState>().tools.drag.is_some(), "could not grab the torso");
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
fn every_gallery_start_has_a_sculptable_spine_and_valid_derived_forms() {
    for i in 0..files::STARTERS.len() {
        let mut bp = files::starter(i);
        assert!(matches!(bp.core, BodyCore::SdfSpine { .. }));
        bp.auto_generate_variants();
        bp.validate().unwrap();
        let mut sculpt = bp.clone();
        topology::spine(&mut sculpt, None, true, true).unwrap();
        sculpt.validate().unwrap();
    }
}
