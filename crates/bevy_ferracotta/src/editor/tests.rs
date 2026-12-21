use super::*;
use bevy::input::{mouse::MouseScrollUnit, touch::TouchPhase};

pub(super) fn wheel(window: Entity, unit: MouseScrollUnit, y: f32) -> MouseWheel {
    MouseWheel { window, unit, y, x: 0., phase: TouchPhase::Moved }
}

#[test]
fn lower_lip_is_selectable_but_only_the_fixed_mouth_accepts_details() {
    let mut app = crate::runtime::runtime_test_app();
    let mut bp = CreatureBlueprint::preset_blank();
    let catalog = ferracotta_core::PartCatalog::starter_library();
    let id = ferracotta_core::topology::place(
        &mut bp,
        catalog.get("mouth-lips").unwrap(),
        None,
        ferracotta_core::AttachmentAnchor::SdfSurface {
            spine_segment: 0,
            t: 0.5,
            radial_dir: [0., 0., -1.],
            embed_depth: 0.01,
        },
        SymmetryMode::Centerline,
    )
    .unwrap();
    app.world_mut().spawn((
        crate::runtime::RenderTier::Near,
        CreatureBlueprintComponent::new(bp),
        CreatureAnimationDriver::default(),
    ));
    app.update();
    let world = app.world_mut();
    let mut selectable = world.query::<(Entity, &CreatureAttachmentMesh)>();
    let mut snap = world.query_filtered::<Entity, SnapSurface>();
    let pieces: Vec<_> = selectable.iter(world).filter(|(_, a)| a.attachment_id == id).map(|(e, _)| e).collect();
    assert_eq!(pieces.len(), 2);
    assert_eq!(snap.iter(world).count(), 1);
    for e in pieces {
        assert_eq!(snap.get(world, e).is_ok(), world.get::<crate::runtime::CreatureJawMesh>(e).is_none());
    }
}

#[test]
fn face_details_only_snap_to_their_matching_features() {
    use ferracotta_core::PartRole::*;
    for id in ["brow-arch", "lash-fan"] {
        assert!(accepts_detail(VisionOrgan, id));
        assert!(!accepts_detail(Mouth, id));
    }
    for id in ["tooth-incisor", "tooth-fang", "tongue-round", "tongue-forked"] {
        assert!(accepts_detail(Mouth, id));
        assert!(!accepts_detail(VisionOrgan, id));
    }
    assert!(!accepts_detail(VisionOrgan, "ear-bear"));
    assert!(!accepts_detail(Mouth, "mouth-lips"));
}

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
fn dropping_each_eye_on_the_other_side_reverses_the_pair_only_in_symmetry_mode() {
    use ferracotta_core::{PartCatalog, PartRole, SdfHit};
    let mut bp = CreatureBlueprint::preset_biped();
    let catalog = PartCatalog::starter_library();
    let head = topology::place(
        &mut bp,
        catalog.get("head-fox").unwrap(),
        None,
        AttachmentAnchor::Cage { u: 1., offset: [0.; 3], normal: [0., 0., -1.] },
        SymmetryMode::Centerline,
    )
    .unwrap();
    let sdf = SpineSdf::from_blueprint(&bp);
    for desc in catalog.iter().filter(|d| d.default_role == PartRole::VisionOrgan) {
        for single in [false, true] {
            for x in [-0.12, 0.12] {
                let hit = SdfHit {
                    position: [x, 1., -0.3],
                    normal: [x, 0., -1.],
                    distance: 1.,
                    spine_segment: 1,
                    segment_t: 0.5,
                };
                let face = HoverSnapTarget::Part {
                    parent_attachment_id: head,
                    parent_mirrored: false,
                    local_offset: [x, 0., 0.1],
                    local_normal: [0., 0., 1.],
                    position: hit.position,
                    normal: hit.normal,
                };
                for snap in [HoverSnapTarget::Torso(hit), HoverSnapTarget::Converted(hit), face] {
                    let d = placement::draft(&bp, &sdf, desc, None, snap, single, default()).unwrap();
                    let eye = d.blueprint.attachments.last().unwrap();
                    assert_eq!(eye.design.flipped, !single && x < 0., "{}", desc.id);
                    assert_eq!(eye.instance_count(), if single { 1 } else { 2 });
                    assert_eq!(eye.design.flipped, d.mirrored);
                }
            }
        }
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
    w.resource_mut::<StudioState>().select_tool(Tool::Body);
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
    w.resource_mut::<StudioState>().select_tool(Tool::Body);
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
    let arm = original.attachments.iter().find(|a| a.id == 4).unwrap();
    let arms: Vec<_> = bp.attachments.iter().filter(|a| a.part_id == arm.part_id).collect();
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
    w.resource_mut::<StudioState>().select_tool(Tool::Body);
    // Shift picks up the whole assembly even when grabbing the elbow.
    w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::ShiftLeft);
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
fn a_quick_drag_uses_the_release_position_even_without_an_intermediate_frame() {
    let (mut app, win, actor, joint) = pointer_fixture();
    let w = app.world_mut();
    w.resource_mut::<StudioState>().select_tool(Tool::Body);
    let pick = w.register_system(handle_viewport_sculpt_and_snap);
    let initial = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::ShiftLeft);
    pointer(w, win, joint, true);
    w.run_system(pick).unwrap();
    assert_eq!(w.resource::<StudioState>().dragging_attachment, Some(4));
    pointer(w, win, Vec2::new(673., 379.), false);
    w.run_system(pick).unwrap();
    assert!(w.resource::<StudioState>().dragging_attachment.is_none());
    let edited = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    assert_ne!(edited.attachments, initial.attachments);
    edited.validate().unwrap();
    assert_eq!(w.resource_mut::<StudioHistory>().undo(edited).unwrap(), initial);
}

#[test]
fn accurate_scrolling_resizes_only_the_current_joint_and_undo_groups_a_burst() {
    use bevy::input::mouse::MouseScrollUnit::{Line, Pixel};
    let (mut app, win, actor, joint) = pointer_fixture();
    let w = app.world_mut();
    w.resource_mut::<StudioState>().select_tool(Tool::Body);
    w.init_resource::<Time<Real>>();
    w.init_resource::<Messages<MouseMotion>>();
    w.init_resource::<Messages<MouseWheel>>();
    let input = w.register_system(handle_viewport_sculpt_and_snap.pipe(update_orbit_camera_and_wheel_sculpt));
    let baseline = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    let dist = w.resource::<StudioOrbitCamera>().distance;
    let event = |w: &mut World, unit, y, p| {
        pointer(w, win, p, false);
        w.write_message(wheel(win, unit, y));
        w.run_system(input).unwrap();
    };
    for _ in 0..8 {
        event(w, Pixel, 5., joint);
    }
    let edited = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    edited.validate().unwrap();
    let radius = |b: &CreatureBlueprint| {
        b.attachments.iter().find(|a| a.id == 4).unwrap().limb_chain.as_ref().unwrap().segments[0].end_radius
    };
    assert!((radius(&edited) / radius(&baseline) - 0.1f32.exp()).abs() < 0.00001);
    assert_eq!(w.resource::<StudioHistory>().undo_stack.len(), 1);
    assert_eq!(dist, w.resource::<StudioOrbitCamera>().distance);
    event(w, Line, 1., Vec2::new(1120., 420.));
    assert!(w.resource::<StudioOrbitCamera>().distance < dist);
    assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint, edited);
    assert_eq!(w.resource_mut::<StudioHistory>().undo(edited).unwrap(), baseline);
}

#[test]
fn zoom_modifier_and_help_leave_the_creature_and_history_alone() {
    let (mut app, win, actor, joint) = pointer_fixture();
    let w = app.world_mut();
    w.resource_mut::<StudioState>().select_tool(Tool::Body);
    w.init_resource::<Time<Real>>();
    w.init_resource::<Messages<MouseMotion>>();
    w.init_resource::<Messages<MouseWheel>>();
    let input = w.register_system(handle_viewport_sculpt_and_snap.pipe(update_orbit_camera_and_wheel_sculpt));
    let baseline = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    pointer(w, win, joint, false);
    let scroll = |w: &mut World| {
        w.write_message(wheel(win, MouseScrollUnit::Pixel, 40.));
        w.run_system(input).unwrap();
        w.resource::<StudioOrbitCamera>().distance
    };
    let initial = w.resource::<StudioOrbitCamera>().distance;
    w.resource_mut::<StudioState>().show_shortcuts(true);
    assert_eq!(scroll(w), initial);
    w.resource_mut::<StudioState>().show_shortcuts(false);
    w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::ControlLeft);
    let next = scroll(w);
    assert!(next < initial && next > initial * 0.8);
    assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint, baseline);
    assert!(w.resource::<StudioHistory>().undo_stack.is_empty());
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

#[test]
fn previews_show_the_final_part_without_saving_stale_or_cancelled_edits() {
    use crate::runtime::PlacementPreview;
    for (part, pair) in [("ear-fennec", true), ("leg-stout", true), ("eye-round", false)] {
        let (mut app, win, actor, _) = pointer_fixture();
        app.add_message::<bevy::input::keyboard::KeyboardInput>();
        let w = app.world_mut();
        let before = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
        let keys = w.register_system(handle_keyboard_shortcuts);
        let viewport = w.register_system(handle_viewport_sculpt_and_snap);
        let render = w.register_system(placement::present);
        let move_to = |w: &mut World, p: Vec2, left: bool| {
            pointer(w, win, p, left);
            w.run_system(viewport).unwrap();
            w.run_system(render).unwrap();
        };
        let start = |w: &mut World| {
            let mut state = w.resource_mut::<StudioState>();
            state.placing_part_id = Some(part.into());
            state.tools.pair = pair;
        };
        let p = Vec2::new(665., 260.);
        start(w);
        move_to(w, p, false);
        let preview = w.get::<PlacementPreview>(actor).unwrap().0.clone();
        let item = preview.attachments.last().unwrap();
        assert_eq!(item.part_id, part);
        assert_eq!(item.symmetry, if pair { SymmetryMode::BilateralX } else { SymmetryMode::Single });
        move_to(w, Vec2::new(1040., 380.), false);
        assert!(w.get::<PlacementPreview>(actor).is_none());
        move_to(w, p, false);
        w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Right);
        w.run_system(viewport).unwrap();
        w.run_system(render).unwrap();
        assert_eq!(w.get::<PlacementPreview>(actor).unwrap().0, preview);
        w.resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Right);
        w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::Escape);
        w.run_system(keys).unwrap();
        w.resource_mut::<ButtonInput<KeyCode>>().reset(KeyCode::Escape);
        w.run_system(render).unwrap();
        assert!(w.get::<PlacementPreview>(actor).is_none());
        assert!(w.resource::<StudioState>().placing_part_id.is_none());
        assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint, before);
        assert!(w.resource::<StudioHistory>().undo_stack.is_empty());
        assert!(!w.resource::<StudioState>().save_path.with_file_name("Parts").exists());
        start(w);
        move_to(w, p, false);
        move_to(w, p, true);
        assert!(w.get::<PlacementPreview>(actor).is_none());
        assert_eq!(&w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint, preview.as_ref());
        assert_eq!(w.resource::<StudioHistory>().undo_stack.len(), 1);
        assert!(w.resource::<StudioState>().save_path.with_file_name("Parts").is_dir());
    }
}

#[test]
fn placement_wheel_and_middle_drag_edit_only_the_preview_and_right_drag_orbits() {
    use crate::runtime::PlacementPreview;
    for drag in [false, true] {
        let (mut app, win, actor, _) = pointer_fixture();
        let w = app.world_mut();
        w.init_resource::<Time<Real>>();
        w.init_resource::<Messages<MouseMotion>>();
        w.init_resource::<Messages<MouseWheel>>();
        let input = w.register_system(
            placement::adjust
                .pipe(handle_viewport_sculpt_and_snap)
                .pipe(update_orbit_camera_and_wheel_sculpt)
                .pipe(placement::present),
        );
        let original = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
        let camera = *w.resource::<StudioOrbitCamera>();
        let mut state = w.resource_mut::<StudioState>();
        state.placing_part_id = Some("ear-fennec".into());
        state.tools.palette_start = drag.then_some(Vec2::splat(75.));
        let p = Vec2::new(665., 260.);
        pointer(w, win, p, drag);
        w.run_system(input).unwrap();
        let first = w.get::<PlacementPreview>(actor).unwrap().0.clone();
        let initial = first.attachments.last().unwrap();
        // Cross empty space while turning. The ear must stay put through release.
        let end = Vec2::new(945., 370.);
        pointer(w, win, end, drag);
        w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Middle);
        w.write_message(MouseMotion { delta: Vec2::new(35., -24.) });
        w.write_message(wheel(win, MouseScrollUnit::Pixel, 20.));
        w.write_message(wheel(win, MouseScrollUnit::Line, 2.));
        w.run_system(input).unwrap();
        let adjusted = w.get::<PlacementPreview>(actor).unwrap().0.clone();
        let part = adjusted.attachments.last().unwrap();
        assert_eq!(part.anchor, initial.anchor);
        assert!((part.rotation_xyz[0] + 0.24).abs() < 1e-5);
        assert!((part.rotation_xyz[1].abs() - 0.35).abs() < 1e-5);
        for i in 0..3 {
            assert!((part.scale[i] / initial.scale[i] - 0.25f32.exp()).abs() < 1e-5);
        }
        assert_eq!(w.resource::<StudioOrbitCamera>().target, camera.target);
        assert_eq!(w.resource::<StudioOrbitCamera>().yaw, camera.yaw);
        w.resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Middle);
        w.run_system(input).unwrap();
        assert_eq!(w.get::<PlacementPreview>(actor).unwrap().0, adjusted);
        w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Right);
        w.write_message(MouseMotion { delta: Vec2::new(-18., 12.) });
        w.run_system(input).unwrap();
        assert_ne!(w.resource::<StudioOrbitCamera>().yaw, camera.yaw);
        assert_ne!(w.resource::<StudioOrbitCamera>().pitch, camera.pitch);
        assert_eq!(w.get::<PlacementPreview>(actor).unwrap().0, adjusted);
        assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint, original);
        assert!(w.resource::<StudioHistory>().undo_stack.is_empty());
        w.resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Right);
        pointer(w, win, end, !drag);
        w.run_system(input).unwrap();
        let placed = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
        assert_eq!(&placed, adjusted.as_ref());
        assert_eq!(w.resource::<StudioOrbitCamera>().distance, camera.distance);
        assert_eq!(w.resource::<StudioHistory>().undo_stack.len(), 1);
        let restored = w.resource_mut::<StudioHistory>().undo(placed).unwrap();
        assert_eq!(restored, original);
        w.get_mut::<CreatureBlueprintComponent>(actor).unwrap().blueprint = restored;
        // A fresh placement starts at the catalog size and orientation.
        pointer(w, win, p, false);
        w.run_system(input).unwrap();
        w.resource_mut::<StudioState>().placing_part_id = Some("ear-fennec".into());
        w.run_system(input).unwrap();
        let fresh = w.get::<PlacementPreview>(actor).unwrap().0.attachments.last().unwrap();
        assert_eq!(fresh.scale, initial.scale);
        assert_eq!(fresh.rotation_xyz, initial.rotation_xyz);
        // The last scroll step may arrive on the same frame as the left click.
        w.write_message(wheel(win, MouseScrollUnit::Line, -1.));
        pointer(w, win, p, true);
        w.run_system(input).unwrap();
        let last = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.attachments.last().unwrap();
        assert!((last.scale[0] / initial.scale[0] - (-0.1f32).exp()).abs() < 1e-5);
        assert_eq!(w.resource::<StudioOrbitCamera>().distance, camera.distance);
    }
}

#[test]
fn quick_single_side_release_needs_a_deliberate_removal_and_preserves_the_other_side() {
    let (mut app, win, actor, joint) = pointer_fixture();
    let w = app.world_mut();
    w.resource_mut::<StudioState>().select_tool(Tool::Body);
    let input = w.register_system(handle_viewport_sculpt_and_snap);
    let original = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    for tray in [false, true] {
        w.resource_mut::<StudioState>().tools.modifier = Some(tools::DragMode::Separate);
        pointer(w, win, joint, true);
        w.run_system(input).unwrap();
        assert_eq!(w.resource::<StudioState>().dragging_attachment, Some(4));
        let dest = if tray { Vec2::new(100., 356.) } else { Vec2::new(1002., 373.) };
        w.resource_mut::<StudioState>().tools.over_ui = tray;
        pointer(w, win, dest, false);
        w.run_system(input).unwrap();
        let bp = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
        if tray {
            let arm = &original.attachments.iter().find(|a| a.id == 4).unwrap().part_id;
            let arms: Vec<_> = bp.attachments.iter().filter(|a| &a.part_id == arm).collect();
            assert_eq!(arms.len(), 1);
            assert_eq!(arms[0].symmetry, SymmetryMode::Single);
            bp.validate().unwrap();
            assert_eq!(w.resource_mut::<StudioHistory>().undo(bp).unwrap(), original);
        } else {
            assert_eq!(bp, original);
            assert!(w.resource_mut::<StudioHistory>().undo(bp).is_none());
        }
    }
}

#[test]
fn orbit_pan_and_wheel_respect_the_hud_and_deliberate_camera_placement() {
    let (mut app, win, actor, _) = pointer_fixture();
    let w = app.world_mut();
    w.init_resource::<Time<Real>>();
    w.init_resource::<Messages<MouseMotion>>();
    w.init_resource::<Messages<MouseWheel>>();
    let input = w.register_system(update_orbit_camera_and_wheel_sculpt);
    let original = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    pointer(w, win, Vec2::new(620., 330.), false);
    let initial = *w.resource::<StudioOrbitCamera>();
    let motion = MouseMotion { delta: Vec2::new(21., 15.) };
    w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Right);
    w.write_message(motion);
    w.run_system(input).unwrap();
    let turned = *w.resource::<StudioOrbitCamera>();
    assert_ne!(turned.yaw, initial.yaw);
    assert_ne!(turned.pitch, initial.pitch);
    assert_eq!(turned.target, initial.target);
    w.resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Right);
    w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Middle);
    w.resource_mut::<StudioState>().tools.over_ui = true;
    w.write_message(motion);
    w.run_system(input).unwrap();
    assert_eq!(w.resource::<StudioOrbitCamera>().target, turned.target);
    w.resource_mut::<StudioState>().tools.over_ui = false;
    w.write_message(motion);
    w.run_system(input).unwrap();
    assert_ne!(w.resource::<StudioOrbitCamera>().target, turned.target);
    assert!(w.resource::<StudioState>().tools.manual_view);
    w.resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Middle);
    w.write_message(wheel(win, MouseScrollUnit::Line, -1.));
    w.run_system(input).unwrap();
    assert!(w.resource::<StudioOrbitCamera>().distance > initial.distance);
    assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint, original);
}

#[test]
fn zooming_out_to_frame_a_large_model_still_allows_placement_on_its_body() {
    let (mut app, win, actor, _) = pointer_fixture();
    let w = app.world_mut();
    let origin = Vec3::new(0., 0.7, -framing::MAX_DISTANCE);
    let view = GlobalTransform::from(Transform::from_translation(origin).looking_at(Vec3::Y * 0.7, Vec3::Y));
    *w.query_filtered::<&mut GlobalTransform, With<StudioCamera>>().single_mut(w).unwrap() = view;
    let bp = &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint;
    let sdf = SpineSdf::from_blueprint(bp);
    assert!(placement::near_body(&sdf, &[], origin, Vec3::Z, 0.015));
    assert!(!placement::near_body(&sdf, &[], origin, Vec3::X, 0.015));
    let count = bp.attachments.len();
    let viewport = w.register_system(handle_viewport_sculpt_and_snap);
    for (part, dx) in [("leg-stout", 0.), ("eye-round", 1.)] {
        w.resource_mut::<StudioState>().placing_part_id = Some(part.into());
        let point = Vec2::new(640. + dx, 380.);
        for held in [false, true, false] {
            pointer(w, win, point, held);
            w.run_system(viewport).unwrap();
        }
    }
    let edited = &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint;
    assert_eq!(edited.attachments.len(), count + 2);
    edited.validate().unwrap();
}

#[test]
fn picking_a_welded_arm_uses_its_pivot_instead_of_the_body_cage() {
    use bevy::{
        camera::{
            primitives::MeshAabb,
            visibility::{SetViewVisibility, ViewVisibility},
        },
        mesh::skinning::SkinnedMeshInverseBindposes,
    };
    let (mut app, win, actor, _) = pointer_fixture();
    app.add_plugins(TransformPlugin)
        .init_asset::<SkinnedMeshInverseBindposes>()
        .init_asset::<StandardMaterial>()
        .init_asset::<Image>()
        .init_resource::<Time>();
    let w = app.world_mut();
    let mut bp = CreatureBlueprint::preset_blank();
    let sdf = SpineSdf::from_blueprint(&bp);
    let pivot = [0.1, 0.7, -0.2];
    bp.design.source = Some(Arc::new(ferracotta_core::SourceMesh {
        vertices: vec![
            [-0.4, 0.3, 0.],
            [0., 1.1, 0.],
            [0.4, 0.3, 0.],
            [-0.3, 0.4, -0.2],
            [0.1, 1.1, -0.2],
            [0.5, 0.4, -0.2],
        ],
        triangles: vec![[0, 1, 2], [3, 4, 5]],
        colors: vec![],
        contacts: vec![],
        rest: sdf.nodes().to_vec(),
    }));
    bp.design.regions.push(ferracotta_core::SurfaceRegion { part_id: "region-arm".into(), first: 1, count: 1, pivot });
    let mut arm = CreatureBlueprint::preset_biped().attachments.remove(0);
    arm.part_id = "region-arm".into();
    arm.symmetry = SymmetryMode::Single;
    arm.scale = [1.2, 0.9, 1.];
    arm.rotation_xyz = [0., 0., 0.2];
    arm.anchor = sdf.cage_anchor(pivot, [0., 0., 1.]);
    let id = arm.id;
    bp.attachments.push(arm);
    bp.validate().unwrap();
    *w.get_mut::<CreatureBlueprintComponent>(actor).unwrap() = CreatureBlueprintComponent::new(bp);
    w.run_schedule(PreStartup);
    w.run_schedule(PostUpdate);
    w.run_schedule(PostUpdate);
    let handles: Vec<_> = w.query::<(Entity, &Mesh3d)>().iter(w).map(|(e, m)| (e, m.0.clone())).collect();
    for (e, h) in handles {
        let aabb = w.resource::<Assets<Mesh>>().get(&h).and_then(MeshAabb::get_aabb);
        w.get_mut::<ViewVisibility>(e).unwrap().set_visible();
        if let Some(bounds) = aabb {
            w.entity_mut(e).insert(bounds);
        }
    }
    let pick = w.register_system(handle_viewport_sculpt_and_snap);
    w.resource_mut::<StudioState>().placing_part_id = Some("eye-dewdrop".into());
    for held in [false, true, false] {
        pointer(w, win, Vec2::new(640., 380.), held);
        w.run_system(pick).unwrap();
    }
    let bp = &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint;
    assert_eq!(bp.attachments.len(), 2);
    assert!(
        matches!(bp.attachments[1].anchor,AttachmentAnchor::PartSurface{parent_attachment_id,..} if parent_attachment_id==id)
    );
    bp.validate().unwrap();
}

#[test]
fn parts_attach_onto_premade_head_flat_surfaces() {
    use bevy::{
        camera::{
            primitives::MeshAabb,
            visibility::{SetViewVisibility, ViewVisibility},
        },
        mesh::skinning::SkinnedMeshInverseBindposes,
    };
    let (mut app, win, actor, _) = pointer_fixture();
    app.add_plugins(TransformPlugin)
        .init_asset::<SkinnedMeshInverseBindposes>()
        .init_asset::<StandardMaterial>()
        .init_asset::<Image>()
        .init_resource::<Time>();
    let w = app.world_mut();
    {
        let registry = w.resource::<CreaturePartRegistry>().clone();
        let desc = registry.catalog.get("head-fox").unwrap();
        let mut comp = w.get_mut::<CreatureBlueprintComponent>(actor).unwrap();
        comp.blueprint.attachments.clear();
        let sdf = SpineSdf::from_blueprint(&comp.blueprint);
        let anchor = AttachmentAnchor::SdfSurface {
            spine_segment: (sdf.nodes().len() - 2) as u8,
            t: 1.0,
            radial_dir: [0., 0., 1.],
            embed_depth: desc.default_embed_depth,
        };
        topology::place(&mut comp.blueprint, desc, None, anchor, SymmetryMode::Centerline).unwrap();
        comp.mark_dirty();
    }
    w.run_schedule(PreStartup);
    w.run_schedule(PostUpdate);
    w.run_schedule(PostUpdate);
    let head_handles: Vec<(Entity, Handle<Mesh>)> = w
        .query_filtered::<(Entity, &Mesh3d), With<CreatureAttachmentMesh>>()
        .iter(w)
        .map(|(e, m)| (e, m.0.clone()))
        .collect();
    for (e, h) in head_handles {
        let aabb = w.resource::<Assets<Mesh>>().get(&h).and_then(MeshAabb::get_aabb);
        w.get_mut::<ViewVisibility>(e).unwrap().set_visible();
        if let Some(aabb) = aabb {
            w.entity_mut(e).insert(aabb);
        }
    }

    let bp = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    let sdf = SpineSdf::from_blueprint(&bp);
    let head_gtf = *w.query_filtered::<&GlobalTransform, With<CreatureAttachmentMesh>>().single(w).unwrap();
    let head_world = head_gtf.transform_point(Vec3::new(0., 0.04, 0.28));
    let front_view = GlobalTransform::from(
        Transform::from_translation(head_world + Vec3::new(0.45, 0.08, 1.8)).looking_at(head_world, Vec3::Y),
    );
    *w.query_filtered::<&mut Transform, With<StudioCamera>>().single_mut(w).unwrap() = front_view.compute_transform();
    *w.query_filtered::<&mut GlobalTransform, With<StudioCamera>>().single_mut(w).unwrap() = front_view;
    let (camera, view) = w.query_filtered::<(&Camera, &GlobalTransform), With<StudioCamera>>().single(w).unwrap();
    let project = |local: Vec3| camera.world_to_viewport(view, head_gtf.transform_point(local)).unwrap();
    let eye_px = project(Vec3::new(0.098, 0.072, 0.326));
    let mouth_px = project(Vec3::new(0.0, -0.036, 0.482));
    let crown_px = project(Vec3::new(0.0, 0.17, 0.24));

    let viewport = w.register_system(handle_viewport_sculpt_and_snap);
    w.resource_mut::<StudioState>().placing_part_id = Some("eye-dewdrop".into());
    for held in [false, true, false] {
        pointer(w, win, eye_px, held);
        w.run_system(viewport).unwrap();
    }
    w.resource_mut::<StudioState>().placing_part_id = Some("mouth-snout".into());
    for held in [false, true, false] {
        pointer(w, win, mouth_px, held);
        w.run_system(viewport).unwrap();
    }

    let edited = &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint;
    edited.validate().unwrap();
    assert_eq!(edited.attachments.len(), 3, "expected head + eye + mouth");
    let head_id = edited.attachments[0].id;
    let eye = &edited.attachments[1];
    let mouth = &edited.attachments[2];
    assert!(
        matches!(eye.anchor, AttachmentAnchor::PartSurface { parent_attachment_id, .. } if parent_attachment_id == head_id),
        "eye got {:?}",
        eye.anchor
    );
    assert!(
        matches!(mouth.anchor, AttachmentAnchor::PartSurface { parent_attachment_id, .. } if parent_attachment_id == head_id),
        "mouth got {:?}",
        mouth.anchor
    );
    let pose = solve_creature_pose(edited, AnimationActivity::Idle, 0., 0., 0.);
    let eye_pos = resolve_attachment_points(edited, &sdf, &pose, eye)[0].position;
    let mouth_pos = resolve_attachment_points(edited, &sdf, &pose, mouth)[0].position;
    let spine_front_z = sdf.nodes().last().unwrap().position[2];
    assert!(eye_pos[2] > spine_front_z + 0.12, "eye landed behind head at z={}", eye_pos[2]);
    assert!(mouth_pos[2] > eye_pos[2] + 0.06, "mouth should sit forward of eyes on the muzzle");

    // A Head-category hair/crown source part must also snap onto head-fox and keep its surface normal when dragged.
    let mut crown_src = ferracotta_core::SourceMesh {
        vertices: vec![[0., 0., 0.], [0.08, 0., 0.], [0., 0.08, 0.], [0., 0., 0.12]],
        triangles: vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
        colors: vec![[220, 140, 60]; 4],
        rest: Vec::new(),
        contacts: Vec::new(),
    };
    crown_src.fit_contacts();
    let mut crown_bp = ferracotta_core::PartBlueprint::from_mesh("Shaggy crown", crown_src).unwrap();
    crown_bp.align_from_front_mesh(ferracotta_core::SocketAlignment::TopCrown, 0.22, 0.022).unwrap();
    let mut tag = ferracotta_core::PartTag::new("Shaggy crown", ferracotta_core::PartCategory::Head);
    tag.kind = "Hair".into();
    tag.paired = false;
    crown_bp.set_tag(tag).unwrap();
    crown_bp.part.symmetry = SymmetryMode::Centerline;
    let crown_key = "sample-test-crown";
    w.resource_mut::<StudioState>().tools.shelf.tiles.push(library::Tile {
        key: crown_key.into(),
        item: crown_bp,
        icon: Handle::default(),
    });

    w.resource_mut::<StudioState>().placing_part_id = Some(crown_key.into());
    for held in [false, true, false] {
        pointer(w, win, crown_px, held);
        w.run_system(viewport).unwrap();
    }
    let crown_id = {
        let after_crown = &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint;
        assert_eq!(after_crown.attachments.len(), 4, "crown/hair source part must place onto head-fox");
        let crown_att = &after_crown.attachments[3];
        assert!(
            matches!(crown_att.anchor, AttachmentAnchor::PartSurface { parent_attachment_id, .. } if parent_attachment_id == head_id),
            "crown got {:?}",
            crown_att.anchor
        );
        if let AttachmentAnchor::PartSurface { local_normal, .. } = crown_att.anchor {
            assert!(local_normal[1] > 0.3, "crown on head-fox should keep upward surface normal, got {local_normal:?}");
        }
        crown_att.id
    };
    // Dragging the crown slightly on the head keeps it parented to head-fox with an upward local normal.
    w.resource_mut::<StudioState>().dragging_attachment = Some(crown_id);
    for (pt, held) in [(crown_px, true), (crown_px + Vec2::new(6., 4.), true), (crown_px + Vec2::new(6., 4.), false)] {
        pointer(w, win, pt, held);
        w.run_system(viewport).unwrap();
    }
    let bp_after_drag = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    let dragged = bp_after_drag.attachments.iter().find(|a| a.id == crown_id).unwrap();
    assert!(
        matches!(dragged.anchor, AttachmentAnchor::PartSurface { parent_attachment_id, .. } if parent_attachment_id == head_id),
        "dragging crown across head must keep it parented to head-fox: {:?}",
        dragged.anchor
    );
    if let AttachmentAnchor::PartSurface { local_normal, .. } = dragged.anchor {
        assert!(local_normal[1] > 0.3, "dragging crown across head must keep upward normal: {local_normal:?}");
    }
    // Moving, rotating, and scaling head-fox moves, rotates, and scales eye, mouth, and crown with it.
    let before_pose = solve_creature_pose(&bp_after_drag, AnimationActivity::Idle, 0., 0., 0.);
    let before_sdf = SpineSdf::from_blueprint(&bp_after_drag);
    let head_before =
        resolve_attachment_points(&bp_after_drag, &before_sdf, &before_pose, &bp_after_drag.attachments[0])[0].position;
    let rel_before: Vec<f32> = bp_after_drag.attachments[1..]
        .iter()
        .map(|a| {
            let p = resolve_attachment_points(&bp_after_drag, &before_sdf, &before_pose, a)[0].position;
            math::distance(p, head_before)
        })
        .collect();
    let mut moved = bp_after_drag.clone();
    moved.attachments[0].anchor =
        AttachmentAnchor::SdfSurface { spine_segment: 0, t: 0.15, radial_dir: [0., 0., -1.], embed_depth: 0.055 };
    moved.attachments[0].rotation_xyz = [0., 0.8, 0.];
    let moved_pose = solve_creature_pose(&moved, AnimationActivity::Idle, 0., 0., 0.);
    let moved_sdf = SpineSdf::from_blueprint(&moved);
    let head_after = resolve_attachment_points(&moved, &moved_sdf, &moved_pose, &moved.attachments[0])[0].position;
    assert!(math::distance(head_after, head_before) > 0.2);
    for (a, dist0) in moved.attachments[1..].iter().zip(&rel_before) {
        let p = resolve_attachment_points(&moved, &moved_sdf, &moved_pose, a)[0].position;
        assert!(
            (math::distance(p, head_after) - dist0).abs() < 0.01,
            "{} did not follow moved/rotated head-fox",
            a.part_id
        );
    }
    let mut scaled = bp_after_drag.clone();
    scaled.attachments[0].scale = [1.4; 3];
    let scaled_pose = solve_creature_pose(&scaled, AnimationActivity::Idle, 0., 0., 0.);
    let scaled_sdf = SpineSdf::from_blueprint(&scaled);
    let head_scaled = resolve_attachment_points(&scaled, &scaled_sdf, &scaled_pose, &scaled.attachments[0])[0].position;
    for (a, dist0) in scaled.attachments[1..].iter().zip(&rel_before) {
        let p = resolve_attachment_points(&scaled, &scaled_sdf, &scaled_pose, a)[0].position;
        assert!(math::distance(p, head_scaled) > dist0 * 1.25, "{} did not scale outward with head-fox", a.part_id);
    }
}

#[test]
fn placing_on_upper_arm_snaps_to_limb_joint_over_torso_collar() {
    let (mut app, win, actor, _) = pointer_fixture();
    let w = app.world_mut();
    let bp = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    let driver = w.get::<CreatureAnimationDriver>(actor).unwrap().clone();
    let pose = solve_creature_pose(&bp, driver.activity, driver.time_sec, driver.speed, driver.ground_y);
    let visual = crate::runtime::visual_transform(&driver, &pose);
    let arm = pose.limbs.iter().find(|l| l.role == ferracotta_core::PartRole::ManipulatorLimb && !l.mirrored).unwrap();
    let upper = Vec3::from_array(arm.joints[0]).lerp(Vec3::from_array(arm.joints[1]), 0.18);
    let (camera, view) = w.query_filtered::<(&Camera, &GlobalTransform), With<StudioCamera>>().single(w).unwrap();
    let arm_px = camera.world_to_viewport(view, visual.transform_point(upper)).unwrap();
    let viewport = w.register_system(handle_viewport_sculpt_and_snap);
    w.resource_mut::<StudioState>().placing_part_id = Some("horn-curved".into());
    for held in [false, true, false] {
        pointer(w, win, arm_px, held);
        w.run_system(viewport).unwrap();
    }
    let edited = &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint;
    let placed = edited.attachments.last().unwrap();
    assert_eq!(placed.part_id, "horn-curved");
    assert!(
        matches!(placed.anchor, AttachmentAnchor::LimbJoint { parent_attachment_id, .. } if parent_attachment_id == arm.attachment_id),
        "expected horn on upper arm to anchor as LimbJoint on arm {}, got {:?}",
        arm.attachment_id,
        placed.anchor
    );
}

#[test]
fn curated_only_example_open_does_not_populate_parts_dir() {
    let (mut app, _, actor, _) = pointer_fixture();
    let mut bp = CreatureBlueprint::preset_blank();
    bp.name = "CuratedSample".into();
    let mut src = ferracotta_core::SourceMesh {
        vertices: vec![[0., 0., 0.], [0.1, 0., 0.], [0., 0.1, 0.], [0., 0., 0.1]],
        triangles: vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
        colors: vec![[200, 120, 80]; 4],
        rest: Vec::new(),
        contacts: Vec::new(),
    };
    src.fit_contacts();
    let part = ferracotta_core::PartBlueprint::from_mesh("Sample shard", src).unwrap();
    let desc = part.descriptor(&part.part.part_id);
    topology::place(
        &mut bp,
        &desc,
        Some(&part.part),
        AttachmentAnchor::SdfSurface { spine_segment: 0, t: 0.5, radial_dir: [0., 0., 1.], embed_depth: 0.01 },
        SymmetryMode::Centerline,
    )
    .unwrap();
    let card = encode_card(&bp).unwrap();
    let leaked: &'static [u8] = Box::leak(card.into_boxed_slice());
    let list: &'static [(&'static str, &'static [u8])] = Box::leak(vec![("demo", leaked)].into_boxed_slice());
    let samples = samples::StudioSamples::new(list).with_curated_part_pack(b"{}");
    assert!(samples.is_curated_only());
    app.init_resource::<Messages<FileDragAndDrop>>();
    app.init_resource::<files::Io>();
    app.init_resource::<review::ImportReview>();
    app.init_resource::<StudioTheme>();
    app.init_asset::<Image>();
    app.insert_resource(samples);
    let w = app.world_mut();
    let parts_dir = w.resource::<StudioState>().save_path.with_file_name("Parts");
    assert!(!parts_dir.exists());
    let update = w.register_system(files::update);
    {
        let mut state = w.resource_mut::<StudioState>();
        state.tools.gallery = true;
        state.tools.pending = Some(tools::FileAction::Example("demo"));
    }
    let start = std::time::Instant::now();
    while w.resource::<StudioState>().tools.gallery || w.resource::<StudioState>().tools.pending.is_some() {
        w.run_system(update).unwrap();
        assert!(start.elapsed().as_secs() < 20, "timed out waiting for FileAction::Example");
        std::thread::yield_now();
    }
    assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.name, "CuratedSample");
    assert!(!parts_dir.exists(), "opening a curated-only example must not dump raw submeshes into Parts/");
}

#[test]
fn noop_mutating_actions_do_not_pollute_undo_stack() {
    let (mut app, _, actor, _) = pointer_fixture();
    let w = app.world_mut();
    // Select an eye (non-limb) and fire AdjustLimbLength — should be a no-op with 0 undo entries.
    w.resource_mut::<StudioState>().selected_attachment = Some(1);
    let mut bank = w.resource::<StudioFormBank>().clone();
    let mut history = StudioHistory::default();
    let mut driver = CreatureAnimationDriver::default();
    let mut state = w.remove_resource::<StudioState>().unwrap();
    state.selected_attachment = Some(1);
    let mut comp = w.get::<CreatureBlueprintComponent>(actor).unwrap().clone();
    apply_studio_action(
        &StudioAction::AdjustLimbLength(0.05),
        &mut state,
        &mut bank,
        &mut history,
        &mut comp,
        &mut driver,
    );
    assert!(history.undo_stack.is_empty(), "no-op AdjustLimbLength should not push an undo snapshot");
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
