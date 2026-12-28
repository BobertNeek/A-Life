use super::*;
use bevy::{
    asset::AssetPlugin,
    mesh::skinning::{SkinnedMesh, SkinnedMeshInverseBindposes},
};

pub(crate) fn app() -> App {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, AssetPlugin::default(), TransformPlugin))
        .init_asset::<Mesh>()
        .init_asset::<SkinnedMeshInverseBindposes>()
        .init_asset::<Shader>()
        .init_asset::<StandardMaterial>()
        .init_asset::<Image>()
        .add_plugins(FerracottaRuntimePlugin { mesh_config: MeshConfig::INTERACTIVE });
    app
}

#[test]
fn a_bound_creature_keeps_its_lowest_clay_on_the_floor_when_it_leans() {
    use bevy::mesh::VertexAttributeValues;
    let mut bp = CreatureBlueprint::preset_biped();
    ferracotta_core::rig::apply(&mut bp, &ferracotta_core::rig::Change::Bind { body_only: false }).unwrap();
    assert!(bp.attachments.is_empty());
    let mut app = app();
    let actor = app
        .world_mut()
        .spawn((
            CreatureBlueprintComponent::new(bp),
            CreatureAnimationDriver::default(),
            Transform::IDENTITY,
            RenderTier::Near,
        ))
        .id();
    for (turn, lift, clock) in [
        (Quat::IDENTITY, 0., 0.),
        (Quat::from_rotation_x(-0.22), 0., 0.33),
        (Quat::from_rotation_z(0.17), 0.08, 0.57),
        (Quat::from_euler(EulerRot::XYZ, 0.12, 0.03, -0.15), 0.24, 0.78),
    ] {
        let driver = CreatureAnimationDriver {
            paused: true,
            body_rotation: turn,
            body_offset: Vec3::new(0.05, lift, -0.03),
            visual_scale: 0.81,
            ground_y: 0.13,
            time_sec: clock,
            turntable_yaw: 0.48,
            activity: AnimationActivity::Moving,
            ..default()
        };
        let expected = driver.ground_y * driver.visual_scale + lift;
        app.world_mut().entity_mut(actor).insert(driver);
        app.update();
        app.update();
        let world = app.world();
        let body = world.get::<CreatureVisualRig>(actor).unwrap().body_entity;
        let skin = world.get::<SkinnedMesh>(body).unwrap();
        let mesh = world.resource::<Assets<Mesh>>().get(world.get::<Mesh3d>(body).unwrap()).unwrap();
        let Some(VertexAttributeValues::Float32x3(points)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else { panic!() };
        let Some(VertexAttributeValues::Uint16x4(ids)) = mesh.attribute(Mesh::ATTRIBUTE_JOINT_INDEX) else { panic!() };
        let Some(VertexAttributeValues::Float32x4(weights)) = mesh.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT) else {
            panic!()
        };
        let joints: Vec<_> = skin.joints.iter().map(|&id| world.get::<GlobalTransform>(id).unwrap()).collect();
        let mut low = f32::INFINITY;
        for ((p, ids), weights) in points.iter().zip(ids).zip(weights) {
            let y = ids
                .iter()
                .zip(weights)
                .map(|(&id, &weight)| joints[id as usize].transform_point(Vec3::from_array(*p)).y * weight)
                .sum::<f32>();
            low = low.min(y);
        }
        assert!((low - expected).abs() < 1e-5, "lean {turn:?}, lowest point {low}, expected {expected}");
    }
}

#[test]
fn ornaments_follow_both_flapping_wings_in_parent_space() {
    use ferracotta_core::{topology, AttachmentAnchor, SymmetryMode};
    let catalog = PartCatalog::starter_library();
    let mut bp = CreatureBlueprint::preset_blank();
    let wing = topology::place(
        &mut bp,
        catalog.get("wing-bat").unwrap(),
        None,
        AttachmentAnchor::SdfSurface { spine_segment: 0, t: 0.6, radial_dir: [1., 0.2, 0.], embed_depth: 0.02 },
        SymmetryMode::BilateralX,
    )
    .unwrap();
    let mut parent = wing;
    for _ in 0..2 {
        parent = topology::place(
            &mut bp,
            catalog.get("horn-curved").unwrap(),
            None,
            AttachmentAnchor::PartSurface {
                parent_attachment_id: parent,
                local_offset: [0.19, 0.1, 0.04],
                local_normal: [0., 0., 1.],
                embed_depth: 0.01,
                parent_mirrored: false,
            },
            SymmetryMode::BilateralX,
        )
        .unwrap();
    }
    bp.attachments.reverse();
    let mut app = app();
    let actor = app
        .world_mut()
        .spawn((
            CreatureBlueprintComponent::new(bp),
            RenderTier::Near,
            CreatureAnimationDriver { paused: true, ..default() },
        ))
        .id();
    let sample = |app: &App, side| {
        let w = app.world();
        let rig = w.get::<CreatureVisualRig>(actor).unwrap();
        let get = |id| *w.get::<Transform>(rig.parts[&PartKey::Part(id, side)].entity).unwrap();
        let (a, b) = (get(wing), get(parent));
        (a.rotation, a.rotation.inverse() * (b.translation - a.translation), a.rotation.inverse() * b.rotation)
    };
    app.update();
    let before = [false, true].map(|side| sample(&app, side));
    app.world_mut().get_mut::<CreatureAnimationDriver>(actor).unwrap().time_sec = 0.45;
    app.update();
    for (side, (rot, offset, orientation)) in [false, true].into_iter().zip(before) {
        let (next, p, q) = sample(&app, side);
        assert!(rot.angle_between(next) > 0.07);
        assert!(p.distance(offset) < 1e-5);
        assert!(q.dot(orientation).abs() > 0.99999);
    }
}

#[test]
fn shared_limb_handles_survive_motion_and_pause_without_owning_host_children() {
    let mut app = app();
    let actor = app
        .world_mut()
        .spawn((CreatureBlueprintComponent::new(CreatureBlueprint::preset_biped()), RenderTier::Near))
        .id();
    let guest = app.world_mut().spawn((Transform::default(), ChildOf(actor))).id();
    app.update();
    let world = app.world();
    let rig = world.get::<CreatureVisualRig>(actor).unwrap();
    let root = rig.root;
    let arm = rig.parts[&PartKey::Part(4, false)].entity;
    let bone = world.get::<SkinnedMesh>(arm).unwrap().joints[1];
    let handle = world.get::<Mesh3d>(arm).unwrap().clone();
    let rest = *world.get::<Transform>(bone).unwrap();
    let mut driver = app.world_mut().get_mut::<CreatureAnimationDriver>(actor).unwrap();
    driver.paused = true;
    driver.activity = AnimationActivity::Signaling;
    driver.time_sec = 0.4;
    app.update();
    assert_ne!(rest, *app.world().get::<Transform>(bone).unwrap());
    app.world_mut().clear_trackers();
    app.update();
    assert!(!app.world().entity(bone).get_ref::<Transform>().unwrap().is_changed());
    assert_eq!(app.world().get::<Mesh3d>(arm).unwrap().0, handle.0);
    let bakes = app.world().resource::<CreatureMeshCache>().limb_bakes;
    let mut data = app.world_mut().get_mut::<CreatureBlueprintComponent>(actor).unwrap();
    data.blueprint.name.push('!');
    data.blueprint.coat.iris_rgb = [12, 32, 180];
    app.update();
    assert_eq!(app.world().resource::<CreatureMeshCache>().limb_bakes, bakes);
    assert_eq!(app.world().resource::<CreatureMeshCache>().field_bakes, 1);
    assert_eq!(app.world().get::<Mesh3d>(arm).unwrap().0, handle.0);
    assert_eq!(app.world().get::<CreatureVisualRig>(actor).unwrap().root, root);
    app.world_mut().entity_mut(actor).remove::<CreatureBlueprintComponent>();
    app.update();
    assert!(app.world().get_entity(root).is_err());
    assert!(app.world().get_entity(guest).is_ok());
    assert!(app.world().get::<CreatureVisualRig>(actor).is_none());
}

#[test]
fn invalid_updates_hold_the_last_good_pose_and_recover_on_repair() {
    let mut app = app();
    let good = CreatureBlueprint::preset_biped();
    let mut bad = good.clone();
    bad.attachments.iter_mut().find_map(|a| a.limb_chain.as_mut()).unwrap().segments.clear();
    let actor = app.world_mut().spawn(CreatureBlueprintComponent::new(bad.clone())).id();
    app.update();
    assert!(app.world().get::<CreatureBuildError>(actor).is_some());
    assert!(app.world().get::<CreatureVisualRig>(actor).is_none());

    app.world_mut().get_mut::<CreatureBlueprintComponent>(actor).unwrap().blueprint = good.clone();
    app.update();
    assert!(app.world().get::<CreatureBuildError>(actor).is_none());
    let root = app.world().get::<CreatureVisualRig>(actor).unwrap().root;
    let clock = app.world().get::<CreatureAnimationDriver>(actor).unwrap().time_sec;
    app.world_mut().get_mut::<CreatureBlueprintComponent>(actor).unwrap().blueprint = bad;
    app.update();
    app.update();
    assert!(app.world().get::<CreatureBuildError>(actor).is_some());
    assert_eq!(app.world().get::<CreatureAnimationDriver>(actor).unwrap().time_sec, clock);
    app.world_mut().get_mut::<CreatureBlueprintComponent>(actor).unwrap().blueprint = good;
    app.update();
    assert!(app.world().get::<CreatureBuildError>(actor).is_none());
    assert_eq!(app.world().get::<CreatureVisualRig>(actor).unwrap().root, root);
}

#[test]
fn tier_changes_preserve_host_and_rig_and_remove_distant_fur() {
    let mut app = app();
    let actor = app
        .world_mut()
        .spawn((CreatureBlueprintComponent::new(CreatureBlueprint::preset_biped()), RenderTier::Near))
        .id();
    app.world_mut().spawn((Camera3d::default(), bevy::render::view::NoIndirectDrawing));
    // A disabled secondary view should not force ordinary shell entities.
    app.world_mut().spawn((Camera3d::default(), Camera { is_active: false, ..default() }));
    app.update();
    let rig = app.world().get::<CreatureVisualRig>(actor).unwrap();
    let root = rig.root;
    assert_eq!(rig.parts[&PartKey::Body].shells.len(), 1);
    app.world_mut().entity_mut(actor).insert(RenderTier::Far);
    app.update();
    let rig = app.world().get::<CreatureVisualRig>(actor).unwrap();
    assert_eq!(rig.root, root);
    assert!(rig.parts.values().all(|p| p.shells.is_empty()));
}

#[test]
#[cfg(feature = "editor")]
fn fitted_sections_share_one_spine_and_do_not_take_the_bones_on_removal() {
    use ferracotta_core::{bake_body_mesh, ImportMode, SourceMesh};
    let field = bake_body_mesh(&CreatureBlueprint::preset_blank(), MeshConfig::INTERACTIVE);
    let source = SourceMesh {
        vertices: field.positions,
        triangles: field.indices.as_chunks::<3>().0.to_vec(),
        colors: vec![],
        rest: vec![],
        contacts: vec![],
    };
    let draft = crate::ImportDraft::from_mesh("Skinned", source, ImportMode::Creature).unwrap();
    let crate::Imported::Creature(bp) = draft.resolve(draft.plan()).unwrap() else { unreachable!() };
    let id = bp.attachments.iter().find(|a| bp.design.region(a).is_some()).unwrap().id;
    let mut app = app();
    let actor = app.world_mut().spawn((CreatureBlueprintComponent::new(*bp), RenderTier::Near)).id();
    app.update();
    let w = app.world();
    let rig = w.get::<CreatureVisualRig>(actor).unwrap();
    let e = rig.parts[&PartKey::Region(id)].entity;
    let torso = rig.parts[&PartKey::Body].entity;
    let bones = w.get::<SkinnedMesh>(torso).unwrap().joints.clone();
    assert_eq!(w.get::<SkinnedMesh>(e).unwrap().joints, bones);
    assert_eq!(w.get::<CreatureAttachmentMesh>(e).unwrap().attachment_id, id);
    let handle = w.get::<Mesh3d>(e).unwrap().clone();
    let bakes = w.resource::<CreatureMeshCache>().field_bakes;
    app.world_mut().get_mut::<CreatureAnimationDriver>(actor).unwrap().time_sec = 0.75;
    app.update();
    assert_eq!(app.world().get::<Mesh3d>(e).unwrap().0, handle.0);
    assert_eq!(app.world().resource::<CreatureMeshCache>().field_bakes, bakes);
    let mut data = app.world_mut().get_mut::<CreatureBlueprintComponent>(actor).unwrap();
    ferracotta_core::topology::delete(&mut data.blueprint, id);
    data.mark_dirty();
    app.update();
    assert!(app.world().get_entity(e).is_err());
    assert_eq!(app.world().get::<SkinnedMesh>(torso).unwrap().joints, bones);
    assert!(bones.iter().all(|j| app.world().get_entity(*j).is_ok()));
}

#[test]
fn both_hands_rest_palm_down_and_present_the_thumb_on_the_outside() {
    let mut app = app();
    let bp = CreatureBlueprint::preset_kilnivore();
    let bind = solve_creature_pose(&bp, AnimationActivity::Idle, 0., 0., 0.);
    let actor = app.world_mut().spawn((CreatureBlueprintComponent::new(bp), RenderTier::Near)).id();
    app.update();
    for (activity, up) in
        [(AnimationActivity::Idle, false), (AnimationActivity::Inspecting, true), (AnimationActivity::Idle, false)]
    {
        let mut driver = app.world_mut().get_mut::<CreatureAnimationDriver>(actor).unwrap();
        driver.activity = activity;
        driver.paused = true;
        driver.time_sec = 0.2;
        app.update();
        let w = app.world();
        let rig = w.get::<CreatureVisualRig>(actor).unwrap();
        for hand in bind.limbs.iter().filter(|x| x.attachment_id == 4) {
            let piece = &rig.parts[&PartKey::Part(4, hand.mirrored)];
            let wrist = w.get::<SkinnedMesh>(piece.entity).unwrap().joints[2];
            let rot = w.get::<Transform>(wrist).unwrap().rotation;
            let side = hand.joints[2][0].signum();
            let fingers = Vec3::from_array(hand.joints[2]) - Vec3::from_array(hand.joints[1]);
            let (thumb, palm) = ferracotta_core::mesher::hand_axes(fingers.to_array(), side);
            let lateral = side * (rot * Vec3::from_array(thumb)).x;
            let vertical = (rot * Vec3::from_array(palm)).y;
            assert_eq!(lateral > 0., up, "{activity:?} thumb {lateral}");
            assert_eq!(vertical > 0., up, "{activity:?} palm {vertical}");
            assert!(vertical.abs() > 0.16 && lateral.abs() > 0.42, "{activity:?} thumb {lateral} palm {vertical}");
            if !up {
                assert!((rot * Vec3::from_array(palm)).x * side < -0.30);
            }
        }
    }
}

#[test]
fn a_nearby_studio_camera_does_not_raise_the_games_detail_level() {
    let mut app = app();
    let actor = app.world_mut().spawn(CreatureBlueprintComponent::new(CreatureBlueprint::preset_biped())).id();
    app.world_mut().spawn((
        Camera3d::default(),
        Transform::from_xyz(150., 0., 0.),
        GlobalTransform::from_xyz(150., 0., 0.),
    ));
    app.world_mut().spawn((Camera3d::default(), StudioCamera));
    app.update();
    assert_eq!(app.world().get::<CreatureVisualRig>(actor).unwrap().tier, RenderTier::Far);
}

#[test]
fn provisional_limbs_are_posed_and_removed_without_rebaking_the_body() {
    use ferracotta_core::{AttachmentAnchor, PartCatalog, SymmetryMode};
    let mut app = app();
    let original = CreatureBlueprint::preset_serpent();
    let actor = app.world_mut().spawn((CreatureBlueprintComponent::new(original.clone()), RenderTier::Near)).id();
    app.update();
    let rig = app.world().get::<CreatureVisualRig>(actor).unwrap();
    let root = rig.root;
    let body = rig.body_entity;
    let original_body = app.world().get::<Mesh3d>(body).unwrap().clone();
    let saved_digest = rig.last_digest;
    let bakes = app.world().resource::<CreatureMeshCache>().field_bakes;
    let mut draft = original.clone();
    let catalog = PartCatalog::starter_library();
    let leg = catalog.get("leg-stout").unwrap();
    let id = ferracotta_core::topology::place(
        &mut draft,
        leg,
        None,
        AttachmentAnchor::SdfSurface {
            spine_segment: 3,
            t: 0.68,
            radial_dir: [1., 0., 0.],
            embed_depth: leg.default_embed_depth,
        },
        SymmetryMode::BilateralX,
    )
    .unwrap();
    let preview = std::sync::Arc::new(draft.clone());
    app.world_mut().entity_mut(actor).insert(PlacementPreview(preview.clone()));
    app.update();
    let rig = app.world().get::<CreatureVisualRig>(actor).unwrap();
    let left = rig.parts[&PartKey::Part(id, true)].entity;
    let right = rig.parts[&PartKey::Part(id, false)].entity;
    assert_ne!(left, right);
    assert_eq!(rig.last_pose.as_ref().unwrap().limbs.iter().filter(|l| l.attachment_id == id).count(), 2);
    assert_eq!(app.world().get::<CreatureBlueprintComponent>(actor).unwrap().blueprint, original);
    assert_eq!(app.world().get::<Mesh3d>(body).unwrap().0, original_body.0);
    assert_eq!(app.world().resource::<CreatureMeshCache>().field_bakes, bakes);
    app.world_mut().entity_mut(actor).remove::<PlacementPreview>();
    app.update();
    let rig = app.world().get::<CreatureVisualRig>(actor).unwrap();
    assert_eq!(rig.root, root);
    assert_eq!(rig.last_digest, saved_digest);
    assert!(app.world().get_entity(left).is_err() && app.world().get_entity(right).is_err());
    app.world_mut().entity_mut(actor).insert(PlacementPreview(preview));
    app.update();
    app.world_mut().entity_mut(actor).remove::<PlacementPreview>();
    let mut comp = app.world_mut().get_mut::<CreatureBlueprintComponent>(actor).unwrap();
    comp.blueprint = draft.clone();
    comp.mark_dirty();
    app.update();
    let rig = app.world().get::<CreatureVisualRig>(actor).unwrap();
    assert!(!rig.previewing);
    assert_eq!(rig.last_digest, draft.visual_digest());
    assert!(rig.parts.contains_key(&PartKey::Part(id, false)));
    assert!(app.world().resource::<CreatureMeshCache>().field_bakes > bakes);
}

#[test]
fn flat_foot_keeps_locomotion_feet_level_and_tail_fin_follows_bone() {
    use ferracotta_core::SymmetryMode;
    let mut app = app();
    let catalog = ferracotta_core::PartCatalog::starter_library();
    let mut bp = CreatureBlueprint::preset_blank();
    let add_part = |bp: &mut CreatureBlueprint, id: &str, seg: u8, dir: [f32; 3], sym: SymmetryMode| {
        let desc = catalog.get(id).expect("catalog part");
        ferracotta_core::topology::place(
            bp,
            desc,
            None,
            ferracotta_core::AttachmentAnchor::SdfSurface {
                spine_segment: seg,
                t: 0.5,
                radial_dir: dir,
                embed_depth: desc.default_embed_depth,
            },
            sym,
        )
        .unwrap()
    };
    let talon_id = add_part(&mut bp, "leg-digitigrade", 0, [1., -0.3, 0.], SymmetryMode::BilateralX);
    let web_id = add_part(&mut bp, "leg-stout", 0, [1., -0.3, 0.], SymmetryMode::BilateralX);
    bp.attachments.iter_mut().find(|a| a.id == web_id).unwrap().limb_chain.as_mut().unwrap().end_effector =
        ferracotta_core::EndEffectorKind::Webbed;
    let pad_id = add_part(&mut bp, "leg-stout", 1, [1., -0.3, 0.], SymmetryMode::BilateralX);
    bp.attachments.iter_mut().find(|a| a.id == pad_id).unwrap().limb_chain.as_mut().unwrap().end_effector =
        ferracotta_core::EndEffectorKind::Pad;
    let flipper_leg_id = add_part(&mut bp, "leg-stout", 1, [1., -0.3, 0.], SymmetryMode::BilateralX);
    bp.attachments.iter_mut().find(|a| a.id == flipper_leg_id).unwrap().limb_chain.as_mut().unwrap().end_effector =
        ferracotta_core::EndEffectorKind::Flipper;
    let tail_fin_id = add_part(&mut bp, "tail-fin", 0, [0., 0.1, 1.], SymmetryMode::Centerline);

    let actor = app.world_mut().spawn(CreatureBlueprintComponent::new(bp)).id();
    app.update();
    let rig = app.world().get::<CreatureVisualRig>(actor).unwrap();
    for (name, id) in [
        ("leg-digitigrade", talon_id),
        ("leg-frog", web_id),
        ("leg-gecko", pad_id),
        ("leg-stout flipper", flipper_leg_id),
    ] {
        let skin = rig.parts[&PartKey::Part(id, false)].skin.as_ref().expect("leg skin");
        assert!(skin.flat_foot, "{name} should enable flat_foot");
    }
    let tail_skin = rig.parts[&PartKey::Part(tail_fin_id, false)].skin.as_ref().expect("tail skin");
    assert!(!tail_skin.flat_foot, "tail-fin must follow its tail bone (flat_foot == false)");
}

#[test]
fn removing_creature_ground_while_paused_restores_authored_pose() {
    let mut app = app();
    let ramp =
        CreatureGround::triangles(vec![[Vec3::new(-2., -0.4, -2.), Vec3::new(2., 0.4, -2.), Vec3::new(0., 0., 2.)]]);
    let actor = app
        .world_mut()
        .spawn((
            CreatureBlueprintComponent::new(CreatureBlueprint::preset_biped()),
            CreatureAnimationDriver { paused: true, ..default() },
            RenderTier::Near,
            ramp,
        ))
        .id();
    app.update();
    let grounded_pose = app.world().get::<CreatureVisualRig>(actor).unwrap().last_pose.clone().unwrap();

    // Remove CreatureGround while paused — feet must revert to the level authored pose on next update.
    app.world_mut().entity_mut(actor).remove::<CreatureGround>();
    app.update();
    let ungrounded_pose = app.world().get::<CreatureVisualRig>(actor).unwrap().last_pose.clone().unwrap();
    let foot_y = |pose: &ferracotta_core::SolvedCreaturePose| -> Vec<f32> {
        pose.limbs
            .iter()
            .filter(|l| l.role == ferracotta_core::PartRole::LocomotionLimb)
            .map(|l| l.joints.last().unwrap()[1])
            .collect()
    };
    let g = foot_y(&grounded_pose);
    let u = foot_y(&ungrounded_pose);
    assert!((g[0] - g[1]).abs() > 0.04, "ramp should offset left/right feet vertically: {g:?}");
    assert!((u[0] - u[1]).abs() < 0.01, "removing CreatureGround while paused failed to restore level pose: {u:?}");
}

#[test]
fn multi_creature_isolation_and_lod_auto_distance_switching() {
    let mut app = app();
    let cam = app.world_mut().spawn((Camera3d::default(), Transform::from_xyz(0., 1., 2.))).id();
    let a = app
        .world_mut()
        .spawn((CreatureBlueprintComponent::new(CreatureBlueprint::preset_biped()), RenderTier::Auto))
        .id();
    let b = app
        .world_mut()
        .spawn((
            CreatureBlueprintComponent::new(CreatureBlueprint::preset_biped()),
            Transform::from_xyz(1.2, 0., 0.),
            RenderTier::Auto,
        ))
        .id();
    app.update();
    assert_eq!(app.world().get::<CreatureVisualRig>(a).unwrap().tier, RenderTier::Near);
    assert_eq!(app.world().get::<CreatureVisualRig>(b).unwrap().tier, RenderTier::Near);

    // Move camera past Mid threshold (> 4.8 * 1.10) then Far threshold (> 10.5 * 1.10).
    *app.world_mut().get_mut::<Transform>(cam).unwrap() = Transform::from_xyz(0., 1., 7.5);
    app.update();
    app.update();
    assert_eq!(app.world().get::<CreatureVisualRig>(a).unwrap().tier, RenderTier::Mid);
    *app.world_mut().get_mut::<Transform>(cam).unwrap() = Transform::from_xyz(0., 1., 14.0);
    app.update();
    app.update();
    assert_eq!(app.world().get::<CreatureVisualRig>(a).unwrap().tier, RenderTier::Far);

    // Despawning creature A leaves creature B's rig & body handle completely intact.
    let b_body = app.world().get::<CreatureVisualRig>(b).unwrap().body_entity;
    app.world_mut().entity_mut(a).despawn();
    app.update();
    assert!(app.world().get_entity(b_body).is_ok());
    assert_eq!(app.world().get::<CreatureVisualRig>(b).unwrap().body_entity, b_body);
}

#[test]
fn sleeping_closes_imported_eyes_and_waking_restores_the_original_mesh() {
    let mut app = app();
    let mut bp = CreatureBlueprint::preset_biped();
    let eye = bp.attachments.iter_mut().find(|a| a.role == PartRole::VisionOrgan).unwrap();
    eye.part_id = "mesh".into();
    eye.design.source = Some(std::sync::Arc::new(ferracotta_core::SourceMesh {
        vertices: vec![[-0.08, 0., 0.], [0.08, 0., 0.], [0., 0.06, 0.], [0., 0., 0.04]],
        triangles: vec![[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]],
        colors: vec![],
        rest: vec![],
        contacts: vec![],
    }));
    let actor = app
        .world_mut()
        .spawn((
            CreatureBlueprintComponent::new(bp),
            CreatureAnimationDriver { paused: true, ..default() },
            RenderTier::Near,
        ))
        .id();
    app.update();
    app.update();
    let world = app.world_mut();
    let (entity, lid) = world.query::<(Entity, &Eyelids)>().iter(world).find(|(_, l)| l.imported).unwrap();
    let open = lid.open.clone();
    for activity in [AnimationActivity::Sleeping, AnimationActivity::Idle] {
        app.world_mut().get_mut::<CreatureAnimationDriver>(actor).unwrap().activity = activity;
        app.update();
        assert_eq!(app.world().get::<Mesh3d>(entity).unwrap().0 == open, activity == AnimationActivity::Idle);
    }
}

#[test]
fn eye_blink_and_expression_lid_step_respect_far_tier_and_sleep() {
    assert!(lid_step(AnimationActivity::Idle, 2.39) >= 8);
    assert!(lid_step(AnimationActivity::Idle, 6.99) >= 8);
    assert_eq!(lid_step(AnimationActivity::Sleeping, 0.0), 10);

    let mut app = app();
    let actor = app
        .world_mut()
        .spawn((
            CreatureBlueprintComponent::new(CreatureBlueprint::preset_biped()),
            CreatureAnimationDriver {
                paused: true,
                time_sec: 2.39,
                expression: CreatureExpression::Pained,
                ..default()
            },
            RenderTier::Far,
        ))
        .id();
    app.update();
    app.update();
    let eye_step = |w: &mut World| -> u8 { w.query::<&Eyelids>().iter(w).next().unwrap().step };
    // Non-sleeping Far tier forces lids open (step == 0).
    assert_eq!(eye_step(app.world_mut()), 0);

    // Sleeping at Far tier closes eyes fully (step == 10).
    app.world_mut().get_mut::<CreatureAnimationDriver>(actor).unwrap().activity = AnimationActivity::Sleeping;
    app.update();
    assert_eq!(eye_step(app.world_mut()), 10);

    // Near tier honors mood floors (Pained >= 4, Tired >= 3, Happy >= 2).
    *app.world_mut().get_mut::<RenderTier>(actor).unwrap() = RenderTier::Near;
    app.update();
    for (expr, floor) in
        [(CreatureExpression::Pained, 4), (CreatureExpression::Tired, 3), (CreatureExpression::Happy, 2)]
    {
        let mut d = app.world_mut().get_mut::<CreatureAnimationDriver>(actor).unwrap();
        d.activity = AnimationActivity::Idle;
        d.time_sec = 0.0;
        d.expression = expr;
        app.update();
        assert_eq!(eye_step(app.world_mut()), floor, "expression {expr:?} floor mismatch");
    }
}

#[test]
fn host_can_open_or_close_bound_eyelids_even_while_the_pose_clock_is_paused() {
    use ferracotta_core::rig::{apply, Change, Primitive};
    let mut bp = CreatureBlueprint::preset_blank();
    for action in [
        Change::New { shape: Primitive::Ball },
        Change::Add {
            name: "Lid".into(),
            parent: "Root".into(),
            position: [0.3, 0.6, 0.],
            radius: 0.08,
            grow: true,
            weld: false,
        },
        Change::Flex { bone: "Lid".into(), degrees: [80., 0., 0.] },
        Change::Key { name: "Close".into(), time: 1. },
        Change::Eyelids { name: Some("Close".into()) },
    ] {
        apply(&mut bp, &action).unwrap();
    }
    let mut app = app();
    let owner = app
        .world_mut()
        .spawn((
            CreatureBlueprintComponent::new(bp),
            RenderTier::Near,
            CreatureAnimationDriver { paused: true, time_sec: 2.39, ..default() },
        ))
        .id();
    app.update();
    let body = app.world().get::<CreatureVisualRig>(owner).unwrap().body_entity;
    let lid = app.world().get::<SkinnedMesh>(body).unwrap().joints[1];
    let bend =
        |app: &App| app.world().get::<Transform>(lid).unwrap().rotation.angle_between(Quat::IDENTITY).to_degrees();
    assert!((bend(&app) - 80.).abs() < 0.01);
    for (amount, target) in [(0., 0.), (0.5, 40.), (0.2, 16.)] {
        app.world_mut().entity_mut(owner).insert(EyelidClosure(amount));
        app.update();
        assert!((bend(&app) - target).abs() < 0.01);
    }
    app.world_mut().entity_mut(owner).remove::<EyelidClosure>();
    app.update();
    assert!((bend(&app) - 80.).abs() < 0.01);
}

#[test]
fn drowsiness_yawn_and_body_posture_drive_lids_ears_jaw_and_grounded_pivot() {
    let mut app = app();
    let bp = CreatureBlueprint::preset_biped();
    let actor = app
        .world_mut()
        .spawn((
            CreatureBlueprintComponent::new(bp.clone()),
            CreatureAnimationDriver { paused: true, time_sec: 0.0, ..default() },
            RenderTier::Near,
        ))
        .id();
    app.update();
    app.update();

    let rig = app.world().get::<CreatureVisualRig>(actor).unwrap();
    let ear_entity = bp
        .attachments
        .iter()
        .find(|a| a.role == PartRole::HearingOrgan)
        .and_then(|a| rig.parts.get(&PartKey::Part(a.id, false)))
        .map(|p| p.entity)
        .expect("preset biped ear");
    let jaw_entity = bp
        .attachments
        .iter()
        .find(|a| a.role == PartRole::Mouth)
        .and_then(|a| rig.parts.get(&PartKey::Jaw(a.id, false)))
        .map(|p| p.entity);
    let neutral_ear = app.world().get::<Transform>(ear_entity).unwrap().rotation;
    let neutral_jaw = jaw_entity.map(|e| app.world().get::<Transform>(e).unwrap().rotation);
    let eye_step = |w: &mut World| -> u8 { w.query::<&Eyelids>().iter(w).next().unwrap().step };
    assert_eq!(eye_step(app.world_mut()), 0);

    // Gradual drowsiness droops eyelids and ears without forcing Tired expression.
    {
        let mut d = app.world_mut().get_mut::<CreatureAnimationDriver>(actor).unwrap();
        d.drowsiness = 0.85;
        d.body_rotation = Quat::from_rotation_x(0.06);
    }
    app.update();
    let drowsy_step = eye_step(app.world_mut());
    assert!(drowsy_step >= 4, "expected drowsy lid droop >= 4, got {drowsy_step}");
    let drowsy_ear = app.world().get::<Transform>(ear_entity).unwrap().rotation;
    assert!(neutral_ear.angle_between(drowsy_ear) > 0.15, "drowsiness should visibly relax ears");

    // Lowest foot support compensation keeps the lowest locomotion foot at its exact
    // unrotated grounded height (neither clipping below nor floating above ground)
    // across Idle/Moving pitch, roll, and combined body_rotation.
    let base_driver = CreatureAnimationDriver { visual_scale: 0.70, turntable_yaw: std::f32::consts::PI, ..default() };
    for (activity, time_sec) in [(AnimationActivity::Idle, 0.0), (AnimationActivity::Moving, 0.35)] {
        let test_pose = solve_creature_pose(&bp, activity, time_sec, 0.75, 0.0);
        let base_tf = visual_transform(&base_driver, &test_pose);
        let base_min_y = test_pose
            .limbs
            .iter()
            .filter(|l| l.role == PartRole::LocomotionLimb)
            .filter_map(|l| l.joints.last())
            .map(|&foot| base_tf.transform_point(Vec3::from_array(foot)).y)
            .fold(f32::INFINITY, f32::min);
        for rot in [
            Quat::from_rotation_x(0.10),
            Quat::from_rotation_x(-0.12),
            Quat::from_rotation_z(0.10),
            Quat::from_rotation_x(0.08) * Quat::from_rotation_z(-0.09),
        ] {
            let tilted_driver = CreatureAnimationDriver { body_rotation: rot, ..base_driver.clone() };
            let tilted_tf = visual_transform(&tilted_driver, &test_pose);
            let tilted_min_y = test_pose
                .limbs
                .iter()
                .filter(|l| l.role == PartRole::LocomotionLimb)
                .filter_map(|l| l.joints.last())
                .map(|&foot| tilted_tf.transform_point(Vec3::from_array(foot)).y)
                .fold(f32::INFINITY, f32::min);
            assert!(
                (tilted_min_y - base_min_y).abs() < 1e-4,
                "activity {activity:?} rot {rot:?} shifted lowest foot off ground: tilted {tilted_min_y} vs base {base_min_y}"
            );
        }
    }

    // Yawn squints lids further, lifts ears out of droop, and opens articulated jaw if present.
    {
        let mut d = app.world_mut().get_mut::<CreatureAnimationDriver>(actor).unwrap();
        d.yawn = 1.0;
        d.body_rotation = Quat::from_rotation_x(-0.10);
    }
    app.update();
    let yawn_step = eye_step(app.world_mut());
    assert!(yawn_step > drowsy_step, "yawn squint ({yawn_step}) should exceed drowsy lid ({drowsy_step})");
    let yawn_ear = app.world().get::<Transform>(ear_entity).unwrap().rotation;
    assert!(drowsy_ear.angle_between(yawn_ear) > 0.15, "yawn should shift ears out of droop");
    if let (Some(e), Some(neutral)) = (jaw_entity, neutral_jaw) {
        let yawn_jaw = app.world().get::<Transform>(e).unwrap().rotation;
        assert!(neutral.angle_between(yawn_jaw) > 0.25, "yawn should open articulated jaw");
    }

    // Explicit EyelidClosure overrides drowsiness/yawn, and removing it restores drowsiness fallback.
    app.world_mut().entity_mut(actor).insert(EyelidClosure(0.0));
    app.update();
    assert_eq!(eye_step(app.world_mut()), 0, "explicit EyelidClosure(0.0) must override drowsiness/yawn");
    app.world_mut().entity_mut(actor).insert(EyelidClosure(0.8));
    app.update();
    assert_eq!(eye_step(app.world_mut()), 8, "explicit EyelidClosure(0.8) must set exact lid step");
    app.world_mut().entity_mut(actor).remove::<EyelidClosure>();
    app.update();
    assert_eq!(
        eye_step(app.world_mut()),
        yawn_step,
        "removing EyelidClosure must restore drowsiness/yawn lid fallback"
    );

    // Acute fear overrides drowsiness/yawn lid closure.
    app.world_mut().get_mut::<CreatureAnimationDriver>(actor).unwrap().expression = CreatureExpression::Afraid;
    app.update();
    assert_eq!(eye_step(app.world_mut()), 0, "Afraid must keep eyes wide open even when fatigued");
}
