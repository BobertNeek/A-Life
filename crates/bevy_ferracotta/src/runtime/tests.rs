use super::*;
use bevy::{
    asset::AssetPlugin,
    mesh::skinning::{SkinnedMesh, SkinnedMeshInverseBindposes},
};

fn app() -> App {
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
        triangles: field.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect(),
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
