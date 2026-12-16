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
        .add_plugins(CreatureForgeRuntimePlugin { mesh_config: MeshConfig::INTERACTIVE });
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
fn tier_changes_preserve_host_and_rig_and_remove_distant_fur() {
    let mut app = app();
    let actor = app
        .world_mut()
        .spawn((CreatureBlueprintComponent::new(CreatureBlueprint::preset_biped()), RenderTier::Near))
        .id();
    app.world_mut().spawn((Camera3d::default(), bevy::render::view::NoIndirectDrawing));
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
