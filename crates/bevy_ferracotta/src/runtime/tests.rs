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

