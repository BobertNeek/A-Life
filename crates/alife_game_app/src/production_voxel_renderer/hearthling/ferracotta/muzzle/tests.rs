use super::*;
use bevy::{
    asset::AssetPlugin,
    render::view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured},
};
use bevy_ferracotta::{ferracotta_core::MeshConfig, FerracottaRuntimePlugin};

const AGES: [Form; 5] = [Form::Baby, Form::AdultFemale, Form::AdultMale, Form::Pregnant, Form::Elder];

fn actor(world: &mut World, family: &Family, form: Form, x: f32) -> Entity {
    world
        .spawn((
            Dressed { family: family.clone(), form },
            Transform::from_xyz(x, 0., 0.),
            Visibility::Inherited,
            Skin::new(family.form(form)),
            Driver {
                paused: true,
                time_sec: 0.,
                visual_scale: family.scale,
                turntable_yaw: std::f32::consts::PI,
                ..default()
            },
            RenderTier::Near,
        ))
        .id()
}

#[test]
fn kilnkin_yawns_bend_the_lower_lip_only_and_restore_the_rest_pose_on_all_five_forms() {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, AssetPlugin::default(), TransformPlugin))
        .init_asset::<Mesh>()
        .init_asset::<SkinnedMeshInverseBindposes>()
        .init_asset::<Shader>()
        .init_asset::<StandardMaterial>()
        .init_asset::<Image>()
        .add_plugins(FerracottaRuntimePlugin { mesh_config: MeshConfig::INTERACTIVE });
    install(&mut app);
    let family = Family::new(kilnkin().clone()).unwrap();
    let actors = AGES.map(|form| actor(app.world_mut(), &family, form, 0.));
    let changed = actor(app.world_mut(), &family, Form::Baby, 0.);
    let mut edited = app.world_mut().get_mut::<Skin>(changed).unwrap();
    let mouth = edited.blueprint.attachments.iter_mut().find(|a| a.role == PartRole::Mouth).unwrap();
    Arc::make_mut(mouth.design.source.as_mut().unwrap()).vertices[0][0] += 0.01;
    app.update();
    app.update();
    for (amount, sleeping) in [(0., false), (1., false), (0., false), (1., true)] {
        for id in actors {
            let mut driver = app.world_mut().get_mut::<Driver>(id).unwrap();
            driver.yawn = amount;
            driver.activity = if sleeping { AnimationActivity::Sleeping } else { AnimationActivity::Idle };
        }
        app.update();
        let w = app.world_mut();
        let mut jaws = w.query::<(Entity, &Jaw, &Mesh3d, &SkinnedMesh)>();
        let mut seen = std::collections::HashSet::new();
        for (entity, jaw, mesh, palette) in jaws.iter(w) {
            assert!(seen.insert(jaw.actor));
            assert_eq!(palette.joints, [entity, jaw.bone]);
            let pose = w.get::<Transform>(jaw.bone).unwrap();
            let assets = w.resource::<Assets<Mesh>>();
            let bound = assets.get(&mesh.0).unwrap();
            let neutral = assets.get(jaw.neutral).unwrap();
            assert!(!neutral.contains_attribute(Mesh::ATTRIBUTE_JOINT_INDEX));
            let Some(VertexAttributeValues::Float32x3(points)) = bound.attribute(Mesh::ATTRIBUTE_POSITION) else {
                panic!()
            };
            let Some(VertexAttributeValues::Float32x4(weights)) = bound.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT) else {
                panic!()
            };
            let mut opened: f32 = 0.;
            for (&p, &weights) in points.iter().zip(weights) {
                let p = Vec3::from_array(p);
                let delta = (pose.transform_point(p) - p) * weights[1];
                if p.y >= -0.022 || p.z <= -0.11 {
                    assert_eq!(delta, Vec3::ZERO);
                }
                opened = opened.max(-delta.y);
            }
            if amount > 0. && !sleeping {
                assert!(opened > 0.04 && opened < 0.07, "jaw excursion {opened}");
            } else {
                assert_eq!(opened, 0.);
            }
        }
        assert_eq!(seen, actors.into_iter().collect());
        assert!(!seen.contains(&changed));
    }
    // A mesh replacement can reuse the attachment entity. It must not
    // inherit a palette or leave a live bone from the previous sculpt.
    *app.world_mut().get_mut::<Skin>(actors[0]).unwrap() = Skin::new(CreatureBlueprint::preset_biped());
    app.update();
    app.update();
    let w = app.world_mut();
    assert_eq!(w.query::<&Jaw>().iter(w).count(), 4);
}
