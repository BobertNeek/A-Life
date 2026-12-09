//! Preview the complete Norn Panda performance library. Arrows change clip, Space pauses,
//! F toggles spring motion and H toggles fur shadows.
use bevy::{gltf::Gltf, light::NotShadowCaster, prelude::*, scene::SceneInstanceReady};
use norn_fur::{NornFur, NornFurPlugin};
use std::{
    path::{Path, PathBuf},
    time::Duration,
};

const MODEL: &str = "creatures/norn_panda/norn_panda.glb";

#[derive(Resource)]
struct Library {
    model: Handle<Gltf>,
    asset_name: String,
    clips: Vec<(String, AnimationNodeIndex)>,
    current: usize,
    paused: bool,
    shadows: bool,
    warmup: u32,
    smoke: bool,
    requested: String,
}
#[derive(Component)]
struct Coat;
#[derive(Component)]
struct Performer;

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let smoke = args.iter().any(|v| v == "--smoke");
    let mut app = App::new();
    let supplied = args
        .windows(2)
        .find(|v| v[0] == "--model")
        .map(|v| PathBuf::from(&v[1]));
    let sibling = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|q| q.join("Norn Panda - game.glb")))
        .filter(|p| p.is_file());
    let model_file = supplied.or(sibling).unwrap_or_else(|| {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("assets")
            .join(MODEL)
    });
    let model_file = model_file.canonicalize().unwrap_or_else(|e| {
        panic!(
            "Cannot open {}. Supply --model <path to the game GLB>: {e}",
            model_file.display()
        )
    });
    let asset_dir = model_file
        .parent()
        .expect("model file needs a parent directory");
    let asset_name = model_file
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned();
    app.add_plugins(
        DefaultPlugins
            .set(AssetPlugin {
                file_path: asset_dir.to_string_lossy().into_owned(),
                ..default()
            })
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "Norn Panda".into(),
                    visible: !smoke,
                    resolution: (760, 740).into(),
                    ..default()
                }),
                ..default()
            }),
    )
    .add_plugins(NornFurPlugin)
    .insert_resource(ClearColor(Color::srgb(0.16, 0.13, 0.15)))
    .insert_resource(Library {
        model: default(),
        asset_name,
        clips: Vec::new(),
        current: 0,
        paused: false,
        shadows: true,
        warmup: 0,
        smoke,
        requested: args
            .windows(2)
            .find(|v| v[0] == "--clip")
            .map(|v| v[1].clone())
            .unwrap_or_else(|| "Easy breathing".into()),
    })
    .add_systems(Startup, studio)
    .add_observer(ready)
    .add_systems(Update, (controls, smoke_check))
    .run();
}

fn studio(mut commands: Commands, server: Res<AssetServer>, mut lib: ResMut<Library>) {
    lib.model = server.load(lib.asset_name.clone());
    commands.spawn((
        SceneRoot(server.load(GltfAssetLabel::Scene(0).from_asset(lib.asset_name.clone()))),
        NornFur::default(),
    ));
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(-0.68, 0.74, 2.0).looking_at(Vec3::new(0.0, 0.50, 0.0), Vec3::Y),
    ));
    commands.spawn((
        DirectionalLight {
            illuminance: 3000.0,
            shadows_enabled: true,
            ..default()
        },
        Transform::from_xyz(-2.0, 3.5, 2.2).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        DirectionalLight {
            illuminance: 1700.0,
            ..default()
        },
        Transform::from_xyz(2.0, 2.0, -1.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
}
#[allow(clippy::too_many_arguments)]
fn ready(
    event: On<SceneInstanceReady>,
    mut commands: Commands,
    mut lib: ResMut<Library>,
    roots: Query<(), With<NornFur>>,
    children: Query<&Children>,
    models: Res<Assets<Gltf>>,
    mut graphs: ResMut<Assets<AnimationGraph>>,
    mut players: Query<&mut AnimationPlayer>,
    handles: Query<&MeshMaterial3d<StandardMaterial>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if roots.get(event.entity).is_err() {
        return;
    }
    let Some(model) = models.get(&lib.model) else {
        return;
    };
    let mut named: Vec<_> = model
        .named_animations
        .iter()
        .map(|(n, h)| (n.to_string(), h.clone()))
        .collect();
    named.sort_by(|a, b| a.0.cmp(&b.0));
    let (graph, indices) = AnimationGraph::from_clips(named.iter().map(|(_, h)| h.clone()));
    lib.clips = named
        .into_iter()
        .zip(indices)
        .map(|((n, _), i)| (n, i))
        .collect();
    lib.current = lib
        .clips
        .iter()
        .position(|(name, _)| name == &lib.requested)
        .unwrap_or(0);
    let graph = graphs.add(graph);
    let fur = model.named_materials.get("Norn Panda | Masked fur");
    for e in children.iter_descendants(event.entity) {
        if let Ok(mut p) = players.get_mut(e) {
            p.play(lib.clips[lib.current].1).repeat();
            commands
                .entity(e)
                .insert((AnimationGraphHandle(graph.clone()), Performer));
        }
        if let Ok(h) = handles.get(e) {
            if fur == Some(&h.0) {
                if let Some(m) = materials.get_mut(&h.0) {
                    m.alpha_mode = AlphaMode::Mask(0.5);
                }
                commands.entity(e).insert(Coat);
            }
        }
    }
    info!("Norn Panda ready with {} clips", lib.clips.len());
}

fn controls(
    keys: Res<ButtonInput<KeyCode>>,
    mut lib: ResMut<Library>,
    mut p: Query<&mut AnimationPlayer, With<Performer>>,
    mut rigs: Query<&mut NornFur>,
    coats: Query<Entity, With<Coat>>,
    mut commands: Commands,
    mut windows: Query<&mut Window>,
) {
    if lib.clips.is_empty() {
        return;
    }
    if keys.just_pressed(KeyCode::ArrowRight) || keys.just_pressed(KeyCode::ArrowLeft) {
        let step = if keys.just_pressed(KeyCode::ArrowRight) {
            1
        } else {
            lib.clips.len() - 1
        };
        lib.current = (lib.current + step) % lib.clips.len();
        lib.paused = false;
        for mut player in &mut p {
            player.stop_all();
            player.play(lib.clips[lib.current].1).repeat();
        }
    }
    if keys.just_pressed(KeyCode::Space) {
        lib.paused = !lib.paused;
        for mut player in &mut p {
            if lib.paused {
                player.pause_all();
            } else {
                player.resume_all();
            }
        }
    }
    if keys.just_pressed(KeyCode::KeyF) {
        for mut rig in &mut rigs {
            rig.simulate = !rig.simulate;
        }
    }
    if keys.just_pressed(KeyCode::KeyH) {
        lib.shadows = !lib.shadows;
        for e in &coats {
            if lib.shadows {
                commands.entity(e).remove::<NotShadowCaster>();
            } else {
                commands.entity(e).insert(NotShadowCaster);
            }
        }
    }
    if lib.is_changed() {
        for mut window in &mut windows {
            window.title = format!(
                "Norn Panda  ·  {}  |  ← → clip   Space pause   F springs   H fur shadows",
                lib.clips[lib.current].0
            );
        }
    }
}
#[allow(clippy::too_many_arguments)]
fn smoke_check(
    mut lib: ResMut<Library>,
    time: Res<Time<Real>>,
    server: Res<AssetServer>,
    mut players: Query<&mut AnimationPlayer, With<Performer>>,
    mut rigs: Query<&mut NornFur>,
    coats: Query<&MeshMaterial3d<StandardMaterial>, With<Coat>>,
    materials: Res<Assets<StandardMaterial>>,
    joints: Query<(&Name, &GlobalTransform)>,
    mut exit: MessageWriter<AppExit>,
) {
    if !lib.smoke {
        return;
    }
    if time.elapsed() > Duration::from_secs(160) {
        panic!(
            "Norn asset timeout: {:?}",
            server.get_load_state(lib.model.id())
        );
    }
    if lib.clips.is_empty() || players.is_empty() || coats.is_empty() {
        return;
    }
    lib.warmup += 1;
    if lib.warmup == 3 {
        assert!(lib.clips.len() >= 80);
        let coat = coats.iter().next().unwrap();
        assert!(matches!(materials.get(&coat.0).unwrap().alpha_mode,AlphaMode::Mask(v) if v==0.5));
        let count = joints
            .iter()
            .filter(|(n, _)| n.as_str().starts_with("Fur."))
            .count();
        assert_eq!(count, 40);
        for mut rig in &mut rigs {
            rig.simulate = true;
        }
    }
    if lib.warmup >= 4 {
        let j = (lib.warmup - 4) as usize;
        if j < lib.clips.len() {
            for mut p in &mut players {
                p.stop_all();
                p.play(lib.clips[j].1).repeat().set_seek_time(0.34);
            }
        } else if j > lib.clips.len() + 5 {
            assert!(joints.iter().all(|(_, t)| t.translation().is_finite()));
            println!(
                "NORN_BEVY_OK {} clips, masked fur, 40 spring joints",
                lib.clips.len()
            );
            exit.write(AppExit::Success);
        }
    }
}
