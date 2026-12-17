//! An ordinary Bevy app without Studio, game assets, dialogs or Blender.
//! Pass a Ferracotta JSON filename to use a custom skin.
use bevy::{prelude::*, render::view::NoIndirectDrawing};
use bevy_ferracotta::{
    ferracotta_core::{AnimationActivity, CreatureBlueprint},
    CreatureAnimationDriver, CreatureBlueprintComponent, FerracottaRuntimePlugin,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut smoke = false;
    let mut creature = CreatureBlueprint::default();
    for arg in std::env::args_os().skip(1) {
        if arg == "--smoke" {
            smoke = true;
        } else {
            creature = CreatureBlueprint::from_json(&std::fs::read_to_string(arg)?)?;
        }
    }
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "A Ferracotta skin in Bevy".into(),
                    visible: !smoke,
                    ..default()
                }),
                ..default()
            })
            .set(bevy::render::RenderPlugin { synchronous_pipeline_compilation: smoke, ..default() }),
    )
    .add_plugins(FerracottaRuntimePlugin::default())
    .add_systems(Startup, move |mut commands: Commands| {
        commands.spawn((
            Camera3d::default(),
            NoIndirectDrawing,
            Transform::from_xyz(1.55, 1.15, -2.2).looking_at(Vec3::Y * 0.58, Vec3::Y),
        ));
        commands.spawn((
            DirectionalLight { illuminance: 11500., ..default() },
            Transform::from_xyz(3., 4., -3.).looking_at(Vec3::ZERO, Vec3::Y),
        ));
        // The host owns this entity and its transform. All generated visuals are children.
        commands.spawn((
            CreatureBlueprintComponent::new(creature.clone()),
            CreatureAnimationDriver { activity: AnimationActivity::Moving, speed: 0.65, ..default() },
        ));
    });
    if smoke {
        app.add_systems(
            Last,
            |mut frames: Local<u32>,
             rigs: Query<&bevy_ferracotta::CreatureVisualRig>,
             mut exit: MessageWriter<AppExit>| {
                *frames += 1;
                if *frames == 16 {
                    assert_eq!(rigs.iter().count(), 1);
                    exit.write(AppExit::Success);
                }
            },
        );
    }
    if !app.run().is_success() {
        return Err("Bevy exited with an error".into());
    }
    Ok(())
}
