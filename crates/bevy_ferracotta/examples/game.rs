//! cargo run -p bevy_ferracotta --features editor --example game -- templates/tidepool
//! Accept or cancel to return to the game, then press E to edit the same actor.
use bevy::{prelude::*, render::view::NoIndirectDrawing};
use bevy_ferracotta::prelude::*;

#[derive(Component)]
struct Player;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut smoke = false;
    let mut template = StudioTemplate::default();
    for arg in std::env::args_os().skip(1) {
        if arg == "--smoke" {
            smoke = true;
        } else {
            template = StudioTemplate::from_directory(arg)?;
        }
    }

    let mut app = App::new();
    app.add_plugins(DefaultPlugins.set(WindowPlugin {
        primary_window: Some(Window {
            title: "Character creation   ·   E to edit".into(),
            resolution: if smoke { (480, 285).into() } else { (1280, 760).into() },
            visible: !smoke,
            focused: !smoke,
            ..default()
        }),
        ..default()
    }));
    template.install(&mut app)?;
    app.add_systems(Startup, setup).add_systems(Update, handle_editor);
    if smoke {
        app.add_systems(Update, check_sessions.after(handle_editor));
    }
    if !app.run().is_success() {
        return Err("Bevy exited with an error".into());
    }
    Ok(())
}

fn setup(mut commands: Commands, mut session: ResMut<StudioSession>) {
    commands.spawn((
        Camera3d::default(),
        IsDefaultUiCamera,
        NoIndirectDrawing,
        Transform::from_xyz(1.55, 1.15, -2.2).looking_at(Vec3::Y * 0.58, Vec3::Y),
    ));
    commands.spawn((
        DirectionalLight { illuminance: 11500., ..default() },
        Transform::from_xyz(3., 4., -3.).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((Player, Transform::default()));
    session.open().expect("start character creation");
}

// The same game entity survives edits. Only the accepted appearance is replaced.
fn handle_editor(
    mut commands: Commands,
    mut session: ResMut<StudioSession>,
    keys: Res<ButtonInput<KeyCode>>,
    player: Single<(Entity, Option<&CreatureBlueprintComponent>), With<Player>>,
) {
    let (entity, skin) = *player;
    if let Some(result) = session.take_result() {
        if let StudioOutcome::Accepted(blueprint) = result {
            commands.entity(entity).insert(CreatureBlueprintComponent::new(*blueprint));
        }
    } else if !session.is_open() && keys.just_pressed(KeyCode::KeyE) {
        match skin {
            Some(skin) => session.edit(skin.blueprint.clone()),
            None => session.open(),
        }
        .expect("start another edit");
    }
}

// Run the full lifecycle with no OS input, including a discarded second edit.
fn check_sessions(
    mut frame: Local<u32>,
    mut session: ResMut<StudioSession>,
    player: Single<Option<&CreatureBlueprintComponent>, With<Player>>,
    mut draft: Query<&mut CreatureBlueprintComponent, (With<bevy_ferracotta::StudioCreatureRoot>, Without<Player>)>,
    cameras: Query<&Camera3d>,
    mut exit: MessageWriter<AppExit>,
) {
    *frame += 1;
    match *frame {
        6 => {
            assert!(session.is_open());
            assert_eq!(cameras.iter().count(), 2);
            draft.single_mut().unwrap().blueprint.name = "First".into();
            session.accept();
        }
        10 => {
            assert!(!session.is_open());
            assert_eq!(cameras.iter().count(), 1);
            assert!(draft.is_empty());
            let saved = player.as_ref().unwrap().blueprint.clone();
            assert_eq!(saved.name, "First");
            session.edit(saved).unwrap();
        }
        15 => {
            draft.single_mut().unwrap().blueprint.name = "Discarded".into();
            session.cancel();
        }
        20 => {
            assert!(!session.is_open());
            assert_eq!(cameras.iter().count(), 1);
            assert!(draft.is_empty());
            assert_eq!(player.as_ref().unwrap().blueprint.name, "First");
            exit.write(AppExit::Success);
        }
        _ => {}
    }
}
