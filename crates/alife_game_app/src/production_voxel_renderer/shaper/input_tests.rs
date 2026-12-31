use super::*;

fn app() -> App {
    let mut app = App::new();
    setup_input(&mut app);
    app.add_systems(Update, input);
    app.world_mut().spawn((Window { focused: true, resolution: (1280, 720).into(), ..default() }, PrimaryWindow));
    app
}

fn setup_input(app: &mut App) {
    app.add_message::<bevy::window::WindowEvent>()
        .insert_resource(creature_grounding::RenderedTerrainSurface::from_meshes([], 0.))
        .init_resource::<Tray>()
        .init_resource::<hearthling::ferracotta::kiln::Kiln>()
        .init_resource::<Time<Real>>()
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ButtonInput<MouseButton>>()
        .insert_resource(creature_grounding::SelectedTerrain(alife_world::island_v2_terrain()));
}

pub(in crate::production_voxel_renderer) fn path_app(x: f32, focused: bool) -> App {
    let mut app = app();
    setup_path(app.world_mut(), x, focused);
    app
}

fn setup_path(w: &mut World, x: f32, focused: bool) {
    use bevy::camera::{CameraProjection, ComputedCameraValues, PerspectiveProjection, RenderTargetInfo};

    let mut window = w.query::<&mut Window>().single_mut(w).unwrap();
    window.set_cursor_position(Some(Vec2::new(640., 360.)));
    window.focused = focused;
    let camera = Transform::from_xyz(x, 80., 195.).looking_at(Vec3::new(x, 0., 195.), Vec3::NEG_Z);
    w.spawn((
        Fvr03ProductionVoxelCamera { mode: Fvr03ProductionVoxelCameraMode::Orbit },
        Camera3d::default(),
        Camera {
            computed: ComputedCameraValues {
                target_info: Some(RenderTargetInfo { physical_size: UVec2::new(1280, 720), scale_factor: 1. }),
                clip_from_view: PerspectiveProjection { fov: 0.7, aspect_ratio: 16. / 9., near: 0.1, ..default() }
                    .get_clip_from_view(),
                ..default()
            },
            ..default()
        },
        GlobalTransform::from(camera),
    ));
    let mut tray = w.resource_mut::<Tray>();
    tray.act(Action::Toggle);
    tray.act(Action::Tab(Tab::Paths));
}

pub(super) fn island_world() -> alife_world::HeadlessWorld {
    let mut world = alife_world::HeadlessScenarioBuilder::new(1797992995685)
        .agent("walker", alife_core::OrganismId(1), Vec3f::ZERO)
        .build()
        .unwrap();
    world.enable_island_v2_for_new_game().unwrap();
    world
}

pub(super) fn oblique_brush_app(scene: &HeadlessWorld, hit: Vec3, sculpt: Option<Brush>) -> App {
    let terrain = scene.terrain().unwrap();
    let eye = Vec3::new(89., terrain.surface().bed_height(89., 193.).unwrap(), 193.) + Vec3::new(0.2, 15., 11.);
    let pose = Transform::from_translation(eye).looking_at(hit, Vec3::Y);
    let mut app = path_app(hit.x, true);
    let w = app.world_mut();
    w.insert_resource(creature_grounding::SelectedTerrain(terrain.clone()));
    *w.query_filtered::<&mut GlobalTransform, With<Fvr03ProductionVoxelCamera>>().single_mut(w).unwrap() =
        GlobalTransform::from(pose);
    if let Some(brush) = sculpt {
        let mut t = w.resource_mut::<Tray>();
        t.act(Action::Tab(Tab::Sculpt));
        t.act(Action::Tool(Tool::Brush(brush)));
    }
    app
}

#[test]
fn keyboard_can_open_and_cancel_without_a_pointer_on_the_island() {
    let mut app = app();
    for (key, opened) in [(KeyCode::F9, true), (KeyCode::Escape, false)] {
        app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(key);
        app.update();
        assert_eq!(app.world().resource::<Tray>().active(), opened, "{key:?}");
        assert!(!app.world().resource::<ButtonInput<KeyCode>>().just_pressed(key));
    }
}
