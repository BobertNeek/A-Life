//! The first island frame can have thousands of queued meshes and still
//! draw bare ground. Let Bevy compile in the background, including the
//! alpha-masked foliage pass, while the player sees the opening artwork.
use super::*;
use bevy::{
    camera::visibility::NoFrustumCulling,
    core_pipeline::core_3d::Opaque3d,
    render::{
        render_phase::ViewBinnedRenderPhases, render_resource::PipelineCache, Render, RenderApp,
        RenderSystems,
    },
};
use std::sync::{
    atomic::{AtomicU8, Ordering},
    Arc,
};

const STREAMING: u8 = 0;
const CHECK_DRAWS: u8 = 1;
const FINISHED: u8 = 2;
const CHECK_HIGH_SHADOWS: u8 = 3;
const WARM_OTHER: u8 = 4;
const WARM_OTHER_HIGH: u8 = 5;
const CHECK_FINAL: u8 = 6;
const FADE: f32 = 0.45;
const TIMEOUT: f32 = 45.;

#[derive(Clone, Default, Resource)]
struct Opening(Arc<AtomicU8>);

#[derive(Component)]
struct Illustration;
#[derive(Component)]
struct Caption;

pub(super) fn install(app: &mut App) {
    let Some(render) = app.get_sub_app_mut(RenderApp) else {
        return;
    };
    let state = Opening::default();
    render.add_systems(
        Render,
        warm_alternate_projection
            .in_set(RenderSystems::PrepareAssets)
            .after(bevy::pbr::check_views_need_specialization)
            .run_if(resource_exists::<Opening>),
    );
    render.insert_resource(state.clone()).add_systems(
        Render,
        check_draws
            .in_set(RenderSystems::Cleanup)
            .run_if(resource_exists::<Opening>),
    );
    app.insert_resource(state)
        .add_systems(Update, reveal.run_if(resource_exists::<Opening>));
}

// Specialize the visible island materials for the other camera while the
// opening illustration is opaque. Bevy rebuilds the real key on the very
// next render frame. The gameplay camera and its picking ray never move.
fn warm_alternate_projection(
    state: Res<Opening>,
    mut keys: ResMut<bevy::pbr::ViewKeyCache>,
    mut changed: ResMut<bevy::pbr::ViewSpecializationTicks>,
    tick: bevy::ecs::system::SystemChangeTick,
) {
    use bevy::pbr::MeshPipelineKey as Key;
    let stage = state.0.load(Ordering::Acquire);
    if !matches!(stage, WARM_OTHER | WARM_OTHER_HIGH) {
        return;
    }
    let mask = Key::VIEW_PROJECTION_ORTHOGRAPHIC | Key::VIEW_PROJECTION_PERSPECTIVE;
    for (view, key) in keys.iter_mut() {
        let projection = *key & mask;
        if projection == Key::VIEW_PROJECTION_ORTHOGRAPHIC
            || projection == Key::VIEW_PROJECTION_PERSPECTIVE
        {
            key.toggle(mask);
            // High uses bilinear filtering in field view and Gaussian in
            // isometric view. Both flags participate in pipeline selection.
            if stage == WARM_OTHER_HIGH {
                key.remove(Key::SHADOW_FILTER_METHOD_RESERVED_BITS);
                if projection == Key::VIEW_PROJECTION_PERSPECTIVE {
                    key.insert(Key::SHADOW_FILTER_METHOD_GAUSSIAN);
                }
            }
            changed.insert(*view, tick.this_run());
        }
    }
    let _ = state
        .0
        .compare_exchange(stage, CHECK_FINAL, Ordering::AcqRel, Ordering::Acquire);
}

#[derive(Default)]
struct QuietFrames(u8);

impl QuietFrames {
    fn ready(&mut self, queued: bool, compiling: bool) -> bool {
        // A newly attached scene needs extraction, material preparation
        // and queueing. A single empty pipeline queue is not sufficient.
        self.0 = if queued && !compiling {
            self.0.saturating_add(1)
        } else {
            0
        };
        self.0 >= 4
    }
}

fn check_draws(
    mut commands: Commands,
    state: Res<Opening>,
    mut quiet: Local<QuietFrames>,
    opaque: Res<ViewBinnedRenderPhases<Opaque3d>>,
    cache: Res<PipelineCache>,
) {
    match state.0.load(Ordering::Acquire) {
        STREAMING | WARM_OTHER | WARM_OTHER_HIGH => return,
        stage @ (CHECK_DRAWS | CHECK_HIGH_SHADOWS | CHECK_FINAL) => {
            let queued = opaque.values().any(|p| {
                !p.multidrawable_meshes.is_empty()
                    || !p.batchable_meshes.is_empty()
                    || !p.unbatchable_meshes.is_empty()
            });
            if !quiet.ready(queued, cache.waiting_pipelines().next().is_some()) {
                return;
            }
            if stage != CHECK_FINAL {
                quiet.0 = 0;
                let next = if stage == CHECK_HIGH_SHADOWS {
                    WARM_OTHER_HIGH
                } else {
                    WARM_OTHER
                };
                let _ = state
                    .0
                    .compare_exchange(stage, next, Ordering::AcqRel, Ordering::Acquire);
                return;
            }
            state.0.store(FINISHED, Ordering::Release);
        }
        _ => {}
    }
    commands.remove_resource::<Opening>();
}

// Crop symmetrically at the edges without stretching the illustration.
fn cover(view: Vec2) -> Rect {
    let source = Vec2::new(1672., 941.);
    let size = view * (source / view.max(Vec2::ONE)).min_element();
    Rect::from_center_size(source * 0.5, size)
}

#[derive(Default)]
struct Transition {
    start: Option<f32>,
    fade: Option<f32>,
    warm_chunks: [Option<Entity>; 3],
}

#[allow(clippy::too_many_arguments)]
fn reveal(
    mut commands: Commands,
    state: Res<Opening>,
    settings: Option<Res<crate::production_voxel_renderer::settings_runtime::PlayerSettingsState>>,
    island: Option<Res<IslandAssets>>,
    water: Option<Res<water_surface::BakedWater>>,
    dressing: Option<Res<sanctuary_render::Dressing>>,
    time: Res<Time<Real>>,
    keys: Res<ButtonInput<KeyCode>>,
    server: Res<AssetServer>,
    window: Query<&Window, With<bevy::window::PrimaryWindow>>,
    mut picture: Query<(Entity, &mut ImageNode, &mut BackgroundColor), With<Illustration>>,
    mut caption: Query<&mut TextColor, With<Caption>>,
    chunks: Query<(Entity, &TerrainLod), Without<NoFrustumCulling>>,
    mut transition: Local<Transition>,
) {
    let now = time.elapsed_secs();
    let active = island.as_ref().is_some_and(|i| i.v2);
    let skip = !active || keys.any_just_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]);
    let rect = window.single().ok().map(|w| cover(w.size()));
    if transition.start.is_none() && !skip {
        transition.start = Some(now);
        // The benchmark can film the underlying world on the same timeline.
        if renderer_benchmark::enabled()
            && std::env::var("ALIFE_RENDER_SCENERY_TRACE").as_deref() == Ok("observe")
        {
            return;
        }
        commands
            .spawn((
                Name::new("First light"),
                Illustration,
                Node {
                    position_type: PositionType::Absolute,
                    width: percent(100),
                    height: percent(100),
                    ..default()
                },
                GlobalZIndex(99),
                Interaction::default(),
                BackgroundColor(Color::srgb(0.056, 0.086, 0.073)),
                ImageNode {
                    image: server.load("landscape/island-v2/first-light.png"),
                    image_mode: bevy::ui::widget::NodeImageMode::Stretch,
                    rect,
                    ..default()
                },
            ))
            .with_child((
                Caption,
                Node {
                    position_type: PositionType::Absolute,
                    bottom: percent(5),
                    width: percent(100),
                    ..default()
                },
                Text::new("Loading the island    •    Shift to skip"),
                TextLayout::new_with_justify(Justify::Center),
                TextFont {
                    font_size: 18.,
                    ..default()
                },
                TextColor(Color::srgb(1., 0.93, 0.79)),
                bevy::picking::Pickable::IGNORE,
            ));
        return;
    }
    let elapsed = now - transition.start.unwrap_or(now);
    // The overhead view can exclude every distant terrain mesh. Those
    // meshes have a different vertex layout, so merely warming the nearby
    // terrain leaves holes in the mountains on the first field view.
    if !skip && island.as_ref().is_some_and(|i| i.spawned) && transition.fade.is_none() {
        for (entity, lod) in &chunks {
            let sample = &mut transition.warm_chunks[lod.current];
            if sample.is_none() {
                commands.entity(entity).insert(NoFrustumCulling);
                *sample = Some(entity);
            }
        }
    }
    if state.0.load(Ordering::Acquire) == STREAMING
        && island.is_some_and(|i| i.spawned)
        && water.is_some()
        && dressing.is_none_or(|d| d.initial_scenes_attached())
    {
        let high = settings.is_some_and(|s| {
            s.applied.graphics.shadow_quality == crate::player_settings::ShadowQuality::High
        });
        state.0.store(
            if high {
                CHECK_HIGH_SHADOWS
            } else {
                CHECK_DRAWS
            },
            Ordering::Release,
        );
    }
    let ready = state.0.load(Ordering::Acquire) == FINISHED;
    let alpha = if skip {
        0.
    } else if ready || elapsed >= TIMEOUT {
        let t = ((now - *transition.fade.get_or_insert(now)) / FADE).clamp(0., 1.);
        1. - t * t * (3. - 2. * t)
    } else {
        1.
    };
    if alpha <= 0. {
        for entity in transition.warm_chunks.into_iter().flatten() {
            if let Ok(mut chunk) = commands.get_entity(entity) {
                chunk.remove::<NoFrustumCulling>();
            }
        }
        if let Ok((entity, ..)) = picture.single() {
            commands.entity(entity).despawn();
        }
        if active && renderer_benchmark::enabled() {
            eprintln!("island_opening seconds={elapsed:.3} ready={ready} skip={skip}");
        }
        state.0.store(FINISHED, Ordering::Release);
        commands.remove_resource::<Opening>();
    } else if let Ok((_, mut image, mut bg)) = picture.single_mut() {
        if image.rect != rect {
            image.rect = rect;
        }
        if alpha < 1. {
            image.color.set_alpha(alpha);
            bg.0.set_alpha(alpha);
            if let Ok(mut color) = caption.single_mut() {
                color.0.set_alpha(alpha);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bare_frames_and_late_foliage_restart_the_wait() {
        let mut frames = QuietFrames::default();
        for _ in 0..8 {
            assert!(!frames.ready(false, false));
        }
        for _ in 0..3 {
            assert!(!frames.ready(true, false));
        }
        assert!(!frames.ready(true, true));
        for _ in 0..3 {
            assert!(!frames.ready(true, false));
        }
        assert!(frames.ready(true, false));
    }

    #[test]
    fn opening_fills_tall_and_wide_windows_without_stretch() {
        for view in [Vec2::new(1280., 1024.), Vec2::new(3440., 1440.)] {
            let r = cover(view);
            assert!((r.width() / r.height() - view.x / view.y).abs() < 0.001);
            assert_eq!(r.center(), Vec2::new(836., 470.5));
            assert!(r.width() <= 1672.01 && r.height() <= 941.01);
        }
    }
}
