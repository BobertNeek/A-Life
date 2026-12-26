//! Let Bevy compile pipelines in the background while showing the opening artwork.
use super::*;
use crate::production_voxel_renderer::ui_kit::UiPointer;
use bevy::{
    camera::visibility::NoFrustumCulling,
    core_pipeline::core_3d::Opaque3d,
    render::{
        render_phase::ViewBinnedRenderPhases,
        render_resource::{CachedPipelineState, PipelineCache},
        Render, RenderApp, RenderSystems,
    },
};
use std::sync::{
    atomic::{AtomicU8, AtomicUsize, Ordering},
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
const STALL_TIMEOUT: f32 = 45.;

#[derive(Clone, Resource, Deref)]
pub(in crate::production_voxel_renderer) struct Opening(Arc<OpeningState>);

pub(in crate::production_voxel_renderer) struct OpeningState {
    stage: AtomicU8,
    compiled: AtomicUsize,
    illustration: Handle<Image>,
    _blit: Handle<bevy::shader::Shader>,
}

#[derive(Component)]
struct Illustration;
#[derive(Component)]
struct Caption;

pub(super) fn install(app: &mut App) {
    let Some(render) = app.get_sub_app_mut(RenderApp) else { return };
    // Bevy requests its final blit shader during RenderStartup. Load it with
    // the illustration before the island meshes can fill the compiler queue.
    let server = render.world().resource::<AssetServer>();
    let state = Opening(Arc::new(OpeningState {
        stage: AtomicU8::new(STREAMING),
        compiled: AtomicUsize::new(0),
        illustration: server.load("landscape/island-v2/first-light.png"),
        _blit: server.load("embedded://bevy_core_pipeline/blit/blit.wesl"),
    }));
    render.insert_resource(state.clone()).add_systems(
        Render,
        (
            warm_alternate_projection
                .in_set(RenderSystems::PrepareAssets)
                .after(bevy::pbr::check_views_need_specialization)
                .run_if(resource_exists::<Opening>),
            check_draws.in_set(RenderSystems::Cleanup).run_if(resource_exists::<Opening>),
        ),
    );
    app.insert_resource(state).add_systems(Update, reveal.run_if(resource_exists::<Opening>));
}

fn warm_alternate_projection(
    state: Res<Opening>,
    mut keys: ResMut<bevy::pbr::ViewKeyCache>,
    mut changed: ResMut<bevy::render::camera::DirtySpecializations>,
) {
    use bevy::pbr::MeshPipelineKey as Key;
    let stage = state.stage.load(Ordering::Acquire);
    if !matches!(stage, WARM_OTHER | WARM_OTHER_HIGH) {
        return;
    }
    let mask = Key::VIEW_PROJECTION_ORTHOGRAPHIC | Key::VIEW_PROJECTION_PERSPECTIVE;
    for (view, key) in keys.iter_mut() {
        let proj = *key & mask;
        if proj == Key::VIEW_PROJECTION_ORTHOGRAPHIC || proj == Key::VIEW_PROJECTION_PERSPECTIVE {
            key.toggle(mask);
            if stage == WARM_OTHER_HIGH {
                key.remove(Key::SHADOW_FILTER_METHOD_RESERVED_BITS);
                if proj == Key::VIEW_PROJECTION_PERSPECTIVE {
                    key.insert(Key::SHADOW_FILTER_METHOD_GAUSSIAN);
                }
            }
            changed.views.insert(*view);
        }
    }
    let _ = state.stage.compare_exchange(stage, CHECK_FINAL, Ordering::AcqRel, Ordering::Acquire);
}

#[derive(Default)]
struct QuietFrames(u8);
impl QuietFrames {
    fn ready(&mut self, queued: bool, compiling: bool) -> bool {
        self.0 = if queued && !compiling { self.0.saturating_add(1) } else { 0 };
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
    let compiled = cache.pipelines().filter(|p| matches!(p.state, CachedPipelineState::Ok(_))).count();
    state.compiled.store(compiled, Ordering::Relaxed);
    match state.stage.load(Ordering::Acquire) {
        STREAMING | WARM_OTHER | WARM_OTHER_HIGH => return,
        stage @ (CHECK_DRAWS | CHECK_HIGH_SHADOWS | CHECK_FINAL) => {
            let queued = opaque.values().any(|p| {
                !p.multidrawable_meshes.is_empty() || !p.batchable_meshes.is_empty() || !p.unbatchable_meshes.is_empty()
            });
            if !quiet.ready(queued, cache.waiting_pipelines().next().is_some()) {
                return;
            }
            if stage != CHECK_FINAL {
                quiet.0 = 0;
                let _ = state.stage.compare_exchange(
                    stage,
                    if stage == CHECK_HIGH_SHADOWS { WARM_OTHER_HIGH } else { WARM_OTHER },
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                return;
            }
            state.stage.store(FINISHED, Ordering::Release);
        }
        _ => {}
    }
    commands.remove_resource::<Opening>();
}

fn cover(view: Vec2) -> Rect {
    let source = Vec2::new(1672., 941.);
    Rect::from_center_size(source * 0.5, view * (source / view.max(Vec2::ONE)).min_element())
}

#[derive(Default)]
struct Transition {
    start: Option<f32>,
    fade: Option<f32>,
    last_progress: f32,
    compiled: usize,
    warm_chunks: [Option<Entity>; 3],
}

impl Transition {
    // A fixed deadline can expose a blank sky while the other camera is
    // still compiling. Keep the escape hatch for genuinely stalled loads.
    fn stalled(&mut self, elapsed: f32, compiled: usize) -> bool {
        if compiled > self.compiled {
            self.compiled = compiled;
            self.last_progress = elapsed;
        }
        elapsed - self.last_progress >= STALL_TIMEOUT
    }
}

// The demo and older worlds have no v2 water or sanctuary. They still need
// the render thread to confirm opaque draws and a quiet pipeline queue.
fn initial_draw_check(
    island: Option<&IslandAssets>,
    water: Option<&water_surface::BakedWater>,
    dressing: Option<&sanctuary_render::Dressing>,
    settings: Option<&crate::production_voxel_renderer::settings_runtime::PlayerSettingsState>,
) -> u8 {
    let Some(island) = island else { return CHECK_FINAL };
    if !island.spawned {
        return STREAMING;
    }
    if !island.v2 {
        return CHECK_FINAL;
    }
    if water.is_none() || dressing.is_some_and(|d| !d.initial_scenes_attached()) {
        return STREAMING;
    }
    if settings.is_some_and(|s| s.applied.graphics.shadow_quality == crate::player_settings::ShadowQuality::High) {
        CHECK_HIGH_SHADOWS
    } else {
        CHECK_DRAWS
    }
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
    window: Query<&Window, With<bevy::window::PrimaryWindow>>,
    mut picture: Query<(Entity, &mut ImageNode, &mut BackgroundColor), With<Illustration>>,
    mut caption: Query<&mut TextColor, With<Caption>>,
    chunks: Query<(Entity, &TerrainLod), Without<NoFrustumCulling>>,
    mut transition: Local<Transition>,
) {
    let now = time.elapsed_secs();
    let skip = keys.any_just_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]);
    let rect = window.single().ok().map(|w| cover(w.size()));
    if transition.start.is_none() && !skip {
        transition.start = Some(now);
        if renderer_benchmark::enabled() && std::env::var("ALIFE_RENDER_SCENERY_TRACE").as_deref() == Ok("observe") {
            return;
        }
        commands
            .spawn((
                Name::new("First light"),
                Illustration,
                Node { position_type: PositionType::Absolute, width: percent(100), height: percent(100), ..default() },
                GlobalZIndex(99),
                UiPointer::default(),
                BackgroundColor(Color::srgb(0.056, 0.086, 0.073)),
                ImageNode {
                    image: state.illustration.clone(),
                    image_mode: bevy::ui::widget::NodeImageMode::Stretch,
                    rect,
                    ..default()
                },
            ))
            .with_child((
                Caption,
                Node { position_type: PositionType::Absolute, bottom: percent(5), width: percent(100), ..default() },
                Text::new(if island.is_some() {
                    "Loading the island    •    Shift to skip"
                } else {
                    "Loading the world    •    Shift to skip"
                }),
                TextLayout::justify(Justify::Center),
                TextFont::from_font_size(18.),
                TextColor(Color::srgb(1., 0.93, 0.79)),
                bevy::picking::Pickable::IGNORE,
            ));
        return;
    }
    let elapsed = now - transition.start.unwrap_or(now);
    if !skip && island.as_ref().is_some_and(|i| i.v2 && i.spawned) && transition.fade.is_none() {
        for (entity, lod) in &chunks {
            if transition.warm_chunks[lod.current].is_none() {
                commands.entity(entity).insert(NoFrustumCulling);
                transition.warm_chunks[lod.current] = Some(entity);
            }
        }
    }
    if state.stage.load(Ordering::Acquire) == STREAMING {
        let check = initial_draw_check(island.as_deref(), water.as_deref(), dressing.as_deref(), settings.as_deref());
        state.stage.store(check, Ordering::Release);
    }
    let ready = state.stage.load(Ordering::Acquire) == FINISHED;
    let alpha = if skip {
        0.
    } else if ready || transition.fade.is_some() || transition.stalled(elapsed, state.compiled.load(Ordering::Relaxed))
    {
        let t = ((now - *transition.fade.get_or_insert(now)) / FADE).clamp(0., 1.);
        1. - t * t * (3. - 2. * t)
    } else {
        1.
    };
    if alpha <= 0. {
        for e in transition.warm_chunks.into_iter().flatten() {
            if let Ok(mut c) = commands.get_entity(e) {
                c.remove::<NoFrustumCulling>();
            }
        }
        if let Ok((e, ..)) = picture.single() {
            commands.entity(e).despawn();
        }
        if renderer_benchmark::enabled() {
            commands.insert_resource(renderer_benchmark::WorldVisible);
            eprintln!("island_opening seconds={elapsed:.3} ready={ready} skip={skip}");
        }
        state.stage.store(FINISHED, Ordering::Release);
        commands.remove_resource::<Opening>();
    } else if let Ok((_, mut image, mut bg)) = picture.single_mut() {
        if image.rect != rect {
            image.rect = rect;
        }
        if alpha < 1. {
            image.color.set_alpha(alpha);
            bg.0.set_alpha(alpha);
            if let Ok(mut c) = caption.single_mut() {
                c.0.set_alpha(alpha);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_waits_for_draws_without_requiring_island_assets() {
        assert_eq!(initial_draw_check(None, None, None, None), CHECK_FINAL);
    }

    #[test]
    fn a_slow_compile_keeps_the_cover_until_progress_stops() {
        let mut transition = Transition::default();
        assert!(!transition.stalled(40., 5));
        assert!(!transition.stalled(70., 6));
        assert!(!transition.stalled(114., 6));
        assert!(transition.stalled(115., 6));
        assert!(Transition::default().stalled(STALL_TIMEOUT, 0));
    }

    #[test]
    fn both_draws_and_an_idle_pipeline_queue_are_required_for_four_frames() {
        for (queued, compiling) in [(false, false), (true, true)] {
            let mut quiet = QuietFrames::default();
            for _ in 0..3 {
                assert!(!quiet.ready(true, false));
            }
            assert!(!quiet.ready(queued, compiling));
            for _ in 0..3 {
                assert!(!quiet.ready(true, false));
            }
            assert!(quiet.ready(true, false));
        }
    }
}
