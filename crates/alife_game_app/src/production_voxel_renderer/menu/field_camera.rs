//! A separate 3D exposure photographs the player's composition, not the desktop,
//! HUD or menu. It neither pauses the world nor borrows the primary camera.
use super::*;
use bevy::{
    camera::RenderTarget,
    core_pipeline::{core_3d::Opaque3d, tonemapping::Tonemapping},
    light::ShadowFilteringMethod,
    render::{
        extract_component::{ExtractComponent, ExtractComponentPlugin},
        render_phase::ViewBinnedRenderPhases,
        render_resource::{PipelineCache, TextureFormat, TextureUsages},
        view::{screenshot::ScreenshotCaptured, ColorGrading, ExtractedView, Hdr},
        Render, RenderApp, RenderSystems,
    },
    tasks::{block_on, poll_once, IoTaskPool, Task},
};
use std::{
    io,
    sync::{
        atomic::{AtomicU8, Ordering},
        Arc,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
mod album;
mod plates;
pub(super) use album::{paper, PlateControl};

pub(super) fn latest_near_save(folder: &Path) -> Option<image::DynamicImage> {
    let latest = plates::index(&folder.join("field-photographs"))
        .ok()?
        .into_iter()
        .next()?;
    image::open(latest).ok()
}

#[derive(Resource, Default)]
pub(super) struct Shelf {
    folder: PathBuf,
    entries: Vec<PathBuf>,
    selected: usize,
    displayed: Option<PathBuf>,
    art: Option<Handle<Image>>,
    flight: Option<Flight>,
    write: Option<Task<io::Result<PathBuf>>>,
    failed: bool,
    kept: bool,
    album_open: bool,
}
struct Flight {
    camera: Entity,
    texture: Handle<Image>,
    started: Instant,
    readiness: PlateReadiness,
    shutter: Option<Entity>,
}

// Count complete render frames for this specific camera. Simulation updates can
// run ahead of pipeline compilation, especially on the first exposure.
#[derive(Clone, Component, Default, ExtractComponent)]
struct PlateReadiness(Arc<AtomicU8>);

impl PlateReadiness {
    fn observe(&self, has_scene: bool, compiling: bool) {
        let previous = self.0.load(Ordering::Relaxed);
        let next = if has_scene && !compiling {
            previous.saturating_add(1)
        } else {
            0
        };
        self.0.store(next, Ordering::Release);
    }

    fn ready(&self) -> bool {
        self.0.load(Ordering::Acquire) >= 2
    }
}

fn observe_plate(
    cameras: Query<(&ExtractedView, &PlateReadiness)>,
    opaque: Res<ViewBinnedRenderPhases<Opaque3d>>,
    cache: Res<PipelineCache>,
) {
    for (view, readiness) in &cameras {
        let drawn = opaque.get(&view.retained_view_entity).is_some_and(|phase| {
            !phase.multidrawable_meshes.is_empty()
                || !phase.batchable_meshes.is_empty()
                || !phase.unbatchable_meshes.is_empty()
        });
        readiness.observe(drawn, cache.waiting_pipelines().next().is_some());
    }
}

pub(super) fn install(app: &mut App) {
    app.add_plugins(ExtractComponentPlugin::<PlateReadiness>::default());
    if let Some(render) = app.get_sub_app_mut(RenderApp) {
        render.add_systems(Render, observe_plate.in_set(RenderSystems::Cleanup));
    }
    app.init_resource::<Shelf>().add_systems(
        Update,
        develop
            .after(super::handle_input)
            .before(super::sync_ui)
            .in_set(ProductionVoxelPresentationSet::RootReaders),
    );
}
fn refresh(s: &mut Shelf) -> io::Result<()> {
    s.entries = plates::index(&s.folder)?;
    s.selected = 0;
    s.displayed = None;
    Ok(())
}
fn expose(world: &mut World, s: &mut Shelf) -> bool {
    let Ok((pose, proj, camera, ambient, fog, tone, fxaa, msaa, shadows, grading, hdr)) = world
        .query_filtered::<(
            &Transform,
            &Projection,
            &Camera,
            &AmbientLight,
            &DistanceFog,
            &Tonemapping,
            &bevy_anti_alias::fxaa::Fxaa,
            &Msaa,
            &ShadowFilteringMethod,
            &ColorGrading,
            Option<&Hdr>,
        ), With<Fvr03ProductionVoxelCamera>>()
        .single(world)
    else {
        return false;
    };
    let (pose, projection, clear_color, ambient, fog, tonemapping, fxaa) = (
        *pose,
        proj.clone(),
        camera.clear_color,
        ambient.clone(),
        fog.clone(),
        *tone,
        fxaa.clone(),
    );
    let (msaa, shadows, grading, hdr) = (*msaa, *shadows, grading.clone(), hdr.is_some());
    let mut target = Image::new_target_texture(
        plates::WIDTH,
        plates::HEIGHT,
        TextureFormat::Rgba8UnormSrgb,
        None,
    );
    target.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    let texture = world.resource_mut::<Assets<Image>>().add(target);
    let readiness = PlateReadiness::default();
    let camera = world
        .spawn((
            Name::new("Disposable field camera"),
            Camera3d::default(),
            Camera {
                order: -2,
                clear_color,
                ..default()
            },
            RenderTarget::Image(texture.clone().into()),
            pose,
            projection,
            ambient,
            fog,
            tonemapping,
            msaa,
            shadows,
            grading,
            readiness.clone(),
            fxaa,
        ))
        .id();
    if hdr {
        world.entity_mut(camera).insert(Hdr);
    }
    s.flight = Some(Flight {
        camera,
        texture,
        readiness,
        started: Instant::now(),
        shutter: None,
    });
    s.failed = false;
    #[cfg(feature = "gpu-runtime")]
    if world.contains_resource::<bevy::ecs::message::Messages<spatial_audio::Cue>>() {
        world.write_message(spatial_audio::Cue::interface(spatial_audio::Sound::Shutter));
    }
    true
}
fn received(shot: On<ScreenshotCaptured>, mut shelf: ResMut<Shelf>, mut commands: Commands) {
    if shelf
        .flight
        .as_ref()
        .is_none_or(|s| s.shutter != Some(shot.entity))
    {
        return;
    }
    let flight = shelf.flight.take().unwrap();
    commands.entity(flight.camera).despawn();
    let image = shot.image.clone();
    let folder = shelf.folder.clone();
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    shelf.write = Some(IoTaskPool::get().spawn(async move {
        let rgba = image
            .try_into_dynamic()
            .map_err(io::Error::other)?
            .to_rgba8();
        plates::store(&folder, stamp, &rgba)
    }));
}
fn develop(world: &mut World) {
    let action = world.resource_mut::<MenuState>().plate_action.take();
    let viewing = world.resource::<MenuState>().screen == Screen::Photos;
    let shelf = world.resource::<Shelf>();
    if !viewing
        && !shelf.album_open
        && action.is_none()
        && shelf.flight.is_none()
        && shelf.write.is_none()
    {
        return;
    }
    let debug_mode = world
        .resource::<Fvr05ProductionUxStateResource>()
        .debug_mode;
    let can_expose = action == Some(Action::Expose)
        && !debug_mode
        && world
            .query_filtered::<&Window, With<PrimaryWindow>>()
            .iter(world)
            .next()
            .is_some_and(|w| w.focused);
    world.resource_scope(|world, mut s: Mut<Shelf>| {
        let ux = world.resource::<Fvr05ProductionUxStateResource>();
        let save = Path::new(&ux.settings.runtime_save_path);
        let managed = super::sanctuary::directory(ux);
        let root = if save.starts_with(&managed) {
            save
        } else {
            &ux.ui_settings_path
        };
        let folder = root
            .parent()
            .unwrap_or(Path::new("."))
            .join("field-photographs");
        if s.folder != folder && s.flight.is_none() && s.write.is_none() {
            s.folder = folder;
            s.failed = refresh(&mut s).is_err();
        }
        advance_exposure(world, &mut s, viewing);
        match action {
            Some(Action::Photos) => s.failed = refresh(&mut s).is_err(),
            Some(Action::Expose) if can_expose && s.flight.is_none() && s.write.is_none() => {
                let fired = expose(world, &mut s);
                s.failed = !fired;
                if fired {
                    if let Some(mut queue) =
                        world.get_resource_mut::<super::sanctuary_audio::AudioEventQueue>()
                    {
                        queue.push(super::sanctuary_audio::AudioCue::PhotoShutter);
                    }
                }
            }
            Some(Action::Older) => {
                s.selected = (s.selected + 1).min(s.entries.len().saturating_sub(1))
            }
            Some(Action::Newer) => s.selected = s.selected.saturating_sub(1),
            _ => {}
        }
        if viewing
            && (!s.album_open
                || s.entries.get(s.selected) != s.displayed.as_ref()
                || (s.entries.is_empty() && s.art.is_some()))
        {
            album::display_album(world, &mut s);
        } else if !viewing && s.album_open {
            album::hide_print(world);
        }
        s.album_open = viewing;
        album::show_lamps(world, &s, debug_mode);
    });
}

fn advance_exposure(world: &mut World, s: &mut Shelf, viewing: bool) {
    if let Some(flight) = s.flight.as_mut() {
        if flight.started.elapsed() > Duration::from_secs(30) {
            let flight = s.flight.take().unwrap();
            if let Ok(e) = world.get_entity_mut(flight.camera) {
                e.despawn();
            }
            if let Some(id) = flight.shutter {
                if let Ok(e) = world.get_entity_mut(id) {
                    e.despawn();
                }
            }
            s.failed = true;
        } else if flight.readiness.ready() && flight.shutter.is_none() {
            flight.shutter = Some(
                world
                    .spawn(Screenshot::image(flight.texture.clone()))
                    .observe(received)
                    .id(),
            );
        }
    }
    if let Some(done) = s.write.as_mut().and_then(|task| block_on(poll_once(task))) {
        s.write = None;
        match done {
            Ok(_) => {
                s.failed = viewing && refresh(s).is_err();
                s.kept = true;
            }
            Err(e) => {
                s.failed = true;
                warn!("Field camera could not keep this plate: {e}");
            }
        }
    }
}
#[test]
fn shutter_requires_consecutive_rendered_scene_frames_after_compilation() {
    let plate = PlateReadiness::default();
    let render = plate.clone();
    for _ in 0..5 {
        render.observe(false, false);
        assert!(!plate.ready());
    }
    render.observe(true, false);
    render.observe(true, true);
    render.observe(true, false);
    assert!(!plate.ready());
    render.observe(true, false);
    assert!(plate.ready());
    assert!(!PlateReadiness::default().ready());
}
impl Shelf {
    pub(super) fn available_in_mode(&self, action: Action, debug_mode: bool) -> bool {
        match action {
            Action::Older => self.selected + 1 < self.entries.len(),
            Action::Newer => self.selected != 0,
            Action::Expose => !debug_mode && self.flight.is_none() && self.write.is_none(),
            _ => true,
        }
    }
}
