//! In-engine screenshots, also usable when Windows desktop capture is unavailable.
use super::*;
mod motion;

/// Reproducible footing and sightline for native review captures.
pub(super) fn frame_review_camera(world: &mut World) {
    if !super::renderer_benchmark::enabled()
        && !(cfg!(debug_assertions) && std::env::var_os("ALIFE_GRAPHICS_CAPTURE_DIR").is_some())
    {
        return;
    }
    let Some(values) = std::env::var("ALIFE_GRAPHICS_CAPTURE_CAMERA")
        .ok()
        .and_then(|value| {
            value
                .split(',')
                .map(|part| part.trim().parse::<f32>())
                .collect::<Result<Vec<_>, _>>()
                .ok()
        })
    else {
        return;
    };
    let [x, y, z, tx, ty, tz, fov] = values.as_slice() else {
        return;
    };
    if !values.iter().all(|value| value.is_finite()) || !(0.35..1.5).contains(fov) {
        return;
    }
    let from = Vec3::new(*x, *y, *z);
    let target = Vec3::new(*tx, *ty, *tz);
    if from.distance_squared(target) < 0.01 {
        return;
    }
    for (mut camera, mut projection, mut view) in world
        .query::<(
            &mut Transform,
            &mut Projection,
            &mut Fvr03ProductionVoxelCamera,
        )>()
        .iter_mut(world)
    {
        *camera = Transform::from_translation(from).looking_at(target, Vec3::Y);
        *projection = Projection::Perspective(bevy::camera::PerspectiveProjection {
            fov: *fov,
            near: 0.12,
            far: 2600.,
            ..default()
        });
        view.mode = Fvr03ProductionVoxelCameraMode::Orbit;
    }
}
use bevy::ecs::system::{EntityCommands, SystemParam};
use bevy::prelude::{First, PostUpdate, Query, ViewVisibility};
use std::io::Write;

// Optional real-time camera track for repeatable motion and streaming reviews.
// Rows are [seconds, eye xyz, aim xyz, vertical fov]. The clock starts once
// the island is ready. Benchmark runs need no screenshot readback.
#[derive(Resource)]
struct CameraTrack {
    keys: Vec<[f32; 8]>,
    start: Option<f64>,
    follow: Option<WorldEntityId>,
}

/// Normalized viewport location for an unattended hover shot. This supplies
/// only a pick ray. It never changes OS focus, cursor position or buttons.
#[derive(Resource)]
pub(super) struct ReviewPointer(pub(super) Vec2);

fn review_flight(
    time: Res<Time<bevy::time::Real>>,
    island: Option<Res<island::IslandAssets>>,
    mut track: ResMut<CameraTrack>,
    follow: Option<ResMut<Fvr04ProductionCreatureFollowResource>>,
    mut cameras: Query<(
        &mut Transform,
        &mut Projection,
        &mut Fvr03ProductionVoxelCamera,
    )>,
) {
    if !island.is_some_and(|assets| assets.spawned) {
        return;
    }
    let now = time.elapsed_secs_f64();
    // In a follow shot only the lens is scripted. Let the ordinary camera
    // systems find and follow the actual resident, including age and pose.
    if let (Some(id), Some(mut state)) = (track.follow, follow) {
        state.set_if_neq(Fvr04ProductionCreatureFollowResource {
            enabled: true,
            target_stable_id: Some(id),
        });
    }
    let t = (now - *track.start.get_or_insert(now)) as f32;
    let keys = &track.keys;
    let i = keys
        .partition_point(|row| row[0] <= t)
        .clamp(1, keys.len() - 1);
    let (a, b) = (keys[i - 1], keys[i]);
    let u = ((t - a[0]) / (b[0] - a[0])).clamp(0., 1.);
    let key: [f32; 8] = std::array::from_fn(|j| a[j] + (b[j] - a[j]) * u);
    let [_, x, y, z, tx, ty, tz, fov] = key;
    let eye = Vec3::new(x, y, z);
    let aim = Vec3::new(tx, ty, tz);
    if eye.distance_squared(aim) < 0.01 {
        return;
    }
    for (mut transform, mut projection, mut view) in &mut cameras {
        if track.follow.is_none() {
            transform.set_if_neq(Transform::from_translation(eye).looking_at(aim, Vec3::Y));
        }
        *projection = Projection::Perspective(bevy::camera::PerspectiveProjection {
            fov,
            near: 0.12,
            far: 2600.,
            ..default()
        });
        view.mode = Fvr03ProductionVoxelCameraMode::Orbit;
    }
}

pub(super) fn install(app: &mut App) {
    if super::renderer_benchmark::enabled() {
        if std::env::var_os("ALIFE_GRAPHICS_CAPTURE_DIR").is_some() {
            if let Ok(raw) = std::env::var("ALIFE_GRAPHICS_CAPTURE_POINTER") {
                match serde_json::from_str::<[f32; 2]>(&raw) {
                    Ok([x, y]) if (0.0..1.0).contains(&x) && (0.0..1.0).contains(&y) => {
                        app.insert_resource(ReviewPointer(Vec2::new(x, y)));
                    }
                    _ => eprintln!(
                        "Invalid ALIFE_GRAPHICS_CAPTURE_POINTER, expected normalized [x,y]"
                    ),
                }
            }
        }
        if let Ok(value) = std::env::var("ALIFE_GRAPHICS_CAMERA_TRACK") {
            match serde_json::from_str::<Vec<[f32; 8]>>(&value) {
                Ok(keys)
                    if keys.len() >= 2
                        && keys.iter().all(|k| {
                            k.iter().all(|x| x.is_finite()) && (0.35..1.5).contains(&k[7])
                        })
                        && keys.windows(2).all(|w| w[0][0] < w[1][0]) =>
                {
                    let follow = std::env::var_os("ALIFE_GRAPHICS_CAPTURE_DIR")
                        .and_then(|_| std::env::var("ALIFE_GRAPHICS_CAPTURE_FOLLOW_ID").ok())
                        .and_then(|id| id.parse::<u64>().ok())
                        .map(WorldEntityId);
                    app.insert_resource(CameraTrack {
                        keys,
                        start: None,
                        follow,
                    })
                    .add_systems(First, review_flight);
                }
                _ => eprintln!("Invalid ALIFE_GRAPHICS_CAMERA_TRACK, using the player camera"),
            }
        }
    }
    app.init_resource::<PrimaryWindowScreenshot>()
        .init_resource::<ScreenshotWrites>()
        .add_systems(First, reset_screenshot_request)
        .add_systems(
            PostUpdate,
            // ViewVisibility is reset every frame and then marked by camera/light
            // checks. Read the finalized values, not the reset or previous frame.
            capture_player_view
                .after(bevy::transform::TransformSystems::Propagate)
                .after(
                    bevy::camera::visibility::VisibilitySystems::MarkNewlyHiddenEntitiesInvisible,
                ),
        );
}

#[derive(Default, Resource)]
struct PrimaryWindowScreenshot(Option<Entity>);

// PNG encoding a 1080p screenshot can take hundreds of milliseconds.
// Bound retained CPU images and finish outstanding writes on normal exit.
#[derive(Resource, Default)]
struct ScreenshotWrites(std::collections::VecDeque<bevy::tasks::Task<()>>);

impl Drop for ScreenshotWrites {
    fn drop(&mut self) {
        for task in self.0.drain(..) {
            bevy::tasks::block_on(task);
        }
    }
}

fn write_png(
    path: PathBuf,
) -> impl FnMut(
    bevy::prelude::On<bevy::render::view::screenshot::ScreenshotCaptured>,
    ResMut<ScreenshotWrites>,
) {
    move |shot, mut writes| {
        writes.0.retain(|job| !job.is_finished());
        if writes.0.len() >= 3 {
            if let Some(oldest) = writes.0.pop_front() {
                bevy::tasks::block_on(oldest);
            }
        }
        let image = shot.image.clone();
        let path = path.clone();
        writes
            .0
            .push_back(bevy::tasks::AsyncComputeTaskPool::get().spawn(async move {
                // Strip the brightness channel, as Bevy does for HDR screenshots.
                let result = image
                    .try_into_dynamic()
                    .map_err(|e| e.to_string())
                    .and_then(|image| image.into_rgb8().save(&path).map_err(|e| e.to_string()));
                if let Err(error) = result {
                    eprintln!("Could not save screenshot {}: {error}", path.display());
                }
            }));
    }
}

fn reset_screenshot_request(mut request: ResMut<PrimaryWindowScreenshot>) {
    // Drop only the frame's cache. Bevy owns in-flight requests and their cleanup.
    request.0 = None;
}

#[derive(SystemParam)]
pub(super) struct PrimaryWindowCapture<'w, 's> {
    commands: Commands<'w, 's>,
    request: ResMut<'w, PrimaryWindowScreenshot>,
}

impl PrimaryWindowCapture<'_, '_> {
    pub(super) fn request(&mut self) -> EntityCommands<'_> {
        // Bevy drops duplicate targets during extraction. Share this frame's
        // image while retaining every purpose's observer and output path.
        let entity = *self
            .request
            .0
            .get_or_insert_with(|| self.commands.spawn(Screenshot::primary_window()).id());
        self.commands.entity(entity)
    }
}

#[derive(Default)]
pub(super) struct CaptureSession {
    initialized: bool,
    directory: Option<PathBuf>,
    next_at: f64,
    count: u32,
    action_trace: Option<fs::File>,
    traced_tick: Option<u64>,
    traced_frames: u32,
    interval: f64,
    maximum: u32,
    motion: Option<motion::Motion>,
}

#[derive(SystemParam)]
pub(super) struct CaptureView<'w, 's> {
    island: Option<Res<'w, island::IslandAssets>>,
    cameras:
        Query<'w, 's, (&'static Transform, &'static Projection), With<Fvr03ProductionVoxelCamera>>,
    hand: Option<Res<'w, god_hand::HandInteraction>>,
    hand_pose: Query<'w, 's, (&'static Transform, &'static Visibility), With<god_hand::GodHand>>,
    hand_player: Query<'w, 's, &'static god_hand::HandPlayer>,
    selection: Res<'w, Fvr03ProductionVoxelSelectionResource>,
    #[cfg(feature = "gpu-runtime")]
    view_climate: Option<Res<'w, crate::bevy_shell::LastCommittedIslandClimate>>,
    models: Query<'w, 's, (&'static ChildOf, &'static hearthling::HearthlingModel)>,
}

#[allow(
    clippy::too_many_arguments,
    reason = "Bevy injects independent ECS system parameters."
)]
pub(super) fn capture_player_view(
    keyboard: Res<ButtonInput<KeyCode>>,
    time: Res<Time<bevy::time::Real>>,
    mut session: Local<CaptureSession>,
    ux: Res<Fvr05ProductionUxStateResource>,
    roots: bevy::prelude::Query<(
        Entity,
        &Fvr04ProductionCreatureVisualMarker,
        &Transform,
        Option<&hearthling::HearthlingVisual>,
    )>,
    bones: Query<(
        &hearthling::HearthlingPoseBone,
        &Name,
        &Transform,
        &GlobalTransform,
    )>,
    players: bevy::prelude::Query<&bevy::prelude::AnimationPlayer>,
    surface: Res<creature_grounding::RenderedTerrainSurface>,
    highlands: Option<Res<creature_grounding::SelectedTerrain>>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    #[cfg(feature = "gpu-runtime")] runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
    meshes: Res<Assets<Mesh>>,
    visible_meshes: Query<(&Mesh3d, &ViewVisibility)>,
    view: CaptureView,
    mut screenshots: PrimaryWindowCapture,
) {
    let CaptureView {
        island,
        cameras,
        hand,
        hand_pose,
        hand_player,
        selection,
        models,
        #[cfg(feature = "gpu-runtime")]
        view_climate,
    } = view;
    if !session.initialized {
        session.directory = std::env::var_os("ALIFE_GRAPHICS_CAPTURE_DIR").map(PathBuf::from);
        if let Some(path) = std::env::var_os("ALIFE_ACTION_TRACE_PATH") {
            match fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)
            {
                Ok(file) => session.action_trace = Some(file),
                Err(error) => eprintln!("Action trace could not open: {error}"),
            }
        }
        session.next_at = std::env::var("ALIFE_GRAPHICS_CAPTURE_START_SECONDS")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.)
            .unwrap_or(2.0);
        session.maximum = std::env::var("ALIFE_GRAPHICS_CAPTURE_MAX_FRAMES")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(256)
            .clamp(1, 4096);
        session.interval = std::env::var("ALIFE_GRAPHICS_CAPTURE_INTERVAL_SECONDS")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 1.0 / 30.0)
            .unwrap_or(0.125);
        if let (Some(dir), Ok(rate)) = (
            session.directory.as_deref(),
            std::env::var("ALIFE_GRAPHICS_CAPTURE_VIDEO_FPS"),
        ) {
            match motion::Motion::open(dir, rate.parse().unwrap_or(0), session.maximum) {
                Ok(recorder) => session.motion = Some(recorder),
                Err(error) => {
                    eprintln!("Could not start motion capture: {error}");
                    session.maximum = 0;
                }
            }
        }
        session.initialized = true;
    }
    // Fetch existing world speech only when writing evidence, without GPU readback.
    let active_utterances = || {
        #[cfg(feature = "gpu-runtime")]
        {
            runtime
                .as_ref()
                .map_or_else(Vec::new, |r| r.runtime.active_utterances())
        }
        #[cfg(not(feature = "gpu-runtime"))]
        {
            Vec::<alife_world::AudibleUtterance>::new()
        }
    };
    // Passive, bounded debug evidence. No extra neural readback or simulation changes.
    if session.action_trace.is_some() && session.traced_frames < 10_000 {
        if let Some(frame) = frame.as_ref() {
            let tick = frame.current.authoritative_world_tick.raw();
            if session.traced_tick != Some(tick) {
                let rows = frame.current.tick_summaries.iter().map(|s| {
                    let object = frame.current.objects().find(|o| o.organism_id == Some(s.organism_id));
                    let organism = object.and_then(|o| frame.current.organism(o.id));
                    let target = s.target_entity.and_then(|id| frame.current.object(id));
                    let motor_execution = s.motor_execution.as_ref().map(|trace| {
                        let receipts = trace.channel_receipts.iter().map(|receipt| {
                            let target = receipt.command.target
                                .and_then(|binding| binding.entity)
                                .and_then(|id| frame.current.object(id));
                            serde_json::json!({
                                "executed_command": &receipt.command,
                                "observation": receipt.observation,
                                "physical": receipt.physical,
                                // This is the presentation snapshot after the whole tick,
                                // not a claim about position at an individual channel boundary.
                                "target_state_after_tick": target.map(|target| serde_json::json!({
                                    "id": target.id.raw(), "kind": format!("{:?}", target.kind),
                                    "position": [target.position.x, target.position.y, target.position.z],
                                    "consumed": target.consumed,
                                    "carried_by": target.carried_by.map(|id| id.raw()),
                                })),
                            })
                        }).collect::<Vec<_>>();
                        serde_json::json!({
                            "requested_channels": &trace.requested_channels,
                            "channel_receipts": receipts,
                        })
                    });
                    serde_json::json!({
                        "organism_id": s.organism_id.raw(),
                        "stable_id": object.map(|o| o.id.raw()),
                        "tick_before": s.world_tick_before.raw(), "tick_after": s.world_tick_after.raw(),
                        "status": format!("{:?}", s.status),
                        "action": s.selected_action_kind.map(|v| format!("{v:?}")),
                        "action_id": s.selected_action_id.map(|v| v.raw()),
                        // Legacy action/target fields name the representative candidate;
                        // only motor_execution describes every executed channel.
                        "action_scope": "representative_candidate",
                        "motor_execution": motor_execution,
                        "target_id": s.target_entity.map(|v| v.raw()),
                        "target_kind": target.map(|o| format!("{:?}", o.kind)),
                        "target_position": target.map(|o| [o.position.x, o.position.y, o.position.z]),
                        "position": object.map(|o| [o.position.x, o.position.y, o.position.z]),
                        "sleep_phase": organism.map(|o| format!("{:?}", o.sleep_phase)),
                        "body_energy": organism.map(|o| o.biochemistry.body.energy),
                        "hunger": organism.map(|o| o.biochemistry.homeostasis.drives.hunger),
                        "comfort_signal": organism.map(|o| o.biochemistry.homeostasis.hormones.oxytocin),
                        "praise_signal": organism.map(|o| o.biochemistry.homeostasis.hormones.extension[0]),
                        "learning_updates": s.learning_updates,
                        "sealed": s.patch_sealed, "success": s.patch_success,
                        "contact": s.physical_contact.map(|v| format!("{v:?}")),
                        "outcome_scope": "aggregate_joint_motor_outcome",
                        "failure": s.action_failure.as_ref().map(|v| format!("{v:?}")),
                    })
                }).collect::<Vec<_>>();
                let receipt = serde_json::json!({
                    "world_tick": tick, "elapsed_seconds": time.elapsed_secs_f64(), "actions": rows,
                    "active_utterances": active_utterances(),
                    "food": frame.current.objects().filter(|o| o.kind == WorldObjectKind::Food).map(|o| serde_json::json!({
                        "id": o.id.raw(), "position": [o.position.x, o.position.y, o.position.z], "consumed": o.consumed,
                        "carried_by": o.carried_by.map(|id| id.raw()),
                    })).collect::<Vec<_>>(),
                });
                if let Err(error) = writeln!(session.action_trace.as_mut().unwrap(), "{receipt}") {
                    eprintln!("Action trace stopped: {error}");
                    session.action_trace = None;
                }
                session.traced_tick = Some(tick);
                session.traced_frames += 1;
            }
        }
    }
    let now = time.elapsed_secs_f64();
    if now >= session.next_at && !players.is_empty() {
        if let Some(recorder) = &mut session.motion {
            if let Some(observe) = recorder.sample(now) {
                screenshots.request().observe(observe);
            }
        }
    }
    let automatic = session.motion.is_none()
        && session.directory.is_some()
        && session.count < session.maximum
        && now >= session.next_at
        && !players.is_empty();
    if !keyboard.just_pressed(KeyCode::F12) && !automatic {
        return;
    }
    let directory = session
        .directory
        .clone()
        .unwrap_or_else(|| crate::ca12_workspace_root().join("target/artifacts/player-captures"));
    if let Err(error) = fs::create_dir_all(&directory) {
        eprintln!(
            "Player capture could not create {}: {error}",
            directory.display()
        );
        return;
    }
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let name = if automatic {
        format!("frame-{:04}", session.count)
    } else {
        format!("view-{stamp}")
    };
    #[cfg(feature = "gpu-runtime")]
    let climate = runtime
        .as_ref()
        .and_then(|runtime| runtime.runtime.world().island_climate())
        .map(|climate| {
            serde_json::json!({
                "day": climate.day,
                "tick_of_day": climate.tick_of_day,
                "phase": format!("{:?}", climate.phase()),
                "weather": climate.weather,
            })
        });
    #[cfg(not(feature = "gpu-runtime"))]
    let climate: Option<serde_json::Value> = None;
    #[cfg(feature = "gpu-runtime")]
    let climate = climate.or_else(|| {
        let c = view_climate.as_deref()?.0?;
        Some(serde_json::json!({"day":c.day, "tick_of_day":c.tick_of_day, "phase":format!("{:?}", c.phase()), "weather": c.weather}))
    });
    // Some scenery releases its CPU buffers on upload. Screenshots must
    // remain usable without retaining a second copy of every island mesh.
    let mut triangles = 0;
    let mut unavailable = 0;
    for (mesh, visible) in &visible_meshes {
        if !visible.get() {
            continue;
        }
        let count = meshes
            .get(&mesh.0)
            .and_then(|m| match m.try_indices_option().ok()? {
                Some(indices) => Some(indices.len()),
                None => m
                    .try_attribute(Mesh::ATTRIBUTE_POSITION)
                    .ok()
                    .map(|v| v.len()),
            });
        if let Some(n) = count {
            triangles += n / 3;
        } else {
            unavailable += 1;
        }
    }
    let hand_anchor = hand_pose.single().ok().and_then(|(pose, visible)| {
        if *visible == Visibility::Hidden {
            return None;
        }
        Some(hand_player.single().ok()?.anchor(pose).to_array())
    });
    let receipt = serde_json::json!({
        "terrain_binding": highlands.as_ref().map(|t| t.0.binding()),
        "island_climate": climate,
        "camera": cameras.iter().next().map(|(t,p)| serde_json::json!({
            "position":t.translation.to_array(),"rotation":t.rotation.to_array(),
            "view_height_m":island::view_height(p),
            "vertical_fov": match p { Projection::Perspective(lens) => Some(lens.fov), _ => None },
            "focus":highlands.as_ref().map(|s| island::focus_on_surface(t,s.0.surface()).to_array()),
            "follow_focus":island.as_deref().and_then(|assets| assets.follow_focus).map(|p| p.to_array()),
        })),
        "selected_object": selection.selected.and_then(|s|s.stable_id).map(|id|id.raw()),
        "hearthling_lod_counts": models.iter().fold([0_u32; 3], |mut counts, (_, model)| {
            counts[model.lod()] += 1;
            counts
        }),
        "hand": hand.as_ref().map(|h|serde_json::json!({
            "held":h.held.map(|id|id.raw()), "contact":h.position.map(|p|p.to_array()),
            "display_anchor": hand_anchor,
        })),
        "visible_mesh_primitives": visible_meshes.iter().filter(|(_,v)| v.get()).count(),
        "visible_mesh_triangles_before_batching": triangles,
        "visible_meshes_without_cpu_buffers": unavailable,
        "paused": ux.settings.paused, "elapsed_seconds": time.elapsed_secs_f64(),
        "last_player_action": ux.last_action,
        "last_player_error": ux.last_error,
        "world_tick": frame.as_ref().map(|f| f.current.authoritative_world_tick.raw()),
        "active_utterances": active_utterances(),
        "food": frame.as_ref().map(|f| f.current.objects().filter(|o| o.kind == WorldObjectKind::Food).map(|o| serde_json::json!({
            "id":o.id.raw(), "position":[o.position.x,o.position.y,o.position.z], "consumed":o.consumed,
        })).collect::<Vec<_>>()),
        "animation_players": players.iter().count(),
        "clip_times": players.iter().map(|p| p.playing_animations().map(|(_,a)| a.seek_time()).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "creatures": roots.iter().map(|(root,v,t,visual)| serde_json::json!({
            "stable_id":v.stable_id.raw(), "organism_id":v.organism_id.raw(),
            "state":format!("{:?}",v.animation), "expression":v.expression.label(),
            "physiology":frame.as_ref().and_then(|f| f.current.organism(v.stable_id))
                .filter(|o| o.organism_id == v.organism_id).map(|o| {
                    let h = &o.biochemistry.homeostasis;
                    serde_json::json!({
                        "life_stage": hearthling::stage_name(o, frame.as_ref().unwrap().current.authoritative_world_tick),
                        "world_wetness": o.island_vitals.map(|vitals| vitals.wetness),
                        "shelter": o.island_vitals.and_then(|vitals| vitals.shelter).map(|shelter| format!("{shelter:?}")),
                        "sleep_phase":format!("{:?}",o.sleep_phase),
                        "hunger":h.drives.hunger, "fatigue":h.drives.fatigue,
                        "fear":h.drives.fear, "pain":h.drives.pain,
                        "curiosity":h.drives.curiosity, "brain_atp":h.drives.brain_atp,
                        "sleep_pressure":h.hormones.sleep_pressure,
                    })
                }),
            "outcome_feedback":visual.map(hearthling::HearthlingVisual::capture_feedback),
            "body_yaw":v.body_yaw, "head_yaw":v.head_yaw,
            "articulated_pose":bones.iter().filter(|(bone,_,_,_)| bone.capture_root() == root)
                .map(|(bone,name,local,global)| serde_json::json!({
                    "name":name.as_str(), "bind_rotation":bone.capture_bind_rotation(),
                    "local_translation":local.translation.to_array(),
                    "local_rotation":local.rotation.to_array(), "local_scale":local.scale.to_array(),
                    "world_matrix":global.to_matrix().to_cols_array_2d(),
                })).collect::<Vec<_>>(),
            "position":t.translation.to_array(), "rotation":t.rotation.to_array(),
            "authoritative_position":frame.as_ref().and_then(|f|f.current.object(v.stable_id))
                .map(|o|[o.position.x,o.position.y,o.position.z]),
            "ground_height":surface.height(t.translation),
            "world_position":frame.as_ref().and_then(|f| f.current.object(v.stable_id)).map(|o| [o.position.x,o.position.y,o.position.z]),
        })).collect::<Vec<_>>()
    });
    if let Err(error) = fs::write(directory.join(format!("{name}.json")), receipt.to_string()) {
        eprintln!("Player capture metadata could not be written: {error}");
    }
    screenshots
        .request()
        .observe(write_png(directory.join(format!("{name}.png"))));
    if session.motion.is_none() {
        session.count += 1;
        session.next_at = now + session.interval;
    }
}
