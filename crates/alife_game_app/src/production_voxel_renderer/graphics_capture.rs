//! In-engine screenshots, also usable when Windows desktop capture is unavailable.
use super::*;
use crate::action_trace::ActionTraceWriter;
use bevy::ecs::system::{EntityCommands, SystemParam};
use bevy::prelude::{First, PostUpdate, Query, ViewVisibility};
mod motion;

pub(super) fn frame_review_camera(world: &mut World) {
    if !(super::renderer_benchmark::enabled()
        || cfg!(debug_assertions) && std::env::var_os("ALIFE_GRAPHICS_CAPTURE_DIR").is_some())
    {
        return;
    }
    let Some(values) = std::env::var("ALIFE_GRAPHICS_CAPTURE_CAMERA")
        .ok()
        .and_then(|v| v.split(',').map(|p| p.trim().parse::<f32>()).collect::<Result<Vec<_>, _>>().ok())
    else {
        return;
    };
    let [x, y, z, tx, ty, tz, fov] = values.as_slice() else { return };
    if !values.iter().all(|v| v.is_finite()) || !(0.35..1.5).contains(fov) {
        return;
    }
    let (from, target) = (Vec3::new(*x, *y, *z), Vec3::new(*tx, *ty, *tz));
    if from.distance_squared(target) < 0.01 {
        return;
    }
    for (mut cam, mut proj, mut view) in
        world.query::<(&mut Transform, &mut Projection, &mut Fvr03ProductionVoxelCamera)>().iter_mut(world)
    {
        *cam = Transform::from_translation(from).looking_at(target, Vec3::Y);
        *proj = Projection::Perspective(bevy::camera::PerspectiveProjection {
            fov: *fov,
            near: 0.12,
            far: 2600.0,
            ..default()
        });
        view.mode = Fvr03ProductionVoxelCameraMode::Orbit;
    }
}

#[derive(Resource)]
struct CameraTrack {
    keys: Vec<[f32; 8]>,
    start: Option<f64>,
    follow: Option<WorldEntityId>,
}

#[derive(Resource)]
pub(super) struct ReviewPointer(pub(super) Vec2);

fn review_flight(
    time: Res<Time<bevy::time::Real>>,
    island: Option<Res<island::IslandAssets>>,
    mut track: ResMut<CameraTrack>,
    follow: Option<ResMut<Fvr04ProductionCreatureFollowResource>>,
    mut cameras: Query<(&mut Transform, &mut Projection, &mut Fvr03ProductionVoxelCamera)>,
) {
    if !island.is_some_and(|a| a.spawned) {
        return;
    }
    let now = time.elapsed_secs_f64();
    if let (Some(id), Some(mut state)) = (track.follow, follow) {
        state.set_if_neq(Fvr04ProductionCreatureFollowResource { enabled: true, target_stable_id: Some(id) });
    }
    let t = (now - *track.start.get_or_insert(now)) as f32;
    let i = track.keys.partition_point(|r| r[0] <= t).clamp(1, track.keys.len() - 1);
    let (a, b) = (track.keys[i - 1], track.keys[i]);
    let u = ((t - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
    let [_, x, y, z, tx, ty, tz, fov] = std::array::from_fn(|j| a[j] + (b[j] - a[j]) * u);
    let (eye, aim) = (Vec3::new(x, y, z), Vec3::new(tx, ty, tz));
    if eye.distance_squared(aim) < 0.01 {
        return;
    }
    for (mut tf, mut proj, mut view) in &mut cameras {
        if track.follow.is_none() {
            tf.set_if_neq(Transform::from_translation(eye).looking_at(aim, Vec3::Y));
        }
        *proj =
            Projection::Perspective(bevy::camera::PerspectiveProjection { fov, near: 0.12, far: 2600.0, ..default() });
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
                    _ => eprintln!("Invalid ALIFE_GRAPHICS_CAPTURE_POINTER, expected normalized [x,y]"),
                }
            }
        }
        if let Ok(value) = std::env::var("ALIFE_GRAPHICS_CAMERA_TRACK") {
            match serde_json::from_str::<Vec<[f32; 8]>>(&value) {
                Ok(keys)
                    if keys.len() >= 2
                        && keys.iter().all(|k| k.iter().all(|x| x.is_finite()) && (0.35..1.5).contains(&k[7]))
                        && keys.windows(2).all(|w| w[0][0] < w[1][0]) =>
                {
                    let follow = std::env::var_os("ALIFE_GRAPHICS_CAPTURE_DIR")
                        .and_then(|_| std::env::var("ALIFE_GRAPHICS_CAPTURE_FOLLOW_ID").ok())
                        .and_then(|id| id.parse::<u64>().ok())
                        .map(WorldEntityId);
                    app.insert_resource(CameraTrack { keys, start: None, follow }).add_systems(First, review_flight);
                }
                _ => eprintln!("Invalid ALIFE_GRAPHICS_CAMERA_TRACK, using the player camera"),
            }
        }
    }
    app.init_resource::<PrimaryWindowScreenshot>()
        .init_resource::<ScreenshotWrites>()
        .add_systems(First, |mut r: ResMut<PrimaryWindowScreenshot>| r.0 = None)
        .add_systems(
            PostUpdate,
            capture_player_view
                .run_if(crate::bevy_shell::accepting_screenshots)
                .after(bevy::transform::TransformSystems::Propagate)
                .after(bevy::camera::visibility::VisibilitySystems::MarkNewlyHiddenEntitiesInvisible),
        );
}

#[derive(Default, Resource)]
struct PrimaryWindowScreenshot(Option<Entity>);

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
) -> impl FnMut(bevy::prelude::On<bevy::render::view::screenshot::ScreenshotCaptured>, ResMut<ScreenshotWrites>) {
    move |shot, mut writes| {
        writes.0.retain(|j| !j.is_finished());
        if writes.0.len() >= 3 {
            if let Some(old) = writes.0.pop_front() {
                bevy::tasks::block_on(old);
            }
        }
        let (image, path) = (shot.image.clone(), path.clone());
        writes.0.push_back(bevy::tasks::AsyncComputeTaskPool::get().spawn(async move {
            let res = image
                .try_into_dynamic()
                .map_err(|e| e.to_string())
                .and_then(|img| img.into_rgb8().save(&path).map_err(|e| e.to_string()));
            if let Err(err) = res {
                eprintln!("Could not save screenshot {}: {err}", path.display());
            }
        }));
    }
}

#[derive(SystemParam)]
pub(super) struct PrimaryWindowCapture<'w, 's> {
    commands: Commands<'w, 's>,
    request: ResMut<'w, PrimaryWindowScreenshot>,
}
impl PrimaryWindowCapture<'_, '_> {
    pub(super) fn request(&mut self) -> EntityCommands<'_> {
        let entity = *self.request.0.get_or_insert_with(|| self.commands.spawn(Screenshot::primary_window()).id());
        self.commands.entity(entity)
    }
}

#[derive(Default)]
pub(super) struct CaptureSession {
    initialized: bool,
    directory: Option<PathBuf>,
    next_at: f64,
    after_opening: bool,
    count: u32,
    action_trace: Option<ActionTraceWriter>,
    traced_tick: Option<u64>,
    traced_frames: u32,
    interval: f64,
    maximum: u32,
    motion: Option<motion::Motion>,
}

impl CaptureSession {
    fn automatic_capture_due(&mut self, now: f64, opening: bool) -> bool {
        if self.after_opening {
            if opening {
                return false;
            }
            // Start the requested delay once, when the island cover has gone.
            self.next_at += now;
            self.after_opening = false;
        }
        now >= self.next_at
    }
}

#[derive(SystemParam)]
pub(super) struct CaptureView<'w, 's> {
    island: Option<Res<'w, island::IslandAssets>>,
    opening: Option<Res<'w, island::Opening>>,
    cameras: Query<'w, 's, (&'static Transform, &'static Projection), With<Fvr03ProductionVoxelCamera>>,
    hand: Option<Res<'w, god_hand::HandInteraction>>,
    review_pointer: Option<Res<'w, ReviewPointer>>,
    hand_pose: Query<'w, 's, (&'static Transform, &'static Visibility), With<god_hand::GodHand>>,
    hand_player: Query<'w, 's, &'static god_hand::HandPlayer>,
    selection: Res<'w, Fvr03ProductionVoxelSelectionResource>,
    #[cfg(feature = "gpu-runtime")]
    view_climate: Option<Res<'w, crate::bevy_shell::LastCommittedIslandClimate>>,
    models: Query<'w, 's, (&'static ChildOf, &'static hearthling::HearthlingModel)>,
}

#[allow(clippy::too_many_arguments)]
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
    bones: Query<(&hearthling::HearthlingPoseBone, &Name, &Transform, &GlobalTransform)>,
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
        opening,
        cameras,
        hand,
        review_pointer,
        hand_pose,
        hand_player,
        selection,
        models,
        #[cfg(feature = "gpu-runtime")]
        view_climate,
    } = view;
    if !session.initialized {
        session.directory = std::env::var_os("ALIFE_GRAPHICS_CAPTURE_DIR").map(PathBuf::from);
        session.after_opening = std::env::var("ALIFE_GRAPHICS_CAPTURE_AFTER_OPENING").as_deref() == Ok("1");
        if let Some(path) = std::env::var_os("ALIFE_ACTION_TRACE_PATH") {
            match ActionTraceWriter::create(path) {
                Ok(file) => session.action_trace = Some(file),
                Err(error) => eprintln!("Action trace could not open: {error}"),
            }
        }
        session.next_at = std::env::var("ALIFE_GRAPHICS_CAPTURE_START_SECONDS")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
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
        if let (Some(dir), Ok(rate)) = (session.directory.as_deref(), std::env::var("ALIFE_GRAPHICS_CAPTURE_VIDEO_FPS"))
        {
            match motion::Motion::open(dir, rate.parse().unwrap_or(0), session.maximum) {
                Ok(rec) => session.motion = Some(rec),
                Err(err) => {
                    eprintln!("Could not start motion capture: {err}");
                    session.maximum = 0;
                }
            }
        }
        session.initialized = true;
    }
    let active_utterances = || {
        #[cfg(feature = "gpu-runtime")]
        {
            runtime.as_ref().map_or_else(Vec::new, |r| r.runtime.active_utterances())
        }
        #[cfg(not(feature = "gpu-runtime"))]
        {
            Vec::<alife_world::AudibleUtterance>::new()
        }
    };
    if session.action_trace.is_some() && session.traced_frames < 10_000 {
        if let Some(frame) = frame.as_ref() {
            let tick = frame.current.authoritative_world_tick.raw();
            if session.traced_tick != Some(tick) {
                let rows: Vec<_> = frame.current.tick_summaries.iter().map(|s| {
                    let obj = frame.current.objects().find(|o| o.organism_id == Some(s.organism_id));
                    let org = obj.and_then(|o| frame.current.organism(o.id));
                    let tgt = s.target_entity.and_then(|id| frame.current.object(id));
                    let motor = s.motor_execution.as_ref().map(|tr| serde_json::json!({
                        "requested_channels": &tr.requested_channels,
                        "channel_receipts": tr.channel_receipts.iter().map(|r| {
                            let rt = r.command.target.and_then(|b| b.entity).and_then(|id| frame.current.object(id));
                            serde_json::json!({
                                "executed_command": &r.command, "observation": r.observation, "physical": r.physical,
                                "target_state_after_tick": rt.map(|t| serde_json::json!({
                                    "id": t.id.raw(), "kind": format!("{:?}", t.kind),
                                    "position": [t.position.x, t.position.y, t.position.z],
                                    "consumed": t.consumed, "carried_by": t.carried_by.map(OrganismId::raw),
                                })),
                            })
                        }).collect::<Vec<_>>(),
                    }));
                    serde_json::json!({
                        "organism_id": s.organism_id.raw(), "stable_id": obj.map(|o| o.id.raw()),
                        "tick_before": s.world_tick_before.raw(), "tick_after": s.world_tick_after.raw(),
                        "status": format!("{:?}", s.status), "action": s.selected_action_kind.map(|v| format!("{v:?}")),
                        "action_id": s.selected_action_id.map(|v| v.raw()), "action_scope": "representative_candidate",
                        "motor_execution": motor, "target_id": s.target_entity.map(WorldEntityId::raw),
                        "target_kind": tgt.map(|o| format!("{:?}", o.kind)),
                        "target_position": tgt.map(|o| [o.position.x, o.position.y, o.position.z]),
                        "position": obj.map(|o| [o.position.x, o.position.y, o.position.z]),
                        "sleep_phase": org.map(|o| format!("{:?}", o.sleep_phase)),
                        "body_energy": org.map(|o| o.biochemistry.body.energy),
                        "hunger": org.map(|o| o.biochemistry.homeostasis.drives.hunger),
                        "comfort_signal": org.map(|o| o.biochemistry.homeostasis.hormones.oxytocin),
                        "praise_signal": org.map(|o| o.biochemistry.homeostasis.hormones.extension[0]),
                        "learning_updates": s.learning_updates, "sealed": s.patch_sealed, "success": s.patch_success,
                        "contact": s.physical_contact.map(|v| format!("{v:?}")), "outcome_scope": "aggregate_joint_motor_outcome",
                        "failure": s.action_failure.as_ref().map(|v| format!("{v:?}")),
                    })
                }).collect();
                let receipt = serde_json::json!({
                    "world_tick": tick, "elapsed_seconds": time.elapsed_secs_f64(), "actions": rows,
                    "active_utterances": active_utterances(),
                    "food": frame.current.objects().filter(|o| o.kind == WorldObjectKind::Food).map(|o| serde_json::json!({
                        "id": o.id.raw(), "position": [o.position.x, o.position.y, o.position.z], "consumed": o.consumed,
                        "carried_by": o.carried_by.map(OrganismId::raw),
                    })).collect::<Vec<_>>(),
                });
                if let Err(err) = session.action_trace.as_mut().unwrap().write_row(&receipt) {
                    eprintln!("Action trace stopped: {err}");
                    session.action_trace = None;
                }
                session.traced_tick = Some(tick);
                session.traced_frames += 1;
            }
        }
    }
    let now = time.elapsed_secs_f64();
    // Ferracotta and the Shaper pose their own joints. An island with only
    // those rigs can be fully animated without any Bevy clip players.
    let capture_due =
        session.automatic_capture_due(now, opening.is_some()) && (!hand_player.is_empty() || !players.is_empty());
    if capture_due {
        if let Some(rec) = &mut session.motion {
            if let Some(obs) = rec.sample(now) {
                screenshots.request().observe(obs);
            }
        }
    }
    let automatic =
        capture_due && session.motion.is_none() && session.directory.is_some() && session.count < session.maximum;
    if !keyboard.just_pressed(KeyCode::F12) && !automatic {
        return;
    }
    let directory = session
        .directory
        .clone()
        .unwrap_or_else(|| crate::ca12_workspace_root().join("target/artifacts/player-captures"));
    if let Err(err) = fs::create_dir_all(&directory) {
        eprintln!("Player capture could not create {}: {err}", directory.display());
        return;
    }
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis();
    let name = if automatic { format!("frame-{:04}", session.count) } else { format!("view-{stamp}") };

    #[cfg(feature = "gpu-runtime")]
    let climate = runtime.as_ref().and_then(|r| r.runtime.world().island_climate())
        .or_else(|| view_climate.as_deref().and_then(|c| c.0))
        .map(|c| serde_json::json!({"day": c.day, "tick_of_day": c.tick_of_day, "phase": format!("{:?}", c.phase()), "weather": c.weather}));
    #[cfg(not(feature = "gpu-runtime"))]
    let climate: Option<serde_json::Value> = None;

    let (mut triangles, mut unavailable) = (0_usize, 0_usize);
    for (mesh, vis) in &visible_meshes {
        if !vis.get() {
            continue;
        }
        let n = meshes.get(&mesh.0).and_then(|m| match m.try_indices_option().ok()? {
            Some(i) => Some(i.len()),
            None => m.try_attribute(Mesh::ATTRIBUTE_POSITION).ok().map(|v| v.len()),
        });
        if let Some(c) = n {
            triangles += c / 3;
        } else {
            unavailable += 1;
        }
    }
    let hand_anchor = hand_pose
        .single()
        .ok()
        .filter(|(_, v)| **v != Visibility::Hidden)
        .and_then(|(pose, _)| Some(hand_player.single().ok()?.anchor(pose).to_array()));
    let receipt = serde_json::json!({
        "terrain_binding": highlands.as_ref().map(|t| t.0.binding()),
        "island_climate": climate,
        "camera": cameras.iter().next().map(|(t, p)| serde_json::json!({
            "position": t.translation.to_array(), "rotation": t.rotation.to_array(), "view_height_m": island::view_height(p),
            "vertical_fov": match p { Projection::Perspective(l) => Some(l.fov), _ => None },
            "focus": highlands.as_ref().map(|s| island::focus_on_surface(t, s.0.surface()).to_array()),
            "follow_focus": island.as_deref().and_then(|a| a.follow_focus).map(|v| v.to_array()),
        })),
        "selected_object": selection.selected.and_then(|s| s.stable_id).map(WorldEntityId::raw),
        "hearthling_lod_counts": models.iter().fold([0_u32; 3], |mut c, (_, m)| { c[m.lod()] += 1; c }),
        "hand": hand.as_ref().map(|h| serde_json::json!({
            "review_pointer": review_pointer.as_ref().map(|p| p.0.to_array()),
            "ground": h.ground.map(|p| p.to_array()),
            "held": h.held.map(WorldEntityId::raw), "contact": h.position.map(|v| v.to_array()), "display_anchor": hand_anchor,
        })),
        "visible_mesh_primitives": visible_meshes.iter().filter(|(_, v)| v.get()).count(),
        "visible_mesh_triangles_before_batching": triangles, "visible_meshes_without_cpu_buffers": unavailable,
        "paused": ux.settings.paused, "elapsed_seconds": time.elapsed_secs_f64(),
        "last_player_action": ux.last_action, "last_player_error": ux.last_error,
        "world_tick": frame.as_ref().map(|f| f.current.authoritative_world_tick.raw()),
        "active_utterances": active_utterances(),
        "food": frame.as_ref().map(|f| f.current.objects().filter(|o| o.kind == WorldObjectKind::Food).map(|o| serde_json::json!({
            "id": o.id.raw(), "position": [o.position.x, o.position.y, o.position.z], "consumed": o.consumed,
        })).collect::<Vec<_>>()),
        "hand_rigs": hand_player.iter().count(),
        "animation_players": players.iter().count(),
        "clip_times": players.iter().map(|p| p.playing_animations().map(|(_, a)| a.seek_time()).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "creatures": roots.iter().map(|(root, v, t, visual)| serde_json::json!({
            "stable_id": v.stable_id.raw(), "organism_id": v.organism_id.raw(),
            "state": format!("{:?}", v.animation), "expression": v.expression.label(),
            "physiology": frame.as_ref().and_then(|f| f.current.organism(v.stable_id)).filter(|o| o.organism_id == v.organism_id).map(|o| {
                let h = &o.biochemistry.homeostasis;
                serde_json::json!({
                    "life_stage": hearthling::stage_name(o, frame.as_ref().unwrap().current.authoritative_world_tick),
                    "world_wetness": o.island_vitals.map(|v| v.wetness),
                    "shelter": o.island_vitals.and_then(|v| v.shelter).map(|s| format!("{s:?}")),
                    "sleep_phase": format!("{:?}", o.sleep_phase), "hunger": h.drives.hunger, "fatigue": h.drives.fatigue,
                    "fear": h.drives.fear, "pain": h.drives.pain, "curiosity": h.drives.curiosity,
                    "brain_atp": h.drives.brain_atp, "sleep_pressure": h.hormones.sleep_pressure,
                })
            }),
            "outcome_feedback": visual.map(hearthling::HearthlingVisual::capture_feedback),
            "body_yaw": v.body_yaw, "head_yaw": v.head_yaw,
            "articulated_pose": bones.iter().filter(|(b, _, _, _)| b.capture_root() == root).map(|(b, n, l, g)| serde_json::json!({
                "name": n.as_str(), "bind_rotation": b.capture_bind_rotation(),
                "local_translation": l.translation.to_array(), "local_rotation": l.rotation.to_array(),
                "local_scale": l.scale.to_array(), "world_matrix": g.to_matrix().to_cols_array_2d(),
            })).collect::<Vec<_>>(),
            "position": t.translation.to_array(), "rotation": t.rotation.to_array(),
            "authoritative_position": frame.as_ref().and_then(|f| f.current.object(v.stable_id)).map(|o| [o.position.x, o.position.y, o.position.z]),
            "ground_height": surface.height(t.translation),
            "world_position": frame.as_ref().and_then(|f| f.current.object(v.stable_id)).map(|o| [o.position.x, o.position.y, o.position.z]),
        })).collect::<Vec<_>>()
    });
    if let Err(err) = fs::write(directory.join(format!("{name}.json")), receipt.to_string()) {
        eprintln!("Player capture metadata could not be written: {err}");
    }
    screenshots.request().observe(write_png(directory.join(format!("{name}.png"))));
    // A manual F12 screenshot has its own timestamp and does not spend a
    // numbered frame or push back the scheduled start of a recording.
    if automatic {
        session.count += 1;
        session.next_at = now + session.interval;
    }
}

#[cfg(test)]
mod tests {
    use super::CaptureSession;

    #[test]
    fn capture_delay_can_begin_after_the_island_is_visible() {
        let mut game = CaptureSession { after_opening: true, next_at: 2.0, ..Default::default() };
        assert!(!game.automatic_capture_due(75.0, true));
        assert!(!game.automatic_capture_due(76.0, false));
        assert!(!game.automatic_capture_due(77.9, false));
        assert!(game.automatic_capture_due(78.0, false));
        assert!(game.automatic_capture_due(79.0, false));
        let mut boot = CaptureSession { next_at: 2.0, ..Default::default() };
        assert!(boot.automatic_capture_due(2.0, true));
    }
}
