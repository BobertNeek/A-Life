//! Paused station actions on the live frontend. Only the two starting balls
//! and station rays are staged. No system cursor, desktop input or audio.
use super::*;
use crate::production_voxel_renderer::{hearthling::ferracotta::kiln::Kiln, live_food_projection::LiveCareObject};
use alife_core::Tick;
use bevy::{camera::visibility::RenderLayers, window::WindowMode};
use bevy_ferracotta::{ferracotta_core::CreatureBlueprint, StudioSession};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Phase {
    #[default]
    Start,
    LookAtFirst,
    LookAtCopy,
    Load,
    Close,
    CheckMove,
    EditStudio,
    CancelStudio,
    CheckCancel,
    Reload,
    Fire,
    Skip,
    CheckBirth,
}

#[derive(Resource)]
struct Trial {
    first: WorldEntityId,
    second: WorldEntityId,
    original: Vec3f,
    design: Arc<CreatureBlueprint>,
    deadline: Tick,
    tick: Tick,
    phase: Phase,
    frames: u32,
}

fn pick_station(w: &mut World, kind: &str) {
    let ray = Ray3d::new(station(w, kind) + 10. * Vec3::Y, Dir3::NEG_Y);
    w.resource_scope(|w, mut kiln: Mut<Kiln>| {
        assert!(kiln.pick(scene(w), ray, w.get_resource::<LiveBrainPresentationFrameResource>(), w.resource()));
    });
}

pub(super) fn check_ball_position(w: &mut World, ball: WorldEntityId) {
    let actual = scene(w).entity(ball).unwrap().position;
    let frame = &w.resource::<LiveBrainPresentationFrameResource>().current;
    assert_eq!(frame.object(ball).expect("published clay ball").position, actual);
    let mut objects = w.query::<(&LiveCareObject, &Transform)>();
    let (_, pose) = objects.iter(w).find(|(object, _)| object.0 == ball).expect("visible clay ball");
    assert!(pose.translation.xz().distance(Vec2::new(actual.x, actual.z)) < 0.01);
}

// Both objects carry the same editable family. The visible serial and the
// accessible caption must change together, before Load can move either ball.
fn check_identity(w: &mut World, id: WorldEntityId, ending: &str) {
    let serial = format!("#{}", id.raw());
    let caption = w
        .query::<(&Text, &AccessibilityNode, &InheritedVisibility)>()
        .iter(w)
        .find_map(|(text, label, visible)| {
            (visible.get() && text.0.contains(&serial) && text.0.ends_with(ending))
                .then(|| (text.0.as_str(), label.label()))
        })
        .expect("no visible identifier for the selected ball");
    assert_eq!(caption.1, Some(caption.0));
    eprintln!("Kiln displayed {}", caption.0);
}

fn check_paused_workshop(w: &mut World) {
    if !w.get_resource::<island::IslandAssets>().is_some_and(|a| a.spawned) {
        return;
    }
    let t = &w.resource::<ProductionGpuBrainAuthorityResource>().telemetry;
    assert!(t.unavailable_reason.is_none(), "{t:?}");
    assert!(paused(w));
    w.resource_mut::<Controls>().button = None;
    w.resource_scope(|w, mut trial: Mut<Trial>| {
        use Phase::*;
        const KILN: &str = "egg_incubator_cradle";
        let world = scene(w);
        let island = world.island_dressing_state().unwrap();
        let active = w.resource::<Kiln>().active();
        let tick = world.tick().raw();
        trial.frames += 1;
        assert!(trial.frames < 600, "stuck in {:?} at tick {tick}", trial.phase);
        if !matches!(trial.phase, Skip | CheckBirth) {
            assert_eq!(world.tick(), trial.tick);
        }
        let next = match trial.phase {
            Start => {
                if trial.frames < 8 {
                    return;
                }
                pick_station(w, KILN);
                LookAtFirst
            }
            LookAtFirst | LookAtCopy => {
                if !active || trial.frames < 4 {
                    return;
                }
                assert_eq!(island.editing_ball, None);
                let first = trial.phase == LookAtFirst;
                let at = control(w, if first { "Next clay ball" } else { "Previous clay ball" });
                if w.resource::<Controls>().at != at {
                    w.resource_mut::<Controls>().at = at;
                    return;
                }
                if first {
                    check_identity(w, trial.first, "1 / 2");
                } else {
                    check_identity(w, trial.second, "2 / 2");
                }
                w.resource_mut::<Controls>().click(at);
                if first { LookAtCopy } else { Load }
            }
            Load | Reload => {
                if !active || trial.frames < 4 {
                    return;
                }
                check_identity(w, trial.first, "1 / 2");
                w.resource_mut::<Controls>().tap(KeyCode::Enter);
                if trial.phase == Load { Close } else { Fire }
            }
            Close | Fire => {
                if island.editing_ball != Some(trial.first) || trial.frames < 3 {
                    return;
                }
                assert!(world.ball_at_kiln(trial.first));
                check_ball_position(w, trial.first);
                check_identity(w, trial.first, "loaded. Fire to awaken.");
                if trial.phase == Close {
                    w.resource_mut::<Controls>().tap(KeyCode::Escape);
                    CheckMove
                } else {
                    w.resource_mut::<Controls>().tap(KeyCode::Enter);
                    Skip
                }
            }
            CheckMove => {
                if active || trial.frames < 3 {
                    return;
                }
                assert_eq!(island.editing_ball, None);
                assert!(world.ball_at_kiln(trial.first));
                check_ball_position(w, trial.first);
                // The first ball vacated the Studio doorstep. Opening the
                // second now moves it into the newly free spot.
                pick_station(w, "studio");
                EditStudio
            }
            EditStudio => {
                if !w.resource::<StudioSession>().is_open() || trial.frames < 12 {
                    return;
                }
                assert_eq!(island.editing_ball, Some(trial.second));
                assert_ne!(world.entity(trial.second).unwrap().position, trial.original);
                check_ball_position(w, trial.second);
                let mut draft = w.query_filtered::<&mut CreatureBlueprintComponent, With<bevy_ferracotta::StudioCreatureRoot>>();
                let Ok(mut skin) = draft.single_mut(w) else { return };
                skin.blueprint.coat.primary_rgb = [1, 123, 255];
                skin.dirty = true;
                CancelStudio
            }
            CancelStudio => {
                assert!(w.resource::<StudioSession>().is_open());
                w.resource_mut::<StudioSession>().cancel();
                CheckCancel
            }
            CheckCancel => {
                if active || trial.frames < 3 {
                    return;
                }
                assert_eq!(island.editing_ball, None);
                let egg = &island.eggs[&trial.second.raw()];
                assert_eq!(egg.hatch_at, trial.deadline);
                assert!(egg.form.as_ref() == Some(&trial.design));
                check_ball_position(w, trial.second);
                pick_station(w, KILN);
                Reload
            }
            Skip => {
                if tick == trial.tick.raw() {
                    return;
                }
                // This runs after the hatch, before the next Update can
                // publish the newborn. Escape must reach that exact Update.
                assert!(active && island.editing_ball.is_none() && !island.eggs.contains_key(&trial.first.raw()));
                assert_eq!(tick, trial.tick.raw() + 1);
                let child = world.organism_registry().iter().find(|r| r.birth_tick() > trial.tick).unwrap();
                let frame = &w.resource::<LiveBrainPresentationFrameResource>().current;
                assert!(frame.organism(child.world_entity_id()).is_none());
                w.resource_mut::<Controls>().tap(KeyCode::Escape);
                CheckBirth
            }
            CheckBirth => {
                assert!(tick <= trial.tick.raw() + 2, "extra paused tick");
                assert!(!active, "Escape did not dismiss the Kiln before the first newborn frame");
                if trial.frames < 12 {
                    return;
                }
                assert_eq!(tick, trial.tick.raw() + 2);
                let child = world.organism_registry().iter().find(|r| r.birth_tick() > trial.tick).unwrap();
                let id = child.organism_id();
                assert!(child.lifecycle().is_alive());
                assert!(island.clay_forms.get(&id.raw()) == Some(&trial.design));
                assert_eq!(island.eggs[&trial.second.raw()].hatch_at, trial.deadline);
                let frame = &w.resource::<LiveBrainPresentationFrameResource>().current;
                assert_eq!(frame.authoritative_world_tick, world.tick());
                assert!(frame.organism(child.world_entity_id()).is_some());
                let subject = w.resource::<Fvr03ProductionVoxelSelectionResource>().selected.expect("newborn portrait after Escape");
                assert_eq!(subject.stable_id, Some(child.world_entity_id()), "skipping the reveal lost the newborn");
                assert_eq!(subject.kind, StableVoxelRefKind::Creature);
                eprintln!("Early Kiln close returned to the published newborn {id:?}");
                assert!(frame.object(trial.first).is_none());
                assert!(!w.query::<&LiveCareObject>().iter(w).any(|o| o.0 == trial.first));
                let mut rigs = w.query_filtered::<(&Fvr04ProductionCreatureVisualMarker, &CreatureBlueprintComponent), With<CreatureVisualRig>>();
                let (_, skin) = rigs.iter(w).find(|(marker, _)| marker.organism_id == id).expect("rendered newborn");
                assert!(trial.design.variants.as_ref().unwrap().baby.as_ref() == &skin.blueprint);
                let layer = RenderLayers::layer(27);
                assert!(!w.query_filtered::<&RenderLayers, With<Mesh3d>>().iter(w).any(|l| *l == layer));
                check_ball_position(w, trial.second);
                authority(w);
                w.resource::<Finished>().0.store(true, Ordering::Relaxed);
                w.write_message(AppExit::Success);
                return;
            }
        };
        trial.phase = next;
        trial.frames = 0;
    });
}

#[test]
#[ignore = "Hidden, silent Vulkan workshop walkthrough. Run alone with --ignored --test-threads=1."]
fn paused_kiln_fire_interrupted_by_close_still_publishes_newborn_and_clears_ball() {
    let session = alife_storage::TemporaryDirectory::new().unwrap();
    let root = session.path();
    // Isolate the player's profile and any environment-directed captures.
    if std::env::var_os("QUALIA_KILN_TEST_CHILD").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "paused_kiln_fire_interrupted_by_close_still_publishes_newborn_and_clears_ball",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .current_dir(root)
            .env("QUALIA_KILN_TEST_CHILD", "1")
            .env("LOCALAPPDATA", root.join("local"))
            .env("APPDATA", root.join("roaming"))
            .env("ALIFE_SLM_PRIOR", "off")
            .env_remove("ALIFE_GRAPHICS_CAPTURE_DIR")
            .env_remove("ALIFE_RENDER_BENCHMARK_PATH")
            .env_remove("ALIFE_ACTION_TRACE_PATH")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let mut launch = ProductionVoxelLaunchConfig::from_manifest(
        crate::default_environment_manifest_path(),
        None,
        ProductionFrontendProfileId::MinSpecComfort1080p,
    )
    .unwrap();
    launch.app_launch.fixture_root = root.to_owned();
    launch.app_launch.asset_root = root.join("assets");
    std::fs::create_dir(&launch.app_launch.asset_root).unwrap();
    launch.app_launch.asset_manifest_path = root.join("asset-manifest.json");
    std::fs::write(
        &launch.app_launch.asset_manifest_path,
        serde_json::to_vec(&alife_world::AssetManifest::empty()).unwrap(),
    )
    .unwrap();
    launch.app_launch.config_path = root.join("config.json");
    std::fs::write(
        &launch.app_launch.config_path,
        serde_json::to_vec(&crate::new_game_lifecycle::gpu_new_game_config(SEED)).unwrap(),
    )
    .unwrap();
    launch.app_launch.save_path = root.join("source.json");
    launch.app_launch.start_paused = true;
    launch.world_source = ProductionWorldSource::NewGame { seed: SEED };
    launch.smoke_seconds = Some(180);
    launch.population = Some(1);
    launch.require_gpu = true;
    launch.ui_settings_path = Some(root.join("settings.json"));
    launch.run_mode = Some(crate::ProductionRunMode::OneX);
    let (mut app, summary) = crate::bevy_shell::build_production_voxel_frontend_app_shell(&launch).unwrap();
    assert!(summary.save_path.starts_with(root) && summary.asset_root.starts_with(root));
    assert!(summary.ui_settings_path.starts_with(root) && summary.player_settings_path.starts_with(root));
    let w = app.world_mut();
    {
        let mut win = w.query_filtered::<&mut Window, With<PrimaryWindow>>().single_mut(w).unwrap();
        win.visible = false;
        win.focused = false;
        win.mode = WindowMode::Windowed;
    }
    let trial = w.resource_scope(|w, mut frame: Mut<LiveBrainPresentationFrameResource>| {
        let mut owner = w.non_send_mut::<ProductionGpuBrainRuntimeResource>();
        let runtime = &mut owner.runtime;
        let village = runtime.world().village_snapshot();
        let studio = village.pieces.iter().find_map(|(&id, p)| (p.kind == "studio").then_some(id)).unwrap();
        let mut design = CreatureBlueprint::preset_biped();
        design.auto_generate_variants();
        let design = Arc::new(design);
        let first = runtime.create_studio_ball(studio, design.clone()).unwrap();
        let second = runtime.create_studio_ball(studio, design.clone()).unwrap();
        let world = runtime.world();
        frame.refresh_world_objects(world);
        Trial {
            first,
            second,
            original: world.entity(second).unwrap().position,
            design,
            deadline: world.island_dressing_state().unwrap().eggs[&second.raw()].hatch_at,
            tick: world.tick(),
            phase: Phase::Start,
            frames: 0,
        }
    });
    let done = Finished::default();
    app.insert_resource(done.clone())
        .insert_resource(trial)
        .insert_resource(menu::MenuState::default())
        .init_resource::<Controls>()
        .add_systems(First, send_input.before(PickingSystems::Input))
        .add_systems(Update, check_paused_workshop.after(ProductionVoxelPresentationSet::LiveGpuTick))
        .add_systems(Last, |mut windows: Query<&mut Window, With<PrimaryWindow>>| {
            let mut primary = windows.single_mut().unwrap();
            let w = primary.bypass_change_detection();
            assert!(!w.visible);
            w.focused = false;
            w.set_cursor_position(None);
        });
    assert!(app.run().is_success());
    assert!(done.0.load(Ordering::Relaxed), "paused workshop walkthrough did not finish");
}
