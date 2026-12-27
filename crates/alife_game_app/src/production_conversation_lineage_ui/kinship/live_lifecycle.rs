//! Opt-in production GPU regression. Run with --ignored --nocapture --test-threads=1.
//! The launcher owns a temporary profile and runs each phase in a private process.
use super::*;
use crate::bevy_shell::{
    build_production_voxel_frontend_app_shell, ProductionGpuBrainAuthorityResource,
    ProductionGpuBrainTickScheduleResource,
};
use crate::{
    default_environment_manifest_path, NewGameFounderSelection, ProductionFrontendProfileId,
    ProductionVoxelLaunchConfig, ProductionWorldSource,
};
use alife_core::{BodyEventDelta, BrainScaleTier, PassiveBodyUpkeepPolicy, SensorProfile, Validate};
use alife_world::PortableSaveFile;
use bevy::input::keyboard::{Key, NativeKey};
use bevy::time::TimeUpdateStrategy;
use std::{
    env, fs,
    process::Command,
    time::{Duration, Instant},
};

mod checkpoint;

const SEED: u64 = 21_419;
const PHASE: &str = "QUALIA_LIFECYCLE_TEST_PHASE";

#[test]
#[ignore = "requires a hardware GPU and several thousand live production ticks"]
fn new_game_turnover_and_fresh_process_memorials() {
    let exe = env::current_exe().unwrap();
    if let Ok(phase) = env::var(PHASE) {
        let root = exe.parent().unwrap();
        assert_eq!(env::var_os("LOCALAPPDATA").unwrap(), root.join("profile").as_os_str());
        println!("lifecycle phase={phase} pid={}", std::process::id());
        match phase.as_str() {
            "hatch" => hatch(root),
            "retire" => retire(root),
            "reopen" => reopen(root),
            _ => panic!("unknown lifecycle test phase"),
        }
        fs::write(root.join(phase), b"passed").unwrap();
        return;
    }
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    let private = root.join(format!("lifecycle{}", env::consts::EXE_SUFFIX));
    fs::copy(exe, &private).unwrap();
    for phase in ["hatch", "retire", "reopen"] {
        let status = Command::new(&private)
            .args(["new_game_turnover_and_fresh_process_memorials", "--ignored", "--nocapture", "--test-threads=1"])
            .current_dir(root)
            .env(PHASE, phase)
            .env("ALIFE_NO_AUDIO", "1")
            .env_remove("ALIFE_GRAPHICS_CAPTURE_DIR")
            .env("LOCALAPPDATA", root.join("profile"))
            .env("APPDATA", root.join("roaming"))
            .env("ALIFE_SLM_PRIOR", "off")
            .status()
            .unwrap();
        assert!(status.success() && root.join(phase).is_file(), "{phase} failed: {status}");
    }
}

fn open(root: &Path, new_game: bool) -> (App, ProductionVoxelLaunchSummary, Option<PortableSaveFile>) {
    let mut launch = ProductionVoxelLaunchConfig::from_manifest(
        default_environment_manifest_path(),
        None,
        ProductionFrontendProfileId::MinimumSettings30x30,
    )
    .unwrap();
    launch.require_gpu = true;
    launch.dry_run = true; // MinimalPlugins. No window, renderer, audio or interactive worker.
    launch.ui_settings_path = Some(root.join("profile/ui.json"));
    launch.world_source = ProductionWorldSource::NewGame { seed: SEED };
    launch.app_launch.save_path = launch.canonical_new_game_save_path().unwrap();
    assert!(launch.app_launch.save_path.starts_with(root));
    let assets = root.join("inputs");
    let cold_input = if new_game {
        fs::create_dir_all(assets.join("assets")).unwrap();
        let reference = "assets/tiny_generated_weights_ref.json";
        fs::copy(launch.app_launch.asset_root.join(reference), assets.join(reference)).unwrap();
        assert_eq!(launch.new_game_founder, NewGameFounderSelection::CertifiedStandard2048);
        assert_eq!(launch.effective_population(), 4);
        None
    } else {
        launch.world_source = ProductionWorldSource::LoadExisting;
        // Capture the preceding process's file before admission can reconcile or republish it.
        Some(PortableSaveFile::from_json_file(&launch.app_launch.save_path).unwrap())
    };
    launch.app_launch.asset_root = assets;
    let (mut app, summary) = build_production_voxel_frontend_app_shell(&launch).unwrap();
    let hw = runtime(&app).hardware_receipt();
    println!(
        "hardware={} backend={} seed={SEED} start={} population={}",
        hw.adapter_name,
        hw.backend_api,
        tick(&app),
        summary.effective_population
    );
    assert!(summary.diagnostics.authoritative && summary.real_save_loaded && !summary.mock_data_source);
    assert_eq!(summary.save_path, launch.app_launch.save_path);
    assert!(summary.save_path.starts_with(root) && summary.asset_root.starts_with(root));
    assert!(summary.ui_settings_path.starts_with(root) && summary.player_settings_path.starts_with(root));
    assert!(runtime(&app).player_lineage_archive().unwrap().0.root().starts_with(root));
    assert_eq!(Path::new(&summary.ui_settings.runtime_save_path), summary.save_path);
    assert!(!runtime(&app).world().age_death_disabled());
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(34)));
    app.update();
    press(&mut app, KeyCode::Enter);
    app.world_mut().resource_mut::<ProductionGpuBrainTickScheduleResource>().pause();
    // Play closes the opening menu with a release gate until the next idle frame.
    app.update();
    assert!(!menu::captures_input_state(app.world().resource::<menu::MenuState>()));
    (app, summary, cold_input)
}

fn runtime(app: &App) -> &GpuLiveBrainRuntime {
    &app.world().non_send::<ProductionGpuBrainRuntimeResource>().runtime
}

fn tick(app: &App) -> u64 {
    runtime(app).world().tick().raw()
}

fn press(app: &mut App, key_code: KeyCode) {
    app.world_mut().write_message(KeyboardInput {
        key_code,
        logical_key: if key_code == KeyCode::Enter { Key::Enter } else { Key::Unidentified(NativeKey::Unidentified) },
        state: ButtonState::Pressed,
        text: None,
        repeat: false,
        window: Entity::PLACEHOLDER,
    });
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(key_code);
    app.update();
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().reset_all();
}

fn step(app: &mut App) {
    let before = tick(app);
    let completed =
        app.world().resource::<ProductionGpuBrainTickScheduleResource>().performance_counters().completed_ticks;
    let presented = &app.world().resource::<LiveBrainPresentationFrameResource>().current;
    let published_tick = presented.authoritative_world_tick;
    let before_hatch =
        (!runtime(app).world().island_dressing_state().unwrap().eggs.is_empty()).then(|| presented.clone());
    let deadline = Instant::now() + Duration::from_secs(180);
    // Startup and pending checkpoint publication both preserve the queued step.
    app.world_mut().resource_mut::<ProductionGpuBrainTickScheduleResource>().queue_step();
    while tick(app) == before {
        app.update();
        let state = &app.world().resource::<ProductionGpuBrainAuthorityResource>().telemetry;
        assert!(state.authoritative, "GPU authority lost at {before}: {:?}", state.unavailable_reason);
        assert!(
            Instant::now() < deadline,
            "no progress at {before}: {}",
            runtime(app).persistence_shutdown_diagnostics()
        );
    }
    assert_eq!(tick(app), before + 1);
    let counters = app.world().resource::<ProductionGpuBrainTickScheduleResource>().performance_counters();
    assert_eq!(counters.completed_ticks, completed + 1);
    let rt = runtime(app);
    let world = rt.world();
    let roster = world.organism_registry();
    let residency = rt.residency_summary();
    assert_eq!(residency.handle_count, roster.len());
    assert_eq!(residency.resident_count, roster.len());
    let frames = app.world().resource::<LiveBrainPresentationFrameResource>();
    let frame = &frames.current;

    // Eggs hatch during world advance, after this tick's decisions. Reconciliation
    // admits each child immediately, but the shell retains the last complete frame
    // until every resident has a summary. Never credit a newborn with a prior action.
    let mut hatched = false;
    for child in roster.iter().filter(|r| r.birth_tick() == world.tick()) {
        hatched = true;
        let id = child.organism_id();
        assert!(child.genome().provenance.ordinary_birth);
        assert_eq!(rt.archive_birth_manifest(id), Some(child.archive().birth_manifest_digest().unwrap()));
        assert!(rt.passive_life_statistics(id).is_some());
        assert!(frame.organism(child.world_entity_id()).is_none());
        assert!(frame.cognitive_for_organism(id).is_none());
        println!("hatch tick={} id={} retained_frame={}", tick(app), id.raw(), frame.authoritative_world_tick.raw());
    }
    if hatched {
        assert!(before_hatch.as_ref() == Some(frame), "hatch must retain the complete pre-hatch frame at {before}");
        return;
    }

    // The first step without another hatch must publish the entire cohort.
    assert_eq!(frames.previous.authoritative_world_tick, published_tick);
    assert_eq!(frame.authoritative_world_tick, world.tick());
    assert_eq!(frame.organism_count(), residency.handle_count);
    assert_eq!(frame.tick_summaries.len(), roster.len());
    for record in roster.iter() {
        let id = record.organism_id();
        assert_eq!(frame.organism(record.world_entity_id()).unwrap().organism_id, id);
        assert!(frame.cognitive_for_organism(id).is_some());
        let summary = frame.tick_summaries.iter().find(|s| s.organism_id == id).unwrap();
        assert_eq!(summary.tick_after, world.tick());
        assert_eq!(summary.world_tick_after, world.tick());
    }
    if published_tick.raw() < before {
        println!("complete post-hatch frame tick={} residents={}", tick(app), frame.organism_count());
    }
}

fn save(app: &mut App, summary: &ProductionVoxelLaunchSummary) -> PortableSaveFile {
    let requested = runtime(app).world().clone();
    let before = requested.tick().raw();
    press(app, KeyCode::KeyS);
    let deadline = Instant::now() + Duration::from_secs(180);
    loop {
        let ux = app.world().resource::<Fvr05ProductionUxStateResource>();
        assert!(ux.last_error.is_none(), "save failed: {:?}", ux.last_error);
        if runtime(app).persistence_idle_for_shutdown()
            && ux.last_action.starts_with("Saved exact GPU checkpoint asynchronously:")
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "save timed out: {} {}",
            ux.last_action,
            runtime(app).persistence_shutdown_diagnostics()
        );
        std::thread::sleep(Duration::from_millis(5));
        app.update();
    }
    let saved = PortableSaveFile::from_json_file(&summary.save_path).unwrap();
    let (_, verified) = crate::GpuDurableSaveManifest::open_loaded(&summary.save_path, &summary.asset_root).unwrap();
    assert!(verified.authority_generation().is_some());
    assert_eq!(digest(&verified.save), digest(&saved), "compatibility copy disagrees with authority");
    assert_eq!(before, tick(app));
    assert_eq!(saved.world.tick.raw(), before);
    assert_eq!(saved.creatures.len(), runtime(app).residency_summary().handle_count);
    checkpoint::verify(&saved, &[("save request", &requested), ("after publication", runtime(app).world())]);
    println!("saved tick={before} population={} digest={}", saved.creatures.len(), digest(&saved));
    saved
}

fn digest(value: &impl serde::Serialize) -> blake3::Hash {
    blake3::hash(&serde_json::to_vec(value).unwrap())
}

fn assert_exact(app: &mut App, saved: &PortableSaveFile, phase: &str) {
    let mut host = app.world_mut().non_send_mut::<ProductionGpuBrainRuntimeResource>();
    let rt = &mut host.runtime;
    let disk = checkpoint::verify(saved, &[(phase, rt.world())]);
    let restored = rt.capture_portable_checkpoint().unwrap();
    assert_eq!(saved.world.tick, rt.world().tick());
    checkpoint::assert_serialized(phase, "world", &saved.world, &restored.world);
    assert_eq!(saved.creatures.len(), restored.creatures.len());
    for (expected, actual) in saved.creatures.iter().zip(&restored.creatures) {
        let brain = expected.gpu_brain.as_ref().unwrap();
        assert_eq!(brain.checkpoint_tick, saved.world.tick);
        assert_eq!(brain.sensor_profile.profile().unwrap(), SensorProfile::GroundedTerrainVisionV1);
        assert!(brain.exact_cognitive_state.is_some() && brain.life_statistics.is_some());
        checkpoint::assert_serialized(phase, &format!("creature {}", expected.organism_id.raw()), expected, actual);
        let record = rt.world().organism_registry().get(expected.organism_id).unwrap();
        assert_eq!(rt.archive_birth_manifest(expected.organism_id), record.archive().birth_manifest_digest());
    }
    assert_eq!(digest(&saved.assets), digest(&restored.assets));
    let relationships = rt.world().habitat_presentation_projection().unwrap();
    assert_eq!(relationships, disk.habitat_presentation_projection().unwrap());
    let pairs = relationships.creatures.iter().map(|c| c.relationships.len()).sum::<usize>();
    let observed = relationships
        .creatures
        .iter()
        .flat_map(|c| &c.relationships)
        .filter(|r| {
            matches!(r.affinity, PresentationEvidence::Observed { .. })
                || matches!(r.trust, PresentationEvidence::Observed { .. })
                || matches!(r.fear, PresentationEvidence::Observed { .. })
        })
        .count();
    let learned =
        saved.creatures.iter().filter(|c| c.gpu_brain.as_ref().unwrap().learning_transaction_generation > 0).count();
    for pair in &saved.world.peer_scent_familiarity {
        assert!(pair.state.encounters > 0 && pair.state.familiarity > 0.0);
        assert_eq!(rt.world().peer_scent_familiarity(pair.observer, pair.peer), Some(pair.state));
    }
    println!(
        "verified tick={} acquired={} learning={learned} relationships={pairs} observed={observed} scent_pairs={} signature={:?}",
        saved.world.tick.raw(),
        digest(&saved.creatures),
        saved.world.peer_scent_familiarity.len(),
        rt.world().canonical_signature_digest().unwrap()
    );
    assert!(learned > 0, "{phase} lost all learning transactions");
    assert!(observed > 0, "{phase} has no observed relationships");
    assert!(!saved.world.peer_scent_familiarity.is_empty(), "{phase} has no learned peer scent");
}

// Sight reaches farther than scent. Praise builds familiarity with the player.
// Neither guarantees a scent encounter between two surviving offspring.
fn introduce_offspring_if_needed(app: &mut App) -> Option<(OrganismId, OrganismId)> {
    let mut host = app.world_mut().non_send_mut::<ProductionGpuBrainRuntimeResource>();
    let world = host.runtime.world();
    let mut children: Vec<_> = world
        .organism_registry()
        .iter()
        .filter(|r| r.genome().provenance.ordinary_birth && r.lifecycle().is_alive())
        .map(|r| (r.organism_id(), r.world_entity_id()))
        .collect();
    if children.iter().any(|&(a, _)| children.iter().any(|&(b, _)| world.peer_scent_familiarity(a, b).is_some())) {
        return None;
    }

    // Use the ordinary Hand once, on dry, clear ground. Only the following
    // live tick can create the two directed familiarity records.
    children.sort_unstable_by_key(|(id, _)| id.raw());
    let objects = world.object_snapshot_map();
    let terrain = world.terrain().unwrap();
    let &(visitor, body) = children
        .iter()
        .find(|&&(id, entity)| {
            let origin = world.entity(entity).unwrap().position;
            world.can_begin_player_hold(entity)
                && terrain.walkable(origin.x, origin.z)
                && !objects.values().any(|o| !o.consumed && o.carried_by == Some(id))
        })
        .expect("no unencumbered offspring for the Hand");
    let radius = terrain.limits().body_radius.max(world.entity(body).unwrap().radius);
    let separation = 0.4 * alife_world::KIN_SCENT_RADIUS;
    let (peer, site) = children
        .iter()
        .filter(|&&(id, _)| id != visitor)
        .find_map(|&(peer, entity)| {
            let p = world.entity(entity).unwrap().position;
            (0..16).find_map(|i| {
                let (z, x) = (i as f32 * std::f32::consts::TAU / 16.0).sin_cos();
                let target = Vec3f::new(p.x + separation * x, p.y, p.z + separation * z);
                let site = world.grounded_unladen_endpoint(p, target)?;
                let clear = world.island_water_at(site.x, site.z).is_none()
                    && objects.values().all(|o| {
                        o.consumed
                            || o.id == body
                            || (site.x - o.position.x).hypot(site.z - o.position.z) > radius + o.radius
                    });
                clear.then_some((peer, site))
            })
        })
        .expect("no clear landing near a surviving peer");
    host.runtime.begin_player_hold(body).unwrap();
    host.runtime.move_player_hold(site).unwrap();
    assert_eq!(host.runtime.release_player_hold().unwrap(), Some(body));
    assert!(host.runtime.world().peer_scent_familiarity(visitor, peer).is_none());
    Some((visitor, peer))
}

fn hatch(root: &Path) {
    let (mut app, summary, _) = open(root, true);
    let world = runtime(&app).world();
    let founders = (1..=4).map(|id| world.organism_registry().get(OrganismId(id)).unwrap()).collect::<Vec<_>>();
    let r86 = crate::certified_n2048_germline().unwrap();
    let weights = r86.compiler_inputs.n2048_candidate_asset().unwrap().weights();
    assert_eq!(weights.len(), 32_768);
    for (i, record) in founders.iter().enumerate() {
        use alife_world::FoundingChemistryBreed::{Bramblekin, Hearthkin};
        let breed = if i < 2 { Hearthkin } else { Bramblekin };
        assert_eq!(record.phenotype().kin_scent, Some(breed.kin_scent_signature()));
        assert_eq!(record.genome().brain.construction.n2048_germline_branches, Some(512));
        assert!(record.genome().n2048_foundation_candidate.as_ref().unwrap().weights() == weights);
    }
    println!("certified R86 N2048, 32768 weights, 512 branches, two Hearthkin and two Bramblekin");
    assert_ne!(founders[0].genome().lineage_id, founders[2].genome().lineage_id);
    assert_ne!(founders[0].phenotype().chemistry.biochemical, founders[2].phenotype().chemistry.biochemical);
    assert_eq!(runtime(&app).lineage_archive_manifest_count().unwrap(), Some(4));
    let mut count = 4;
    loop {
        step(&mut app);
        let now = tick(&app);
        let rt = runtime(&app);
        let n = rt.world().organism_registry().len();
        if n != count || now.is_multiple_of(250) {
            println!(
                "ordinary tick={now} residents={n} eggs={} sealed_patches={}",
                rt.world().island_dressing_state().unwrap().eggs.len(),
                rt.authority_telemetry().sealed_patches
            );
        }
        assert!(now < 18_000, "no natural cohort at {now}");
        count = n;
        let frame = &app.world().resource::<LiveBrainPresentationFrameResource>().current;
        if count >= 7 && frame.authoritative_world_tick == rt.world().tick() {
            break;
        }
    }
    // A real player interaction gives the surviving cohort a separate learned
    // relationship with the player. All conceptions and hatches remain natural.
    let offspring = runtime(&app)
        .world()
        .organism_registry()
        .iter()
        .filter(|r| r.genome().provenance.ordinary_birth)
        .map(|r| (r.organism_id(), runtime(&app).world().entity(r.world_entity_id()).unwrap().position))
        .collect::<Vec<_>>();
    for (id, source) in offspring {
        app.world_mut()
            .non_send_mut::<ProductionGpuBrainRuntimeResource>()
            .runtime
            .provide_player_interaction_v1(id, source, alife_world::PlayerInteractionV1::Praise)
            .unwrap();
    }
    for _ in 0..31 {
        step(&mut app);
    }
    let introduced = introduce_offspring_if_needed(&mut app);
    step(&mut app);
    if let Some((a, b)) = introduced {
        let world = runtime(&app).world();
        for (observer, peer) in [(a, b), (b, a)] {
            let learned = world.peer_scent_familiarity(observer, peer).expect("live tick missed the introduction");
            assert_eq!((learned.encounters, learned.last_interaction_tick), (1, world.tick()));
        }
        println!("offspring {} and {} learned each other's scent at tick={}", a.raw(), b.raw(), tick(&app));
    }
    let saved = save(&mut app, &summary);
    assert!(saved.world.last_familiarity.keys().any(|id| *id > 4));
    assert_eq!(saved.config.brain_class, BrainScaleTier::Standard2048);
    assert!(
        saved
            .world
            .organism_records
            .as_ref()
            .unwrap()
            .iter()
            .filter(|r| r.genome().provenance.ordinary_birth && r.birth_tick().raw() > 0)
            .count()
            >= 3
    );
    assert_exact(&mut app, &saved, "post-hatch capture");
}

// Project only the founder's organs through the real senescence curve.
// The world clock, lifecycle flags, archive, brain and children stay untouched.
fn force_terminal_wear(app: &mut App, id: OrganismId) {
    let rt = runtime(app);
    let record = rt.world().organism_registry().get(id).unwrap();
    let entity = record.world_entity_id();
    let lifespan = PassiveBodyUpkeepPolicy::reference_lifespan_ticks(record.phenotype());
    let age = lifespan * 3 / 4;
    let row = app.world().resource::<LiveBrainPresentationFrameResource>().current.organism(entity).unwrap();
    assert_eq!(row.visible_life_stage(Tick(age)), Some(alife_core::DevelopmentStage::Elder));
    let project = |age| {
        record
            .biochemistry()
            .advance_with_age(Tick(age), Tick(age), BodyEventDelta::zero(), record.phenotype())
            .unwrap()
            .body
    };
    let late = project(age);
    let terminal = project(lifespan * 2);
    assert!(0.0 < late.health && late.health < record.biochemistry().body.health);
    assert!(terminal.health == 0.0 && terminal.energy > 0.0);
    println!(
        "forced organ wear id={} reference={lifespan} health={:.4}->{:.4}->0.0",
        id.raw(),
        record.biochemistry().body.health,
        late.health
    );
    for body in [late, terminal] {
        {
            let mut host = app.world_mut().non_send_mut::<ProductionGpuBrainRuntimeResource>();
            let mut registry = host.runtime.world().organism_registry().clone();
            registry
                .with_biology_mut(id, |bio| {
                    bio.body = body;
                    Ok(())
                })
                .unwrap();
            host.runtime.world_mut().replace_organism_record_exact(registry.get(id).unwrap().clone()).unwrap();
        }
        step(app);
        let present = runtime(app).world().organism_registry().get(id).is_some();
        assert_eq!(present, body.health > 0.0, "the world must retire only the terminal body");
    }
}

fn load(app: &mut App) {
    press(app, KeyCode::KeyL);
    app.update();
    press(app, KeyCode::ArrowDown);
    press(app, KeyCode::Enter);
    app.update();
    press(app, KeyCode::Escape);
    app.update();
    let ux = app.world().resource::<Fvr05ProductionUxStateResource>();
    if ux.last_error.is_none() {
        let frame = &app.world().resource::<LiveBrainPresentationFrameResource>().current;
        let gpu = &app.world().resource::<ProductionGpuBrainAuthorityResource>().telemetry;
        assert!(gpu.authoritative);
        assert_eq!(gpu.checkpoint_tick, Some(tick(app)));
        assert_eq!(frame.authoritative_world_tick.raw(), tick(app));
        assert_eq!(ux.gpu_runtime_state.last_safe_checkpoint.world_tick, frame.authoritative_world_tick);
        assert_eq!(ux.save_metadata.creature_count, frame.organism_count());
    }
}

fn load_path(app: &mut App, path: &Path) {
    app.world_mut().resource_mut::<Fvr05ProductionUxStateResource>().settings.runtime_save_path =
        path.display().to_string();
    load(app);
}

fn open_family(app: &mut App, id: WorldEntityId) {
    use alife_world::{StableVoxelObjectRef, VoxelChunkCoord, VoxelTileCoord};
    let object = runtime(app).world().entity(id).unwrap();
    let pos = object.position;
    let tile = VoxelTileCoord::new(pos.x.floor() as i32, pos.z.floor() as i32);
    let target = StableVoxelObjectRef {
        kind: if object.kind == WorldObjectKind::Agent {
            StableVoxelRefKind::Creature
        } else {
            StableVoxelRefKind::Resource
        },
        stable_id: Some(id),
        chunk: VoxelChunkCoord::for_tile(16, tile),
        tile: Some(tile),
    };
    app.world_mut().resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = Some(target);
    press(app, KeyCode::KeyY);
    let album = app.world().resource::<State>().album.as_ref().expect("Y must open the family album");
    assert_eq!(album.focus, id.raw());
}

fn verify_album(app: &mut App) {
    let alive = runtime(app).world().organism_registry().len();
    let first = runtime(app).world().organism_registry().iter().next().unwrap();
    let child = first.world_entity_id().raw();
    open_family(app, WorldEntityId(child));
    let state = app.world().resource::<State>();
    let c = &state.chronicle;
    println!(
        "album living={} deceased={} memorials={} generation={}",
        c.living, c.deceased, c.memorials, c.max_generation
    );
    assert_eq!((c.living, c.deceased, c.memorials), (alive, 4, 4));
    let family = state.album.as_ref().unwrap();
    assert!(family.generation_of(child) >= 2);
    let member = &family.members[&child];
    assert_eq!(member.parents.len(), 2);
    for &g in &member.parents {
        let Relative::Individual(id) = family.parent(member, g) else { panic!("missing parent {g}") };
        let parent = &family.members[&id];
        assert!(!parent.alive && parent.founder);
        assert!(family.members[&child].born > parent.born);
    }
    press(app, KeyCode::ArrowUp);
    let album = app.world().resource::<State>().album.as_ref().unwrap();
    assert!(!album.members[&album.focus].alive);
    press(app, KeyCode::Backspace);
    assert_eq!(app.world().resource::<State>().album.as_ref().unwrap().focus, child);
    press(app, KeyCode::Escape);
    app.update();
    let stone = runtime(app).world().entity_id("memorial-1").unwrap();
    open_family(app, stone);
    let state = app.world().resource::<State>();
    let member = &state.album.as_ref().unwrap().members[&stone.raw()];
    assert!(!member.alive && member.founder);
    assert_eq!(member.promotion, pedigree::PromotionEligibility::NoRetainedCheckpoint);
    assert!(state.archived.is_empty(), "ordinary genetic archives are not breed clones");
    if let Some(link) = runtime(app).world().island_dressing_state().unwrap().memorial_archives.get(&1) {
        assert_eq!(member.name, link.name);
    }
    press(app, KeyCode::Escape);
    app.update();
    let root = runtime(app).player_lineage_archive().unwrap().0.root().to_owned();
    let mut ui = app.world_mut().resource_mut::<ProductionConversationLineageUiState>();
    assert_eq!(ui.lineage_root, root);
    ui.ensure_lineage_loaded();
    assert_eq!(ui.lineage_rows.len(), alive + 4, "{}", ui.status);
    assert_eq!(ui.lineage_rows.iter().filter(|r| r.deceased).count(), 4);
}

fn verify_lives(app: &App) {
    let rt = runtime(app);
    let (library, run) = rt.player_lineage_archive().unwrap();
    assert_eq!(library.life_manifest_digests().unwrap().len(), 4);
    let living = rt.world().organism_registry().len();
    assert_eq!(library.manifest_count().unwrap(), (living + 8) as u64);
    for raw in 1..=4 {
        let id = OrganismId(raw);
        let digest = library.latest_manifest_for(run, id).unwrap().unwrap();
        let link = &rt.world().island_dressing_state().unwrap().memorial_archives[&raw];
        assert_eq!(link.life_manifest_digest, digest);
        let life = library.load_manifest(digest).unwrap();
        assert_eq!(life.life.as_ref().unwrap().death_tick, link.death_tick);
        assert!(matches!(life.life.as_ref().unwrap().checkpoint, ArchiveCheckpointDisposition::NotSelected));
        let birth = library.load_manifest(life.previous_manifest_digest.unwrap()).unwrap();
        assert_eq!(birth.genetic, life.genetic);
        let stats = library.load_life_statistics(&life).unwrap();
        assert_eq!(stats.death_tick(), Some(life.life.as_ref().unwrap().death_tick));
        assert_eq!(stats.organism_id(), id);
        assert!(stats.survival_ticks() > 0);
        assert!(rt.world().entity_id(&format!("memorial-{raw}")).is_some());
        assert!(rt.world().organism_registry().get(id).is_none());
        println!("memorial id={raw} death={} manifest={digest}", stats.death_tick().unwrap().raw());
    }
}

fn retire(root: &Path) {
    let (mut app, summary, cold_input) = open(root, false);
    let saved = cold_input.unwrap();
    assert_exact(&mut app, &saved, "cold load before retirement");
    let surviving_pairs: Vec<_> =
        saved.world.peer_scent_familiarity.iter().filter(|p| p.observer.raw() > 4 && p.peer.raw() > 4).collect();
    assert!(!surviving_pairs.is_empty(), "no offspring learned a surviving peer's scent before turnover");
    println!("offspring scent records before retirement={}", surviving_pairs.len());
    let prior = root.join("before-retirement.json");
    saved.to_json_file(&prior).unwrap();
    for raw in 1..=4 {
        let id = OrganismId(raw);
        let record = runtime(&app).world().organism_registry().get(id).unwrap();
        let old_name = runtime(&app).world().entity(record.world_entity_id()).unwrap().label.clone();
        let born = record.archive().birth_manifest_digest().unwrap();
        force_terminal_wear(&mut app, id);
        let rt = runtime(&app);
        let receipt = rt.archive_retirement_receipt(id).unwrap();
        receipt.validate_contract().unwrap();
        assert_eq!(receipt.death_tick, rt.world().tick());
        assert_eq!(rt.world().organism_registry().len(), rt.residency_summary().handle_count);
        let link = &rt.world().island_dressing_state().unwrap().memorial_archives[&raw];
        assert_eq!(link.name, old_name);
        assert_eq!(link.life_manifest_digest, receipt.committed_manifest_digest);
        let library = rt.player_lineage_archive().unwrap().0;
        assert_eq!(library.load_manifest(link.life_manifest_digest).unwrap().previous_manifest_digest, Some(born));
    }
    for _ in 0..32 {
        step(&mut app);
    }
    verify_lives(&app);
    for pair in surviving_pairs {
        let now = runtime(&app).world().peer_scent_familiarity(pair.observer, pair.peer).expect("lost surviving pair");
        assert!(
            now.encounters >= pair.state.encounters && now.last_interaction_tick >= pair.state.last_interaction_tick,
            "surviving scent history regressed from {pair:?} to {now:?}"
        );
    }
    let saved = save(&mut app, &summary);
    assert!(saved.creatures.iter().all(|c| c.organism_id.raw() > 4));
    assert!(!saved.world.last_familiarity.is_empty() && saved.world.last_familiarity.keys().all(|id| *id > 4));
    assert!(saved.world.peer_scent_familiarity.iter().all(|p| p.observer.raw() > 4 && p.peer.raw() > 4));
    assert_ne!(usize::from(summary.effective_population), saved.creatures.len());
    // The previous quick-load path reused the launch count and rejected this
    // valid checkpoint before it could reach GPU staging.
    let stale = crate::production_voxel_frontend::production_voxel_save_with_population(
        saved.clone(),
        &summary.asset_root,
        summary.profile_id,
        summary.effective_population,
    );
    assert!(stale.unwrap_err().to_string().contains("canonical save owns"));
    step(&mut app);
    load(&mut app);
    let ux = app.world().resource::<Fvr05ProductionUxStateResource>();
    assert!(ux.last_error.is_none(), "in-game load failed: {:?}", ux.last_error);
    assert_eq!(usize::from(ux.population), saved.creatures.len());
    assert_exact(&mut app, &saved, "quick load after retirement");
    verify_lives(&app);
    verify_album(&mut app);
    // The archive still contains lives from the later world. Rewinding must
    // reattach the original births and never turn those lives into ghosts.
    load_path(&mut app, &prior);
    assert_exact(&mut app, &PortableSaveFile::from_json_file(&prior).unwrap(), "rewind to founders");
    let founder = runtime(&app).world().organism_registry().get(OrganismId(1)).unwrap().world_entity_id();
    open_family(&mut app, founder);
    assert_eq!(app.world().resource::<State>().chronicle.deceased, 0);
    press(&mut app, KeyCode::Escape);
    app.update();
    load_path(&mut app, &summary.save_path);
    assert_exact(&mut app, &saved, "return from rewind");
    verify_album(&mut app);
    let (library, _) = runtime(&app).player_lineage_archive().unwrap();
    let index = library.root().join("lineage.db");
    drop(app);
    // Only corrupt the rebuildable index in the disposable world.
    assert!(index.starts_with(root) && index.is_file());
    fs::write(index, b"bad derived index").unwrap();
}

fn reject_without_mutation(app: &mut App, path: &Path) {
    let checkpoint = |app: &mut App| {
        let mut host = app.world_mut().non_send_mut::<ProductionGpuBrainRuntimeResource>();
        digest(&host.runtime.capture_portable_checkpoint().unwrap())
    };
    let before = checkpoint(app);
    load_path(app, path);
    let ux = app.world().resource::<Fvr05ProductionUxStateResource>();
    let error = ux.last_error.as_ref().expect("invalid save was accepted");
    assert_eq!(ux.last_action, "Load failed; current world left unchanged");
    println!("rejected load tick={} error={error}", tick(app));
    assert_eq!(before, checkpoint(app), "failed Load changed acquired state");
}

fn reopen(root: &Path) {
    let (mut app, summary, cold_input) = open(root, false);
    let saved = cold_input.unwrap();
    assert_exact(&mut app, &saved, "cold load after retirement");
    verify_lives(&app);
    verify_album(&mut app);
    let before = tick(&app);
    for _ in 0..16 {
        step(&mut app);
    }
    assert!(runtime(&app).authority_telemetry().sealed_patches > 0);
    let broken = root.join("broken.json");
    fs::write(&broken, b"truncated").unwrap();
    reject_without_mutation(&mut app, &broken);

    // The public JSON stays playable as a compatibility document. Corrupt
    // only an immutable sibling of a disposable copy of the authority pointer.
    let damaged = root.join("damaged");
    let copy = damaged.join("copy.json");
    crate::GpuDurableSaveManifest::publish_snapshot(&copy, &summary.asset_root, &saved).unwrap();
    let header: serde_json::Value = serde_json::from_slice(&fs::read(&copy).unwrap()).unwrap();
    let artifact = damaged.join(header["gpu_checkpoint_authority"]["save"]["file_name"].as_str().unwrap());
    assert_eq!(artifact.parent(), Some(damaged.as_path()));
    let mut bytes = fs::read(&artifact).unwrap();
    bytes[0] ^= 1;
    fs::write(&artifact, bytes).unwrap();
    assert_eq!(digest(&PortableSaveFile::from_json_file(&copy).unwrap()), digest(&saved));
    reject_without_mutation(&mut app, &copy);
    assert_eq!(tick(&app), before + 16);

    // Direct saves from before a memorial stored its life digest still reopen.
    let legacy_path = root.join("legacy-direct.json");
    let mut legacy = saved.clone();
    legacy.world.island_life.as_mut().unwrap().dressing.as_mut().unwrap().memorial_archives.clear();
    legacy.to_json_file(&legacy_path).unwrap();
    load_path(&mut app, &legacy_path);
    assert_exact(&mut app, &legacy, "legacy memorial load");
    verify_album(&mut app);
    load_path(&mut app, &summary.save_path);
    assert_exact(&mut app, &saved, "return from legacy save");
    step(&mut app);
    let continued = save(&mut app, &summary);
    assert!(continued.world.tick > saved.world.tick);
    println!("verified index recovery, rejected corrupt load, continued after reload tick={}", tick(&app));
}
