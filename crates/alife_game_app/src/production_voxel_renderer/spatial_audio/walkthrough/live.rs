//! Real four-founder GPU run with ECS input, no native window or sound device.
use super::*;
use crate::{
    bevy_shell::{build_production_voxel_frontend_app_shell, ProductionGpuBrainTickScheduleResource},
    production_voxel_renderer::{god_hand, menu},
    ProductionConversationLineageUiState, ProductionVoxelLaunchConfig, ProductionWorldSource,
};
use alife_core::UtteranceSourceKind;
use bevy::{
    ecs::system::RunSystemOnce,
    input::{
        keyboard::{Key, KeyboardInput, NativeKey},
        ButtonState,
    },
    prelude::{ButtonInput, KeyCode, MouseButton},
    time::TimeUpdateStrategy,
};
use std::collections::BTreeSet;

struct Walk {
    app: App,
    recorder: Recorder,
    window: Entity,
    seen: BTreeSet<u64>,
    speakers: BTreeSet<u64>,
}

impl Walk {
    fn frame(&mut self) {
        self.app.update();
        let offset = self.recorder.starts.len();
        self.recorder.capture(&mut self.app, 50);
        let frame = &self.recorder.starts[offset..];
        let live = &self.app.world().non_send::<ProductionGpuBrainRuntimeResource>().runtime;
        let ui = self.app.world().resource::<ProductionConversationLineageUiState>();
        let mut new = 0;
        for u in live.active_utterances() {
            if u.source_kind != UtteranceSourceKind::Creature || !self.seen.insert(u.utterance_id.raw()) {
                continue;
            }
            let speaker = u.speaker_id.unwrap().raw();
            self.speakers.insert(speaker);
            assert!(ui.presentation.is_seen(u.utterance_id));
            assert!(frame
                .iter()
                .any(|s| s.sound == Some(Sound::Voice) && s.position == Some(point(u.source_position))));
            eprintln!(
                "GPU voice tick={} speaker={speaker} utterance={} tokens={:?}",
                u.emitted_tick.raw(),
                u.utterance_id.raw(),
                u.tokens
            );
            new += 1;
        }
        assert_eq!(frame.iter().filter(|s| s.sound == Some(Sound::Voice)).count(), new);
    }

    // The audio check needs an actual recipient. The hand rub's subject can
    // stay asleep for the entire walkthrough. Keep it when awake, otherwise
    // point at the first awake resident without altering anyone's sleep.
    fn awake_target(&mut self, action: care_dock::Action, preferred: StableVoxelObjectRef) -> StableVoxelObjectRef {
        let start = self.tick();
        loop {
            let world = self.app.world().non_send::<ProductionGpuBrainRuntimeResource>().runtime.world();
            let awake = world
                .organism_registry()
                .iter()
                .filter(|r| r.lifecycle().is_alive() && !r.biochemistry().body.sleeping)
                .min_by_key(|r| (Some(r.world_entity_id()) != preferred.stable_id, r.organism_id().raw()));
            if let Some(listener) = awake {
                eprintln!(
                    "Audio {action:?} at tick {} for awake resident {}",
                    self.tick(),
                    listener.organism_id().raw()
                );
                return care_dock::contextual_target(action, None, None, Some(listener.world_entity_id()), world)
                    .expect("awake listener must have a live target");
            }
            assert!(self.tick() - start < 600, "no awake recipient before {action:?}");
            self.step();
        }
    }

    fn key(&mut self, code: KeyCode) {
        let world = self.app.world_mut();
        world.write_message(KeyboardInput {
            key_code: code,
            logical_key: if code == KeyCode::Enter { Key::Enter } else { Key::Unidentified(NativeKey::Unidentified) },
            state: ButtonState::Pressed,
            text: None,
            repeat: false,
            window: self.window,
        });
        world.resource_mut::<ButtonInput<KeyCode>>().press(code);
        self.frame();
        let mut keys = self.app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        keys.release(code);
        keys.clear();
    }

    fn tick(&self) -> u64 {
        self.app.world().resource::<LiveBrainPresentationFrameResource>().current.authoritative_world_tick.raw()
    }

    fn step(&mut self) {
        let before = self.tick();
        self.app.world_mut().resource_mut::<ProductionGpuBrainTickScheduleResource>().queue_step();
        self.frame();
        assert_eq!(self.tick(), before + 1);
    }

    fn pet_by_hand(&mut self, target: StableVoxelObjectRef, position: Vec3) {
        // Inject only the picked body and cursor. The actual hand recognizer
        // checks the stroke direction, elapsed time and world care receipt.
        let window = self.window;
        let world = self.app.world_mut();
        world.resource_mut::<Fvr03ProductionVoxelSelectionResource>().hovered = Some(target);
        world.get_mut::<Window>(window).unwrap().set_cursor_position(Some(Vec2::new(500., 380.)));
        world.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
        world.run_system_once(god_hand::input).unwrap();
        world.resource_mut::<ButtonInput<MouseButton>>().clear();
        for x in [550., 490.] {
            for _ in 0..9 {
                self.frame();
            }
            self.app.world_mut().get_mut::<Window>(window).unwrap().set_cursor_position(Some(Vec2::new(x, 380.)));
            self.frame();
        }
        self.app.world_mut().resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Left);
        self.frame();
        self.app.world_mut().resource_mut::<ButtonInput<MouseButton>>().clear();
        self.app.world_mut().get_mut::<Window>(window).unwrap().set_cursor_position(None);
        let purrs: Vec<_> = self.recorder.starts.iter().filter(|s| s.sound == Some(Sound::Purr)).collect();
        assert_eq!(purrs.len(), 1);
        assert_eq!(purrs[0].position, Some(position));
    }
}

#[test]
#[ignore = "requires a production Vulkan GPU, runs with a disposable save and device-free audio"]
fn r86_gpu_hand_care_and_conversation() {
    let dir = alife_storage::TemporaryDirectory::new().unwrap();
    let root = dir.path();
    let seed = 250_827;
    let mut launch = ProductionVoxelLaunchConfig::from_manifest(
        crate::default_environment_manifest_path(),
        None,
        crate::ProductionFrontendProfileId::MinimumSettings30x30,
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
        serde_json::to_vec(&crate::new_game_lifecycle::gpu_new_game_config(seed)).unwrap(),
    )
    .unwrap();
    launch.app_launch.save_path = root.join("source.json");
    launch.app_launch.start_paused = true;
    launch.ui_settings_path = Some(root.join("player-ui.json"));
    launch.world_source = ProductionWorldSource::NewGame { seed };
    launch.dry_run = true;
    launch.require_gpu = true;
    launch.population = Some(4);
    let (mut app, summary) = build_production_voxel_frontend_app_shell(&launch).unwrap();
    assert_eq!(summary.effective_population, 4);
    assert!(summary.save_path.starts_with(root) && summary.asset_root.starts_with(root));
    assert!(summary.ui_settings_path.starts_with(root) && summary.player_settings_path.starts_with(root));
    assert!(summary.diagnostics.authoritative);
    eprintln!("GPU audio walkthrough on {:?}", summary.diagnostics.adapter_name);
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(50)))
        .insert_resource(menu::MenuState::default());
    let window = app.world_mut().spawn((Window { focused: true, ..default() }, PrimaryWindow)).id();
    let recorder = attach_recorder(&mut app);
    sanctuary_audio::install_loops(&mut app);
    let mut walk = Walk { app, window, recorder, seen: BTreeSet::new(), speakers: BTreeSet::new() };
    for _ in 0..16 {
        walk.frame();
    }
    assert_eq!(walk.tick(), 0);
    let world = walk.app.world().non_send::<ProductionGpuBrainRuntimeResource>().runtime.world();
    let founder = world.organism_registry().iter().next().unwrap();
    assert_eq!(founder.genome().brain.construction.n2048_germline_branches, Some(512));
    let target =
        care_dock::contextual_target(care_dock::Action::Pet, None, None, Some(founder.world_entity_id()), world)
            .unwrap();
    let position = point(world.entity(founder.world_entity_id()).unwrap().position);
    walk.pet_by_hand(target, position);
    assert_eq!(walk.tick(), 0);
    walk.step();
    for (code, cue) in [
        (KeyCode::KeyE, AudioCue::CareFood),
        (KeyCode::KeyC, AudioCue::CarePet),
        (KeyCode::KeyJ, AudioCue::CareToy),
        (KeyCode::KeyK, AudioCue::CarePraise),
        (KeyCode::KeyV, AudioCue::CareScold),
        (KeyCode::KeyB, AudioCue::CareSlap),
    ] {
        let target = match code {
            KeyCode::KeyC => walk.awake_target(care_dock::Action::Pet, target),
            KeyCode::KeyK => walk.awake_target(care_dock::Action::Praise, target),
            KeyCode::KeyV => walk.awake_target(care_dock::Action::Scold, target),
            _ => target,
        };
        {
            let mut selection = walk.app.world_mut().resource_mut::<Fvr03ProductionVoxelSelectionResource>();
            selection.selected = Some(target);
            if matches!(code, KeyCode::KeyK | KeyCode::KeyV) {
                // Praise and scolding come from the hand. Aim at the listener,
                // not at the last patch of ground visited before the rub.
                selection.hovered = Some(target);
            }
        }
        let from = walk.recorder.starts.len();
        walk.key(code);
        if code == KeyCode::KeyE && !walk.recorder.starts[from..].iter().any(|s| s.cue == Some(cue)) {
            walk.key(KeyCode::Enter); // confirm the island food picker
        }
        let feedback = &walk.recorder.starts[from..];
        let ux = walk.app.world().resource::<Fvr05ProductionUxStateResource>();
        assert_eq!(
            feedback.iter().filter(|s| s.bus == Some(AudioBus::Sfx)).count(),
            1,
            "{code:?} at {}: {} {:?}, {feedback:?}",
            walk.tick(),
            ux.last_action,
            ux.last_error
        );
        assert_eq!(feedback.iter().filter(|s| s.cue == Some(cue)).count(), 1);
        let expected = sanctuary_audio::synthesize_cue(cue, true);
        let world = walk.app.world_mut();
        let mut players = world.query::<(&AudioCue, &AudioPlayer<ProceduralSound>)>();
        let assets = world.resource::<Assets<ProceduralSound>>();
        assert!(
            players.iter(world).any(|(id, p)| *id == cue && assets.get(&p.0).unwrap().samples == expected),
            "{cue:?}"
        );
        for _ in 0..6 {
            walk.step();
        }
    }
    for text in ["hello", "get food", "play", "hello"] {
        walk.app.world_mut().resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = Some(target);
        let mut speech = walk.app.world_mut().resource_mut::<ProductionConversationLineageUiState>();
        let before = speech.last_player_emission;
        speech.prepare_typed_speech_fixture(text);
        walk.key(KeyCode::Enter);
        assert_ne!(walk.app.world().resource::<ProductionConversationLineageUiState>().last_player_emission, before);
        for _ in 0..20 {
            walk.step();
        }
    }
    let tick = walk.tick();
    let count = walk.recorder.starts.len();
    for _ in 0..12 {
        walk.frame();
    }
    assert_eq!(walk.tick(), tick);
    assert_eq!(walk.recorder.starts.len(), count, "paused presentation must not replay a committed cue");
    eprintln!(
        "R86 GPU: {tick} ticks, {} calls from {} speakers, 1 rub, 6 care keys, 4 player messages",
        walk.seen.len(),
        walk.speakers.len()
    );
    walk.recorder.finish("r86-gpu");
}
