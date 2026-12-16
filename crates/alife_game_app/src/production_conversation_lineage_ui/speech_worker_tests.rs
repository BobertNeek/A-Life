//! CPU integration of the worker lifecycle, unaided translation, and world speech.
use super::*;
use alife_world::{HeadlessScenarioBuilder, StableVoxelObjectRef, VoxelChunkCoord, VoxelTileCoord};
use bevy::{
    ecs::message::{MessageCursor, Messages},
    input::keyboard::Key,
    prelude::Entity,
};
use std::{
    sync::mpsc::{self, Receiver, Sender},
    time::{Duration, Instant},
};

const WAIT_LIMIT: Duration = Duration::from_secs(5);

struct SyntheticCompletionGate(Option<Sender<()>>);
impl SyntheticCompletionGate {
    fn release(&mut self) {
        if let Some(tx) = self.0.take() {
            let _ = tx.send(());
        }
    }
}
impl Drop for SyntheticCompletionGate {
    fn drop(&mut self) {
        self.release();
    }
}

fn install_synthetic(
    worker: &mut ProductionSpeechTranslationWorker,
    panic_mode: bool,
) -> (SyntheticCompletionGate, Receiver<SpeechTranslationRequest>) {
    let (release, wait) = mpsc::channel();
    let (observed, snapshot) = mpsc::channel();
    worker.synthetic_translation = Some(Box::new(move |request| {
        observed.send(request.clone()).unwrap();
        wait.recv_timeout(WAIT_LIMIT).map_err(|e| format!("gate failed: {e}"))?;
        if panic_mode {
            // Exercise unwinding without timing the host panic hook and symbol loader.
            std::panic::resume_unwind(Box::new("synthetic translation panic"));
        }
        translate_speech_unaided(request).map(|r| (r, None)).map_err(|e| format!("{e}"))
    }));
    (SyntheticCompletionGate(Some(release)), snapshot)
}

fn synthetic_context(
    save_id: &str,
    addressee: Option<OrganismId>,
    source_position: Vec3f,
) -> SpeechTranslationJobContext {
    SpeechTranslationJobContext::Player {
        addressee,
        source_position,
        runtime_identity: SpeechRuntimeIdentity {
            authority: crate::gpu_live_runtime::LiveRuntimeSaveAuthorityView {
                save_id: save_id.into(),
                deterministic_seed: 20_261_013,
                sensor_profile: SensorProfile::PrivilegedAffordanceV1,
                organism_ids: vec![OrganismId(1), OrganismId(2), OrganismId(3)],
            },
            started_at_tick: Tick::new(0),
        },
    }
}

fn req(text: &str, addressee: Option<OrganismId>) -> SpeechTranslationRequest {
    SpeechTranslationRequest::try_new(
        UtteranceId::new(1).unwrap(),
        addressee,
        SpeechTranslationInput::PlayerText { text: text.into() },
        alife_core::basic_vocabulary_bindings(),
    )
    .unwrap()
}

fn wait_completion(worker: &mut ProductionSpeechTranslationWorker) -> SpeechTranslationJobCompletion {
    let deadline = Instant::now() + WAIT_LIMIT;
    loop {
        if let Some(c) = worker.poll() {
            return c;
        }
        assert!(Instant::now() < deadline, "synthetic worker did not finish");
        thread::sleep(Duration::from_millis(1));
    }
}

fn key(key_code: KeyCode, text: Option<&str>) -> KeyboardInput {
    KeyboardInput {
        key_code,
        logical_key: if key_code == KeyCode::Enter {
            Key::Enter
        } else {
            Key::Character(text.unwrap_or_default().into())
        },
        state: ButtonState::Pressed,
        text: text.map(Into::into),
        repeat: false,
        window: Entity::PLACEHOLDER,
    }
}

fn submitted_text(text: &str) -> String {
    let (mut messages, mut cursor, mut input) = (Messages::default(), MessageCursor::default(), String::new());
    messages.write_batch([
        key(KeyCode::KeyC, Some("preopening shortcut")),
        key(KeyCode::Enter, Some("\r")),
        key(KeyCode::KeyC, Some(text)),
    ]);
    assert!(!append_player_speech_key_text(&mut input, cursor.read(&messages), true));
    messages.update();
    messages.write(key(KeyCode::Enter, Some("\r")));
    assert!(append_player_speech_key_text(&mut input, cursor.read(&messages), false));
    assert_eq!(input, text);
    assert!(cursor.is_empty(&messages));
    input
}

fn heard(world: &HeadlessWorld, organism: OrganismId) -> Vec<alife_core::HeardToken> {
    world
        .sensory_report(organism, world.tick())
        .unwrap()
        .core_snapshot
        .language_context
        .heard_tokens
        .into_iter()
        .flatten()
        .collect()
}

fn assert_spatial_hearing(text: &str, addressed: Option<OrganismId>) {
    let mut world = HeadlessScenarioBuilder::new(20_261_013)
        .agent("near", OrganismId(1), Vec3f::new(1.5, 0.5, 0.0))
        .agent("bystander", OrganismId(2), Vec3f::new(2.5, 0.5, 0.0))
        .agent("far", OrganismId(3), Vec3f::new(20.5, 0.5, 0.0))
        .build()
        .unwrap();
    let sel = Fvr03ProductionVoxelSelectionResource {
        hovered: None,
        selected: Some(StableVoxelObjectRef {
            kind: StableVoxelRefKind::Tile,
            stable_id: None,
            chunk: VoxelChunkCoord::new(0, 0),
            tile: Some(VoxelTileCoord::new(0, 0)),
        }),
    };
    let source = player_speech_position(&sel, &world).unwrap();
    assert_eq!(source, Vec3f::new(0.5, 0.5, 0.0));
    let input = submitted_text(text);
    let addressee = named_addressee(&input, &world).unwrap();
    assert_eq!(addressee, addressed);
    let request = req(&input, addressee);
    let mut worker = ProductionSpeechTranslationWorker::default();
    let (mut gate, observed) = install_synthetic(&mut worker, false);
    assert!(worker.start(&request, synthetic_context("synthetic-hearing", addressee, source)).unwrap());
    assert_eq!(observed.recv_timeout(WAIT_LIMIT).unwrap(), request);
    assert!(
        worker.poll().is_none() && world.audible_utterances().is_empty() && heard(&world, OrganismId(1)).is_empty()
    );
    gate.release();
    let completion = wait_completion(&mut worker);
    let (receipt, warning) = completion.result.unwrap();
    assert_eq!(receipt.literal_text, translate_speech_unaided(&request).unwrap().literal_text);
    assert!(!receipt.assisted && receipt.model_identity == "alife-bounded-unaided-v1" && warning.is_none());
    receipt.validate_contract().unwrap();
    let SpeechTranslationJobContext::Player { addressee, source_position, .. } = completion.context else {
        panic!("context changed")
    };
    let audible = world.emit_player_tokens(addressee, source_position, receipt.literal_tokens.clone()).unwrap();
    let expected: Vec<u32> = receipt.literal_tokens.iter().map(|t| u32::from(t.raw())).collect();
    for org in [OrganismId(1), OrganismId(2), OrganismId(3)] {
        let hearing = heard(&world, org);
        if org != OrganismId(3) && addressee.is_none_or(|t| t == org) {
            assert_eq!(hearing.iter().map(|t| t.token_id).collect::<Vec<_>>(), expected);
            assert!(hearing.iter().all(|t| {
                t.utterance_id == audible.utterance_id
                    && t.source_kind == UtteranceSourceKind::Player
                    && t.speaker_id.is_none()
                    && t.addressee == addressee
                    && t.source_position == source
                    && t.teacher_channel.is_none()
            }));
        } else {
            assert!(hearing.is_empty());
        }
    }
    assert!(worker.active_key().is_none() && worker.poll().is_none());
}

#[test]
fn submitted_text_crosses_worker_for_broadcast_and_named_spatial_hearing() {
    assert_spatial_hearing("hello food", None);
    assert_spatial_hearing("near, hello food", Some(OrganismId(1)));
    assert_spatial_hearing("far, hello food", Some(OrganismId(3)));
}

#[test]
fn worker_panic_is_reported_as_failure_without_losing_its_context() {
    let mut worker = ProductionSpeechTranslationWorker::default();
    let context = synthetic_context("synthetic-panic", None, Vec3f::ZERO);
    let (mut gate, observed) = install_synthetic(&mut worker, true);
    assert!(worker.start(&req("hello", None), context.clone()).unwrap());
    observed.recv_timeout(WAIT_LIMIT).unwrap();
    gate.release();
    let completion = wait_completion(&mut worker);
    assert_eq!(completion.context.runtime_identity(), context.runtime_identity());
    assert_eq!(completion.result.unwrap_err(), "local SLM translation worker panicked");
    assert!(worker.active_key().is_none() && worker.poll().is_none());
}
