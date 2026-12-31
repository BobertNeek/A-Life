use alife_core::{
    BrainScaleTier, Confidence, HeardToken, LanguageTokenId, OrganismId, PlayerUtterance, SpeechActKind,
    SpeechMotorPayload, UtteranceId, UtteranceSourceKind, Vec3f,
};
use alife_world::{HeadlessScenarioBuilder, HeadlessWorld, HeadlessWorldCommand};

use crate::fx;

fn token(raw: u16) -> LanguageTokenId {
    LanguageTokenId::new(raw).unwrap()
}

fn heard(world: &HeadlessWorld, id: OrganismId) -> Vec<HeardToken> {
    world
        .sensory_report(id, world.tick())
        .unwrap()
        .core_snapshot
        .language_context
        .heard_tokens
        .into_iter()
        .flatten()
        .collect()
}

#[test]
fn named_player_speech_reaches_only_the_named_creature() {
    let (addressed, bystander) = (OrganismId(1), OrganismId(2));
    let mut world = HeadlessScenarioBuilder::new(71_001)
        .agent("addressed", addressed, Vec3f::ZERO)
        .agent("bystander", bystander, Vec3f::new(2.0, 0.0, 0.0))
        .build()
        .unwrap();
    let uid = UtteranceId::new(1).unwrap();
    world
        .emit_player_utterance(
            PlayerUtterance::try_new(uid, Some(addressed), Vec3f::new(1.0, 0.0, 0.0), vec![token(1), token(25)])
                .unwrap(),
        )
        .unwrap();
    let tokens = heard(&world, addressed);
    assert_eq!(tokens.iter().map(|h| h.token_id).collect::<Vec<_>>(), vec![1, 25]);
    assert!(tokens.iter().all(|h| h.utterance_id == uid
        && h.source_kind == UtteranceSourceKind::Player
        && h.addressee == Some(addressed)));
    assert!(heard(&world, bystander).is_empty());
}

#[test]
fn broadcast_range_and_creature_raw_token_identity_are_preserved() {
    let (speaker, near, far) = (OrganismId(1), OrganismId(2), OrganismId(3));
    let mut world = HeadlessScenarioBuilder::new(71_002)
        .agent("speaker", speaker, Vec3f::ZERO)
        .agent("near", near, Vec3f::new(2.0, 0.0, 0.0))
        .agent("far", far, Vec3f::new(20.0, 0.0, 0.0))
        .build()
        .unwrap();
    let uid = UtteranceId::new(2).unwrap();
    let payload = SpeechMotorPayload::try_new(
        SpeechActKind::ExpressState,
        vec![token(89), token(105)],
        Confidence::new(0.9).unwrap(),
    )
    .unwrap();
    world.emit_creature_utterance(uid, speaker, None, payload).unwrap();
    let tokens = heard(&world, near);
    assert_eq!(tokens.iter().map(|h| h.token_id).collect::<Vec<_>>(), vec![89, 105]);
    assert!(tokens.iter().all(|h| h.speaker_id == Some(speaker)
        && h.source_kind == UtteranceSourceKind::Creature
        && h.utterance_id == uid));
    assert!(heard(&world, speaker).is_empty() && heard(&world, far).is_empty());
}

#[test]
fn active_spatial_speech_and_cooldown_roundtrip_with_the_world_save() {
    let (speaker, listener) = (OrganismId(1), OrganismId(2));
    let mut world = HeadlessScenarioBuilder::new(71_004)
        .agent("speaker", speaker, Vec3f::ZERO)
        .agent("listener", listener, Vec3f::new(1.0, 0.0, 0.0))
        .build()
        .unwrap();
    let command = HeadlessWorldCommand::vocalize(speaker).unwrap();
    let payload = SpeechMotorPayload::try_new(
        SpeechActKind::ExpressState,
        vec![token(91), token(7)],
        Confidence::new(0.9).unwrap(),
    )
    .unwrap();
    world.apply_neural_command(&command, Some(payload.clone()), false).unwrap();
    let mut restored = fx::roundtrip_world("speech-roundtrip", &world, BrainScaleTier::Nano512, vec![]);
    assert_eq!(heard(&restored, listener).iter().map(|h| h.token_id).collect::<Vec<_>>(), vec![91, 7]);
    assert!(!restored.apply_neural_command(&command, Some(payload), false).unwrap().execution.succeeded);
}
