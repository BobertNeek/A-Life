use alife_core::{
    BrainScaleTier, Confidence, LanguageTokenId, OrganismId, PlayerUtterance, SpeechActKind, SpeechMotorPayload,
    UtteranceId, UtteranceSourceKind, Vec3f,
};
use alife_world::{AssetManifest, HeadlessScenarioBuilder, HeadlessWorldCommand, PortableSaveFile, RuntimeConfig};

fn token(raw: u16) -> LanguageTokenId {
    LanguageTokenId::new(raw).unwrap()
}

#[test]
fn named_player_speech_reaches_only_the_named_creature() {
    let addressed = OrganismId(1);
    let bystander = OrganismId(2);
    let mut world = HeadlessScenarioBuilder::new(71_001)
        .agent("addressed", addressed, Vec3f::ZERO)
        .agent("bystander", bystander, Vec3f::new(2.0, 0.0, 0.0))
        .build()
        .unwrap();
    world
        .emit_player_utterance(
            PlayerUtterance::try_new(
                UtteranceId::new(1).unwrap(),
                Some(addressed),
                Vec3f::new(1.0, 0.0, 0.0),
                vec![token(1), token(25)],
            )
            .unwrap(),
        )
        .unwrap();
    let addressed_tokens = world
        .sensory_report(addressed, world.tick())
        .unwrap()
        .core_snapshot
        .language_context
        .heard_tokens
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    assert_eq!(addressed_tokens.iter().map(|heard| heard.token_id).collect::<Vec<_>>(), vec![1, 25]);
    assert!(addressed_tokens.iter().all(|heard| {
        heard.utterance_id == UtteranceId::new(1).unwrap()
            && heard.source_kind == UtteranceSourceKind::Player
            && heard.addressee == Some(addressed)
    }));
    assert!(world
        .sensory_report(bystander, world.tick())
        .unwrap()
        .core_snapshot
        .language_context
        .heard_tokens
        .iter()
        .all(Option::is_none));
}

#[test]
fn broadcast_range_and_creature_raw_token_identity_are_preserved() {
    let speaker = OrganismId(1);
    let near = OrganismId(2);
    let far = OrganismId(3);
    let mut world = HeadlessScenarioBuilder::new(71_002)
        .agent("speaker", speaker, Vec3f::ZERO)
        .agent("near", near, Vec3f::new(2.0, 0.0, 0.0))
        .agent("far", far, Vec3f::new(20.0, 0.0, 0.0))
        .build()
        .unwrap();
    let payload = SpeechMotorPayload::try_new(
        SpeechActKind::ExpressState,
        vec![token(89), token(105)],
        Confidence::new(0.9).unwrap(),
    )
    .unwrap();
    world.emit_creature_utterance(UtteranceId::new(2).unwrap(), speaker, None, payload).unwrap();
    let near_tokens = world
        .sensory_report(near, world.tick())
        .unwrap()
        .core_snapshot
        .language_context
        .heard_tokens
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    assert_eq!(near_tokens.iter().map(|heard| heard.token_id).collect::<Vec<_>>(), vec![89, 105]);
    assert!(near_tokens.iter().all(|heard| {
        heard.speaker_id == Some(speaker)
            && heard.source_kind == UtteranceSourceKind::Creature
            && heard.utterance_id == UtteranceId::new(2).unwrap()
    }));
    assert!(world
        .sensory_report(speaker, world.tick())
        .unwrap()
        .core_snapshot
        .language_context
        .heard_tokens
        .iter()
        .all(Option::is_none));
    assert!(world
        .sensory_report(far, world.tick())
        .unwrap()
        .core_snapshot
        .language_context
        .heard_tokens
        .iter()
        .all(Option::is_none));
}

#[test]
fn neural_vocalize_requires_gpu_payload_and_enforces_prompted_and_spontaneous_cooldowns() {
    let speaker = OrganismId(1);
    let listener = OrganismId(2);
    let mut world = HeadlessScenarioBuilder::new(71_003)
        .agent("speaker", speaker, Vec3f::ZERO)
        .agent("listener", listener, Vec3f::new(1.0, 0.0, 0.0))
        .build()
        .unwrap();
    let command = HeadlessWorldCommand::vocalize(speaker).unwrap();
    let payload = SpeechMotorPayload::try_new(
        SpeechActKind::Declare,
        vec![token(3), token(33), token(106)],
        Confidence::new(0.8).unwrap(),
    )
    .unwrap();
    let first = world.apply_neural_command(&command, Some(payload.clone()), false).unwrap();
    assert!(first.execution.succeeded);
    assert!(first.observation.energy_delta.raw() < 0.0);
    assert_eq!(
        first.emitted_utterance.as_ref().unwrap().tokens.iter().map(|token| token.raw()).collect::<Vec<_>>(),
        vec![3, 33, 106]
    );
    let cooldown = world.apply_neural_command(&command, Some(payload.clone()), false).unwrap();
    assert!(!cooldown.execution.succeeded);
    assert!(cooldown.emitted_utterance.is_none());
    for _ in 0..8 {
        world.advance_tick();
    }
    let prompted = world.apply_neural_command(&command, Some(payload), true).unwrap();
    assert!(prompted.execution.succeeded);
    let absent = world.apply_neural_command(&command, None, true).unwrap();
    assert!(!absent.execution.succeeded);
    assert!(absent.emitted_utterance.is_none());
}

#[test]
fn active_spatial_speech_and_cooldown_roundtrip_with_the_world_save() {
    let speaker = OrganismId(1);
    let listener = OrganismId(2);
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
    let save = PortableSaveFile::from_headless_world(
        "speech-roundtrip",
        &world,
        RuntimeConfig::deterministic_default(71_004, BrainScaleTier::Nano512),
        AssetManifest::empty(),
        Vec::new(),
    )
    .unwrap();
    let decoded = PortableSaveFile::from_json_str(&save.to_json_string_pretty().unwrap()).unwrap();
    let mut restored = decoded.restore_headless_world().unwrap();
    let heard = restored
        .sensory_report(listener, restored.tick())
        .unwrap()
        .core_snapshot
        .language_context
        .heard_tokens
        .into_iter()
        .flatten()
        .map(|heard| heard.token_id)
        .collect::<Vec<_>>();
    assert_eq!(heard, vec![91, 7]);
    assert!(!restored.apply_neural_command(&command, Some(payload), false).unwrap().execution.succeeded);
}

#[test]
fn save_preserves_each_listeners_delivery_tick_until_the_sound_expires() {
    use alife_core::{HomeostaticSnapshot, SensorProfile, Tick};

    fn heard(world: &mut alife_world::HeadlessWorld, listener: OrganismId) -> Vec<u32> {
        let tick = world.tick();
        world
            .perception_frame_draft(
                listener,
                tick,
                SensorProfile::GroundedObjectSlotsV1,
                HomeostaticSnapshot::baseline(tick),
            )
            .unwrap()
            .sensory()
            .language_context
            .heard_tokens
            .iter()
            .flatten()
            .map(|word| word.token_id)
            .collect()
    }

    let a = OrganismId(1);
    let b = OrganismId(2);
    let mut world = HeadlessScenarioBuilder::new(71_005)
        .agent("first", a, Vec3f::ZERO)
        .agent("second", b, Vec3f::new(2.0, 0.0, 0.0))
        .build()
        .unwrap();
    let id = UtteranceId::new(1).unwrap();
    world
        .emit_player_utterance(
            PlayerUtterance::try_new(id, None, Vec3f::new(1.0, 0.0, 0.0), vec![token(1), token(25)]).unwrap(),
        )
        .unwrap();
    assert_eq!(heard(&mut world, a), [1, 25]);
    let save = |world: &alife_world::HeadlessWorld| {
        PortableSaveFile::from_headless_world(
            "heard",
            world,
            RuntimeConfig::deterministic_default(71_005, BrainScaleTier::Nano512),
            AssetManifest::empty(),
            Vec::new(),
        )
        .unwrap()
    };
    let saved = save(&world);
    assert_eq!(saved.world.delivered_utterance_ticks, [(a, id, Tick::ZERO)]);
    let mut restored = PortableSaveFile::from_json_str(&saved.to_json_string_pretty().unwrap())
        .unwrap()
        .restore_headless_world()
        .unwrap();
    // Repeating a draft for the same tick must be stable. The following
    // tick can still deliver this utterance to the second listener only.
    assert_eq!(heard(&mut restored, a), [1, 25]);
    for w in [&mut world, &mut restored] {
        w.advance_tick();
        assert!(heard(w, a).is_empty());
        assert_eq!(heard(w, b), [1, 25]);
        w.advance_tick();
        assert!(save(w).world.delivered_utterance_ticks.is_empty());
    }
    for invalid in [
        (a, id, Tick::ZERO),
        (b, UtteranceId::new(2).unwrap(), Tick::ZERO),
        (OrganismId(99), id, Tick::ZERO),
        (b, id, world.tick()),
    ] {
        let mut bad = saved.clone();
        bad.world.delivered_utterance_ticks.push(invalid);
        assert!(bad.validate_with_asset_root(".").is_err());
    }
}

#[test]
fn save_does_not_reopen_the_short_peer_reply_window() {
    let speaker = OrganismId(1);
    let mut world = HeadlessScenarioBuilder::new(71_006)
        .agent("speaker", speaker, Vec3f::ZERO)
        .agent("listener", OrganismId(2), Vec3f::new(2.0, 0.0, 0.0))
        .build()
        .unwrap();
    let command = HeadlessWorldCommand::vocalize(speaker).unwrap();
    let payload =
        SpeechMotorPayload::try_new(SpeechActKind::Respond, vec![token(7)], Confidence::new(1.0).unwrap()).unwrap();
    let reply = |w: &mut alife_world::HeadlessWorld| {
        w.apply_neural_command_with_peer_prompt(&command, Some(payload.clone()), false, true)
            .unwrap()
            .execution
            .succeeded
    };
    assert!(reply(&mut world));
    for _ in 0..16 {
        world.advance_tick();
    }
    assert!(reply(&mut world));
    let save = PortableSaveFile::from_headless_world(
        "peer-reply",
        &world,
        RuntimeConfig::deterministic_default(71_006, BrainScaleTier::Nano512),
        AssetManifest::empty(),
        Vec::new(),
    )
    .unwrap();
    let mut restored = PortableSaveFile::from_json_str(&save.to_json_string_pretty().unwrap())
        .unwrap()
        .restore_headless_world()
        .unwrap();
    for w in [&mut world, &mut restored] {
        for _ in 0..16 {
            w.advance_tick();
        }
        assert!(!reply(w));
        for _ in 0..16 {
            w.advance_tick();
        }
        assert!(reply(w));
    }
    let mut invalid = save;
    invalid.world.last_peer_reply_ticks.push((speaker, world.tick()));
    assert!(invalid.validate_with_asset_root(".").is_err());
}

#[test]
fn ancillary_vocal_silent_and_cooldown_preserve_joint_meal_real_failures_and_primary_semantics() {
    use alife_core::{
        factorized_motor_bundle_for_candidates, ActionCommand, ActionKind, ActionTarget, BiochemistryState,
        BodyEventDelta, BoundedMotorPayload, BrainCapacityClass, ChannelCommand, CreatureGenome, DurationTicks,
        ExperienceSequenceId, FoundationGeneticIdentity, HomeostaticSnapshot, Intensity, MotorChannel,
        MotorCommandBundle, PerceptionContextBlock, ScaffoldContractError, SensorProfile, Tick, WorldEntityId,
        VOCAL_CHANNEL_FLAG_ANCILLARY_V1, VOCAL_CHANNEL_PAYLOAD_MAGIC_V1,
    };
    use alife_world::{
        HeadlessActionIds, HeadlessMotorTransactionError, HeadlessWorld, WorldOrganismRecord,
        SPONTANEOUS_SPEECH_COOLDOWN_TICKS,
    };
    use std::collections::BTreeMap;

    let speaker = OrganismId(1);
    let listener = OrganismId(2);
    let mut world = HeadlessScenarioBuilder::new(71_010)
        .agent("speaker", speaker, Vec3f::ZERO)
        .agent("listener", listener, Vec3f::new(0.0, 0.0, 2.0))
        .food("meal-1", Vec3f::new(0.8, 0.0, 0.0), 0.6)
        .food("meal-2", Vec3f::new(0.8, 0.0, 0.0), 0.6)
        .food("meal-3", Vec3f::new(0.8, 0.0, 0.0), 0.6)
        .obstacle("wall", Vec3f::new(2.0, 0.0, 0.0), 0.4)
        .build()
        .unwrap();
    let speaker_entity = world.entity_id("speaker").unwrap();
    let meal_1 = world.entity_id("meal-1").unwrap();
    let meal_2 = world.entity_id("meal-2").unwrap();
    let meal_3 = world.entity_id("meal-3").unwrap();
    let wall = world.entity_id("wall").unwrap();
    let genome = CreatureGenome::early_mammal_founder(
        0x5011,
        FoundationGeneticIdentity::new(10, 1, 1, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    let bio = BiochemistryState::new(&phenotype, Tick::ZERO).unwrap();
    world
        .register_organism_record(
            WorldOrganismRecord::new(speaker, speaker_entity, genome, phenotype, bio, Tick::ZERO).unwrap(),
        )
        .unwrap();

    let hold_food = |w: &mut HeadlessWorld, food: WorldEntityId| {
        let grab = ActionCommand::structured(
            speaker,
            HeadlessActionIds::GRAB,
            ActionKind::Hold,
            ActionTarget::new(Some(food), None),
            Intensity::new(1.0).unwrap(),
            DurationTicks::new(1),
            Confidence::new(1.0).unwrap(),
            0,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(w.apply_command(&grab).unwrap().execution.succeeded);
    };
    let heard_tokens_for = |w: &HeadlessWorld| -> Vec<u32> {
        w.sensory_report(listener, w.tick())
            .unwrap()
            .core_snapshot
            .language_context
            .heard_tokens
            .into_iter()
            .flatten()
            .map(|h| h.token_id)
            .collect()
    };
    let payload =
        SpeechMotorPayload::try_new(SpeechActKind::Declare, vec![token(3), token(33)], Confidence::new(0.85).unwrap())
            .unwrap();
    let v1_four = [MotorChannel::Locomotion, MotorChannel::Manipulation, MotorChannel::Vocal, MotorChannel::Posture];

    // 1. Silent ancillary Vocal (0 emitted tokens -> None) alongside a successful meal:
    //    Vocal channel is omitted; meal succeeds with zero vocal effort and zero utterances.
    hold_food(&mut world, meal_1);
    let frame0 = world
        .perception_frame_draft(
            speaker,
            world.tick(),
            SensorProfile::GroundedObjectSlotsV1,
            HomeostaticSnapshot::baseline(world.tick()),
        )
        .unwrap()
        .finalize(PerceptionContextBlock::empty())
        .unwrap();
    let eat_idx = frame0
        .candidates()
        .iter()
        .position(|c| c.action_id == HeadlessActionIds::EAT && c.target.entity == Some(meal_1))
        .unwrap() as u16;
    let vocal_idx = frame0.candidates().iter().position(|c| c.kind == ActionKind::Vocalize).unwrap() as u16;
    let no_loco_idx =
        frame0.candidates().iter().position(|c| c.action_id == HeadlessActionIds::NO_LOCOMOTION).unwrap() as u16;
    let no_post_idx =
        frame0.candidates().iter().position(|c| c.action_id == HeadlessActionIds::NO_POSTURE).unwrap() as u16;
    let eat_cmd =
        frame0.candidates()[usize::from(eat_idx)].to_command(speaker, Confidence::new(0.95).unwrap()).unwrap();
    let silent_bundle = factorized_motor_bundle_for_candidates(
        speaker,
        ExperienceSequenceId(1),
        world.tick(),
        &frame0,
        [no_loco_idx + 1, 0, eat_idx + 1, vocal_idx + 1, no_post_idx + 1, 0],
        &v1_four,
        &eat_cmd,
        eat_idx,
        None,
        false,
    )
    .unwrap();
    assert!(silent_bundle.channels.iter().all(|c| c.channel != MotorChannel::Vocal));
    let silent_receipt = world.apply_registered_motor_bundle(&silent_bundle, speaker_entity).unwrap();
    assert!(silent_receipt.succeeded);
    assert!(world.entity(meal_1).unwrap().is_consumed());
    assert!(silent_receipt.body_event.nutrition > 0.0);
    assert!(heard_tokens_for(&world).is_empty());
    world.try_advance_tick_with_body_events(&Default::default()).unwrap();

    // 2. Active ancillary Vocal off cooldown alongside a successful meal:
    //    Emits real spatial speech heard by listener, charges honest vocal cost, succeeds jointly.
    hold_food(&mut world, meal_2);
    let frame1 = world
        .perception_frame_draft(
            speaker,
            world.tick(),
            SensorProfile::GroundedObjectSlotsV1,
            HomeostaticSnapshot::baseline(world.tick()),
        )
        .unwrap()
        .finalize(PerceptionContextBlock::empty())
        .unwrap();
    let eat2_idx = frame1
        .candidates()
        .iter()
        .position(|c| c.action_id == HeadlessActionIds::EAT && c.target.entity == Some(meal_2))
        .unwrap() as u16;
    let vocal1_idx = frame1.candidates().iter().position(|c| c.kind == ActionKind::Vocalize).unwrap() as u16;
    let no_loco1 =
        frame1.candidates().iter().position(|c| c.action_id == HeadlessActionIds::NO_LOCOMOTION).unwrap() as u16;
    let no_post1 =
        frame1.candidates().iter().position(|c| c.action_id == HeadlessActionIds::NO_POSTURE).unwrap() as u16;
    let eat2_cmd =
        frame1.candidates()[usize::from(eat2_idx)].to_command(speaker, Confidence::new(0.95).unwrap()).unwrap();
    let active_bundle = factorized_motor_bundle_for_candidates(
        speaker,
        ExperienceSequenceId(2),
        world.tick(),
        &frame1,
        [no_loco1 + 1, 0, eat2_idx + 1, vocal1_idx + 1, no_post1 + 1, 0],
        &v1_four,
        &eat2_cmd,
        eat2_idx,
        Some(&payload),
        false,
    )
    .unwrap();
    let active_receipt = world.apply_registered_motor_bundle(&active_bundle, speaker_entity).unwrap();
    assert!(active_receipt.succeeded);
    let last_utterance = world.tick().raw();
    assert!(world.entity(meal_2).unwrap().is_consumed());
    assert_eq!(heard_tokens_for(&world), vec![3, 33]);
    let vocal_outcome =
        active_receipt.joint.channel_outcomes.iter().find(|o| o.channel == MotorChannel::Vocal).unwrap();
    assert!(vocal_outcome.execution_evidence.unwrap().succeeded);
    assert!(vocal_outcome.execution_evidence.unwrap().body_inputs.energy < 0.0);
    world.try_advance_tick_with_body_events(&Default::default()).unwrap();

    // 3. Ancillary Vocal DURING spontaneous cooldown alongside a successful meal:
    //    Must NOT emit a new utterance, must NOT forge a phantom vocal success,
    //    must NOT add artificial -0.02 energy cost, and must NOT poison joint success!
    hold_food(&mut world, meal_3);
    let mut meal_only_control = world.clone();
    let frame2 = world
        .perception_frame_draft(
            speaker,
            world.tick(),
            SensorProfile::GroundedObjectSlotsV1,
            HomeostaticSnapshot::baseline(world.tick()),
        )
        .unwrap()
        .finalize(PerceptionContextBlock::empty())
        .unwrap();
    let eat3_idx = frame2
        .candidates()
        .iter()
        .position(|c| c.action_id == HeadlessActionIds::EAT && c.target.entity == Some(meal_3))
        .unwrap() as u16;
    let vocal2_idx = frame2.candidates().iter().position(|c| c.kind == ActionKind::Vocalize).unwrap() as u16;
    let no_loco2 =
        frame2.candidates().iter().position(|c| c.action_id == HeadlessActionIds::NO_LOCOMOTION).unwrap() as u16;
    let no_post2 =
        frame2.candidates().iter().position(|c| c.action_id == HeadlessActionIds::NO_POSTURE).unwrap() as u16;
    let eat3_cmd =
        frame2.candidates()[usize::from(eat3_idx)].to_command(speaker, Confidence::new(0.95).unwrap()).unwrap();
    let second_payload = SpeechMotorPayload::try_new(
        SpeechActKind::ExpressState,
        vec![token(91), token(7)],
        Confidence::new(0.9).unwrap(),
    )
    .unwrap();
    let cooldown_meal_bundle = factorized_motor_bundle_for_candidates(
        speaker,
        ExperienceSequenceId(3),
        world.tick(),
        &frame2,
        [no_loco2 + 1, 0, eat3_idx + 1, vocal2_idx + 1, no_post2 + 1, 0],
        &v1_four,
        &eat3_cmd,
        eat3_idx,
        Some(&second_payload),
        false,
    )
    .unwrap();
    let control_bundle = factorized_motor_bundle_for_candidates(
        speaker,
        ExperienceSequenceId(3),
        world.tick(),
        &frame2,
        [no_loco2 + 1, 0, eat3_idx + 1, 0, no_post2 + 1, 0],
        &v1_four,
        &eat3_cmd,
        eat3_idx,
        None,
        false,
    )
    .unwrap();
    let cooldown_receipt = world.apply_registered_motor_bundle(&cooldown_meal_bundle, speaker_entity).unwrap();
    let control_receipt = meal_only_control.apply_registered_motor_bundle(&control_bundle, speaker_entity).unwrap();
    assert!(cooldown_receipt.succeeded, "ancillary cooldown vocal must not fail a successful meal");
    assert!(world.entity(meal_3).unwrap().is_consumed());
    // Still only the previous utterance (from tick 1, lifetime 1 tick); second_payload [91, 7] was NOT emitted.
    assert!(!heard_tokens_for(&world).contains(&91));
    let vocal_cd = cooldown_receipt.joint.channel_outcomes.iter().find(|o| o.channel == MotorChannel::Vocal).unwrap();
    assert!(!vocal_cd.execution_evidence.unwrap().succeeded, "no phantom successful utterance during cooldown");
    assert_eq!(vocal_cd.execution_evidence.unwrap().body_inputs, BodyEventDelta::zero());
    assert_eq!(vocal_cd.physical.energy_cost.raw(), 0.0);
    assert_eq!(cooldown_receipt.body_event, control_receipt.body_event);
    assert_eq!(cooldown_receipt.biology_after, control_receipt.biology_after);

    // 4. Real unrelated motor failure (attempting to Eat a non-food wall) MUST still fail
    //    jointly even with ancillary cooldown vocal!
    let mut failed_world = world.clone();
    failed_world.try_advance_tick_with_body_events(&Default::default()).unwrap();
    let failed_frame = failed_world
        .perception_frame_draft(
            speaker,
            failed_world.tick(),
            SensorProfile::GroundedObjectSlotsV1,
            HomeostaticSnapshot::baseline(failed_world.tick()),
        )
        .unwrap()
        .finalize(PerceptionContextBlock::empty())
        .unwrap();
    let bad_eat_idx = failed_frame
        .candidates()
        .iter()
        .position(|c| c.action_id == HeadlessActionIds::EAT && c.target.entity == Some(wall))
        .unwrap() as u16;
    let vocal_b = failed_frame.candidates().iter().position(|c| c.kind == ActionKind::Vocalize).unwrap() as u16;
    let bad_eat_cmd =
        failed_frame.candidates()[usize::from(bad_eat_idx)].to_command(speaker, Confidence::new(1.0).unwrap()).unwrap();
    let failed_bundle = factorized_motor_bundle_for_candidates(
        speaker,
        ExperienceSequenceId(4),
        failed_world.tick(),
        &failed_frame,
        [0, 0, bad_eat_idx + 1, vocal_b + 1, 0, 0],
        &v1_four,
        &bad_eat_cmd,
        bad_eat_idx,
        Some(&second_payload),
        false,
    )
    .unwrap();
    let failed_receipt = failed_world.apply_registered_motor_bundle(&failed_bundle, speaker_entity).unwrap();
    assert!(!failed_receipt.succeeded, "real manipulation failure must still fail the joint transaction");

    // 5. Explicit PRIMARY Vocalize during cooldown OR with empty payload MUST still fail jointly,
    //    even inside a multi-head bundle alongside succeeding no-op channels!
    for primary_payload in [None, Some(&second_payload)] {
        let mut primary_world = world.clone();
        primary_world.try_advance_tick_with_body_events(&Default::default()).unwrap();
        let pf = primary_world
            .perception_frame_draft(
                speaker,
                primary_world.tick(),
                SensorProfile::GroundedObjectSlotsV1,
                HomeostaticSnapshot::baseline(primary_world.tick()),
            )
            .unwrap()
            .finalize(PerceptionContextBlock::empty())
            .unwrap();
        let v_idx = pf.candidates().iter().position(|c| c.kind == ActionKind::Vocalize).unwrap() as u16;
        let nl_idx =
            pf.candidates().iter().position(|c| c.action_id == HeadlessActionIds::NO_LOCOMOTION).unwrap() as u16;
        let v_cmd = pf.candidates()[usize::from(v_idx)].to_command(speaker, Confidence::new(1.0).unwrap()).unwrap();
        let primary_bundle = factorized_motor_bundle_for_candidates(
            speaker,
            ExperienceSequenceId(5),
            primary_world.tick(),
            &pf,
            [nl_idx + 1, 0, 0, v_idx + 1, 0, 0],
            &v1_four,
            &v_cmd,
            v_idx,
            primary_payload,
            false,
        )
        .unwrap();
        let primary_receipt = primary_world.apply_registered_motor_bundle(&primary_bundle, speaker_entity).unwrap();
        assert!(!primary_receipt.succeeded, "explicit primary Vocalize must reject when empty or on cooldown");
    }

    // 6. Prompted cooldown (8 ticks) vs spontaneous cooldown (32 ticks) on ancillary vocal:
    //    Advance from tick 1 (last utterance) to tick 9 (elapsed = 8: prompted allowed, spontaneous blocked).
    while world.tick().raw() < 9 {
        let bio_now = *world.organism_registry().get(speaker).unwrap().biochemistry();
        let events = if bio_now.tick == world.tick() {
            BTreeMap::from([(speaker.raw(), BodyEventDelta::zero())])
        } else {
            BTreeMap::new()
        };
        world.try_advance_tick_with_body_events(&events).unwrap();
    }
    let elapsed = world.tick().raw() - last_utterance;
    assert!((8..SPONTANEOUS_SPEECH_COOLDOWN_TICKS).contains(&elapsed));
    let pf9 = world
        .perception_frame_draft(
            speaker,
            world.tick(),
            SensorProfile::GroundedObjectSlotsV1,
            HomeostaticSnapshot::baseline(world.tick()),
        )
        .unwrap()
        .finalize(PerceptionContextBlock::empty())
        .unwrap();
    let nl9 = pf9.candidates().iter().position(|c| c.action_id == HeadlessActionIds::NO_LOCOMOTION).unwrap() as u16;
    let v9 = pf9.candidates().iter().position(|c| c.kind == ActionKind::Vocalize).unwrap() as u16;
    let nl9_cmd = pf9.candidates()[usize::from(nl9)].to_command(speaker, Confidence::new(1.0).unwrap()).unwrap();
    let mut spont_world = world.clone();
    let spont_bundle = factorized_motor_bundle_for_candidates(
        speaker,
        ExperienceSequenceId(6),
        spont_world.tick(),
        &pf9,
        [nl9 + 1, 0, 0, v9 + 1, 0, 0],
        &v1_four,
        &nl9_cmd,
        nl9,
        Some(&second_payload),
        false,
    )
    .unwrap();
    let spont_receipt = spont_world.apply_registered_motor_bundle(&spont_bundle, speaker_entity).unwrap();
    assert!(spont_receipt.succeeded);
    assert!(
        !spont_receipt
            .joint
            .channel_outcomes
            .iter()
            .find(|o| o.channel == MotorChannel::Vocal)
            .unwrap()
            .execution_evidence
            .unwrap()
            .succeeded
    );
    assert!(!heard_tokens_for(&spont_world).contains(&91));

    let prompted_bundle = factorized_motor_bundle_for_candidates(
        speaker,
        ExperienceSequenceId(6),
        world.tick(),
        &pf9,
        [nl9 + 1, 0, 0, v9 + 1, 0, 0],
        &v1_four,
        &nl9_cmd,
        nl9,
        Some(&second_payload),
        true,
    )
    .unwrap();
    let prompted_receipt = world.apply_registered_motor_bundle(&prompted_bundle, speaker_entity).unwrap();
    assert!(prompted_receipt.succeeded);
    assert!(
        prompted_receipt
            .joint
            .channel_outcomes
            .iter()
            .find(|o| o.channel == MotorChannel::Vocal)
            .unwrap()
            .execution_evidence
            .unwrap()
            .succeeded
    );
    assert_eq!(heard_tokens_for(&world), vec![91, 7]);

    // 7. Forged standalone vocal-only bundle claiming ancillary flag fails closed.
    let mut forged_world = spont_world.clone();
    forged_world.try_advance_tick_with_body_events(&BTreeMap::new()).unwrap();
    let forged_vocal = ChannelCommand::new(
        MotorChannel::Vocal,
        ActionKind::Vocalize.canonical_id(),
        None,
        Vec3f::ZERO,
        Intensity::new(1.0).unwrap(),
        DurationTicks::new(1),
        0.0,
        Confidence::new(0.9).unwrap(),
        0,
    )
    .unwrap()
    .with_payload(
        BoundedMotorPayload::new(vec![
            VOCAL_CHANNEL_PAYLOAD_MAGIC_V1,
            u32::from(SpeechActKind::Declare.raw()),
            VOCAL_CHANNEL_FLAG_ANCILLARY_V1,
            55_000,
            3,
        ])
        .unwrap(),
    )
    .unwrap();
    let forged_bundle =
        MotorCommandBundle::new(speaker, ExperienceSequenceId(7), forged_world.tick(), vec![forged_vocal]).unwrap();
    assert_eq!(
        forged_world.apply_registered_motor_bundle(&forged_bundle, speaker_entity),
        Err(HeadlessMotorTransactionError::Contract(ScaffoldContractError::InvalidDecisionEvidence))
    );
}
