//! Real parser, spatial hearing, world action and seal. Selection and later vocal
//! payloads are fixtures, so these tests make no claim about a GPU policy's choices.
use super::*;
use alife_core::{
    BrainClassSpec, BrainGenome, BrainScaleTier, Confidence, DecisionSnapshot, DevelopmentState, ExperiencePatch,
    ExperiencePatchBuilder, ExperienceSequenceId, HomeostaticSnapshot, LanguageGroundingLedger, LobeKind,
    NeuralActionSelection, NormalizedScalar, PerceptionContextBlock, PhenotypeHash, PostActionOutcome,
    PreActionSnapshot, SensorProfile, SpeechTranslationInput, SpeechTranslationRequest, UtteranceGroundingReceiptV2,
    Vec3f,
};
use alife_semantic::{BoundedSpeechTranslator, TranslationAssistance};
use alife_world::{AssetManifest, PortableSaveFile, RuntimeConfig};
use alife_world::{HeadlessActionIds, HeadlessScenarioBuilder};

const LUNA: OrganismId = OrganismId(1);
const PIP: OrganismId = OrganismId(2);
const FRUIT: Vec3f = Vec3f::new(0.75, 0.0, 0.0);
const PHRASE: &str = "Luna, please eat the glimmer!";

fn world() -> HeadlessWorld {
    HeadlessScenarioBuilder::new(71_061)
        .agent("Luna", LUNA, Vec3f::ZERO)
        .agent("Pip", PIP, Vec3f::new(0.0, 0.0, 2.0))
        .food("fruit", FRUIT, 0.8)
        .build()
        .unwrap()
}

fn translate(text: &str, world: &HeadlessWorld, bindings: &[SurfaceTokenBinding]) -> SpeechTranslationReceipt {
    let (addressee, text) = resolve_addressed_player_speech(text, world).unwrap();
    let request = SpeechTranslationRequest::try_new(
        UtteranceId::new(1).unwrap(),
        addressee,
        SpeechTranslationInput::PlayerText { text },
        bindings.to_vec(),
    )
    .unwrap();
    BoundedSpeechTranslator::new("test", TranslationAssistance::Disabled)
        .unwrap()
        .translate_natural_english(&request)
        .unwrap()
}

fn meal(world: &mut HeadlessWorld, move_food_before_bite: bool) -> ExperiencePatch {
    let tick = world.tick();
    let frame = world
        .perception_frame_draft(LUNA, tick, SensorProfile::GroundedObjectSlotsV1, HomeostaticSnapshot::baseline(tick))
        .unwrap()
        .finalize(PerceptionContextBlock::empty())
        .unwrap();
    let target = world.entity_id("fruit").unwrap();
    let candidate = frame
        .candidates()
        .iter()
        .find(|c| c.action_id == HeadlessActionIds::EAT && c.target.entity == Some(target))
        .unwrap();
    let sequence = ExperienceSequenceId(tick.raw() + 1);
    let hash = PhenotypeHash([1, 2, 3, 4]);
    let confidence = Confidence::new(0.9).unwrap();
    let decision = DecisionSnapshot::from_neural_selection(
        sequence,
        hash,
        1,
        0,
        &frame,
        NeuralActionSelection {
            candidate_index: candidate.candidate_index,
            logit: 0.9,
            confidence,
            active_tiles: 8,
            active_synapses: 64,
        },
        candidate.to_command(LUNA, confidence).unwrap(),
    )
    .unwrap();
    let class = BrainClassSpec::for_tier(BrainScaleTier::Nano512);
    let genome = BrainGenome::scaffold(71_061, class.id);
    let development = DevelopmentState::new(genome.id, tick, NormalizedScalar::new(1.0).unwrap()).with_enabled_lobes([
        LobeKind::PerceptualIntegration,
        LobeKind::TemporalPredictive,
        LobeKind::ActionPlanning,
    ]);
    let pre = PreActionSnapshot::from_neural_frame(
        sequence,
        class.id,
        hash,
        genome.id,
        genome.schema_version,
        development,
        frame,
    )
    .unwrap();
    if move_food_before_bite {
        world.editor_move_object(target, Vec3f::new(12.0, 0.0, 0.0)).unwrap();
    }
    let action = world.apply_command(&decision.selected_action).unwrap();
    let observation = action.observation;
    let success = action.execution.succeeded && observation.success;
    assert_eq!(success, !move_food_before_bite);
    let outcome = PostActionOutcome::new(
        LUNA,
        sequence,
        Tick::new(tick.raw() + 1),
        success,
        action.execution.physical,
        observation.homeostatic_delta,
        observation.reward_valence,
        observation.frustration_delta,
        observation.pain_delta,
        observation.energy_delta,
        observation.prediction_error,
    )
    .unwrap();
    ExperiencePatchBuilder::new(sequence)
        .record_pre_action(pre)
        .unwrap()
        .record_decision(decision)
        .unwrap()
        .record_outcome(outcome)
        .unwrap()
        .seal()
        .unwrap()
}

#[test]
fn player_phrase_reaches_only_its_listener_and_needs_an_independent_matching_contact() {
    let mut world = world();
    let receipt = translate(PHRASE, &world, &canonical_vocabulary_bindings());
    assert_eq!(receipt.addressee, Some(LUNA));
    let alias = receipt.novel_tokens[0].token;
    assert_eq!(receipt.literal_tokens, [LanguageTokenId::new(8).unwrap(), alias]);
    let spoken = world.emit_player_tokens(receipt.addressee, FRUIT, receipt.literal_tokens).unwrap();
    let other = world.sensory_report(PIP, world.tick()).unwrap().core_snapshot;
    assert!(other.language_context.heard_tokens.iter().all(Option::is_none));
    // Exercise the indexed terrain draft used in ordinary GPU preparation,
    // without consuming delivery before the independent object-slot seal.
    let index = world.build_perception_batch_index().unwrap();
    let terrain_slots = |id| {
        world
            .perception_frame_draft_readonly(
                id,
                world.tick(),
                SensorProfile::GroundedTerrainVisionV1,
                HomeostaticSnapshot::baseline(world.tick()),
                &index,
                None,
            )
            .unwrap()
            .draft
            .sensory()
            .language_context
            .heard_tokens
    };
    assert!(terrain_slots(PIP).iter().all(Option::is_none));
    let terrain_heard = terrain_slots(LUNA);
    let patch = meal(&mut world, false);
    let heard = &patch.pre_action().perception().sensory().language_context.heard_tokens;
    let slot = |t: &alife_core::HeardToken| (t.utterance_id, t.sequence_position, t.token_id);
    assert!(terrain_heard.iter().flatten().map(slot).eq(heard.iter().flatten().map(slot)));
    let word = heard[1].unwrap();
    assert_eq!(word.token_id, u32::from(alias.raw()));
    assert_eq!(word.utterance_id, spoken.utterance_id);
    assert_eq!(word.source_kind, UtteranceSourceKind::Player);
    assert_eq!(word.addressee, Some(LUNA));
    assert!(word.teacher_channel.is_none() && word.speaker_id.is_none());
    // Hearing counts each occupied slot in the sealed pre-action frame.
    // A two-word player cue is two exposures and no creature utterance.
    let mut stats = alife_core::PassiveLifeStatistics::new(LUNA, Tick::ZERO).unwrap();
    stats.observe_sealed_patch(&patch).unwrap();
    assert_eq!(stats.heard_token_exposures(), 2);
    assert_eq!(stats.narration_utterances(), 0);
    let target = patch.outcome().physical.target_entity.unwrap();
    // Era 1 teacher/peer evidence must still reject host-authored speech.
    assert!(UtteranceGroundingReceiptV2::try_from_sealed(&patch, spoken.utterance_id, 1, target).is_err());
    let mut learned = LanguageGroundingLedger::default();
    learned.observe_sealed(&patch).unwrap();
    assert_eq!(learned.entries().len(), 1);
    assert_eq!(learned.entries()[0].token, alias);
    let evidence = &learned.utterance_receipts_v2()[0];
    assert_eq!(evidence.schema_version, 3);
    assert_eq!(evidence.organism_id, LUNA);
    assert_eq!(evidence.target_entity, target);
    let mut fresh = LanguageGroundingLedger::default();
    assert!(fresh.observe_grounding_v2(evidence.clone()).is_err());
    let frame = patch.pre_action().perception();
    let slot = frame.grounded_object_slots().iter().find(|s| s.tracked_object_id == evidence.tracked_target).unwrap();
    let mut words = frame.sensory().language_context;
    let later = Tick::new(evidence.outcome_tick.raw() + 1);
    assert_eq!(learned.alias_material_match(&words, slot, later), 0.0);
    for heard in words.heard_tokens.iter_mut().flatten() {
        heard.utterance_id = UtteranceId::new(99).unwrap();
    }
    assert_eq!(learned.alias_material_match(&words, slot, evidence.outcome_tick), 0.0);
    assert!(learned.alias_material_match(&words, slot, later) > 0.0);
    assert_eq!(fresh.alias_material_match(&words, slot, later), 0.0);
    assert!(learned.observe_sealed(&patch).is_err());
}

#[test]
fn a_name_alone_ambiguous_speech_or_an_unrelated_meal_teaches_no_label() {
    for (text, position, stale, miss) in [
        ("Luna!", FRUIT, false, false),
        ("Luna, eat glimmer saffy", FRUIT, false, false),
        ("Luna, don't eat glimmer", FRUIT, false, false),
        ("Pip, eat glimmer", FRUIT, false, false),
        ("eat glimmer", FRUIT, false, false),
        (PHRASE, Vec3f::ZERO, false, false),
        (PHRASE, Vec3f::new(12.0, 0.0, 0.0), false, false),
        (PHRASE, FRUIT, true, false),
        (PHRASE, FRUIT, false, true),
    ] {
        let mut world = world();
        let receipt = translate(text, &world, &canonical_vocabulary_bindings());
        world.emit_player_tokens(receipt.addressee, position, receipt.literal_tokens).unwrap();
        if stale {
            world.advance_tick();
            world.advance_tick();
        }
        let mut ledger = LanguageGroundingLedger::default();
        ledger.observe_sealed(&meal(&mut world, miss)).unwrap();
        assert!(ledger.entries().is_empty() && ledger.utterance_receipts_v2().is_empty(), "{text} at {position:?}");
    }
}

#[test]
fn personal_words_survive_a_fresh_process_without_spreading_to_other_speakers() {
    use std::process::{Command, Stdio};
    const REOPEN: &str = "ALIFE_SPEECH_TEST_READ_STDIN";
    if std::env::var_os(REOPEN).is_some() {
        let (world_json, settings_json, ledger): (String, String, LanguageGroundingLedger) =
            serde_json::from_reader(std::io::stdin().lock()).unwrap();
        let save = PortableSaveFile::from_json_str(&world_json).unwrap();
        let settings = crate::Fvr05ProductionUxSettings::from_json_str(&settings_json).unwrap();
        let bindings = trusted_bindings_for_save(&save.save_id, &settings.speech_word_bindings_by_save);
        ledger.validate_contract().unwrap();
        let mut world = save.restore_headless_world().unwrap();
        let replay = translate(PHRASE, &world, &bindings);
        assert!(replay.novel_tokens.is_empty());
        let alias = ledger.entries()[0].token;
        assert_eq!(replay.literal_tokens[1], alias);
        verify_speakers(&mut world, &bindings, &ledger, alias);
        return;
    }

    let mut world = world();
    let mut bindings = canonical_vocabulary_bindings();
    let mut receipt = translate(PHRASE, &world, &bindings);
    emit_bound_player_speech(&mut bindings, &mut receipt, Some(LUNA), 0, |tokens| {
        Ok(world.emit_player_tokens(Some(LUNA), FRUIT, tokens)?)
    })
    .unwrap();
    let mut ledger = LanguageGroundingLedger::default();
    ledger.observe_sealed(&meal(&mut world, false)).unwrap();
    assert_eq!(ledger.entries().len(), 1);
    world.advance_tick();
    let save = PortableSaveFile::from_headless_world(
        "word-test",
        &world,
        RuntimeConfig::deterministic_default(71_061, BrainScaleTier::Nano512),
        AssetManifest::empty(),
        Vec::new(),
    )
    .unwrap();
    let mut settings = super::tests::legacy_settings();
    settings.speech_word_bindings_by_save.insert(save.save_id.clone(), extract_persisted_novel_bindings(&bindings));

    // The production world and settings codecs plus the resident's serialized
    // ledger field. No checkpoint GPU or user save directory is required here.
    let mut command = Command::new(std::env::current_exe().unwrap());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let mut child = command
        .env(REOPEN, "1")
        .args(["--exact", "speech_presentation::grounded_words_tests::personal_words_survive_a_fresh_process_without_spreading_to_other_speakers", "--test-threads=1", "--nocapture"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    serde_json::to_writer(
        child.stdin.take().unwrap(),
        &(save.to_json_string_pretty().unwrap(), settings.to_json_string_pretty().unwrap(), ledger),
    )
    .unwrap();
    let result = child.wait_with_output().unwrap();
    assert!(
        result.status.success() && String::from_utf8_lossy(&result.stdout).contains("1 passed"),
        "child output {result:?}"
    );
}

fn verify_speakers(
    world: &mut HeadlessWorld,
    bindings: &[SurfaceTokenBinding],
    learned: &LanguageGroundingLedger,
    alias: LanguageTokenId,
) {
    use alife_core::{
        BiochemistryState, BrainCapacityClass, CreatureGenome, DevelopmentStage, FoundationGeneticIdentity,
        SpeechMotorPayload,
    };
    use alife_world::WorldOrganismRecord;

    let foundation = FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap();
    let parent = CreatureGenome::early_mammal_founder(101, foundation).unwrap();
    let mate = CreatureGenome::early_mammal_founder(102, foundation).unwrap();
    let child = CreatureGenome::reproduce(&parent, &mate, 103).unwrap();
    let phenotype = parent.express().unwrap();
    let adult_age = phenotype
        .brain_genome
        .developmental_schedule
        .milestones
        .iter()
        .find(|m| m.stage == DevelopmentStage::Adult)
        .unwrap()
        .begins_at;
    while world.tick() < adult_age {
        world.advance_tick();
    }
    let biology = BiochemistryState::new(&phenotype, world.tick()).unwrap();
    let adult =
        WorldOrganismRecord::new(LUNA, world.entity_id("Luna").unwrap(), parent, phenotype, biology, Tick::ZERO)
            .unwrap();
    assert_eq!(adult.age_at(world.tick()).unwrap(), adult_age);
    world.register_organism_record(adult).unwrap();
    let baby = OrganismId(3);
    let entity = world.spawn_social_agent("Kit", baby, Vec3f::new(0.5, 0.0, 1.0), 0.6).unwrap();
    let phenotype = child.express().unwrap();
    let newborn = WorldOrganismRecord::newborn(baby, entity, child, phenotype, world.tick()).unwrap();
    assert_eq!(newborn.age_at(world.tick()).unwrap(), Tick::ZERO);
    world.register_organism_record(newborn).unwrap();
    let fresh = LanguageGroundingLedger::default();
    let translator = BoundedSpeechTranslator::new("test", TranslationAssistance::Disabled).unwrap();
    let phonetic = LanguageCodebookV1::canonical().pronounceable_symbol(alias);
    let mut bubbles = CreatureSpeechPresentationBuffer::default();
    bubbles.reset_for_reload(&world.audible_utterances());
    for (id, speaker, ledger, expected) in
        [(10, LUNA, learned, "glimmer"), (11, PIP, &fresh, phonetic.as_str()), (12, baby, &fresh, phonetic.as_str())]
    {
        let payload =
            SpeechMotorPayload::try_new(SpeechActKind::Declare, vec![alias], Confidence::new(0.9).unwrap()).unwrap();
        let u = world.emit_creature_utterance(UtteranceId::new(id).unwrap(), speaker, None, payload).unwrap();
        let accepted = bubbles.ingest_world_utterances(
            &world.audible_utterances(),
            1.0,
            NarrationDisplayFrequency::Normal,
            None,
            |_| true,
        );
        assert_eq!(accepted, std::slice::from_ref(&u));
        let request = creature_speech_request(&u, bindings, Some(ledger)).unwrap();
        let receipt = translator.translate(&request).unwrap();
        validate_creature_receipt(&receipt, u.utterance_id, &u.tokens, &request.known_bindings).unwrap();
        assert_eq!(receipt.literal_tokens, u.tokens);
        assert_eq!(receipt.uncertain, speaker != LUNA);
        assert!(bubbles.attach_receipt(
            speaker,
            u.utterance_id,
            u.emitted_tick,
            u.tokens.clone(),
            receipt.clone(),
            1.0,
            true,
            false
        ));
        let shown = bubbles.active_bubbles().iter().find(|b| b.speaker_id == speaker).unwrap();
        assert_eq!(shown.spoken_text(), expected);
        assert_eq!(
            bubbles.active_subtitle_receipt(false, NarrationDisplayFrequency::Normal),
            Some((Some(speaker), &receipt))
        );
        if speaker != LUNA {
            // A misrouted parent ledger must not re-label a different speaker, either.
            assert!(creature_speech_request(&u, bindings, Some(learned)).unwrap().known_bindings.is_empty());
        }
    }
}
