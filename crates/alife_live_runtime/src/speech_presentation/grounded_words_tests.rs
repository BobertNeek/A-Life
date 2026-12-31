//! Real parser, spatial hearing, world action and seal tests for grounded words.
use super::*;
use alife_core::{
    BiochemistryState, BrainCapacityClass, BrainClassSpec, BrainGenome, BrainScaleTier, Confidence, CreatureGenome,
    DecisionSnapshot, DevelopmentStage, DevelopmentState, ExperiencePatch, ExperiencePatchBuilder,
    ExperienceSequenceId, FoundationGeneticIdentity, HomeostaticSnapshot, LanguageGroundingLedger, LobeKind,
    NeuralActionSelection, NormalizedScalar, PerceptionContextBlock, PhenotypeHash, PostActionOutcome,
    PreActionSnapshot, SensorProfile, SpeechMotorPayload, SpeechTranslationInput, SpeechTranslationRequest,
    UtteranceGroundingReceiptV2, Vec3f,
};
use alife_semantic::{BoundedSpeechTranslator, TranslationAssistance};
use alife_world::{
    AssetManifest, HeadlessActionIds, HeadlessScenarioBuilder, PortableSaveFile, RuntimeConfig, WorldOrganismRecord,
};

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
    let req = SpeechTranslationRequest::try_new(
        UtteranceId::new(1).unwrap(),
        addressee,
        SpeechTranslationInput::PlayerText { text },
        bindings.to_vec(),
    )
    .unwrap();
    BoundedSpeechTranslator::new("test", TranslationAssistance::Disabled)
        .unwrap()
        .translate_natural_english(&req)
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
    let cand = frame
        .candidates()
        .iter()
        .find(|c| c.action_id == HeadlessActionIds::EAT && c.target.entity == Some(target))
        .unwrap();
    let (seq, hash, conf) =
        (ExperienceSequenceId(tick.raw() + 1), PhenotypeHash([1, 2, 3, 4]), Confidence::new(0.9).unwrap());
    let decision = DecisionSnapshot::from_neural_selection(
        seq,
        hash,
        1,
        0,
        &frame,
        NeuralActionSelection {
            candidate_index: cand.candidate_index,
            logit: 0.9,
            confidence: conf,
            active_tiles: 8,
            active_synapses: 64,
        },
        cand.to_command(LUNA, conf).unwrap(),
    )
    .unwrap();
    let class = BrainClassSpec::for_tier(BrainScaleTier::Nano512);
    let genome = BrainGenome::scaffold(71_061, class.id);
    let dev = DevelopmentState::new(genome.id, tick, NormalizedScalar::new(1.0).unwrap()).with_enabled_lobes([
        LobeKind::PerceptualIntegration,
        LobeKind::TemporalPredictive,
        LobeKind::ActionPlanning,
    ]);
    let pre = PreActionSnapshot::from_neural_frame(seq, class.id, hash, genome.id, genome.schema_version, dev, frame)
        .unwrap();
    if move_food_before_bite {
        world.editor_move_object(target, Vec3f::new(12.0, 0.0, 0.0)).unwrap();
    }
    let act = world.apply_command(&decision.selected_action).unwrap();
    let obs = act.observation;
    let ok = act.execution.succeeded && obs.success;
    assert_eq!(ok, !move_food_before_bite);
    let out = PostActionOutcome::new(
        LUNA,
        seq,
        Tick::new(tick.raw() + 1),
        ok,
        act.execution.physical,
        obs.homeostatic_delta,
        obs.reward_valence,
        obs.frustration_delta,
        obs.pain_delta,
        obs.energy_delta,
        obs.prediction_error,
    )
    .unwrap();
    ExperiencePatchBuilder::new(seq)
        .record_pre_action(pre)
        .unwrap()
        .record_decision(decision)
        .unwrap()
        .record_outcome(out)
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
    assert!(world
        .sensory_report(PIP, world.tick())
        .unwrap()
        .core_snapshot
        .language_context
        .heard_tokens
        .iter()
        .all(Option::is_none));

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
    let key = |t: &alife_core::HeardToken| (t.utterance_id, t.sequence_position, t.token_id);
    assert!(terrain_heard.iter().flatten().map(key).eq(heard.iter().flatten().map(key)));
    let word = heard[1].unwrap();
    assert_eq!(
        (word.token_id, word.utterance_id, word.source_kind, word.addressee),
        (u32::from(alias.raw()), spoken.utterance_id, UtteranceSourceKind::Player, Some(LUNA))
    );
    assert!(word.teacher_channel.is_none() && word.speaker_id.is_none());

    let mut stats = alife_core::PassiveLifeStatistics::new(LUNA, Tick::ZERO).unwrap();
    stats.observe_sealed_patch(&patch).unwrap();
    assert_eq!((stats.heard_token_exposures(), stats.narration_utterances()), (2, 0));
    let target = patch.outcome().physical.target_entity.unwrap();
    assert!(UtteranceGroundingReceiptV2::try_from_sealed(&patch, spoken.utterance_id, 1, target).is_err());

    let mut learned = LanguageGroundingLedger::default();
    learned.observe_sealed(&patch).unwrap();
    assert_eq!(learned.entries().len(), 1);
    assert_eq!(learned.entries()[0].token, alias);
    let ev = &learned.utterance_receipts_v2()[0];
    assert_eq!((ev.schema_version, ev.organism_id, ev.target_entity), (3, LUNA, target));
    let mut fresh = LanguageGroundingLedger::default();
    assert!(fresh.observe_grounding_v2(ev.clone()).is_err());
    let frame = patch.pre_action().perception();
    let slot = frame.grounded_object_slots().iter().find(|s| s.tracked_object_id == ev.tracked_target).unwrap();
    let mut words = frame.sensory().language_context;
    let later = Tick::new(ev.outcome_tick.raw() + 1);
    assert_eq!(learned.alias_material_match(&words, slot, later), 0.0);
    for h in words.heard_tokens.iter_mut().flatten() {
        h.utterance_id = UtteranceId::new(99).unwrap();
    }
    assert_eq!(learned.alias_material_match(&words, slot, ev.outcome_tick), 0.0);
    assert!(learned.alias_material_match(&words, slot, later) > 0.0);
    assert_eq!(fresh.alias_material_match(&words, slot, later), 0.0);
    assert!(learned.observe_sealed(&patch).is_err());
}

#[test]
fn a_name_alone_ambiguous_speech_or_an_unrelated_meal_teaches_no_label() {
    for (text, pos, stale, miss) in [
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
        world.emit_player_tokens(receipt.addressee, pos, receipt.literal_tokens).unwrap();
        if stale {
            world.advance_tick();
            world.advance_tick();
        }
        let mut ledger = LanguageGroundingLedger::default();
        ledger.observe_sealed(&meal(&mut world, miss)).unwrap();
        assert!(ledger.entries().is_empty() && ledger.utterance_receipts_v2().is_empty(), "{text} at {pos:?}");
    }
}

#[test]
fn personal_words_survive_serialization_roundtrip_without_spreading_to_other_speakers() {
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

    let save = PortableSaveFile::from_json_str(&save.to_json_string_pretty().unwrap()).unwrap();
    let settings = crate::PlaySettings::from_json_str(&settings.to_json_string_pretty().unwrap()).unwrap();
    let learned: LanguageGroundingLedger = serde_json::from_str(&serde_json::to_string(&ledger).unwrap()).unwrap();
    learned.validate_contract().unwrap();
    let bindings = trusted_bindings_for_save(&save.save_id, &settings.speech_word_bindings_by_save);
    let mut world = save.restore_headless_world().unwrap();
    let replay = translate(PHRASE, &world, &bindings);
    let alias = learned.entries()[0].token;
    assert!(replay.novel_tokens.is_empty() && replay.literal_tokens[1] == alias);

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
    let bio = BiochemistryState::new(&phenotype, world.tick()).unwrap();
    world
        .register_organism_record(
            WorldOrganismRecord::new(LUNA, world.entity_id("Luna").unwrap(), parent, phenotype, bio, Tick::ZERO)
                .unwrap(),
        )
        .unwrap();
    let baby = OrganismId(3);
    let entity = world.spawn_social_agent("Kit", baby, Vec3f::new(0.5, 0.0, 1.0), 0.6).unwrap();
    let baby_pheno = child.express().unwrap();
    world
        .register_organism_record(WorldOrganismRecord::newborn(baby, entity, child, baby_pheno, world.tick()).unwrap())
        .unwrap();

    let fresh = LanguageGroundingLedger::default();
    let translator = BoundedSpeechTranslator::new("test", TranslationAssistance::Disabled).unwrap();
    let phonetic = LanguageCodebookV1::canonical().pronounceable_symbol(alias);
    let mut bubbles = CreatureSpeechPresentationBuffer::default();
    bubbles.reset_for_reload(&world.audible_utterances());
    for (id, speaker, ledger, expected) in
        [(10, LUNA, &learned, "glimmer"), (11, PIP, &fresh, phonetic.as_str()), (12, baby, &fresh, phonetic.as_str())]
    {
        let payload =
            SpeechMotorPayload::try_new(SpeechActKind::Declare, vec![alias], Confidence::new(0.9).unwrap()).unwrap();
        let u = world.emit_creature_utterance(UtteranceId::new(id).unwrap(), speaker, None, payload).unwrap();
        assert_eq!(
            bubbles.ingest_world_utterances(
                &world.audible_utterances(),
                1.0,
                NarrationDisplayFrequency::Normal,
                None,
                |_| true
            ),
            std::slice::from_ref(&u)
        );
        let req = creature_speech_request(&u, &bindings, Some(ledger)).unwrap();
        let r = translator.translate(&req).unwrap();
        validate_creature_receipt(&r, u.utterance_id, &u.tokens, &req.known_bindings).unwrap();
        assert!(r.literal_tokens == u.tokens && r.uncertain == (speaker != LUNA));
        assert!(bubbles.attach_receipt(
            speaker,
            u.utterance_id,
            u.emitted_tick,
            u.tokens.clone(),
            r.clone(),
            1.0,
            true,
            false
        ));
        assert_eq!(bubbles.active_bubbles().iter().find(|b| b.speaker_id == speaker).unwrap().spoken_text(), expected);
        assert_eq!(
            bubbles.active_subtitle_receipt(false, NarrationDisplayFrequency::Normal),
            Some((Some(speaker), &r))
        );
        if speaker != LUNA {
            assert!(creature_speech_request(&u, &bindings, Some(&learned)).unwrap().known_bindings.is_empty());
        }
    }
}
