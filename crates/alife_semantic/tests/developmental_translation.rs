use alife_core::{
    ExperienceSequenceId, LanguageTokenId, OrganismId, SpeechTranslationInput,
    SpeechTranslationRequest, SurfaceTokenBinding, Tick, UtteranceId,
};
use alife_semantic::{
    BoundedSpeechTranslator, DevelopmentalPriorController, LanguageEvaluationScores,
    TranslationAssistance,
};
#[cfg(feature = "local-llamacpp")]
use alife_semantic::{LlamaCppSpeechTranslationConfig, LlamaCppSpeechTranslator};

#[test]
fn developmental_prior_fades_after_three_passing_unaided_probes() {
    let mut controller = DevelopmentalPriorController::default();

    for exposure in 1..=192 {
        controller.record_relevant_exposure(false);
        if exposure % 64 == 0 {
            assert!(controller.probe_due());
            controller.record_unaided_probe(0.80).unwrap();
        }
    }

    assert_eq!(controller.unaided_exposures(), 192);
    assert_eq!(controller.consecutive_passing_probes(), 3);
    assert_eq!(controller.developmental_gain(), 0.0);

    let packet = controller
        .issue_packet(
            alife_core::SemanticPriorRequest::new(OrganismId(7), ExperienceSequenceId(11)).unwrap(),
            Tick(300),
            vec![4, 9],
            false,
        )
        .unwrap();
    assert_eq!(packet.plasticity_modulation, 0.0);
    assert_eq!(
        packet.expires_at_tick.raw() - packet.issued_at_tick.raw(),
        32
    );
}

#[test]
fn novelty_reactivation_is_bounded_and_obeys_cooldown() {
    let mut controller = DevelopmentalPriorController::default();
    for _ in 0..192 {
        controller.record_relevant_exposure(false);
    }
    for _ in 0..3 {
        controller.record_unaided_probe(0.80).unwrap();
    }

    let request =
        alife_core::SemanticPriorRequest::new(OrganismId(7), ExperienceSequenceId(11)).unwrap();
    let first = controller
        .issue_packet(request, Tick(2_000), vec![3], true)
        .unwrap();
    assert_eq!(first.plasticity_modulation, 0.05);
    assert_eq!(controller.active_reactivation_until(), Some(Tick(2_128)));

    let boundary = controller
        .issue_packet(request, Tick(2_128), vec![3], false)
        .unwrap();
    assert_eq!(boundary.plasticity_modulation, 0.0);

    let expired = controller
        .issue_packet(request, Tick(2_129), vec![3], false)
        .unwrap();
    assert_eq!(expired.plasticity_modulation, 0.0);
    let cooling_down = controller
        .issue_packet(request, Tick(2_500), vec![3], true)
        .unwrap();
    assert_eq!(cooling_down.plasticity_modulation, 0.0);
    let reactivated = controller
        .issue_packet(request, Tick(3_024), vec![3], true)
        .unwrap();
    assert_eq!(reactivated.plasticity_modulation, 0.05);
}

#[test]
fn player_translation_is_bounded_preserves_addressee_and_marks_unknowns() {
    let known = SurfaceTokenBinding::try_new("come", LanguageTokenId::new(1).unwrap()).unwrap();
    let request = SpeechTranslationRequest::try_new(
        UtteranceId::new(99).unwrap(),
        Some(OrganismId(42)),
        SpeechTranslationInput::PlayerText {
            text: "Come glimmer glimmer beyond extra words are deliberately supplied to exceed the bounded sixteen token hearing interface one two three four five six".to_string(),
        },
        vec![known],
    )
    .unwrap();
    let translator =
        BoundedSpeechTranslator::new("alife-bounded-unaided-v1", TranslationAssistance::Disabled)
            .unwrap();
    let receipt = translator.translate(&request).unwrap();

    assert_eq!(receipt.addressee, Some(OrganismId(42)));
    assert_eq!(receipt.literal_tokens.len(), 16);
    assert_eq!(receipt.literal_tokens[0], LanguageTokenId::new(1).unwrap());
    assert_eq!(receipt.literal_tokens[1], receipt.literal_tokens[2]);
    assert_eq!(
        receipt
            .novel_tokens
            .iter()
            .filter(|token| token.surface == "glimmer")
            .count(),
        1
    );
    assert!(receipt
        .novel_tokens
        .iter()
        .any(|token| token.surface == "glimmer"));
    assert!(!receipt.assisted);
    assert_eq!(receipt.model_identity, "alife-bounded-unaided-v1");
}

#[test]
fn creature_translation_renders_only_supplied_raw_tokens_and_exposes_uncertainty() {
    let request = SpeechTranslationRequest::try_new(
        UtteranceId::new(100).unwrap(),
        None,
        SpeechTranslationInput::CreatureTokens {
            tokens: vec![
                LanguageTokenId::new(8).unwrap(),
                LanguageTokenId::new(77).unwrap(),
            ],
        },
        vec![SurfaceTokenBinding::try_new("rest", LanguageTokenId::new(8).unwrap()).unwrap()],
    )
    .unwrap();
    let translator =
        BoundedSpeechTranslator::new("alife-bounded-unaided-v1", TranslationAssistance::Disabled)
            .unwrap();
    let receipt = translator.translate(&request).unwrap();

    assert_eq!(receipt.literal_tokens, request.raw_tokens());
    assert!(receipt.uncertain);
    assert!(receipt.rendered_text.starts_with("[uncertain] rest "));
    assert!(!receipt.rendered_text.contains("eat"));
}

#[test]
fn deterministic_translation_cannot_claim_slm_assistance() {
    assert!(BoundedSpeechTranslator::new(
        "not-a-real-model-call",
        TranslationAssistance::SlmAssisted,
    )
    .is_err());
}

#[cfg(feature = "local-llamacpp")]
#[test]
fn slm_assistance_requires_a_successful_local_model_response() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        thread,
    };

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request = [0_u8; 8192];
        let read = stream.read(&mut request).unwrap();
        let request = String::from_utf8_lossy(&request[..read]);
        assert!(request.starts_with("POST /v1/chat/completions HTTP/1.1"));
        let content = serde_json::json!({"normalized_words": ["come", "glimmer"]}).to_string();
        let body = serde_json::json!({
            "choices": [{"message": {"content": content}}]
        })
        .to_string();
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        )
        .unwrap();
    });

    let request = SpeechTranslationRequest::try_new(
        UtteranceId::new(101).unwrap(),
        Some(OrganismId(42)),
        SpeechTranslationInput::PlayerText {
            text: "come glimmer".to_string(),
        },
        vec![SurfaceTokenBinding::try_new("come", LanguageTokenId::new(1).unwrap()).unwrap()],
    )
    .unwrap();
    let translator = LlamaCppSpeechTranslator::new(LlamaCppSpeechTranslationConfig {
        host: "127.0.0.1".to_string(),
        port,
        model: "local-test-model".to_string(),
        timeout_ms: 2_000,
        num_predict: 64,
    })
    .unwrap();
    let receipt = translator.translate(&request).unwrap();
    server.join().unwrap();

    assert!(receipt.assisted);
    assert_eq!(receipt.model_identity, "local-test-model");
    assert_eq!(receipt.literal_tokens[0], LanguageTokenId::new(1).unwrap());
    assert!(receipt
        .novel_tokens
        .iter()
        .any(|token| token.surface == "glimmer"));
}

#[test]
fn unaided_and_assisted_language_scores_never_mix() {
    let mut scores = LanguageEvaluationScores::default();
    scores.record(false, true);
    scores.record(false, false);
    scores.record(true, true);

    assert_eq!(scores.unaided_trials, 2);
    assert_eq!(scores.unaided_successes, 1);
    assert_eq!(scores.assisted_trials, 1);
    assert_eq!(scores.assisted_successes, 1);
}

#[test]
fn creature_english_natural_player_text_normalizes_to_canonical_and_novel_tokens() {
    use alife_core::{creature_english_vocabulary_bindings, SpeechActKind, SpeechMotorPayload};
    use alife_semantic::{normalize_creature_english_words, render_creature_english_payload};

    let bindings = creature_english_vocabulary_bindings();
    assert_eq!(bindings.len(), 191);
    assert!(bindings
        .iter()
        .all(|b| !(129..=192).contains(&b.token.raw())));

    let norm = normalize_creature_english_words("Hey buddy, please grab those berries!");
    assert_eq!(norm, vec!["friend", "get", "berry"]);

    let neg = normalize_creature_english_words("Don't touch the hot fire!");
    assert_eq!(neg, vec!["no", "touch", "hot", "fire"]);

    let translator =
        BoundedSpeechTranslator::new("alife-creature-english-v2", TranslationAssistance::Disabled)
            .unwrap();
    let req = SpeechTranslationRequest::try_new(
        UtteranceId::new(201).unwrap(),
        Some(OrganismId(7)),
        SpeechTranslationInput::PlayerText {
            text: "Please pick up the glimmer berries!".to_string(),
        },
        bindings.clone(),
    )
    .unwrap();
    let receipt = translator.translate_natural_english(&req).unwrap();
    assert_eq!(receipt.literal_tokens[0], LanguageTokenId::new(9).unwrap()); // get
    assert_eq!(receipt.novel_tokens.len(), 1);
    assert_eq!(receipt.novel_tokens[0].surface, "glimmer");
    assert!((129..=192).contains(&receipt.novel_tokens[0].token.raw()));

    // Honest rendering: known words -> English, unknown/babble -> phonetic symbol, no hallucination
    let babble = SpeechMotorPayload::try_new(
        SpeechActKind::Declare,
        vec![LanguageTokenId::new(150).unwrap()],
        alife_core::Confidence::new(0.6).unwrap(),
    )
    .unwrap();
    let rendered_babble = render_creature_english_payload(&babble, &bindings);
    assert!(!rendered_babble.contains("food"));

    let query = SpeechMotorPayload::try_new(
        SpeechActKind::QueryWhat,
        vec![
            LanguageTokenId::new(126).unwrap(), // what
            LanguageTokenId::new(1).unwrap(),   // food
        ],
        alife_core::Confidence::new(0.85).unwrap(),
    )
    .unwrap();
    assert_eq!(
        render_creature_english_payload(&query, &bindings),
        "what food?"
    );

    let refuse = SpeechMotorPayload::try_new(
        SpeechActKind::Refuse,
        vec![
            LanguageTokenId::new(123).unwrap(), // no
            LanguageTokenId::new(52).unwrap(),  // hot
        ],
        alife_core::Confidence::new(0.9).unwrap(),
    )
    .unwrap();
    assert_eq!(
        render_creature_english_payload(&refuse, &bindings),
        "no hot!"
    );
}

#[test]
fn creature_english_semantic_role_summary_is_shift_invariant_and_zero_when_silent() {
    use alife_core::compute_semantic_role_summary_32;

    let silent = [0.0_f32; 128];
    assert_eq!(compute_semantic_role_summary_32(&silent), [0.0_f32; 32]);

    let pack = |tids: &[u16]| -> [f32; 128] {
        let mut lanes = [0.0_f32; 128];
        for (slot, &tid) in tids.iter().enumerate() {
            for bit in 0..8 {
                lanes[slot * 8 + bit] = if (tid & (1 << bit)) != 0 { 1.0 } else { -1.0 };
            }
        }
        lanes
    };

    // "get berry" (9, 82) vs "berry get" (82, 9): shift-invariant max-pool & role mask!
    let s1 = compute_semantic_role_summary_32(&pack(&[9, 82]));
    let s2 = compute_semantic_role_summary_32(&pack(&[82, 9]));
    assert!(s1[0] > 0.8, "berry must strongly activate edible lane 0");
    assert!(s1[4] > 0.8, "get must strongly activate action lane 4");
    assert!((s1[24] - 1.0).abs() < 1e-5, "ROLE_GET_TAKE must be 1.0");
    for k in 0..8 {
        assert!((s1[k] - s2[k]).abs() < 1e-5);
        assert!((s1[24 + k] - s2[24 + k]).abs() < 1e-5);
    }

    // "no hot" (123, 52): negation veto + hazard lane
    let s_neg = compute_semantic_role_summary_32(&pack(&[123, 52]));
    assert!(s_neg[1] > 0.7, "hot must activate hazard lane 1");
    assert!(
        (s_neg[28] - 1.0).abs() < 1e-5,
        "no must activate ROLE_NEGATION_VETO lane 28"
    );
}
