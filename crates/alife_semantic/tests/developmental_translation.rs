use alife_core::{
    LanguageTokenId, OrganismId, SpeechTranslationInput, SpeechTranslationRequest, SurfaceTokenBinding, UtteranceId,
};
use alife_semantic::{BoundedSpeechTranslator, TranslationAssistance};
#[cfg(feature = "local-llamacpp")]
use alife_semantic::{LlamaCppSpeechTranslationConfig, LlamaCppSpeechTranslator};

#[test]
fn creature_english_exact_roots_and_phrasal_verbs_keep_their_codes() {
    use alife_core::{creature_english_vocabulary_bindings, BASIC_VOCABULARY_V1, CREATURE_ENGLISH_VOCABULARY_V2};

    let bindings = creature_english_vocabulary_bindings();
    assert_eq!(&CREATURE_ENGLISH_VOCABULARY_V2[..18], BASIC_VOCABULARY_V1);
    let translator = BoundedSpeechTranslator::new("test", TranslationAssistance::Disabled).unwrap();
    let codes = |text: &str| {
        let request = SpeechTranslationRequest::try_new(
            UtteranceId::new(1).unwrap(),
            None,
            SpeechTranslationInput::PlayerText { text: text.into() },
            bindings.clone(),
        )
        .unwrap();
        let receipt = translator.translate_natural_english(&request).unwrap();
        assert!(receipt.novel_tokens.is_empty(), "{text}");
        receipt.literal_tokens.into_iter().map(|token| token.raw()).collect::<Vec<_>>()
    };
    assert_eq!(codes("Please close the door!"), [206, 31]);
    assert_eq!(codes("Go left"), [233, 115]);
    assert_eq!(codes("Go away"), [7]);
    for &(root, code) in CREATURE_ENGLISH_VOCABULARY_V2 {
        assert_eq!(codes(root), [code], "{root}");
    }
}

#[test]
fn creature_english_colliding_names_probe_free_slots_and_exhaust_without_remapping() {
    use alife_core::creature_english_vocabulary_bindings;

    let translator = BoundedSpeechTranslator::new("test", TranslationAssistance::Disabled).unwrap();
    let request = |text: &str, bindings| {
        SpeechTranslationRequest::try_new(
            UtteranceId::new(2).unwrap(),
            Some(OrganismId(1)),
            SpeechTranslationInput::PlayerText { text: text.into() },
            bindings,
        )
        .unwrap()
    };
    let mut bindings = creature_english_vocabulary_bindings();
    let single =
        |name: &str| translator.translate_natural_english(&request(name, bindings.clone())).unwrap().literal_tokens[0];
    let first = single("glimmer");
    assert_eq!(first.raw(), 181);
    assert_eq!(single("name33"), first);
    let text = "Glimmer name33 glimmer";
    let receipt = translator.translate_natural_english(&request(text, bindings.clone())).unwrap();
    assert_eq!(receipt.novel_tokens.len(), 2);
    assert_eq!(receipt.literal_tokens[0], first);
    assert_eq!(receipt.literal_tokens[2], first);
    assert_ne!(receipt.literal_tokens[1], first);
    let one_free = !(1_u64 << (first.raw() - 129));
    assert!(translator
        .translate_natural_english_with_reserved_mask(&request(text, bindings.clone()), one_free)
        .is_err());
    for novel in &receipt.novel_tokens {
        bindings.push(SurfaceTokenBinding::try_new(&novel.surface, novel.token).unwrap());
    }
    let replay =
        translator.translate_natural_english_with_reserved_mask(&request(text, bindings.clone()), u64::MAX).unwrap();
    assert_eq!(replay.literal_tokens, receipt.literal_tokens);
    assert!(replay.novel_tokens.is_empty());
    for raw in 129..=192 {
        let token = LanguageTokenId::new(raw).unwrap();
        if !bindings.iter().any(|b| b.token == token) {
            bindings.push(SurfaceTokenBinding::try_new(format!("word{raw}"), token).unwrap());
        }
    }
    assert_eq!(bindings.len(), 255);
    assert_eq!(
        translator.translate_natural_english(&request(text, bindings.clone())).unwrap().literal_tokens,
        receipt.literal_tokens
    );
    assert!(translator.translate_natural_english(&request("glimmer zibble", bindings)).is_err());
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
    let translator = BoundedSpeechTranslator::new("alife-bounded-unaided-v1", TranslationAssistance::Disabled).unwrap();
    let receipt = translator.translate(&request).unwrap();

    assert_eq!(receipt.addressee, Some(OrganismId(42)));
    assert_eq!(receipt.literal_tokens.len(), 16);
    assert_eq!(receipt.literal_tokens[0], LanguageTokenId::new(1).unwrap());
    assert_eq!(receipt.literal_tokens[1], receipt.literal_tokens[2]);
    assert_eq!(receipt.novel_tokens.iter().filter(|token| token.surface == "glimmer").count(), 1);
    assert!(receipt.novel_tokens.iter().any(|token| token.surface == "glimmer"));
    assert!(!receipt.assisted);
    assert_eq!(receipt.model_identity, "alife-bounded-unaided-v1");
}

#[test]
fn creature_translation_renders_only_supplied_raw_tokens_and_exposes_uncertainty() {
    let request = SpeechTranslationRequest::try_new(
        UtteranceId::new(100).unwrap(),
        None,
        SpeechTranslationInput::CreatureTokens {
            tokens: vec![LanguageTokenId::new(8).unwrap(), LanguageTokenId::new(77).unwrap()],
        },
        vec![SurfaceTokenBinding::try_new("rest", LanguageTokenId::new(8).unwrap()).unwrap()],
    )
    .unwrap();
    let translator = BoundedSpeechTranslator::new("alife-bounded-unaided-v1", TranslationAssistance::Disabled).unwrap();
    let receipt = translator.translate(&request).unwrap();

    assert_eq!(receipt.literal_tokens, request.raw_tokens());
    assert!(receipt.uncertain);
    assert!(receipt.rendered_text.starts_with("[uncertain] rest "));
    assert!(!receipt.rendered_text.contains("eat"));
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
        SpeechTranslationInput::PlayerText { text: "come glimmer".to_string() },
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
    assert!(receipt.novel_tokens.iter().any(|token| token.surface == "glimmer"));
}

#[test]
fn creature_english_natural_player_text_normalizes_to_canonical_and_novel_tokens() {
    use alife_core::{creature_english_vocabulary_bindings, SpeechActKind, SpeechMotorPayload};
    use alife_semantic::{normalize_creature_english_words, render_creature_english_payload};

    let bindings = creature_english_vocabulary_bindings();
    assert_eq!(bindings.len(), 191);
    assert!(bindings.iter().all(|b| !(129..=192).contains(&b.token.raw())));

    let norm = normalize_creature_english_words("Hey buddy, please grab those berries!");
    assert_eq!(norm, vec!["friend", "get", "berry"]);

    let neg = normalize_creature_english_words("Don't touch the hot fire!");
    assert_eq!(neg, vec!["no", "touch", "hot", "fire"]);

    let translator =
        BoundedSpeechTranslator::new("alife-creature-english-v2", TranslationAssistance::Disabled).unwrap();
    let req = SpeechTranslationRequest::try_new(
        UtteranceId::new(201).unwrap(),
        Some(OrganismId(7)),
        SpeechTranslationInput::PlayerText { text: "Please pick up the glimmer berries!".to_string() },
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
    assert_eq!(render_creature_english_payload(&query, &bindings), "what food?");

    let refuse = SpeechMotorPayload::try_new(
        SpeechActKind::Refuse,
        vec![
            LanguageTokenId::new(123).unwrap(), // no
            LanguageTokenId::new(52).unwrap(),  // hot
        ],
        alife_core::Confidence::new(0.9).unwrap(),
    )
    .unwrap();
    assert_eq!(render_creature_english_payload(&refuse, &bindings), "no hot!");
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
    assert!((s_neg[28] - 1.0).abs() < 1e-5, "no must activate ROLE_NEGATION_VETO lane 28");
}

#[test]
fn natural_english_resolves_inflections_and_negation_while_preserving_names_unknowns_and_reserved_tokens() {
    use alife_core::creature_english_vocabulary_bindings;
    use alife_semantic::{normalize_creature_english_words, normalize_creature_english_words_with_bindings};

    // Negation contractions (including typographic apostrophes and un-apostrophized forms)
    assert_eq!(normalize_creature_english_words("Don’t touch hot fire!"), vec!["no", "touch", "hot", "fire"]);
    assert_eq!(normalize_creature_english_words("haven't you caught eggs?"), vec!["no", "you", "catch", "egg"]);
    assert_eq!(normalize_creature_english_words("shouldnt hide jumping bigger"), vec!["no", "hide", "jump", "big"]);
    assert_eq!(normalize_creature_english_words("do not eat poison"), vec!["not", "eat", "poison"]);

    // Inflections of canonical words resolve cleanly without creating novel tokens
    assert_eq!(
        normalize_creature_english_words("catches hiding loved stopping happier eggs"),
        vec!["catch", "hide", "love", "stop", "happy", "egg"]
    );

    // Unknown words and names ending in 's' are NOT destructively stripped
    assert_eq!(normalize_creature_english_words("Lucas Mittens glimmer"), vec!["lucas", "mittens", "glimmer"]);
    assert_eq!(normalize_creature_english_words("Luna’s glimmer"), vec!["luna", "glimmer"]);

    // Learned custom bindings also resolve inflections without wasting a second novel token
    let mut bindings = creature_english_vocabulary_bindings();
    let glimmer_id = LanguageTokenId::new(140).unwrap();
    bindings.push(SurfaceTokenBinding::try_new("glimmer", glimmer_id).unwrap());
    assert_eq!(
        normalize_creature_english_words_with_bindings("glimmers glimmering glimmered", &bindings),
        vec!["glimmer", "glimmer", "glimmer"]
    );

    // Reserved learned token mask prevents reusing an already-learned token ID for an unrelated word
    let translator = BoundedSpeechTranslator::new("alife-bounded-unaided-v1", TranslationAssistance::Disabled).unwrap();
    let probe_req = SpeechTranslationRequest::try_new(
        UtteranceId::new(301).unwrap(),
        None,
        SpeechTranslationInput::PlayerText { text: "sparkle".to_string() },
        creature_english_vocabulary_bindings(),
    )
    .unwrap();
    let first_receipt = translator.translate_natural_english(&probe_req).unwrap();
    let natural_slot = first_receipt.novel_tokens[0].token;
    assert!((129..=192).contains(&natural_slot.raw()));

    let reserved_mask = 1_u64 << (natural_slot.raw() - 129);
    let guarded_receipt = translator.translate_natural_english_with_reserved_mask(&probe_req, reserved_mask).unwrap();
    assert_ne!(guarded_receipt.novel_tokens[0].token, natural_slot);
    assert!((129..=192).contains(&guarded_receipt.novel_tokens[0].token.raw()));
}
