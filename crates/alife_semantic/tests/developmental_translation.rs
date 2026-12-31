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
    let basic = [
        "food", "toy", "creature", "obstacle", "look", "approach", "retreat", "eat", "get", "rest", "hungry", "tired",
        "play", "ball", "root", "fruit", "seed", "activity",
    ];
    for (i, word) in basic.iter().enumerate() {
        assert_eq!(BASIC_VOCABULARY_V1[i], (*word, i as u16 + 1));
    }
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
