//! Bounded surface speech translation and optional local llama.cpp adapter.

mod translation;

#[cfg(feature = "local-llamacpp")]
mod local_llamacpp;

pub use translation::{
    normalize_creature_english_words, normalize_creature_english_words_with_bindings, render_creature_english_payload,
    BoundedSpeechTranslator, LanguageEvaluationScores, TranslationAssistance,
};
#[cfg(feature = "local-llamacpp")]
pub use translation::{LlamaCppSpeechTranslationConfig, LlamaCppSpeechTranslator};
