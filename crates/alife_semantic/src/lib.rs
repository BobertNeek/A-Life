//! Private semantic priors, speech translation and optional context adapters.

use alife_core::ScaffoldContractError;
use serde::{Deserialize, Serialize};

mod developmental_prior;
mod translation;

#[cfg(feature = "local-llamacpp")]
mod deterministic_prior;
#[cfg(feature = "local-llamacpp")]
mod local_llamacpp;
#[cfg(feature = "local-llamacpp")]
mod local_slm_prior;
#[cfg(feature = "local-llamacpp")]
mod luna_prior;
#[cfg(feature = "local-llamacpp")]
mod recorded_prior;

#[cfg(feature = "local-llamacpp")]
pub use deterministic_prior::{DeterministicPriorProvider, DETERMINISTIC_PRIOR_ID};
#[cfg(feature = "local-llamacpp")]
pub use local_slm_prior::{
    parse_slm_prior_json, BoundedSlmPriorProvider, LlamaCppSlmPriorConfig, LlamaCppSlmPriorProvider,
    LocalSlmPriorAsyncQueue, LocalSlmPriorOutput, LocalSlmPriorQueue, LocalSlmPriorRequest, SlmLexiconAssociation,
    CA27_DEFAULT_LLAMA_CPP_SLM_ALIAS, CA27_DEFAULT_LLAMA_CPP_SLM_PORT, CA27_LOCAL_SLM_PRIOR_ID,
    CA27_MAX_PERCEPTION_TAGS, CA27_MAX_SALIENCE_LABELS, CA27_SLM_PRIOR_OUTPUT_SCHEMA,
    CA27_SLM_PRIOR_OUTPUT_SCHEMA_VERSION, CA27_UNUSABLE_HINT_FEEDBACK, CA27_UNUSABLE_HINT_FEEDBACK_VERSION,
};
#[cfg(feature = "local-llamacpp")]
pub use luna_prior::{LunaPriorConfig, LunaPriorProvider};
#[cfg(feature = "local-llamacpp")]
pub use recorded_prior::{RecordedPriorBank, RecordedPriorOrigin, MAX_RECORDED_PRIOR_BANK_BYTES};

pub const G11_SEMANTIC_PROVIDER_SCHEMA: &str = "alife.g11.semantic_provider.v1";
pub const G11_SEMANTIC_PROVIDER_SCHEMA_VERSION: u16 = 1;

pub use developmental_prior::{
    DevelopmentalPriorController, FADE_START_UNAIDED_EXPOSURES, NOVELTY_REACTIVATION_COOLDOWN_TICKS,
    NOVELTY_REACTIVATION_GAIN, NOVELTY_REACTIVATION_TICKS, PASSING_PROBES_TO_ZERO, PASSING_PROBE_LOWER_CONFIDENCE,
    UNAIDED_PROBE_INTERVAL_EXPOSURES,
};
pub use translation::{
    normalize_creature_english_words, normalize_creature_english_words_with_bindings, render_creature_english_payload,
    BoundedSpeechTranslator, LanguageEvaluationScores, TranslationAssistance,
};
#[cfg(feature = "local-llamacpp")]
pub use translation::{LlamaCppSpeechTranslationConfig, LlamaCppSpeechTranslator};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SemanticProviderKind {
    Disabled,
    FakeLocalTable,
    ExternalExtension,
    LlamaCppEmbedding,
}

impl SemanticProviderKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::FakeLocalTable => "fake-local-table",
            Self::ExternalExtension => "external-extension",
            Self::LlamaCppEmbedding => "local-llamacpp-embedding",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticProviderCapabilityManifest {
    pub schema: String,
    pub schema_version: u16,
    pub provider_id: String,
    pub provider_kind: SemanticProviderKind,
    pub private_prior: bool,
    pub optional_runtime_dependency: bool,
    pub available: bool,
    pub bounded_context: bool,
    pub max_gaussian_clusters: usize,
    pub max_semantic_codes: usize,
    pub max_semantic_bindings: usize,
    pub can_issue_actions: bool,
    pub can_rewrite_weights: bool,
    pub requires_external_model: bool,
    pub failure_is_nonfatal: bool,
}

impl SemanticProviderCapabilityManifest {
    pub fn disabled() -> Self {
        Self::new("disabled", SemanticProviderKind::Disabled, false, false, false)
    }
    pub fn fake_local_table() -> Self {
        Self::new("fake-local-table", SemanticProviderKind::FakeLocalTable, true, false, false)
    }
    pub fn external_extension(provider_id: impl Into<String>, available: bool) -> Self {
        Self::new(provider_id, SemanticProviderKind::ExternalExtension, available, true, true)
    }
    pub fn local_llamacpp_embedding(provider_id: impl Into<String>, available: bool) -> Self {
        Self::new(provider_id, SemanticProviderKind::LlamaCppEmbedding, available, true, true)
    }

    fn new(
        provider_id: impl Into<String>,
        provider_kind: SemanticProviderKind,
        available: bool,
        optional_runtime_dependency: bool,
        requires_external_model: bool,
    ) -> Self {
        Self {
            schema: G11_SEMANTIC_PROVIDER_SCHEMA.to_string(),
            schema_version: G11_SEMANTIC_PROVIDER_SCHEMA_VERSION,
            provider_id: provider_id.into(),
            provider_kind,
            private_prior: true,
            optional_runtime_dependency,
            available,
            bounded_context: true,
            max_gaussian_clusters: 8,
            max_semantic_codes: 12,
            max_semantic_bindings: 12,
            can_issue_actions: false,
            can_rewrite_weights: false,
            requires_external_model,
            failure_is_nonfatal: true,
        }
    }

    pub fn validate(&self) -> Result<(), ScaffoldContractError> {
        let kind_ok = match self.provider_kind {
            SemanticProviderKind::Disabled => {
                self.provider_id == "disabled"
                    && !self.available
                    && !self.optional_runtime_dependency
                    && !self.requires_external_model
            }
            SemanticProviderKind::FakeLocalTable => {
                self.provider_id == "fake-local-table"
                    && self.available
                    && !self.optional_runtime_dependency
                    && !self.requires_external_model
            }
            SemanticProviderKind::ExternalExtension | SemanticProviderKind::LlamaCppEmbedding => {
                !matches!(self.provider_id.as_str(), "disabled" | "fake-local-table")
                    && self.optional_runtime_dependency
                    && self.requires_external_model
            }
        };
        if self.schema != G11_SEMANTIC_PROVIDER_SCHEMA
            || self.schema_version != G11_SEMANTIC_PROVIDER_SCHEMA_VERSION
            || self.provider_id.trim().is_empty()
            || !self.private_prior
            || !self.bounded_context
            || self.can_issue_actions
            || self.can_rewrite_weights
            || !self.failure_is_nonfatal
            || self.max_gaussian_clusters == 0
            || self.max_semantic_codes == 0
            || self.max_semantic_bindings == 0
            || !kind_ok
        {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        Ok(())
    }
}
