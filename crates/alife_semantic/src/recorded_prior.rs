//! Frozen semantic-prior responses indexed by exact request context.
//! Misses have no fallback. Declared provenance does not authenticate model
//! responses; synthetic fixtures remain synthetic evidence.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Write},
    path::Path,
};

use alife_core::BASIC_VOCABULARY_V1;
use serde::{de::MapAccess, de::Visitor, Deserialize, Deserializer, Serialize};

use crate::{LocalSlmPriorOutput, LocalSlmPriorRequest, SlmLexiconAssociation};

pub const RECORDED_PRIOR_BANK_SCHEMA: &str = "alife.recorded_semantic_prior_bank.v1";
pub const RECORDED_PRIOR_BANK_SCHEMA_VERSION: u16 = 1;
pub const MAX_RECORDED_PRIOR_BANK_BYTES: usize = 256 * 1024;
pub const MAX_RECORDED_PRIOR_BANK_ENTRIES: usize = 128;
const MAX_PROVENANCE_BYTES: usize = 256;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordedPriorOrigin {
    /// Identity of the source provider configuration, not the recorded backend.
    pub provider_identity: String,
    pub model: String,
    /// Exact model SHA256, or an explicit declaration that it was not verified.
    pub model_sha256: String,
    /// Fingerprint of the context builder, request schema/prompt and vocabulary,
    /// checked against the runtime's expected value.
    pub context_contract: String,
}

impl RecordedPriorOrigin {
    /// Whether provenance declares a well-formed digest. This does not verify
    /// model bytes or recording authenticity.
    pub fn has_model_sha256(&self) -> bool {
        is_sha256(&self.model_sha256)
    }

    fn validate(&self, expected_context_contract: &str) -> Result<(), String> {
        if [&self.provider_identity, &self.model, &self.context_contract]
            .iter()
            .any(|value| {
                value.trim().is_empty()
                    || value.len() > MAX_PROVENANCE_BYTES
                    || value.chars().any(char::is_control)
            })
        {
            return Err("recorded prior origin has missing or unbounded provenance".into());
        }
        if !self.has_model_sha256() && self.model_sha256 != "unverified-model" {
            return Err("recorded prior origin requires a model SHA256 or unverified-model".into());
        }
        if self.context_contract != expected_context_contract {
            return Err("recorded prior context contract does not match this runtime".into());
        }
        Ok(())
    }
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// Immutable, validated recording bank. Loading never instantiates a provider.
/// Misses are `None`, including when all entries are valid zero-salience hints.
#[derive(Debug, Clone, Serialize)]
pub struct RecordedPriorBank {
    schema: String,
    schema_version: u16,
    origin: RecordedPriorOrigin,
    entries: BTreeMap<String, LocalSlmPriorOutput>,
}

#[derive(Deserialize)]
#[serde(transparent)]
struct CacheDocument(
    #[serde(deserialize_with = "deserialize_outputs")] BTreeMap<String, LocalSlmPriorOutput>,
);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BankDocument {
    schema: String,
    schema_version: u16,
    origin: RecordedPriorOrigin,
    #[serde(deserialize_with = "deserialize_outputs")]
    entries: BTreeMap<String, LocalSlmPriorOutput>,
}

// Strict wire types reject unknown and duplicate fields rather than silently
// dropping commands or hidden scenario information.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RecordedOutput {
    schema: String,
    schema_version: u16,
    model: String,
    salience_labels: Vec<String>,
    context_summary: String,
    lexicon_associations: Vec<RecordedAssociation>,
    perception_tags: Vec<String>,
    can_issue_actions: bool,
    can_rewrite_weights: bool,
    can_bypass_arbitration: bool,
    hidden_vector_injection: bool,
    bounded_context_only: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RecordedAssociation {
    token: String,
    salience: f32,
}

impl From<RecordedOutput> for LocalSlmPriorOutput {
    fn from(output: RecordedOutput) -> Self {
        Self {
            schema: output.schema,
            schema_version: output.schema_version,
            model: output.model,
            salience_labels: output.salience_labels,
            context_summary: output.context_summary,
            lexicon_associations: output
                .lexicon_associations
                .into_iter()
                .map(|association| SlmLexiconAssociation {
                    token: association.token,
                    salience: association.salience,
                })
                .collect(),
            perception_tags: output.perception_tags,
            can_issue_actions: output.can_issue_actions,
            can_rewrite_weights: output.can_rewrite_weights,
            can_bypass_arbitration: output.can_bypass_arbitration,
            hidden_vector_injection: output.hidden_vector_injection,
            bounded_context_only: output.bounded_context_only,
        }
    }
}

fn deserialize_outputs<'de, D>(
    deserializer: D,
) -> Result<BTreeMap<String, LocalSlmPriorOutput>, D::Error>
where
    D: Deserializer<'de>,
{
    struct OutputsVisitor;
    impl<'de> Visitor<'de> for OutputsVisitor {
        type Value = BTreeMap<String, LocalSlmPriorOutput>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("at most 128 unique exact-context recorded outputs")
        }

        fn visit_map<M>(self, mut map: M) -> Result<Self::Value, M::Error>
        where
            M: MapAccess<'de>,
        {
            let mut entries = BTreeMap::new();
            while let Some(context) = map.next_key::<String>()? {
                if entries.len() >= MAX_RECORDED_PRIOR_BANK_ENTRIES {
                    return Err(serde::de::Error::custom("too many recorded prior entries"));
                }
                if entries.contains_key(&context) {
                    return Err(serde::de::Error::custom("duplicate recorded prior context"));
                }
                let output = map.next_value::<RecordedOutput>()?;
                entries.insert(context, output.into());
            }
            Ok(entries)
        }
    }
    deserializer.deserialize_map(OutputsVisitor)
}

impl RecordedPriorBank {
    pub fn load(path: impl AsRef<Path>, expected_context_contract: &str) -> Result<Self, String> {
        let file = File::open(path.as_ref())
            .map_err(|error| format!("cannot open recorded prior bank: {error}"))?;
        let mut bytes = Vec::new();
        file.take((MAX_RECORDED_PRIOR_BANK_BYTES + 1) as u64)
            .read_to_end(&mut bytes)
            .map_err(|error| format!("cannot read recorded prior bank: {error}"))?;
        Self::from_json_slice(&bytes, expected_context_contract)
    }

    pub fn from_json_slice(bytes: &[u8], expected_context_contract: &str) -> Result<Self, String> {
        if bytes.len() > MAX_RECORDED_PRIOR_BANK_BYTES {
            return Err("recorded prior bank exceeds 256 KiB".into());
        }
        let document: BankDocument = serde_json::from_slice(bytes)
            .map_err(|error| format!("invalid recorded prior bank JSON: {error}"))?;
        if document.schema != RECORDED_PRIOR_BANK_SCHEMA
            || document.schema_version != RECORDED_PRIOR_BANK_SCHEMA_VERSION
        {
            return Err("unsupported recorded prior bank schema/version".into());
        }
        Self::from_cache(document.origin, document.entries, expected_context_contract)
    }

    /// Import an exact-context cache with strict output and duplicate-key checks.
    /// Source provenance comes from its capture receipt.
    pub fn from_cache_json_slice(
        origin: RecordedPriorOrigin,
        bytes: &[u8],
        expected_context_contract: &str,
    ) -> Result<Self, String> {
        if bytes.len() > MAX_RECORDED_PRIOR_BANK_BYTES {
            return Err("recorded prior source cache exceeds 256 KiB".into());
        }
        let cache: CacheDocument = serde_json::from_slice(bytes)
            .map_err(|error| format!("invalid recorded prior source cache JSON: {error}"))?;
        Self::from_cache(origin, cache.0, expected_context_contract)
    }

    /// Wrap previously captured provider outputs without running inference.
    pub fn from_cache(
        origin: RecordedPriorOrigin,
        entries: BTreeMap<String, LocalSlmPriorOutput>,
        expected_context_contract: &str,
    ) -> Result<Self, String> {
        origin.validate(expected_context_contract)?;
        if entries.len() > MAX_RECORDED_PRIOR_BANK_ENTRIES {
            return Err("recorded prior bank exceeds 128 entries".into());
        }
        for (context, output) in &entries {
            LocalSlmPriorRequest {
                request_id: 1,
                prompt: context.clone(),
            }
            .validate(crate::local_slm_prior::CA27_MAX_PROMPT_CHARS)
            .map_err(|error| format!("invalid recorded prior context: {error:?}"))?;
            output
                .validate()
                .map_err(|error| format!("invalid recorded prior output: {error:?}"))?;
            if output.model != origin.model {
                return Err("recorded prior output model differs from bank origin".into());
            }
            if output.lexicon_associations.iter().any(|association| {
                association.salience > 0.0
                    && !BASIC_VOCABULARY_V1
                        .iter()
                        .any(|(word, _)| *word == association.token)
            }) {
                return Err(
                    "recorded prior positive association outside receiver vocabulary".into(),
                );
            }
        }
        let bank = Self {
            schema: RECORDED_PRIOR_BANK_SCHEMA.into(),
            schema_version: RECORDED_PRIOR_BANK_SCHEMA_VERSION,
            origin,
            entries,
        };
        bank.to_json_vec()?;
        Ok(bank)
    }

    pub fn origin(&self) -> &RecordedPriorOrigin {
        &self.origin
    }

    pub fn entries(&self) -> &BTreeMap<String, LocalSlmPriorOutput> {
        &self.entries
    }

    pub fn lookup(&self, exact_context: &str) -> Option<&LocalSlmPriorOutput> {
        self.entries.get(exact_context)
    }

    pub fn to_json_vec(&self) -> Result<Vec<u8>, String> {
        let bytes = serde_json::to_vec(self)
            .map_err(|error| format!("cannot serialize recorded prior bank: {error}"))?;
        if bytes.len() > MAX_RECORDED_PRIOR_BANK_BYTES {
            return Err("recorded prior bank exceeds 256 KiB".into());
        }
        Ok(bytes)
    }

    /// Export without replacing an existing file or a running creature's bank.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let bytes = self.to_json_vec()?;
        let mut file = File::options()
            .write(true)
            .create_new(true)
            .open(path.as_ref())
            .map_err(|error| format!("cannot create recorded prior export: {error}"))?;
        file.write_all(&bytes)
            .map_err(|error| format!("cannot write recorded prior export: {error}"))
    }
}
