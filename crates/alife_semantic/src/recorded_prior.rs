//! Frozen semantic-prior responses indexed by exact request context.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Write},
    path::Path,
};

use alife_core::BASIC_VOCABULARY_V1;
use serde::{
    de::{MapAccess, Visitor},
    Deserialize, Deserializer, Serialize,
};

use crate::local_slm_prior::{validate_prompt_str, CA27_MAX_PROMPT_CHARS};
use crate::{LocalSlmPriorOutput, SlmLexiconAssociation};

pub const RECORDED_PRIOR_BANK_SCHEMA: &str = "alife.recorded_semantic_prior_bank.v1";
pub const RECORDED_PRIOR_BANK_SCHEMA_VERSION: u16 = 1;
pub const MAX_RECORDED_PRIOR_BANK_BYTES: usize = 256 * 1024;
pub const MAX_RECORDED_PRIOR_BANK_ENTRIES: usize = 128;
const MAX_PROVENANCE_BYTES: usize = 256;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordedPriorOrigin {
    pub provider_identity: String,
    pub model: String,
    pub model_sha256: String,
    pub context_contract: String,
}

impl RecordedPriorOrigin {
    pub fn has_model_sha256(&self) -> bool {
        self.model_sha256.len() == 64 && self.model_sha256.bytes().all(|b| b.is_ascii_hexdigit())
    }

    fn validate(&self, expected_context_contract: &str) -> Result<(), String> {
        if [&self.provider_identity, &self.model, &self.context_contract]
            .iter()
            .any(|v| v.trim().is_empty() || v.len() > MAX_PROVENANCE_BYTES || v.chars().any(char::is_control))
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

#[derive(Debug, Clone, Serialize)]
pub struct RecordedPriorBank {
    schema: String,
    schema_version: u16,
    origin: RecordedPriorOrigin,
    entries: BTreeMap<String, LocalSlmPriorOutput>,
}

#[derive(Deserialize)]
#[serde(transparent)]
struct CacheDocument(#[serde(deserialize_with = "deserialize_outputs")] BTreeMap<String, LocalSlmPriorOutput>);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BankDocument {
    schema: String,
    schema_version: u16,
    origin: RecordedPriorOrigin,
    #[serde(deserialize_with = "deserialize_outputs")]
    entries: BTreeMap<String, LocalSlmPriorOutput>,
}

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
    fn from(o: RecordedOutput) -> Self {
        Self {
            schema: o.schema,
            schema_version: o.schema_version,
            model: o.model,
            salience_labels: o.salience_labels,
            context_summary: o.context_summary,
            lexicon_associations: o
                .lexicon_associations
                .into_iter()
                .map(|a| SlmLexiconAssociation { token: a.token, salience: a.salience })
                .collect(),
            perception_tags: o.perception_tags,
            can_issue_actions: o.can_issue_actions,
            can_rewrite_weights: o.can_rewrite_weights,
            can_bypass_arbitration: o.can_bypass_arbitration,
            hidden_vector_injection: o.hidden_vector_injection,
            bounded_context_only: o.bounded_context_only,
        }
    }
}

fn deserialize_outputs<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<BTreeMap<String, LocalSlmPriorOutput>, D::Error> {
    struct OutputsVisitor;
    impl<'de> Visitor<'de> for OutputsVisitor {
        type Value = BTreeMap<String, LocalSlmPriorOutput>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("at most 128 unique exact-context recorded outputs")
        }
        fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
            let mut entries = BTreeMap::new();
            while let Some(ctx) = map.next_key::<String>()? {
                if entries.len() >= MAX_RECORDED_PRIOR_BANK_ENTRIES {
                    return Err(serde::de::Error::custom("too many recorded prior entries"));
                }
                if entries.contains_key(&ctx) {
                    return Err(serde::de::Error::custom("duplicate recorded prior context"));
                }
                entries.insert(ctx, map.next_value::<RecordedOutput>()?.into());
            }
            Ok(entries)
        }
    }
    deserializer.deserialize_map(OutputsVisitor)
}

impl RecordedPriorBank {
    pub fn load(path: impl AsRef<Path>, expected_context_contract: &str) -> Result<Self, String> {
        let file = File::open(path.as_ref()).map_err(|e| format!("cannot open recorded prior bank: {e}"))?;
        let mut bytes = Vec::new();
        file.take((MAX_RECORDED_PRIOR_BANK_BYTES + 1) as u64)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("cannot read recorded prior bank: {e}"))?;
        Self::from_json_slice(&bytes, expected_context_contract)
    }

    pub fn from_json_slice(bytes: &[u8], expected_context_contract: &str) -> Result<Self, String> {
        if bytes.len() > MAX_RECORDED_PRIOR_BANK_BYTES {
            return Err("recorded prior bank exceeds 256 KiB".into());
        }
        let doc: BankDocument =
            serde_json::from_slice(bytes).map_err(|e| format!("invalid recorded prior bank JSON: {e}"))?;
        if doc.schema != RECORDED_PRIOR_BANK_SCHEMA || doc.schema_version != RECORDED_PRIOR_BANK_SCHEMA_VERSION {
            return Err("unsupported recorded prior bank schema/version".into());
        }
        Self::from_cache(doc.origin, doc.entries, expected_context_contract)
    }

    pub fn from_cache_json_slice(
        origin: RecordedPriorOrigin,
        bytes: &[u8],
        expected_context_contract: &str,
    ) -> Result<Self, String> {
        if bytes.len() > MAX_RECORDED_PRIOR_BANK_BYTES {
            return Err("recorded prior source cache exceeds 256 KiB".into());
        }
        let cache: CacheDocument =
            serde_json::from_slice(bytes).map_err(|e| format!("invalid recorded prior source cache JSON: {e}"))?;
        Self::from_cache(origin, cache.0, expected_context_contract)
    }

    pub fn from_cache(
        origin: RecordedPriorOrigin,
        entries: BTreeMap<String, LocalSlmPriorOutput>,
        expected_context_contract: &str,
    ) -> Result<Self, String> {
        origin.validate(expected_context_contract)?;
        if entries.len() > MAX_RECORDED_PRIOR_BANK_ENTRIES {
            return Err("recorded prior bank exceeds 128 entries".into());
        }
        for (ctx, out) in &entries {
            validate_prompt_str(ctx, CA27_MAX_PROMPT_CHARS)
                .map_err(|e| format!("invalid recorded prior context: {e:?}"))?;
            out.validate().map_err(|e| format!("invalid recorded prior output: {e:?}"))?;
            if out.model != origin.model {
                return Err("recorded prior output model differs from bank origin".into());
            }
            if out
                .lexicon_associations
                .iter()
                .any(|a| a.salience > 0.0 && !BASIC_VOCABULARY_V1.iter().any(|(w, _)| *w == a.token))
            {
                return Err("recorded prior positive association outside receiver vocabulary".into());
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
        let bytes = serde_json::to_vec(self).map_err(|e| format!("cannot serialize recorded prior bank: {e}"))?;
        if bytes.len() > MAX_RECORDED_PRIOR_BANK_BYTES {
            return Err("recorded prior bank exceeds 256 KiB".into());
        }
        Ok(bytes)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let bytes = self.to_json_vec()?;
        let mut file = File::options()
            .write(true)
            .create_new(true)
            .open(path.as_ref())
            .map_err(|e| format!("cannot create recorded prior export: {e}"))?;
        file.write_all(&bytes).map_err(|e| format!("cannot write recorded prior export: {e}"))
    }
}
