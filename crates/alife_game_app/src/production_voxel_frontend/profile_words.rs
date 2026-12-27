//! Read only independently valid dictionaries when the rest of a UX profile is damaged.

use super::{FVR05_PRODUCTION_UX_SCHEMA, FVR05_PRODUCTION_UX_SCHEMA_VERSION};
use alife_core::SurfaceTokenBinding;
use serde::de::{Deserializer, IgnoredAny, MapAccess, Visitor};
use std::collections::{BTreeMap, BTreeSet};

pub(super) type Dictionaries = BTreeMap<String, Vec<SurfaceTokenBinding>>;

pub(super) fn strict<'de, D: Deserializer<'de>>(d: D) -> Result<Dictionaries, D::Error> {
    d.deserialize_map(Worlds { recover: false })
}

fn partial<'de, D: Deserializer<'de>>(d: D) -> Result<Dictionaries, D::Error> {
    d.deserialize_map(Worlds { recover: true })
}

pub(super) fn recover(text: &str) -> Dictionaries {
    #[derive(serde::Deserialize)]
    struct Header {
        schema: String,
        schema_version: u16,
        #[serde(deserialize_with = "partial")]
        speech_word_bindings_by_save: Dictionaries,
    }
    match serde_json::from_str::<Header>(text) {
        Ok(header)
            if header.schema == FVR05_PRODUCTION_UX_SCHEMA
                && header.schema_version == FVR05_PRODUCTION_UX_SCHEMA_VERSION =>
        {
            header.speech_word_bindings_by_save
        }
        _ => Dictionaries::new(),
    }
}

// A normal BTreeMap decode would silently take the last of two entries for
// the same World. Reject that profile and omit that entire World on recovery.
struct Worlds {
    recover: bool,
}

impl<'de> Visitor<'de> for Worlds {
    type Value = Dictionaries;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("speech bindings keyed by unique save ID")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Dictionaries, A::Error> {
        #[derive(serde::Deserialize)]
        #[serde(untagged)]
        enum Group {
            Words(Vec<SurfaceTokenBinding>),
            Malformed(IgnoredAny),
        }

        let mut result = Dictionaries::new();
        let mut seen = BTreeSet::new();
        while let Some(id) = map.next_key::<String>()? {
            if !self.recover {
                if result.insert(id, map.next_value()?).is_some() {
                    return Err(serde::de::Error::custom("duplicate save ID in speech bindings"));
                }
                continue;
            }
            let group = map.next_value::<Group>()?;
            if !seen.insert(id.clone()) {
                result.remove(&id);
                continue;
            }
            let words = match group {
                Group::Words(words) => words,
                Group::Malformed(IgnoredAny) => continue,
            };
            if !id.trim().is_empty() && crate::speech_presentation::validate_persisted_novel_bindings(&words).is_ok() {
                result.insert(id, words);
            }
        }
        Ok(result)
    }
}
