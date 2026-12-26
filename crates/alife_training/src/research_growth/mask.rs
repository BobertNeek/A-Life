//! The v1 training consumer interprets every named neuron group, not just
//! motor_protected. "Decoder edits" are canonical IDs of *any* synapse.
use std::collections::BTreeMap;

use alife_core::{BrainPhenotype, PhenotypeGrowthMigration};
use serde::{Deserialize, Serialize};

use super::{ensure, Result};
use crate::StageTrainableMask;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameworkMask {
    pub schema: String,
    #[serde(default, deserialize_with = "read_groups")]
    pub protected_neurons: BTreeMap<String, Vec<u32>>,
    #[serde(default)]
    pub protected_decoder_edits: Vec<ProtectedEdit>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProtectedEdit {
    pub index: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lock: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<u32>,
}

fn read_groups<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<BTreeMap<String, Vec<u32>>, D::Error> {
    struct Groups;
    impl<'de> serde::de::Visitor<'de> for Groups {
        type Value = BTreeMap<String, Vec<u32>>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("unique protected neuron groups")
        }
        fn visit_map<M: serde::de::MapAccess<'de>>(self, mut map: M) -> std::result::Result<Self::Value, M::Error> {
            let mut groups = BTreeMap::new();
            while let Some((name, ids)) = map.next_entry::<String, Vec<u32>>()? {
                if groups.insert(name, ids).is_some() {
                    return Err(serde::de::Error::custom("duplicate protected neuron group"));
                }
            }
            Ok(groups)
        }
    }
    deserializer.deserialize_map(Groups)
}

impl FrameworkMask {
    pub fn empty() -> Self {
        Self {
            schema: "qualia.framework_mask.v1".into(),
            protected_neurons: BTreeMap::new(),
            protected_decoder_edits: Vec::new(),
        }
    }

    pub(super) fn permissions(&self, p: &BrainPhenotype, steer: bool) -> Result<StageTrainableMask> {
        Ok(StageTrainableMask::framework_permissions(p, &serde_json::to_string(self)?, steer)?)
    }

    pub(super) fn remap(&self, source: &BrainPhenotype, growth: &PhenotypeGrowthMigration) -> Result<Self> {
        ensure(self.schema == "qualia.framework_mask.v1", "unsupported framework mask")?;
        let receipt = &growth.receipt;
        let neuron = |n: u32| {
            receipt.source_to_target_neurons.get(n as usize).copied().ok_or("protected neuron outside the source brain")
        };
        let mut next = self.clone();
        for id in next.protected_neurons.values_mut().flatten() {
            *id = neuron(*id)?;
        }
        for entry in &mut next.protected_decoder_edits {
            ensure(entry.lock.as_deref().is_none_or(|lock| lock == "freeze"), "unsupported protected edit lock")?;
            let i = entry.index as usize;
            let row = source.synapses().get(i).ok_or("protected synapse outside the source brain")?;
            ensure(
                entry.source.is_none_or(|s| s == row.source()) && entry.target.is_none_or(|t| t == row.target()),
                "protected edit endpoints disagree with its canonical ID",
            )?;
            entry.index = receipt.source_to_target_synapses[i];
            entry.source = entry.source.map(neuron).transpose()?;
            entry.target = entry.target.map(neuron).transpose()?;
        }
        // Check effective policy, including the implicit motor locks and
        // conditional steering exception in the actual trainer.
        for steer in [false, true] {
            let old = self.permissions(source, steer)?;
            let new = next.permissions(&growth.phenotype, steer)?;
            ensure(
                receipt
                    .source_to_target_synapses
                    .iter()
                    .enumerate()
                    .all(|(i, &j)| old.is_trainable(i) == new.is_trainable(j as usize)),
                "growth changed a protected training coordinate",
            )?;
        }
        Ok(next)
    }

    /// Produce a second, cumulative v1 file. Explicit row locks protect the
    /// entire inherited stratum even when steering is unlocked. A fresh memory
    /// row may address an old output, so freezing every neuron would also lock
    /// the new readout unnecessarily.
    pub(super) fn cumulative(&self, growth: &PhenotypeGrowthMigration) -> Result<Self> {
        let mut result = self.clone();
        let mut seen = vec![false; growth.phenotype.synapses().len()];
        for row in &self.protected_decoder_edits {
            seen[row.index as usize] = true;
        }
        for &index in &growth.receipt.source_to_target_synapses {
            if !std::mem::replace(&mut seen[index as usize], true) {
                result.protected_decoder_edits.push(ProtectedEdit {
                    index,
                    lock: Some("freeze".into()),
                    source: None,
                    target: None,
                });
            }
        }
        for steer in [false, true] {
            let mask = result.permissions(&growth.phenotype, steer)?;
            ensure(
                growth.receipt.source_to_target_synapses.iter().all(|&i| !mask.is_trainable(i as usize)),
                "cumulative mask failed to freeze the inherited stratum",
            )?;
        }
        Ok(result)
    }
}
