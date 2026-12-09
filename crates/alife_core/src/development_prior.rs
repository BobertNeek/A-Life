//! Bounded learned predispositions suitable for fresh genetic admission.
use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::{ExperiencePatch, OrganismId, PhysicalContactKind, ScaffoldContractError, Validate};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompactDevelopmentPriorV1 {
    schema_version: u8,
    foraging_q8: u8,
}

impl CompactDevelopmentPriorV1 {
    pub const MAX_FORAGING_Q8: u8 = 24;
    pub const ENCODED_BYTES: usize = 2;

    /// Eligibility requires multiple genuinely distinct paid, nourishing
    /// outcomes. Target identity is used only to reject duplicate exemplars.
    pub fn derive<'a>(
        owner: OrganismId,
        patches: impl IntoIterator<Item = &'a ExperiencePatch>,
    ) -> Result<Option<Self>, ScaffoldContractError> {
        let mut examples = BTreeSet::new();
        for patch in patches
            .into_iter()
            .filter(|p| p.header().organism_id == owner)
        {
            let Some(joint) = patch.outcome().joint.as_ref() else {
                continue;
            };
            for channel in &joint.channel_outcomes {
                let Some(evidence) = channel.execution_evidence else {
                    continue;
                };
                if evidence.succeeded
                    && channel.physical.contact == PhysicalContactKind::Consumed
                    && channel.physical.energy_cost.raw() > 0.0
                    && evidence.body_inputs.nutrition > 0.0
                {
                    patch.validate_contract()?;
                    if let Some(target) = evidence.command_target {
                        examples.insert(target.raw());
                    }
                }
            }
        }
        if examples.len() < 3 {
            return Ok(None);
        }
        Ok(Some(Self {
            schema_version: 1,
            foraging_q8: (examples.len().min(8) as u8 * 3),
        }))
    }

    pub(crate) fn blend(maternal: Option<Self>, paternal: Option<Self>) -> Option<Self> {
        let sum = maternal.map_or(0, |p| p.foraging_q8) + paternal.map_or(0, |p| p.foraging_q8);
        (sum > 0).then(|| Self {
            schema_version: 1,
            foraging_q8: sum.div_ceil(2),
        })
    }

    pub fn canonical_bytes(self) -> [u8; Self::ENCODED_BYTES] {
        [self.schema_version, self.foraging_q8]
    }

    pub(crate) fn foraging_gain(self) -> f32 {
        f32::from(self.foraging_q8) / 256.0
    }
}

impl Validate for CompactDevelopmentPriorV1 {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError> {
        if self.schema_version != 1 || !(1..=Self::MAX_FORAGING_Q8).contains(&self.foraging_q8) {
            return Err(ScaffoldContractError::InvalidGeneticBounds);
        }
        Ok(())
    }
}
