//! Small cosmetic state shared by live presentation and checkpoint summaries.
use std::collections::{BTreeMap, BTreeSet};

use alife_core::{GenomeId, OrganismId, ScaffoldContractError};
use alife_world::{persistence::CreatureSaveState, CreatureAppearanceGenome, WorldOrganismRecord};

#[cfg(feature = "bevy-app")]
impl super::GpuLiveBrainRuntime {
    /// Read only the speaker's saved associations. The population-wide mask is
    /// for allocating codes and says nothing about an individual's vocabulary.
    pub(crate) fn speech_grounding_for_presentation(
        &self,
        speaker: OrganismId,
    ) -> Option<&alife_core::LanguageGroundingLedger> {
        self.residents.get(&speaker.raw()).map(|resident| &resident.language_grounding)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CachedAppearance {
    genome_id: GenomeId,
    appearance: CreatureAppearanceGenome,
}

#[derive(Default)]
pub(super) struct CreatureAppearanceCache {
    entries: BTreeMap<u64, CachedAppearance>,
}

impl CreatureAppearanceCache {
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(super) fn seed_saved(&mut self, creatures: &[CreatureSaveState]) -> Result<(), ScaffoldContractError> {
        let mut seeded = BTreeMap::new();
        for c in creatures {
            let raw = c.organism_id.raw();
            let entry = CachedAppearance { genome_id: c.genome_id, appearance: c.appearance };
            if self.entries.get(&raw).is_some_and(|e| e.genome_id != c.genome_id)
                || seeded.insert(raw, entry).is_some_and(|e| e != entry)
            {
                return Err(ScaffoldContractError::BrainOwnershipMismatch);
            }
        }
        self.entries.extend(seeded);
        Ok(())
    }

    pub(super) fn get(&self, organism_id: OrganismId, genome_id: GenomeId) -> Option<CreatureAppearanceGenome> {
        self.entries.get(&organism_id.raw()).filter(|e| e.genome_id == genome_id).map(|e| e.appearance)
    }

    pub(super) fn admit(&mut self, record: &WorldOrganismRecord) -> Result<(), ScaffoldContractError> {
        let genome = record.genome();
        let raw = record.organism_id().raw();
        if let Some(existing) = self.entries.get(&raw) {
            return if existing.genome_id == genome.id {
                Ok(())
            } else {
                Err(ScaffoldContractError::BrainOwnershipMismatch)
            };
        }
        let appearance = if let Some(a) = record.birth_appearance() {
            a
        } else {
            let parent = |id: Option<&GenomeId>| {
                id.and_then(|gid| self.entries.values().find(|e| e.genome_id == *gid).map(|e| e.appearance))
            };
            match (parent(genome.parent_genome_ids.first()), parent(genome.parent_genome_ids.get(1))) {
                (Some(a), Some(b)) => CreatureAppearanceGenome::offspring_from_parents(a, b, genome.conception_seed),
                _ => CreatureAppearanceGenome::founder_for_species(raw.saturating_sub(1) as u8, genome.conception_seed),
            }
            .with_body_phenotype(&record.phenotype().body)
        };
        self.entries.insert(raw, CachedAppearance { genome_id: genome.id, appearance });
        Ok(())
    }

    pub(super) fn retain_organisms(&mut self, live_ids: &BTreeSet<u64>) {
        self.entries.retain(|raw, _| live_ids.contains(raw));
    }
}

