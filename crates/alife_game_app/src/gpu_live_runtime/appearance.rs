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

#[cfg(test)]
mod tests {
    use super::*;
    use alife_core::{
        BrainCapacityClass, BrainScaleTier, CreatureGenome, FoundationGeneticIdentity, HomeostaticSnapshot, Tick,
        WorldEntityId,
    };
    use alife_world::persistence::{CreatureMindSaveSummary, LearningTraceSaveSummary, WeightLayerSaveSummary};

    fn record(raw: u64, genome: CreatureGenome) -> WorldOrganismRecord {
        let p = genome.express().unwrap();
        WorldOrganismRecord::newborn(OrganismId(raw), WorldEntityId(raw + 100), genome, p, Tick::ZERO).unwrap()
    }
    fn founder(raw: u64) -> WorldOrganismRecord {
        record(
            raw,
            CreatureGenome::early_mammal_founder(
                0xE10_3100 + raw,
                FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
            )
            .unwrap(),
        )
    }
    fn child(raw: u64, a: &WorldOrganismRecord, b: &WorldOrganismRecord) -> WorldOrganismRecord {
        record(raw, CreatureGenome::reproduce(a.genome(), b.genome(), raw + 1_000).unwrap())
    }
    fn saved(rec: &WorldOrganismRecord, seed: u64) -> CreatureSaveState {
        CreatureSaveState {
            organism_id: rec.organism_id(),
            genome_id: rec.genome().id,
            brain_class: BrainScaleTier::Nano512,
            development_tick: Tick(3),
            appearance: CreatureAppearanceGenome::founder_for_species(2, seed),
            mind: CreatureMindSaveSummary {
                tick: Tick(3),
                homeostasis: HomeostaticSnapshot::baseline(Tick(3)),
                memory_record_count: 2,
                memory_source_ids: Vec::new(),
                concept_count: 1,
                edge_count: 0,
                simplex_count: 0,
                unresolved_gap_count: 0,
                sleep_state_label: "awake".into(),
                diagnostics: vec!["retained learning sentinel".into()],
            },
            weights: WeightLayerSaveSummary {
                generated_weight_asset_id: None,
                genetic_fixed_digest: "fnv1a64:0000000000000001".into(),
                genetic_layer_mutable: false,
                lifetime_consolidated_entries: 3,
                h_operational_entries: 1,
                h_shadow_entries: 1,
            },
            learning: LearningTraceSaveSummary {
                lifetime_learning_enabled: true,
                lamarckian_mode_enabled: false,
                last_consolidated_tick: Some(Tick(2)),
            },
            composite_genetics: None,
            lifetime_state_asset: None,
            gpu_brain: None,
        }
    }
    fn appearance(c: &CreatureAppearanceCache, r: &WorldOrganismRecord) -> CreatureAppearanceGenome {
        c.get(r.organism_id(), r.genome().id).unwrap()
    }

    #[test]
    fn file_reload_keeps_exact_appearance_and_all_saved_learning_summaries() {
        let (a, b) = (founder(1), founder(2));
        let ch = child(3, &a, &b);
        let records = [&a, &b, &ch];
        let before_records = serde_json::to_vec(&records).unwrap();
        let mut saves = vec![saved(&a, 10), saved(&b, 20)];
        let mut cache = CreatureAppearanceCache::default();
        cache.seed_saved(&saves).unwrap();
        cache.admit(&ch).unwrap();
        let mut ch_save = saved(&ch, 30);
        ch_save.appearance = appearance(&cache, &ch);
        saves.push(ch_save);
        let before = serde_json::to_vec(&saves).unwrap();
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("alife-appearance-learning-{}-{nonce}.json", std::process::id()));
        std::fs::write(&path, &before).unwrap();
        let reopened: Vec<CreatureSaveState> = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        std::fs::remove_file(path).unwrap();
        let mut restored = CreatureAppearanceCache::default();
        restored.seed_saved(&reopened).unwrap();
        for (rec, exp) in records.into_iter().zip(&saves) {
            restored.admit(rec).unwrap();
            assert_eq!(appearance(&restored, rec), exp.appearance);
        }
        assert_eq!(
            (
                reopened[2].mind.memory_record_count,
                reopened[2].weights.lifetime_consolidated_entries,
                reopened[2].learning.last_consolidated_tick
            ),
            (2, 3, Some(Tick(2)))
        );
        assert_eq!(serde_json::to_vec(&reopened).unwrap(), before);
        assert_eq!(serde_json::to_vec(&records).unwrap(), before_records);
    }

    #[test]
    fn identity_rebound_is_rejected_and_saved_batch_failure_is_atomic() {
        let (orig, other) = (founder(1), founder(3));
        let rep = record(1, founder(2).genome().clone());
        let save = saved(&orig, 11);
        let mut cache = CreatureAppearanceCache::default();
        cache.seed_saved(std::slice::from_ref(&save)).unwrap();
        assert_eq!(cache.get(orig.organism_id(), rep.genome().id), None);
        assert!(matches!(cache.admit(&rep), Err(ScaffoldContractError::BrainOwnershipMismatch)));
        assert!(matches!(
            cache.seed_saved(&[saved(&other, 13), saved(&rep, 12)]),
            Err(ScaffoldContractError::BrainOwnershipMismatch)
        ));
        assert_eq!(appearance(&cache, &orig), save.appearance);
        assert_eq!(cache.get(other.organism_id(), other.genome().id), None);
    }

    #[test]
    fn offspring_survive_parent_retirement_and_pass_cosmetics_to_the_next_generation() {
        let (a, b, mate) = (founder(1), founder(2), founder(3));
        let ch = child(4, &a, &b);
        let gc = child(5, &ch, &mate);
        let parents = [saved(&a, 10), saved(&b, 20), saved(&mate, 30)];
        let exp_ch = CreatureAppearanceGenome::offspring_from_parents(
            parents[0].appearance,
            parents[1].appearance,
            ch.genome().conception_seed,
        )
        .with_body_phenotype(&ch.phenotype().body);
        let exp_gc = CreatureAppearanceGenome::offspring_from_parents(
            exp_ch,
            parents[2].appearance,
            gc.genome().conception_seed,
        )
        .with_body_phenotype(&gc.phenotype().body);
        let mut cache = CreatureAppearanceCache::default();
        cache.seed_saved(&parents).unwrap();
        cache.admit(&ch).unwrap();
        cache.retain_organisms(&BTreeSet::from([3, 4]));
        cache.admit(&ch).unwrap();
        assert_eq!((appearance(&cache, &ch), cache.entries.len()), (exp_ch, 2));
        cache.admit(&gc).unwrap();
        cache.retain_organisms(&BTreeSet::from([5]));
        assert_eq!((appearance(&cache, &gc), cache.entries.len()), (exp_gc, 1));
    }
}
