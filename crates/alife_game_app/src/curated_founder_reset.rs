use std::collections::HashSet;

use alife_core::{
    Blake3Digest, BrainCapacityClass, CanonicalDigestBuilder, CreatureGenome, FoundationGeneticIdentity,
    FoundationWeightAsset, GenomeId, LineageId, OrganismId, SensorProfile, Tick, Validate, WorldEntityId,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const CURATED_FOUNDER_RESET_POLICY: &str = "curated-founder-reset:v1";
pub const CURATED_FOUNDER_SEED_DOMAIN_VERSION: &str = "curated-founder-reset-seed:v1";
pub const CURATED_FOUNDER_RECEIPT_DOMAIN_VERSION: &str = "curated-founder-reset-receipt:v1";

const CURATED_FOUNDER_SEED_DOMAIN: &[u8] = b"alife.curated-founder-reset.seed.v1";
const CURATED_FOUNDER_RECEIPT_DOMAIN: &[u8] = b"alife.curated-founder-reset.receipt.v1";

#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum CuratedFounderResetError {
    #[error("the exact curated founder reset policy is missing")]
    MissingExactPolicy,
    #[error("the curated founder reset policy is not exact: {label}")]
    PolicyMismatch { label: String },
    #[error("a required source identity is empty")]
    MissingSourceIdentity,
    #[error("the source or world seed is zero")]
    InvalidSourceSeed,
    #[error("the target population must be nonzero")]
    ZeroTargetPopulation,
    #[error("final Agent count {actual} does not equal target population {expected}")]
    AgentCountMismatch { expected: u32, actual: usize },
    #[error("a final Agent world entity ID is zero")]
    ZeroWorldEntityId,
    #[error("final Agent world entity IDs contain a duplicate")]
    DuplicateWorldEntityId,
    #[error("a final Agent organism identity is missing")]
    MissingOrganismId,
    #[error("a final Agent organism ID is zero")]
    ZeroOrganismId,
    #[error("final Agent organism IDs contain a duplicate")]
    DuplicateOrganismId,
    #[error("final population slots contain a duplicate")]
    DuplicatePopulationSlot,
    #[error("final population slots are not exactly 0..target_population")]
    PopulationSlotGap,
    #[error("a legacy genome ID was presented as a founder source")]
    LegacyGenomeSource,
    #[error("the checked Nano512 foundation identity or digest does not match")]
    FoundationMismatch,
    #[error("derived conception seeds contain a duplicate")]
    DuplicateConceptionSeed,
    #[error("a derived conception seed is zero")]
    ZeroConceptionSeed,
    #[error("derived founder genome identities contain a duplicate")]
    DuplicateGenomeId,
    #[error("a derived founder genome identity is zero")]
    ZeroGenomeId,
    #[error("derived founder lineage identities contain a duplicate")]
    DuplicateLineageId,
    #[error("a derived founder lineage identity is zero")]
    ZeroLineageId,
    #[error("serialized founder entries are not in canonical slot order")]
    NonCanonicalPopulationOrder,
    #[error("a conception seed does not match serialized provenance and identity")]
    ConceptionSeedMismatch,
    #[error("the derived founder genome failed its contract")]
    FounderGenomeContract,
    #[error("the serialized founder receipt digest is invalid")]
    ReceiptDigestMismatch,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CuratedFounderAgentInput {
    pub world_entity_id: WorldEntityId,
    pub organism_id: Option<OrganismId>,
    pub final_population_slot: u32,
    pub legacy_genome_id: Option<GenomeId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CuratedFounderResetRequest {
    pub policy_label: Option<String>,
    pub source_save_identity: String,
    pub source_save_label: String,
    pub source_save_seed: u64,
    pub world_seed: u64,
    pub restored_tick: Tick,
    pub target_population: u32,
    pub sensor_profile: SensorProfile,
    pub foundation: FoundationGeneticIdentity,
    pub foundation_content_digest: Blake3Digest,
    pub source_run_identity: String,
    pub final_agents: Vec<CuratedFounderAgentInput>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CuratedFounderPlanEntry {
    pub final_population_slot: u32,
    pub world_entity_id: WorldEntityId,
    pub organism_id: OrganismId,
    pub conception_seed: u64,
    pub genome_id: GenomeId,
    pub lineage_id: LineageId,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CuratedFounderAgentIdentity {
    pub final_population_slot: u32,
    pub world_entity_id: WorldEntityId,
    pub organism_id: OrganismId,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CuratedFounderResetReceipt {
    pub policy_label: String,
    pub source_save_identity: String,
    pub source_save_label: String,
    pub source_save_seed: u64,
    pub world_seed: u64,
    pub restored_tick: Tick,
    pub target_population: u32,
    pub seed_domain_version: String,
    pub sensor_profile: SensorProfile,
    pub foundation: FoundationGeneticIdentity,
    pub foundation_content_digest: Blake3Digest,
    pub source_run_identity: String,
    pub ordered_agent_identities: Vec<CuratedFounderAgentIdentity>,
    pub derived_conception_seeds: Vec<u64>,
    pub derived_genome_ids: Vec<GenomeId>,
    pub derived_lineage_ids: Vec<LineageId>,
    pub receipt_digest: [u64; 4],
}

#[derive(Clone, Copy)]
struct ResetHeader<'a> {
    policy_label: &'a str,
    seed_domain_version: &'a str,
    source_save_identity: &'a str,
    source_save_label: &'a str,
    source_run_identity: &'a str,
    source_save_seed: u64,
    world_seed: u64,
    restored_tick: Tick,
    target_population: u32,
    sensor_profile: SensorProfile,
    foundation: FoundationGeneticIdentity,
    foundation_content_digest: Blake3Digest,
}

impl<'a> ResetHeader<'a> {
    fn validate(&self, actual_agents: usize) -> Result<(), CuratedFounderResetError> {
        validate_policy(Some(self.policy_label))?;
        if self.seed_domain_version != CURATED_FOUNDER_SEED_DOMAIN_VERSION {
            return Err(CuratedFounderResetError::ReceiptDigestMismatch);
        }
        if self.source_save_identity.trim().is_empty()
            || self.source_save_label.trim().is_empty()
            || self.source_run_identity.trim().is_empty()
        {
            return Err(CuratedFounderResetError::MissingSourceIdentity);
        }
        if self.source_save_seed == 0 || self.world_seed == 0 {
            return Err(CuratedFounderResetError::InvalidSourceSeed);
        }
        if self.target_population == 0 {
            return Err(CuratedFounderResetError::ZeroTargetPopulation);
        }
        if actual_agents != self.target_population as usize {
            return Err(CuratedFounderResetError::AgentCountMismatch {
                expected: self.target_population,
                actual: actual_agents,
            });
        }
        validate_checked_foundation(self.sensor_profile, self.foundation, self.foundation_content_digest)
    }

    fn derive_conception_seed(&self, slot: u32, world_entity_id: WorldEntityId, organism_id: OrganismId) -> u64 {
        let mut digest = CanonicalDigestBuilder::new(CURATED_FOUNDER_SEED_DOMAIN);
        digest.write_utf8(self.policy_label);
        digest.write_utf8(self.seed_domain_version);
        digest.write_utf8(self.source_save_identity);
        digest.write_utf8(self.source_save_label);
        digest.write_utf8(self.source_run_identity);
        digest.write_u64(self.source_save_seed);
        digest.write_u64(self.world_seed);
        digest.write_u64(self.restored_tick.raw());
        digest.write_u32(self.target_population);
        digest.write_u32(slot);
        digest.write_u64(world_entity_id.raw());
        digest.write_u64(organism_id.raw());
        digest.write_u16(self.sensor_profile.raw());
        write_foundation_identity(&mut digest, self.foundation);
        digest.write_bytes(self.foundation_content_digest.bytes());
        let w = digest.finish256();
        let mixed = w[0] ^ w[1].rotate_left(17) ^ w[2].rotate_right(11) ^ w[3].rotate_left(29);
        if mixed == 0 {
            1
        } else {
            mixed
        }
    }
}

fn validate_entries(
    header: ResetHeader<'_>,
    entries: &[CuratedFounderPlanEntry],
) -> Result<(), CuratedFounderResetError> {
    use CuratedFounderResetError as E;
    header.validate(entries.len())?;
    let cap = entries.len();
    let (mut entities, mut orgs, mut slots, mut seeds, mut genomes, mut lineages) = (
        HashSet::with_capacity(cap),
        HashSet::with_capacity(cap),
        HashSet::with_capacity(cap),
        HashSet::with_capacity(cap),
        HashSet::with_capacity(cap),
        HashSet::with_capacity(cap),
    );
    for (idx, e) in entries.iter().enumerate() {
        if !slots.insert(e.final_population_slot) {
            return Err(E::DuplicatePopulationSlot);
        }
        if e.final_population_slot != idx as u32 {
            return Err(E::NonCanonicalPopulationOrder);
        }
        if !e.world_entity_id.is_valid() {
            return Err(E::ZeroWorldEntityId);
        }
        if !e.organism_id.is_valid() {
            return Err(E::ZeroOrganismId);
        }
        if !entities.insert(e.world_entity_id.raw()) {
            return Err(E::DuplicateWorldEntityId);
        }
        if !orgs.insert(e.organism_id.raw()) {
            return Err(E::DuplicateOrganismId);
        }
        if e.conception_seed == 0 {
            return Err(E::ZeroConceptionSeed);
        }
        if !seeds.insert(e.conception_seed) {
            return Err(E::DuplicateConceptionSeed);
        }
        if !e.genome_id.is_valid() {
            return Err(E::ZeroGenomeId);
        }
        if !genomes.insert(e.genome_id.raw()) {
            return Err(E::DuplicateGenomeId);
        }
        if !e.lineage_id.is_valid() {
            return Err(E::ZeroLineageId);
        }
        if !lineages.insert(e.lineage_id.raw()) {
            return Err(E::DuplicateLineageId);
        }
        if header.derive_conception_seed(e.final_population_slot, e.world_entity_id, e.organism_id) != e.conception_seed
        {
            return Err(E::ConceptionSeedMismatch);
        }
        let g = CreatureGenome::early_mammal_founder(e.conception_seed, header.foundation)
            .map_err(|_| E::FounderGenomeContract)?;
        if g.id != e.genome_id || g.lineage_id != e.lineage_id || !is_clean_founder_genome(&g) {
            return Err(E::FounderGenomeContract);
        }
    }
    Ok(())
}

fn is_clean_founder_genome(g: &CreatureGenome) -> bool {
    g.parent_genome_ids.is_empty()
        && !g.provenance.ordinary_birth
        && g.provenance.recombination.is_empty()
        && g.provenance.mutations.is_empty()
}

impl CuratedFounderResetReceipt {
    fn header(&self) -> ResetHeader<'_> {
        ResetHeader {
            policy_label: &self.policy_label,
            seed_domain_version: &self.seed_domain_version,
            source_save_identity: &self.source_save_identity,
            source_save_label: &self.source_save_label,
            source_run_identity: &self.source_run_identity,
            source_save_seed: self.source_save_seed,
            world_seed: self.world_seed,
            restored_tick: self.restored_tick,
            target_population: self.target_population,
            sensor_profile: self.sensor_profile,
            foundation: self.foundation,
            foundation_content_digest: self.foundation_content_digest,
        }
    }

    pub fn validate(&self) -> Result<(), CuratedFounderResetError> {
        if self.target_population == 0 {
            return Err(CuratedFounderResetError::ZeroTargetPopulation);
        }
        let n = self.target_population as usize;
        if self.ordered_agent_identities.len() != n
            || self.derived_conception_seeds.len() != n
            || self.derived_genome_ids.len() != n
            || self.derived_lineage_ids.len() != n
        {
            return Err(CuratedFounderResetError::AgentCountMismatch {
                expected: self.target_population,
                actual: self.ordered_agent_identities.len(),
            });
        }
        let entries: Vec<_> = (0..n)
            .map(|i| {
                let id = &self.ordered_agent_identities[i];
                CuratedFounderPlanEntry {
                    final_population_slot: id.final_population_slot,
                    world_entity_id: id.world_entity_id,
                    organism_id: id.organism_id,
                    conception_seed: self.derived_conception_seeds[i],
                    genome_id: self.derived_genome_ids[i],
                    lineage_id: self.derived_lineage_ids[i],
                }
            })
            .collect();
        validate_entries(self.header(), &entries)?;
        if self.receipt_digest == [0; 4] || self.receipt_digest != self.recompute_digest() {
            return Err(CuratedFounderResetError::ReceiptDigestMismatch);
        }
        Ok(())
    }

    fn recompute_digest(&self) -> [u64; 4] {
        let mut d = CanonicalDigestBuilder::new(CURATED_FOUNDER_RECEIPT_DOMAIN);
        d.write_utf8(&self.policy_label);
        d.write_utf8(&self.source_save_identity);
        d.write_utf8(&self.source_save_label);
        d.write_u64(self.source_save_seed);
        d.write_u64(self.world_seed);
        d.write_u64(self.restored_tick.raw());
        d.write_u32(self.target_population);
        d.write_utf8(&self.seed_domain_version);
        d.write_u16(self.sensor_profile.raw());
        write_foundation_identity(&mut d, self.foundation);
        d.write_bytes(self.foundation_content_digest.bytes());
        d.write_utf8(&self.source_run_identity);
        d.write_sequence_len(self.ordered_agent_identities.len());
        for id in &self.ordered_agent_identities {
            d.write_u32(id.final_population_slot);
            d.write_u64(id.world_entity_id.raw());
            d.write_u64(id.organism_id.raw());
        }
        d.write_sequence_len(self.derived_conception_seeds.len());
        self.derived_conception_seeds.iter().for_each(|s| d.write_u64(*s));
        d.write_sequence_len(self.derived_genome_ids.len());
        self.derived_genome_ids.iter().for_each(|g| d.write_u64(g.raw()));
        d.write_sequence_len(self.derived_lineage_ids.len());
        self.derived_lineage_ids.iter().for_each(|l| d.write_u64(l.raw()));
        let w = d.finish256();
        if w == [0; 4] {
            [1, 0, 0, 0]
        } else {
            w
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CuratedFounderPlan {
    pub policy_label: String,
    pub source_save_identity: String,
    pub source_save_label: String,
    pub source_save_seed: u64,
    pub world_seed: u64,
    pub restored_tick: Tick,
    pub target_population: u32,
    pub seed_domain_version: String,
    pub sensor_profile: SensorProfile,
    pub foundation: FoundationGeneticIdentity,
    pub foundation_content_digest: Blake3Digest,
    pub source_run_identity: String,
    pub entries: Vec<CuratedFounderPlanEntry>,
    pub receipt: CuratedFounderResetReceipt,
}

impl CuratedFounderPlan {
    pub fn validate(&self) -> Result<(), CuratedFounderResetError> {
        let header = ResetHeader {
            policy_label: &self.policy_label,
            seed_domain_version: &self.seed_domain_version,
            source_save_identity: &self.source_save_identity,
            source_save_label: &self.source_save_label,
            source_run_identity: &self.source_run_identity,
            source_save_seed: self.source_save_seed,
            world_seed: self.world_seed,
            restored_tick: self.restored_tick,
            target_population: self.target_population,
            sensor_profile: self.sensor_profile,
            foundation: self.foundation,
            foundation_content_digest: self.foundation_content_digest,
        };
        validate_entries(header, &self.entries)?;
        self.receipt.validate()?;
        let r = &self.receipt;
        let same_header = r.policy_label == self.policy_label
            && r.source_save_identity == self.source_save_identity
            && r.source_save_label == self.source_save_label
            && r.source_save_seed == self.source_save_seed
            && r.world_seed == self.world_seed
            && r.restored_tick == self.restored_tick
            && r.target_population == self.target_population
            && r.seed_domain_version == self.seed_domain_version
            && r.sensor_profile == self.sensor_profile
            && r.foundation == self.foundation
            && r.foundation_content_digest == self.foundation_content_digest
            && r.source_run_identity == self.source_run_identity
            && r.ordered_agent_identities.len() == self.entries.len();
        let same_entries = self.entries.iter().enumerate().all(|(i, e)| {
            let id = &r.ordered_agent_identities[i];
            e.final_population_slot == id.final_population_slot
                && e.world_entity_id == id.world_entity_id
                && e.organism_id == id.organism_id
                && e.conception_seed == r.derived_conception_seeds[i]
                && e.genome_id == r.derived_genome_ids[i]
                && e.lineage_id == r.derived_lineage_ids[i]
        });
        if !same_header || !same_entries {
            return Err(CuratedFounderResetError::ReceiptDigestMismatch);
        }
        Ok(())
    }
}

pub fn plan_curated_founder_reset(
    request: &CuratedFounderResetRequest,
) -> Result<CuratedFounderPlan, CuratedFounderResetError> {
    use CuratedFounderResetError as E;
    validate_policy(request.policy_label.as_deref())?;
    let header = ResetHeader {
        policy_label: CURATED_FOUNDER_RESET_POLICY,
        seed_domain_version: CURATED_FOUNDER_SEED_DOMAIN_VERSION,
        source_save_identity: &request.source_save_identity,
        source_save_label: &request.source_save_label,
        source_run_identity: &request.source_run_identity,
        source_save_seed: request.source_save_seed,
        world_seed: request.world_seed,
        restored_tick: request.restored_tick,
        target_population: request.target_population,
        sensor_profile: request.sensor_profile,
        foundation: request.foundation,
        foundation_content_digest: request.foundation_content_digest,
    };
    header.validate(request.final_agents.len())?;

    let cap = request.final_agents.len();
    let (mut entities, mut orgs, mut slots) =
        (HashSet::with_capacity(cap), HashSet::with_capacity(cap), HashSet::with_capacity(cap));
    for a in &request.final_agents {
        if a.legacy_genome_id.is_some() {
            return Err(E::LegacyGenomeSource);
        }
        if !a.world_entity_id.is_valid() {
            return Err(E::ZeroWorldEntityId);
        }
        let oid = a.organism_id.filter(|id| id.is_valid()).ok_or(E::MissingOrganismId)?;
        if !entities.insert(a.world_entity_id.raw()) {
            return Err(E::DuplicateWorldEntityId);
        }
        if !orgs.insert(oid.raw()) {
            return Err(E::DuplicateOrganismId);
        }
        if !slots.insert(a.final_population_slot) {
            return Err(E::DuplicatePopulationSlot);
        }
    }

    let mut ordered: Vec<_> = request.final_agents.iter().collect();
    ordered.sort_by_key(|a| a.final_population_slot);
    if (0..request.target_population).zip(&ordered).any(|(slot, a)| slot != a.final_population_slot) {
        return Err(E::PopulationSlotGap);
    }

    let (mut entries, mut seeds, mut genomes, mut lineages) = (
        Vec::with_capacity(cap),
        HashSet::with_capacity(cap),
        HashSet::with_capacity(cap),
        HashSet::with_capacity(cap),
    );
    for a in ordered {
        let oid = a.organism_id.expect("validated organism identity");
        let seed = header.derive_conception_seed(a.final_population_slot, a.world_entity_id, oid);
        if !seeds.insert(seed) {
            return Err(E::DuplicateConceptionSeed);
        }
        let g = CreatureGenome::early_mammal_founder(seed, request.foundation).map_err(|_| E::FounderGenomeContract)?;
        if !is_clean_founder_genome(&g) {
            return Err(E::FounderGenomeContract);
        }
        if !genomes.insert(g.id.raw()) {
            return Err(E::DuplicateGenomeId);
        }
        if !lineages.insert(g.lineage_id.raw()) {
            return Err(E::DuplicateLineageId);
        }
        entries.push(CuratedFounderPlanEntry {
            final_population_slot: a.final_population_slot,
            world_entity_id: a.world_entity_id,
            organism_id: oid,
            conception_seed: seed,
            genome_id: g.id,
            lineage_id: g.lineage_id,
        });
    }

    let mut receipt = CuratedFounderResetReceipt {
        policy_label: CURATED_FOUNDER_RESET_POLICY.to_string(),
        source_save_identity: request.source_save_identity.clone(),
        source_save_label: request.source_save_label.clone(),
        source_save_seed: request.source_save_seed,
        world_seed: request.world_seed,
        restored_tick: request.restored_tick,
        target_population: request.target_population,
        seed_domain_version: CURATED_FOUNDER_SEED_DOMAIN_VERSION.to_string(),
        sensor_profile: request.sensor_profile,
        foundation: request.foundation,
        foundation_content_digest: request.foundation_content_digest,
        source_run_identity: request.source_run_identity.clone(),
        ordered_agent_identities: entries
            .iter()
            .map(|e| CuratedFounderAgentIdentity {
                final_population_slot: e.final_population_slot,
                world_entity_id: e.world_entity_id,
                organism_id: e.organism_id,
            })
            .collect(),
        derived_conception_seeds: entries.iter().map(|e| e.conception_seed).collect(),
        derived_genome_ids: entries.iter().map(|e| e.genome_id).collect(),
        derived_lineage_ids: entries.iter().map(|e| e.lineage_id).collect(),
        receipt_digest: [0; 4],
    };
    receipt.receipt_digest = receipt.recompute_digest();
    let plan = CuratedFounderPlan {
        policy_label: receipt.policy_label.clone(),
        source_save_identity: receipt.source_save_identity.clone(),
        source_save_label: receipt.source_save_label.clone(),
        source_save_seed: receipt.source_save_seed,
        world_seed: receipt.world_seed,
        restored_tick: receipt.restored_tick,
        target_population: receipt.target_population,
        seed_domain_version: receipt.seed_domain_version.clone(),
        sensor_profile: receipt.sensor_profile,
        foundation: receipt.foundation,
        foundation_content_digest: receipt.foundation_content_digest,
        source_run_identity: receipt.source_run_identity.clone(),
        entries,
        receipt,
    };
    plan.validate()?;
    Ok(plan)
}

fn validate_policy(policy_label: Option<&str>) -> Result<(), CuratedFounderResetError> {
    match policy_label {
        None => Err(CuratedFounderResetError::MissingExactPolicy),
        Some(CURATED_FOUNDER_RESET_POLICY) => Ok(()),
        Some(l) if l.trim().is_empty() => Err(CuratedFounderResetError::MissingExactPolicy),
        Some(l) => Err(CuratedFounderResetError::PolicyMismatch { label: l.to_string() }),
    }
}

fn validate_checked_foundation(
    sensor_profile: SensorProfile,
    foundation: FoundationGeneticIdentity,
    foundation_content_digest: Blake3Digest,
) -> Result<(), CuratedFounderResetError> {
    if foundation.validate_contract().is_err() || foundation.brain_class_id != BrainCapacityClass::N512_ID {
        return Err(CuratedFounderResetError::FoundationMismatch);
    }
    let asset = FoundationWeightAsset::builtin_nano512_v1(sensor_profile)
        .map_err(|_| CuratedFounderResetError::FoundationMismatch)?;
    let m = asset.manifest();
    if foundation.foundation_id != m.foundation_id().raw()
        || u32::from(foundation.version) != m.foundation_version().raw()
        || foundation.compatibility_family_id != m.compatibility_family_id().raw()
        || foundation_content_digest != asset.digest()
    {
        return Err(CuratedFounderResetError::FoundationMismatch);
    }
    Ok(())
}

fn write_foundation_identity(d: &mut CanonicalDigestBuilder, f: FoundationGeneticIdentity) {
    d.write_u64(f.foundation_id);
    d.write_u16(f.version);
    d.write_u64(f.compatibility_family_id);
    d.write_u16(f.brain_class_id.raw());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sync_receipt(plan: &mut CuratedFounderPlan) {
        let r = &mut plan.receipt;
        r.policy_label = plan.policy_label.clone();
        r.source_save_identity = plan.source_save_identity.clone();
        r.source_save_label = plan.source_save_label.clone();
        r.source_save_seed = plan.source_save_seed;
        r.world_seed = plan.world_seed;
        r.restored_tick = plan.restored_tick;
        r.target_population = plan.target_population;
        r.seed_domain_version = plan.seed_domain_version.clone();
        r.sensor_profile = plan.sensor_profile;
        r.foundation = plan.foundation;
        r.foundation_content_digest = plan.foundation_content_digest;
        r.source_run_identity = plan.source_run_identity.clone();
        r.ordered_agent_identities = plan
            .entries
            .iter()
            .map(|e| CuratedFounderAgentIdentity {
                final_population_slot: e.final_population_slot,
                world_entity_id: e.world_entity_id,
                organism_id: e.organism_id,
            })
            .collect();
        r.derived_conception_seeds = plan.entries.iter().map(|e| e.conception_seed).collect();
        r.derived_genome_ids = plan.entries.iter().map(|e| e.genome_id).collect();
        r.derived_lineage_ids = plan.entries.iter().map(|e| e.lineage_id).collect();
        r.receipt_digest = r.recompute_digest();
    }

    #[test]
    fn serialized_plan_validation_rejects_tampered_ids_order_provenance_and_seed() {
        let profile = SensorProfile::PrivilegedAffordanceV1;
        let asset = FoundationWeightAsset::builtin_nano512_v1(profile).unwrap();
        let m = asset.manifest();
        let foundation = FoundationGeneticIdentity::new(
            m.foundation_id().raw(),
            m.foundation_version().raw() as u16,
            m.compatibility_family_id().raw(),
            BrainCapacityClass::N512_ID,
        )
        .unwrap();
        let plan = plan_curated_founder_reset(&CuratedFounderResetRequest {
            policy_label: Some(CURATED_FOUNDER_RESET_POLICY.to_string()),
            source_save_identity: "save:portable-p34-2026-08-08".to_string(),
            source_save_label: "P34 restored final population".to_string(),
            source_save_seed: 0x1111_2222_3333_4444,
            world_seed: 0x5555_6666_7777_8888,
            restored_tick: Tick::new(42_000),
            target_population: 3,
            sensor_profile: profile,
            foundation,
            foundation_content_digest: asset.digest(),
            source_run_identity: "run:portable-p34-2026-08-08".to_string(),
            final_agents: (0..3)
                .map(|i| CuratedFounderAgentInput {
                    world_entity_id: WorldEntityId(101 + i as u64),
                    organism_id: Some(OrganismId(201 + i as u64)),
                    final_population_slot: i,
                    legacy_genome_id: None,
                })
                .collect(),
        })
        .unwrap();
        let json = serde_json::to_string(&plan).unwrap();
        let assert_tamper = |mutate: &dyn Fn(&mut CuratedFounderPlan)| {
            let mut p: CuratedFounderPlan = serde_json::from_str(&json).unwrap();
            mutate(&mut p);
            sync_receipt(&mut p);
            assert!(p.validate().is_err());
        };
        assert_tamper(&|p| p.entries[0].world_entity_id = WorldEntityId(0));
        assert_tamper(&|p| p.entries[0].organism_id = OrganismId(0));
        assert_tamper(&|p| p.entries[1].genome_id = p.entries[0].genome_id);
        assert_tamper(&|p| p.entries[1].lineage_id = p.entries[0].lineage_id);
        assert_tamper(&|p| p.entries.swap(0, 1));
        assert_tamper(&|p| p.source_save_seed += 1);
        assert_tamper(&|p| p.entries[0].world_entity_id = WorldEntityId(9_999));
        assert_tamper(&|p| {
            let s = p.entries[0].conception_seed.wrapping_add(1).max(1);
            let g = CreatureGenome::early_mammal_founder(s, p.foundation).unwrap();
            p.entries[0].conception_seed = s;
            p.entries[0].genome_id = g.id;
            p.entries[0].lineage_id = g.lineage_id;
        });
    }
}
