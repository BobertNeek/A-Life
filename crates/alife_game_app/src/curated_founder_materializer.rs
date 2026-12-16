use crate::{CuratedFounderPlan, CuratedFounderPlanEntry, CuratedFounderResetError, CuratedFounderResetReceipt};
use alife_core::{
    BiochemistryState, BrainCapacityClass, CreatureGenome, CreaturePhenotype, FoundationWeightAsset,
    N512FounderFoundationProjection, ScaffoldContractError, Validate,
};
use thiserror::Error;

#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CuratedFounderBundleIdentity {
    pub(crate) plan_receipt: CuratedFounderResetReceipt,
}

#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CuratedFounderBundleEntry {
    pub(crate) plan_entry: CuratedFounderPlanEntry,
    pub(crate) genome: CreatureGenome,
    pub(crate) phenotype: CreaturePhenotype,
    pub(crate) biochemistry: BiochemistryState,
    pub(crate) projection: N512FounderFoundationProjection,
}

#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CuratedFounderBundle {
    pub(crate) identity: CuratedFounderBundleIdentity,
    pub(crate) entries: Vec<CuratedFounderBundleEntry>,
}

#[allow(dead_code)]
#[derive(Debug, Error, PartialEq, Eq)]
pub(crate) enum CuratedFounderMaterializationError {
    #[error("curated founder plan validation failed: {0}")]
    Plan(#[from] CuratedFounderResetError),
    #[error("curated founder core validation failed: {0}")]
    Core(#[from] ScaffoldContractError),
    #[error("curated founder materialization mismatch at {slot:?}: {field}")]
    Mismatch { slot: Option<u32>, field: &'static str },
}

fn check(ok: bool, slot: Option<u32>, field: &'static str) -> Result<(), CuratedFounderMaterializationError> {
    if ok {
        Ok(())
    } else {
        Err(CuratedFounderMaterializationError::Mismatch { slot, field })
    }
}

#[allow(dead_code)]
pub(crate) fn materialize_curated_founder_bundle(
    plan: &CuratedFounderPlan,
) -> Result<CuratedFounderBundle, CuratedFounderMaterializationError> {
    plan.validate()?;
    let foundation_asset = FoundationWeightAsset::builtin_nano512_v1(plan.sensor_profile)?;
    let fm = foundation_asset.manifest();
    check(
        plan.foundation.brain_class_id == BrainCapacityClass::N512_ID
            && plan.foundation.foundation_id == fm.foundation_id().raw()
            && u32::from(plan.foundation.version) == fm.foundation_version().raw()
            && plan.foundation.compatibility_family_id == fm.compatibility_family_id().raw()
            && plan.foundation_content_digest == foundation_asset.digest(),
        None,
        "checked Nano512 foundation asset",
    )?;

    let mut entries = Vec::with_capacity(plan.entries.len());
    for plan_entry in &plan.entries {
        let slot = Some(plan_entry.final_population_slot);
        let genome = CreatureGenome::early_mammal_founder(plan_entry.conception_seed, plan.foundation)?;
        check(
            genome.id == plan_entry.genome_id
                && genome.lineage_id == plan_entry.lineage_id
                && genome.conception_seed == plan_entry.conception_seed
                && genome.foundation == plan.foundation
                && genome.parent_genome_ids.is_empty()
                && !genome.provenance.ordinary_birth
                && genome.provenance.recombination.is_empty()
                && genome.provenance.mutations.is_empty(),
            slot,
            "re-derived founder genome",
        )?;
        genome.validate_contract()?;

        let phenotype = genome.express()?;
        check(
            phenotype.source_genome_id == genome.id
                && phenotype.lineage_id == genome.lineage_id
                && phenotype.foundation == genome.foundation
                && phenotype.genetic_provenance == genome.provenance
                && phenotype.brain_genome.id == genome.id
                && phenotype.brain_genome.lineage_id == Some(genome.lineage_id)
                && phenotype.brain_genome.parent_genome_ids == genome.parent_genome_ids,
            slot,
            "expressed founder phenotype",
        )?;

        let projection = N512FounderFoundationProjection::compile(&phenotype, plan.sensor_profile, &foundation_asset)?;
        check(
            projection.source_genome_id() == plan_entry.genome_id
                && projection.lineage_id() == plan_entry.lineage_id
                && projection.foundation() == &plan.foundation
                && projection.sensor_profile() == plan.sensor_profile
                && projection.foundation_asset_digest() == plan.foundation_content_digest
                && projection.source_brain_genome() == &phenotype.brain_genome
                && projection.genetic_provenance() == &phenotype.genetic_provenance
                && projection.receipt().source_genome_id() == phenotype.source_genome_id
                && projection.receipt().lineage_id() == phenotype.lineage_id,
            slot,
            "Nano512 founder projection",
        )?;
        projection.receipt().validate_against_projection(&projection)?;
        projection.validate()?;

        // Founders are born at the restored world tick, regardless of how old the world is.
        let biochemistry = BiochemistryState::new_with_age(&phenotype, plan.restored_tick, alife_core::Tick::ZERO)?;
        check(
            biochemistry.source_genome_id == plan_entry.genome_id
                && biochemistry.tick == plan.restored_tick
                && biochemistry.homeostasis.tick == plan.restored_tick,
            slot,
            "fresh founder biochemistry",
        )?;
        biochemistry.validate_against(&phenotype)?;

        entries.push(CuratedFounderBundleEntry {
            plan_entry: *plan_entry,
            genome,
            phenotype,
            biochemistry,
            projection,
        });
    }

    Ok(CuratedFounderBundle { identity: CuratedFounderBundleIdentity { plan_receipt: plan.receipt.clone() }, entries })
}
