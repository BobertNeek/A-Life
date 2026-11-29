//! Native breeding controls and durable population observations for Qualia.
use alife_archive::LineageLibraryConfig;
use alife_core::{
    ArchiveLearnedCapturePolicy, CreatureGenome, FoundationWeightAsset, OrganismId,
    PhenotypeCompiler, ScaffoldContractError, Tick, TrainingStageManifest,
};
use alife_world::{
    AssistanceProvenance, FoundationProvenance, Habitat, HabitatActor, HabitatAuthorityKind,
    HabitatBreedingKind, HabitatBreedingRequest, HabitatId, HabitatMode, HabitatTransferProvenance,
    HabitatTransferRequest, HeadlessWorld, PortableSaveFile, PossessionProvenance,
    QuarantineProvenance, SelectionExposureProvenance,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;

use super::Result;
use crate::{GameAppShellError, gpu_live_runtime::GpuLiveBrainRuntime};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Founder {
    pub seed: u64,
    #[serde(default)]
    pub distinct_dependency: bool,
    #[serde(default)]
    pub learned_developmental_prior: bool,
    pub standing_variation: Option<[f32; 3]>,
}

pub(super) fn founder_for(source: &CreatureGenome, spec: &Founder) -> Result<CreatureGenome> {
    let mut genome = CreatureGenome::early_mammal_founder(spec.seed, source.foundation)?;
    if let Some([injury_resistance, turnover_log2, hue]) = spec.standing_variation {
        use alife_core::ContinuousLocus;
        genome.body.injury_resistance =
            ContinuousLocus::mean(injury_resistance, injury_resistance)?;
        genome.body.metabolic_turnover_log2 =
            ContinuousLocus::with_bounds(turnover_log2, turnover_log2, -10.0, 0.0, 0.5)?;
        genome.body.appearance_hue = ContinuousLocus::mean(hue, hue)?;
    }
    let Some(asset) = source.n2048_foundation_candidate.as_ref() else {
        return Err(
            "independent Qualia founder requires a saved N2048 foundation dependency".into(),
        );
    };
    let asset = if spec.distinct_dependency {
        // Hold the actual genetic weights fixed and change the explicit stage
        // dependency. Each parent remains independently admissible.
        let expressed = genome.express()?;
        let development = expressed.development_state_at(Tick::ZERO)?;
        let (brain, _) = PhenotypeCompiler::compile_n2048_foundation_candidate(
            expressed.brain_genome,
            development,
            asset.clone(),
        )?;
        FoundationWeightAsset::from_trained_weights(
            &brain,
            asset.weights().to_vec(),
            TrainingStageManifest::new(u32::try_from(spec.seed)?, 1, 1),
        )?
    } else {
        asset.clone()
    };
    Ok(genome.with_n2048_foundation_candidate(asset)?)
}

fn acquire_managed_habitat(
    world: &mut HeadlessWorld,
    parents: [OrganismId; 2],
) -> Result<HabitatId> {
    let mut authority = world.habitat_authority().clone();
    let id = authority
        .habitats()
        .last()
        .ok_or("missing habitat")?
        .id
        .raw();
    let managed = id
        .checked_add(1)
        .and_then(HabitatId::new)
        .ok_or("habitat id exhausted")?;
    authority.register_habitat(Habitat::new(
        managed,
        "Qualia managed cohort",
        HabitatMode::Managed,
    )?)?;
    for organism_id in parents {
        let record = world
            .organism_registry()
            .get(organism_id)
            .ok_or("managed parent absent")?;
        let expected_prior_habitat_id = authority
            .membership(organism_id)
            .ok_or("managed parent lacks original membership")?
            .habitat_id;
        authority.transfer(HabitatTransferRequest {
            organism_id,
            expected_prior_habitat_id,
            new_habitat_id: managed,
            tick: world.tick(),
            provenance: HabitatTransferProvenance {
                actor: Some(HabitatActor::WorldAuthority),
                authority: Some(HabitatAuthorityKind::ManagedController),
                quarantine: Some(QuarantineProvenance::NotRequired),
                assistance: Some(AssistanceProvenance::Unassisted),
                foundation: Some(
                    record
                        .genome()
                        .n2048_foundation_candidate
                        .as_ref()
                        .map_or(FoundationProvenance::Unknown, |asset| {
                            FoundationProvenance::Known(asset.manifest().foundation_id())
                        }),
                ),
                possession: Some(PossessionProvenance::NotPossessed),
                selection_exposure: Some(SelectionExposureProvenance::Unexposed),
            },
        })?;
    }
    world.replace_habitat_authority(authority)?;
    Ok(managed)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Cross {
    pub peer_label: String,
    pub peer_is_first: bool,
}

pub(super) fn cross(
    runtime: &mut GpuLiveBrainRuntime,
    root: &Path,
    focal: OrganismId,
    spec: &Cross,
) -> Result<Value> {
    let world = runtime.world();
    let peer_entity = world
        .entity_id(&spec.peer_label)
        .ok_or("breeding peer not present")?;
    let peer = world
        .organism_registry()
        .get_by_world_entity_id(peer_entity)
        .filter(|resident| resident.lifecycle().is_alive())
        .ok_or("breeding peer not alive")?
        .organism_id();
    if focal == peer {
        return Err("two distinct resident parents are required".into());
    }
    let parents = if spec.peer_is_first {
        [peer, focal]
    } else {
        [focal, peer]
    };
    let parent_genomes =
        parents.map(|id| world.organism_registry().get(id).unwrap().genome().clone());
    let habitat = acquire_managed_habitat(runtime.world_mut(), parents)?;
    runtime.attach_lineage_archive(
        LineageLibraryConfig::profile_default(root),
        ArchiveLearnedCapturePolicy::GeneticOnly,
    )?;
    let world = runtime.world();
    let receipt = world
        .habitat_authority()
        .authorize_breeding(HabitatBreedingRequest {
            habitat_id: habitat,
            first_parent: parents[0],
            second_parent: parents[1],
            kind: HabitatBreedingKind::Explicit,
            actor: HabitatActor::WorldAuthority,
            tick: world.tick(),
        })?;
    let prior_count = world.organism_registry().iter().count();
    let result = runtime.execute_managed_breed(receipt.clone());
    let world = runtime.world();
    let outcome = match result {
        Ok(id) => {
            let child = world
                .organism_registry()
                .get(id)
                .ok_or("native cross child missing")?;
            let ancestry = parent_genomes.each_ref().map(|genome| genome.id);
            let genome = child.genome();
            let independently_derived = CreatureGenome::reproduce(
                &parent_genomes[0],
                &parent_genomes[1],
                genome.conception_seed,
            )?;
            if !genome.provenance.ordinary_birth
                || genome.parent_genome_ids != ancestry
                || &independently_derived != genome
                || world.organism_registry().iter().count() != prior_count + 1
            {
                return Err("native cross failed exact ancestry derivation".into());
            }
            json!({"organism":id, "entity":child.world_entity_id(), "genome":genome.id,
                "birth":child.birth_tick(), "parents":ancestry, "lineage":genome.lineage_id,
                "derived":true, "recombination":genome.provenance.recombination,
                "foundation":genome.n2048_foundation_candidate.as_ref().map(FoundationWeightAsset::digest),
                "archive_birth":runtime.archive_birth_manifest(id).ok_or("cross was not committed to lineage archive")?})
        }
        Err(GameAppShellError::Core(ScaffoldContractError::IncompatibleGeneticClass))
            if world.organism_registry().iter().count() == prior_count =>
        {
            json!({"rejected":"incompatible_genetic_class"})
        }
        Err(error) => return Err(error.into()),
    };
    Ok(
        json!({"authority":receipt,"parents":parents, "dependencies":parent_genomes.each_ref().map(|g|
        g.n2048_foundation_candidate.as_ref().map(FoundationWeightAsset::digest)),"outcome":outcome}),
    )
}

pub(super) fn census(save: &PortableSaveFile) -> Vec<Value> {
    save.creatures
        .iter()
        .map(|creature| {
            json!({
                "id":creature.organism_id, "genome":creature.genome_id,
                "class":creature.brain_class, "development_tick":creature.development_tick,
                "dependencies":creature.composite_genetics,
                "gpu_checkpoint_present":creature.gpu_brain.is_some(),
                "lifetime_asset":creature.lifetime_state_asset,
            })
        })
        .collect()
}

pub(super) fn attach_genetic_archive(runtime: &mut GpuLiveBrainRuntime, root: &Path) -> Result<()> {
    runtime.attach_lineage_archive(
        LineageLibraryConfig::profile_default(root),
        ArchiveLearnedCapturePolicy::GeneticOnly,
    )?;
    Ok(())
}

pub(super) fn lineage_census(world: &HeadlessWorld) -> Vec<Value> {
    world
        .organism_registry()
        .iter()
        .map(|resident| {
            let genome = resident.genome();
            let body = &resident.phenotype().body;
            let habitat = world.habitat_authority().membership(resident.organism_id());
            json!({"id": resident.organism_id(), "genome": genome.id, "lineage": genome.lineage_id,
                "parents": genome.parent_genome_ids, "birth": resident.birth_tick(),
                "alive":resident.lifecycle().is_alive(), "habitat":habitat.map(|h| h.habitat_id),
                "neutral_hue":body.appearance_hue, "tolerance":body.temperature_tolerance,
                "injury_resistance":body.injury_resistance, "turnover":body.metabolic_turnover,
                "ordinary_birth":genome.provenance.ordinary_birth,
            })
        })
        .collect()
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum SimulatedBody {
    ShortStride,
    BroadStance,
}

pub(super) fn replace_body(
    world: &mut HeadlessWorld,
    body_entity: alife_core::WorldEntityId,
    profile: &SimulatedBody,
) -> Result<Value> {
    use alife_core::{EffectorCapability, SensorCapability};

    let record = world
        .organism_registry()
        .get_by_world_entity_id(body_entity)
        .ok_or("simulated embodiment has no live resident")?;
    let id = record.organism_id();
    let before = record.embodiment().clone();
    let mut after = before.clone();
    let (tag, vision, translation, rotation, reach, body_schema) = match profile {
        SimulatedBody::ShortStride => (0x5143_A120, -0.32, -0.46, 0.28, -0.20, -0.48),
        SimulatedBody::BroadStance => (0x5143_B114, 0.22, -0.16, -0.40, 0.22, 0.52),
    };
    let sensors = before
        .sensors()
        .iter()
        .flat_map(|port| {
            let calibrated = if port.capability == SensorCapability::Vision {
                vision
            } else {
                0.0
            };
            std::iter::repeat_n(calibrated, usize::from(port.value_lanes))
        })
        .collect();
    let effectors = before
        .effectors()
        .iter()
        .flat_map(|port| {
            let calibration = match port.capability {
                EffectorCapability::Translation => translation,
                EffectorCapability::Rotation => rotation,
                EffectorCapability::Manipulation => reach,
                _ => 0.0,
            };
            std::iter::repeat_n(calibration, usize::from(port.command_lanes))
        })
        .collect();
    after.bind_simulated_adapter(
        tag,
        world.tick(),
        sensors,
        effectors,
        vec![body_schema; before.body_schema().len()],
    )?;
    world.bind_simulated_embodiment(id, after.clone())?;
    Ok(json!({"resident":id, "before":before, "after":after}))
}
