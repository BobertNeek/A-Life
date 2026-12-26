//! Opt-in, detached N2048 → N4096 research transport. No world, save
//! importer, production foundation registration, device or promotion path.
mod banks;
mod fixture;
mod mask;
mod probe;
#[cfg(test)]
mod tests;

use alife_core::{
    dendritic::InheritedNeuralWiring, BrainCapacityClass, BrainPhenotype, PhenotypeCompiler, PhenotypeCompilerInputs,
    PhenotypeGrowthMigration,
};
use alife_gpu_backend::{GpuLiveTopologyCheckpointV1, GpuV11CausalState, GpuV11Checkpoint};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{FoundationTrainerCheckpoint, StageTrainableMask};
pub use banks::SealedBrain;
use banks::{scattered, Layout};
pub use fixture::rich_fixture;
pub use mask::{FrameworkMask, ProtectedEdit};
pub use probe::ProbeReport;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub const SOURCE_SCHEMA: &str = "qualia.n2048_research_source.v1";

fn ensure(ok: bool, error: &'static str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(error.into())
    }
}

pub fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchSource {
    pub schema: String,
    pub compiler_inputs: PhenotypeCompilerInputs,
    /// Optional separate germline as in the certified founder package. An
    /// expressed v11 checkpoint can have additional acquired connections.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_inherited_wiring: Option<InheritedNeuralWiring>,
    pub v11_checkpoint: GpuV11Checkpoint,
    pub framework_mask: Option<FrameworkMask>,
    pub sealed_brain: Option<SealedBrain>,
    pub trainer_checkpoint: Option<FoundationTrainerCheckpoint>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchGrowth {
    pub schema: String,
    pub source_sha256: String,
    pub source_foundation_digest: alife_core::Blake3Digest,
    pub source_plan_digest: [u64; 4],
    pub target_plan_digest: [u64; 4],
    pub migration: PhenotypeGrowthMigration,
    pub v11_checkpoint: GpuV11Checkpoint,
    pub sealed_brain: Option<SealedBrain>,
    pub trainer_checkpoint: Option<FoundationTrainerCheckpoint>,
    pub probe: ProbeReport,
    pub optimizer_probe: Option<ProbeReport>,
}

pub struct Bundle {
    pub growth: ResearchGrowth,
    pub carried_wiring: Option<InheritedNeuralWiring>,
    pub carried_mask: Option<FrameworkMask>,
    pub cumulative_mask: FrameworkMask,
}

/// The certified source is a germline. Its separate inherited wiring is not
/// present in compiler-inputs.json. Do not synthesize lifetime state for it.
pub fn r86_source() -> Result<ResearchSource> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/founders/standard-n2048-r86");
    let input = std::fs::read(root.join("compiler-inputs.json"))?;
    let wiring = std::fs::read(root.join("inherited-wiring.json"))?;
    ensure(
        sha256(&input) == "8e518ec33622be7562052d2ecc6b174a13ed8043760616049b4f465429ab7d8d"
            && sha256(&wiring) == "64b5ec1219e8bd063cda7e85b51a6e2ed82e251d606af7c98e164a07b9e64960",
        "R86 compiler inputs or wiring differ from the certified files",
    )?;
    let compiler_inputs: PhenotypeCompilerInputs = serde_json::from_slice(&input)?;
    let p = PhenotypeCompiler::compile_validated(&compiler_inputs, &BrainCapacityClass::n2048())?;
    let wiring: InheritedNeuralWiring = serde_json::from_slice(&wiring)?;
    wiring.validate(p.brain_class_id(), p.cognitive_architecture().dendritic_branch_capacity())?;
    let v11_checkpoint = GpuV11CausalState::from_germline(
        &p,
        wiring.dendritic_branches.clone(),
        wiring.vnext_config,
        wiring.vnext_sparse_edges.clone(),
    )?
    .checkpoint();
    Ok(ResearchSource {
        schema: SOURCE_SCHEMA.into(),
        compiler_inputs,
        external_inherited_wiring: Some(wiring),
        v11_checkpoint,
        framework_mask: None,
        sealed_brain: None,
        trainer_checkpoint: None,
    })
}

impl ResearchSource {
    /// Refuse fields discarded by a permissive legacy decoder, including
    /// unknown nested vNext switches. Accept omitted legacy defaults.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let source: Self = serde_json::from_slice(bytes)?;
        check_fields(&serde_json::from_slice(bytes)?, &serde_json::to_value(&source)?)?;
        ensure(source.schema == SOURCE_SCHEMA, "unsupported research source")?;
        Ok(source)
    }

    pub fn migrate(&self) -> Result<Bundle> {
        ensure(self.schema == SOURCE_SCHEMA, "unsupported research source")?;
        let source = PhenotypeCompiler::compile_validated(&self.compiler_inputs, &BrainCapacityClass::n2048())?;
        let asset = self.compiler_inputs.n2048_candidate_asset().ok_or("an exact N2048 candidate is required")?;
        asset.validate_against(&source)?;
        ensure(
            asset
                .weights()
                .iter()
                .map(|x| x.to_bits())
                .eq(source.synapses().iter().map(|s| s.genetic_weight().to_bits())),
            "source foundation differs from the compiled phenotype",
        )?;
        let migration = PhenotypeGrowthMigration::compile_n2048_to_n4096(&source, &self.compiler_inputs)?;
        let p = &migration.phenotype;
        let carried_wiring = if let Some(w) = &self.external_inherited_wiring {
            ensure(source.cognitive_architecture().inherited_wiring().is_none(), "two inherited wiring templates")?;
            w.validate(source.brain_class_id(), source.cognitive_architecture().dendritic_branch_capacity())?;
            let mapped = alife_core::N4096ResearchLayoutV1::transport_wiring(
                &migration.receipt.source_to_target_neurons,
                &w.dendritic_branches,
                w.vnext_config,
                &w.vnext_sparse_edges,
            )?;
            mapped.validate(p.brain_class_id(), p.cognitive_architecture().dendritic_branch_capacity())?;
            Some(mapped)
        } else {
            None
        };
        let v11_checkpoint = self
            .v11_checkpoint
            .transport_growth_topology(&migration.receipt.source_to_target_neurons, p.neuron_count())?;
        let old = Layout::new(
            &source,
            GpuLiveTopologyCheckpointV1::recompile_for_phenotype(&source, self.v11_checkpoint.clone())?,
        )?;
        let new = Layout::new(p, GpuLiveTopologyCheckpointV1::recompile_n4096_research(p, v11_checkpoint.clone())?)?;
        let sealed_brain = self.sealed_brain.as_ref().map(|s| old.transport(s, &new, &migration)).transpose()?;
        let trainer_checkpoint = self
            .trainer_checkpoint
            .as_ref()
            .map(|cp| transport_optimizer(cp, &source, asset.digest(), &migration))
            .transpose()?;
        let carried_mask = self.framework_mask.as_ref().map(|m| m.remap(&source, &migration)).transpose()?;
        let cumulative_mask = carried_mask.as_ref().unwrap_or(&FrameworkMask::empty()).cumulative(&migration)?;
        // Runtime banks add to foundation weights. An offline optimizer is a
        // distinct policy. Never combine its weights with those runtime deltas.
        let before = probe::evaluate(&old, self.sealed_brain.as_ref(), None)?;
        let after = probe::evaluate(&new, sealed_brain.as_ref(), None)?;
        let probe = probe::compare(&before, &after, &migration.receipt)?;
        let optimizer_probe = if let (Some(a), Some(b)) = (&self.trainer_checkpoint, &trainer_checkpoint) {
            let before = probe::evaluate(&old, None, Some(a))?;
            let after = probe::evaluate(&new, None, Some(b))?;
            Some(probe::compare(&before, &after, &migration.receipt)?)
        } else {
            None
        };
        let growth = ResearchGrowth {
            schema: "qualia.n4096_research_growth.v1".into(),
            source_sha256: sha256(&serde_json::to_vec(self)?),
            source_foundation_digest: asset.digest(),
            source_plan_digest: old.topology.canonical_digest,
            target_plan_digest: new.topology.canonical_digest,
            migration,
            v11_checkpoint,
            sealed_brain,
            trainer_checkpoint,
            probe,
            optimizer_probe,
        };
        Ok(Bundle { growth, carried_wiring, carried_mask, cumulative_mask })
    }
}

fn check_fields(raw: &serde_json::Value, known: &serde_json::Value) -> Result<()> {
    match (raw, known) {
        (serde_json::Value::Object(a), serde_json::Value::Object(b)) => {
            for (key, child) in a {
                check_fields(child, b.get(key).ok_or_else(|| format!("unsupported or discarded field {key}"))?)?;
            }
        }
        (serde_json::Value::Array(a), serde_json::Value::Array(b)) => {
            ensure(a.len() == b.len(), "discarded input records")?;
            for (x, y) in a.iter().zip(b) {
                check_fields(x, y)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn transport_optimizer(
    old: &FoundationTrainerCheckpoint,
    source: &BrainPhenotype,
    digest: alife_core::Blake3Digest,
    growth: &PhenotypeGrowthMigration,
) -> Result<FoundationTrainerCheckpoint> {
    old.validate_for(source, digest)?;
    let p = &growth.phenotype;
    let map: Vec<_> = growth.receipt.source_to_target_synapses.iter().map(|&v| v as usize).collect();
    let len = p.synapses().len();
    let indices = map
        .iter()
        .enumerate()
        .filter(|(i, _)| old.stage_mask.is_trainable(*i))
        .map(|(_, &id)| id as u32)
        .collect::<Vec<_>>();
    let next = FoundationTrainerCheckpoint {
        phenotype_hash: p.phenotype_hash(),
        weights: scattered(&old.weights, &map, len)?,
        first_moment: scattered(&old.first_moment, &map, len)?,
        second_moment: scattered(&old.second_moment, &map, len)?,
        update_ages: scattered(&old.update_ages, &map, len)?,
        stage_mask: StageTrainableMask::from_synapse_indices(p, &indices)?,
        ..old.clone()
    };
    // The source digest names the actual N2048 training asset. There is
    // deliberately no new production FoundationId or promoted checkpoint.
    next.validate_for(p, digest)?;
    Ok(next)
}
