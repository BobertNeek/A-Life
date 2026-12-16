//! Device-free founder/optimizer handoff between explicit offline backends.
use crate::{FoundationTrainer, FoundationTrainerCheckpoint, PpoTrainingState, PpoValueHeadCheckpoint, TrainingError};
use alife_core::{
    BrainCapacityClass, BrainPhenotype, FoundationWeightAsset, PhenotypeCompiler, PhenotypeCompilerInputs,
    ScaffoldContractError,
};

pub fn resolve_isolated_training_output<'a>(
    output: &std::path::Path,
    preserved_sources: impl IntoIterator<Item = &'a std::path::Path>,
) -> std::io::Result<std::path::PathBuf> {
    use std::path::{Component, PathBuf};
    let mut resolved = PathBuf::new();
    for component in std::path::absolute(output)?.components() {
        match component {
            Component::Prefix(_) => {
                resolved.push(component.as_os_str());
                continue;
            }
            Component::CurDir => continue,
            Component::ParentDir => {
                resolved.pop();
            }
            _ => resolved.push(component.as_os_str()),
        }
        match std::fs::symlink_metadata(&resolved) {
            Ok(_) => resolved = resolved.canonicalize()?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => return Err(e),
        }
    }
    for src in preserved_sources {
        let src = src.canonicalize()?;
        if resolved.starts_with(&src) || src.starts_with(&resolved) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "training output must not overlap any read-only native source directory",
            ));
        }
    }
    Ok(resolved)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FoundationTrainingBackendV1 {
    NativeCpu,
    NativeGpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FoundationContinuationKindV1 {
    FreshCohort,
    SameIndividual,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoundationTrainingHandoffV1 {
    pub schema_version: u16,
    pub origin: FoundationTrainingBackendV1,
    pub continuation: FoundationContinuationKindV1,
    pub policy_version: u64,
    pub biological_objective_version: u16,
    pub critic_objective_version: u16,
    pub objective_state_reset: bool,
    pub compiler_inputs: PhenotypeCompilerInputs,
    pub actor: FoundationTrainerCheckpoint,
    pub value: PpoValueHeadCheckpoint,
}

pub struct AdmittedFoundationTrainingHandoff {
    pub origin: FoundationTrainingBackendV1,
    pub policy_version: u64,
    pub phenotype: BrainPhenotype,
    pub foundation: FoundationWeightAsset,
    pub actor: FoundationTrainerCheckpoint,
    pub value: PpoValueHeadCheckpoint,
}

#[cfg(feature = "receipt-lineage")]
fn exact_json_sha256(value: &impl serde::Serialize) -> Result<[u8; 32], TrainingError> {
    use sha2::{Digest, Sha256};
    struct W(Sha256);
    impl std::io::Write for W {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.update(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut w = W(Sha256::new());
    serde_json::to_writer(&mut w, value).map_err(|_| ScaffoldContractError::PhenotypeCompile)?;
    Ok(w.0.finalize().into())
}

pub fn compile_validated_n2048_cached(
    inputs: &PhenotypeCompilerInputs,
    capacity: &BrainCapacityClass,
) -> Result<BrainPhenotype, TrainingError> {
    inputs.validate_against(capacity)?;
    #[cfg(not(feature = "receipt-lineage"))]
    return Ok(PhenotypeCompiler::compile_validated(inputs, capacity)?);

    #[cfg(feature = "receipt-lineage")]
    {
        use std::{
            collections::VecDeque,
            sync::{Mutex, OnceLock},
        };
        type PhenotypeCache = VecDeque<([u8; 32], BrainPhenotype)>;
        static CACHE: OnceLock<Mutex<PhenotypeCache>> = OnceLock::new();
        let key = exact_json_sha256(&(inputs, capacity))?;
        let cache = CACHE.get_or_init(|| Mutex::new(VecDeque::with_capacity(8)));
        if let Ok(mut g) = cache.lock() {
            if let Some(pos) = g.iter().position(|(k, _)| *k == key) {
                let entry = g.remove(pos).expect("checked cache index");
                let p = entry.1.clone();
                g.push_front(entry);
                return Ok(p);
            }
        }
        let p = PhenotypeCompiler::compile_validated(inputs, capacity)?;
        if let Ok(mut g) = cache.lock() {
            if !g.iter().any(|(k, _)| *k == key) {
                if g.len() >= 8 {
                    g.pop_back();
                }
                g.push_front((key, p.clone()));
            }
        }
        Ok(p)
    }
}

impl FoundationTrainingHandoffV1 {
    fn build(
        origin: FoundationTrainingBackendV1,
        continuation: FoundationContinuationKindV1,
        policy_version: u64,
        compiler_inputs: PhenotypeCompilerInputs,
        actor: FoundationTrainerCheckpoint,
        value: PpoValueHeadCheckpoint,
    ) -> Result<Self, TrainingError> {
        let h = Self {
            schema_version: 1,
            origin,
            continuation,
            policy_version,
            biological_objective_version: 2,
            critic_objective_version: 1,
            objective_state_reset: false,
            compiler_inputs,
            actor,
            value,
        };
        h.validate()?;
        Ok(h)
    }

    pub fn new_same_individual(
        origin: FoundationTrainingBackendV1,
        policy_version: u64,
        compiler_inputs: PhenotypeCompilerInputs,
        actor: FoundationTrainerCheckpoint,
        value: PpoValueHeadCheckpoint,
    ) -> Result<Self, TrainingError> {
        Self::build(origin, FoundationContinuationKindV1::SameIndividual, policy_version, compiler_inputs, actor, value)
    }

    pub fn new(
        origin: FoundationTrainingBackendV1,
        policy_version: u64,
        compiler_inputs: PhenotypeCompilerInputs,
        actor: FoundationTrainerCheckpoint,
        value: PpoValueHeadCheckpoint,
    ) -> Result<Self, TrainingError> {
        Self::build(origin, FoundationContinuationKindV1::FreshCohort, policy_version, compiler_inputs, actor, value)
    }

    pub fn validate(&self) -> Result<(), TrainingError> {
        self.validated_phenotype().map(|_| ())
    }

    fn validated_phenotype(&self) -> Result<BrainPhenotype, TrainingError> {
        let inv = || TrainingError::Contract(ScaffoldContractError::InvalidDecisionEvidence);
        if self.schema_version != 1
            || self.policy_version == 0
            || self.biological_objective_version != 2
            || self.critic_objective_version != 1
            || self.objective_state_reset
        {
            return Err(inv());
        }
        match (self.continuation, self.compiler_inputs.live_policy()) {
            (FoundationContinuationKindV1::FreshCohort, None) => (),
            (FoundationContinuationKindV1::SameIndividual, Some(m)) if m.policy_version == self.policy_version => (),
            _ => return Err(inv()),
        }
        let cap = BrainCapacityClass::n2048();
        self.compiler_inputs.validate_against(&cap)?;
        let foundation = self.compiler_inputs.n2048_candidate_asset().ok_or_else(inv)?;
        let phenotype = compile_validated_n2048_cached(&self.compiler_inputs, &cap)?;
        self.actor.validate_for(&phenotype, foundation.digest())?;
        PpoTrainingState::from_checkpoint(self.value.clone())?;
        if self.value.feature_count != phenotype.neuron_count()
            || self.value.last_updated_policy_version != Some(self.policy_version)
            || self
                .actor
                .weights
                .iter()
                .zip(phenotype.synapses())
                .any(|(w, s)| w.to_bits() != s.genetic_weight().to_bits())
        {
            return Err(inv());
        }
        Ok(phenotype)
    }

    pub fn admit(self) -> Result<AdmittedFoundationTrainingHandoff, TrainingError> {
        let phenotype = self.validated_phenotype()?;
        let foundation =
            self.compiler_inputs.n2048_candidate_asset().ok_or(ScaffoldContractError::PhenotypeCompile)?.clone();
        Ok(AdmittedFoundationTrainingHandoff {
            origin: self.origin,
            policy_version: self.policy_version,
            phenotype,
            foundation,
            actor: self.actor,
            value: self.value,
        })
    }

    pub fn into_gpu_training_session(
        self,
        session: alife_runtime::GpuAuthoritativeSession,
    ) -> Result<(FoundationTrainer, PpoTrainingState), TrainingError> {
        let admitted = self.admit()?;
        if session.authority().consumer() != alife_runtime::GpuSessionConsumerKind::Training {
            return Err(ScaffoldContractError::NeuralBackendUnavailable.into());
        }
        let mut trainer = FoundationTrainer::from_session(
            session,
            admitted.phenotype,
            admitted.foundation,
            admitted.actor.stage_mask.clone(),
            admitted.actor.config,
        )?;
        trainer.restore_checkpoint(&admitted.actor)?;
        Ok((trainer, PpoTrainingState::from_checkpoint(admitted.value)?))
    }
}

pub const SERIAL_HANDOFF_BINDING_FILE: &str = "native-training-handoff.json";
pub const SERIAL_HANDOFF_FILE: &str = "training-handoff.json";
pub const SERIAL_HANDOFF_SOURCE_FILES: [&str; 4] =
    ["cycle.json", "trained.alife-foundation", "actor-checkpoint.json", "value-checkpoint.json"];

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoundationSerialHandoffBindingV1 {
    pub schema_version: u16,
    pub native_serial_continuity_validated: bool,
    pub source_sha256: std::collections::BTreeMap<String, String>,
    pub training_handoff_sha256: String,
}

impl FoundationSerialHandoffBindingV1 {
    pub fn validate(
        &self,
        actual_source: &std::collections::BTreeMap<String, String>,
        actual_handoff: &str,
    ) -> Result<(), TrainingError> {
        let ok_hex = |v: &str| v.len() == 64 && v.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
        if self.schema_version != 1
            || !self.native_serial_continuity_validated
            || self.source_sha256.len() != SERIAL_HANDOFF_SOURCE_FILES.len()
            || SERIAL_HANDOFF_SOURCE_FILES.iter().any(|n| !self.source_sha256.contains_key(*n))
            || self.source_sha256.values().any(|v| !ok_hex(v))
            || !ok_hex(&self.training_handoff_sha256)
            || self.source_sha256 != *actual_source
            || self.training_handoff_sha256 != actual_handoff
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence.into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alife_core::{BrainGenome, DevelopmentState, NormalizedScalar, SensorProfile, Tick, TrainingStageManifest};

    #[test]
    fn cached_n2048_compilation_matches_fresh_and_distinguishes_weight_mutations() {
        let cap = BrainCapacityClass::n2048();
        let mut g = BrainGenome::scaffold(42, cap.id());
        g.alpha_mask.default_alpha = NormalizedScalar::new(0.25).unwrap();
        let dev = DevelopmentState::new(g.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
        let base = PhenotypeCompiler::compile(&g, &cap, &dev, SensorProfile::GroundedTerrainVisionV1).unwrap();
        let mut weights: Vec<f32> = base.synapses().iter().map(|s| s.genetic_weight()).collect();
        let asset_a =
            FoundationWeightAsset::from_trained_weights(&base, weights.clone(), TrainingStageManifest::new(1, 1, 1))
                .unwrap();
        let (exp_a, in_a) =
            PhenotypeCompiler::compile_n2048_foundation_candidate(g.clone(), dev.clone(), asset_a).unwrap();
        for _ in 0..2 {
            assert_eq!(
                serde_json::to_vec(&compile_validated_n2048_cached(&in_a, &cap).unwrap()).unwrap(),
                serde_json::to_vec(&exp_a).unwrap()
            );
        }
        weights[0] *= 0.95;
        let asset_b =
            FoundationWeightAsset::from_trained_weights(&base, weights, TrainingStageManifest::new(1, 1, 1)).unwrap();
        let (exp_b, in_b) = PhenotypeCompiler::compile_n2048_foundation_candidate(g, dev, asset_b).unwrap();
        let cached_b = compile_validated_n2048_cached(&in_b, &cap).unwrap();
        assert_eq!(serde_json::to_vec(&cached_b).unwrap(), serde_json::to_vec(&exp_b).unwrap());
        assert_ne!(cached_b.synapses()[0].genetic_weight().to_bits(), exp_a.synapses()[0].genetic_weight().to_bits());
    }
}
