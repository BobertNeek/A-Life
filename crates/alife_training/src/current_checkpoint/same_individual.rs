//! Exact same-individual continuation. Counts describe retained training, never
//! inferred policy ages or a freshly generated replacement organism.
use super::*;
use crate::FoundationContinuationKindV1;
use alife_core::{
    weights_bits_equal, Blake3Digest, BrainCapacityClass, BrainPhenotype, PhenotypeCompiler, PhenotypeCompilerInputs,
};
use alife_gpu_backend::GpuTrainingSamplingConfig;
use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SameIndividualProgressV1 {
    pub session_nonce: u64,
    pub organism_id: u64,
    pub session_start_world_tick: u64,
    pub world_tick: u64,
    pub trained_rows: u64,
    pub completed_updates: u64,
    pub sampling_temperature: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SameIndividualCurrentV1 {
    pub schema: u16,
    pub kind: String,
    pub counting_scope: String,
    pub progress: SameIndividualProgressV1,
    pub baseline_current_sha256: String,
    pub baseline_policy_version: u64,
    pub baseline_actor_optimizer_step: u32,
    pub baseline_value_optimizer_step: u32,
    pub baseline_trained_rows: u64,
    pub baseline_completed_updates: u64,
    pub total_trained_rows: u64,
    pub total_completed_updates: u64,
    pub compiler_inputs_sha256: String,
    pub actor_sha256: String,
    pub value_sha256: String,
    pub private_life_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adopted_foundation_digest: Option<Blake3Digest>,
    pub sampling_state: GpuTrainingSamplingConfig,
}

type CachedPrivateBindingKey = ([u8; 32], [u8; 32]);
type CachedPrivateBindingValue = (PhenotypeCompilerInputs, String, alife_core::PhenotypeHash);

fn cached_private_phenotype_binding(inputs_bytes: &[u8], phenotype_bytes: &[u8]) -> Result<CachedPrivateBindingValue> {
    static CACHE: OnceLock<Mutex<VecDeque<(CachedPrivateBindingKey, CachedPrivateBindingValue)>>> = OnceLock::new();
    let key: CachedPrivateBindingKey = (Sha256::digest(inputs_bytes).into(), Sha256::digest(phenotype_bytes).into());
    let cache = CACHE.get_or_init(|| Mutex::new(VecDeque::with_capacity(8)));
    if let Ok(mut g) = cache.lock() {
        if let Some(pos) = g.iter().position(|(k, _)| *k == key) {
            let entry = g.remove(pos).expect("checked cache index");
            let val = entry.1.clone();
            g.push_back(entry);
            return Ok(val);
        }
    }
    let inputs: PhenotypeCompilerInputs = serde_json::from_slice(inputs_bytes)?;
    let phenotype: BrainPhenotype = serde_json::from_slice(phenotype_bytes)?;
    let compiled = crate::compile_validated_n2048_cached(&inputs, &BrainCapacityClass::n2048())?;
    let inputs_sha = sha(&inputs)?;
    if sha(&phenotype)? != sha(&compiled)? {
        return Err("same-individual private compiler/phenotype differs from global heads".into());
    }
    let val = (inputs, inputs_sha, compiled.phenotype_hash());
    if let Ok(mut g) = cache.lock() {
        if !g.iter().any(|(k, _)| *k == key) {
            if g.len() >= 8 {
                g.pop_front();
            }
            g.push_back((key, val.clone()));
        }
    }
    Ok(val)
}

pub(super) fn private_asset(
    life: &CurrentLifeCheckpointV1,
    save: &alife_world::PortableSaveFile,
    asset_id: &str,
) -> Result<Vec<u8>> {
    let mut entries = save.assets.entries.iter().filter(|e| e.asset_id == asset_id);
    let entry = entries.next().ok_or("same-individual private asset missing")?;
    if entries.next().is_some() {
        return Err("same-individual private asset identity is ambiguous".into());
    }
    life.asset_bytes(&entry.relative_path)
}

pub(super) fn private_binding(
    life: &CurrentLifeCheckpointV1,
    handoff: &FoundationTrainingHandoffV1,
    progress: &SameIndividualProgressV1,
    adopted: Option<Blake3Digest>,
) -> Result<GpuTrainingSamplingConfig> {
    let save = alife_world::PortableSaveFile::from_json_str(&life.world_json)?;
    if save.creatures.len() != 1
        || save.creatures[0].organism_id.raw() != progress.organism_id
        || save.world.tick.raw() != progress.world_tick
    {
        return Err("same-individual organism or world tick differs from private save".into());
    }
    let creature = &save.creatures[0];
    let gpu = creature.gpu_brain.as_ref().ok_or("same-individual private GPU state missing")?;
    if gpu.checkpoint_tick.raw() != progress.world_tick || gpu.organism_id != creature.organism_id {
        return Err("same-individual private GPU checkpoint boundary differs".into());
    }
    let (inputs, inputs_sha, compiled_hash) = cached_private_phenotype_binding(
        &private_asset(life, &save, &gpu.phenotype_compiler_inputs.asset_id)?,
        &private_asset(life, &save, &gpu.immutable_phenotype.asset_id)?,
    )?;
    if inputs_sha != sha(&handoff.compiler_inputs)? || gpu.phenotype_hash != compiled_hash {
        return Err("same-individual private compiler/phenotype differs from global heads".into());
    }
    let birth = match &creature.composite_genetics {
        Some(b) => Some(
            alife_core::FoundationWeightAsset::decode_canonical(&private_asset(life, &save, &b.foundation_asset_id)?)?
                .digest(),
        ),
        None => None,
    };
    let expected = match (birth, adopted) {
        (Some(v), None) | (None, Some(v)) => v,
        (Some(_), Some(_)) => return Err("unexpected adoption anchor for composite birth".into()),
        (None, None) => return Err("private foundation adoption anchor missing".into()),
    };
    if inputs.live_policy().ok_or("same-individual live policy marker missing")?.birth_foundation_digest != expected {
        return Err("same-individual overlay changed private foundation identity".into());
    }
    let sampling = private_sampling(life, &save)?.ok_or("exact private training sampler missing")?;
    if sampling.temperature.to_bits() != progress.sampling_temperature.to_bits() {
        return Err("same-individual sampling configuration differs from private state".into());
    }
    Ok(sampling)
}

fn private_sampling(
    life: &CurrentLifeCheckpointV1,
    save: &alife_world::PortableSaveFile,
) -> Result<Option<GpuTrainingSamplingConfig>> {
    if save.creatures.len() != 1 {
        return Err("same-individual sampler requires exactly one retained organism".into());
    }
    let Some(exact) = save.creatures[0].gpu_brain.as_ref().and_then(|g| g.exact_cognitive_state.as_ref()) else {
        return Ok(None);
    };
    let packet: serde_json::Value = serde_json::from_slice(&private_asset(life, save, &exact.asset_id)?)?;
    let Some(val) = packet.get("private_training_sampling").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let bytes: Vec<u8> = serde_json::from_value(val.clone())?;
    if bytes.len() > 4096 {
        return Err("private training sampler exceeds its bound".into());
    }
    let sampling: GpuTrainingSamplingConfig = serde_json::from_slice(&bytes)?;
    sampling.validate()?;
    if sampling.demonstrator.is_some() {
        return Err("same-individual saved sampler contains a demonstrator".into());
    }
    Ok(Some(sampling))
}

impl SameIndividualCurrentV1 {
    pub fn validate(&self, current: &CurrentTrainingCheckpointV1) -> Result<()> {
        let p = &self.progress;
        if p.world_tick.checked_sub(p.session_start_world_tick).is_none_or(|e| p.trained_rows > e)
            || p.trained_rows > 10_000_000
            || p.completed_updates > p.trained_rows
            || (p.completed_updates == 0) != (p.trained_rows == 0)
        {
            return Err("same-individual retained rows/updates exceed actual world progress or request".into());
        }
        if current
            .handoff
            .actor
            .optimizer_step
            .checked_sub(self.baseline_actor_optimizer_step)
            .is_none_or(|d| u64::from(d) < p.completed_updates)
        {
            return Err("same-individual completed updates exceed retained actor Adam steps".into());
        }
        let non_ppo = matches!(
            self.kind.as_str(),
            "same-individual-direct-weights-v1" | "same-individual-workbench-calibration-v1"
        );
        if self.counting_scope != "retained-same-individual-ppo-since-first-tag"
            || self.schema != 1
            || !(self.kind == "same-individual-ppo-v1" || non_ppo)
            || (non_ppo
                && (p.completed_updates != 0
                    || p.trained_rows != 0
                    || p.world_tick != p.session_start_world_tick
                    || current.handoff.value.optimizer_step != self.baseline_value_optimizer_step))
            || current.handoff.continuation != FoundationContinuationKindV1::SameIndividual
            || p.session_nonce == 0
            || p.session_nonce == current.seed
            || p.organism_id == 0
            || !p.sampling_temperature.is_finite()
            || !(0.0001..=128.).contains(&p.sampling_temperature)
            || !current.seeds.is_consumed(p.session_nonce)
            || !is_hash(&self.baseline_current_sha256)
            || self.baseline_policy_version.checked_add(p.completed_updates) != Some(current.handoff.policy_version)
            || self.baseline_trained_rows.checked_add(p.trained_rows) != Some(self.total_trained_rows)
            || self.baseline_completed_updates.checked_add(p.completed_updates) != Some(self.total_completed_updates)
            || current.handoff.value.optimizer_step < self.baseline_value_optimizer_step
            || self.compiler_inputs_sha256 != sha(&current.handoff.compiler_inputs)?
            || self.actor_sha256 != sha(&current.handoff.actor)?
            || self.value_sha256 != sha(&current.handoff.value)?
        {
            return Err("same-individual identity, exact heads, counters or session nonce mismatch".into());
        }
        let life = current.life.as_ref().ok_or("same-individual private life missing")?;
        if self.private_life_sha256 != sha(life)?
            || sha(&self.sampling_state)?
                != sha(&private_binding(life, &current.handoff, p, self.adopted_foundation_digest)?)?
        {
            return Err("same-individual private closure or exact sampler mismatch".into());
        }
        Ok(())
    }
}

impl CurrentTrainingCheckpointV1 {
    pub fn saved_training_sampling(&self) -> Result<Option<GpuTrainingSamplingConfig>> {
        let life = self.life.as_ref().ok_or("baseline private life missing")?;
        private_sampling(life, &alife_world::PortableSaveFile::from_json_str(&life.world_json)?)
    }

    pub fn admitted_source_sha256(&self, bytes: &[u8]) -> Result<String> {
        let encoded = self.encode()?;
        if bytes != encoded && Self::decode(bytes)?.encode()? != encoded {
            return Err("same-individual baseline bytes differ from admitted source state".into());
        }
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }

    fn verify_non_ppo_edit_invariants(
        &self,
        handoff: &FoundationTrainingHandoffV1,
        progress: &SameIndividualProgressV1,
    ) -> Result<bool> {
        let (old, new) = (&self.handoff.actor, &handoff.actor);
        Ok(progress.trained_rows == 0
            && progress.completed_updates == 0
            && progress.world_tick == progress.session_start_world_tick
            && handoff.policy_version == self.handoff.policy_version
            && old.optimizer_step == new.optimizer_step
            && old.update_ages == new.update_ages
            && weights_bits_equal(&old.first_moment, &new.first_moment)
            && weights_bits_equal(&old.second_moment, &new.second_moment)
            && sha(&self.handoff.value)? == sha(&handoff.value)?)
    }

    pub fn same_individual_direct_weight_successor(
        &self,
        baseline_bytes: &[u8],
        handoff: FoundationTrainingHandoffV1,
        life: CurrentLifeCheckpointV1,
        progress: SameIndividualProgressV1,
        seeds: CheckpointSeedsV1,
    ) -> Result<Self> {
        if !self.verify_non_ppo_edit_invariants(&handoff, &progress)?
            || weights_bits_equal(&self.handoff.actor.weights, &handoff.actor.weights)
        {
            return Err("direct calibration changed optimizer/value/time state or has no real weight edits".into());
        }
        let mut next = self.same_individual_successor(baseline_bytes, handoff, life, progress, seeds)?;
        next.same_individual.as_mut().ok_or("calibration tag missing")?.kind =
            "same-individual-direct-weights-v1".into();
        next.validate()?;
        Ok(next)
    }

    pub fn require_workbench_calibratable(&self) -> Result<()> {
        self.validate()?;
        self.require_living_continuation()?;
        let tag = self.same_individual.as_ref().ok_or("workbench requires marked same-individual state")?;
        let life = self.life.as_ref().ok_or("workbench requires private life")?;
        let inputs = &self.handoff.compiler_inputs;
        if self.handoff.policy_version == 0
            || inputs.n2048_candidate_asset().is_none()
            || inputs.live_policy().map(|m| m.policy_version) != Some(self.handoff.policy_version)
        {
            return Err("workbench requires a marked N2048 live policy".into());
        }
        if let Some(o) = &self.training_attempt_origin {
            if !self.seeds.is_consumed(o.attempt_nonce) {
                return Err("workbench requires a consumed training attempt".into());
            }
        }
        if self.new_life_origin.is_some()
            && (tag.total_completed_updates == 0
                || alife_world::PortableSaveFile::from_json_str(&life.world_json)?.world.tick.raw() == 0)
        {
            return Err("workbench requires a trained continuation of new life".into());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn same_individual_workbench_calibration_successor(
        &self,
        baseline_bytes: &[u8],
        handoff: FoundationTrainingHandoffV1,
        life: CurrentLifeCheckpointV1,
        progress: SameIndividualProgressV1,
        seeds: CheckpointSeedsV1,
        allow_branch_only_without_weight_delta: bool,
    ) -> Result<Self> {
        self.require_workbench_calibratable()?;
        if !self.verify_non_ppo_edit_invariants(&handoff, &progress)? {
            return Err("workbench calibration changed optimizer, value or time state".into());
        }
        let cap = BrainCapacityClass::n2048();
        let old_p = PhenotypeCompiler::compile_validated(&self.handoff.compiler_inputs, &cap)?;
        let new_p = PhenotypeCompiler::compile_validated(&handoff.compiler_inputs, &cap)?;
        alife_core::validate_weight_only_policy_successor(&old_p, &new_p)?;
        for (actor, p) in [(&self.handoff.actor, &old_p), (&handoff.actor, &new_p)] {
            if actor.weights.len() != p.synapses().len()
                || actor.weights.iter().zip(p.synapses()).any(|(w, s)| w.to_bits() != s.genetic_weight().to_bits())
            {
                return Err("workbench actor weights differ from the compiler coordinates".into());
            }
        }
        if weights_bits_equal(&self.handoff.actor.weights, &handoff.actor.weights)
            && (!allow_branch_only_without_weight_delta
                || calibration_wiring(self.life.as_ref().ok_or("workbench requires private life")?)?
                    == calibration_wiring(&life)?)
        {
            return Err("workbench calibration has no genetic weight, branch, or vNext edit".into());
        }
        self.build_same_individual_successor(baseline_bytes, handoff, life, progress, seeds, true)
    }

    pub fn same_individual_successor(
        &self,
        baseline_bytes: &[u8],
        handoff: FoundationTrainingHandoffV1,
        life: CurrentLifeCheckpointV1,
        progress: SameIndividualProgressV1,
        seeds: CheckpointSeedsV1,
    ) -> Result<Self> {
        self.build_same_individual_successor(baseline_bytes, handoff, life, progress, seeds, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_same_individual_successor(
        &self,
        baseline_bytes: &[u8],
        handoff: FoundationTrainingHandoffV1,
        life: CurrentLifeCheckpointV1,
        progress: SameIndividualProgressV1,
        seeds: CheckpointSeedsV1,
        workbench_calibration: bool,
    ) -> Result<Self> {
        self.validate()?;
        self.require_training_session_nonce(progress.session_nonce)?;
        let baseline_current_sha256 = self.admitted_source_sha256(baseline_bytes)?;
        handoff.validate()?;
        let (prev, next_a) = (&self.handoff.actor, &handoff.actor);
        if prev.stage_mask != next_a.stage_mask
            || sha(&prev.config)? != sha(&next_a.config)?
            || prev.weights.len() != next_a.weights.len()
            || prev.update_ages.len() != next_a.update_ages.len()
            || prev.update_ages.len() != prev.weights.len()
        {
            return Err("same-individual optimizer configuration, mask or age coordinates changed".into());
        }
        for i in 0..prev.weights.len() {
            if next_a.update_ages[i] < prev.update_ages[i]
                || (!prev.stage_mask.is_trainable(i)
                    && ((!workbench_calibration && next_a.weights[i].to_bits() != prev.weights[i].to_bits())
                        || next_a.first_moment[i].to_bits() != prev.first_moment[i].to_bits()
                        || next_a.second_moment[i].to_bits() != prev.second_moment[i].to_bits()
                        || next_a.update_ages[i] != prev.update_ages[i]))
            {
                return Err("same-individual per-coordinate Adam age rolled back or frozen state changed".into());
            }
        }
        let old_life = self.life.as_ref().ok_or("same-individual baseline private life missing")?;
        let old = alife_world::PortableSaveFile::from_json_str(&old_life.world_json)?;
        let saved = alife_world::PortableSaveFile::from_json_str(&life.world_json)?;
        if old.creatures.len() != 1
            || saved.creatures.len() != 1
            || old.creatures[0].organism_id != saved.creatures[0].organism_id
            || old.creatures[0].genome_id != saved.creatures[0].genome_id
            || old.creatures[0].composite_genetics != saved.creatures[0].composite_genetics
            || progress.session_start_world_tick != old.world.tick.raw()
            || saved.deterministic_seed != self.seed
        {
            return Err("same-individual successor replaced baseline organism, birth or world".into());
        }
        let adopted = if old.creatures[0].composite_genetics.is_none() {
            let gpu = old.creatures[0].gpu_brain.as_ref().ok_or("baseline private GPU state missing")?;
            let old_in: PhenotypeCompilerInputs =
                serde_json::from_slice(&private_asset(old_life, &old, &gpu.phenotype_compiler_inputs.asset_id)?)?;
            if old_in.genome() != handoff.compiler_inputs.genome()
                || old_in.development() != handoff.compiler_inputs.development()
                || old_in.sensor_profile() != handoff.compiler_inputs.sensor_profile()
            {
                return Err("same-individual adoption changed compiler identity".into());
            }
            let cap = BrainCapacityClass::n2048();
            alife_core::validate_weight_only_policy_successor(
                &PhenotypeCompiler::compile_validated(&old_in, &cap)?,
                &PhenotypeCompiler::compile_validated(&handoff.compiler_inputs, &cap)?,
            )?;
            let anchor = old_in
                .live_policy()
                .map(|p| p.birth_foundation_digest)
                .or_else(|| old_in.n2048_candidate_asset().map(|a| a.digest()))
                .ok_or("baseline private foundation identity missing")?;
            if self.same_individual.as_ref().and_then(|t| t.adopted_foundation_digest).is_some_and(|p| p != anchor) {
                return Err("baseline adoption anchor changed".into());
            }
            Some(anchor)
        } else {
            None
        };
        let (rows, updates) =
            self.same_individual.as_ref().map_or((0, 0), |t| (t.total_trained_rows, t.total_completed_updates));
        let tag = SameIndividualCurrentV1 {
            schema: 1,
            kind: if workbench_calibration {
                "same-individual-workbench-calibration-v1"
            } else {
                "same-individual-ppo-v1"
            }
            .into(),
            counting_scope: "retained-same-individual-ppo-since-first-tag".into(),
            baseline_current_sha256,
            baseline_policy_version: self.handoff.policy_version,
            baseline_actor_optimizer_step: self.handoff.actor.optimizer_step,
            baseline_value_optimizer_step: self.handoff.value.optimizer_step,
            baseline_trained_rows: rows,
            baseline_completed_updates: updates,
            total_trained_rows: rows.checked_add(progress.trained_rows).ok_or("trained rows overflow")?,
            total_completed_updates: updates.checked_add(progress.completed_updates).ok_or("update count overflow")?,
            compiler_inputs_sha256: sha(&handoff.compiler_inputs)?,
            actor_sha256: sha(&handoff.actor)?,
            value_sha256: sha(&handoff.value)?,
            private_life_sha256: sha(&life)?,
            adopted_foundation_digest: adopted,
            sampling_state: private_binding(&life, &handoff, &progress, adopted)?,
            progress,
        };
        let next = Self {
            schema_version: 1,
            seed: self.seed,
            founder_seed_base: self.founder_seed_base,
            seeds,
            handoff,
            life: Some(life),
            same_individual: Some(tag),
            terminal_disposition: None,
            training_attempt_origin: self.training_attempt_origin.clone(),
            new_life_origin: self.new_life_origin.clone(),
        };
        next.validate()?;
        Ok(next)
    }
}

fn calibration_wiring(
    life: &CurrentLifeCheckpointV1,
) -> Result<(
    alife_core::DendriticBranchSet,
    alife_core::VNextNeuralConfig,
    Vec<alife_gpu_backend::GpuV11SparseEdge>,
)> {
    let save = alife_world::PortableSaveFile::from_json_str(&life.world_json)?;
    let gpu = save
        .creatures
        .first()
        .and_then(|c| c.gpu_brain.as_ref())
        .ok_or("workbench calibration needs a GPU checkpoint")?;
    let topo_ref = gpu.live_structural_topology.as_ref().ok_or("workbench calibration needs live topology")?;
    let exact_ref = gpu.exact_cognitive_state.as_ref().ok_or("workbench calibration needs exact state")?;
    let topo: alife_gpu_backend::GpuLiveTopologyCheckpointV1 =
        serde_json::from_slice(&private_asset(life, &save, &topo_ref.asset_id)?)?;
    let exact: alife_world::ExactCognitiveCheckpointState =
        serde_json::from_slice(&private_asset(life, &save, &exact_ref.asset_id)?)?;
    if exact.dendritic_branches != topo.v11_checkpoint.dendritic_branches
        || exact.structural_plasticity != topo.v11_checkpoint.structural
        || topo.v11_checkpoint.pending_lifetime_synapse.is_some()
    {
        return Err("workbench calibration topology disagrees with exact state".into());
    }
    Ok((exact.dendritic_branches, topo.v11_checkpoint.vnext_config, topo.v11_checkpoint.vnext_sparse_edges))
}

#[cfg(test)]
mod cache_codec_tests {
    use super::*;
    use alife_core::{
        BrainGenome, DevelopmentState, FoundationWeightAsset, NormalizedScalar, PhenotypeCompiler, SensorProfile, Tick,
        TrainingStageManifest,
    };

    #[test]
    fn current_encoding_roundtrips_ages_and_rejects_corruption() {
        let cap = BrainCapacityClass::n2048();
        let g = BrainGenome::scaffold(0x74_00, cap.id());
        let dev = DevelopmentState::new(g.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
        let base = PhenotypeCompiler::compile(&g, &cap, &dev, SensorProfile::GroundedObjectSlotsV1).unwrap();
        let asset = FoundationWeightAsset::from_trained_weights(
            &base,
            base.synapses().iter().map(|s| s.genetic_weight()).collect(),
            TrainingStageManifest::new(1, 1, 1),
        )
        .unwrap();
        let (p, inputs) = PhenotypeCompiler::compile_n2048_foundation_candidate(g, dev, asset).unwrap();
        let n = p.synapses().len();
        let mut actor = crate::FoundationTrainerCheckpoint {
            schema_version: 2,
            phenotype_hash: p.phenotype_hash(),
            source_foundation_digest: inputs.n2048_candidate_asset().unwrap().digest(),
            optimizer_step: u32::MAX - 1,
            config: crate::AdamWConfig::default(),
            stage_mask: crate::StageTrainableMask::all(&p).unwrap(),
            weights: p.synapses().iter().map(|s| s.genetic_weight()).collect(),
            first_moment: vec![0.01; n],
            second_moment: vec![0.02; n],
            update_ages: vec![u32::MAX - 1; n],
        };
        actor.first_moment[0] = -0.0;
        let pv = (1_u64 << 53) + 17;
        let mut value = crate::PpoValueHeadCheckpoint {
            feature_count: p.neuron_count(),
            optimizer_step: u32::MAX - 1,
            parameters: vec![0.0; (p.neuron_count() as usize + 1) * 3],
            last_updated_policy_version: Some(pv),
        };
        value.parameters[0] = -0.0;
        let mut cp = CurrentTrainingCheckpointV1 {
            schema_version: 1,
            seed: 7400,
            founder_seed_base: 7400,
            seeds: CheckpointSeedsV1 {
                historical_freshness: "unknown".into(),
                excluded_ranges: vec![[1, 7400]],
                pending_range: None,
            },
            handoff: FoundationTrainingHandoffV1::new(
                crate::FoundationTrainingBackendV1::NativeCpu,
                pv,
                inputs,
                actor,
                value,
            )
            .unwrap(),
            life: None,
            same_individual: None,
            terminal_disposition: None,
            training_attempt_origin: None,
            new_life_origin: None,
        };
        let bytes = cp.encode().unwrap();
        assert_eq!(bytes.capacity(), bytes.len());
        let decoded = CurrentTrainingCheckpointV1::decode(&bytes).unwrap();
        assert_eq!(decoded, cp);
        assert_eq!(decoded.handoff.actor.first_moment[0].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(decoded.handoff.value.parameters[0].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(cp.admitted_source_sha256(&bytes).unwrap(), format!("{:x}", Sha256::digest(&bytes)));
        for end in [0, HEADER - 1, HEADER, bytes.len() - 1] {
            assert!(CurrentTrainingCheckpointV1::decode(&bytes[..end]).is_err());
        }
        for off in [0, 16, 24, HEADER, bytes.len() - 1] {
            let mut bad = bytes.clone();
            bad[off] ^= 1;
            assert!(CurrentTrainingCheckpointV1::decode(&bad).is_err());
        }
        let mut trailing = bytes;
        trailing.push(b'\n');
        assert!(CurrentTrainingCheckpointV1::decode(&trailing).is_err());
        let world = alife_world::HeadlessWorld::new(cp.seed);
        let save = alife_world::PortableSaveFile::from_headless_world(
            "codec",
            &world,
            alife_world::RuntimeConfig::deterministic_default(cp.seed, alife_core::BrainScaleTier::Nano512),
            alife_world::AssetManifest::empty(),
            Vec::new(),
        )
        .unwrap();
        let mut life = CurrentLifeCheckpointV1 {
            world_json: save.to_json_string_pretty().unwrap(),
            sleep_journal_json: "[]".into(),
            assets_base64: Default::default(),
        };
        life.insert_asset("a.bin".into(), b"hello\n");
        cp.life = Some(life);
        assert_eq!(CurrentTrainingCheckpointV1::decode(&cp.encode().unwrap()).unwrap(), cp);
    }
}
