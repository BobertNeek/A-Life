//! Sealed CPU collector evidence for one frozen central actor/critic snapshot.
use super::*;
use crate::{FoundationTrainingBackendV1, PpoConfig, PpoUpdateReceipt};
use alife_core::{OrganismId, PhenotypeCompiler, PhenotypeCompilerInputs, Validate};
use alife_world::WorldOrganismRecord;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

fn digest(domain: &[u8], value: &impl Serialize) -> Result<[u8; 32], TrainingError> {
    let mut h = Sha256::new();
    h.update(domain);
    serde_json::to_writer(&mut h, value).map_err(|_| invalid())?;
    Ok(h.finalize().into())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CpuCollectionSnapshotV1 {
    pub policy_version: u64,
    pub biological_objective_version: u16,
    pub critic_objective_version: u16,
    pub actor_sha256: [u8; 32],
    pub critic_sha256: [u8; 32],
    pub compiler_sha256: [u8; 32],
    pub ppo_config_sha256: [u8; 32],
}

impl CpuCollectionSnapshotV1 {
    pub fn capture(
        trainer: &CpuFoundationTrainer,
        value: &CpuValueHead,
        inputs: &PhenotypeCompilerInputs,
        config: PpoConfig,
        policy_version: u64,
    ) -> Result<Self, TrainingError> {
        config.validate()?;
        let (actor, critic) = (&trainer.checkpoint, &value.checkpoint);
        let compiled = PhenotypeCompiler::compile_validated(inputs, &alife_core::BrainCapacityClass::n2048())?;
        let asset = inputs.n2048_candidate_asset().ok_or_else(invalid)?;
        actor.validate_for(&compiled, asset.digest())?;
        if policy_version == 0
            || critic.last_updated_policy_version.is_some_and(|l| policy_version <= l)
            || critic.feature_count != compiled.neuron_count()
            || compiled.phenotype_hash() != trainer.phenotype().phenotype_hash()
            || actor.weights.iter().zip(compiled.synapses()).any(|(w, s)| w.to_bits() != s.genetic_weight().to_bits())
        {
            return Err(invalid());
        }
        Ok(Self {
            policy_version,
            biological_objective_version: 2,
            critic_objective_version: 1,
            actor_sha256: digest(b"ALIFE-COLLECTOR-ACTOR-V1", actor)?,
            critic_sha256: digest(b"ALIFE-COLLECTOR-CRITIC-V1", critic)?,
            compiler_sha256: digest(b"ALIFE-COLLECTOR-COMPILER-V1", inputs)?,
            ppo_config_sha256: digest(b"ALIFE-COLLECTOR-PPO-CONFIG-V1", &config)?,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CpuCollectorAssignmentV1 {
    pub collector_run_id: String,
    pub backend: FoundationTrainingBackendV1,
    pub producer_revision: String,
    pub world_seed: u64,
    pub sampling_seed: u32,
    pub sampling_counter_start: u32,
    pub sampling_counter_end: u32,
    pub lesson: String,
    pub episode_config_sha256: [u8; 32],
}

impl CpuCollectorAssignmentV1 {
    pub(super) fn validate(&self) -> Result<(), TrainingError> {
        let ok = |s: &str| !s.trim().is_empty() && s.len() <= 256;
        if !ok(&self.collector_run_id)
            || !ok(&self.producer_revision)
            || !ok(&self.lesson)
            || self.world_seed == 0
            || self.sampling_counter_start >= self.sampling_counter_end
            || self.backend != FoundationTrainingBackendV1::NativeCpu
            || self.episode_config_sha256 == [0; 32]
        {
            return Err(invalid());
        }
        Ok(())
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CpuCollectorTrajectoryV1 {
    pub final_record: WorldOrganismRecord,
    pub decisions: Vec<CpuCollectedDecision>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuCollectorTrajectoryId {
    pub collector_run_id: String,
    pub organism_id: OrganismId,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CpuCollectorShardV1 {
    pub schema_version: u16,
    pub snapshot: CpuCollectionSnapshotV1,
    pub assignment: CpuCollectorAssignmentV1,
    pub trajectories: Vec<CpuCollectorTrajectoryV1>,
    pub payload_sha256: [u8; 32],
}

impl CpuCollectorShardV1 {
    pub fn seal(
        snapshot: CpuCollectionSnapshotV1,
        assignment: CpuCollectorAssignmentV1,
        trajectories: Vec<CpuCollectorTrajectoryV1>,
    ) -> Result<Self, TrainingError> {
        assignment.validate()?;
        if trajectories.is_empty() {
            return Err(invalid());
        }
        let mut shard = Self { schema_version: 1, snapshot, assignment, trajectories, payload_sha256: [0; 32] };
        shard.payload_sha256 = shard.digest()?;
        Ok(shard)
    }

    pub fn validate_seal(&self) -> Result<(), TrainingError> {
        self.assignment.validate()?;
        if self.schema_version != 1 || self.trajectories.is_empty() || self.payload_sha256 != self.digest()? {
            return Err(invalid());
        }
        Ok(())
    }

    fn digest(&self) -> Result<[u8; 32], TrainingError> {
        digest(
            b"ALIFE-CPU-COLLECTOR-SHARD-V1",
            &(self.schema_version, &self.snapshot, &self.assignment, &self.trajectories),
        )
    }
}

pub struct AdmittedCpuCollectorCohort {
    snapshot: CpuCollectionSnapshotV1,
    windows: Vec<CpuResidualTrainingWindow>,
    window_trajectories: Vec<CpuCollectorTrajectoryId>,
}

impl AdmittedCpuCollectorCohort {
    pub fn windows(&self) -> &[CpuResidualTrainingWindow] {
        &self.windows
    }
    pub fn window_trajectories(&self) -> &[CpuCollectorTrajectoryId] {
        &self.window_trajectories
    }

    pub fn train(
        self,
        trainer: &mut CpuFoundationTrainer,
        value: &mut CpuValueHead,
        inputs: &PhenotypeCompilerInputs,
        config: PpoConfig,
        effective_batch_size: usize,
    ) -> Result<PpoUpdateReceipt, TrainingError> {
        let version = self.snapshot.policy_version;
        if CpuCollectionSnapshotV1::capture(trainer, value, inputs, config, version)? != self.snapshot {
            return Err(invalid());
        }
        super::objective::train_windows(
            trainer,
            value,
            self.windows.len(),
            effective_batch_size,
            |i| Ok(&self.windows[i]),
            config,
            version,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub fn admit_cpu_collector_shards(
    trainer: &CpuFoundationTrainer,
    value: &CpuValueHead,
    inputs: &PhenotypeCompilerInputs,
    config: PpoConfig,
    version: u64,
    assignments: &[CpuCollectorAssignmentV1],
    mut shards: Vec<CpuCollectorShardV1>,
    window_ticks: usize,
    burn_in: usize,
) -> Result<AdmittedCpuCollectorCohort, TrainingError> {
    let snapshot = CpuCollectionSnapshotV1::capture(trainer, value, inputs, config, version)?;
    if assignments.is_empty()
        || assignments.len() != shards.len()
        || window_ticks == 0
        || window_ticks.checked_add(burn_in).is_none_or(|n| n > crate::MAX_TRAINING_SEQUENCE_TICKS)
    {
        return Err(invalid());
    }
    let mut runs = BTreeSet::new();
    for a in assignments {
        a.validate()?;
        if !runs.insert(&a.collector_run_id) {
            return Err(invalid());
        }
    }
    let (mut seen, mut sampling_evidence) = (BTreeSet::new(), BTreeSet::new());
    let mut cohort =
        AdmittedCpuCollectorCohort { snapshot: snapshot.clone(), windows: Vec::new(), window_trajectories: Vec::new() };
    shards.sort_by(|a, b| a.assignment.collector_run_id.cmp(&b.assignment.collector_run_id));
    for mut shard in shards {
        shard.validate_seal()?;
        if shard.snapshot != snapshot
            || !assignments.contains(&shard.assignment)
            || !seen.insert(shard.assignment.collector_run_id.clone())
        {
            return Err(invalid());
        }
        shard.trajectories.sort_by_key(|t| t.final_record.organism_id().raw());
        let (mut organisms, mut counters) = (BTreeSet::new(), BTreeSet::new());
        for traj in shard.trajectories {
            let rec = traj.final_record;
            rec.validate_contract()?;
            super::host::validate_record_founder(&rec, trainer).map_err(|_| invalid())?;
            let id = rec.organism_id();
            if !organisms.insert(id.raw())
                || traj.decisions.is_empty()
                || rec.lifecycle().death_tick().is_some_and(|d| d != rec.biochemistry().tick)
            {
                return Err(invalid());
            }
            let mut prev_c = None;
            for dec in &traj.decisions {
                let c = dec.sampling_counter.ok_or_else(invalid)?;
                dec.patch.validate_contract()?;
                dec.validate_memory_plan2242(trainer.phenotype())?;
                let neural = dec.patch.decision().neural_evidence()?;
                if dec.organism_id != id
                    || dec.patch.header().organism_id != id
                    || neural.phenotype_hash != trainer.phenotype().phenotype_hash()
                    || neural.candidate_index != dec.action.representative
                    || dec.patch.decision().policy_backend() != alife_core::PolicyBackend::NeuralClosedLoopCpu
                    || dec.patch.outcome().outcome_tick > rec.biochemistry().tick
                    || prev_c.is_some_and(|p| c <= p)
                    || !(shard.assignment.sampling_counter_start..shard.assignment.sampling_counter_end).contains(&c)
                    || !counters.insert(c)
                    || !sampling_evidence.insert((
                        shard.assignment.world_seed,
                        shard.assignment.sampling_seed,
                        shard.assignment.episode_config_sha256,
                        c,
                    ))
                {
                    return Err(invalid());
                }
                prev_c = Some(c);
                validate_decision(trainer, dec, &rec, &shard.assignment, config)?;
            }
            let windows = cpu_training_windows(
                &traj.decisions,
                (!rec.lifecycle().is_alive()).then_some(&rec),
                trainer,
                value,
                rec.phenotype(),
                version,
                config,
                window_ticks,
                burn_in,
            )?;
            for w in windows {
                super::objective::validate_frozen_window(trainer, value, &w, config, version)?;
                cohort.window_trajectories.push(CpuCollectorTrajectoryId {
                    collector_run_id: shard.assignment.collector_run_id.clone(),
                    organism_id: id,
                });
                cohort.windows.push(w);
            }
        }
        if counters.len() as u64
            != u64::from(shard.assignment.sampling_counter_end) - u64::from(shard.assignment.sampling_counter_start)
        {
            return Err(invalid());
        }
    }
    Ok(cohort)
}

fn validate_decision(
    trainer: &CpuFoundationTrainer,
    dec: &CpuCollectedDecision,
    rec: &WorldOrganismRecord,
    assignment: &CpuCollectorAssignmentV1,
    config: PpoConfig,
) -> Result<(), TrainingError> {
    let seq = TrainingSequence {
        phenotype_hash: trainer.phenotype().phenotype_hash(),
        initial: dec.initial.clone(),
        ticks: vec![dec.replay_tick.clone()],
        burn_in_ticks: 0,
        memory_candidate_gain: trainer
            .phenotype()
            .candidate_decoder()
            .memory_channel()
            .map_or(0., |m| m.max_candidate_gain()),
    };
    let replay = trainer.evaluate_replay(&seq)?;
    let features = &replay.final_activations[0];
    let obj = cpu_ppo_objective(&replay.candidate_logits[0], &dec.action, 0., config)?;
    let mut sampled = sample_cpu_joint_action(
        trainer.phenotype(),
        dec.patch.pre_action().perception(),
        &replay.candidate_logits[0],
        assignment.sampling_seed,
        dec.sampling_counter.ok_or_else(invalid)?,
        config.temperature,
    )?;
    let speech = if sampled.motor_candidates[3].is_some() {
        decode_cpu_speech(&trainer, features, &dec.replay_tick.effective_weight_offsets)?
    } else {
        None
    };
    omit_silent_ancillary_vocal(&mut sampled, speech.as_ref())?;
    sampled.old_joint_log_probability = dec.action.old_joint_log_probability;
    let phys = dec.patch.outcome().measured_physiology.as_ref().ok_or_else(invalid)?;
    let receptors = phys.before.neural_receptor_frame(rec.phenotype())?;
    let credit =
        alife_core::OutcomeCreditPacket::from_sealed_patch(&dec.patch)?.with_biochemical_receptors(&receptors)?;
    let params = rec.phenotype().brain_genome.plasticity_parameters();
    let prof =
        params.action_candidate_credit_profile().map_or_else(|| params.receptor_profile(), |p| p.receptor_profile());
    let reward = prof.project(&credit.modulator().frame())?;
    if features.len() != dec.final_features.len()
        || features
            .iter()
            .zip(&dec.final_features)
            .any(|(a, b)| !b.is_finite() || (*a - *b).abs() > 2e-5 + 2e-4 * a.abs().max(b.abs()))
        || (obj.joint_log_probability - dec.action.old_joint_log_probability).abs() > 1e-2
        || sampled != dec.action
        || reward.to_bits() != dec.biological_reward.to_bits()
    {
        return Err(invalid());
    }
    Ok(())
}
