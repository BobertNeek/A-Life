//! Disposable, offline connection selection. This is a replay intervention,
//! not topology admission, native continuation, synaptogenesis or a GPU path.
use crate::{
    cpu::{CpuCanonicalHost, CpuFoundationTrainer},
    AdamWConfig, StageTrainableMask, TrainingReplayEvaluation, TrainingSequence,
};
use alife_core::*;
use alife_runtime::canonical_preparation::foundation_construction_development;
use alife_world::*;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, error::Error, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn identity(value: &impl Serialize) -> Result<String> {
    Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(value)?)))
}

fn shuffle_key(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LobeBudgetCapacity {
    pub lobe: u16,
    pub name: String,
    pub neurons: u32,
    pub available_recurrent_connections: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ResolvedLobeBudget {
    pub lobe: u16,
    pub requested: usize,
    pub selected: usize,
    pub constrained_by_existing_pool: bool,
}

/// Private mask and phenotype binding prevent accidental reinterpretation of a
/// plan as a new native phenotype or application to a different founder.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ConnectionBudgetPlan {
    phenotype: PhenotypeHash,
    selected: Vec<bool>,
    pub topology_identity: String,
    pub budgets: Vec<ResolvedLobeBudget>,
}

/// Only constructs a fresh public built-in founder. There is deliberately no
/// checkpoint, filesystem source, accepted founder or existing-individual input.
pub struct DisposableBudgetFounder {
    trainer: CpuFoundationTrainer,
    host: CpuCanonicalHost,
    seed: u64,
}

impl DisposableBudgetFounder {
    pub fn new(seed: u64) -> Result<Self> {
        if seed == 0 {
            return Err("experiment seed must be nonzero".into());
        }
        let mut config = CanonicalNewGameConfig::phase3(seed, 1)?;
        config.brain_class = BrainScaleTier::Standard2048;
        let capacity = BrainCapacityClass::n2048();
        let builtin = FoundationWeightAsset::builtin_n2048_v1(config.sensor_profile)?;
        let first = create_canonical_new_game_with_n2048_candidate(&config, &builtin)?;
        let record = first
            .world
            .organism_registry()
            .iter()
            .next()
            .ok_or("no founder")?;
        let genome = record.phenotype().brain_genome.clone();
        let development = foundation_construction_development(
            &genome,
            &capacity,
            &record.phenotype().development_state_at(Tick::ZERO)?,
        )?;
        let p =
            PhenotypeCompiler::compile(&genome, &capacity, &development, config.sensor_profile)?;
        let source = FoundationWeightAsset::from_trained_weights(
            &p,
            p.synapses().iter().map(|s| s.genetic_weight()).collect(),
            TrainingStageManifest::new(1, 1, 1),
        )?;
        let game = create_canonical_new_game_with_n2048_candidate(&config, &source)?;
        let (p, _) = PhenotypeCompiler::compile_n2048_foundation_candidate(
            genome,
            development,
            source.clone(),
        )?;
        // Native trainers require a nonempty mask. This wrapper exposes no
        // update method and run() verifies the entire optimizer is unchanged.
        let mask = StageTrainableMask::recurrent_only(&p)?;
        let trainer = CpuFoundationTrainer::new(p, source, mask, AdamWConfig::default())?;
        let host = CpuCanonicalHost::new_cohort(game, &trainer, (seed ^ (seed >> 32)) as u32)?;
        Ok(Self {
            trainer,
            host,
            seed,
        })
    }

    pub fn capacities(&self) -> Vec<LobeBudgetCapacity> {
        let p = self.trainer.phenotype();
        p.lobe_layout()
            .enabled_regions()
            .map(|r| LobeBudgetCapacity {
                lobe: r.kind.raw(),
                name: format!("{:?}", r.kind),
                neurons: r.len,
                available_recurrent_connections: p
                    .synapses()
                    .iter()
                    .filter(|s| {
                        s.kind() == CompiledSynapseKind::Recurrent && r.contains_neuron(s.target())
                    })
                    .count(),
            })
            .collect()
    }

    /// Exact per-lobe counts. Missing, extra, duplicate and infeasible budgets
    /// fail before selection. Scores are per compiled synapse, not teacher data.
    pub fn exact_plan(
        &self,
        budgets: &[(u16, usize)],
        scores: Option<&[f64]>,
    ) -> Result<ConnectionBudgetPlan> {
        let p = self.trainer.phenotype();
        if scores.is_some_and(|s| s.len() != p.synapses().len() || s.iter().any(|v| !v.is_finite()))
        {
            return Err("scores must be finite and match the compiled connection pool".into());
        }
        let requested: BTreeMap<_, _> = budgets.iter().copied().collect();
        let capacities = self.capacities();
        if requested.len() != budgets.len()
            || requested.len() != capacities.len()
            || capacities.iter().any(|c| {
                requested
                    .get(&c.lobe)
                    .is_none_or(|n| *n > c.available_recurrent_connections)
            })
        {
            return Err("provide exactly one feasible budget per enabled lobe".into());
        }
        let mut selected = vec![false; p.synapses().len()];
        for c in &capacities {
            let region = p
                .lobe_layout()
                .enabled_regions()
                .find(|r| r.kind.raw() == c.lobe)
                .unwrap();
            let mut ids = p
                .synapses()
                .iter()
                .enumerate()
                .filter(|(_, s)| {
                    s.kind() == CompiledSynapseKind::Recurrent && region.contains_neuron(s.target())
                })
                .map(|(i, _)| i)
                .collect::<Vec<_>>();
            ids.sort_unstable_by(|&a, &b| {
                scores
                    .map_or(std::cmp::Ordering::Equal, |s| s[b].total_cmp(&s[a]))
                    .then_with(|| {
                        shuffle_key(self.seed ^ a as u64).cmp(&shuffle_key(self.seed ^ b as u64))
                    })
                    .then(a.cmp(&b))
            });
            for &i in ids.iter().take(requested[&c.lobe]) {
                selected[i] = true;
            }
        }
        let topology_identity = identity(&(
            "disposable-connection-mask-v1",
            p.phenotype_hash(),
            &selected,
        ))?;
        Ok(ConnectionBudgetPlan {
            phenotype: p.phenotype_hash(),
            selected,
            topology_identity,
            budgets: capacities
                .iter()
                .map(|c| ResolvedLobeBudget {
                    lobe: c.lobe,
                    requested: requested[&c.lobe],
                    selected: requested[&c.lobe],
                    constrained_by_existing_pool: false,
                })
                .collect(),
        })
    }

    /// Fan-in here means a lobe's average budget, not a per-neuron degree.
    /// Saturation is explicit in every receipt; exact_plan never caps silently.
    pub fn capped_fan_in_plan(
        &self,
        fan_in: u32,
        scores: Option<&[f64]>,
    ) -> Result<ConnectionBudgetPlan> {
        if ![0, 16, 32, 48, 64].contains(&fan_in) {
            return Err("fan-in must be 0/16/32/48/64".into());
        }
        let capacities = self.capacities();
        let budgets = capacities
            .iter()
            .map(|c| {
                (
                    c.lobe,
                    (fan_in as usize * c.neurons as usize).min(c.available_recurrent_connections),
                )
            })
            .collect::<Vec<_>>();
        let mut plan = self.exact_plan(&budgets, scores)?;
        for (b, c) in plan.budgets.iter_mut().zip(capacities) {
            b.requested = fan_in as usize * c.neurons as usize;
            b.constrained_by_existing_pool = b.requested > b.selected;
        }
        Ok(plan)
    }

    /// The selected subgraph runs through the actual native CPU replay engine.
    /// Cancellation changes only detached offsets. It does not remove iteration
    /// work, alter the founder, train a connection, or bypass topology admission.
    pub fn intervene(
        &self,
        plan: &ConnectionBudgetPlan,
        sequence: &TrainingSequence,
    ) -> Result<TrainingSequence> {
        let p = self.trainer.phenotype();
        sequence.validate_for(p)?;
        if plan.phenotype != p.phenotype_hash()
            || plan.selected.len() != p.synapses().len()
            || sequence
                .ticks
                .iter()
                .any(|t| !t.structural_synapses.is_empty())
        {
            return Err("plan/source identity mismatch or unbudgeted structural edges".into());
        }
        let mut result = sequence.clone();
        for tick in &mut result.ticks {
            for (i, s) in p.synapses().iter().enumerate() {
                if s.kind() == CompiledSynapseKind::Recurrent && !plan.selected[i] {
                    tick.effective_weight_offsets[i] = -self.trainer.weights()[i];
                }
            }
        }
        result.validate_for(p)?;
        Ok(result)
    }

    /// Collect actual canonical-world frames; rank on the first half, evaluate
    /// interventions only on the later half. All world actions remain baseline.
    pub fn run(mut self, ticks: usize) -> Result<serde_json::Value> {
        if !(4..=256).contains(&ticks) {
            return Err("ticks must be 4..256".into());
        }
        let before = self.trainer.checkpoint();
        let source_identity = identity(&before)?;
        let collection_start = Instant::now();
        let mut scores = vec![0_f64; self.trainer.phenotype().synapses().len()];
        let mut rows = Vec::new();
        let mut warmup_rows = 0;
        for step in 0..ticks {
            let collected = self.host.step(&self.trainer, 1.)?;
            for d in collected.decisions {
                if step < ticks / 2 {
                    warmup_rows += 1;
                    for (i, s) in self.trainer.phenotype().synapses().iter().enumerate() {
                        scores[i] += (f64::from(d.initial.activations[s.source() as usize])
                            * f64::from(d.initial.activations[s.target() as usize])
                            * f64::from(s.genetic_weight()))
                        .abs();
                    }
                } else {
                    rows.push(TrainingSequence {
                        phenotype_hash: self.trainer.phenotype().phenotype_hash(),
                        initial: d.initial,
                        ticks: vec![d.replay_tick],
                        burn_in_ticks: 0,
                        memory_candidate_gain: self
                            .trainer
                            .phenotype()
                            .candidate_decoder()
                            .memory_channel()
                            .map_or(0., |m| m.max_candidate_gain()),
                    });
                }
            }
        }
        let collection_seconds = collection_start.elapsed().as_secs_f64();
        if warmup_rows == 0 || rows.is_empty() {
            return Err("no awake decisions in warmup or held-out collection".into());
        }
        let frame_identity = identity(&rows)?;
        let started = Instant::now();
        let baseline = rows
            .iter()
            .map(|q| self.trainer.evaluate_replay(q))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let baseline_seconds = started.elapsed().as_secs_f64();
        let baseline_logits = baseline
            .iter()
            .map(|e| &e.candidate_logits)
            .collect::<Vec<_>>();
        let baseline_identity = identity(&baseline_logits)?;
        let mut trials = Vec::new();
        for fan_in in [0, 16, 32, 48, 64] {
            for (mode, signal) in [
                ("seeded-control", None),
                ("past-coactivity", Some(scores.as_slice())),
            ] {
                let plan = self.capped_fan_in_plan(fan_in, signal)?;
                let started = Instant::now();
                let mut max_logit_delta = 0_f32;
                let mut changed_rows = 0;
                let mut state_hasher = Sha256::new();
                for (q, control) in rows.iter().zip(&baseline) {
                    let intervention = self.intervene(&plan, q)?;
                    state_hasher.update(serde_json::to_vec(&intervention)?);
                    let result = self.trainer.evaluate_replay(&intervention)?;
                    let delta = logit_delta(control, &result);
                    max_logit_delta = max_logit_delta.max(delta);
                    changed_rows += usize::from(delta > 0.);
                }
                trials.push(serde_json::json!({"requested_average_fan_in":fan_in, "selection":mode,
                    "topology_identity":plan.topology_identity, "effective_state_identity":format!("{:x}",state_hasher.finalize()),
                    "lobe_budgets":plan.budgets, "changed_replay_rows":changed_rows,
                    "max_candidate_logit_delta":max_logit_delta, "intervention_and_replay_seconds":started.elapsed().as_secs_f64()}));
            }
        }
        let baseline_after = rows
            .iter()
            .map(|q| self.trainer.evaluate_replay(q))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if self.trainer.checkpoint() != before || baseline_after != baseline {
            return Err("experiment changed retained baseline".into());
        }
        Ok(
            serde_json::json!({"schema_version":1,"experiment":"disposable-public-founder-connection-budget-replay",
            "backend":"native-cpu", "hardware":self.trainer.hardware_receipt(), "seed":self.seed,
            "world_ticks":ticks,"warmup_decisions":warmup_rows,"held_out_replay_rows":rows.len(),
            "source_state_identity":source_identity,"baseline_frame_identity":frame_identity,"baseline_logits_identity":baseline_identity,
            "selection_signal_identity":identity(&scores)?,
            "baseline_retained":true,"optimizer_updates":0,"world_policy":"baseline-only",
            "collection_seconds":collection_seconds,"baseline_replay_seconds":baseline_seconds,
            "capacity":self.capacities(),"trials":trials,
            "limits":["selection and reactivation only within the compiled recurrent pool; no new coordinates",
                "fan-in is an average per lobe; infeasible requests are explicitly capped",
                "route gating and cadence still apply; selected counts are capacity, not every-step firing counts",
                "detached replay from baseline states; no experimental world rollout or learning claim",
                "zeroed connections are still scanned; single-pass timings include intervention cloning/hashing and do not establish sparse throughput gains",
                "no checkpoint export, accepted-brain migration or GPU execution"]}),
        )
    }
}

fn logit_delta(a: &TrainingReplayEvaluation, b: &TrainingReplayEvaluation) -> f32 {
    a.candidate_logits
        .iter()
        .flatten()
        .zip(b.candidate_logits.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0., f32::max)
}
