//! Consolidated alife_core integration test suite.

pub(crate) mod fx {
    use alife_core::*;

    pub fn ns(v: f32) -> NormalizedScalar {
        NormalizedScalar::new(v).unwrap()
    }
    pub fn conf(v: f32) -> Confidence {
        Confidence::new(v).unwrap()
    }
    pub fn val(v: f32) -> SignedValence {
        SignedValence::new(v).unwrap()
    }
    pub fn early_mammal_genome(seed: u64, fid: u64, fam: u64, class_id: BrainClassId) -> CreatureGenome {
        CreatureGenome::early_mammal_founder(seed, FoundationGeneticIdentity::new(fid, 1, fam, class_id).unwrap())
            .unwrap()
    }
    pub fn early_mammal_phenotype(seed: u64, fid: u64, fam: u64, class_id: BrainClassId) -> CreaturePhenotype {
        early_mammal_genome(seed, fid, fam, class_id).express().unwrap()
    }
    pub fn mature_tick(p: &CreaturePhenotype) -> Tick {
        Tick(u64::from(p.development.maturation_duration_ticks).div_ceil(120) * 120)
    }
    pub fn empty_bank() -> MemoryBank {
        MemoryBank::new(MemoryBankConfig::new(8, 64, 4, 0.72, conf(0.0)).unwrap()).unwrap()
    }
    pub fn default_pre_action(
        seq: ExperienceSequenceId,
        tier: BrainScaleTier,
        hash: PhenotypeHash,
        seed: u64,
        maturation: f32,
        frame: PerceptionFrame,
    ) -> PreActionSnapshot {
        let spec = BrainClassSpec::for_tier(tier);
        let genome = BrainGenome::scaffold(seed, spec.id);
        let dev = DevelopmentState::new(genome.id, frame.tick(), ns(maturation)).with_enabled_lobes([
            LobeKind::PerceptualIntegration,
            LobeKind::TemporalPredictive,
            LobeKind::ActionPlanning,
        ]);
        PreActionSnapshot::from_neural_frame(seq, spec.id, hash, genome.id, genome.schema_version, dev, frame).unwrap()
    }
    pub fn neural_sel(candidate_index: u16, logit: f32, confidence: f32) -> NeuralActionSelection {
        NeuralActionSelection {
            candidate_index,
            logit,
            confidence: conf(confidence),
            active_tiles: 8,
            active_synapses: 64,
        }
    }
    pub fn phys(
        contact: PhysicalContactKind,
        target_entity: Option<WorldEntityId>,
        displacement: Vec3f,
        energy_cost: f32,
    ) -> PhysicalActionOutcome {
        PhysicalActionOutcome {
            contact,
            target_entity,
            displacement,
            collision_normal: None,
            energy_cost: ns(energy_cost),
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn priv_cand(
        idx: u16,
        id: u32,
        kind: ActionKind,
        family: CandidateActionFamily,
        target: ActionTarget,
        c: f32,
        cost: f32,
        dmin: u32,
        dmax: u32,
    ) -> ActionCandidate {
        ActionCandidate::new(
            idx,
            ActionId(id),
            kind,
            family,
            CandidateObservationRef::None,
            target,
            CandidateFeatureVector::zero(),
            conf(c),
            ns(cost),
            DurationTicks::new(dmin),
            DurationTicks::new(dmax),
        )
        .unwrap()
    }
    pub fn priv_frame(
        organism: OrganismId,
        tick: Tick,
        pos: Vec3f,
        candidates: Vec<ActionCandidate>,
    ) -> PerceptionFrame {
        PerceptionFrame::new(
            organism,
            tick,
            SensorProfile::PrivilegedAffordanceV1,
            SensorySnapshot::new(organism, tick, pos, SensoryChannels::ZERO, Default::default()).unwrap(),
            BodySnapshot { pose: Pose::IDENTITY, velocity: Velocity::ZERO },
            HomeostaticSnapshot::baseline(tick),
            candidates,
            SensorProfileProvenance::new(SensorProfile::PrivilegedAffordanceV1, SensoryAbiVersion::CURRENT, tick)
                .unwrap(),
            Vec::new(),
        )
        .unwrap()
    }
    pub fn seal_patch(
        seq: ExperienceSequenceId,
        pre: PreActionSnapshot,
        dec: DecisionSnapshot,
        out: PostActionOutcome,
    ) -> Result<ExperiencePatch, ContractError> {
        ExperiencePatchBuilder::new(seq).record_pre_action(pre)?.record_decision(dec)?.record_outcome(out)?.seal()
    }
}

#[path = "suite/biochemical_graph_v2.rs"]
mod biochemical_graph_v2;
#[path = "suite/biochemistry_development.rs"]
mod biochemistry_development;
#[path = "suite/candidate_memory_retrieval.rs"]
mod candidate_memory_retrieval;
#[path = "suite/canonical_digest.rs"]
mod canonical_digest;
#[path = "suite/cpu_neural_evidence.rs"]
mod cpu_neural_evidence;
#[path = "suite/evolutionary_genetics.rs"]
mod evolutionary_genetics;
#[path = "suite/experience_neural_decision.rs"]
mod experience_neural_decision;
#[path = "suite/gpu_sleep_contracts.rs"]
mod gpu_sleep_contracts;
#[path = "suite/n2048_foundation_abi.rs"]
mod n2048_foundation_abi;
#[path = "suite/phenotype_compiler.rs"]
mod phenotype_compiler;
#[path = "suite/predictive_learning.rs"]
mod predictive_learning;
#[path = "suite/three_factor_learning.rs"]
mod three_factor_learning;
#[path = "suite/topological_map.rs"]
mod topological_map;
#[path = "suite/v11_cognitive_contracts.rs"]
mod v11_cognitive_contracts;
