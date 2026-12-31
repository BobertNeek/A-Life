use crate::fx::{conf, ns, phys, priv_cand, priv_frame, seal_patch};
use alife_core::*;

fn seal(cpu_pre: bool, cpu_decision: bool) -> Result<ExperiencePatch, ContractError> {
    let (id, seq, hash) = (OrganismId(7), ExperienceSequenceId(99), PhenotypeHash([11, 22, 33, 44]));
    let f = priv_frame(
        id,
        Tick::new(7),
        Vec3f::ZERO,
        vec![priv_cand(0, 4, ActionKind::Inspect, CandidateActionFamily::Inspect, ActionTarget::NONE, 0.8, 0.1, 1, 1)],
    );
    let class = BrainCapacityClass::n512();
    let genome = BrainGenome::scaffold(42, class.id());
    let dev = DevelopmentState::new(genome.id, f.tick(), ns(0.35));
    let pre = (if cpu_pre { PreActionSnapshot::from_cpu_neural_frame } else { PreActionSnapshot::from_neural_frame })(
        seq,
        class.id(),
        hash,
        genome.id,
        genome.schema_version,
        dev,
        f.clone(),
    )
    .unwrap();
    let cmd = f.candidates()[0].to_command(id, conf(0.8)).unwrap();
    let sel = NeuralActionSelection {
        candidate_index: 0,
        logit: 0.75,
        confidence: conf(0.8),
        active_tiles: 12,
        active_synapses: 144,
    };
    let dec = (if cpu_decision {
        DecisionSnapshot::from_cpu_neural_selection
    } else {
        DecisionSnapshot::from_neural_selection
    })(seq, hash, 7, 1, &f, sel, cmd)
    .unwrap();
    let out = PostActionOutcome::new(
        id,
        seq,
        Tick::new(8),
        true,
        phys(PhysicalContactKind::None, None, Vec3f::ZERO, 0.0),
        HomeostaticDelta::zero(),
        SignedValence::ZERO,
        ns(0.0),
        ns(0.0),
        SignedValence::ZERO,
        ns(0.0),
    )
    .unwrap();
    seal_patch(seq, pre, dec, out)
}

#[test]
fn sealed_domains_cannot_mix() {
    assert!(
        seal(true, false).is_err()
            && seal(false, true).is_err()
            && seal(false, false).is_ok()
            && seal(true, true).is_ok()
    );
}
