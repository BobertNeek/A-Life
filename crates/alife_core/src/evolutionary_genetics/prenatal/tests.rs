use super::*;

fn founder(seed: u64) -> CreatureGenome {
    let foundation = FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N2048_ID).unwrap();
    CreatureGenome::early_mammal_founder(seed, foundation).unwrap()
}

fn child() -> CreatureGenome {
    CreatureGenome::reproduce_with_mutation(&founder(117), &founder(331), 537, false).unwrap()
}

// Introduce valid, documented substitutions outside the spontaneous limits,
// retaining the actual gamete value and the normal construction transform.
fn inject(child: &mut CreatureGenome, position: u16, side: AlleleSide, proposed: f32) {
    let mut edit = |index, before, _, lower, upper| {
        if position != index || before == proposed {
            return Ok(before);
        }
        child.provenance.mutations.push(MutationRecord::Continuous {
            chromosome: ChromosomeKind::Brain,
            locus_index: index,
            allele: side,
            before,
            after: proposed,
            lower,
            upper,
        });
        Ok(proposed)
    };
    let c = &mut child.brain.construction;
    let (plasticity, arch, learning) = match side {
        AlleleSide::Maternal => {
            (&mut child.brain.plasticity.maternal, &mut c.maternal_architecture, &mut c.maternal_learning)
        }
        AlleleSide::Paternal => {
            (&mut child.brain.plasticity.paternal, &mut c.paternal_architecture, &mut c.paternal_learning)
        }
    };
    match position {
        5 => *plasticity = edit(5, *plasticity, 0.0, 0.0, 1.0).unwrap(),
        64..=80 | 98 => *arch = arch.map_inherited_parameters(arch, BrainCapacityClass::N2048_ID, edit).unwrap(),
        _ => *learning = learning.map_inherited_parameters(learning, edit).unwrap(),
    }
}

fn both(child: &mut CreatureGenome, position: u16, proposed: f32) {
    for side in [AlleleSide::Maternal, AlleleSide::Paternal] {
        inject(child, position, side, proposed);
    }
}

#[test]
fn prenatal_repairs_only_the_lost_mechanism_and_preserves_benign_changes() {
    use PrenatalCircuit::*;
    let mut control = child();
    inject(&mut control, 82, AlleleSide::Maternal, 0.015);
    inject(&mut control, 65, AlleleSide::Paternal, 21.);
    for (phase, locus, damage) in [
        (Motor, 69, 4.0),
        (Motor, 69, 1.0),
        (WakingCredit, 5, 0.0),
        (WakingCredit, 81, 0.0),
        (WakingCredit, 85, 0.01),
        (WakingCredit, 86, -0.01),
        (Learning, 73, 0.0),
        (Learning, 77, 0.0),
        (Learning, 78, 0.0),
        (Learning, 79, 0.0),
        (Learning, 80, 0.0),
        (Sleep, 75, 0.0),
        (Sleep, 76, 0.0),
        (Sleep, 84, 0.0),
        (Sleep, 87, 0.0),
    ] {
        let mut damaged = control.clone();
        both(&mut damaged, locus, damage);
        let before = damaged.express().unwrap();
        assert_ne!(before.brain_genome, control.express().unwrap().brain_genome);
        let PrenatalCheck::Restored(repaired) = phase.check(&damaged).unwrap() else {
            panic!("lost route at locus {locus}");
        };
        assert_eq!(*repaired, control, "locus {locus}");
        assert_eq!(damaged.express().unwrap(), before);
    }
}

#[test]
fn prenatal_credit_allows_sign_changes_and_partial_loss_but_detects_complete_cancellation() {
    let mut candidate = child();
    let check = PrenatalCircuit::WakingCredit;
    // A receptor with reversed sign still transmits information.
    inject(&mut candidate, 90, AlleleSide::Maternal, -1.0);
    assert!(matches!(check.check(&candidate), Ok(PrenatalCheck::Intact)));
    let control = child();
    let mut candidate = control.clone();
    let weights = *candidate.brain.construction.paternal_learning.receptor_profile().weights();
    for (i, weight) in weights.iter().enumerate() {
        inject(&mut candidate, 90 + i as u16, AlleleSide::Maternal, -*weight);
    }
    let expression = candidate.express().unwrap();
    assert_eq!(expression.brain_genome.plasticity_parameters().receptor_profile().weights(), &[0.0; 8]);
    let PrenatalCheck::Restored(repaired) = check.check(&candidate).unwrap() else {
        panic!("all eight general credit lanes cancelled");
    };
    assert_eq!(*repaired, control);
}

#[test]
fn prenatal_preserves_compensating_and_silent_changes_even_at_an_affected_position() {
    use AlleleSide::*;
    let mut candidate = child();
    both(&mut candidate, 85, -0.001);
    both(&mut candidate, 69, 6.);
    for lane in 90..=97 {
        both(&mut candidate, lane, if lane == 90 { 1. } else { 0. });
    }
    // These are the inherited settings. The other homolog can compensate
    // for part of a loss, and a previously silent lane can stay neutral.
    candidate.provenance.mutations.clear();
    inject(&mut candidate, 85, Paternal, -0.004);
    inject(&mut candidate, 69, Maternal, 7.);
    inject(&mut candidate, 91, Maternal, 0.125);
    inject(&mut candidate, 91, Paternal, -0.125);
    let expected = candidate.clone();
    inject(&mut candidate, 85, Maternal, 0.02);
    inject(&mut candidate, 69, Paternal, 1.);
    both(&mut candidate, 90, 0.);
    for circuit in [PrenatalCircuit::Motor, PrenatalCircuit::WakingCredit] {
        let PrenatalCheck::Restored(repaired) = circuit.check(&candidate).unwrap() else {
            panic!("damaged {circuit:?}");
        };
        candidate = *repaired;
    }
    assert_eq!(candidate, expected);
}

#[test]
fn prenatal_leaves_weak_legacy_settings_masked_alleles_and_novelty_intact() {
    let mut candidate = child();
    for check in PrenatalCircuit::ALL {
        assert!(matches!(check.check(&candidate), Ok(PrenatalCheck::Unchanged)));
    }
    both(&mut candidate, 87, 0.0);
    // Treat the silent staging rate as an inherited trait, without a new edit.
    candidate.provenance.mutations.clear();
    both(&mut candidate, 69, 5.);
    both(&mut candidate, 5, 0.00001);
    both(&mut candidate, 73, 0.00001);
    both(&mut candidate, 75, 0.00001);
    both(&mut candidate, 85, -0.00001);
    both(&mut candidate, 86, 0.00001);
    inject(&mut candidate, 79, AlleleSide::Paternal, 0.);
    let before = serde_json::to_vec(&candidate).unwrap();
    let expressed = candidate.express().unwrap();
    assert_eq!(expressed.brain_genome.plasticity_parameters().sleep_staging_rate(), 0.);
    assert_eq!(expressed.brain_genome.cognitive_architecture().motor_learning_rate(), 0.005);
    for check in PrenatalCircuit::ALL {
        assert!(matches!(check.check(&candidate), Ok(PrenatalCheck::Intact)));
    }
    assert_eq!(serde_json::to_vec(&candidate).unwrap(), before);
}

#[test]
fn prenatal_rejects_stale_journal_without_partially_repairing_the_genome() {
    let mut candidate = child();
    both(&mut candidate, 5, 0.);
    if let MutationRecord::Continuous { after, .. } = &mut candidate.provenance.mutations[1] {
        *after = 0.02;
    }
    let before = candidate.clone();
    assert!(matches!(
        PrenatalCircuit::WakingCredit.check(&candidate),
        Err(ScaffoldContractError::InvalidGeneticBounds)
    ));
    assert_eq!(candidate, before);
}

#[test]
fn prenatal_preserves_a_change_that_cannot_restore_an_inherited_silent_route() {
    let mut candidate = child();
    both(&mut candidate, 87, 0.);
    candidate.provenance.mutations.clear();
    both(&mut candidate, 76, 0.);
    let expected = candidate.clone();
    assert!(matches!(PrenatalCircuit::Sleep.check(&candidate), Ok(PrenatalCheck::Intact)));
    // Only replay can be restored here. Staging was already disabled.
    both(&mut candidate, 84, 0.);
    let PrenatalCheck::Restored(repaired) = PrenatalCircuit::Sleep.check(&candidate).unwrap() else {
        panic!("replay was switchable");
    };
    assert_eq!(*repaired, expected);
}

#[test]
fn prenatal_recall_uses_the_optional_log_locus_without_shifting_learning_positions() {
    let mut candidate = child();
    let construction = &mut candidate.brain.construction;
    for a in [&mut construction.maternal_architecture, &mut construction.paternal_architecture] {
        *a = a.with_memory_candidate_bound_v4(0.5).unwrap();
    }
    both(&mut candidate, 81, 0.625);
    let control = candidate.clone();
    both(&mut candidate, 98, 0.);
    assert_eq!(candidate.express().unwrap().brain_genome.cognitive_architecture().memory_candidate_bound(), 0.);
    let PrenatalCheck::Restored(repaired) = PrenatalCircuit::Learning.check(&candidate).unwrap() else {
        panic!("no recall contribution");
    };
    assert_eq!(*repaired, control);
}

#[test]
fn prenatal_catches_a_spontaneous_change_with_the_ordinary_mutation_policy() {
    // These lawful parents have little room for a negative change. The
    // existing mutation policy can displace their fast interval above zero.
    let narrow = |parent: &mut CreatureGenome| {
        let c = &mut parent.brain.construction;
        for p in [&mut c.maternal_learning, &mut c.paternal_learning] {
            *p = p.map_inherited_parameters(p, |i, value, _, _, _| Ok(if i == 85 { -0.001 } else { value })).unwrap();
        }
    };
    let (mut a, mut b) = (founder(117), founder(331));
    narrow(&mut a);
    narrow(&mut b);
    let candidate = (1..=1024)
        .map(|seed| CreatureGenome::reproduce(&a, &b, seed).unwrap())
        .find(|g| g.express().unwrap().brain_genome.plasticity_parameters().fast_bounds().0 > 0.)
        .expect("a spontaneous fast-min mutation");
    let PrenatalCheck::Restored(repaired) = PrenatalCircuit::WakingCredit.check(&candidate).unwrap() else {
        panic!("positive fast minimum would force a change with no credit");
    };
    assert_eq!(repaired.express().unwrap().brain_genome.plasticity_parameters().fast_bounds().0, -0.001);
    let mut expected = candidate.clone();
    narrow(&mut expected);
    expected.provenance.mutations.retain(|m| brain_index(m) != Some(85));
    assert_eq!(*repaired, expected);
    println!("spontaneous fast interval repair at conception seed {}", candidate.conception_seed);
}
