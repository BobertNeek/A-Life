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
