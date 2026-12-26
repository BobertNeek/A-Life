//! Prenatal checks on Standard2048 construction parameters. No simulated
//! decisions, adult state, fitness targets, or new random draws.
use super::*;

#[cfg(test)]
mod tests;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrenatalCircuit {
    Motor,
    WakingCredit,
    Learning,
    Sleep,
}

/// A replacement is returned only after validating the repaired expression.
/// The caller owns publication into the still-gestating child.
#[derive(Debug)]
pub enum PrenatalCheck {
    Unchanged,
    Intact,
    Restored(Box<CreatureGenome>),
}

impl PrenatalCircuit {
    pub const ALL: [Self; 4] = [Self::Motor, Self::WakingCredit, Self::Learning, Self::Sleep];

    fn monitors(self, index: u16) -> bool {
        match self {
            Self::Motor => index == BRAIN_MOTOR_HEAD_WIDTH_LOCUS,
            Self::WakingCredit => matches!(index, 5 | 81 | 85 | 86 | 90..=97),
            Self::Learning => matches!(index, 73 | 77..=80 | 98),
            Self::Sleep => matches!(index, 75 | 76 | 84 | 87),
        }
    }

    /// Only spontaneous changes have an unambiguous same-gamete control.
    /// Segregation, unmeasured traits and experimental weight graphs pass through.
    fn changed(self, child: &CreatureGenome) -> bool {
        child.provenance.ordinary_birth
            && child.foundation.brain_class_id == BrainCapacityClass::N2048_ID
            && !child.n2048_foundation_candidate.as_ref().is_some_and(|a| a.is_n2048_experimental_graph())
            && child.provenance.mutations.iter().any(|m| brain_index(m).is_some_and(|i| self.monitors(i)))
    }

    /// Check the actual diploid expression, including the selected motor layout
    /// and limits imposed by the inherited wiring. A quiet allele can be masked
    /// by the other copy. Neither the journal nor one allele alone proves loss.
    pub fn check(self, child: &CreatureGenome) -> Result<PrenatalCheck, ScaffoldContractError> {
        if !self.changed(child) {
            return Ok(PrenatalCheck::Unchanged);
        }
        let seed = child.conception_seed;
        let mutations = &child.provenance.mutations;
        let lost = self.inactive(&child.brain, seed)?;
        if lost.is_empty() {
            return Ok(PrenatalCheck::Intact);
        }
        let mut edits: Vec<_> =
            mutations.iter().filter(|m| brain_index(m).is_some_and(|i| lost.contains(&i))).collect();
        if edits.is_empty() {
            return Ok(PrenatalCheck::Intact);
        }

        // Recover only the affected positions from the gametes that actually
        // crossed. Reproducing again with mutation off changes the RNG stream.
        child.provenance.validate_contract()?;
        let mut brain = restore_loci(&child.brain, &edits)?;
        let already_inactive = self.inactive(&brain, seed)?;
        let control_credit = (self == Self::WakingCredit).then(|| brain.expressed_learning(seed)).transpose()?;
        let proposed = edits.len();
        // Replay and consolidation each need both multipliers. A different
        // zero factor in the inherited configuration can keep a route silent
        // even after restoring the mutation. Do not discard such variation.
        edits.retain(|record| {
            let MutationRecord::Continuous { locus_index: i, before, after, allele, .. } = **record else {
                return false;
            };
            if already_inactive.contains(&i) {
                return false;
            }
            match i {
                75 | 84 => !already_inactive.contains(&75) && !already_inactive.contains(&84),
                76 | 87 => !already_inactive.contains(&76) && !already_inactive.contains(&87),
                // Preserve compensating changes on the opposite homolog and
                // changes to lanes already silent in the same-gamete control.
                5 => allele != AlleleSide::Maternal || brain.plasticity.maternal_weight != 0.,
                BRAIN_MOTOR_HEAD_WIDTH_LOCUS | 86 => after < before,
                85 => after > before,
                90..=97 => control_credit.is_some_and(|p| p.receptor_profile().weights()[usize::from(i - 90)] != 0.),
                _ => true,
            }
        });
        if edits.is_empty() {
            return Ok(PrenatalCheck::Intact);
        }
        if edits.len() != proposed {
            brain = restore_loci(&child.brain, &edits)?;
        }
        let mut repaired = child.clone();
        repaired.brain = brain;
        repaired.provenance.mutations.retain(|m| !edits.contains(&m));
        // The pregnancy already has a bound foundation. For fixed N2048 the
        // route and plasticity ABI digests are constants (compute_abi_digests).
        // Rates, credit and withdrawal of sites within the eight-wide core
        // change the learning plan, never the trained addresses or decoders.
        // Recall gain is in the decoder digest. Rebind it, and keep full
        // admission for width expansions that can require extra wiring.
        let phenotype = repaired.express()?;
        if edits.iter().any(|m| brain_index(m) == Some(98))
            || (self == Self::Motor && phenotype.brain_genome.cognitive_architecture().motor_head_width() > 8)
        {
            repaired = repaired.bind_newborn_foundation()?;
        }
        Ok(PrenatalCheck::Restored(Box::new(repaired)))
    }

    fn inactive(self, brain: &BrainChromosome, seed: u64) -> Result<Vec<u16>, ScaffoldContractError> {
        let mut lost = Vec::new();
        let mut check = |index, disabled| {
            if disabled {
                lost.push(index);
            }
        };
        let architecture =
            || brain.expressed_architecture(seed, BrainCapacityClass::N2048_ID, &mut brain.neural_allocation()?);
        match self {
            Self::Motor => {
                // Widths 4 and 1 lost trained inputs in the Standard2048
                // expression trials. Head count alone does not disable eating.
                check(BRAIN_MOTOR_HEAD_WIDTH_LOCUS, architecture()?.motor_head_width() <= 4);
            }
            Self::WakingCredit => {
                let p = brain.expressed_learning(seed)?;
                check(5, brain.plasticity.expressed()? == 0.0);
                check(81, p.eligibility_decay() == 0.0);
                // The GPU clamps fast + delta. Excluding zero forces a change
                // even from a fresh zero bank with no signed credit.
                check(85, p.fast_bounds().0 > 0.0);
                check(86, p.fast_bounds().1 < 0.0);
                // Signed decoder overrides are separate. Do not require any
                // particular sign or lane on the general recurrent routes.
                if p.receptor_profile().weights().iter().all(|w| *w == 0.0) {
                    lost.extend(90..=97);
                }
            }
            Self::Learning => {
                let a = architecture()?;
                check(73, a.predictor_learning_rate() == 0.0);
                check(77, a.attention_learning_rate() == 0.0);
                check(78, a.concept_learning_rate() == 0.0);
                check(79, a.motor_learning_rate() == 0.0);
                check(80, a.structural_learning_rate() == 0.0);
                check(98, a.memory_candidate_bound() == 0.0);
            }
            Self::Sleep => {
                let a = architecture()?;
                let p = brain.expressed_learning(seed)?;
                check(75, a.sleep_replay_rate() == 0.0);
                check(76, a.sleep_consolidation_rate() == 0.0);
                check(84, p.sleep_replay_rate() == 0.0);
                check(87, p.sleep_staging_rate() == 0.0);
            }
        }
        Ok(lost)
    }
}

fn brain_index(record: &MutationRecord) -> Option<u16> {
    match record {
        MutationRecord::Continuous { chromosome: ChromosomeKind::Brain, locus_index, .. } => Some(*locus_index),
        _ => None,
    }
}

fn restore_loci(
    original: &BrainChromosome,
    mutations: &[&MutationRecord],
) -> Result<BrainChromosome, ScaffoldContractError> {
    let mut brain = original.clone();
    for &record in mutations {
        let MutationRecord::Continuous {
            chromosome: ChromosomeKind::Brain, locus_index, allele, before, after, ..
        } = *record
        else {
            continue;
        };
        // Never apply a stale journal entry to another value. Use the real
        // construction bounds, not the bounds recorded in the save.
        let replace = |index, value: f32, _: f32, lo: f32, hi: f32| {
            if index != locus_index {
                return Ok(value);
            }
            if value.to_bits() != after.to_bits()
                || !(lo..=hi).contains(&before)
                || (index == BRAIN_MOTOR_HEAD_WIDTH_LOCUS && before.fract() != 0.)
            {
                return Err(ScaffoldContractError::InvalidGeneticBounds);
            }
            Ok(before)
        };
        let construction = &mut brain.construction;
        let (plasticity, architecture, learning) = match allele {
            AlleleSide::Maternal => (
                &mut brain.plasticity.maternal,
                &mut construction.maternal_architecture,
                &mut construction.maternal_learning,
            ),
            AlleleSide::Paternal => (
                &mut brain.plasticity.paternal,
                &mut construction.paternal_architecture,
                &mut construction.paternal_learning,
            ),
        };
        match locus_index {
            5 => *plasticity = replace(5, *plasticity, 0.0, brain.plasticity.lower, brain.plasticity.upper)?,
            64..=80 | 98 => {
                // Position 98 is journaled in log space. Let the usual mapper
                // recover the exact legacy .5 value when its log matches.
                // expm1(ln1p(.5) as f32) alone loses one ULP.
                let other = if locus_index == 98 {
                    crate::genome::CognitiveArchitectureGenomeParameters::canonical_default()
                } else {
                    *architecture
                };
                *architecture = architecture.map_inherited_parameters(&other, BrainCapacityClass::N2048_ID, replace)?;
            }
            81..=97 => {
                // An inverted interval is reordered during crossover. Repair
                // must never reorder or widen an unrelated surviving allele.
                let (min, max) = learning.fast_bounds();
                if (locus_index == 85 && before >= max) || (locus_index == 86 && before <= min) {
                    return Err(ScaffoldContractError::InvalidGeneticBounds);
                }
                *learning = learning.map_inherited_parameters(learning, replace)?;
            }
            _ => return Err(ScaffoldContractError::InvalidGeneticBounds),
        }
    }
    Ok(brain)
}
