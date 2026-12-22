//! Bounded, read-only access to the organism's acquired map.
use super::TopologySidecar;
use crate::{
    BrainPhenotype, CognitiveConceptActivation, CognitiveConceptView, CognitiveGapActivation, CognitiveGapView,
    NormalizedScalar, ScaffoldContractError,
};

#[derive(Debug, Clone, Copy)]
pub struct ActiveContextLimits {
    concepts: usize,
    gaps: usize,
}

impl ActiveContextLimits {
    pub fn for_brain(phenotype: &BrainPhenotype) -> Self {
        let plan = phenotype.cognitive_architecture();
        Self { concepts: plan.active_concept_limit().into(), gaps: plan.active_gap_limit().into() }
    }
}

fn bounded_best<'a, T>(
    items: impl Iterator<Item = &'a T>,
    cap: usize,
    cmp: impl Fn(&T, &T) -> std::cmp::Ordering,
) -> Vec<&'a T> {
    let mut sel: Vec<&T> = Vec::with_capacity(cap);
    for item in items {
        let at = sel.partition_point(|old| cmp(old, item).is_le());
        if at < cap {
            if sel.len() == cap {
                sel.pop();
            }
            sel.insert(at, item);
        }
    }
    sel
}

/// The same bounded working set supplies attention, candidate evidence and
/// the sealed context. Long-term concepts and gaps stay in the map.
pub fn active_topology(
    topology: &TopologySidecar,
    limits: ActiveContextLimits,
) -> Result<(CognitiveConceptView, CognitiveGapView), ScaffoldContractError> {
    let mut concept = CognitiveConceptView::default();
    let mut gap = CognitiveGapView::default();
    let concepts = bounded_best(topology.map().concepts().iter(), limits.concepts, |l, r| {
        (r.salience.raw() * r.confidence.raw())
            .total_cmp(&(l.salience.raw() * l.confidence.raw()))
            .then_with(|| l.id.raw().cmp(&r.id.raw()))
    });
    concept.active_concepts = concepts
        .into_iter()
        .map(|c| {
            Ok(CognitiveConceptActivation {
                concept_id: c.id,
                activation: c.salience,
                utility: NormalizedScalar::new(c.confidence.raw())?,
            })
        })
        .collect::<Result<_, ScaffoldContractError>>()?;
    concept.topology_digest = topology.diagnostics().canonical_digest;
    let sal = |g: &crate::UnresolvedGap| g.salience.raw().max(g.curiosity_voltage.raw());
    let gaps = bounded_best(
        topology.map().unresolved_gaps().iter().filter(|g| {
            matches!(g.status, crate::GapResolutionStatus::Open | crate::GapResolutionStatus::BiasingCuriosity)
        }),
        limits.gaps,
        |l, r| sal(r).total_cmp(&sal(l)).then_with(|| l.id.raw().cmp(&r.id.raw())),
    );
    gap.gap_voltage = NormalizedScalar::new(gaps.first().map_or(0.0, |g| sal(g)))?;
    gap.active_gaps = gaps
        .into_iter()
        .map(|g| {
            Ok(CognitiveGapActivation {
                gap_id: g.id,
                voltage: NormalizedScalar::new(sal(g))?,
                uncertainty: NormalizedScalar::new((1.0 - g.confidence.raw()).clamp(0.0, 1.0))?,
            })
        })
        .collect::<Result<_, ScaffoldContractError>>()?;
    Ok((concept, gap))
}
