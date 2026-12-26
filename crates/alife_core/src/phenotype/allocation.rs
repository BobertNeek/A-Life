//! Birth-time expression on the immutable N2048 address map.
//! A withdrawn connection retains its coordinate and inherited weight. Neither
//! neural propagation nor learning can reactivate it during this lifetime.
use super::{BrainPhenotype, CompiledSynapse, CompiledSynapseKind};
use crate::{BrainCapacityClass, BrainClassId, LobeKind, N2048FoundationLayoutV1, NeuralAllocationV1};

/// Indexed by canonical synapse ID, before GPU or CPU target ordering.
#[derive(Debug, Clone, Default)]
pub struct RecurrentExpression {
    withdrawn: Vec<bool>,
}

impl RecurrentExpression {
    pub fn for_brain(brain: &BrainPhenotype) -> Self {
        let plan = brain.cognitive_architecture();
        Self::compile(
            brain.brain_class_id(),
            plan.allocation(),
            plan.motor_head_count(),
            plan.motor_head_width(),
            brain.synapses(),
        )
    }

    pub fn withdrawn(&self, canonical_id: usize) -> bool {
        self.withdrawn.get(canonical_id).copied().unwrap_or(false)
    }

    /// Pick functioning cells across tiles on the original address map.
    /// A fixed stride over a sparse layout can land on a cell with no
    /// efferents. Turning that cell off would leave its lobe unchanged.
    pub fn regional_sites(synapses: &[CompiledSynapse], kind: LobeKind) -> Vec<u32> {
        let layout = N2048FoundationLayoutV1::lobe_layout();
        let Some(region) = layout.region(kind) else { return Vec::new() };
        let mut degrees = vec![(0u32, 0u32); region.len as usize];
        for s in synapses {
            if !matches!(s.kind(), CompiledSynapseKind::Recurrent) {
                continue;
            }
            if region.contains_neuron(s.source()) {
                degrees[(s.source() - region.start) as usize].0 += 1;
            }
            if region.contains_neuron(s.target()) {
                degrees[(s.target() - region.start) as usize].1 += 1;
            }
        }
        let mut sites: Vec<_> = (region.start..region.start + region.len).collect();
        sites.sort_unstable_by_key(|&site| {
            let offset = site - region.start;
            let (outbound, inbound) = degrees[offset as usize];
            (outbound == 0, inbound == 0, offset % 16, std::cmp::Reverse(outbound), offset)
        });
        sites.truncate(NeuralAllocationV1::SITES_PER_REGION as usize);
        sites
    }

    /// Interleave the heads over planning cells with motor proposal
    /// afferents first. The trained tiling leaves some cells with no
    /// incoming synapses. Contiguous slices can retire only empty cells.
    /// Rank by connectivity and decoder coordinates, never by weights.
    pub fn planning_sites(synapses: &[CompiledSynapse]) -> Vec<u32> {
        let layout = N2048FoundationLayoutV1::lobe_layout();
        let motor = layout.region(LobeKind::ActionPlanning).expect("N2048 planning lobe");
        let temporal = layout.region(LobeKind::TemporalPredictive).expect("N2048 prediction lobe");
        let mut inputs = vec![(0_u32, 0_u32); motor.len as usize];
        for s in synapses {
            if matches!(s.kind(), CompiledSynapseKind::Recurrent) && motor.contains_neuron(s.target()) {
                let degree = &mut inputs[(s.target() - motor.start) as usize];
                degree.0 += u32::from(temporal.contains_neuron(s.source()));
                degree.1 += 1;
            }
        }
        let family_len = u32::from(N2048FoundationLayoutV1::CANDIDATE_MOTOR_UNITS_PER_FAMILY);
        let decoder_end = family_len * u32::from(N2048FoundationLayoutV1::CANDIDATE_FAMILY_COUNT);
        let mut sites: Vec<_> = (motor.start..motor.start + motor.len).collect();
        sites.sort_unstable_by_key(|&site| {
            let index = site - motor.start;
            let (proposal, total) = inputs[index as usize];
            (total == 0, index >= decoder_end, proposal == 0, index % family_len, std::cmp::Reverse(proposal), index)
        });
        sites
    }

    pub(super) fn compile(
        class: BrainClassId,
        allocation: NeuralAllocationV1,
        heads: u8,
        width: u16,
        synapses: &[CompiledSynapse],
    ) -> Self {
        use LobeKind::*;
        if width >= 8
            && allocation.sensory >= 0
            && allocation.association >= 0
            && allocation.working_context >= 0
            && allocation.recurrent_edges >= 0
        {
            return Self::default();
        }
        if class == BrainCapacityClass::N4096_RESEARCH_ID {
            // Site ranking and deterministic pruning depend on the original
            // graph's degrees and row order. Reserve rows must not participate.
            let mut inverse = vec![None; super::N4096ResearchLayoutV1::NEURON_COUNT as usize];
            for (old, new) in super::N4096ResearchLayoutV1::neuron_anchors().into_iter().enumerate() {
                inverse[new as usize] = Some(old as u32);
            }
            let mut original = Vec::new();
            let mut ids = Vec::new();
            for (id, s) in synapses.iter().enumerate() {
                if !matches!(s.kind(), CompiledSynapseKind::Recurrent) {
                    continue;
                }
                let original_id = |n: u32| inverse.get(n as usize).copied().flatten();
                if let (Some(src), Some(dst)) = (original_id(s.source()), original_id(s.target())) {
                    ids.push(id);
                    original.push(CompiledSynapse::new(
                        src,
                        dst,
                        s.genetic_weight(),
                        s.alpha(),
                        s.route_index(),
                        s.kind(),
                    ));
                }
            }
            let old = Self::compile(BrainCapacityClass::N2048_ID, allocation, heads, width, &original);
            let mut withdrawn = vec![false; synapses.len()];
            for (i, id) in ids.into_iter().enumerate() {
                withdrawn[id] = old.withdrawn(i);
            }
            return Self { withdrawn };
        }
        if class != BrainCapacityClass::N2048_ID {
            return Self::default();
        }
        let mut returning = vec![false; 2048];
        for (kind, change) in [
            (PerceptualIntegration, allocation.sensory),
            (MultimodalAssociation, allocation.association),
            (WorkingContextExecutive, allocation.working_context),
        ] {
            if change < 0 {
                for site in Self::regional_sites(synapses, kind).into_iter().take(usize::from(change.unsigned_abs())) {
                    returning[site as usize] = true;
                }
            }
        }
        let mut retired = vec![false; 2048];
        if width < 8 {
            let sites = Self::planning_sites(synapses);
            let heads = usize::from(heads);
            for &site in &sites[usize::from(width) * heads..8 * heads] {
                retired[site as usize] = true;
            }
        }
        let mut withdrawn = vec![false; synapses.len()];
        let mut remaining = usize::from(allocation.recurrent_edges.min(0).unsigned_abs());
        let mut available = Vec::new();
        for (id, s) in synapses.iter().enumerate() {
            if matches!(s.kind(), CompiledSynapseKind::Recurrent) {
                if returning[s.source() as usize] || retired[s.target() as usize] {
                    withdrawn[id] = true;
                } else if remaining > 0 {
                    available.push(id);
                }
            }
        }
        // Spread reductions over the whole remaining graph. The order depends
        // only on coordinates, never on the value of a trained weight.
        let mut index = 0;
        while remaining > 0 && !available.is_empty() {
            index = (index + 15401) % available.len();
            withdrawn[available.swap_remove(index)] = true;
            remaining -= 1;
        }
        Self { withdrawn }
    }
}
