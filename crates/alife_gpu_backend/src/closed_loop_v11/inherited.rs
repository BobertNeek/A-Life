//! Birth-only changes on a trained coordinate system. The foundation,
//! dendrites and inherited sparse edges remain individually addressable.
//! Acquired weights and KV contents are never passed to this module.

use super::*;
use alife_core::{CompiledSynapseKind, LobeKind, NeuralAllocationV1};

const INVALID: ScaffoldContractError = ScaffoldContractError::InvalidSparseProjectionSchema;

pub(super) fn build_branches(
    brain: &BrainPhenotype,
    inherited: DendriticBranchSet,
) -> Result<DendriticBranchSet, ScaffoldContractError> {
    let capacity = usize::from(brain.cognitive_architecture().dendritic_branch_capacity());
    let original = inherited.branches().len();
    if original > capacity {
        return Err(INVALID);
    }
    // New Standard2048 lives fill the space above the actual template.
    // A small imported brain can grow without crossing an arbitrary threshold.
    // Other capacity classes retain their own scaffold contracts.
    if brain.brain_class_id() != BrainCapacityClass::N2048_ID {
        return Ok(inherited);
    }
    let extra = capacity - original;
    if extra == 0 {
        return Ok(inherited);
    }
    inherited.validate_for_neuron_count(brain.neuron_count())?;
    let count = brain.neuron_count() as usize;
    let mut incoming = vec![Vec::new(); count];
    let mut used = vec![0; count];
    for branch in inherited.branches() {
        used[branch.target as usize] += 1;
    }
    let expression = alife_core::phenotype::RecurrentExpression::for_brain(brain);
    for (i, synapse) in brain.synapses().iter().enumerate() {
        if matches!(synapse.kind(), CompiledSynapseKind::Recurrent) && !expression.withdrawn(i) {
            incoming[synapse.target() as usize].push(synapse.source());
        }
    }
    let mut branches = inherited.branches().to_vec();
    let mut remaining = extra;
    for pass in 0..MAX_DENDRITIC_BRANCHES_PER_NEURON {
        // Spread the first additions across the brain before reusing a target.
        for i in 0..count {
            let target = (i * 257 + brain.candidate_decoder().motor_start() as usize) % count;
            let sources = &incoming[target];
            if used[target] == MAX_DENDRITIC_BRANCHES_PER_NEURON || sources.len() < 2 {
                continue;
            }
            let a = (pass + target) % sources.len();
            let b = (a + 1 + pass % (sources.len() - 1)) % sources.len();
            branches.push(DendriticBranch::new(
                target as u32,
                0.0,
                0.25,
                vec![DendriticInputRef::new(sources[a], 0.5)?, DendriticInputRef::new(sources[b], 0.5)?],
            )?);
            used[target] += 1;
            remaining -= 1;
            if remaining == 0 {
                return DendriticBranchSet::new(branches);
            }
        }
    }
    Err(INVALID)
}

pub(super) fn append_regional_connections(
    brain: &BrainPhenotype,
    edges: &mut Vec<GpuV11SparseEdge>,
) -> Result<(), ScaffoldContractError> {
    use LobeKind::*;
    let architecture = brain.cognitive_architecture();
    let allocation = architecture.allocation();
    let width = u32::from(architecture.motor_head_width());
    let heads = u32::from(architecture.motor_head_count());
    if brain.brain_class_id() != BrainCapacityClass::N2048_ID || (!allocation.has_regional_changes() && width == 8) {
        return Ok(());
    }
    let region = |kind| brain.lobe_layout().region(kind).filter(|r| r.enabled).ok_or(INVALID);
    let reserve = region(FlexibleReserve)?;
    let temporal = region(TemporalPredictive)?;
    let motor = region(ActionPlanning)?;
    if reserve.len < 96 || width * heads > motor.len {
        return Err(INVALID);
    }
    let expression = alife_core::phenotype::RecurrentExpression::for_brain(brain);
    let recurrent: Vec<_> = brain
        .synapses()
        .iter()
        .enumerate()
        .filter(|(i, s)| matches!(s.kind(), CompiledSynapseKind::Recurrent) && !expression.withdrawn(*i))
        .map(|(_, s)| s)
        .collect();
    let mut active_inputs = vec![false; brain.neuron_count() as usize];
    for s in &recurrent {
        active_inputs[s.target() as usize] = true;
    }
    for e in edges.iter() {
        active_inputs[e.target as usize] = true;
    }
    let mut occupied: std::collections::BTreeSet<_> =
        recurrent.iter().map(|s| (s.source(), s.target())).chain(edges.iter().map(|e| (e.source, e.target))).collect();
    let mut append = |source, target, weight, route| {
        edges.push(GpuV11SparseEdge { source, target, weight, route });
    };
    // A recruited relay receives and sends for the selected lobe. A
    // returning native site feeds the reserve. Its former projections are
    // disabled at compilation by RecurrentExpression, even under throttling.
    for (pool, (kind, change)) in [
        (PerceptualIntegration, allocation.sensory),
        (MultimodalAssociation, allocation.association),
        (WorkingContextExecutive, allocation.working_context),
    ]
    .into_iter()
    .enumerate()
    {
        if change == 0 {
            continue;
        }
        let sites = alife_core::phenotype::RecurrentExpression::regional_sites(brain.synapses(), kind);
        let base = reserve.start + pool as u32 * NeuralAllocationV1::SITES_PER_REGION as u32;
        for index in 0..u32::from(change.unsigned_abs()) {
            let site = *sites.get(index as usize).ok_or(INVALID)?;
            let relay = base + index;
            let route = u32::from(kind.raw());
            if occupied.insert((site, relay)) {
                append(site, relay, 0.5, if change > 0 { route } else { u32::from(FlexibleReserve.raw()) });
            }
            if change > 0 {
                if let Some(target) = (0..temporal.len)
                    .map(|i| temporal.start + (site * 17 + i) % temporal.len)
                    .find(|&target| occupied.insert((relay, target)))
                {
                    append(relay, target, 0.25, route);
                }
            }
        }
    }

    // Change the number of transmitting pairs across routes without moving
    // the trained arrays. Never reconnect a retired source or motor site.
    let mut remaining = allocation.recurrent_edges.max(0) as usize;
    for i in (0..101).flat_map(|start| (start..recurrent.len()).step_by(101)) {
        if remaining == 0 {
            break;
        }
        let s = recurrent[i];
        let route = u32::from(s.route_index());
        let targets = region(brain.projections()[route as usize].target_lobe())?;
        let target = targets.start + (s.target() - targets.start + 1) % targets.len;
        if target == s.source() || !active_inputs[target as usize] || !occupied.insert((s.source(), target)) {
            continue;
        }
        append(s.source(), target, 0.125_f32.copysign(s.genetic_weight()), route);
        remaining -= 1;
    }
    if remaining != 0 {
        return Err(INVALID);
    }

    // Narrower heads retire incoming connections in RecurrentExpression.
    if width > 8 {
        let sites = alife_core::phenotype::RecurrentExpression::planning_sites(brain.synapses());
        for index in 8 * heads..width * heads {
            let site = sites[index as usize];
            let route = u32::from(ActionPlanning.raw());
            // Each new planning cell gets a predictive input and a
            // lateral readout, including cells on previously empty tiles.
            // If a dense imported graph already supplies every possible
            // connection, preserve those paths without duplicating them.
            if let Some(input) = (0..temporal.len)
                .map(|i| temporal.start + (index * 17 + i) % temporal.len)
                .find(|&source| occupied.insert((source, site)))
            {
                append(input, site, 0.5, route);
            }
            if let Some(output) = (0..8)
                .map(|step| sites[((index + step * heads) % (8 * heads)) as usize])
                .find(|&target| occupied.insert((site, target)))
            {
                append(site, output, 0.125, route);
            }
        }
    }
    if edges.len() > alife_core::dendritic::max_vnext_sparse_edges(brain.neuron_count()) {
        return Err(INVALID);
    }
    Ok(())
}
