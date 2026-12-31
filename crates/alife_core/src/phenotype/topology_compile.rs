//! Canonical recurrent route admission, sparse coordinates, weights, and alpha policy.

use std::collections::{BTreeMap, BTreeSet};

use crate::canonical_digest::splitmix64;
use crate::{
    ActiveTilePolicy, BiologicalPriority, BrainGenome, ContractError, LobeKind, LobeLayout, ProjectionKey,
    ProjectionType, RoutingMask, UpdateCadence,
};

use super::{BrainCapacityClass, CompiledProjection, CompiledSynapse, CompiledSynapseKind, RouteBudgetReceipt};

type RecurrentCompilation = (Vec<CompiledProjection>, Vec<CompiledSynapse>, Vec<RouteBudgetReceipt>);

pub(super) fn compile_recurrent(
    genome: &BrainGenome,
    layout: &LobeLayout,
    capacity: &BrainCapacityClass,
) -> crate::ContractResult<RecurrentCompilation> {
    let mut masks = BTreeMap::new();
    for mask in &genome.macro_connectome_masks {
        let key = (mask.projection.source_lobe.raw(), mask.projection.target_lobe.raw());
        bail_if!(
            masks.insert(key, mask).is_some()
                || canonical_route(mask.projection).is_none()
                || mask.structural_growth_allowed,
            compile_error()
        );
    }
    let mut densities = BTreeMap::new();
    for density in &genome.sparse_density_priors {
        let key = (density.projection.source_lobe.raw(), density.projection.target_lobe.raw());
        bail_if!(
            density.density.raw() <= 0.0
                || density.max_active_synapse_share.raw() <= 0.0
                || densities.insert(key, density).is_some()
                || masks.get(&key).is_none_or(|mask| !mask.enabled),
            compile_error()
        );
    }
    for (key, mask) in &masks {
        bail_if!(mask.enabled != densities.contains_key(key), compile_error());
    }
    validate_alpha_keys(genome)?;
    if capacity.id() == BrainCapacityClass::N2048_ID {
        return compile_n2048_foundation(genome, layout, capacity, &masks, &densities);
    }
    let mut enabled = masks
        .values()
        .filter(|mask| mask.enabled)
        .map(|mask| {
            (
                canonical_route(mask.projection).expect("validated canonical route"),
                densities[&(mask.projection.source_lobe.raw(), mask.projection.target_lobe.raw())],
            )
        })
        .collect::<Vec<_>>();
    enabled.sort_by_key(|(route, _)| (route.priority.raw(), route.source_lobe.raw(), route.target_lobe.raw()));
    let mut projections = Vec::new();
    let mut synapses = Vec::new();
    let mut receipts = Vec::new();
    let execution = capacity.execution();
    let mut tile_total = 0_u32;
    for (route_index, (route, density)) in enabled.into_iter().enumerate() {
        let source = layout.region(route.source_lobe).filter(|region| region.enabled).ok_or_else(compile_error)?;
        let target = layout.region(route.target_lobe).filter(|region| region.enabled).ok_or_else(compile_error)?;
        let possible = u64::from(source.len) * u64::from(target.len);
        let density_count = (possible as f64 * f64::from(density.density.raw())).ceil() as u32;
        let share_count = (f64::from(execution.max_recurrent_synapses())
            * f64::from(density.max_active_synapse_share.raw()))
        .floor() as u32;
        let remaining = execution.max_recurrent_synapses().saturating_sub(synapses.len() as u32);
        let count = density_count.max(1).min(share_count.max(1)).min(remaining);
        bail_if!(count == 0, compile_error());
        let active_tiles = count.div_ceil(256).max(1);
        bail_if!(tile_total + active_tiles > execution.max_active_tiles(), compile_error());
        tile_total += active_tiles;
        let route_index = u16::try_from(route_index).map_err(|_| compile_error())?;
        let start = u32::try_from(synapses.len()).map_err(|_| compile_error())?;
        let mut rows = deterministic_tile_pairs(
            source.start,
            source.len,
            target.start,
            target.len,
            count,
            genome.genetic_prior_seed ^ u64::from(route_index),
            route.active_tile_policy,
        );
        rows.sort_unstable();
        for (source_neuron, target_neuron) in rows {
            let weight = genetic_weight(
                genome.genetic_prior_seed,
                route_index,
                source_neuron,
                target_neuron,
                route.projection_type,
            );
            let alpha = alpha_for(genome, route, source_neuron, target_neuron, target.start);
            synapses.push(CompiledSynapse::new(
                source_neuron,
                target_neuron,
                weight,
                alpha,
                route_index,
                CompiledSynapseKind::Recurrent,
            ));
        }
        let len = u32::try_from(synapses.len()).map_err(|_| compile_error())? - start;
        projections.push(CompiledProjection::new(
            route_index,
            route.source_lobe,
            route.target_lobe,
            route.projection_type,
            route.active_tile_policy,
            route.update_cadence,
            route.priority,
            0,
            start,
            len,
            active_tiles,
        ));
        receipts.push(RouteBudgetReceipt::exact(route_index, active_tiles, len, 0, 0));
    }
    Ok((projections, synapses, receipts))
}

fn compile_n2048_foundation(
    genome: &BrainGenome,
    layout: &LobeLayout,
    capacity: &BrainCapacityClass,
    masks: &BTreeMap<(u16, u16), &crate::MacroConnectomeMask>,
    densities: &BTreeMap<(u16, u16), &crate::SparseDensityPrior>,
) -> crate::ContractResult<RecurrentCompilation> {
    let specs = crate::N2048FoundationLayoutV1::route_specs();
    bail_if!(
        layout != &crate::N2048FoundationLayoutV1::lobe_layout()
            || masks.len() != specs.len()
            || densities.len() != specs.len()
            || capacity.execution().max_recurrent_synapses() < crate::N2048FoundationLayoutV1::RECURRENT_SYNAPSE_COUNT,
        compile_error()
    );
    let mut projections = Vec::with_capacity(specs.len());
    let mut synapses = Vec::with_capacity(crate::N2048FoundationLayoutV1::RECURRENT_SYNAPSE_COUNT as usize);
    let mut receipts = Vec::with_capacity(specs.len());
    let mut tile_total = 0_u32;
    for (index, spec) in specs.iter().copied().enumerate() {
        let key = (spec.source_lobe().raw(), spec.target_lobe().raw());
        let mask = masks.get(&key).ok_or_else(compile_error)?;
        let density = densities.get(&key).ok_or_else(compile_error)?;
        bail_if!(!mask.enabled || mask.structural_growth_allowed, compile_error());
        let source = layout.region(spec.source_lobe()).filter(|region| region.enabled).ok_or_else(compile_error)?;
        let target = layout.region(spec.target_lobe()).filter(|region| region.enabled).ok_or_else(compile_error)?;
        let possible = (u64::from(source.len) * u64::from(target.len)) as f32;
        let expected_density = spec.synapse_count() as f32 / possible;
        let expected_share =
            spec.synapse_count() as f32 / crate::N2048FoundationLayoutV1::RECURRENT_SYNAPSE_COUNT as f32;
        bail_if!(
            density.density.raw().to_bits() != expected_density.to_bits()
                || density.max_active_synapse_share.raw().to_bits() != expected_share.to_bits(),
            compile_error()
        );
        let route_index = u16::try_from(index).map_err(|_| compile_error())?;
        let start = u32::try_from(synapses.len()).map_err(|_| compile_error())?;
        let active_tiles = spec.synapse_count().div_ceil(256).max(1);
        tile_total = tile_total.checked_add(active_tiles).ok_or_else(compile_error)?;
        bail_if!(tile_total > capacity.execution().max_active_tiles(), compile_error());
        let route = RoutingMask::new(
            spec.source_lobe(),
            spec.target_lobe(),
            spec.projection_type(),
            spec.active_tile_policy(),
            spec.update_cadence(),
            spec.priority(),
        );
        let segments = crate::foundation::n2048_coordinate_segments(index)?;
        if segments.iter().map(|segment| segment.synapse_count()).sum::<u32>() != spec.synapse_count() {
            return Err(compile_error());
        }
        for segment in segments {
            let segment_source = source.start.checked_add(segment.source_offset()).ok_or_else(compile_error)?;
            let segment_target = target.start.checked_add(segment.target_offset()).ok_or_else(compile_error)?;
            bail_if!(
                segment.source_offset() + segment.source_len() > source.len
                    || segment.target_offset() + segment.target_len() > target.len,
                compile_error()
            );
            let mut rows = deterministic_tile_pairs(
                segment_source,
                segment.source_len(),
                segment_target,
                segment.target_len(),
                segment.synapse_count(),
                0xF0A0_DA71_2048_0001_u64
                    ^ u64::from(segment.legacy_route_ordinal())
                    ^ u64::from(density.density.raw().to_bits()).rotate_left(19),
                spec.active_tile_policy(),
            );
            rows.sort_unstable();
            for (source_neuron, target_neuron) in rows {
                let weight = genetic_weight(
                    genome.genetic_prior_seed,
                    segment.legacy_route_ordinal(),
                    source_neuron,
                    target_neuron,
                    spec.projection_type(),
                );
                let alpha = alpha_for(genome, route, source_neuron, target_neuron, target.start);
                synapses.push(CompiledSynapse::new(
                    source_neuron,
                    target_neuron,
                    weight,
                    alpha,
                    route_index,
                    CompiledSynapseKind::Recurrent,
                ));
            }
        }
        let len = u32::try_from(synapses.len()).map_err(|_| compile_error())? - start;
        bail_if!(len != spec.synapse_count(), compile_error());
        projections.push(CompiledProjection::new(
            route_index,
            spec.source_lobe(),
            spec.target_lobe(),
            spec.projection_type(),
            spec.active_tile_policy(),
            spec.update_cadence(),
            spec.priority(),
            0,
            start,
            len,
            active_tiles,
        ));
        receipts.push(RouteBudgetReceipt::exact(route_index, active_tiles, len, 0, 0));
    }
    bail_if!(synapses.len() != crate::N2048FoundationLayoutV1::RECURRENT_SYNAPSE_COUNT as usize, compile_error());
    Ok((projections, synapses, receipts))
}

pub(super) fn decoder_alpha(genome: &BrainGenome, motor_start: u32, neuron: u32) -> f32 {
    let route = RoutingMask::new(
        LobeKind::ActionPlanning,
        LobeKind::ActionPlanning,
        ProjectionType::MotorProposal,
        ActiveTilePolicy::EssentialReservation,
        UpdateCadence::Hot60Hz,
        BiologicalPriority::Essential,
    );
    alpha_for(genome, route, neuron, neuron, motor_start)
}

pub(super) const fn inherited_memory_decoder_alpha(genome: &BrainGenome) -> f32 {
    if genome.plasticity_mask.oja_enabled || genome.plasticity_mask.hebbian_enabled {
        1.0
    } else {
        0.0
    }
}

pub(super) fn canonical_route(key: ProjectionKey) -> Option<RoutingMask> {
    if let Some(spec) = crate::N2048FoundationLayoutV1::route_specs()
        .iter()
        .copied()
        .find(|spec| spec.source_lobe() == key.source_lobe && spec.target_lobe() == key.target_lobe)
    {
        return Some(RoutingMask::new(
            spec.source_lobe(),
            spec.target_lobe(),
            spec.projection_type(),
            spec.active_tile_policy(),
            spec.update_cadence(),
            spec.priority(),
        ));
    }
    let (projection_type, cadence) = match (key.source_lobe, key.target_lobe) {
        (LobeKind::PerceptualIntegration, LobeKind::TemporalPredictive) => {
            (ProjectionType::FeedForward, UpdateCadence::Hot60Hz)
        }
        (LobeKind::TemporalPredictive, LobeKind::ActionPlanning) => {
            (ProjectionType::MotorProposal, UpdateCadence::Hot60Hz)
        }
        (LobeKind::InteroceptiveMotivational, LobeKind::FlexibleReserve) => {
            (ProjectionType::Homeostatic, UpdateCadence::Hot10To30Hz)
        }
        (LobeKind::ActionPlanning, LobeKind::ActionPlanning) => {
            (ProjectionType::LateralInhibition, UpdateCadence::Hot60Hz)
        }
        _ => return None,
    };
    Some(RoutingMask::new(
        key.source_lobe,
        key.target_lobe,
        projection_type,
        ActiveTilePolicy::EssentialReservation,
        cadence,
        BiologicalPriority::Essential,
    ))
}

fn deterministic_tile_pairs(
    source_start: u32,
    source_len: u32,
    target_start: u32,
    target_len: u32,
    count: u32,
    seed: u64,
    policy: ActiveTilePolicy,
) -> Vec<(u32, u32)> {
    let source_tiles = source_len / 16;
    let target_tiles = target_len / 16;
    let available_tiles = u64::from(source_tiles) * u64::from(target_tiles);
    let tile_count = u64::from(count.div_ceil(256).max(1));
    debug_assert!(tile_count <= available_tiles);
    let policy_seed = seed ^ (u64::from(policy.raw()) << 56);
    let mut tile_step = (splitmix64(policy_seed) % available_tiles) | 1;
    while gcd(tile_step, available_tiles) != 1 {
        tile_step = (tile_step + 2) % available_tiles;
        if tile_step == 0 {
            tile_step = 1;
        }
    }
    let tile_start = splitmix64(policy_seed ^ 0xD1B5_4A32_D192_ED03) % available_tiles;
    let tiles = (0..tile_count).map(|index| (tile_start + index * tile_step) % available_tiles).collect::<Vec<_>>();
    (0..count)
        .map(|index| {
            let tile = tiles[index as usize % tiles.len()];
            let within = u64::from(index) / tile_count;
            let source_tile = tile / u64::from(target_tiles);
            let target_tile = tile % u64::from(target_tiles);
            (
                source_start + source_tile as u32 * 16 + (within / 16) as u32,
                target_start + target_tile as u32 * 16 + (within % 16) as u32,
            )
        })
        .collect()
}

fn genetic_weight(seed: u64, route: u16, source: u32, target: u32, projection: ProjectionType) -> f32 {
    let bits = splitmix64(seed ^ (u64::from(route) << 48) ^ (u64::from(source) << 16) ^ u64::from(target));
    let magnitude = 0.02 + ((bits >> 40) as f32 / ((1_u32 << 24) - 1) as f32) * 0.23;
    match projection {
        ProjectionType::LateralInhibition => -magnitude,
        ProjectionType::Homeostatic | ProjectionType::MotorProposal => magnitude,
        _ if bits & 1 == 0 => magnitude,
        _ => -magnitude,
    }
}

fn validate_alpha_keys(genome: &BrainGenome) -> crate::ContractResult<()> {
    let mut projections = BTreeSet::new();
    for row in &genome.alpha_mask.projection_overrides {
        if !projections.insert((row.projection.source_lobe.raw(), row.projection.target_lobe.raw())) {
            return Err(compile_error());
        }
    }
    let mut lobes = BTreeSet::new();
    for row in &genome.alpha_mask.lobe_overrides {
        bail_if!(!lobes.insert(row.lobe.raw()), compile_error());
    }
    let mut tiles = BTreeSet::new();
    for row in &genome.alpha_mask.tile_overrides {
        bail_if!(!tiles.insert((row.tile.lobe.raw(), row.tile.tile_index)), compile_error());
    }
    let mut synapses = BTreeSet::new();
    for row in &genome.alpha_mask.per_synapse_overrides {
        bail_if!(!synapses.insert((row.synapse.source.0, row.synapse.target.0)), compile_error());
    }
    let mut plasticity = BTreeSet::new();
    for row in &genome.plasticity_mask.projection_masks {
        bail_if!(
            !plasticity.insert((row.projection.source_lobe.raw(), row.projection.target_lobe.raw()))
                || !genome.macro_connectome_masks.iter().any(|mask| mask.enabled && mask.projection == row.projection),
            compile_error()
        );
    }
    Ok(())
}

fn alpha_for(genome: &BrainGenome, route: RoutingMask, source: u32, target: u32, target_start: u32) -> f32 {
    let base_alpha = if let Some(row) = genome
        .alpha_mask
        .per_synapse_overrides
        .iter()
        .find(|row| row.synapse.source.0 == source && row.synapse.target.0 == target)
    {
        row.alpha.raw()
    } else if let Some(row) = genome
        .alpha_mask
        .tile_overrides
        .iter()
        .find(|row| row.tile.lobe == route.target_lobe && row.tile.tile_index == (target - target_start) / 16)
    {
        row.alpha.raw()
    } else if let Some(row) = genome
        .alpha_mask
        .projection_overrides
        .iter()
        .find(|row| row.projection == ProjectionKey::new(route.source_lobe, route.target_lobe))
    {
        row.alpha.raw()
    } else if let Some(row) = genome.alpha_mask.lobe_overrides.iter().find(|row| row.lobe == route.target_lobe) {
        row.alpha.raw()
    } else if let Some(row) = genome.alpha_mask.lobe_overrides.iter().find(|row| row.lobe == route.source_lobe) {
        row.alpha.raw()
    } else {
        genome.alpha_mask.default_alpha.raw()
    };
    if !genome.plasticity_mask.oja_enabled && !genome.plasticity_mask.hebbian_enabled {
        return 0.0;
    }
    genome
        .plasticity_mask
        .projection_masks
        .iter()
        .find(|row| row.projection == ProjectionKey::new(route.source_lobe, route.target_lobe))
        .map_or(base_alpha, |row| if row.plasticity_enabled { base_alpha * row.learning_rate_scale.raw() } else { 0.0 })
}

pub(super) fn validate_alpha_matches(
    genome: &BrainGenome,
    projections: &[CompiledProjection],
    synapses: &[CompiledSynapse],
    layout: &LobeLayout,
) -> crate::ContractResult<()> {
    for row in &genome.alpha_mask.projection_overrides {
        bail_if!(
            !projections.iter().any(|projection| {
                projection.source_lobe() == row.projection.source_lobe
                    && projection.target_lobe() == row.projection.target_lobe
            }),
            compile_error()
        );
    }
    for row in &genome.alpha_mask.lobe_overrides {
        bail_if!(
            !synapses.iter().any(|synapse| {
                layout.lobe_by_neuron_index(synapse.source()).is_some_and(|lobe| lobe.kind == row.lobe)
                    || layout.lobe_by_neuron_index(synapse.target()).is_some_and(|lobe| lobe.kind == row.lobe)
            }),
            compile_error()
        );
    }
    for row in &genome.alpha_mask.tile_overrides {
        let region = layout.region(row.tile.lobe).filter(|region| region.enabled).ok_or_else(compile_error)?;
        bail_if!(
            row.tile.tile_index >= region.len / 16
                || !synapses.iter().any(|synapse| {
                    region.contains_neuron(synapse.target())
                        && (synapse.target() - region.start) / 16 == row.tile.tile_index
                }),
            compile_error()
        );
    }
    for row in &genome.alpha_mask.per_synapse_overrides {
        bail_if!(
            !synapses
                .iter()
                .any(|synapse| synapse.source() == row.synapse.source.0 && synapse.target() == row.synapse.target.0),
            compile_error()
        );
    }
    Ok(())
}

const fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a
}

const fn compile_error() -> ContractError {
    ContractError::PhenotypeCompile
}
