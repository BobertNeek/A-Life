use std::collections::HashSet;

use alife_core::{
    AlphaStoragePolicy, DevelopmentStage, DriveThresholdKind, EndocrineConstantKind, LegacyLobeKindV1,
    MotorAffordanceKind, SensorChannelKind,
};
use serde::Deserialize;

const MAX_DISPLAY_BYTES: usize = 64 * 1024;
const MAX_PARENTS: usize = 16;
const MAX_LOBES: usize = 17;
const MAX_PROJECTIONS: usize = 64;
const MAX_CHANNELS: usize = 32;
const MAX_GENES: usize = 32;
const MAX_MILESTONES: usize = 16;
const MAX_SYNAPSE_OVERRIDES: usize = 4_096;
const NANO512_NEURON_COUNT: u32 = 512;

macro_rules! wire_structs {
    ($(struct $name:ident $([$($der:ident),+])? { $($f:ident : $t:ty),* $(,)? })*) => {
        $(
            #[derive(Debug, Deserialize $(, $($der),+)?)]
            #[serde(deny_unknown_fields)]
            struct $name { $($f: $t),* }
        )*
    };
}

#[derive(Debug, Deserialize)]
enum LegacyLobeRatioPlanV1 {
    ClassDefault,
    RegistryRef(LegacyLobeRatioRegistryRefV1),
    InlineOverrides(Vec<LegacyLobeRatioOverrideV1>),
}

wire_structs! {
    struct LegacyBrainGenomeV1DisplayWire {
        schema_version: u16, id: u64, parent_genome_ids: Vec<u64>, lineage_id: Option<u64>,
        species_seed: u64, brain_class_id: u16, genetic_prior_seed: u64,
        seeds: LegacyGenomeSeedSetV1, lobe_ratios: LegacyLobeRatioPlanV1,
        macro_connectome_masks: Vec<LegacyMacroConnectomeMaskV1>,
        sparse_density_priors: Vec<LegacySparseDensityPriorV1>,
        alpha_mask: LegacyAlphaMaskV1, plasticity_mask: LegacyPlasticityMaskV1,
        plasticity_parameters: LegacyPlasticityParametersV1,
        cognitive_architecture: LegacyCognitiveArchitectureV1,
        endocrine_constants: Vec<LegacyEndocrineConstantGeneV1>,
        drive_thresholds: Vec<LegacyDriveThresholdGeneV1>,
        sensor_layout: LegacySensorLayoutV1,
        motor_affordances: Vec<LegacyMotorAffordanceGeneV1>,
        mutation_rates: LegacyMutationRatesV1, crossover: LegacyCrossoverPolicyV1,
        developmental_schedule: LegacyDevelopmentalScheduleV1,
        inheritance: LegacyInheritancePolicyV1,
    }
    struct LegacyGenomeSeedSetV1 {
        species_seed: u64, genome_id_seed: u64, genetic_prior_seed: u64,
        mutation_seed: u64, crossover_seed: u64, development_seed: u64, sensor_layout_seed: u64,
    }
    struct LegacyLobeRatioRegistryRefV1 { registry_id: u64, version: u16 }
    struct LegacyLobeRatioOverrideV1 { lobe: LegacyLobeKindV1, ratio: f32 }
    struct LegacyProjectionKeyV1 [Clone, Copy, PartialEq, Eq] { source_lobe: LegacyLobeKindV1, target_lobe: LegacyLobeKindV1 }
    struct LegacyMacroConnectomeMaskV1 { projection: LegacyProjectionKeyV1, enabled: bool, structural_growth_allowed: bool }
    struct LegacySparseDensityPriorV1 { projection: LegacyProjectionKeyV1, density: f32, max_active_synapse_share: f32 }
    struct LegacyAlphaMaskV1 {
        storage_policy: AlphaStoragePolicy, default_alpha: f32,
        projection_overrides: Vec<LegacyProjectionAlphaOverrideV1>,
        lobe_overrides: Vec<LegacyLobeAlphaOverrideV1>,
        tile_overrides: Vec<LegacyTileAlphaOverrideV1>,
        per_synapse_overrides: Vec<LegacySynapseAlphaOverrideV1>,
        dense_reference_opt_in: bool,
    }
    struct LegacyProjectionAlphaOverrideV1 { projection: LegacyProjectionKeyV1, alpha: f32 }
    struct LegacyLobeAlphaOverrideV1 { lobe: LegacyLobeKindV1, alpha: f32 }
    struct LegacyTileAlphaOverrideV1 { tile: LegacyTileAddressV1, alpha: f32 }
    struct LegacyTileAddressV1 { lobe: LegacyLobeKindV1, tile_index: u32 }
    struct LegacySynapseAlphaOverrideV1 { synapse: LegacySynapseAddressV1, alpha: f32, exceptional_reason: String }
    struct LegacySynapseAddressV1 { source: u32, target: u32 }
    struct LegacyPlasticityMaskV1 { oja_enabled: bool, hebbian_enabled: bool, projection_masks: Vec<LegacyProjectionPlasticityMaskV1> }
    struct LegacyProjectionPlasticityMaskV1 { projection: LegacyProjectionKeyV1, learning_rate_scale: f32, plasticity_enabled: bool }
    struct LegacyPlasticityParametersV1 {
        schema_version: u16, eligibility_decay: f32, base_learning_rate: f32, normalization_rate: f32,
        sleep_replay_rate: f32, modulator_sign: f32, fast_min: f32, fast_max: f32,
        sleep_staging_rate: f32, sleep_weight_limit: f32, sleep_fast_decay_rate: f32,
    }
    struct LegacyCognitiveArchitectureV1 {
        schema_version: u16, attention_capacity: u8, active_concept_limit: u16, active_gap_limit: u8,
        predictor_capacity: u16, predictor_learning_rate: f32, motor_head_count: u8, motor_head_width: u16,
        dendritic_branch_capacity: u16, structural_candidate_budget: u16, structural_edit_budget: u8,
        sleep_trigger_threshold: f32, sleep_replay_rate: f32, sleep_consolidation_rate: f32,
        attention_learning_rate: f32, concept_learning_rate: f32, motor_learning_rate: f32,
        structural_learning_rate: f32,
    }
    struct LegacyEndocrineConstantGeneV1 { kind: EndocrineConstantKind, value: f32 }
    struct LegacyDriveThresholdGeneV1 { kind: DriveThresholdKind, threshold: f32 }
    struct LegacySensorLayoutV1 { channels: Vec<LegacySensorChannelGeneV1> }
    struct LegacySensorChannelGeneV1 { kind: SensorChannelKind, receptor_count: u16, target_lobe: LegacyLobeKindV1, enabled_at_maturation: u8 }
    struct LegacyMotorAffordanceGeneV1 { kind: MotorAffordanceKind, enabled: bool, motor_lobe_units: u16, enabled_at_maturation: u8 }
    struct LegacyMutationRatesV1 { point: f32, structural: f32, lobe_ratio: f32, density: f32, alpha: f32, endocrine: f32, developmental_schedule: f32 }
    struct LegacyCrossoverPolicyV1 { enabled: bool, max_segments: u8, parent_mix_bias: f32 }
    struct LegacyDevelopmentalScheduleV1 {
        milestones: Vec<LegacyDevelopmentalMilestoneV1>, critical_periods: Vec<LegacyCriticalPeriodV1>,
        consolidation_cadence_ticks: u32, sleep_pressure_maturation_gate: f32,
    }
    struct LegacyDevelopmentalMilestoneV1 { stage: DevelopmentStage, begins_at: u64, maturation: f32, target_brain_class_id: Option<u16> }
    struct LegacyCriticalPeriodV1 { lobe: LegacyLobeKindV1, opens_at: u64, closes_at: u64, plasticity_bias: f32 }
    struct LegacyInheritancePolicyV1 {
        inherited_deja_vu_enabled: bool, species_culture_priors_enabled: bool,
        lamarckian_weights_enabled: bool, inherit_lifetime_consolidation: bool,
    }
}

fn ensure(cond: bool, msg: &str) -> Result<(), String> {
    if cond {
        Ok(())
    } else {
        Err(msg.to_string())
    }
}
fn normalized(v: f32) -> bool {
    v.is_finite() && (0.0..=1.0).contains(&v)
}
fn proj_raw(p: LegacyProjectionKeyV1) -> (u16, u16) {
    (p.source_lobe.raw(), p.target_lobe.raw())
}
fn all_unique<T: Eq + std::hash::Hash>(iter: impl IntoIterator<Item = T>) -> bool {
    let mut seen = HashSet::new();
    iter.into_iter().all(|v| seen.insert(v))
}

fn is_legacy_slice_a_projection(k: LegacyProjectionKeyV1) -> bool {
    use LegacyLobeKindV1::*;
    matches!(
        (k.source_lobe, k.target_lobe),
        (
            SensoryGrounding
                | AuditorySpeech
                | GlyphVision
                | HomeostaticRegulation
                | WorkingMemory
                | EpisodicMemory
                | LexiconConcept,
            CoreAssociation
        ) | (CoreAssociation, MotorArbitration | WorkingMemory | EpisodicMemory | LexiconConcept)
            | (MetabolicDrive, HomeostaticRegulation)
            | (MotorArbitration | HomeostaticRegulation, MotorArbitration)
            | (LexiconConcept, WorkingMemory)
            | (WorkingMemory, LexiconConcept)
    )
}

fn check_genes<T, K: Eq + std::hash::Hash>(
    values: &[T],
    key: impl Fn(&T) -> K,
    ok: impl Fn(&T) -> bool,
) -> Result<(), String> {
    ensure(
        values.len() <= MAX_GENES && all_unique(values.iter().map(key)) && values.iter().all(ok),
        "legacy genome gene collection is invalid",
    )
}

pub(crate) fn validate_legacy_nano512_genome_v1(
    bytes: &[u8],
    expected_genome_id: u64,
    expected_brain_class_id: u16,
    expected_lineage_id: Option<u64>,
) -> Result<(), String> {
    ensure(bytes.len() <= MAX_DISPLAY_BYTES, "legacy lineage genome exceeds the display-only byte bound")?;
    let g: LegacyBrainGenomeV1DisplayWire = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    ensure(
        g.schema_version == 1
            && g.id != 0
            && g.id == expected_genome_id
            && g.brain_class_id == 1
            && g.brain_class_id == expected_brain_class_id
            && g.lineage_id == expected_lineage_id
            && g.lineage_id != Some(0)
            && g.species_seed != 0
            && g.genetic_prior_seed != 0
            && g.parent_genome_ids.len() <= MAX_PARENTS
            && !g.parent_genome_ids.contains(&0),
        "legacy lineage genome identity or class is invalid",
    )?;
    let s = &g.seeds;
    ensure(
        ![
            s.species_seed,
            s.genome_id_seed,
            s.genetic_prior_seed,
            s.mutation_seed,
            s.crossover_seed,
            s.development_seed,
            s.sensor_layout_seed,
        ]
        .contains(&0)
            && s.species_seed == g.species_seed
            && s.genetic_prior_seed == g.genetic_prior_seed,
        "legacy lineage genome seed contract is invalid",
    )?;
    match &g.lobe_ratios {
        LegacyLobeRatioPlanV1::ClassDefault => {}
        LegacyLobeRatioPlanV1::RegistryRef(r) => {
            ensure(r.registry_id != 0 && r.version != 0, "legacy lobe ratio registry reference is invalid")?
        }
        LegacyLobeRatioPlanV1::InlineOverrides(o) => ensure(
            o.len() <= MAX_LOBES && all_unique(o.iter().map(|e| e.lobe.raw())) && o.iter().all(|e| normalized(e.ratio)),
            "legacy lobe ratio overrides are invalid",
        )?,
    }
    let (masks, densities) = (&g.macro_connectome_masks, &g.sparse_density_priors);
    ensure(
        !masks.is_empty()
            && masks.len() <= MAX_PROJECTIONS
            && densities.len() <= MAX_PROJECTIONS
            && all_unique(masks.iter().map(|m| proj_raw(m.projection)))
            && all_unique(densities.iter().map(|d| proj_raw(d.projection)))
            && masks.iter().all(|m| !m.structural_growth_allowed && is_legacy_slice_a_projection(m.projection))
            && densities.iter().all(|d| normalized(d.density) && normalized(d.max_active_synapse_share)),
        "legacy connectome metadata is invalid",
    )?;
    for m in masks {
        let count = densities.iter().filter(|d| d.projection == m.projection).count();
        ensure(
            (m.enabled && count == 1) || (!m.enabled && count == 0),
            "legacy connectome density contract is invalid",
        )?;
    }
    ensure(
        densities.iter().all(|d| masks.iter().any(|m| m.enabled && m.projection == d.projection)),
        "legacy connectome density has no enabled projection",
    )?;
    let a = &g.alpha_mask;
    ensure(
        (a.storage_policy != AlphaStoragePolicy::DenseDebugReference || a.dense_reference_opt_in)
            && normalized(a.default_alpha)
            && a.projection_overrides.len() <= MAX_PROJECTIONS
            && a.lobe_overrides.len() <= MAX_LOBES
            && a.tile_overrides.len() <= MAX_PROJECTIONS
            && a.per_synapse_overrides.len() <= MAX_SYNAPSE_OVERRIDES
            && a.projection_overrides.iter().all(|e| normalized(e.alpha) && is_legacy_slice_a_projection(e.projection))
            && a.lobe_overrides.iter().all(|e| {
                let _ = e.lobe.raw();
                normalized(e.alpha)
            })
            && a.tile_overrides.iter().all(|e| {
                let _ = e.tile.lobe.raw();
                normalized(e.alpha) && e.tile.tile_index < NANO512_NEURON_COUNT
            })
            && a.per_synapse_overrides.iter().all(|e| {
                normalized(e.alpha)
                    && e.synapse.source < NANO512_NEURON_COUNT
                    && e.synapse.target < NANO512_NEURON_COUNT
                    && !e.exceptional_reason.trim().is_empty()
                    && e.exceptional_reason.len() <= 256
            }),
        "legacy alpha mask is invalid",
    )?;
    let pm = &g.plasticity_mask;
    let _ = (pm.oja_enabled, pm.hebbian_enabled);
    ensure(
        pm.projection_masks.len() <= MAX_PROJECTIONS
            && all_unique(pm.projection_masks.iter().map(|e| proj_raw(e.projection)))
            && pm.projection_masks.iter().all(|e| {
                let _ = e.plasticity_enabled;
                is_legacy_slice_a_projection(e.projection) && normalized(e.learning_rate_scale)
            }),
        "legacy plasticity mask is invalid",
    )?;
    let p = &g.plasticity_parameters;
    ensure(
        p.schema_version == 1
            && [
                p.eligibility_decay,
                p.base_learning_rate,
                p.normalization_rate,
                p.sleep_replay_rate,
                p.modulator_sign,
                p.fast_min,
                p.fast_max,
                p.sleep_staging_rate,
                p.sleep_weight_limit,
                p.sleep_fast_decay_rate,
            ]
            .iter()
            .all(|v| v.is_finite())
            && normalized(p.eligibility_decay)
            && normalized(p.base_learning_rate)
            && p.base_learning_rate != 0.0
            && normalized(p.normalization_rate)
            && normalized(p.sleep_replay_rate)
            && matches!(p.modulator_sign, -1.0 | 1.0)
            && (-8.0..=8.0).contains(&p.fast_min)
            && (-8.0..=8.0).contains(&p.fast_max)
            && p.fast_min < p.fast_max
            && normalized(p.sleep_staging_rate)
            && p.sleep_staging_rate != 0.0
            && (0.0..=8.0).contains(&p.sleep_weight_limit)
            && p.sleep_weight_limit != 0.0
            && normalized(p.sleep_fast_decay_rate),
        "legacy plasticity parameters are invalid",
    )?;
    let c = &g.cognitive_architecture;
    ensure(
        c.schema_version == 1
            && (1..=16).contains(&c.attention_capacity)
            && (1..=512).contains(&c.active_concept_limit)
            && (1..=64).contains(&c.active_gap_limit)
            && (8..=512).contains(&c.predictor_capacity)
            && (1..=16).contains(&c.motor_head_count)
            && (1..=256).contains(&c.motor_head_width)
            && (1..=1_024).contains(&c.dendritic_branch_capacity)
            && (1..=512).contains(&c.structural_candidate_budget)
            && (1..=64).contains(&c.structural_edit_budget)
            && [
                c.predictor_learning_rate,
                c.sleep_trigger_threshold,
                c.sleep_replay_rate,
                c.sleep_consolidation_rate,
                c.attention_learning_rate,
                c.concept_learning_rate,
                c.motor_learning_rate,
                c.structural_learning_rate,
            ]
            .into_iter()
            .all(normalized),
        "legacy cognitive architecture is invalid",
    )?;
    check_genes(&g.endocrine_constants, |e| e.kind, |e| e.value.is_finite())?;
    check_genes(&g.drive_thresholds, |e| e.kind, |e| normalized(e.threshold))?;
    let ch = &g.sensor_layout.channels;
    ensure(
        !ch.is_empty()
            && ch.len() <= MAX_CHANNELS
            && all_unique(ch.iter().map(|e| e.kind))
            && ch.iter().all(|e| {
                let _ = e.target_lobe.raw();
                e.receptor_count > 0
                    && e.receptor_count <= NANO512_NEURON_COUNT as u16
                    && e.enabled_at_maturation <= 100
            }),
        "legacy sensor layout is invalid",
    )?;
    check_genes(
        &g.motor_affordances,
        |e| e.kind,
        |e| {
            (!e.enabled || e.motor_lobe_units > 0)
                && e.motor_lobe_units <= NANO512_NEURON_COUNT as u16
                && e.enabled_at_maturation <= 100
        },
    )?;
    let mr = &g.mutation_rates;
    ensure(
        [mr.point, mr.structural, mr.lobe_ratio, mr.density, mr.alpha, mr.endocrine, mr.developmental_schedule]
            .into_iter()
            .all(normalized),
        "legacy mutation rates are invalid",
    )?;
    ensure(
        normalized(g.crossover.parent_mix_bias) && (!g.crossover.enabled || g.crossover.max_segments > 0),
        "legacy crossover policy is invalid",
    )?;
    let ds = &g.developmental_schedule;
    ensure(
        !ds.milestones.is_empty()
            && ds.milestones.len() <= MAX_MILESTONES
            && ds.critical_periods.len() <= MAX_LOBES
            && ds.consolidation_cadence_ticks > 0
            && normalized(ds.sleep_pressure_maturation_gate),
        "legacy developmental schedule bounds are invalid",
    )?;
    let (mut prev_tick, mut prev_mat) = (0, 0.0);
    for (i, m) in ds.milestones.iter().enumerate() {
        let _ = m.stage;
        ensure(
            (i == 0 || m.begins_at > prev_tick)
                && normalized(m.maturation)
                && m.maturation >= prev_mat
                && m.target_brain_class_id.is_none_or(|id| id == 1),
            "legacy developmental milestone is invalid",
        )?;
        (prev_tick, prev_mat) = (m.begins_at, m.maturation);
    }
    ensure(
        ds.critical_periods.iter().all(|cp| {
            let _ = cp.lobe;
            cp.opens_at < cp.closes_at && normalized(cp.plasticity_bias)
        }),
        "legacy critical period is invalid",
    )?;
    let inh = &g.inheritance;
    let _ = (inh.inherited_deja_vu_enabled, inh.species_culture_priors_enabled);
    ensure(
        !inh.inherit_lifetime_consolidation || inh.lamarckian_weights_enabled,
        "legacy inheritance policy is invalid",
    )
}
