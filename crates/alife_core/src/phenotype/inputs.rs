//! Immutable compiler-input provenance and canonical identity.

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

use crate::{
    AlphaStoragePolicy, BrainCapacityClass, BrainClassId, BrainGenome, CanonicalDigestBuilder,
    ContractError::PhenotypeCompile, ContractResult, DevelopmentState, FoundationAbiBinding, FoundationAbiSelection,
    LegacyNano512CompatibilityAbiDescriptor, LobeRatioPlan, MigratedN2048FoundationV1Descriptor, SensorProfile,
    Validate,
};

const INPUTS_SCHEMA_VERSION: u16 = 6;
const INPUTS_DOMAIN: &[u8] = b"alife.phenotype.compiler-inputs.v6";

/// An explicit non-default application of immutable foundation weights.
///
/// `None` preserves the existing compiler behavior: exact weights for the
/// fixed Nano512 foundation and genome-derived weights for native layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FoundationWeightApplication {
    Nano512FounderOverlayV1 { seed: u64 },
}

validated_record! {
    #[derive(Debug, Clone, PartialEq, Serialize)]
    pub struct PhenotypeCompilerInputs {
        schema_version: u16,
        genome: BrainGenome,
        development: DevelopmentState,
        sensor_profile: SensorProfile,
        foundation_abi_selection: FoundationAbiSelection,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cognitive_channel_extension: Option<crate::CognitiveChannelExtensionV1>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        foundation_weight_application: Option<FoundationWeightApplication>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        n2048_candidate_asset: Option<crate::FoundationWeightAsset>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        live_policy: Option<super::N2048LivePolicyProvenanceV1>,
        capacity_class_id: BrainClassId,
        capacity_digest: [u64; 4],
        canonical_digest: [u64; 4],
    } => validate_decoded
}

impl PhenotypeCompilerInputs {
    fn validate_decoded(&self) -> ContractResult<()> {
        bail_if!(self.schema_version != INPUTS_SCHEMA_VERSION, PhenotypeCompile);
        self.validate_against(&BrainCapacityClass::production_for_id(self.capacity_class_id)?)
    }
    pub fn try_new_with_live_n2048_policy(
        genome: BrainGenome,
        capacity: &BrainCapacityClass,
        development: DevelopmentState,
        sensor_profile: SensorProfile,
        asset: crate::FoundationWeightAsset,
        provenance: super::N2048LivePolicyProvenanceV1,
    ) -> ContractResult<Self> {
        provenance.validate()?;
        let mut value = Self::try_new_with_n2048_candidate(genome, capacity, development, sensor_profile, asset)?;
        value.live_policy = Some(provenance);
        value.canonical_digest = value.recompute_digest()?;
        value.validate_against(capacity)?;
        Ok(value)
    }
    pub fn try_new_with_n2048_candidate(
        genome: BrainGenome,
        capacity: &BrainCapacityClass,
        development: DevelopmentState,
        sensor_profile: SensorProfile,
        asset: crate::FoundationWeightAsset,
    ) -> ContractResult<Self> {
        bail_if!(
            capacity.id() != BrainCapacityClass::N2048_ID
                || asset.manifest().capacity_class_id() != capacity.id()
                || asset.manifest().sensor_profile() != sensor_profile,
            PhenotypeCompile
        );
        asset.encode_canonical()?;
        let abi = FoundationAbiBinding::canonical_for_foundation_asset(capacity, &asset)?;
        let mut value = Self::try_new_with_foundation_abi(genome, capacity, development, sensor_profile, abi)?;
        value.n2048_candidate_asset = Some(asset);
        value.canonical_digest = value.recompute_digest()?;
        value.validate_against(capacity)?;
        Ok(value)
    }
    pub fn try_new(
        genome: BrainGenome,
        capacity: &BrainCapacityClass,
        development: DevelopmentState,
        sensor_profile: SensorProfile,
    ) -> ContractResult<Self> {
        let abi = FoundationAbiBinding::canonical_for_capacity(capacity)?;
        Self::try_new_with_foundation_abi(genome, capacity, development, sensor_profile, abi)
    }
    pub fn try_new_with_foundation_abi(
        genome: BrainGenome,
        capacity: &BrainCapacityClass,
        development: DevelopmentState,
        sensor_profile: SensorProfile,
        foundation_abi: FoundationAbiBinding,
    ) -> ContractResult<Self> {
        foundation_abi.validate_against(capacity)?;
        Self::try_new_with_foundation_selection(
            genome,
            capacity,
            development,
            sensor_profile,
            FoundationAbiSelection::CanonicalV2(foundation_abi),
        )
    }
    pub fn try_new_with_foundation_selection(
        genome: BrainGenome,
        capacity: &BrainCapacityClass,
        development: DevelopmentState,
        sensor_profile: SensorProfile,
        foundation_abi_selection: FoundationAbiSelection,
    ) -> ContractResult<Self> {
        Self::build(genome, capacity, development, sensor_profile, foundation_abi_selection, None)
    }
    fn build(
        genome: BrainGenome,
        capacity: &BrainCapacityClass,
        development: DevelopmentState,
        sensor_profile: SensorProfile,
        foundation_abi_selection: FoundationAbiSelection,
        foundation_weight_application: Option<FoundationWeightApplication>,
    ) -> ContractResult<Self> {
        capacity.validate_contract()?;
        genome.validate_contract()?;
        development.validate_contract()?;
        foundation_abi_selection.validate_against(capacity, sensor_profile)?;
        validate_weight_application(&foundation_abi_selection, foundation_weight_application)?;
        bail_if!(genome.brain_class_id != capacity.id() || development.genome_id != genome.id, PhenotypeCompile);
        SensorProfile::try_from_raw(sensor_profile.raw())?;
        let mut value = Self {
            schema_version: INPUTS_SCHEMA_VERSION,
            genome,
            development,
            sensor_profile,
            foundation_abi_selection,
            cognitive_channel_extension: None,
            foundation_weight_application,
            capacity_class_id: capacity.id(),
            n2048_candidate_asset: None,
            live_policy: None,
            capacity_digest: capacity.canonical_digest(),
            canonical_digest: [0; 4],
        };
        value.canonical_digest = value.recompute_digest()?;
        Ok(value)
    }
    pub(crate) fn try_new_with_legacy_foundation_compatibility_abi(
        genome: BrainGenome,
        capacity: &BrainCapacityClass,
        development: DevelopmentState,
        sensor_profile: SensorProfile,
        descriptor: LegacyNano512CompatibilityAbiDescriptor,
    ) -> ContractResult<Self> {
        Self::try_new_with_foundation_selection(
            genome,
            capacity,
            development,
            sensor_profile,
            FoundationAbiSelection::legacy_nano512(descriptor),
        )
    }
    pub(crate) fn try_new_with_migrated_n2048_foundation_v1(
        genome: BrainGenome,
        capacity: &BrainCapacityClass,
        development: DevelopmentState,
        sensor_profile: SensorProfile,
        descriptor: MigratedN2048FoundationV1Descriptor,
    ) -> ContractResult<Self> {
        Self::try_new_with_foundation_selection(
            genome,
            capacity,
            development,
            sensor_profile,
            FoundationAbiSelection::migrated_n2048(descriptor),
        )
    }
    pub(crate) fn try_new_with_nano512_founder_overlay(
        genome: BrainGenome,
        capacity: &BrainCapacityClass,
        development: DevelopmentState,
        sensor_profile: SensorProfile,
        descriptor: LegacyNano512CompatibilityAbiDescriptor,
        seed: u64,
    ) -> ContractResult<Self> {
        Self::build(
            genome,
            capacity,
            development,
            sensor_profile,
            FoundationAbiSelection::legacy_nano512(descriptor),
            Some(FoundationWeightApplication::Nano512FounderOverlayV1 { seed }),
        )
    }
    copy_getters! {
        canonical_digest: [u64; 4], sensor_profile: SensorProfile, capacity_class_id: BrainClassId,
        foundation_weight_application: Option<FoundationWeightApplication>,
        live_policy: Option<super::N2048LivePolicyProvenanceV1>,
    }
    ref_getters! {
        foundation_abi_selection: &FoundationAbiSelection, genome: &BrainGenome, development: &DevelopmentState,
    }
    opt_ref_getters! {
        cognitive_channel_extension: &crate::CognitiveChannelExtensionV1,
        n2048_candidate_asset: &crate::FoundationWeightAsset,
    }
    pub const fn foundation_abi(&self) -> &FoundationAbiSelection {
        &self.foundation_abi_selection
    }
    pub const fn legacy_foundation_compatibility_abi(&self) -> Option<&LegacyNano512CompatibilityAbiDescriptor> {
        self.foundation_abi_selection.legacy_nano512_compatibility_v1()
    }
    pub const fn migrated_n2048_foundation_v1(&self) -> Option<&MigratedN2048FoundationV1Descriptor> {
        self.foundation_abi_selection.migrated_n2048_foundation_v1()
    }
    pub fn validate_against(&self, capacity: &BrainCapacityClass) -> ContractResult<()> {
        let err = PhenotypeCompile;
        capacity.validate_contract()?;
        self.genome.validate_contract()?;
        self.development.validate_contract()?;
        self.foundation_abi_selection.validate_against(capacity, self.sensor_profile)?;
        bail_if!(self.cognitive_channel_extension.is_some(), err);
        validate_weight_application(&self.foundation_abi_selection, self.foundation_weight_application)?;
        if let Some(provenance) = self.live_policy {
            provenance.validate()?;
            bail_if!(capacity.id() != BrainCapacityClass::N2048_ID || self.n2048_candidate_asset.is_none(), err);
        }
        if let Some(asset) = &self.n2048_candidate_asset {
            asset.encode_canonical()?;
            let abi = self.foundation_abi_selection.canonical_v2().ok_or(err)?;
            bail_if!(
                capacity.id() != BrainCapacityClass::N2048_ID
                    || asset.manifest().capacity_class_id() != capacity.id()
                    || asset.manifest().sensor_profile() != self.sensor_profile
                    || abi.foundation_weight_asset() != Some(asset.asset_ref())
                    || self.foundation_weight_application.is_some()
                    || self.cognitive_channel_extension.is_some(),
                err
            );
        }
        crate::reject_if(
            self.schema_version != INPUTS_SCHEMA_VERSION
                || self.capacity_class_id != capacity.id()
                || self.capacity_digest != capacity.canonical_digest()
                || self.genome.brain_class_id != self.capacity_class_id
                || self.development.genome_id != self.genome.id
                || SensorProfile::try_from_raw(self.sensor_profile.raw()).is_err()
                || self.recompute_digest()? != self.canonical_digest,
            err,
        )
    }
    fn recompute_digest(&self) -> ContractResult<[u64; 4]> {
        let mut d = CanonicalDigestBuilder::new(INPUTS_DOMAIN);
        d.write_u16(self.schema_version);
        encode_genome(&mut d, &self.genome)?;
        encode_development(&mut d, &self.development)?;
        d.write_u16(self.sensor_profile.raw());
        self.foundation_abi_selection.write_canonical(&mut d);
        if let Some(extension) = self.cognitive_channel_extension {
            d.write_some();
            extension.write_canonical(&mut d);
        }
        if let Some(FoundationWeightApplication::Nano512FounderOverlayV1 { seed }) = self.foundation_weight_application
        {
            d.write_u8(1);
            d.write_u64(seed);
        }
        let language_codebook = self.foundation_abi_selection.language_codebook();
        if let Some(asset) = &self.n2048_candidate_asset {
            d.write_bytes(b"n2048-exact-candidate-v1");
            d.write_bytes(asset.digest().bytes());
        }
        if let Some(provenance) = self.live_policy {
            d.write_bytes(b"n2048-live-learned-policy-v1");
            d.write_u16(provenance.schema);
            d.write_bytes(provenance.birth_foundation_digest.bytes());
            d.write_u64(provenance.policy_version);
        }
        d.write_u32(language_codebook.id().0);
        d.write_blake3_u8s(language_codebook.canonical_digest());
        d.write_u16(self.capacity_class_id.raw());
        d.write_u64s(&self.capacity_digest);
        Ok(d.finish256())
    }
}

fn validate_weight_application(
    selection: &FoundationAbiSelection,
    application: Option<FoundationWeightApplication>,
) -> ContractResult<()> {
    match application {
        None => Ok(()),
        Some(FoundationWeightApplication::Nano512FounderOverlayV1 { seed })
            if seed != 0 && selection.legacy_nano512_compatibility_v1().is_some() =>
        {
            Ok(())
        }
        Some(_) => Err(PhenotypeCompile),
    }
}

fn encode_genome(d: &mut CanonicalDigestBuilder, g: &BrainGenome) -> ContractResult<()> {
    d.write_u16(g.schema_version);
    d.write_u64(g.id.0);
    d.write_seq(&g.parent_genome_ids, |d, id| d.write_u64(id.0));
    d.write_opt_with(g.lineage_id, |d, id| d.write_u64(id.0));
    d.write_u64(g.species_seed);
    d.write_u16(g.brain_class_id.raw());
    d.write_u64(g.genetic_prior_seed);
    d.write_f32s(&[
        g.innate_priority.reflex_strength,
        g.innate_priority.food_attraction,
        g.innate_priority.hazard_aversion,
    ])?;
    if !crate::genome::is_legacy_distance_gain(&g.procedural_distance_gain) {
        d.write_utf8("alife.procedural-distance-prior.v1");
        d.write_f32(g.procedural_distance_gain)?;
    }
    d.write_u64s(&[
        g.seeds.species_seed,
        g.seeds.genome_id_seed,
        g.seeds.genetic_prior_seed,
        g.seeds.mutation_seed,
        g.seeds.crossover_seed,
        g.seeds.development_seed,
        g.seeds.sensor_layout_seed,
    ]);
    g.neural_allocation.write_canonical(d);
    if let Some(wiring) = &g.inherited_wiring {
        wiring.write_canonical(d)?;
    }
    match &g.lobe_ratios {
        LobeRatioPlan::ClassDefault => d.write_u8(0),
        LobeRatioPlan::RegistryRef(r) => {
            d.write_u8(1);
            d.write_u64(r.registry_id);
            d.write_u16(r.version);
        }
        LobeRatioPlan::InlineOverrides(rows) => {
            d.write_u8(2);
            d.try_write_seq(rows, |d, r| {
                d.write_u16(r.lobe.raw());
                d.write_f32(r.ratio.raw())
            })?;
        }
    }
    d.write_seq(&g.macro_connectome_masks, |d, r| {
        encode_projection_key(d, r.projection);
        d.write_bools(&[r.enabled, r.structural_growth_allowed]);
    });
    d.try_write_seq(&g.sparse_density_priors, |d, r| {
        encode_projection_key(d, r.projection);
        d.write_f32s(&[r.density.raw(), r.max_active_synapse_share.raw()])
    })?;
    d.write_u8(match g.alpha_mask.storage_policy {
        AlphaStoragePolicy::HierarchicalSparse => 0,
        AlphaStoragePolicy::DenseDebugReference => 1,
    });
    d.write_f32(g.alpha_mask.default_alpha.raw())?;
    d.try_write_seq(&g.alpha_mask.projection_overrides, |d, r| {
        encode_projection_key(d, r.projection);
        d.write_f32(r.alpha.raw())
    })?;
    d.try_write_seq(&g.alpha_mask.lobe_overrides, |d, r| {
        d.write_u16(r.lobe.raw());
        d.write_f32(r.alpha.raw())
    })?;
    d.try_write_seq(&g.alpha_mask.tile_overrides, |d, r| {
        d.write_u16(r.tile.lobe.raw());
        d.write_u32(r.tile.tile_index);
        d.write_f32(r.alpha.raw())
    })?;
    d.try_write_seq(&g.alpha_mask.per_synapse_overrides, |d, r| {
        d.write_u32s(&[r.synapse.source.0, r.synapse.target.0]);
        d.write_f32(r.alpha.raw())?;
        d.write_utf8(&r.exceptional_reason);
        Ok(())
    })?;
    d.write_bools(&[
        g.alpha_mask.dense_reference_opt_in,
        g.plasticity_mask.oja_enabled,
        g.plasticity_mask.hebbian_enabled,
    ]);
    d.try_write_seq(&g.plasticity_mask.projection_masks, |d, r| {
        encode_projection_key(d, r.projection);
        d.write_f32(r.learning_rate_scale.raw())?;
        d.write_bool(r.plasticity_enabled);
        Ok(())
    })?;
    let p = g.plasticity_parameters();
    d.write_u16(p.schema_version());
    d.write_f32s(&[p.eligibility_decay(), p.base_learning_rate(), p.normalization_rate(), p.sleep_replay_rate()])?;
    d.write_f32s(p.receptor_profile().weights())?;
    let (fast_min, fast_max) = p.fast_bounds();
    d.write_f32s(&[fast_min, fast_max, p.sleep_staging_rate(), p.sleep_weight_limit(), p.sleep_fast_decay_rate()])?;
    if let Some(profile) = p.action_candidate_credit_profile() {
        d.write_utf8("alife.action-candidate-credit.v1");
        d.write_u8(profile.raw());
    }
    if let Some(policy) = p.decoder_lifetime_rate_policy() {
        policy.write_canonical(d)?;
    }
    g.cognitive_architecture().write_canonical(d)?;
    d.write_seq(&g.sensor_layout.channels, |d, r| {
        d.write_u8(r.kind.raw());
        d.write_u16s(&[r.receptor_count, r.target_lobe.raw()]);
        d.write_u8(r.enabled_at_maturation);
    });
    d.write_seq(&g.motor_affordances, |d, r| {
        d.write_u8(r.kind.raw());
        d.write_bool(r.enabled);
        d.write_u16(r.motor_lobe_units);
        d.write_u8(r.enabled_at_maturation);
    });
    let m = &g.mutation_rates;
    d.write_f32s(&[
        m.point.raw(),
        m.structural.raw(),
        m.lobe_ratio.raw(),
        m.density.raw(),
        m.alpha.raw(),
        m.endocrine.raw(),
        m.developmental_schedule.raw(),
    ])?;
    d.write_bool(g.crossover.enabled);
    d.write_u8(g.crossover.max_segments);
    d.write_f32(g.crossover.parent_mix_bias.raw())?;
    d.try_write_seq(&g.developmental_schedule.milestones, |d, r| {
        d.write_u8(r.stage.raw());
        d.write_u64(r.begins_at.0);
        d.write_f32(r.maturation.raw())?;
        d.write_opt_with(r.target_brain_class_id, |d, id| d.write_u16(id.raw()));
        Ok(())
    })?;
    d.try_write_seq(&g.developmental_schedule.critical_periods, encode_critical_period)?;
    d.write_u32(g.developmental_schedule.consolidation_cadence_ticks);
    d.write_f32(g.developmental_schedule.sleep_pressure_maturation_gate.raw())?;
    d.write_bools(&[
        g.inheritance.inherited_deja_vu_enabled,
        g.inheritance.species_culture_priors_enabled,
        g.inheritance.lamarckian_weights_enabled,
        g.inheritance.inherit_lifetime_consolidation,
    ]);
    Ok(())
}

pub(super) fn encode_development(d: &mut CanonicalDigestBuilder, state: &DevelopmentState) -> ContractResult<()> {
    d.write_u64s(&[state.genome_id.0, state.age_ticks.0]);
    d.write_f32(state.maturation.raw())?;
    d.write_seq(&state.enabled_lobes, |d, v| d.write_u16(v.raw()));
    d.write_seq(&state.active_sensor_channels, |d, v| d.write_u8(v.raw()));
    d.write_seq(&state.active_motor_affordances, |d, v| d.write_u8(v.raw()));
    d.try_write_seq(&state.open_critical_periods, encode_critical_period)?;
    d.write_u32s(&[state.sleep_cycle_count, state.consolidation_cycle_count]);
    d.write_opt_with(state.last_sleep_tick, |d, tick| d.write_u64(tick.0));
    Ok(())
}

fn encode_projection_key(d: &mut CanonicalDigestBuilder, key: crate::ProjectionKey) {
    d.write_u16s(&[key.source_lobe.raw(), key.target_lobe.raw()]);
}

fn encode_critical_period(d: &mut CanonicalDigestBuilder, row: &crate::CriticalPeriod) -> ContractResult<()> {
    d.write_u16(row.lobe.raw());
    d.write_u64s(&[row.opens_at.0, row.closes_at.0]);
    d.write_f32(row.plasticity_bias.raw())
}
