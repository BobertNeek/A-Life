//! Immutable aggregate for one compiled production phenotype.

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

use crate::{
    genome::CognitiveArchitectureGenomeParameters, Blake3Digest, BrainCapacityClass, BrainClassId,
    CanonicalDigestBuilder, ContractError, ContractResult, FoundationAbiSelection, LanguageCodebookV1,
    LegacyNano512CompatibilityAbiDescriptor, LobeLayout, PhenotypeHash, SensorProfile,
};

use super::abi_validation::{
    canonical_recurrent_projection, classify_projection, compute_abi_digests, validate_decoder_synapse, ProjectionKind,
};
use super::{
    AuxiliaryDecoderPlan, CandidateDecoderPlan, CompiledBudgets, CompiledProjection, CompiledSynapse,
    CompiledSynapseKind, DecoderHeadKind, NeuronDynamics, PersistentAddressMap, PhenotypeCompilerInputs,
    PlasticityReceptorPlan, ReplayCapturePlan, SensorEncoderPlan, SleepConsolidationPlan,
};

const PHENOTYPE_SCHEMA_VERSION: u16 = 5;
const PHENOTYPE_DOMAIN: &[u8] = b"alife.brain.phenotype.v5";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CognitiveArchitecturePlan {
    parameters: CognitiveArchitectureGenomeParameters,
    #[serde(default, skip_serializing_if = "crate::NeuralAllocationV1::is_default")]
    allocation: crate::NeuralAllocationV1,
    #[serde(default, skip_serializing_if = "Option::is_none", with = "crate::dendritic::option_arc_wiring_serde")]
    inherited_wiring: Option<std::sync::Arc<crate::dendritic::InheritedNeuralWiring>>,
}

impl CognitiveArchitecturePlan {
    pub(super) fn compile(genome: &crate::BrainGenome, capacity: &BrainCapacityClass) -> ContractResult<Self> {
        let plan = Self {
            parameters: *genome.cognitive_architecture(),
            allocation: genome.neural_allocation,
            inherited_wiring: genome.inherited_wiring.clone(),
        };
        plan.validate_against(capacity)?;
        Ok(plan)
    }
    pub fn inherited_wiring(&self) -> Option<&crate::dendritic::InheritedNeuralWiring> {
        self.inherited_wiring.as_deref()
    }
    copy_getters! { allocation: crate::NeuralAllocationV1 }
    delegate_getters! {
        parameters =>
        schema_version: u16, motor_layout_schema_version: u16, grip_proprioception: bool,
        memory_candidate_bound: f32, grounded_orientation_repertoire: bool, attention_capacity: u8,
        active_concept_limit: u16, active_gap_limit: u8, predictor_capacity: u16, predictor_learning_rate: f32,
        motor_head_count: u8, motor_head_width: u16, dendritic_branch_capacity: u16, structural_candidate_budget: u16,
        structural_edit_budget: u8, sleep_trigger_threshold: f32, sleep_replay_rate: f32, sleep_consolidation_rate: f32,
        attention_learning_rate: f32, concept_learning_rate: f32, motor_learning_rate: f32, structural_learning_rate: f32,
    }

    /// Architecture rates are relative to the ancestral setting. Apply them
    /// after the inherited receptor and critical period policy. A fixed
    /// connection therefore stays fixed, including under elevated regional gain.
    pub fn regional_learning_gain(&self, source: crate::LobeKind, target: crate::LobeKind) -> f32 {
        use crate::LobeKind::*;
        let defaults = CognitiveArchitectureGenomeParameters::canonical_default();
        // N2048 sensory afferents originate in the perceptual lobe. It has
        // no incoming recurrent projection. Motor readouts share the gain
        // of the action-planning lobe.
        match (source, target) {
            (_, ActionPlanning) => self.motor_learning_rate() / defaults.motor_learning_rate(),
            (PerceptualIntegration, _) | (_, PerceptualIntegration) => {
                self.attention_learning_rate() / defaults.attention_learning_rate()
            }
            (MultimodalAssociation, _) | (_, MultimodalAssociation) => {
                self.concept_learning_rate() / defaults.concept_learning_rate()
            }
            _ => 1.0,
        }
    }

    pub fn replay_learning_gain(&self) -> f32 {
        self.sleep_replay_rate() / CognitiveArchitectureGenomeParameters::canonical_default().sleep_replay_rate()
    }

    pub fn consolidation_gain(&self) -> f32 {
        self.sleep_consolidation_rate()
            / CognitiveArchitectureGenomeParameters::canonical_default().sleep_consolidation_rate()
    }

    pub fn structural_learning_gain(&self) -> f32 {
        self.structural_learning_rate()
            / CognitiveArchitectureGenomeParameters::canonical_default().structural_learning_rate()
    }
    pub(crate) fn validate_against(&self, capacity: &BrainCapacityClass) -> ContractResult<()> {
        self.allocation.validate_for_class(capacity.id())?;
        if let Some(wiring) = self.inherited_wiring() {
            wiring.validate(capacity.id(), self.dendritic_branch_capacity())?;
        }
        self.parameters.validate_for_brain_class(capacity.id())
    }
    fn write_canonical(&self, digest: &mut CanonicalDigestBuilder) -> ContractResult<()> {
        self.allocation.write_canonical(digest);
        if let Some(wiring) = self.inherited_wiring() {
            wiring.write_canonical(digest)?;
        }
        self.parameters.write_canonical(digest)
    }
}

validated_record! {
    #[derive(Debug, Clone, PartialEq, Serialize)]
    pub struct BrainPhenotype {
        schema_version: u16,
        compiler_inputs_digest: [u64; 4],
        brain_class_id: BrainClassId,
        neuron_count: u32,
        microstep_count: u8,
        sensor_profile: SensorProfile,
        foundation_abi_selection: FoundationAbiSelection,
        language_codebook: LanguageCodebookV1,
        cognitive_architecture: CognitiveArchitecturePlan,
        lobe_layout: LobeLayout,
        projections: Vec<CompiledProjection>,
        synapses: Vec<CompiledSynapse>,
        neuron_dynamics: Vec<NeuronDynamics>,
        sensor_encoder: SensorEncoderPlan,
        decoder: CandidateDecoderPlan,
        speech_decoder: Option<AuxiliaryDecoderPlan>,
        memory_decoder: Option<AuxiliaryDecoderPlan>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cognitive_decoder: Option<AuxiliaryDecoderPlan>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cognitive_channel_plan: Option<crate::CognitiveChannelPlanV1>,
        plasticity_receptors: Vec<PlasticityReceptorPlan>,
        replay_capture_plan: ReplayCapturePlan,
        sleep_consolidation_plan: SleepConsolidationPlan,
        plasticity_plan_digest: [u64; 4],
        persistent_address_map: PersistentAddressMap,
        route_abi_digest: Blake3Digest,
        plasticity_abi_digest: Blake3Digest,
        budgets: CompiledBudgets,
        phenotype_hash: PhenotypeHash,
    } => validate_decoded
}

impl BrainPhenotype {
    fn validate_decoded(&self) -> ContractResult<()> {
        self.validate_against(&BrainCapacityClass::production_for_id(self.brain_class_id)?)
    }
    copy_getters! {
        schema_version: u16, brain_class_id: BrainClassId, neuron_count: u32, microstep_count: u8,
        sensor_profile: SensorProfile, compiler_inputs_digest: [u64; 4], phenotype_hash: PhenotypeHash,
        plasticity_plan_digest: [u64; 4], route_abi_digest: Blake3Digest, plasticity_abi_digest: Blake3Digest,
    }
    ref_getters! {
        lobe_layout: &LobeLayout, foundation_abi_selection: &FoundationAbiSelection,
        language_codebook: &LanguageCodebookV1, cognitive_architecture: &CognitiveArchitecturePlan,
        sensor_encoder: &SensorEncoderPlan, replay_capture_plan: &ReplayCapturePlan,
        sleep_consolidation_plan: &SleepConsolidationPlan, persistent_address_map: &PersistentAddressMap,
        budgets: &CompiledBudgets,
    }
    slice_getters! {
        projections: &[CompiledProjection], synapses: &[CompiledSynapse],
        neuron_dynamics: &[NeuronDynamics], plasticity_receptors: &[PlasticityReceptorPlan],
    }
    opt_ref_getters! {
        speech_decoder: &AuxiliaryDecoderPlan, memory_decoder: &AuxiliaryDecoderPlan,
        cognitive_decoder: &AuxiliaryDecoderPlan, cognitive_channel_plan: &crate::CognitiveChannelPlanV1,
    }

    /// Effective neural resources after reserve transfers. Projection indices
    /// and trained addresses continue to refer to the immutable lobe_layout.
    pub fn functional_region_len(&self, kind: crate::LobeKind) -> u32 {
        use crate::LobeKind::*;
        let allocation = self.cognitive_architecture().allocation();
        let delta = match kind {
            PerceptualIntegration => allocation.sensory,
            MultimodalAssociation => allocation.association,
            WorkingContextExecutive => allocation.working_context,
            FlexibleReserve => -(allocation.sensory + allocation.association + allocation.working_context),
            _ => 0,
        };
        self.lobe_layout.region(kind).map_or(0, |region| region.len.saturating_add_signed(i32::from(delta)))
    }
    pub const fn foundation_abi(&self) -> &FoundationAbiSelection {
        &self.foundation_abi_selection
    }
    pub const fn legacy_foundation_compatibility_abi(&self) -> Option<&LegacyNano512CompatibilityAbiDescriptor> {
        self.foundation_abi_selection.legacy_nano512_compatibility_v1()
    }
    pub const fn migrated_n2048_foundation_v1(&self) -> Option<&crate::MigratedN2048FoundationV1Descriptor> {
        self.foundation_abi_selection.migrated_n2048_foundation_v1()
    }
    pub const fn cognitive_architecture_plan(&self) -> &CognitiveArchitecturePlan {
        self.cognitive_architecture()
    }
    pub const fn candidate_decoder(&self) -> &CandidateDecoderPlan {
        &self.decoder
    }
    pub fn effective_sleep_staging_rate(&self) -> f32 {
        (self.sleep_consolidation_plan().staging_rate() * self.cognitive_architecture().consolidation_gain()).min(1.0)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_new_assembled(
        inputs: &PhenotypeCompilerInputs,
        capacity: &BrainCapacityClass,
        neuron_count: u32,
        microstep_count: u8,
        lobe_layout: LobeLayout,
        projections: Vec<CompiledProjection>,
        synapses: Vec<CompiledSynapse>,
        neuron_dynamics: Vec<NeuronDynamics>,
        sensor_encoder: SensorEncoderPlan,
        decoder: CandidateDecoderPlan,
        speech_decoder: Option<AuxiliaryDecoderPlan>,
        memory_decoder: Option<AuxiliaryDecoderPlan>,
        plasticity_receptors: Vec<PlasticityReceptorPlan>,
        replay_capture_plan: ReplayCapturePlan,
        sleep_consolidation_plan: SleepConsolidationPlan,
        plasticity_plan_digest: [u64; 4],
        budgets: CompiledBudgets,
    ) -> ContractResult<Self> {
        inputs.validate_against(capacity)?;
        let persistent_address_map = PersistentAddressMap::compile(&lobe_layout, &projections, &synapses)?;
        let (route_abi_digest, plasticity_abi_digest) =
            compute_abi_digests(capacity, inputs.foundation_abi(), &projections, &synapses);
        let foundation_abi_selection = inputs.foundation_abi_selection().clone();
        let cognitive_channel_plan = inputs
            .cognitive_channel_extension()
            .map(|_| {
                crate::CognitiveChannelPlanV1::try_new_v1(
                    u32::try_from(
                        synapses
                            .len()
                            .checked_sub(crate::COGNITIVE_CHANNEL_TOTAL_SYNAPSES as usize)
                            .ok_or(ContractError::PhenotypeCompile)?,
                    )
                    .map_err(|_| ContractError::PhenotypeCompile)?,
                )
            })
            .transpose()?;
        let cognitive_decoder = cognitive_channel_plan
            .as_ref()
            .map(|plan| {
                AuxiliaryDecoderPlan::try_new(
                    DecoderHeadKind::CognitiveContext,
                    crate::COGNITIVE_CHANNEL_LANE_COUNT,
                    crate::COGNITIVE_CHANNEL_FAMILY_COUNT as u16,
                    plan.decoder_synapse_start(),
                    plan.decoder_synapse_count(),
                )
            })
            .transpose()?;
        let language_codebook = foundation_abi_selection.language_codebook();
        let cognitive_architecture = CognitiveArchitecturePlan::compile(inputs.genome(), capacity)?;
        let value = Self {
            schema_version: PHENOTYPE_SCHEMA_VERSION,
            compiler_inputs_digest: inputs.canonical_digest(),
            brain_class_id: capacity.id(),
            neuron_count,
            microstep_count,
            sensor_profile: inputs.sensor_profile(),
            foundation_abi_selection,
            language_codebook,
            cognitive_architecture,
            lobe_layout,
            projections,
            synapses,
            neuron_dynamics,
            sensor_encoder,
            decoder,
            speech_decoder,
            memory_decoder,
            cognitive_decoder,
            cognitive_channel_plan,
            plasticity_receptors,
            replay_capture_plan,
            sleep_consolidation_plan,
            plasticity_plan_digest,
            persistent_address_map,
            route_abi_digest,
            plasticity_abi_digest,
            budgets,
            phenotype_hash: PhenotypeHash([0; 4]),
        };
        value.sensor_encoder.validate_against_inputs(&value, inputs)?;
        Ok(value)
    }
    pub(super) fn finalize_and_validate(&mut self, capacity: &BrainCapacityClass) -> ContractResult<()> {
        self.phenotype_hash = self.recompute_phenotype_hash()?;
        self.validate_against(capacity)
    }
    // Weight replacement leaves the validated coordinates, persistent addresses
    // and ABI digests intact. Reuse their storage, then authenticate the new plan.
    pub(super) fn with_foundation_weights(
        mut self,
        inputs: &PhenotypeCompilerInputs,
        capacity: &BrainCapacityClass,
        asset: &crate::FoundationWeightAsset,
        overlay_seed: Option<u64>,
    ) -> ContractResult<Self> {
        super::construction::compose_weights(inputs, asset, overlay_seed, &self.projections, &mut self.synapses)?;
        self.sensor_encoder.validate_against_inputs(&self, inputs)?;
        self.phenotype_hash = self.recompute_phenotype_hash()?;
        self.validate_against(capacity)?;
        Ok(self)
    }

    pub fn recompute_phenotype_hash(&self) -> ContractResult<PhenotypeHash> {
        let mut d = CanonicalDigestBuilder::new(PHENOTYPE_DOMAIN);
        d.write_u16(self.schema_version);
        d.write_u64s(&self.compiler_inputs_digest);
        self.cognitive_architecture.write_canonical(&mut d)?;
        d.write_u16(self.brain_class_id.raw());
        d.write_u32(self.neuron_count);
        d.write_u8(self.microstep_count);
        d.write_u16(self.sensor_profile.raw());
        self.foundation_abi_selection.write_canonical(&mut d);
        d.write_u32(self.language_codebook.id().0);
        d.write_blake3_u8s(self.language_codebook.canonical_digest());
        d.write_seq(&self.lobe_layout.regions, |d, r| {
            d.write_u16s(&[r.id.0, r.kind.raw()]);
            d.write_u32s(&[r.start, r.len]);
            d.write_bool(r.enabled);
            d.write_u8s(&[
                r.update_cadence.raw(),
                r.plasticity_policy as u8,
                r.activation_policy as u8,
                r.essentiality as u8,
                r.throttle_priority as u8,
            ]);
        });
        d.write_seq(&self.projections, |d, r| {
            d.write_u16s(&[r.route_index(), r.source_lobe().raw(), r.target_lobe().raw()]);
            d.write_u8s(&[
                r.projection_type().raw(),
                r.active_tile_policy().raw(),
                r.update_cadence().raw(),
                r.priority().raw(),
                r.delay_microsteps(),
            ]);
            let (start, len) = r.synapse_range();
            d.write_u32s(&[start, len, r.active_tile_count()]);
        });
        d.try_write_seq(&self.synapses, |d, r| {
            d.write_u32s(&[r.source(), r.target()]);
            d.write_f32s(&[r.genetic_weight(), r.alpha()])?;
            d.write_u16s(&[r.route_index(), r.receptor_index()]);
            match r.kind() {
                CompiledSynapseKind::Recurrent => d.write_u8(0),
                CompiledSynapseKind::Decoder(c) => {
                    d.write_u8(1);
                    d.write_u32(c.head().raw());
                    d.write_u8(c.family().raw());
                    d.write_u16s(&[c.input_lane(), c.motor_index()]);
                }
            }
            Ok(())
        })?;
        d.try_write_seq(&self.neuron_dynamics, |d, r| {
            d.write_f32s(&[r.bias(), r.leak()])?;
            d.write_u8(r.activation().raw());
            d.write_f32s(&[r.activity_ema_decay(), r.metabolic_decay(), r.homeostatic_gain()])
        })?;
        d.write_u64s(&self.sensor_encoder.canonical_digest());
        d.write_u64s(&self.decoder.canonical_digest());
        d.write_opt_with(self.speech_decoder.as_ref(), |d, p| d.write_u64s(&p.canonical_digest()));
        d.write_opt_with(self.memory_decoder.as_ref(), |d, p| d.write_u64s(&p.canonical_digest()));
        if let Some(plan) = &self.cognitive_channel_plan {
            d.write_some();
            d.write_u64s(&plan.canonical_digest());
        }
        d.write_u64s(&self.plasticity_plan_digest);
        for digest in [self.persistent_address_map.digest(), self.route_abi_digest, self.plasticity_abi_digest] {
            d.write_blake3_u8s(digest);
        }
        encode_budgets(&mut d, &self.budgets);
        Ok(PhenotypeHash(d.finish256()))
    }
    pub fn validate_against(&self, capacity: &BrainCapacityClass) -> ContractResult<()> {
        let err = ContractError::PhenotypeCompile;
        capacity.validate_contract()?;
        self.foundation_abi_selection.validate_against(capacity, self.sensor_profile)?;
        self.language_codebook.validate_contract()?;
        let execution = capacity.execution();
        bail_if!(
            self.schema_version != PHENOTYPE_SCHEMA_VERSION
                || self.brain_class_id != capacity.id()
                || self.neuron_count == 0
                || self.neuron_count > execution.max_neurons()
                || !self.neuron_count.is_multiple_of(16)
                || !(execution.microstep_range().0..=execution.microstep_range().1).contains(&self.microstep_count)
                || self.projections.is_empty()
                || self.synapses.is_empty()
                || self.plasticity_receptors.is_empty()
                || self.neuron_dynamics.len() != self.neuron_count as usize
                || self.language_codebook != self.foundation_abi_selection.language_codebook(),
            err
        );
        self.cognitive_architecture.validate_against(capacity)?;
        self.lobe_layout.validate_for_neuron_count(self.neuron_count)?;
        self.budgets.validate_against(capacity)?;
        bail_if!(
            self.budgets.global.neuron_count != self.neuron_count
                || self.budgets.global.total_synapses as usize != self.synapses.len()
                || self.projections.len() != self.budgets.routes.len(),
            err
        );
        let (mut cursor, mut recurrent_total, mut action_decoder_total, mut memory_decoder_total) =
            (0_u32, 0_u32, 0_u32, 0_u32);
        let (mut previous_recurrent_coordinate, mut previous_decoder_coordinate) = (None, None);
        let mut recurrent_route_keys = std::collections::BTreeSet::new();
        for (index, (projection, receipt)) in self.projections.iter().zip(&self.budgets.routes).enumerate() {
            projection.validate_local()?;
            let route = u16::try_from(index).map_err(|_| err)?;
            let (start, len) = projection.synapse_range();
            bail_if!(projection.route_index() != route || receipt.route_index != route || start != cursor, err);
            cursor = start.checked_add(len).ok_or(err)?;
            bail_if!(
                cursor as usize > self.synapses.len() || receipt.active_tiles != projection.active_tile_count(),
                err
            );
            let (mut recurrent, mut action_decoder, mut memory_decoder) = (0_u32, 0_u32, 0_u32);
            let source_region = self.lobe_layout.region(projection.source_lobe()).filter(|r| r.enabled).ok_or(err)?;
            let target_region = self.lobe_layout.region(projection.target_lobe()).filter(|r| r.enabled).ok_or(err)?;
            let projection_kind = classify_projection(&self.synapses[start as usize..cursor as usize])?;
            match projection_kind {
                ProjectionKind::Recurrent
                    if !canonical_recurrent_projection(projection)
                        || !recurrent_route_keys
                            .insert((projection.source_lobe().raw(), projection.target_lobe().raw())) =>
                {
                    return Err(err);
                }
                ProjectionKind::ActionAndSpeechDecoder
                    if projection.source_lobe() != crate::LobeKind::ActionPlanning
                        || projection.target_lobe() != crate::LobeKind::ActionPlanning
                        || projection.projection_type() != crate::ProjectionType::MotorProposal =>
                {
                    return Err(err);
                }
                ProjectionKind::MemoryDecoder | ProjectionKind::CognitiveDecoder
                    if projection.source_lobe() != crate::LobeKind::MemoryInterface
                        || projection.target_lobe() != crate::LobeKind::TemporalPredictive
                        || projection.projection_type() != crate::ProjectionType::Feedback =>
                {
                    return Err(err);
                }
                _ => {}
            }
            let mut touched_tiles = std::collections::BTreeSet::new();
            for synapse in &self.synapses[start as usize..cursor as usize] {
                synapse.validate_local()?;
                bail_if!(
                    synapse.route_index() != route
                        || usize::from(synapse.receptor_index()) >= self.plasticity_receptors.len()
                        || synapse.source() >= self.neuron_count
                        || synapse.target() >= self.neuron_count
                        || !source_region.contains_neuron(synapse.source())
                        || !target_region.contains_neuron(synapse.target())
                        || !self
                            .genetic_weight_sign_policy(synapse.kind(), projection.projection_type())
                            .accepts(synapse.genetic_weight()),
                    err
                );
                match synapse.kind() {
                    CompiledSynapseKind::Recurrent => {
                        let coordinate = (route, synapse.source(), synapse.target());
                        bail_if!(
                            projection_kind != ProjectionKind::Recurrent
                                || previous_recurrent_coordinate.is_some_and(|prior| prior >= coordinate),
                            err
                        );
                        previous_recurrent_coordinate = Some(coordinate);
                        touched_tiles.insert((synapse.source() / 16, synapse.target() / 16));
                        recurrent = recurrent.checked_add(1).ok_or(err)?;
                    }
                    CompiledSynapseKind::Decoder(coordinate) => {
                        bail_if!(projection_kind == ProjectionKind::Recurrent, err);
                        validate_decoder_synapse(self, projection_kind, synapse, coordinate)?;
                        let identity = (
                            route,
                            coordinate.head().raw(),
                            coordinate.family().raw(),
                            coordinate.input_lane(),
                            coordinate.motor_index(),
                            synapse.source(),
                            synapse.target(),
                        );
                        bail_if!(previous_decoder_coordinate.is_some_and(|prior| prior >= identity), err);
                        previous_decoder_coordinate = Some(identity);
                        let counter = match coordinate.head() {
                            DecoderHeadKind::ActionCandidate | DecoderHeadKind::SpeechPayload => &mut action_decoder,
                            DecoderHeadKind::CognitiveContext | DecoderHeadKind::MemoryContext => &mut memory_decoder,
                        };
                        *counter = counter.checked_add(1).ok_or(err)?;
                    }
                }
            }
            bail_if!(
                (receipt.recurrent_synapses, receipt.action_decoder_synapses, receipt.memory_decoder_synapses)
                    != (recurrent, action_decoder, memory_decoder)
                    || receipt.immutable_payload_words != len
                    || u32::try_from(touched_tiles.len()).map_err(|_| err)? != projection.active_tile_count(),
                err
            );
            recurrent_total = recurrent_total.checked_add(recurrent).ok_or(err)?;
            action_decoder_total = action_decoder_total.checked_add(action_decoder).ok_or(err)?;
            memory_decoder_total = memory_decoder_total.checked_add(memory_decoder).ok_or(err)?;
        }
        bail_if!(
            cursor as usize != self.synapses.len()
                || (
                    self.budgets.global.recurrent_synapses,
                    self.budgets.global.action_decoder_synapses,
                    self.budgets.global.memory_decoder_synapses,
                ) != (recurrent_total, action_decoder_total, memory_decoder_total)
                || self.budgets.global.immutable_payload_words != self.budgets.global.total_synapses,
            err
        );
        self.neuron_dynamics.iter().try_for_each(NeuronDynamics::validate)?;
        self.plasticity_receptors.iter().try_for_each(PlasticityReceptorPlan::validate_contract)?;
        self.sensor_encoder.validate_against(self)?;
        self.decoder.validate_against(self)?;
        if let Some(plan) = &self.speech_decoder {
            plan.validate_against(self)?;
        }
        if let Some(plan) = &self.memory_decoder {
            plan.validate_against(self)?;
        }
        if let Some(plan) = &self.cognitive_channel_plan {
            plan.validate_contract()?;
        }
        let candidate_count = self.decoder.decoder_synapse_count();
        let speech_count = self.speech_decoder.as_ref().map_or(0, AuxiliaryDecoderPlan::decoder_synapse_count);
        let memory_count = self.memory_decoder.as_ref().map_or(0, AuxiliaryDecoderPlan::decoder_synapse_count);
        let memory_channel_valid = match (self.decoder.memory_channel(), &self.memory_decoder) {
            (None, None) => true,
            (Some(channel), Some(decoder)) => {
                channel.validate_contract().is_ok()
                    && channel.memory_decoder_synapse_count() == decoder.decoder_synapse_count()
            }
            _ => false,
        };
        let (route_abi_digest, plasticity_abi_digest) =
            compute_abi_digests(capacity, &self.foundation_abi_selection, &self.projections, &self.synapses);
        let plasticity_plan_digest = super::learning::compute_plasticity_plan_digest(
            &self.plasticity_receptors,
            &self.replay_capture_plan,
            &self.sleep_consolidation_plan,
        )?;
        let n2048 = capacity.id() == BrainCapacityClass::N2048_ID;
        let cognitive_count = self.cognitive_decoder.as_ref().map_or(0, AuxiliaryDecoderPlan::decoder_synapse_count);
        bail_if!(
            candidate_count.checked_add(speech_count) != Some(self.budgets.global.action_decoder_synapses)
                || memory_count.checked_add(cognitive_count) != Some(self.budgets.global.memory_decoder_synapses)
                || !memory_channel_valid
                || (n2048
                    && (candidate_count != crate::N2048FoundationLayoutV1::CANDIDATE_DECODER_SYNAPSE_COUNT
                        || speech_count != crate::N2048FoundationLayoutV1::SPEECH_DECODER_SYNAPSE_COUNT
                        || memory_count != crate::N2048FoundationLayoutV1::MEMORY_DECODER_SYNAPSE_COUNT))
                || (!n2048 && self.speech_decoder.is_some())
                || (self.cognitive_decoder.is_some() != self.cognitive_channel_plan.is_some())
                || self.cognitive_decoder.as_ref().is_some_and(|plan| plan.validate_against(self).is_err())
                || self.route_abi_digest != route_abi_digest
                || self.plasticity_abi_digest != plasticity_abi_digest
                || self.plasticity_plan_digest != plasticity_plan_digest
                || self.replay_capture_plan.validate_against(self, capacity).is_err()
                || self.sleep_consolidation_plan.validate_contract().is_err()
                || self.persistent_address_map.validate_against(self).is_err()
                || self.recompute_phenotype_hash()? != self.phenotype_hash,
            err
        );
        if let Some(descriptor) = self.foundation_abi_selection.legacy_nano512_compatibility_v1() {
            descriptor.validate_for_phenotype(self)?;
        }
        if let Some(descriptor) = self.foundation_abi_selection.migrated_n2048_foundation_v1() {
            descriptor.validate_for_phenotype(self)?;
        }
        Ok(())
    }
}

fn encode_budgets(d: &mut CanonicalDigestBuilder, budgets: &CompiledBudgets) {
    d.write_u16(budgets.capacity_class_id.raw());
    d.write_u64s(&budgets.execution_abi_digest);
    d.write_seq(&budgets.routes, |d, r| {
        d.write_u32s(&[
            u32::from(r.route_index),
            r.active_tiles,
            r.recurrent_synapses,
            r.action_decoder_synapses,
            r.memory_decoder_synapses,
            r.immutable_payload_words,
            r.tile_ceiling,
            r.synapse_ceiling,
            r.payload_word_ceiling,
        ]);
    });
    let g = &budgets.global;
    d.write_u32s(&[
        g.neuron_count,
        g.active_tiles,
        g.recurrent_synapses,
        g.action_decoder_synapses,
        g.memory_decoder_synapses,
        g.total_synapses,
        g.immutable_payload_words,
        u32::from(g.candidate_capacity),
        u32::from(g.object_slot_capacity),
        u32::from(g.memory_context_capacity),
        u32::from(g.decoder_input_lanes),
        g.replay_event_capacity,
        g.replay_eligibility_sample_capacity,
        g.replay_capture_synapse_count,
    ]);
}
