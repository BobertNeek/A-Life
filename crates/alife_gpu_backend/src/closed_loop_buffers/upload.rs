use crate::closed_loop_memory::GpuMemoryChannelPlan;
use crate::{add_u32, mul_u32, split_u64x4};
use alife_core::{BrainCapacityClass, BrainPhenotype, CandidateActionFamily, CompiledSynapseKind, PhenotypeHash};

use super::{
    GpuClosedLoopError, GpuDecoderEligibilityMetadata, GpuDecoderFamilyRecord, GpuDecoderPlanRecord,
    GpuDecoderWeightIndexRecord, GpuEncoderAssignmentRecord, GpuEncoderPlanRecord, GpuNeuronDynamicsRecord,
    GpuPhenotypeIdentityRecord, GpuPlasticityReceptorRecord, GpuProjectionRecord, GpuReplayCaptureIdentityRecord,
    GpuRouteMetadataRecord, GpuSleepParameterRecord, GpuSynapseLearningMetadata, GPU_CLOSED_LOOP_LAYOUT_VERSION,
    GPU_NO_EXTENSION_SENTINEL,
};

const BAD: GpuClosedLoopError = GpuClosedLoopError::MalformedUpload;
const NONFIN: GpuClosedLoopError = GpuClosedLoopError::NonFinitePayload;
const LAYOUT: GpuClosedLoopError = GpuClosedLoopError::LayoutMismatch;

#[derive(Debug, Clone, PartialEq)]
pub struct GpuPhenotypeUpload {
    /// Translate stable phenotype coordinates into the executable device order.
    #[cfg(any(feature = "training-rollout", feature = "hot-weight-workbench"))]
    pub canonical_to_local_synapse: Vec<u32>,
    pub joint_motor_mode: u32,
    pub class_id: u32,
    pub neuron_count: u32,
    pub microstep_count: u32,
    pub gpu_layout_version: u16,
    pub identity: GpuPhenotypeIdentityRecord,
    pub encoder_plans: Vec<GpuEncoderPlanRecord>,
    pub encoder_assignments: Vec<GpuEncoderAssignmentRecord>,
    pub encoder_target_offsets: Vec<u32>,
    pub neuron_dynamics: Vec<GpuNeuronDynamicsRecord>,
    pub projections: Vec<GpuProjectionRecord>,
    pub route_metadata: Vec<GpuRouteMetadataRecord>,
    pub target_offsets: Vec<u32>,
    pub source_indices: Vec<u32>,
    pub route_indices: Vec<u32>,
    pub decoder_plans: Vec<GpuDecoderPlanRecord>,
    pub decoder_families: Vec<GpuDecoderFamilyRecord>,
    pub decoder_weight_indices: Vec<GpuDecoderWeightIndexRecord>,
    pub memory_channel_plans: Vec<GpuMemoryChannelPlan>,
    pub memory_weight_indices: Vec<u32>,
    pub plasticity_receptors: Vec<GpuPlasticityReceptorRecord>,
    pub synapse_learning_metadata: Vec<GpuSynapseLearningMetadata>,
    pub decoder_eligibility_metadata: Vec<GpuDecoderEligibilityMetadata>,
    pub replay_capture_local_synapse_ids: Vec<u32>,
    pub replay_capture_identity: GpuReplayCaptureIdentityRecord,
    pub sleep_parameters: Vec<GpuSleepParameterRecord>,
    pub genetic_weights: Vec<f32>,
    pub alpha: Vec<f32>,
    pub decoder_weight_index_word_base: u32,
    pub extension_record_offset: u32,
}

impl GpuPhenotypeUpload {
    pub fn validate_against(&self, phenotype: &BrainPhenotype) -> crate::GpuResult<()> {
        let cap = BrainCapacityClass::production_for_id(phenotype.brain_class_id()).map_err(|_| LAYOUT)?;
        bail_if!(self.gpu_layout_version != cap.execution().gpu_layout_version(), LAYOUT);
        alife_core::reject_if(self != &Self::build(phenotype)?, BAD)
    }

    fn build(phenotype: &BrainPhenotype) -> crate::GpuResult<Self> {
        let cap = BrainCapacityClass::production_for_id(phenotype.brain_class_id()).map_err(|_| LAYOUT)?;
        bail_if!(u32::from(cap.execution().gpu_layout_version()) != GPU_CLOSED_LOOP_LAYOUT_VERSION, LAYOUT);
        phenotype.validate_against(&cap).map_err(|_| BAD)?;
        let neuron_count = phenotype.neuron_count();

        let mut encoder_target_offsets = vec![0_u32; neuron_count as usize + 1];
        let mut encoder_assignments = Vec::with_capacity(phenotype.sensor_encoder().assignments().len());
        for row in phenotype.sensor_encoder().assignments() {
            let (min, max) = row.clamp_range();
            bail_if!([row.scale(), row.bias(), min, max].iter().any(|v| !v.is_finite()), NONFIN);
            encoder_target_offsets[row.target_neuron() as usize + 1] += 1;
            encoder_assignments.push(GpuEncoderAssignmentRecord {
                source_group_raw: row.source_group().raw() as u32,
                source_index: row.source_index() as u32,
                target_neuron: row.target_neuron(),
                reserved0: 0,
                scale_bits: row.scale().to_bits(),
                bias_bits: row.bias().to_bits(),
                clamp_min_bits: min.to_bits(),
                clamp_max_bits: max.to_bits(),
            });
        }
        prefix_sum(&mut encoder_target_offsets)?;

        let neuron_dynamics = phenotype
            .neuron_dynamics()
            .iter()
            .map(|r| {
                bail_if!(
                    [r.bias(), r.leak(), r.homeostatic_gain(), r.activity_ema_decay(), r.metabolic_decay()]
                        .iter()
                        .any(|v| !v.is_finite()),
                    NONFIN
                );
                Ok(GpuNeuronDynamicsRecord {
                    bias_bits: r.bias().to_bits(),
                    leak_bits: r.leak().to_bits(),
                    activation_raw: r.activation().raw() as u32,
                    homeostatic_gain_bits: r.homeostatic_gain().to_bits(),
                    activity_ema_decay_bits: r.activity_ema_decay().to_bits(),
                    metabolic_decay_bits: r.metabolic_decay().to_bits(),
                    reserved0: 0,
                    reserved1: 0,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        let (mut projections, mut route_metadata) = (Vec::new(), Vec::new());
        for r in phenotype.projections() {
            let src = phenotype.lobe_layout().region(r.source_lobe()).ok_or(BAD)?;
            let dst = phenotype.lobe_layout().region(r.target_lobe()).ok_or(BAD)?;
            let (synapse_start, synapse_count) = r.synapse_range();
            projections.push(GpuProjectionRecord {
                route_index: r.route_index() as u32,
                source_lobe_raw: r.source_lobe().raw() as u32,
                target_lobe_raw: r.target_lobe().raw() as u32,
                synapse_start,
                synapse_count,
                active_tile_count: r.active_tile_count(),
                reserved0: 0,
                reserved1: 0,
            });
            route_metadata.push(GpuRouteMetadataRecord {
                route_index: r.route_index() as u32,
                projection_type_raw: r.projection_type().raw() as u32,
                active_tile_policy_raw: r.active_tile_policy().raw() as u32,
                update_cadence_raw: r.update_cadence().raw() as u32,
                biological_priority_raw: r.priority().raw() as u32,
                delay_microsteps: r.delay_microsteps() as u32,
                source_start: src.start,
                source_count: src.len,
                target_start: dst.start,
                target_count: dst.len,
                reserved0: 0,
                reserved1: 0,
            });
        }

        let mut recurrent: Vec<_> = phenotype
            .synapses()
            .iter()
            .enumerate()
            .filter(|(_, r)| matches!(r.kind(), CompiledSynapseKind::Recurrent))
            .collect();
        recurrent.sort_by_key(|(_, r)| (r.target(), r.source(), r.route_index()));
        let mut target_offsets = vec![0_u32; neuron_count as usize + 1];
        for (_, r) in &recurrent {
            target_offsets[r.target() as usize + 1] += 1;
        }
        prefix_sum(&mut target_offsets)?;
        let source_indices: Vec<_> = recurrent.iter().map(|(_, r)| r.source()).collect();
        let route_indices: Vec<_> = recurrent.iter().map(|(_, r)| r.route_index() as u32).collect();

        let mut all_decoders: Vec<_> = phenotype
            .synapses()
            .iter()
            .enumerate()
            .filter_map(|(id, r)| match r.kind() {
                CompiledSynapseKind::Decoder(c) => Some((id, r, c)),
                CompiledSynapseKind::Recurrent => None,
            })
            .collect();
        all_decoders.sort_by_key(|(_, r, c)| {
            (c.head().raw(), c.family().raw(), c.input_lane(), c.motor_index(), r.source(), r.target())
        });
        let recurrent_count = recurrent.len() as u32;
        let ordered: Vec<_> =
            recurrent.iter().map(|&(id, r)| (id, r)).chain(all_decoders.iter().map(|&(id, r, _)| (id, r))).collect();
        let mut canonical_to_local = vec![u32::MAX; phenotype.synapses().len()];
        for (local_id, &(canonical_id, _)) in ordered.iter().enumerate() {
            canonical_to_local[canonical_id] = local_id as u32;
        }
        bail_if!(canonical_to_local.contains(&u32::MAX), BAD);
        let decoder_weight_indices: Vec<_> = all_decoders
            .iter()
            .filter(|(_, _, c)| c.head() == alife_core::DecoderHeadKind::ActionCandidate)
            .map(|&(id, _, c)| GpuDecoderWeightIndexRecord {
                global_synapse_id: canonical_to_local[id],
                input_lane: c.input_lane() as u32,
                motor_index: c.motor_index() as u32,
                reserved0: 0,
            })
            .collect();
        let memory_weight_indices: Vec<_> = all_decoders
            .iter()
            .filter(|(_, _, c)| c.head() == alife_core::DecoderHeadKind::MemoryContext)
            .map(|&(id, _, _)| canonical_to_local[id])
            .collect();
        let memory_channel_plans: Vec<_> = phenotype
            .candidate_decoder()
            .memory_channel()
            .map(GpuMemoryChannelPlan::try_from)
            .transpose()?
            .into_iter()
            .collect();
        match memory_channel_plans.as_slice() {
            [] if memory_weight_indices.is_empty() => {}
            [plan] if plan.memory_decoder_synapse_count as usize == memory_weight_indices.len() => {}
            _ => return Err(BAD),
        }
        let (genetic_weights, alpha): (Vec<_>, Vec<_>) =
            ordered.iter().map(|(_, r)| (r.genetic_weight(), r.alpha())).unzip();
        bail_if!(genetic_weights.iter().chain(&alpha).any(|v| !v.is_finite()), NONFIN);

        let plasticity_receptors = phenotype
            .plasticity_receptors()
            .iter()
            .map(|r| {
                let (fast_min, fast_max) = r.fast_weight_bounds();
                let receptor_weights = *r.receptor_profile().weights();
                bail_if!(
                    [
                        r.eligibility_decay(),
                        r.learning_rate(),
                        r.sleep_replay_rate(),
                        r.normalization_rate(),
                        fast_min,
                        fast_max,
                    ]
                    .into_iter()
                    .chain(receptor_weights)
                    .any(|v| !v.is_finite()),
                    NONFIN
                );
                Ok(GpuPlasticityReceptorRecord {
                    eligibility_decay: r.eligibility_decay(),
                    learning_rate: r.learning_rate(),
                    sleep_replay_rate: r.sleep_replay_rate(),
                    normalization_rate: r.normalization_rate(),
                    receptor_weights,
                    fast_min,
                    fast_max,
                    reserved: [0.0; 2],
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        let decoder_eligibility_metadata: Vec<_> = all_decoders
            .iter()
            .enumerate()
            .map(|(local, &(id, r, c))| GpuDecoderEligibilityMetadata {
                global_synapse_id: canonical_to_local[id],
                decoder_head: c.head().raw(),
                family: u32::from(c.family().raw()),
                input_lane: u32::from(c.input_lane()),
                motor_index: r.source(),
                receptor_index: u32::from(r.receptor_index()),
                eligibility_local_index: local as u32,
                reserved: 0,
            })
            .collect();
        let expression = alife_core::phenotype::RecurrentExpression::for_brain(phenotype);
        for &(id, r) in &recurrent {
            if expression.withdrawn(id) {
                let ri = r.route_index() as u32;
                let slot = route_metadata
                    .get(ri as usize)
                    .filter(|e| e.route_index == ri)
                    .map(|_| ri as usize)
                    .or_else(|| route_metadata.iter().position(|e| e.route_index == ri))
                    .ok_or(BAD)?;
                route_metadata[slot].reserved0 = 1;
            }
        }
        let synapse_learning_metadata = ordered
            .iter()
            .enumerate()
            .map(|(local, &(id, r))| {
                let (elig_local, dec_local) = match r.kind() {
                    CompiledSynapseKind::Recurrent => (local as u32, u32::MAX),
                    CompiledSynapseKind::Decoder(_) => {
                        let d = (local as u32).checked_sub(recurrent_count).ok_or(BAD)?;
                        (d, d)
                    }
                };
                Ok(GpuSynapseLearningMetadata {
                    global_synapse_id: local as u32,
                    kind: r.kind().kind_raw(),
                    source_neuron: r.source(),
                    target_neuron: r.target(),
                    receptor_index: u32::from(r.receptor_index()),
                    eligibility_local_index: elig_local,
                    decoder_metadata_local_or_max: dec_local,
                    reserved: u32::from(expression.withdrawn(id)),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut replay_capture_local_synapse_ids = phenotype
            .replay_capture_plan()
            .global_synapse_ids()
            .iter()
            .map(|&id| canonical_to_local.get(id as usize).copied().filter(|&l| l != u32::MAX).ok_or(BAD))
            .collect::<Result<Vec<_>, _>>()?;
        replay_capture_local_synapse_ids.sort_unstable();
        bail_if!(replay_capture_local_synapse_ids.windows(2).any(|p| p[0] >= p[1]), BAD);
        let replay_capture_identity = GpuReplayCaptureIdentityRecord {
            replay_capture_plan_digest: split_u64x4(phenotype.replay_capture_plan().canonical_digest()),
        };
        let sleep = phenotype.sleep_consolidation_plan();
        sleep.validate_contract().map_err(|_| BAD)?;
        let sleep_parameter = GpuSleepParameterRecord {
            schema_version: crate::GPU_SLEEP_PARAMETER_SCHEMA_VERSION,
            staging_rate: phenotype.effective_sleep_staging_rate(),
            weight_limit: sleep.weight_limit(),
            fast_decay_rate: sleep.fast_decay_rate(),
            eligibility_reset_policy: u32::from(sleep.eligibility_reset_policy_raw()),
            replay_consume_policy: u32::from(sleep.replay_consume_policy_raw()),
            reserved: [0; 2],
        };
        bail_if!(
            [sleep_parameter.staging_rate, sleep_parameter.weight_limit, sleep_parameter.fast_decay_rate]
                .iter()
                .any(|v| !v.is_finite())
                || sleep_parameter.eligibility_reset_policy != 1
                || sleep_parameter.replay_consume_policy != 1,
            NONFIN
        );

        let enc_assign_w = mul_u32(encoder_assignments.len() as u32, 8)?;
        let decoder_plan_base = [
            8,
            enc_assign_w,
            encoder_target_offsets.len() as u32,
            mul_u32(neuron_dynamics.len() as u32, 8)?,
            mul_u32(projections.len() as u32, 8)?,
            mul_u32(route_metadata.len() as u32, 12)?,
            target_offsets.len() as u32,
            source_indices.len() as u32,
            route_indices.len() as u32,
        ]
        .into_iter()
        .try_fold(0_u32, add_u32)?;
        let decoder_family_base = add_u32(decoder_plan_base, 8)?;
        let decoder_weight_index_word_base =
            add_u32(decoder_family_base, mul_u32(phenotype.candidate_decoder().families().len() as u32, 8)?)?;
        let enc = phenotype.sensor_encoder();
        let encoder_plan = GpuEncoderPlanRecord {
            schema_version: enc.schema_version() as u32,
            sensor_profile_raw: phenotype.sensor_profile().raw() as u32,
            assignment_offset: 8,
            assignment_count: encoder_assignments.len() as u32,
            target_offsets_offset: 8 + enc_assign_w,
            sensory_lane_count: enc.sensory_lane_count() as u32,
            body_lane_count: enc.body_lane_count() as u32,
            homeostasis_lane_count: enc.homeostasis_lane_count() as u32,
        };
        let dec = phenotype.candidate_decoder();
        let decoder_plan = GpuDecoderPlanRecord {
            schema_version: dec.schema_version() as u32,
            motor_start: dec.motor_start(),
            motor_width: dec.motor_width() as u32,
            feature_count: dec.feature_count() as u32,
            flattened_input_lane_count: u32::from(phenotype.budgets().global.decoder_input_lanes),
            family_offset: decoder_family_base,
            family_count: dec.families().len() as u32,
            decoder_synapse_count: dec.decoder_synapse_count(),
        };
        let mut local = 0_u32;
        let mut decoder_families = Vec::with_capacity(8);
        for raw in 0_u8..8 {
            let family = CandidateActionFamily::try_from_raw(raw).map_err(|_| BAD)?;
            let row = dec.families().get(raw as usize).ok_or(BAD)?;
            bail_if!(row.family() != family || !row.bias().is_finite(), BAD);
            decoder_families.push(GpuDecoderFamilyRecord {
                family_raw: raw as u32,
                bias_bits: row.bias().to_bits(),
                decoder_synapse_start: recurrent_count + local,
                decoder_synapse_count: row.decoder_synapse_count(),
                weight_index_start: decoder_weight_index_word_base + local * 4,
                weight_index_count: row.decoder_synapse_count(),
                reserved0: row.innate_drive_mask()
                    | (u32::from(row.innate_cue_lane().map_or(0, |l| l + 1)) << 16)
                    | (u32::from(row.innate_requires_reach()) << 24)
                    | (u32::from(row.innate_cue_inverted()) << 25),
                reserved1: row.innate_gain().to_bits(),
            });
            local = add_u32(local, row.decoder_synapse_count())?;
        }

        let PhenotypeHash(hash64) = phenotype.phenotype_hash();
        let marker = if matches!(
            phenotype.cognitive_architecture().motor_layout_schema_version(),
            alife_core::genome::COGNITIVE_ARCHITECTURE_ORIENTATION_SCHEMA_VERSION
                | alife_core::genome::COGNITIVE_ARCHITECTURE_GROUNDED_ORIENTATION_SCHEMA_VERSION
        ) {
            super::GPU_ORIENTATION_LAYOUT_V2_MARKER
        } else {
            super::GPU_JOINT_SELECTION_V1_MARKER
        };
        let channel_mask = dec.factorized_motor_channels(phenotype).map_err(|_| BAD)?.iter().fold(0, |m, ch| {
            m | (1
                << match ch {
                    alife_core::MotorChannel::Locomotion => 0,
                    alife_core::MotorChannel::Orientation => 1,
                    alife_core::MotorChannel::Manipulation => 2,
                    alife_core::MotorChannel::Vocal => 3,
                    alife_core::MotorChannel::Posture => 4,
                    _ => 7,
                })
        });
        Ok(Self {
            joint_motor_mode: marker | channel_mask,
            class_id: phenotype.brain_class_id().raw() as u32,
            neuron_count,
            microstep_count: phenotype.microstep_count() as u32,
            gpu_layout_version: cap.execution().gpu_layout_version(),
            identity: GpuPhenotypeIdentityRecord { phenotype_hash: split_u64x4(hash64) },
            encoder_plans: vec![encoder_plan],
            encoder_assignments,
            encoder_target_offsets,
            neuron_dynamics,
            projections,
            route_metadata,
            target_offsets,
            source_indices,
            route_indices,
            decoder_plans: vec![decoder_plan],
            decoder_families,
            decoder_weight_indices,
            memory_channel_plans,
            memory_weight_indices,
            plasticity_receptors,
            synapse_learning_metadata,
            decoder_eligibility_metadata,
            replay_capture_local_synapse_ids,
            replay_capture_identity,
            sleep_parameters: vec![sleep_parameter],
            genetic_weights,
            alpha,
            #[cfg(any(feature = "training-rollout", feature = "hot-weight-workbench"))]
            canonical_to_local_synapse: canonical_to_local,
            decoder_weight_index_word_base,
            extension_record_offset: GPU_NO_EXTENSION_SENTINEL,
        })
    }
}

impl TryFrom<&BrainPhenotype> for GpuPhenotypeUpload {
    type Error = GpuClosedLoopError;
    fn try_from(value: &BrainPhenotype) -> Result<Self, Self::Error> {
        Self::build(value)
    }
}

fn prefix_sum(values: &mut [u32]) -> crate::GpuResult<()> {
    for i in 1..values.len() {
        values[i] = add_u32(values[i], values[i - 1])?;
    }
    Ok(())
}
