//! Compiler, encoder, decoder, and persistence checks.

use super::*;

use alife_core::{
    BrainPhenotype, CandidateActionFamily, CompiledSynapse, CompiledSynapseKind, DecoderHeadKind,
    DriveSnapshot, EndocrineSnapshot, LobeKind, SensorChannelGene, SensorChannelKind,
    SensorEncoderSourceGroup,
};
use serde_json::Value;
use std::ops::Range;

fn compile_genome(
    genome: &BrainGenome,
    development: &DevelopmentState,
    sensor_profile: SensorProfile,
) -> BrainPhenotype {
    let capacity = BrainCapacityClass::production_for_id(genome.brain_class_id).unwrap();
    PhenotypeCompiler::compile(genome, &capacity, development, sensor_profile).unwrap()
}

#[test]
fn inherited_decoder_priors_favor_safe_ingestion_and_target_pain_avoidance() {
    for class_id in [
        BrainCapacityClass::N512_ID,
        BrainCapacityClass::N1024_ID,
        BrainCapacityClass::N2048_ID,
    ] {
        let capacity = BrainCapacityClass::production_for_id(class_id).unwrap();
        let genome = BrainGenome::scaffold(4_303, class_id);
        let development =
            DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
        let phenotype = PhenotypeCompiler::compile(
            &genome,
            &capacity,
            &development,
            SensorProfile::GroundedObjectSlotsV1,
        )
        .unwrap();
        for family in [CandidateActionFamily::Ingest, CandidateActionFamily::Avoid] {
            let plan = phenotype
                .candidate_decoder()
                .families()
                .iter()
                .find(|row| row.family() == family)
                .unwrap();
            assert!(plan.decoder_synapse_count() > 0);
        }
        let memory_lane_start = phenotype
            .candidate_decoder()
            .memory_channel()
            .unwrap()
            .target_latent_lane_start() as u16;
        let motor = phenotype
            .lobe_layout()
            .region(LobeKind::ActionPlanning)
            .unwrap();
        assert!(phenotype
            .neuron_dynamics()
            .iter()
            .enumerate()
            .all(|(index, dynamics)| {
                let expected = if motor.contains_neuron(index as u32) {
                    0.05_f32
                } else {
                    0.0_f32
                };
                dynamics.bias().to_bits() == expected.to_bits()
            }));
        let mut ingest_pain = 0.0_f32;
        let mut ingest_danger = 0.0_f32;
        let mut avoid_pain = 0.0_f32;
        for synapse in phenotype.synapses() {
            let CompiledSynapseKind::Decoder(coordinate) = synapse.kind() else {
                continue;
            };
            if coordinate.head() != DecoderHeadKind::MemoryContext {
                continue;
            }
            let lane = coordinate.input_lane() - memory_lane_start;
            match (coordinate.family(), lane) {
                (CandidateActionFamily::Ingest, 2) => ingest_pain += synapse.genetic_weight(),
                (CandidateActionFamily::Ingest, 10) => ingest_danger += synapse.genetic_weight(),
                (CandidateActionFamily::Avoid, 2) => avoid_pain += synapse.genetic_weight(),
                _ => {}
            }
        }
        assert!(ingest_pain < 0.0);
        assert!(ingest_danger < 0.0);
        assert!(avoid_pain > 0.0);
    }
}

fn sensor_lane_spec(kind: SensorChannelKind) -> (SensorEncoderSourceGroup, Range<u16>) {
    match kind {
        SensorChannelKind::Vision | SensorChannelKind::GlyphVision => {
            (SensorEncoderSourceGroup::SensoryChannel, 0..16)
        }
        SensorChannelKind::Hearing => (SensorEncoderSourceGroup::SensoryChannel, 16..24),
        SensorChannelKind::Smell | SensorChannelKind::Taste => {
            (SensorEncoderSourceGroup::SensoryChannel, 24..32)
        }
        SensorChannelKind::Touch => (SensorEncoderSourceGroup::SensoryChannel, 32..40),
        SensorChannelKind::Proprioception => (SensorEncoderSourceGroup::Body, 0..13),
        SensorChannelKind::Interoception => (SensorEncoderSourceGroup::Homeostasis, 0..22),
    }
}

fn sensor_gene_is_active(gene: &SensorChannelGene, development: &DevelopmentState) -> bool {
    let passes_maturation =
        f32::from(gene.enabled_at_maturation) <= development.maturation.raw() * 100.0;
    let passes_allowlist = development.active_sensor_channels.is_empty()
        || development.active_sensor_channels.contains(&gene.kind);
    passes_maturation && passes_allowlist
}

fn assignment_count_for_gene(phenotype: &BrainPhenotype, gene: &SensorChannelGene) -> usize {
    let (source_group, source_range) = sensor_lane_spec(gene.kind);
    let region = phenotype
        .lobe_layout()
        .region(gene.target_lobe)
        .expect("an active sensor gene must name a compiled lobe");
    phenotype
        .sensor_encoder()
        .assignments()
        .iter()
        .filter(|assignment| {
            assignment.source_group() == source_group
                && source_range.contains(&assignment.source_index())
                && region.contains_neuron(assignment.target_neuron())
        })
        .count()
}

fn recurrent_coordinate(synapse: &CompiledSynapse) -> Option<(u16, u32, u32)> {
    matches!(synapse.kind(), CompiledSynapseKind::Recurrent).then_some((
        synapse.route_index(),
        synapse.source(),
        synapse.target(),
    ))
}

fn decoder_coordinate(synapse: &CompiledSynapse) -> Option<(u16, u32, u8, u16, u16, u32, u32)> {
    match synapse.kind() {
        CompiledSynapseKind::Recurrent => None,
        CompiledSynapseKind::Decoder(coordinate) => Some((
            synapse.route_index(),
            coordinate.head().raw(),
            coordinate.family().raw(),
            coordinate.input_lane(),
            coordinate.motor_index(),
            synapse.source(),
            synapse.target(),
        )),
    }
}

fn perturb_json_value(value: &mut Value) {
    match value {
        Value::Null => *value = Value::Bool(true),
        Value::Bool(boolean) => *boolean = !*boolean,
        Value::Number(number) => {
            if let Some(unsigned) = number.as_u64() {
                *value = Value::from(unsigned ^ 1);
            } else if let Some(signed) = number.as_i64() {
                *value = Value::from(signed ^ 1);
            } else {
                *value = Value::from(number.as_f64().unwrap() + 0.03125);
            }
        }
        Value::String(text) => text.push_str("-tampered"),
        Value::Array(values) => {
            assert!(!values.is_empty(), "tamper target array must be nonempty");
            perturb_json_value(&mut values[0]);
        }
        Value::Object(fields) => {
            let (_, nested) = fields
                .iter_mut()
                .next()
                .expect("tamper target object must be nonempty");
            perturb_json_value(nested);
        }
    }
}

fn tamper_at(mut serialized: Value, pointer: &str) -> Value {
    let value = serialized
        .pointer_mut(pointer)
        .unwrap_or_else(|| panic!("missing serialized test path {pointer}"));
    perturb_json_value(value);
    serialized
}

#[test]
fn recurrent_and_decoder_coordinates_are_sorted_unique_and_in_range() {
    let phenotype = compile(BrainCapacityClass::N512_ID, 0xC001);
    let decoder = phenotype.candidate_decoder();

    let recurrent = phenotype
        .synapses()
        .iter()
        .filter_map(recurrent_coordinate)
        .collect::<Vec<_>>();
    assert!(!recurrent.is_empty());
    assert!(
        recurrent.windows(2).all(|pair| pair[0] < pair[1]),
        "recurrent coordinates must be strictly sorted and unique",
    );
    for &(_, source, target) in &recurrent {
        assert!(source < phenotype.neuron_count());
        assert!(target < phenotype.neuron_count());
    }

    let decoder_coordinates = phenotype
        .synapses()
        .iter()
        .filter_map(decoder_coordinate)
        .collect::<Vec<_>>();
    assert!(!decoder_coordinates.is_empty());
    assert!(
        decoder_coordinates.windows(2).all(|pair| pair[0] < pair[1]),
        "decoder coordinates must be strictly sorted and unique",
    );
    for &(_, head, family, input_lane, motor_index, source, target) in &decoder_coordinates {
        assert!(family < 8);
        assert!(input_lane < decoder.flattened_input_lane_count());
        assert!(source < phenotype.neuron_count());
        assert!(target < phenotype.neuron_count());
        match DecoderHeadKind::try_from_raw(head).unwrap() {
            DecoderHeadKind::ActionCandidate => {
                assert!(input_lane < decoder.feature_count());
                assert!(motor_index < decoder.motor_width());
                assert_eq!(source, decoder.motor_start() + u32::from(motor_index));
                assert_eq!(target, decoder.motor_start() + u32::from(motor_index));
            }
            DecoderHeadKind::MemoryContext => {
                let channel = decoder.memory_channel().unwrap();
                let episodic = phenotype
                    .lobe_layout()
                    .region(LobeKind::MemoryInterface)
                    .unwrap();
                let core = phenotype
                    .lobe_layout()
                    .region(LobeKind::TemporalPredictive)
                    .unwrap();
                assert!(input_lane >= channel.target_latent_lane_start() as u16);
                assert!(input_lane < channel.decoder_input_stride() as u16);
                assert_eq!(motor_index, u16::from(family));
                assert!(episodic.contains_neuron(source));
                assert_eq!(target, core.start + u32::from(motor_index));
            }
            DecoderHeadKind::SpeechPayload => {
                panic!("procedural N512 must not compile a speech decoder")
            }
            DecoderHeadKind::CognitiveContext => {
                panic!("procedural N512 must not compile a cognitive decoder")
            }
        }
    }
}

#[test]
fn projections_routes_and_global_budgets_are_exact_partitions() {
    let phenotype = compile(BrainCapacityClass::N512_ID, 0x00B0_D6E7);
    let capacity = BrainCapacityClass::n512();
    let budgets = phenotype.budgets();
    budgets.validate_against(&capacity).unwrap();

    assert_eq!(phenotype.projections().len(), budgets.routes.len());
    let mut cursor = 0_u32;
    for (expected_route_index, (projection, receipt)) in phenotype
        .projections()
        .iter()
        .zip(&budgets.routes)
        .enumerate()
    {
        let expected_route_index = u16::try_from(expected_route_index).unwrap();
        assert_eq!(projection.route_index(), expected_route_index);
        assert_eq!(receipt.route_index, expected_route_index);

        let (start, len) = projection.synapse_range();
        assert_eq!(start, cursor, "projection spans must be gap-free");
        let end = start.checked_add(len).unwrap();
        let slice = &phenotype.synapses()[start as usize..end as usize];
        assert!(
            slice
                .iter()
                .all(|synapse| synapse.route_index() == expected_route_index),
            "a projection span may contain only its own route",
        );
        let source_region = phenotype
            .lobe_layout()
            .region(projection.source_lobe())
            .unwrap();
        let target_region = phenotype
            .lobe_layout()
            .region(projection.target_lobe())
            .unwrap();
        for synapse in slice {
            assert!(source_region.contains_neuron(synapse.source()));
            assert!(target_region.contains_neuron(synapse.target()));
            // Route signs constrain recurrent biology, not mathematical readouts.
            match (synapse.kind(), projection.projection_type()) {
                (CompiledSynapseKind::Recurrent, alife_core::ProjectionType::LateralInhibition) => {
                    assert!(synapse.genetic_weight() < 0.0)
                }
                (
                    CompiledSynapseKind::Recurrent,
                    alife_core::ProjectionType::Homeostatic
                    | alife_core::ProjectionType::MotorProposal,
                ) => {
                    assert!(synapse.genetic_weight() >= 0.0)
                }
                _ => {}
            }
        }

        let mut recurrent = 0_u32;
        let mut action_decoder = 0_u32;
        let mut memory_decoder = 0_u32;
        for synapse in slice {
            match synapse.kind() {
                CompiledSynapseKind::Recurrent => recurrent += 1,
                CompiledSynapseKind::Decoder(coordinate) => match coordinate.head() {
                    DecoderHeadKind::ActionCandidate | DecoderHeadKind::SpeechPayload => {
                        action_decoder += 1
                    }
                    DecoderHeadKind::MemoryContext => memory_decoder += 1,
                    DecoderHeadKind::CognitiveContext => action_decoder += 1,
                },
            }
        }
        assert_eq!(receipt.recurrent_synapses, recurrent);
        assert_eq!(receipt.action_decoder_synapses, action_decoder);
        assert_eq!(receipt.memory_decoder_synapses, memory_decoder);
        assert_eq!(
            len,
            recurrent
                .checked_add(action_decoder)
                .and_then(|value| value.checked_add(memory_decoder))
                .unwrap(),
        );
        assert_eq!(receipt.active_tiles, projection.active_tile_count());
        cursor = end;
    }

    let global = &budgets.global;
    assert_eq!(cursor as usize, phenotype.synapses().len());
    assert_eq!(global.neuron_count, phenotype.neuron_count());
    assert_eq!(global.total_synapses as usize, phenotype.synapses().len());
    assert_eq!(
        global.total_synapses,
        global
            .recurrent_synapses
            .checked_add(global.action_decoder_synapses)
            .and_then(|value| value.checked_add(global.memory_decoder_synapses))
            .unwrap(),
    );
    assert_eq!(
        budgets
            .routes
            .iter()
            .map(|route| route.recurrent_synapses)
            .sum::<u32>(),
        global.recurrent_synapses,
    );
    assert_eq!(
        budgets
            .routes
            .iter()
            .map(|route| route.action_decoder_synapses)
            .sum::<u32>(),
        global.action_decoder_synapses,
    );
    assert_eq!(
        budgets
            .routes
            .iter()
            .map(|route| route.memory_decoder_synapses)
            .sum::<u32>(),
        global.memory_decoder_synapses,
    );
    assert_eq!(
        budgets
            .routes
            .iter()
            .map(|route| route.active_tiles)
            .sum::<u32>(),
        global.active_tiles,
    );
    assert_eq!(
        budgets
            .routes
            .iter()
            .map(|route| route.immutable_payload_words)
            .sum::<u32>(),
        global.immutable_payload_words,
    );
}

#[test]
fn encoder_has_exact_abi_widths_sorted_assignments_and_every_active_sensor() {
    let capacity = BrainCapacityClass::n512();
    let genome = BrainGenome::scaffold(0x0E11_C0DE, capacity.id());
    let development =
        DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
    let phenotype = compile_genome(&genome, &development, SensorProfile::PrivilegedAffordanceV1);
    let encoder = phenotype.sensor_encoder();
    encoder.validate_against(&phenotype).unwrap();

    assert_eq!(encoder.sensory_lane_count(), 42);
    assert_eq!(encoder.body_lane_count(), 13);
    assert_eq!(encoder.homeostasis_lane_count(), 22);
    assert_eq!(
        encoder.homeostasis_lane_count(),
        (DriveSnapshot::CHANNEL_COUNT + EndocrineSnapshot::CHANNEL_COUNT) as u16,
    );

    let assignment_keys = encoder
        .assignments()
        .iter()
        .map(|assignment| {
            (
                assignment.target_neuron(),
                assignment.source_group().raw(),
                assignment.source_index(),
            )
        })
        .collect::<Vec<_>>();
    assert!(
        assignment_keys.windows(2).all(|pair| pair[0] < pair[1]),
        "encoder assignments must be strictly sorted and duplicate-free",
    );

    let active_genes = genome
        .sensor_layout
        .channels
        .iter()
        .filter(|gene| sensor_gene_is_active(gene, &development))
        .collect::<Vec<_>>();
    let active_input_lobes = active_genes
        .iter()
        .map(|gene| gene.target_lobe)
        .collect::<Vec<_>>();
    for assignment in encoder.assignments() {
        let width = match assignment.source_group() {
            SensorEncoderSourceGroup::SensoryChannel => encoder.sensory_lane_count(),
            SensorEncoderSourceGroup::Body => encoder.body_lane_count(),
            SensorEncoderSourceGroup::Homeostasis => encoder.homeostasis_lane_count(),
            SensorEncoderSourceGroup::VisibleObject => {
                alife_core::visible_object_neural::NEURAL_VISIBLE_OBJECT_LANES as u16
            }
            SensorEncoderSourceGroup::HeardLanguage | SensorEncoderSourceGroup::SemanticPrior => {
                128
            }
        };
        assert!(assignment.source_index() < width);
        let target_lobe = phenotype
            .lobe_layout()
            .lobe_by_neuron_index(assignment.target_neuron())
            .expect("every encoder target must name an enabled compiled neuron");
        assert!(target_lobe.enabled);
        assert!(
            active_input_lobes.contains(&target_lobe.kind),
            "encoder target must lie in an active sensor input lobe",
        );
    }
    for gene in active_genes {
        assert_eq!(
            assignment_count_for_gene(&phenotype, gene),
            usize::from(gene.receptor_count),
            "active sensor {:?} must compile every requested receptor",
            gene.kind,
        );
    }
}

#[test]
fn phenotype_rejects_scalar_and_nested_collection_tamper_with_the_old_hash() {
    let phenotype = compile(BrainCapacityClass::N512_ID, 0x7A6E_E001);
    let serialized = serde_json::to_value(&phenotype).unwrap();
    serde_json::from_value::<BrainPhenotype>(serialized.clone()).unwrap();

    for (label, pointer) in [
        ("top-level scalar", "/microstep_count"),
        ("lobe region", "/lobe_layout/regions/0/len"),
        ("projection span", "/projections/0/synapse_len"),
        ("synapse payload", "/synapses/0/genetic_weight"),
        ("neuron dynamics", "/neuron_dynamics/0/leak"),
        ("route receipt", "/budgets/routes/0/recurrent_synapses"),
        ("global receipt", "/budgets/global/total_synapses"),
        ("encoder assignment", "/sensor_encoder/assignments/0/scale"),
        ("decoder family", "/decoder/families/0/bias"),
    ] {
        let tampered = tamper_at(serialized.clone(), pointer);
        assert!(
            serde_json::from_value::<BrainPhenotype>(tampered).is_err(),
            "phenotype accepted {label} tamper at {pointer} with a stale hash",
        );
    }
}
