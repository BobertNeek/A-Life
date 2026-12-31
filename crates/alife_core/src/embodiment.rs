//! Portable cognitive cores bind to embodiment through typed, replaceable ports.

use serde::{Deserialize, Serialize};

use crate::{ContractError, CreaturePhenotype, Tick, Validate, WorldEntityId};

pub const EMBODIMENT_STATE_SCHEMA_VERSION: u16 = 3;
pub const MAX_EMBODIMENT_PORTS: usize = 32;
pub const MAX_BODY_SCHEMA_VALUES: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SensorCapability {
    Vision,
    Hearing,
    Chemical,
    Touch,
    Proprioception,
    Interoception,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EffectorCapability {
    Translation,
    Rotation,
    Manipulation,
    Vocalization,
    Ingestion,
    Rest,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SensorPortDescriptor {
    pub port_id: u16,
    pub capability: SensorCapability,
    pub value_lanes: u8,
    pub sample_period_ticks: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EffectorPortDescriptor {
    pub port_id: u16,
    pub capability: EffectorCapability,
    pub command_lanes: u8,
    pub safety_class: u8,
}

const fn sensor_port(port_id: u16, capability: SensorCapability, value_lanes: u8) -> SensorPortDescriptor {
    SensorPortDescriptor { port_id, capability, value_lanes, sample_period_ticks: 1 }
}

const fn effector_port(
    port_id: u16,
    capability: EffectorCapability,
    command_lanes: u8,
    safety_class: u8,
) -> EffectorPortDescriptor {
    EffectorPortDescriptor { port_id, capability, command_lanes, safety_class }
}

fn port_gain<P>(ports: &[P], values: &[f32], width_of: impl Fn(&P) -> usize, matches: impl Fn(&P) -> bool) -> f32 {
    let mut offset = 0_usize;
    for port in ports {
        let width = width_of(port);
        if matches(port) {
            let mean = values[offset..offset + width].iter().copied().sum::<f32>() / width.max(1) as f32;
            return (1.0 + mean * 0.5).clamp(0.5, 1.5);
        }
        offset += width;
    }
    0.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbodimentState {
    schema_version: u16,
    adapter_id: u64,
    entity_id: WorldEntityId,
    revision: u64,
    source_tick: Tick,
    sensors: Vec<SensorPortDescriptor>,
    effectors: Vec<EffectorPortDescriptor>,
    sensor_calibration: Vec<f32>,
    effector_controllability: Vec<f32>,
    proprioceptive_body_schema: Vec<f32>,
}

impl EmbodimentState {
    pub fn from_phenotype(
        entity_id: WorldEntityId,
        source_tick: Tick,
        phenotype: &CreaturePhenotype,
    ) -> crate::ContractResult<Self> {
        let sensors = vec![
            sensor_port(1, SensorCapability::Vision, 8),
            sensor_port(2, SensorCapability::Hearing, 4),
            sensor_port(3, SensorCapability::Chemical, 4),
            sensor_port(4, SensorCapability::Touch, 4),
            sensor_port(5, SensorCapability::Proprioception, 6),
            sensor_port(6, SensorCapability::Interoception, 8),
        ];
        let effectors = vec![
            effector_port(1, EffectorCapability::Translation, 3, 1),
            effector_port(2, EffectorCapability::Rotation, 3, 1),
            effector_port(3, EffectorCapability::Manipulation, 2, 1),
            effector_port(4, EffectorCapability::Vocalization, 4, 1),
            effector_port(5, EffectorCapability::Ingestion, 1, 2),
            effector_port(6, EffectorCapability::Rest, 1, 1),
        ];
        let sensor_lane_count: usize = sensors.iter().map(|p| usize::from(p.value_lanes)).sum();
        let effector_lane_count: usize = effectors.iter().map(|p| usize::from(p.command_lanes)).sum();
        bail_if!(
            sensor_lane_count > MAX_BODY_SCHEMA_VALUES || effector_lane_count > MAX_BODY_SCHEMA_VALUES,
            ContractError::InvalidGeneticBounds
        );
        let body_schema_len =
            (8.0 + phenotype.body.size_scale * 16.0).round().clamp(8.0, MAX_BODY_SCHEMA_VALUES as f32) as usize;
        let adapter_id = phenotype.source_genome_id.0 ^ entity_id.raw().rotate_left(23);
        let sensory_calibration = (phenotype.body.sensory_acuity * 2.0 - 1.0).clamp(-1.0, 1.0);
        let effector_controllability = ((phenotype.body.movement_efficiency
            * (phenotype.predisposition.reflex_strength - crate::ContinuousLocus::midpoint_value(0.44, 0.52)).exp2())
            * 2.0
            - 1.0)
            .clamp(-1.0, 1.0);
        let body_schema_value = (phenotype.body.size_scale * 2.0 - 1.0).clamp(-1.0, 1.0);
        Self {
            schema_version: EMBODIMENT_STATE_SCHEMA_VERSION,
            adapter_id: adapter_id.max(1),
            entity_id,
            revision: 1,
            source_tick,
            sensors,
            effectors,
            sensor_calibration: vec![sensory_calibration; sensor_lane_count],
            effector_controllability: vec![effector_controllability; effector_lane_count],
            proprioceptive_body_schema: vec![body_schema_value; body_schema_len],
        }
        .validated()
    }
    pub fn reference(entity_id: WorldEntityId, source_tick: Tick) -> crate::ContractResult<Self> {
        Self {
            schema_version: EMBODIMENT_STATE_SCHEMA_VERSION,
            adapter_id: entity_id.raw(),
            entity_id,
            revision: 1,
            source_tick,
            sensors: vec![
                sensor_port(1, SensorCapability::Vision, 8),
                sensor_port(2, SensorCapability::Hearing, 4),
                sensor_port(3, SensorCapability::Proprioception, 6),
                sensor_port(4, SensorCapability::Interoception, 8),
            ],
            effectors: vec![
                effector_port(1, EffectorCapability::Translation, 3, 1),
                effector_port(2, EffectorCapability::Rotation, 3, 1),
                effector_port(3, EffectorCapability::Vocalization, 4, 1),
                effector_port(4, EffectorCapability::Ingestion, 1, 2),
            ],
            sensor_calibration: vec![0.0; 26],
            effector_controllability: vec![0.0; 11],
            proprioceptive_body_schema: vec![0.0; 16],
        }
        .validated()
    }
    copy_getters! {
        schema_version: u16,
        adapter_id: u64,
        entity_id: WorldEntityId,
        revision: u64,
        source_tick: Tick,
    }
    slice_getters! {
        sensors: &[SensorPortDescriptor],
        effectors: &[EffectorPortDescriptor],
        sensor_calibration: &[f32],
        effector_controllability: &[f32],
    }
    pub fn body_schema(&self) -> &[f32] {
        &self.proprioceptive_body_schema
    }
    pub fn sensor_gain(&self, capability: SensorCapability) -> f32 {
        port_gain(
            &self.sensors,
            &self.sensor_calibration,
            |p| usize::from(p.value_lanes),
            |p| p.capability == capability,
        )
    }
    pub fn effector_gain(&self, capability: EffectorCapability) -> f32 {
        port_gain(
            &self.effectors,
            &self.effector_controllability,
            |p| usize::from(p.command_lanes),
            |p| p.capability == capability,
        )
    }
    pub fn proprioceptive_gain(&self) -> f32 {
        if self.proprioceptive_body_schema.is_empty() {
            return 1.0;
        }
        let mean =
            self.proprioceptive_body_schema.iter().copied().sum::<f32>() / self.proprioceptive_body_schema.len() as f32;
        (1.0 + mean * 0.25).clamp(0.75, 1.25)
    }
}

impl Validate for EmbodimentState {
    fn validate_contract(&self) -> crate::ContractResult<()> {
        self.entity_id.validate()?;
        let sensor_lane_count: usize = self.sensors.iter().map(|p| usize::from(p.value_lanes)).sum();
        let effector_lane_count: usize = self.effectors.iter().map(|p| usize::from(p.command_lanes)).sum();
        bail_if!(
            self.schema_version != EMBODIMENT_STATE_SCHEMA_VERSION
                || self.adapter_id == 0
                || self.revision == 0
                || self.sensors.is_empty()
                || self.effectors.is_empty()
                || self.sensors.len() > MAX_EMBODIMENT_PORTS
                || self.effectors.len() > MAX_EMBODIMENT_PORTS
                || self.sensor_calibration.len() > MAX_BODY_SCHEMA_VALUES
                || self.effector_controllability.len() > MAX_BODY_SCHEMA_VALUES
                || self.proprioceptive_body_schema.len() > MAX_BODY_SCHEMA_VALUES
                || self.sensor_calibration.len() != sensor_lane_count
                || self.effector_controllability.len() != effector_lane_count
                || self.proprioceptive_body_schema.is_empty()
                || self.sensors.iter().any(|p| p.port_id == 0 || p.value_lanes == 0 || p.sample_period_ticks == 0)
                || self.effectors.iter().any(|p| p.port_id == 0 || p.command_lanes == 0 || p.safety_class == 0)
                || self.sensors.iter().enumerate().any(|(i, p)| {
                    self.sensors[i + 1..].iter().any(|o| o.port_id == p.port_id || o.capability == p.capability)
                })
                || self.effectors.iter().enumerate().any(|(i, p)| {
                    self.effectors[i + 1..].iter().any(|o| o.port_id == p.port_id || o.capability == p.capability)
                }),
            ContractError::InvalidGeneticBounds
        );
        let values = self
            .sensor_calibration
            .iter()
            .chain(&self.effector_controllability)
            .chain(&self.proprioceptive_body_schema);
        crate::reject_if(
            values.into_iter().any(|v| !v.is_finite() || !(-1.0..=1.0).contains(v)),
            ContractError::ScalarOutOfRange,
        )
    }
}
