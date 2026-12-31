//! Deterministic ecology and resource cycles for headless worlds.

use std::collections::BTreeSet;

use alife_core::{
    ContractError,
    ContractError::{InvalidId, ScalarOutOfRange},
    ContractResult, NormalizedScalar, Tick, Vec3f, WorldEntityId,
};

pub const G07_ECOLOGY_SCHEMA: &str = "alife.g07.world_ecology.v1";
pub const G07_ECOLOGY_SCHEMA_VERSION: u16 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct EcologyZoneId(pub u32);

impl EcologyZoneId {
    pub const fn raw(self) -> u32 {
        self.0
    }
    pub fn validate(self) -> ContractResult<()> {
        if self.0 == 0 {
            Err(InvalidId)
        } else {
            Ok(())
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum TerrainZoneKind {
    Meadow,
    Grove,
    Wetland,
    Rocky,
    Nest,
    HazardField,
}

impl TerrainZoneKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Meadow => "meadow",
            Self::Grove => "grove",
            Self::Wetland => "wetland",
            Self::Rocky => "rocky",
            Self::Nest => "nest",
            Self::HazardField => "hazard-field",
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TerrainZone {
    pub id: EcologyZoneId,
    pub label: String,
    pub kind: TerrainZoneKind,
    pub center: Vec3f,
    pub radius: f32,
    pub resource_bias: f32,
    pub hazard_pressure: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub microclimate: Option<crate::ZoneMicroclimate>,
}

impl TerrainZone {
    pub fn new(
        id: EcologyZoneId,
        label: impl Into<String>,
        kind: TerrainZoneKind,
        center: Vec3f,
        radius: f32,
        resource_bias: f32,
        hazard_pressure: f32,
    ) -> ContractResult<Self> {
        let zone =
            Self { id, label: label.into(), kind, center, radius, resource_bias, hazard_pressure, microclimate: None };
        zone.validate()?;
        Ok(zone)
    }
    pub fn contains(&self, position: Vec3f) -> bool {
        if self.microclimate.is_some() {
            crate::island_climate::horizontal_distance(self.center, position.x, position.z) <= self.radius
        } else {
            let (dx, dy, dz) = (self.center.x - position.x, self.center.y - position.y, self.center.z - position.z);
            (dx * dx + dy * dy + dz * dz).sqrt() <= self.radius
        }
    }
    pub fn validate(&self) -> ContractResult<()> {
        self.id.validate()?;
        bail_if!(self.label.is_empty(), InvalidId);
        self.center.validate()?;
        if [self.radius, self.resource_bias, self.hazard_pressure].into_iter().any(|v| !v.is_finite()) {
            return Err(ContractError::NonFiniteFloat);
        }
        alife_core::reject_if(
            self.microclimate.as_ref().is_some_and(|c| !c.valid())
                || self.radius <= 0.0
                || !(0.0..=1.0).contains(&self.resource_bias)
                || !(0.0..=1.0).contains(&self.hazard_pressure),
            ScalarOutOfRange,
        )
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ResourceLifecycle {
    pub object_id: WorldEntityId,
    pub home_zone: EcologyZoneId,
    pub base_nutrition: f32,
    pub regrow_after_ticks: u32,
    pub decay_after_ticks: u32,
    pub consumed_at_tick: Option<Tick>,
    pub last_regrown_tick: Option<Tick>,
    pub low_salience_marker: bool,
}

impl ResourceLifecycle {
    pub fn validate(&self) -> ContractResult<()> {
        self.object_id.validate()?;
        self.home_zone.validate()?;
        NormalizedScalar::new(self.base_nutrition)?;
        alife_core::reject_if(self.regrow_after_ticks == 0 || self.decay_after_ticks == 0, ScalarOutOfRange)
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ResourceSpawnPolicy {
    pub label_prefix: String,
    pub zone_id: EcologyZoneId,
    pub interval_ticks: u32,
    pub max_active: usize,
    pub nutrition: f32,
    pub next_spawn_tick: Tick,
    pub spawned_count: u32,
}

impl ResourceSpawnPolicy {
    pub fn validate(&self) -> ContractResult<()> {
        self.zone_id.validate()?;
        if self.label_prefix.is_empty() || self.interval_ticks == 0 || self.max_active == 0 {
            return Err(InvalidId);
        }
        NormalizedScalar::new(self.nutrition)?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EcologyConfig {
    pub max_world_objects: usize,
    pub max_resource_records: usize,
    pub max_zones: usize,
    pub max_spawn_per_tick: usize,
    pub cycle_length_ticks: u32,
}

impl Default for EcologyConfig {
    fn default() -> Self {
        Self {
            max_world_objects: 64,
            max_resource_records: 32,
            max_zones: 8,
            max_spawn_per_tick: 2,
            cycle_length_ticks: 24,
        }
    }
}

impl EcologyConfig {
    pub fn validate(self) -> ContractResult<()> {
        alife_core::reject_if(
            [
                self.max_world_objects,
                self.max_resource_records,
                self.max_zones,
                self.max_spawn_per_tick,
                self.cycle_length_ticks as usize,
            ]
            .contains(&0),
            ScalarOutOfRange,
        )
    }
}

#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EcologyMetrics {
    pub active_resources: usize,
    pub consumed_resources: usize,
    pub active_hazards: usize,
    pub zones: usize,
    pub resources_regrown: u32,
    pub resources_spawned: u32,
    pub resources_decayed: u32,
    pub cleanup_marked: u32,
    pub cap_rejections: u32,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EcologyStepReport {
    pub tick: Tick,
    pub regrown_entities: Vec<WorldEntityId>,
    pub spawned_labels: Vec<String>,
    pub decayed_entities: Vec<WorldEntityId>,
    pub cleanup_marked_entities: Vec<WorldEntityId>,
    pub cap_rejections: u32,
    pub metrics: EcologyMetrics,
}

impl Default for EcologyStepReport {
    fn default() -> Self {
        Self {
            tick: Tick::ZERO,
            regrown_entities: Vec::new(),
            spawned_labels: Vec::new(),
            decayed_entities: Vec::new(),
            cleanup_marked_entities: Vec::new(),
            cap_rejections: 0,
            metrics: EcologyMetrics::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EcologySensorySummary {
    pub schema: String,
    pub schema_version: u16,
    pub current_zone: Option<EcologyZoneId>,
    pub terrain_kind: Option<TerrainZoneKind>,
    pub resource_bias: f32,
    pub hazard_pressure: f32,
    pub cycle_phase: f32,
    pub active_resources: usize,
    pub active_hazards: usize,
}

impl EcologySensorySummary {
    pub fn validate(&self) -> ContractResult<()> {
        if self.schema != G07_ECOLOGY_SCHEMA || self.schema_version != G07_ECOLOGY_SCHEMA_VERSION {
            return Err(ScalarOutOfRange);
        }
        if let Some(id) = self.current_zone {
            id.validate()?;
        }
        for v in [self.resource_bias, self.hazard_pressure, self.cycle_phase] {
            NormalizedScalar::new(v)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EcologyState {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub orchard_beds: Vec<crate::orchard::OrchardBed>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub autonomous_critters: Vec<AutonomousCritterState>,
    pub schema: String,
    pub schema_version: u16,
    pub config: EcologyConfig,
    pub zones: Vec<TerrainZone>,
    pub resources: Vec<ResourceLifecycle>,
    pub spawn_policies: Vec<ResourceSpawnPolicy>,
    pub metrics: EcologyMetrics,
}

impl Default for EcologyState {
    fn default() -> Self {
        Self {
            schema: G07_ECOLOGY_SCHEMA.into(),
            schema_version: G07_ECOLOGY_SCHEMA_VERSION,
            autonomous_critters: Vec::new(),
            orchard_beds: Vec::new(),
            config: EcologyConfig::default(),
            zones: Vec::new(),
            resources: Vec::new(),
            spawn_policies: Vec::new(),
            metrics: EcologyMetrics::default(),
        }
    }
}

impl EcologyState {
    pub fn validate(&self) -> ContractResult<()> {
        bail_if!(
            self.schema != G07_ECOLOGY_SCHEMA
                || self.schema_version != G07_ECOLOGY_SCHEMA_VERSION
                || self.autonomous_critters.len() > self.config.max_resource_records
                || self.zones.len() > self.config.max_zones
                || self.resources.len() > self.config.max_resource_records
                || self.spawn_policies.len() > self.config.max_resource_records,
            ScalarOutOfRange
        );
        self.config.validate()?;
        crate::orchard::validate_beds(&self.orchard_beds)?;
        let (mut critter_ids, mut zone_ids, mut object_ids, mut prefixes) =
            (BTreeSet::new(), BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        for c in &self.autonomous_critters {
            c.validate()?;
            bail_if!(!critter_ids.insert(c.object_id.raw()), InvalidId);
        }
        for z in &self.zones {
            z.validate()?;
            bail_if!(!zone_ids.insert(z.id.raw()), InvalidId);
        }
        for r in &self.resources {
            r.validate()?;
            if !zone_ids.contains(&r.home_zone.raw()) || !object_ids.insert(r.object_id.raw()) {
                return Err(InvalidId);
            }
        }
        for p in &self.spawn_policies {
            p.validate()?;
            if !zone_ids.contains(&p.zone_id.raw()) || !prefixes.insert(&p.label_prefix) {
                return Err(InvalidId);
            }
        }
        Ok(())
    }
    pub fn add_zone(&mut self, zone: TerrainZone) -> ContractResult<()> {
        zone.validate()?;
        if self.zones.len() >= self.config.max_zones || self.zones.iter().any(|e| e.id == zone.id) {
            return Err(ScalarOutOfRange);
        }
        self.zones.push(zone);
        self.zones.sort_by_key(|z| z.id.raw());
        Ok(())
    }
    pub fn add_resource(&mut self, resource: ResourceLifecycle) -> ContractResult<()> {
        resource.validate()?;
        bail_if!(
            self.resources.len() >= self.config.max_resource_records
                || self.resources.iter().any(|e| e.object_id == resource.object_id),
            ScalarOutOfRange
        );
        self.resources.push(resource);
        self.resources.sort_by_key(|r| r.object_id.raw());
        Ok(())
    }
    pub fn record_consumed(&mut self, object_id: WorldEntityId, tick: Tick) {
        if let Some(r) = self.resources.iter_mut().find(|r| r.object_id == object_id) {
            r.consumed_at_tick = Some(tick);
            r.low_salience_marker = true;
        }
    }
    pub fn zone_at(&self, position: Vec3f) -> Option<&TerrainZone> {
        self.zones.iter().filter(|z| z.contains(position)).max_by(|a, b| {
            a.hazard_pressure
                .total_cmp(&b.hazard_pressure)
                .then(a.resource_bias.total_cmp(&b.resource_bias))
                .then_with(|| b.id.raw().cmp(&a.id.raw()))
        })
    }
    pub fn sensory_summary(
        &self,
        position: Vec3f,
        tick: Tick,
        active_resources: usize,
        active_hazards: usize,
    ) -> EcologySensorySummary {
        let zone = self.zone_at(position);
        EcologySensorySummary {
            schema: G07_ECOLOGY_SCHEMA.into(),
            schema_version: G07_ECOLOGY_SCHEMA_VERSION,
            current_zone: zone.map(|z| z.id),
            terrain_kind: zone.map(|z| z.kind),
            resource_bias: zone.map_or(0.0, |z| z.resource_bias),
            hazard_pressure: zone.map_or(0.0, |z| z.hazard_pressure),
            cycle_phase: cycle_phase(tick, self.config.cycle_length_ticks),
            active_resources,
            active_hazards,
        }
    }
    pub fn metrics(&self) -> EcologyMetrics {
        self.metrics.clone()
    }
    pub(crate) fn rebuild_metrics(&mut self, object_kinds: impl IntoIterator<Item = (bool, bool)>) {
        self.metrics.active_resources = 0;
        self.metrics.consumed_resources = 0;
        self.metrics.active_hazards = 0;
        for (is_food, consumed) in object_kinds {
            match (is_food, consumed) {
                (true, false) => self.metrics.active_resources += 1,
                (true, true) => self.metrics.consumed_resources += 1,
                (false, false) => self.metrics.active_hazards += 1,
                (false, true) => {}
            }
        }
        self.metrics.zones = self.zones.len();
    }
    pub(crate) fn resource_by_object_mut(&mut self, object_id: WorldEntityId) -> Option<&mut ResourceLifecycle> {
        self.resources.iter_mut().find(|r| r.object_id == object_id)
    }
    pub(crate) fn zone(&self, id: EcologyZoneId) -> Option<&TerrainZone> {
        self.zones.iter().find(|z| z.id == id)
    }
}

pub fn cycle_phase(tick: Tick, cycle_length_ticks: u32) -> f32 {
    if cycle_length_ticks == 0 {
        0.0
    } else {
        (tick.raw() % u64::from(cycle_length_ticks)) as f32 / cycle_length_ticks as f32
    }
}

pub fn deterministic_zone_position(zone: &TerrainZone, index: u32) -> Vec3f {
    let r = zone.radius * 0.45;
    let d = r * 0.7;
    let (dx, dy) = [(0., 0.), (r, 0.), (-r, 0.), (0., r), (0., -r), (d, d), (-d, d), (d, -d)][(index % 8) as usize];
    Vec3f::new(zone.center.x + dx, zone.center.y + dy, zone.center.z)
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AutonomousCritterState {
    pub object_id: WorldEntityId,
    pub rng_state: u64,
    pub speed_per_tick: f32,
    pub sight_radius: f32,
    pub heading: f32,
    pub turn_in_ticks: u16,
    pub last_tick: Tick,
    pub last_threat: Option<WorldEntityId>,
    pub last_mode: CritterMode,
    pub last_before: Vec3f,
    pub last_after: Vec3f,
    pub moved_ticks: u64,
    pub fleeing_ticks: u64,
    pub blocked_ticks: u64,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CritterMode {
    Wander,
    Flee,
    Blocked,
    Held,
    Consumed,
    Scavenge,
}
impl AutonomousCritterState {
    pub fn validate(&self) -> ContractResult<()> {
        self.object_id.validate()?;
        bail_if!(
            self.rng_state == 0
                || !self.speed_per_tick.is_finite()
                || !(0.001..=0.08).contains(&self.speed_per_tick)
                || !self.sight_radius.is_finite()
                || !(0.1..=12.0).contains(&self.sight_radius)
                || !self.heading.is_finite()
                || self.turn_in_ticks > 32,
            ScalarOutOfRange
        );
        self.last_before.validate()?;
        self.last_after.validate()?;
        if let Some(id) = self.last_threat {
            id.validate()?;
        }
        Ok(())
    }
}
