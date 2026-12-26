//! A world-owned plate can move a linked solid gate once when loaded by a
//! loose object. Creature actions, player placement and rolling share this path.
use super::*;

const MAX_LINKS: usize = 32;
const PLATE_TRAVEL: f32 = 4.0;
const LOAD_SNAP_DISTANCE: f32 = 0.25;
const MAX_DELAY_TICKS: u16 = 32;

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PressureGateActivation {
    pub tick: Tick,
    pub load: WorldEntityId,
    pub load_position: Vec3f,
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PressureGate {
    pub plate: WorldEntityId,
    pub gate: WorldEntityId,
    pub closed_position: Vec3f,
    pub open_position: Vec3f,
    /// A footprint restriction, expressed in ordinary world metres.
    pub minimum_load_radius: f32,
    #[serde(default, skip_serializing_if = "delay_is_zero")]
    pub delay_ticks: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub armed_at: Option<PressureGateActivation>,
    pub activation: Option<PressureGateActivation>,
}

fn delay_is_zero(delay: &u16) -> bool {
    *delay == 0
}

impl PressureGate {
    fn validate(
        &self,
        key: u64,
        tick: Tick,
        next_id: u64,
        plate: Option<(WorldObjectKind, bool)>,
        gate: Option<(WorldObjectKind, bool, Vec3f)>,
    ) -> Result<(), ScaffoldContractError> {
        self.plate.validate()?;
        self.gate.validate()?;
        self.closed_position.validate()?;
        self.open_position.validate()?;
        let travel = distance(self.closed_position, self.open_position);
        if key != self.plate.raw()
            || !(0.6..=PLATE_TRAVEL).contains(&travel)
            || !(0.10..=1.0).contains(&self.minimum_load_radius)
            || self.delay_ticks > MAX_DELAY_TICKS
            || plate != Some((WorldObjectKind::PressurePlate, false))
            || gate
                != Some((
                    WorldObjectKind::Obstacle,
                    false,
                    self.activation.map_or(self.closed_position, |_| self.open_position),
                ))
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        for activation in [self.activation, self.armed_at].into_iter().flatten() {
            activation.load.validate()?;
            activation.load_position.validate()?;
            activation.load_position.validate()?;
            if activation.tick > tick
                || activation.load.raw() >= next_id
                || activation.load == self.plate
                || activation.load == self.gate
            {
                return Err(ScaffoldContractError::InvalidId);
            }
        }
        match (self.delay_ticks, self.armed_at, self.activation) {
            (0, None, _) | (1.., _, None) => {}
            (1.., Some(armed), Some(active))
                if active.tick.raw().saturating_sub(armed.tick.raw()) >= u64::from(self.delay_ticks)
                    && active.load == armed.load
                    && active.load_position == armed.load_position => {}
            _ => return Err(ScaffoldContractError::InvalidId),
        }
        Ok(())
    }
}

impl HeadlessWorld {
    /// Link a non-solid surface marker to a movable solid world object.
    /// Linking alone does not move the gate or schedule any animal action.
    pub fn editor_link_pressure_gate(
        &mut self,
        plate: WorldEntityId,
        gate: WorldEntityId,
        open_position: Vec3f,
        minimum_load_radius: f32,
    ) -> Result<(), ScaffoldContractError> {
        self.editor_link_pressure_gate_after(plate, gate, open_position, minimum_load_radius, 0)
    }

    /// Create a pressure latch whose displacement occurs at least
    /// `delay_ticks` after a load is admitted. The latch and the subsequent
    /// move have separate committed world-tick evidence.
    pub fn editor_link_pressure_gate_after(
        &mut self,
        plate: WorldEntityId,
        gate: WorldEntityId,
        mut open_position: Vec3f,
        minimum_load_radius: f32,
        delay_ticks: u16,
    ) -> Result<(), ScaffoldContractError> {
        if self.pressure_gates.len() >= MAX_LINKS
            || self.pressure_gates.contains_key(&plate.raw())
            || self.pressure_gates.values().any(|link| link.gate == gate)
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        open_position.validate()?;
        let plate_object = self.entity(plate);
        let gate_object = self.entity(gate).ok_or(ScaffoldContractError::InvalidId)?;
        if let Some(terrain) = &self.terrain {
            let mut limits = terrain.limits();
            limits.body_radius = gate_object.radius;
            open_position = terrain
                .surface()
                .resolve_move_with(gate_object.position, open_position, limits)
                .ok_or(ScaffoldContractError::InvalidId)?;
        }
        let link = PressureGate {
            plate,
            gate,
            closed_position: gate_object.position,
            open_position,
            minimum_load_radius,
            delay_ticks,
            armed_at: None,
            activation: None,
        };
        link.validate(
            plate.raw(),
            self.tick,
            self.next_entity_id,
            plate_object.map(|o| (o.kind, o.consumed)),
            Some((gate_object.kind, gate_object.consumed, gate_object.position)),
        )?;
        self.pressure_gates.insert(plate.raw(), link);
        Ok(())
    }
    pub fn pressure_gates(&self) -> impl Iterator<Item = &PressureGate> {
        self.pressure_gates.values()
    }
    pub(super) fn detach_pressure_gate_for(&mut self, object: WorldEntityId) {
        self.pressure_gates.retain(|_, link| link.plate != object && link.gate != object);
    }
    pub(super) fn advance_pressure_gates(&mut self) {
        // Keep the non-fixture path allocation-free and preserve commit order
        // when several plates actuate during the same tick.
        let links = self.pressure_gates.values().filter(|link| link.activation.is_none()).copied().collect::<Vec<_>>();
        for link in links {
            let plate_position = self.objects[&link.plate.raw()].position;
            let plate_reach = self.objects[&link.plate.raw()].radius.min(LOAD_SNAP_DISTANCE);
            let player_held = self.player_held_object();
            let is_valid_load = |o: &WorldObject| -> bool {
                matches!(o.kind, WorldObjectKind::Ball | WorldObjectKind::ActivityToy | WorldObjectKind::Food)
                    && !o.consumed
                    && o.carried_by.is_none()
                    && player_held != Some(o.id)
                    && o.radius >= link.minimum_load_radius
                    && distance(o.position, plate_position) <= plate_reach
            };
            // Verify an armed delayed latch still has its load resting on the plate.
            let armed = link.armed_at.filter(|armed| {
                self.objects
                    .get(&armed.load.raw())
                    .is_some_and(|o| is_valid_load(o) && o.position == armed.load_position)
            });
            if link.armed_at.is_some() && armed.is_none() {
                self.pressure_gates.get_mut(&link.plate.raw()).expect("active link exists").armed_at = None;
            }
            let load = armed.or_else(|| {
                self.objects
                    .values()
                    .filter(|o| is_valid_load(o))
                    .min_by(|a, b| {
                        distance(a.position, plate_position).total_cmp(&distance(b.position, plate_position))
                    })
                    .map(|o| PressureGateActivation { tick: self.tick, load: o.id, load_position: o.position })
            });
            let Some(activation) = load else { continue };
            if link.delay_ticks != 0 && armed.is_none() {
                self.pressure_gates.get_mut(&link.plate.raw()).expect("active link exists").armed_at = Some(activation);
                continue;
            }
            if self.tick.raw().saturating_sub(activation.tick.raw()) < u64::from(link.delay_ticks) {
                continue;
            }
            let gate_radius = self.objects[&link.gate.raw()].radius;
            // Never slide solid geometry through or onto a living body or a held prop.
            if self.objects.values().any(|o| {
                o.id != link.gate
                    && !o.consumed
                    && o.kind != WorldObjectKind::PressurePlate
                    && (distance(o.position, link.open_position) <= gate_radius + o.radius
                        || motion_sphere_entry(
                            link.closed_position,
                            link.open_position,
                            o.position,
                            gate_radius + o.radius,
                        )
                        .is_some())
            }) {
                continue;
            }
            let gate = self.objects.get_mut(&link.gate.raw()).expect("linked gate exists");
            gate.position = link.open_position;
            gate.grounded_physical.velocity = Vec3f::ZERO;
            self.pressure_gates.get_mut(&link.plate.raw()).expect("active link exists").activation =
                Some(PressureGateActivation { tick: self.tick, ..activation });
        }
    }
}

impl crate::WorldSaveState {
    pub(crate) fn validate_pressure_gates(
        &self,
        terrain: Option<&crate::WorldTerrain>,
    ) -> Result<(), ScaffoldContractError> {
        if self.pressure_gates.len() > MAX_LINKS {
            return Err(ScaffoldContractError::InvalidId);
        }
        let mut used_gates = BTreeSet::new();
        for (&key, link) in &self.pressure_gates {
            let plate = self.objects.iter().find(|o| o.id == link.plate);
            let gate = self.objects.iter().find(|o| o.id == link.gate).ok_or(ScaffoldContractError::InvalidId)?;
            if !used_gates.insert(link.gate.raw()) {
                return Err(ScaffoldContractError::InvalidId);
            }
            link.validate(
                key,
                self.tick,
                self.next_entity_id,
                plate.map(|o| (o.kind, o.consumed)),
                Some((gate.kind, gate.consumed, gate.position)),
            )?;
            if let Some(terrain) = terrain {
                let mut limits = terrain.limits();
                limits.body_radius = gate.radius;
                if terrain.surface().resolve_move_with(link.closed_position, link.open_position, limits)
                    != Some(link.open_position)
                {
                    return Err(ScaffoldContractError::InvalidId);
                }
            }
        }
        Ok(())
    }
}
