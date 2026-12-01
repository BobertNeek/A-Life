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
                    self.activation
                        .map_or(self.closed_position, |_| self.open_position),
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
                if active.tick.raw().saturating_sub(armed.tick.raw())
                    >= u64::from(self.delay_ticks)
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
        self.pressure_gates
            .retain(|_, link| link.plate != object && link.gate != object);
    }

    pub(super) fn advance_pressure_gates(&mut self) {
        // Keep the non-fixture path allocation-free and preserve commit order
        // when several plates actuate during the same tick.
        let links = self
            .pressure_gates
            .values()
            .filter(|link| link.activation.is_none())
            .copied()
            .collect::<Vec<_>>();
        for link in links {
            let plate = &self.objects[&link.plate.raw()];
            let load = link.armed_at.or_else(|| {
                self.objects
                    .values()
                    .filter(|o| {
                        matches!(
                            o.kind,
                            WorldObjectKind::Ball
                                | WorldObjectKind::ActivityToy
                                | WorldObjectKind::Food
                        ) && !o.consumed
                            && o.carried_by.is_none()
                            && self.player_held_object() != Some(o.id)
                            && o.radius >= link.minimum_load_radius
                            && distance(o.position, plate.position)
                                <= plate.radius.min(LOAD_SNAP_DISTANCE)
                    })
                    .min_by(|a, b| {
                        distance(a.position, plate.position)
                            .total_cmp(&distance(b.position, plate.position))
                    })
                    .map(|o| PressureGateActivation {
                        tick: self.tick,
                        load: o.id,
                        load_position: o.position,
                    })
            });
            let Some(activation) = load else { continue };
            if link.delay_ticks != 0 && link.armed_at.is_none() {
                self.pressure_gates
                    .get_mut(&link.plate.raw())
                    .expect("active link exists")
                    .armed_at = Some(activation);
                continue;
            }
            if self.tick.raw().saturating_sub(activation.tick.raw()) < u64::from(link.delay_ticks) {
                continue;
            }
            let gate_radius = self.objects[&link.gate.raw()].radius;
            // Never slide solid geometry through a living body or a held prop.
            if self.objects.values().any(|o| {
                o.id != link.gate
                    && !o.consumed
                    && o.kind != WorldObjectKind::PressurePlate
                    && motion_sphere_entry(
                        link.closed_position,
                        link.open_position,
                        o.position,
                        gate_radius + o.radius,
                    )
                    .is_some()
            }) {
                continue;
            }
            let gate = self
                .objects
                .get_mut(&link.gate.raw())
                .expect("linked gate exists");
            gate.position = link.open_position;
            gate.grounded_physical.velocity = Vec3f::ZERO;
            self.pressure_gates
                .get_mut(&link.plate.raw())
                .expect("active link exists")
                .activation = Some(PressureGateActivation {
                tick: self.tick,
                ..activation
            });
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
            let gate = self
                .objects
                .iter()
                .find(|o| o.id == link.gate)
                .ok_or(ScaffoldContractError::InvalidId)?;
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
                if terrain.surface().resolve_move_with(
                    link.closed_position,
                    link.open_position,
                    limits,
                ) != Some(link.open_position)
                {
                    return Err(ScaffoldContractError::InvalidId);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alife_core::{ActionTarget, DurationTicks};

    const OWNER: OrganismId = OrganismId(1);

    fn fixture(
        connected: bool,
        radius: f32,
    ) -> (HeadlessWorld, WorldEntityId, WorldEntityId, WorldEntityId) {
        let mut world = HeadlessScenarioBuilder::new(57)
            .agent("actor", OWNER, Vec3f::ZERO)
            .pressure_plate("plate", Vec3f::new(0.50, 0.0, 0.0), 0.26)
            .obstacle("gate", Vec3f::new(2.0, 0.0, 0.0), 0.43)
            .build()
            .unwrap();
        let load = world
            .editor_spawn_object(WorldEditorSpawnSpec {
                label: "cargo".to_owned(),
                kind: WorldObjectKind::Ball,
                organism_id: None,
                position: Vec3f::new(0.32, 0.0, 0.0),
                radius,
                nutrition: 0.0,
                hazard_pain: 0.0,
                token_id: None,
            })
            .unwrap();
        let plate = world.entity_id("plate").unwrap();
        let gate = world.entity_id("gate").unwrap();
        if connected {
            world
                .editor_link_pressure_gate(plate, gate, Vec3f::new(2.0, 0.0, 1.5), 0.25)
                .unwrap();
        }
        (world, load, plate, gate)
    }

    fn grab(world: &mut HeadlessWorld, load: WorldEntityId) -> GripTransferKind {
        let command = ActionCommand::structured(
            OWNER,
            HeadlessActionIds::GRAB,
            ActionKind::Interact,
            ActionTarget::new(Some(load), None),
            Intensity::new(1.0).unwrap(),
            DurationTicks::new(1),
            Confidence::new(1.0).unwrap(),
            0,
            None,
            None,
            None,
        )
        .unwrap();
        let result = world.apply_command(&command).unwrap();
        assert!(result.execution.succeeded);
        result.grip_transfers[0].kind
    }

    #[test]
    fn plate_occludes_at_its_surface_but_leaves_the_grip_visible_above_it() {
        let (mut world, load, plate, _) = fixture(false, 0.24);
        grab(&mut world, load);
        let observer = world.agent_for(OWNER).unwrap();
        assert!(world.object_in_sight(observer, world.entity(load).unwrap()));
        let pad = world.entity(plate).unwrap();
        let height = pad.sight_sample_height();
        let ray = |y| {
            world.first_sight_hit(
                Vec3f::new(0.0, y, 0.0),
                Vec3f::new(1.0, 0.0, 0.0),
                0.8,
                observer.id,
                Some(load),
            )
        };
        assert!(ray(height).is_some());
        assert!(ray(height * 3.0).is_none());
    }

    #[test]
    fn releasing_a_held_load_commits_one_physical_gate_move_and_reopens() {
        let (mut world, load, plate, gate) = fixture(true, 0.30);
        assert_eq!(grab(&mut world, load), GripTransferKind::Acquired);
        world.try_advance_tick().unwrap();
        assert!(world.pressure_gates().next().unwrap().activation.is_none());
        let corridor = (Vec3f::new(1.0, 0.0, 0.0), Vec3f::new(3.0, 0.0, 0.0));
        assert_eq!(
            world.first_motion_blocker(corridor.0, corridor.1),
            Some(gate)
        );
        let original = serde_json::to_vec(&world.save_state()).unwrap();
        let mut clone =
            HeadlessWorld::from_save_state(&serde_json::from_slice(&original).unwrap()).unwrap();
        for life in [&mut world, &mut clone] {
            assert_eq!(grab(life, load), GripTransferKind::Released);
            life.try_advance_tick().unwrap();
            let activation = life.pressure_gates().next().unwrap().activation.unwrap();
            assert_eq!(activation.load, load);
            assert_eq!(activation.tick, life.tick());
            assert_eq!(
                activation.load_position,
                life.entity(plate).unwrap().position
            );
            assert_eq!(life.first_motion_blocker(corridor.0, corridor.1), None);
            life.try_advance_tick().unwrap();
            assert_eq!(
                life.pressure_gates().next().unwrap().activation,
                Some(activation)
            );
        }
        assert_eq!(
            serde_json::to_vec(&world.save_state()).unwrap(),
            serde_json::to_vec(&clone.save_state()).unwrap()
        );
        let mut invalid = world.save_state();
        invalid.objects.retain(|object| object.id != gate);
        assert!(HeadlessWorld::from_save_state(&invalid).is_err());
    }

    #[test]
    fn a_disconnected_plate_or_small_load_keeps_the_gate_solid() {
        for (connected, radius) in [(false, 0.30), (true, 0.19)] {
            let (mut world, load, _, gate) = fixture(connected, radius);
            grab(&mut world, load);
            grab(&mut world, load);
            world.try_advance_tick().unwrap();
            assert!(world.pressure_gates().all(|link| link.activation.is_none()));
            assert_eq!(
                world.entity(gate).unwrap().position,
                Vec3f::new(2.0, 0.0, 0.0)
            );
        }
    }

    #[test]
    fn armed_delayed_latch_reopens_and_moves_only_after_the_saved_delay() {
        let (mut world, load, plate, gate) = fixture(false, 0.30);
        let open = Vec3f::new(2.0, 0.0, 1.5);
        world
            .editor_link_pressure_gate_after(plate, gate, open, 0.25, 4)
            .unwrap();
        assert_eq!(grab(&mut world, load), GripTransferKind::Acquired);
        world.try_advance_tick().unwrap();
        assert_eq!(grab(&mut world, load), GripTransferKind::Released);
        world.try_advance_tick().unwrap();
        let saved = world.save_state();
        let mut reopened = HeadlessWorld::from_save_state(&saved).unwrap();
        for life in [&mut world, &mut reopened] {
            let armed = life.pressure_gates().next().unwrap().armed_at.unwrap();
            assert_eq!(armed.load, load);
            assert_eq!(armed.tick, life.tick());
            for _ in 0..3 {
                life.try_advance_tick().unwrap();
                assert!(life.pressure_gates().next().unwrap().activation.is_none());
            }
            life.try_advance_tick().unwrap();
            let triggered = life.pressure_gates().next().unwrap().activation.unwrap();
            assert_eq!(triggered.tick.raw() - armed.tick.raw(), 4);
            assert_eq!(triggered.load, load);
            assert_eq!(life.entity(gate).unwrap().position, open);
        }
        assert_eq!(world.save_state(), reopened.save_state());
    }
}
