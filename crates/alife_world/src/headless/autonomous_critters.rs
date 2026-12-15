//! Autonomous edible critters advance only with native world ticks. Their controller
//! perceives nearby agents and exposed eggs through ordinary sight.
use super::*;
use crate::ecology::{AutonomousCritterState, CritterMode};

fn random_unit(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    ((*state >> 40) as u32) as f32 / 16_777_216.0
}
impl HeadlessWorld {
    pub fn enable_autonomous_critter(
        &mut self,
        object_id: WorldEntityId,
        seed: u64,
        speed_per_tick: f32,
        sight_radius: f32,
    ) -> Result<(), ScaffoldContractError> {
        let o = self
            .entity(object_id)
            .ok_or(ScaffoldContractError::InvalidId)?;
        if o.kind != WorldObjectKind::Food
            || o.organism_id.is_some()
            || o.teacher_channel.is_some()
            || o.consumed
            || self
                .ecology
                .autonomous_critters
                .iter()
                .any(|c| c.object_id == object_id)
            || self.ecology.autonomous_critters.len() >= self.ecology.config.max_resource_records
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        let mut c = AutonomousCritterState {
            object_id,
            rng_state: seed,
            speed_per_tick,
            sight_radius,
            heading: 0.0,
            turn_in_ticks: 0,
            last_tick: self.tick,
            last_threat: None,
            last_mode: CritterMode::Wander,
            last_before: o.position,
            last_after: o.position,
            moved_ticks: 0,
            fleeing_ticks: 0,
            blocked_ticks: 0,
        };
        c.validate()?;
        c.heading = random_unit(&mut c.rng_state) * std::f32::consts::TAU;
        self.ecology.autonomous_critters.push(c);
        Ok(())
    }
    pub fn autonomous_critter(&self, id: WorldEntityId) -> Option<&AutonomousCritterState> {
        self.ecology
            .autonomous_critters
            .iter()
            .find(|c| c.object_id == id)
    }
    fn critter_destination(&self, o: &WorldObject, heading: f32, step: f32) -> Option<Vec3f> {
        let requested = add(
            o.position,
            Vec3f::new(heading.cos() * step, 0.0, heading.sin() * step),
        );
        let (end, segments) = if let Some(terrain) = &self.terrain {
            let mut limits = terrain.limits();
            limits.body_radius = o.radius;
            let end = terrain
                .surface()
                .resolve_move_with(o.position, requested, limits)?;
            let segments = terrain.surface().grounded_sweep_segments(o.position, end)?;
            (
                end,
                segments
                    .into_iter()
                    .map(|s| {
                        (
                            Vec3f::new(s.start[0] as f32, s.start[1] as f32, s.start[2] as f32),
                            Vec3f::new(s.end[0] as f32, s.end[1] as f32, s.end[2] as f32),
                        )
                    })
                    .collect::<Vec<_>>(),
            )
        } else {
            (requested, vec![(o.position, requested)])
        };
        for (start, end) in segments {
            if self.objects.values().any(|b| {
                b.id != o.id
                    && !b.consumed
                    && b.kind == WorldObjectKind::Obstacle
                    && motion_sphere_entry(start, end, b.position, b.radius + o.radius).is_some()
            }) {
                return None;
            }
        }
        self.island_prey_destination(o.id, end).then_some(end)
    }
    /// Omnidirectional sight uses the same optical/heightfield occlusion query
    /// as native vision, not the opacity-independent physical reach query.
    fn critter_can_see(&self, observer: &WorldObject, target: &WorldObject) -> bool {
        let eye = add(
            observer.position,
            Vec3f::new(0.0, observer.radius * 0.5, 0.0),
        );
        let target_point = add(target.position, Vec3f::new(0.0, target.radius * 0.5, 0.0));
        let range = distance(eye, target_point);
        if range <= f32::EPSILON {
            return true;
        }
        let direction = scale(subtract(target_point, eye), 1.0 / range);
        self.first_sight_hit(eye, direction, range, observer.id, Some(target.id))
            .is_none_or(|hit| hit >= range - target.radius * 0.25)
    }
    fn visible_unattended_egg(
        &self,
        scavenger: &WorldObject,
        range: f32,
        eaten: &BTreeSet<u64>,
    ) -> Option<&WorldObject> {
        let island = self.island_dressing_state()?;
        if island.eggs.len().saturating_sub(eaten.len()) < island_dressing::SCAVENGE_AT_EGGS
            || !island.wildlife.iter().any(|animal| {
                animal.prey == Some(scavenger.id)
                    && matches!(
                        animal.kind,
                        WildlifeKind::DewBeetle | WildlifeKind::TideCrab
                    )
            })
        {
            return None;
        }
        island
            .eggs
            .keys()
            .filter(|id| !eaten.contains(*id))
            .filter_map(|&id| {
                let egg = self.entity(WorldEntityId(id))?;
                let d = distance(egg.position, scavenger.position);
                if d > range
                    || egg.consumed
                    || egg.carried_by.is_some()
                    || self.player_held_object() == Some(egg.id)
                    || self.egg_is_sheltered(egg.position)
                    || !self.critter_can_see(scavenger, egg)
                {
                    return None;
                }
                let guarded = self.organism_registry.iter().any(|record| {
                    record.lifecycle().is_alive()
                        && self
                            .entity(record.world_entity_id())
                            .is_some_and(|body| distance(body.position, egg.position) <= 2.0)
                });
                (!guarded).then_some((d, egg))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, egg)| egg)
    }

    pub(super) fn advance_autonomous_critters(&mut self) -> Result<(), ScaffoldContractError> {
        // Decisions see one shared pre-movement snapshot; stable vector order is persisted.
        let mut states = self.ecology.autonomous_critters.clone();
        let mut moves = Vec::new();
        let mut eaten_eggs = BTreeSet::new();
        for c in &mut states {
            if c.last_tick == self.tick {
                continue;
            }
            let Some(o) = self.entity(c.object_id) else {
                continue;
            };
            c.last_tick = self.tick;
            c.last_before = o.position;
            c.last_after = o.position;
            c.last_threat = None;
            if o.consumed {
                c.last_mode = CritterMode::Consumed;
                continue;
            }
            if o.carried_by.is_some() || o.activity_hold || self.player_held_object() == Some(o.id)
            {
                c.last_mode = CritterMode::Held;
                continue;
            }
            // Omnidirectional, bounded sight; opaque walls/terrain occlude threats.
            let threat = self
                .objects
                .values()
                .filter(|a| a.kind == WorldObjectKind::Agent && !a.consumed)
                .filter_map(|a| {
                    let d = distance(o.position, a.position);
                    (d <= c.sight_radius && self.critter_can_see(o, a))
                        .then_some((d, a.id, a.position))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.raw().cmp(&b.1.raw())));
            let step = if let Some((d, id, p)) = threat {
                c.last_threat = Some(id);
                c.last_mode = CritterMode::Flee;
                c.fleeing_ticks = c.fleeing_ticks.saturating_add(1);
                if d > 1e-5 {
                    c.heading = (o.position.z - p.z).atan2(o.position.x - p.x);
                }
                c.speed_per_tick
            } else if let Some(egg) = self.visible_unattended_egg(o, c.sight_radius, &eaten_eggs) {
                c.last_mode = CritterMode::Scavenge;
                if distance(egg.position, o.position) <= o.radius + egg.radius {
                    eaten_eggs.insert(egg.id.raw());
                    moves.push((o.id, o.position, Vec3f::ZERO));
                    continue;
                }
                c.heading = (egg.position.z - o.position.z).atan2(egg.position.x - o.position.x);
                c.speed_per_tick
            } else {
                c.last_mode = CritterMode::Wander;
                if c.turn_in_ticks == 0 {
                    c.heading += (random_unit(&mut c.rng_state) - 0.5) * std::f32::consts::PI;
                    c.turn_in_ticks = 16;
                }
                c.turn_in_ticks -= 1;
                c.speed_per_tick * 0.35
            };
            let side = if random_unit(&mut c.rng_state) < 0.5 {
                -1.0
            } else {
                1.0
            };
            let choices = [0.0, side * 0.65, -side * 0.65, side * 1.3, -side * 1.3];
            let movement = choices.iter().find_map(|angle| {
                let heading = c.heading + angle;
                self.critter_destination(o, heading, step)
                    .map(|p| (p, heading))
            });
            if let Some((p, heading)) = movement {
                c.heading = heading;
                c.last_after = p;
                c.moved_ticks = c
                    .moved_ticks
                    .saturating_add(u64::from(distance(p, o.position) > 1e-6));
                moves.push((o.id, p, subtract(p, o.position)));
            } else {
                c.last_mode = CritterMode::Blocked;
                c.blocked_ticks = c.blocked_ticks.saturating_add(1);
                c.heading += side * std::f32::consts::FRAC_PI_2;
                moves.push((o.id, o.position, Vec3f::ZERO));
            }
        }
        for (id, p, velocity) in moves {
            if let Some(o) = self.objects.get_mut(&id.raw()) {
                o.position = p;
                o.grounded_physical.velocity = velocity;
            }
        }
        self.ecology.autonomous_critters = states;
        for id in eaten_eggs {
            self.editor_remove_object(WorldEntityId(id))?;
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (HeadlessWorld, WorldEntityId) {
        let w = HeadlessScenarioBuilder::new(991)
            .food("critter", Vec3f::ZERO, 0.6)
            .build()
            .unwrap();
        let id = w
            .object_snapshots()
            .into_iter()
            .find(|o| o.label == "critter")
            .unwrap()
            .id;
        (w, id)
    }
    #[test]
    fn autonomous_critter_wanders_and_roundtrips_its_own_rng() {
        let (mut w, id) = fixture();
        w.enable_autonomous_critter(id, 12345, 0.04, 4.0).unwrap();
        for _ in 0..12 {
            w.advance_tick();
        }
        assert!(w.autonomous_critter(id).unwrap().moved_ticks > 0);
        let wire = serde_json::to_vec(&w.save_state()).unwrap();
        let save: crate::WorldSaveState = serde_json::from_slice(&wire).unwrap();
        let mut restored = HeadlessWorld::from_save_state(&save).unwrap();
        for _ in 0..40 {
            w.advance_tick();
            restored.advance_tick();
        }
        assert_eq!(w.entity(id), restored.entity(id));
        assert_eq!(w.ecology(), restored.ecology());
    }
    #[test]
    fn autonomous_critter_rejects_dangling_and_future_saved_state() {
        let (mut w, id) = fixture();
        w.enable_autonomous_critter(id, 7, 0.04, 4.0).unwrap();
        let mut state = w.save_state();
        state.ecology.autonomous_critters[0].object_id = WorldEntityId(999999);
        assert!(HeadlessWorld::from_save_state(&state).is_err());
        state = w.save_state();
        state.ecology.autonomous_critters[0].last_tick = Tick::new(1);
        assert!(HeadlessWorld::from_save_state(&state).is_err());
    }
}
