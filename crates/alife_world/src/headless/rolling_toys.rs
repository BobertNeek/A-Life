//! The Hand supplies one bounded shove. A loose ball then travels on world ticks;
//! neither the gesture nor hitting a chime table is a creature action.
use super::*;

const MAX_TRAVEL: f32 = 6.0;
const SETTLE: f32 = 0.045;

impl HeadlessWorld {
    pub fn can_roll_toy(&self, id: WorldEntityId) -> bool {
        self.player_held_object().is_none() && self.loose_rollable(id)
    }
    fn loose_rollable(&self, id: WorldEntityId) -> bool {
        self.entity(id).is_some_and(|o| {
            (o.kind == WorldObjectKind::Ball
                || (o.kind == WorldObjectKind::Food && self.autonomous_critter(id).is_none()))
                && !o.consumed
                && o.carried_by.is_none()
                && !o.activity_hold
                && self.player_held_object() != Some(id)
        })
    }

    /// X/Z offset in ground metres, not an absolute destination and not a command to an animal.
    pub fn roll_player_toy(&mut self, id: WorldEntityId, offset: [f32; 2]) -> Result<(), ScaffoldContractError> {
        let distance = offset[0].hypot(offset[1]);
        if !self.can_roll_toy(id) || !distance.is_finite() || distance < SETTLE {
            return Err(ScaffoldContractError::InvalidActionDecision);
        }
        let scale = (MAX_TRAVEL / distance).min(1.0);
        self.toy_rolls.insert(id.raw(), offset.map(|v| v * scale));
        Ok(())
    }

    /// Care Dock `J` ball nudge: rolls an explicit loose ball and records it as
    /// the player's last gift without attributing Hand flicks or wild-food rolls.
    pub fn nudge_player_ball(&mut self, id: WorldEntityId, offset: [f32; 2]) -> Result<(), ScaffoldContractError> {
        if !self.entity(id).is_some_and(|o| o.kind == WorldObjectKind::Ball) {
            return Err(ScaffoldContractError::InvalidActionDecision);
        }
        self.roll_player_toy(id, offset)?;
        self.record_last_player_gift(id);
        Ok(())
    }

    /// Test a physical landing, not whether the player will get a chime.
    /// Keep the intended direction first, then look to either side at the
    /// same distance. Another creature can still intercept a subsequent roll.
    pub(crate) fn plaything_site(
        &self,
        origin: Vec3f,
        offset: [f32; 2],
        radius: f32,
        moving: Option<WorldEntityId>,
    ) -> Option<Vec3f> {
        let ground = |mut p: Vec3f| {
            if let Some(terrain) = self.terrain() {
                let mut limits = terrain.limits();
                limits.body_radius = radius;
                let surface = terrain.surface();
                if !surface.walkable_with(p.x, p.z, limits) {
                    return None;
                }
                p.y = surface.height(p.x, p.z)?;
            }
            if self.first_motion_blocker_with_radius(p, p, radius).is_some()
                || self.first_motion_blocker_with_radius(origin, p, radius).is_some()
                || !self.offer_clears_fixtures(origin, p, radius)
                || self.objects.values().any(|o| {
                    Some(o.id) != moving
                        && !o.consumed
                        && matches!(
                            o.kind,
                            WorldObjectKind::Agent | WorldObjectKind::ActivityToy | WorldObjectKind::Ball
                        )
                        && distance(o.position, p) <= o.radius + radius
                })
            {
                return None;
            }
            Some(p)
        };
        let [x, z] = offset;
        [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6].into_iter().find_map(|turn| {
            let (s, c) = (turn as f32 * std::f32::consts::FRAC_PI_6).sin_cos();
            ground(add(origin, Vec3f::new(c * x - s * z, 0., s * x + c * z)))
        })
    }

    /// Presentation may witness the latest table struck by a rolling object. This ephemeral
    /// receipt is not an organism reward, not a sound delivered to an ear, and not replayed on load.
    pub fn last_chime_strike(&self) -> Option<(Tick, WorldEntityId)> {
        self.last_chime_strike
    }
    // Rank sphere and masonry contacts on each grounded segment.
    // Both allow motion out of an existing overlap.
    fn roll_step(&self, ball: &WorldObject, offset: [f32; 2]) -> Option<(Vec3f, Option<WorldEntityId>)> {
        let start = ball.position;
        let requested = add(start, Vec3f::new(offset[0], 0., offset[1]));
        let sweep = |a: Vec3f, b: Vec3f| {
            let masonry =
                self.masonry_hit(a, b, ball.radius, |from, to| motion_sphere_entry(from, to, Vec3f::ZERO, 1.));
            self.objects
                .values()
                .filter(|other| {
                    other.id != ball.id
                        && self
                            .island_care(other.id)
                            .is_none_or(|care| care.kind != crate::island_dressing::IslandCareKind::SingingStone)
                        && !other.consumed
                        && matches!(
                            other.kind,
                            WorldObjectKind::Obstacle
                                | WorldObjectKind::ActivityToy
                                | WorldObjectKind::Agent
                                | WorldObjectKind::Ball
                        )
                })
                .filter_map(|other| {
                    motion_sphere_entry(a, b, other.position, ball.radius + other.radius).map(|t| (t, other.id))
                })
                .chain(masonry)
                .min_by(|(at, ai), (bt, bi)| at.total_cmp(bt).then_with(|| ai.raw().cmp(&bi.raw())))
                .map(|(t, id)| (add(a, scale(subtract(b, a), t as f32)), Some(id)))
        };
        if let Some(terrain) = &self.terrain {
            let mut limits = terrain.limits();
            limits.body_radius = ball.radius;
            let surface = terrain.surface();
            let end = surface.resolve_move_with(start, requested, limits)?;
            let point = |p: [f64; 3]| Vec3f::new(p[0] as f32, p[1] as f32, p[2] as f32);
            for segment in surface.grounded_sweep_segments(start, end)? {
                if let Some(hit) = sweep(point(segment.start), point(segment.end)) {
                    return Some(hit);
                }
            }
            Some((end, None))
        } else {
            Some(sweep(start, requested).unwrap_or((requested, None)))
        }
    }
    pub(super) fn advance_toy_rolls(&mut self) {
        if self.toy_rolls.is_empty() {
            return;
        }
        let mut rolls = std::mem::take(&mut self.toy_rolls);
        rolls.retain(|&raw, remaining| {
            let id = WorldEntityId(raw);
            if !self.loose_rollable(id) {
                return false;
            }
            let ball = &self.objects[&raw];
            let start = ball.position;
            let finishing = remaining[0].hypot(remaining[1]) <= SETTLE;
            let step = remaining.map(|v| if finishing { v } else { v * 0.11 });
            let motion = self.roll_step(ball, step);
            if let Some(hit) = motion
                .and_then(|(_, hit)| hit)
                .filter(|&id| self.entity(id).is_some_and(|o| o.kind == WorldObjectKind::ActivityToy))
            {
                self.last_chime_strike = Some((self.tick, hit));
                if let Some(care) = self
                    .island_life
                    .as_mut()
                    .and_then(|life| life.dressing.as_mut())
                    .and_then(|dressing| dressing.care.get_mut(&hit.raw()))
                {
                    care.struck_at = Some(self.tick);
                }
            }
            let ball = self.objects.get_mut(&raw).expect("loose ball was validated");
            let (end, hit) = motion.unwrap_or((start, None));
            ball.position = end;
            let rolling = motion.is_some() && hit.is_none() && !finishing;
            ball.grounded_physical.velocity = if rolling { subtract(end, start) } else { Vec3f::ZERO };
            // A rejected step or contact at the starting point leaves the drop with its plant.
            if ball.kind == WorldObjectKind::Food && (end.x, end.z) != (start.x, start.z) {
                self.claim_village_produce(id, true);
            }
            remaining[0] -= step[0];
            remaining[1] -= step[1];
            rolling
        });
        self.toy_rolls = rolls;
    }
}

impl crate::WorldSaveState {
    pub(crate) fn validate_toy_rolls(&self) -> Result<(), ScaffoldContractError> {
        if self.toy_rolls.is_empty() {
            return Ok(());
        }
        let eligible = self
            .objects
            .iter()
            .filter(|o| {
                self.toy_rolls.contains_key(&o.id.raw())
                    && matches!(o.kind, WorldObjectKind::Ball | WorldObjectKind::Food)
                    && !o.consumed
                    && o.carried_by.is_none()
                    && !o.activity_hold
                    && !self.player_hold.as_ref().is_some_and(|held| held.object_id == o.id)
            })
            .count();
        let speeds_valid =
            self.toy_rolls.values().all(|&[x, z]| (f32::MIN_POSITIVE..=MAX_TRAVEL + 0.00001).contains(&x.hypot(z)));
        if eligible == self.toy_rolls.len() && speeds_valid {
            Ok(())
        } else {
            Err(ScaffoldContractError::InvalidActionDecision)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nursery() -> HeadlessWorld {
        let config = crate::CanonicalNewGameConfig::phase3(250_827, 4).unwrap();
        let foundation = alife_core::FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut world = crate::create_canonical_new_game(&config, &foundation).unwrap().world;
        world.enable_island_v2_for_new_game().unwrap();
        world
    }

    #[test]
    fn offered_playthings_land_clear_of_the_nursery_masonry() {
        let base = nursery();
        for slot in 1..=4 {
            let mut w = base.clone();
            let id = alife_core::OrganismId(slot);
            let actor = w.entity(w.organism_registry().get(id).unwrap().world_entity_id()).unwrap().position;
            let ball = w.offer_player_play(id).unwrap();
            let table = w.entity_id("player-activity-toy").unwrap();
            let start = w.entity(ball).unwrap().position;
            let at = w.entity(table).unwrap().position;
            assert!(((start.x - actor.x).hypot(start.z - actor.z) - 1.5).abs() < 0.001);
            for target in [ball, table] {
                let o = w.entity(target).unwrap();
                assert!(w.first_motion_blocker_with_radius(o.position, o.position, o.radius).is_none());
                assert!(w.offer_clears_fixtures(o.position, o.position, o.radius));
                for (_, agent) in w.organism_entity_ids() {
                    let other = w.entity(agent).unwrap();
                    assert!(distance(other.position, o.position) > other.radius + o.radius);
                }
            }
            // The first founder's old offer point was inside the Kiln. The
            // fourth was inside a post base. Keep a clear offer unchanged.
            if slot == 2 {
                assert_eq!(start.x, actor.x + 1.5);
                assert_eq!(start.z, actor.z);
            }
            w.roll_player_toy(ball, [at.x - start.x, at.z - start.z]).unwrap();
            w.try_advance_tick().unwrap();
            assert_ne!(w.entity(ball).unwrap().position, start);
            w.offer_player_play(id).unwrap();
            assert_eq!(w.entity(table).unwrap().position, at);
        }
    }

    #[test]
    fn no_space_for_toys_keeps_the_previous_gift_and_all_slots_intact() {
        let mut w = nursery();
        let id = alife_core::OrganismId(1);
        let at = w.entity(w.organism_registry().get(id).unwrap().world_entity_id()).unwrap().position;
        let pear = w.spawn_player_food(at, crate::FoodVariety::LanternPear).unwrap();
        let max = w.ecology.config.max_world_objects;
        w.ecology.config.max_world_objects = w.object_count() + 1;
        assert!(!w.can_offer_player_play(Some(id)));
        assert!(w.offer_player_play(id).is_err());
        w.ecology.config.max_world_objects = max;
        // A ring of other toys leaves no landing point around the recipient.
        for i in 0..12 {
            let (s, c) = (i as f32 * std::f32::consts::FRAC_PI_6).sin_cos();
            w.spawn_toy(&format!("claimed-{i}"), add(at, Vec3f::new(c * 1.5, 0., s * 1.5)), false).unwrap();
        }
        let before = w.canonical_signature_digest().unwrap();
        assert!(w.can_offer_player_play(Some(id)));
        assert!(w.offer_player_play(id).is_err());
        assert_eq!(w.canonical_signature_digest().unwrap(), before);
        assert_eq!(w.last_player_gift(), Some(pear));
        assert!(w.entity_id("player-activity-toy").is_none());
    }

    #[test]
    fn player_rolls_stop_at_first_masonry_contact_and_can_escape_old_overlap() {
        let mut w = HeadlessWorld::new(26);
        w.enable_island_v2_for_new_game().unwrap();
        let ball = w.spawn_toy("rolling-ball", Vec3f::new(95.86, 0., 184.64), true).unwrap();
        let pear = w.spawn_player_food(Vec3f::new(92.86, 0., 182.99), crate::FoodVariety::LanternPear).unwrap();

        // The first 0.66 m step reaches the Kiln door and the hearth's left jamb.
        w.roll_player_toy(ball, [6., 0.]).unwrap();
        w.roll_player_toy(pear, [6., 0.]).unwrap();
        w.try_advance_tick().unwrap();
        for (id, contact_x) in [(ball, 96.044), (pear, 93.052)] {
            let object = w.entity(id).unwrap();
            assert!((object.position.x - contact_x).abs() < 0.001);
            assert_eq!(object.grounded_physical.velocity, Vec3f::ZERO);
            assert!(!w.toy_rolls.contains_key(&id.raw()));
        }

        // Both endpoints clear the Kiln, but the chord clips its southern edge.
        w.editor_move_object(ball, Vec3f::new(96.74, 0., 185.49)).unwrap();
        w.roll_player_toy(ball, [6., 0.]).unwrap();
        w.try_advance_tick().unwrap();
        assert!((w.entity(ball).unwrap().position.x - 96.867).abs() < 0.001);
        assert!(!w.toy_rolls.contains_key(&ball.raw()));
        assert_eq!(w.last_chime_strike(), None);

        // A ball already in the door can roll back out into the aisle.
        w.editor_move_object(ball, Vec3f::new(96.621, 0., 184.64)).unwrap();
        w.roll_player_toy(ball, [-6., 0.]).unwrap();
        w.editor_move_object(pear, Vec3f::new(93.05, 0., 184.17)).unwrap();
        w.roll_player_toy(pear, [6., 0.]).unwrap();
        w.try_advance_tick().unwrap();
        assert!((w.entity(ball).unwrap().position.x - 95.961).abs() < 0.001);
        assert!((w.entity(pear).unwrap().position.x - 93.71).abs() < 0.001);
        assert!(w.toy_rolls.contains_key(&ball.raw()));
        assert!(w.toy_rolls.contains_key(&pear.raw()));
    }
}
