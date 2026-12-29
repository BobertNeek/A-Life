//! Player carrying is a world-owned physical constraint, never a neural action.
use super::*;
use serde::{Deserialize, Serialize};

// Isolated source review only; no runtime setting or additional tool.
const CHIME_PLACEMENT_REVIEW: bool = crate::orchard::ORCHARD_COURT_REVIEW;
const ORIGINAL_CHIME: &str = "player-activity-toy";
const CHIME_RADIUS: f32 = 0.50;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlayerHold {
    pub object_id: WorldEntityId,
    pub last_ground: Vec3f,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ReleaseTo {
    Ground,
    Satchel,
}

fn is_original_player_chime(object: &WorldObject, registered_id: Option<WorldEntityId>) -> bool {
    object.kind == WorldObjectKind::ActivityToy
        && object.label == ORIGINAL_CHIME
        && registered_id == Some(object.id)
        && object.radius == CHIME_RADIUS
        && object.organism_id.is_none()
        && !object.consumed
        && object.carried_by.is_none()
        && !object.activity_hold
}

/// Read the same exact identity before the live label index is reconstructed.
/// Only the opted-in named capability can enter the later terrain validator.
pub(super) fn saved_original_player_chime(
    object: &crate::persistence::WorldObjectSaveState,
    objects: &[crate::persistence::WorldObjectSaveState],
) -> bool {
    if !CHIME_PLACEMENT_REVIEW || object.kind != WorldObjectKind::ActivityToy || object.label != ORIGINAL_CHIME {
        return false;
    }
    let mut named = objects.iter().filter(|o| o.label == ORIGINAL_CHIME);
    let registered_id = named.next().map(|o| o.id);
    named.next().is_none() && is_original_player_chime(&WorldObject::from(object.clone()), registered_id)
}

impl HeadlessWorld {
    pub fn player_held_object(&self) -> Option<WorldEntityId> {
        self.player_hold.as_ref().map(|hold| hold.object_id)
    }
    pub(super) fn original_player_chime(&self, object: &WorldObject) -> bool {
        is_original_player_chime(object, self.entity_id(ORIGINAL_CHIME))
    }

    /// Only the one deliberately movable chime refuses alternate App slide
    /// spots. Other ordinary held objects keep their existing cursor slide.
    pub fn player_holds_original_chime(&self) -> bool {
        CHIME_PLACEMENT_REVIEW
            && self
                .player_held_object()
                .and_then(|id| self.entity(id))
                .is_some_and(|object| self.original_player_chime(object))
    }
    fn chime_terrain_foot(&self, at: Vec3f) -> Option<Vec3f> {
        let t = self.terrain()?;
        let surface = t.surface();
        let h = surface.height(at.x, at.z)?;
        let mut limits = t.limits();
        limits.body_radius = CHIME_RADIUS;
        limits.max_wading_depth = 0.;
        if !surface.walkable_with(at.x, at.z, limits) {
            return None;
        }
        let r = CHIME_RADIUS;
        let d = r * std::f32::consts::FRAC_1_SQRT_2;
        for (dx, dz) in [(0., 0.), (r, 0.), (-r, 0.), (0., r), (0., -r), (d, d), (d, -d), (-d, d), (-d, -d)] {
            let y = surface.height(at.x + dx, at.z + dz)?;
            if (y - h).abs() > 0.18 || surface.water_level.is_some_and(|level| y <= level + 0.035) {
                return None;
            }
        }
        Some(Vec3f::new(at.x, h, at.z))
    }
    fn chime_clear_foot(&self, id: WorldEntityId, at: Vec3f) -> Option<Vec3f> {
        let ground = self.chime_terrain_foot(at)?;
        // Give already planted ground the native orchard's .42m spacing,
        // in addition to the actual table radius. Never replace any plant.
        let overlaps_bed = self.ecology.orchard_beds.iter().any(|bed| {
            (bed.tile.x as f32 + 0.5 - ground.x).hypot(bed.tile.z as f32 + 0.5 - ground.z) < CHIME_RADIUS + 0.42
        });
        let occupied = self.objects.values().any(|o| {
            o.id != id
                && !o.consumed
                && o.carried_by.is_none()
                && (o.position.x - ground.x).hypot(o.position.z - ground.z) < CHIME_RADIUS + o.radius
        });
        (!overlaps_bed && !occupied).then_some(ground)
    }
    fn chime_clear_transfer(&self, id: WorldEntityId, from: Vec3f, ground: Vec3f) -> bool {
        let Some(t) = self.terrain() else {
            return false;
        };
        let mut limits = t.limits();
        limits.body_radius = CHIME_RADIUS;
        limits.max_wading_depth = 0.;
        let surface = t.surface();
        let Some(end) = surface.resolve_move_with(from, ground, limits) else {
            return false;
        };
        let v = |p: [f64; 3]| Vec3f::new(p[0] as f32, p[1] as f32, p[2] as f32);
        surface.grounded_sweep_segments(from, end).is_some_and(|pieces| {
            pieces.into_iter().all(|p| {
                self.objects.values().all(|o| {
                    o.id == id
                        || o.consumed
                        || o.carried_by.is_some()
                        || motion_sphere_entry(v(p.start), v(p.end), o.position, CHIME_RADIUS + o.radius).is_none()
                })
            })
        })
    }
    fn can_lift_original_chime(&self, o: &WorldObject) -> bool {
        CHIME_PLACEMENT_REVIEW
            && self.original_player_chime(o)
            && self.chime_clear_foot(o.id, o.position).is_some_and(|p| (p.y - o.position.y).abs() <= 0.012)
    }

    /// Whether this object is available for the player's pending pickup gesture.
    /// Beginning the hold still validates the terrain support before moving it.
    pub fn can_begin_player_hold(&self, id: WorldEntityId) -> bool {
        self.player_hold_target(id).is_ok()
    }
    fn player_hold_target(&self, id: WorldEntityId) -> Result<&WorldObject, ScaffoldContractError> {
        if self.player_hold.is_some() || self.led_creature().is_some() {
            return Err(ScaffoldContractError::InvalidActionDecision);
        }
        let object = self.entity(id).ok_or(ScaffoldContractError::InvalidId)?;
        if self.island_care(id).is_some_and(|care| !care.kind.portable())
            || object.consumed
            || object.carried_by.is_some()
            || !(matches!(
                object.kind,
                WorldObjectKind::Agent | WorldObjectKind::Food | WorldObjectKind::Ball | WorldObjectKind::Token
            ) || self.can_lift_original_chime(object))
            || object
                .organism_id
                .is_some_and(|organism| self.organism_registry.get(organism).is_some_and(|r| !r.lifecycle().is_alive()))
        {
            return Err(ScaffoldContractError::InvalidActionDecision);
        }
        Ok(object)
    }
    pub fn begin_player_hold(&mut self, id: WorldEntityId) -> Result<Vec3f, ScaffoldContractError> {
        let ground = self.player_hold_target(id)?.position;
        self.player_hold = Some(PlayerHold { object_id: id, last_ground: ground });
        match self.move_player_hold_to(ground, true) {
            Ok(position) => {
                self.toy_rolls.remove(&id.raw());
                if self.player_holds_original_chime() && self.last_chime_strike.is_some_and(|(_, struck)| struck == id)
                {
                    // The real old strike belongs to its old support.
                    self.last_chime_strike = None;
                }
                Ok(position)
            }
            Err(error) => {
                self.player_hold = None;
                Err(error)
            }
        }
    }
    pub fn move_player_hold(&mut self, ground: Vec3f) -> Result<Vec3f, ScaffoldContractError> {
        self.move_player_hold_to(ground, false)
    }
    fn is_leaf_boat_token(&self, id: WorldEntityId) -> bool {
        self.island_care(id).is_some_and(|care| care.kind == crate::island_dressing::IslandCareKind::LeafBoat)
            && self.entity(id).is_some_and(|o| o.kind == WorldObjectKind::Token)
    }
    fn held_boat_water_height(&self, id: WorldEntityId, at: Vec3f) -> Option<f32> {
        if !self.is_leaf_boat_token(id) {
            return None;
        }
        self.island_water_at(at.x, at.z)?;
        Self::leaf_boat_height(self.terrain()?, at.x, at.z)
    }
    fn can_lift_stranded(&self, id: WorldEntityId, at: Vec3f) -> bool {
        if self.island_care(id).is_some_and(|care| care.kind == crate::island_dressing::IslandCareKind::Egg) {
            return true;
        }
        // A receding pond can leave the boat on a bank too steep to walk.
        // Ignore only slope for the lift and its saved pose, never a new aim.
        self.is_leaf_boat_token(id)
            && self.terrain().is_some_and(|terrain| {
                let mut limits = terrain.limits();
                limits.max_slope = f32::MAX;
                terrain.surface().walkable_with(at.x, at.z, limits)
            })
    }
    fn canonical_player_hold_ground_for(
        &self,
        id: WorldEntityId,
        mut ground: Vec3f,
    ) -> Result<Vec3f, ScaffoldContractError> {
        if let Some(terrain) = &self.terrain {
            // Portable floating leaf boats may be picked up from or placed onto
            // island water as well as walkable land.
            if let Some(y) = self.held_boat_water_height(id, ground) {
                ground.y = y;
                return Ok(ground);
            }
            // A release location must support the object. Moving through the air
            // may cross rocks/rivers, but dropping into them is not silently allowed.
            if !terrain.walkable(ground.x, ground.z) {
                return Err(ScaffoldContractError::InvalidId);
            }
            ground.y = terrain.surface().height(ground.x, ground.z).ok_or(ScaffoldContractError::InvalidId)?;
        } else {
            ground.z = 0.0;
        }
        Ok(ground)
    }
    fn canonical_player_hold_ground(&self, ground: Vec3f) -> Result<Vec3f, ScaffoldContractError> {
        if let Some(hold) = &self.player_hold {
            return self.canonical_player_hold_ground_for(hold.object_id, ground);
        }
        let mut ground = ground;
        if let Some(terrain) = &self.terrain {
            if !terrain.walkable(ground.x, ground.z) {
                return Err(ScaffoldContractError::InvalidId);
            }
            ground.y = terrain.surface().height(ground.x, ground.z).ok_or(ScaffoldContractError::InvalidId)?;
        } else {
            ground.z = 0.0;
        }
        Ok(ground)
    }

    /// Survey the existing Chime gesture without taking it. An unheld Chime
    /// must be genuinely liftable and the route from its native origin must fit.
    /// For a held Chime, only the exact aim already accepted by the World Hand
    /// can witness release. This never provisionally accepts a different ray.
    pub(super) fn surveyed_original_chime_ground(&self, id: WorldEntityId, aim: Vec3f) -> Option<Vec3f> {
        if !CHIME_PLACEMENT_REVIEW || !self.original_player_chime(self.entity(id)?) {
            return None;
        }
        aim.validate().ok()?;
        let ground = self.canonical_player_hold_ground(aim).ok()?;
        match &self.player_hold {
            Some(hold) if hold.object_id == id && hold.last_ground == ground => {
                // Recheck the same late footprint as a real release.
                self.revalidate_original_chime_seat(id, ground, ground, false).ok()?;
            }
            None => {
                let object = self.player_hold_target(id).ok()?;
                let origin = self.canonical_player_hold_ground(object.position).ok()?;
                // An initial lift has its own exact endpoint check; make no
                // preview from a pose at which native pickup would fail.
                self.revalidate_original_chime_seat(id, origin, origin, false).ok()?;
                self.revalidate_original_chime_seat(id, origin, ground, true).ok()?;
            }
            _ => return None,
        }
        Some(ground)
    }
    fn revalidate_original_chime_seat(
        &self,
        id: WorldEntityId,
        from: Vec3f,
        ground: Vec3f,
        check_transfer: bool,
    ) -> Result<(), ScaffoldContractError> {
        if self.chime_clear_foot(id, ground) != Some(ground) {
            return Err(ScaffoldContractError::InvalidActionDecision);
        }
        if check_transfer && from != ground && !self.chime_clear_transfer(id, from, ground) {
            return Err(ScaffoldContractError::InvalidId);
        }
        Ok(())
    }
    fn move_player_hold_to(&mut self, ground: Vec3f, initial_pickup: bool) -> Result<Vec3f, ScaffoldContractError> {
        ground.validate()?;
        let hold = self.player_hold.as_ref().ok_or(ScaffoldContractError::InvalidActionDecision)?;
        let id = hold.object_id;
        let chime = self.player_holds_original_chime();
        let ground = match self.canonical_player_hold_ground(ground) {
            Ok(ground) => ground,
            Err(_) if initial_pickup && !chime && self.can_lift_stranded(id, ground) => {
                if let Some(terrain) = &self.terrain {
                    let y = terrain.surface().height(ground.x, ground.z).ok_or(ScaffoldContractError::InvalidId)?;
                    Vec3f::new(ground.x, y, ground.z)
                } else {
                    Vec3f::new(ground.x, ground.y, 0.0)
                }
            }
            Err(error) => return Err(error),
        };
        if chime {
            self.revalidate_original_chime_seat(id, hold.last_ground, ground, !initial_pickup)?;
        }
        // A stationary aim can become occupied while construction progresses.
        // Keep initial pickup available for recovery from an old overlap.
        if !chime && !initial_pickup && ground == hold.last_ground {
            self.check_resident_landing(id, ground)?;
        }
        if !chime && !initial_pickup && ground != hold.last_ground {
            let object = self.entity(id).ok_or(ScaffoldContractError::InvalidId)?;
            let blocked = if object.kind == WorldObjectKind::Agent {
                // Air carrying is endpoint-only. An old save/editor overlap may
                // be rescued without deepening it or creating another overlap.
                // Do not use the escape-aware motion query for static placement.
                let body_radius = self.locomotion_body_radius();
                let masonry = self.masonry_hit(hold.last_ground, ground, body_radius, |from, to| {
                    let next = sphere_distance_squared(to, Vec3f::ZERO);
                    (next <= 1.0 && next < sphere_distance_squared(from, Vec3f::ZERO)).then_some(1.)
                });
                if masonry.is_some() {
                    return Err(ScaffoldContractError::InvalidId);
                }
                self.objects.values().any(|obstacle| {
                    if obstacle.kind != WorldObjectKind::Obstacle || obstacle.consumed {
                        return false;
                    }
                    let radius_squared = f64::from(obstacle.radius + body_radius).powi(2);
                    let previous = sphere_distance_squared(hold.last_ground, obstacle.position);
                    let next = sphere_distance_squared(ground, obstacle.position);
                    next <= radius_squared && (previous > radius_squared || next < previous)
                })
            } else {
                self.objects.values().any(|obstacle| obstacle.blocks_position(ground))
            };
            if blocked {
                return Err(ScaffoldContractError::InvalidId);
            }
            if let Some(owner) = object.organism_id {
                let previous_grip = self.carry_grip(hold.last_ground, object.body_yaw);
                let next_grip = self.carry_grip(ground, object.body_yaw);
                // Match the static reach and carried clearance used by
                // carried_pose_reachable without sweeping from the old grip,
                // which belongs to the air carry.
                let blocked_carry = self.objects.values().any(|item| {
                    item.carried_by == Some(owner)
                        && !item.consumed
                        && (!self.physical_contact_reachable(ground, next_grip)
                            || !self.carried_static_pose_clear(previous_grip, next_grip, item.radius))
                });
                if blocked_carry {
                    return Err(ScaffoldContractError::InvalidId);
                }
            }
        }
        let mut raised = ground;
        if self.terrain.is_some() {
            raised.y += 1.3;
        } else {
            raised.z += 1.3;
        }
        self.set_player_object_position(id, raised)?;
        self.player_hold.as_mut().unwrap().last_ground = ground;
        Ok(raised)
    }
    // The hand can stay over a forming Kiln or hearth until it becomes solid.
    // Check the actual landing again even when release has no final aim sample.
    fn check_resident_landing(&self, id: WorldEntityId, ground: Vec3f) -> Result<(), ScaffoldContractError> {
        if self.entity(id).is_some_and(|o| o.kind == WorldObjectKind::Agent)
            && self
                .masonry_hit(ground, ground, self.locomotion_body_radius(), |_, at| {
                    (sphere_distance_squared(at, Vec3f::ZERO) < 1.).then_some(0.)
                })
                .is_some()
        {
            return Err(ScaffoldContractError::InvalidActionDecision);
        }
        Ok(())
    }
    pub fn release_player_hold(&mut self) -> Result<Option<WorldEntityId>, ScaffoldContractError> {
        self.release_player_hold_to(ReleaseTo::Ground)
    }
    pub(super) fn release_player_hold_to(
        &mut self,
        destination: ReleaseTo,
    ) -> Result<Option<WorldEntityId>, ScaffoldContractError> {
        let Some(hold) = self.player_hold.clone() else {
            return Ok(None);
        };
        if self.player_holds_original_chime() {
            // A living body may enter after the last approved position.
            // Preserve the same hold: no set-down into it or onto new ground.
            self.revalidate_original_chime_seat(hold.object_id, hold.last_ground, hold.last_ground, false)?;
        }
        if self.entity(hold.object_id).is_some() {
            // Death grounds the body for its memorial before archival. New masonry
            // can veto a living resident's landing, but must never abort that tick.
            if self.organism_registry.get_by_world_entity_id(hold.object_id).is_none_or(|r| r.lifecycle().is_alive()) {
                self.check_resident_landing(hold.object_id, hold.last_ground)?;
            }
            self.set_player_object_position(hold.object_id, hold.last_ground)?;
            self.finish_village_pickup(hold.object_id, destination);
        }
        self.player_hold = None;
        Ok(Some(hold.object_id))
    }
    pub(super) fn validate_player_hold(&self) -> Result<(), ScaffoldContractError> {
        let Some(hold) = &self.player_hold else {
            return Ok(());
        };
        let object = self.entity(hold.object_id).ok_or(ScaffoldContractError::InvalidId)?;
        let ground = hold.last_ground;
        if CHIME_PLACEMENT_REVIEW
            && object.kind == WorldObjectKind::ActivityToy
            && (!self.original_player_chime(object) || self.chime_terrain_foot(ground) != Some(ground))
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        // An independent occupant can refuse set-down after reopen, but
        // does not invalidate the recorded, geometrically supported hold.
        let mut expected = ground;
        if let Some(terrain) = &self.terrain {
            if let Some(y) = self.held_boat_water_height(hold.object_id, ground) {
                // Earlier Island saves used sea level even on high rivers.
                // Preserve that exact ground for the raised-pose check below.
                let legacy = ground.y == 0. && terrain.surface().water_level == Some(0.);
                if ground.y != y && !legacy {
                    return Err(ScaffoldContractError::InvalidId);
                }
            } else if (!terrain.walkable(ground.x, ground.z) && !self.can_lift_stranded(hold.object_id, ground))
                || terrain.surface().height(ground.x, ground.z).is_none_or(|h| (h - ground.y).abs() > 0.001)
            {
                return Err(ScaffoldContractError::InvalidId);
            }
            expected.y += 1.3;
        } else {
            if ground.z != 0.0 {
                return Err(ScaffoldContractError::InvalidId);
            }
            expected.z += 1.3;
        }
        let error = subtract(expected, object.position);
        if error.x * error.x + error.y * error.y + error.z * error.z > 0.000001 {
            return Err(ScaffoldContractError::InvalidId);
        }
        Ok(())
    }
    fn set_player_object_position(&mut self, id: WorldEntityId, position: Vec3f) -> Result<(), ScaffoldContractError> {
        let object = self.objects.get_mut(&id.raw()).ok_or(ScaffoldContractError::InvalidId)?;
        let displacement = subtract(position, object.position);
        if displacement.x * displacement.x + displacement.y * displacement.y + displacement.z * displacement.z
            < 0.000001
        {
            return Ok(());
        }
        let organism = object.organism_id;
        object.position = position;
        object.grounded_physical.velocity = Vec3f::ZERO;
        if let Some(organism) = organism {
            self.sync_carried_pose(organism)?;
            // Shelter describes the occupied floor, including while paused.
            // A subsequent Shaper edit must not be the first thing to notice
            // that the hand lifted a resident out from under a roof.
            let shelter = self.village_shelter(position);
            if let Some(body) = self.island_life.as_mut().and_then(|life| life.bodies.get_mut(&organism.raw())) {
                body.last_position = position;
                body.shelter = shelter;
            }
        }
        self.rebuild_ecology_metrics();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{create_canonical_new_game, island_dressing::IslandCareKind, CanonicalNewGameConfig};

    fn river_boat() -> (HeadlessWorld, WorldEntityId, Vec3f) {
        let config = CanonicalNewGameConfig::phase3(20261209, 4).unwrap();
        let foundation = alife_core::FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut world = create_canonical_new_game(&config, &foundation).unwrap().world;
        world.enable_island_v2_for_new_game().unwrap();
        let boat = world.entity_id("v2-0033").unwrap();
        assert_eq!(world.island_care(boat).unwrap().kind, IslandCareKind::LeafBoat);
        let at = world.entity(boat).unwrap().position;
        let stage = crate::island_climate::fresh_stage(world.terrain().unwrap(), at.x, at.z).unwrap();
        assert!(stage > 12.);
        (world, boat, Vec3f::new(at.x, stage, at.z))
    }

    fn reload(world: &HeadlessWorld) -> HeadlessWorld {
        let bytes = serde_json::to_vec(&world.save_state()).unwrap();
        HeadlessWorld::from_portable_world(&serde_json::from_slice(&bytes).unwrap()).unwrap()
    }

    #[test]
    fn leaf_boat_hand_follows_river_through_pickup_drag_reload_and_release() {
        let (mut world, boat, start) = river_boat();
        let tick = world.tick;
        let lift = Vec3f::new(start.x, start.y + 1.3, start.z);
        assert_eq!(world.begin_player_hold(boat).unwrap(), lift);
        assert_eq!(world.entity(boat).unwrap().position, lift);
        assert_eq!(world.player_hold.as_ref().unwrap().last_ground, start);
        let mut world = reload(&world);
        assert_eq!(world.entity(boat).unwrap().position, lift);

        // The downstream bank knot is exactly 12 m. Ignore the cursor's Y.
        let end = Vec3f::new(start.x, 12., 106.);
        assert_eq!(crate::island_climate::fresh_stage(world.terrain().unwrap(), end.x, end.z), Some(end.y));
        let raised = Vec3f::new(end.x, end.y + 1.3, end.z);
        assert_eq!(world.move_player_hold(Vec3f::new(end.x, -7., end.z)).unwrap(), raised);
        let mut world = reload(&world);
        assert_eq!(world.player_held_object(), Some(boat));
        assert_eq!(world.player_hold.as_ref().unwrap().last_ground, end);
        assert_eq!(world.entity(boat).unwrap().position, raised);
        assert_eq!(world.release_player_hold().unwrap(), Some(boat));
        assert_eq!(world.player_held_object(), None);
        assert_eq!(world.entity(boat).unwrap().position, end);
        assert_eq!(world.tick, tick);
    }

    #[test]
    fn leaf_boat_hand_lifts_from_steep_dry_ground_after_sculpt_and_undo() {
        use crate::{shaping::Brush, Shape};

        let (mut world, boat, start) = river_boat();
        let tick = world.tick;
        // Pull to the nearest river grid vertex so a narrow stroke has a steep edge.
        let [x, z] = crate::shaping::point(crate::shaping::at(start.x, start.z));
        let paint =
            |tool| Shape::Paint { tool, center: [x, z], radius: 0.75, strength: 1.2, softness: 0.65, target: 0. };
        world.begin_player_hold(boat).unwrap();
        world.move_player_hold(Vec3f::new(x, 0., z)).unwrap();
        world.release_player_hold().unwrap();
        let river = world.entity(boat).unwrap().position;

        let original = world.shape_island(paint(Brush::Lower)).unwrap();
        let level = world.terrain().unwrap().surface().water_height_at(x, z).unwrap();
        assert!(level < river.y);
        assert_eq!(world.entity(boat).unwrap().position, Vec3f::new(x, level, z));
        let wet = world.shape_island(paint(Brush::Drain)).unwrap();
        let terrain = world.terrain().unwrap();
        let bed = terrain.surface().height(x, z).unwrap();
        assert!(bed < level && !terrain.walkable(x, z));
        assert_eq!(world.island_water_at(x, z), None);
        assert_eq!(world.entity(boat).unwrap().position, Vec3f::new(x, bed, z));

        let grip = Vec3f::new(x, bed + 1.3, z);
        assert_eq!(world.begin_player_hold(boat).unwrap(), grip);
        let mut unsupported = world.save_state();
        unsupported.player_hold.as_mut().unwrap().last_ground.y += 0.25;
        unsupported.objects.iter_mut().find(|o| o.id == boat).unwrap().position.y += 0.25;
        assert!(HeadlessWorld::from_portable_world(&unsupported).is_err());
        let mut world = reload(&world);
        assert_eq!(world.player_held_object(), Some(boat));
        // Lifting here must not authorize a new aim farther up the dry slope.
        assert!(world.move_player_hold(Vec3f::new(x, 0., z + 0.1)).is_err());
        assert_eq!(world.entity(boat).unwrap().position, grip);
        assert_eq!(world.release_player_hold().unwrap(), Some(boat));
        assert_eq!(world.entity(boat).unwrap().position, Vec3f::new(x, bed, z));

        world.restore_village(wet).unwrap();
        assert_eq!(world.entity(boat).unwrap().position, Vec3f::new(x, level, z));
        world.restore_village(original).unwrap();
        assert_eq!(world.entity(boat).unwrap().position, river);
        let before_raise = world.shape_island(paint(Brush::Raise)).unwrap();
        let crest = world.terrain().unwrap().surface().height(x, z).unwrap();
        assert!(crest > river.y && !world.terrain().unwrap().walkable(x, z));
        assert_eq!(world.entity(boat).unwrap().position, Vec3f::new(x, crest, z));
        assert_eq!(world.begin_player_hold(boat).unwrap(), Vec3f::new(x, crest + 1.3, z));
        world.release_player_hold().unwrap();
        world.restore_village(before_raise).unwrap();
        assert_eq!(world.entity(boat).unwrap().position, river);
        assert_eq!(world.begin_player_hold(boat).unwrap(), Vec3f::new(x, river.y + 1.3, z));
        assert_eq!(world.entity(boat).unwrap().grounded_physical.velocity, Vec3f::ZERO);
        assert_eq!(world.tick, tick);
    }

    #[test]
    fn leaf_boat_hand_preserves_legacy_sea_level_until_move_or_release() {
        let (mut world, boat, start) = river_boat();
        world.begin_player_hold(boat).unwrap();
        // Exact earlier wire pair, including the actual raised token.
        world.player_hold.as_mut().unwrap().last_ground.y = 0.;
        world.objects.get_mut(&boat.raw()).unwrap().position.y = 1.3;
        let mut restored = reload(&world);
        assert_eq!(restored.player_hold, world.player_hold);
        assert_eq!(restored.entity(boat).unwrap().position, Vec3f::new(start.x, 1.3, start.z));
        assert_eq!(restored.release_player_hold().unwrap(), Some(boat));
        assert_eq!(restored.entity(boat).unwrap().position, start);

        let mut restored = reload(&world);
        assert_eq!(restored.move_player_hold(start).unwrap(), Vec3f::new(start.x, start.y + 1.3, start.z));
        assert_eq!(restored.player_hold.as_ref().unwrap().last_ground, start);
    }

    #[test]
    fn leaf_boat_hand_reloads_over_edited_water_before_the_next_tick() {
        let (mut world, boat, start) = river_boat();
        world
            .shape_island(crate::headless::Shape::Paint {
                tool: crate::shaping::Brush::Water,
                center: [start.x, start.z],
                radius: 2.,
                strength: 1.,
                softness: 0.5,
                target: 0.,
            })
            .unwrap();
        let level = world.terrain().unwrap().surface().water_height_at(start.x, start.z).unwrap();
        assert!(level > start.y);
        let raised = Vec3f::new(start.x, level + 1.3, start.z);
        assert_eq!(world.begin_player_hold(boat).unwrap(), raised);
        let mut restored = reload(&world);
        assert_eq!(restored.entity(boat).unwrap().position, raised);
        assert_eq!(restored.release_player_hold().unwrap(), Some(boat));
        assert_eq!(restored.entity(boat).unwrap().position, Vec3f::new(start.x, level, start.z));
    }

    #[test]
    fn leaf_boat_hand_rejects_false_support_displaced_token_and_non_boat() {
        let (mut world, boat, start) = river_boat();
        let bed = world.terrain().unwrap().surface().height(start.x, start.z).unwrap();
        let nest = world
            .objects
            .values()
            .find(|o| world.island_care(o.id).is_some_and(|c| c.kind == IslandCareKind::Nest))
            .unwrap()
            .id;
        world.begin_player_hold(boat).unwrap();
        let original = world.save_state();
        let accepts = |id, y, position| {
            let mut saved = original.clone();
            saved.player_hold = Some(PlayerHold { object_id: id, last_ground: Vec3f::new(start.x, y, start.z) });
            saved.objects.iter_mut().find(|o| o.id == id).unwrap().position = position;
            HeadlessWorld::from_portable_world(&saved).is_ok()
        };
        for y in [bed, start.y - 0.25, 0.25] {
            assert!(!accepts(boat, y, Vec3f::new(start.x, y + 1.3, start.z)));
        }
        for y in [start.y, 0.] {
            let position = Vec3f::new(start.x, y + 1.3, start.z);
            assert!(accepts(boat, y, position));
            assert!(!accepts(boat, y, Vec3f::new(start.x + 0.05, position.y, start.z)));
            assert!(!accepts(boat, y, Vec3f::new(start.x, position.y + 0.05, start.z)));
            assert!(!accepts(nest, y, position));
        }
    }
}
