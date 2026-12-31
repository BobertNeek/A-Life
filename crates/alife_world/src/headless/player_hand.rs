//! Player carrying is a world-owned physical constraint, never a neural action.
use super::*;
use alife_core::ContractError::{InvalidActionDecision, InvalidId};
use alife_core::ContractResult;
use serde::{Deserialize, Serialize};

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

fn is_original_player_chime(o: &WorldObject, registered_id: Option<WorldEntityId>) -> bool {
    o.kind == WorldObjectKind::ActivityToy
        && o.label == ORIGINAL_CHIME
        && registered_id == Some(o.id)
        && o.radius == CHIME_RADIUS
        && o.organism_id.is_none()
        && !o.consumed
        && o.carried_by.is_none()
        && !o.activity_hold
}

pub(super) fn saved_original_player_chime(object: &WorldObject, objects: &[WorldObject]) -> bool {
    if !CHIME_PLACEMENT_REVIEW || object.kind != WorldObjectKind::ActivityToy || object.label != ORIGINAL_CHIME {
        return false;
    }
    let mut named = objects.iter().filter(|o| o.label == ORIGINAL_CHIME);
    let registered_id = named.next().map(|o| o.id);
    named.next().is_none() && is_original_player_chime(object, registered_id)
}

impl HeadlessWorld {
    pub fn player_held_object(&self) -> Option<WorldEntityId> {
        self.player_hold.as_ref().map(|h| h.object_id)
    }
    pub(super) fn original_player_chime(&self, object: &WorldObject) -> bool {
        is_original_player_chime(object, self.entity_id(ORIGINAL_CHIME))
    }
    pub fn player_holds_original_chime(&self) -> bool {
        CHIME_PLACEMENT_REVIEW
            && self.player_held_object().and_then(|id| self.entity(id)).is_some_and(|o| self.original_player_chime(o))
    }
    fn chime_terrain_foot(&self, at: Vec3f) -> Option<Vec3f> {
        self.dry_level_foot(at.x, at.z, CHIME_RADIUS, 0.18).map(|(ground, _)| ground)
    }
    fn chime_clear_foot(&self, id: WorldEntityId, at: Vec3f) -> Option<Vec3f> {
        let ground = self.chime_terrain_foot(at)?;
        let overlaps_bed =
            self.ecology.orchard_beds.iter().any(|b| {
                (b.tile.x as f32 + 0.5 - ground.x).hypot(b.tile.z as f32 + 0.5 - ground.z) < CHIME_RADIUS + 0.42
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
        let Some(t) = self.terrain() else { return false };
        let mut limits = t.limits();
        limits.body_radius = CHIME_RADIUS;
        limits.max_wading_depth = 0.;
        let surface = t.surface();
        let Some(end) = surface.resolve_move_with(from, ground, limits) else { return false };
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
    pub fn can_begin_player_hold(&self, id: WorldEntityId) -> bool {
        self.player_hold_target(id).is_ok()
    }
    fn player_hold_target(&self, id: WorldEntityId) -> ContractResult<&WorldObject> {
        bail_if!(self.player_hold.is_some() || self.led_creature().is_some(), InvalidActionDecision);
        let o = self.entity(id).ok_or(InvalidId)?;
        bail_if!(
            self.island_care(id).is_some_and(|c| !c.kind.portable())
                || o.consumed
                || o.carried_by.is_some()
                || !(matches!(
                    o.kind,
                    WorldObjectKind::Agent | WorldObjectKind::Food | WorldObjectKind::Ball | WorldObjectKind::Token
                ) || self.can_lift_original_chime(o))
                || o.organism_id
                    .is_some_and(|org| self.organism_registry.get(org).is_some_and(|r| !r.lifecycle().is_alive())),
            InvalidActionDecision
        );
        Ok(o)
    }
    pub fn begin_player_hold(&mut self, id: WorldEntityId) -> ContractResult<Vec3f> {
        let ground = self.player_hold_target(id)?.position;
        self.player_hold = Some(PlayerHold { object_id: id, last_ground: ground });
        match self.move_player_hold_to(ground, true) {
            Ok(pos) => {
                self.toy_rolls.remove(&id.raw());
                if self.player_holds_original_chime() && self.last_chime_strike.is_some_and(|(_, s)| s == id) {
                    self.last_chime_strike = None;
                }
                Ok(pos)
            }
            Err(error) => {
                self.player_hold = None;
                Err(error)
            }
        }
    }
    pub fn move_player_hold(&mut self, ground: Vec3f) -> ContractResult<Vec3f> {
        self.move_player_hold_to(ground, false)
    }
    fn is_leaf_boat_token(&self, id: WorldEntityId) -> bool {
        self.island_care(id).is_some_and(|c| c.kind == crate::island_dressing::IslandCareKind::LeafBoat)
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
        if self.island_care(id).is_some_and(|c| c.kind == crate::island_dressing::IslandCareKind::Egg) {
            return true;
        }
        self.is_leaf_boat_token(id)
            && self.terrain().is_some_and(|t| {
                let mut limits = t.limits();
                limits.max_slope = f32::MAX;
                t.surface().walkable_with(at.x, at.z, limits)
            })
    }
    fn canonical_player_hold_ground(&self, mut ground: Vec3f) -> ContractResult<Vec3f> {
        if let Some(terrain) = &self.terrain {
            if let Some(y) = self.player_hold.as_ref().and_then(|h| self.held_boat_water_height(h.object_id, ground)) {
                ground.y = y;
                return Ok(ground);
            }
            bail_if!(!terrain.walkable(ground.x, ground.z), InvalidId);
            ground.y = terrain.surface().height(ground.x, ground.z).ok_or(InvalidId)?;
        } else {
            ground.z = 0.0;
        }
        Ok(ground)
    }
    pub(super) fn surveyed_original_chime_ground(&self, id: WorldEntityId, aim: Vec3f) -> Option<Vec3f> {
        if !CHIME_PLACEMENT_REVIEW || !self.original_player_chime(self.entity(id)?) {
            return None;
        }
        aim.validate().ok()?;
        let ground = self.canonical_player_hold_ground(aim).ok()?;
        match &self.player_hold {
            Some(hold) if hold.object_id == id && hold.last_ground == ground => {
                self.revalidate_original_chime_seat(id, ground, ground, false).ok()?;
            }
            None => {
                let origin = self.canonical_player_hold_ground(self.player_hold_target(id).ok()?.position).ok()?;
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
    ) -> ContractResult<()> {
        bail_if!(self.chime_clear_foot(id, ground) != Some(ground), InvalidActionDecision);
        if check_transfer && from != ground && !self.chime_clear_transfer(id, from, ground) {
            return Err(InvalidId);
        }
        Ok(())
    }
    fn move_player_hold_to(&mut self, ground: Vec3f, initial_pickup: bool) -> ContractResult<Vec3f> {
        ground.validate()?;
        let hold = self.player_hold.as_ref().ok_or(InvalidActionDecision)?;
        let (id, chime) = (hold.object_id, self.player_holds_original_chime());
        let ground = match self.canonical_player_hold_ground(ground) {
            Ok(g) => g,
            Err(_) if initial_pickup && !chime && self.can_lift_stranded(id, ground) => match &self.terrain {
                Some(t) => Vec3f::new(ground.x, t.surface().height(ground.x, ground.z).ok_or(InvalidId)?, ground.z),
                None => Vec3f::new(ground.x, ground.y, 0.0),
            },
            Err(error) => return Err(error),
        };
        if chime {
            self.revalidate_original_chime_seat(id, hold.last_ground, ground, !initial_pickup)?;
        } else if !initial_pickup {
            if ground == hold.last_ground {
                self.check_resident_landing(id, ground)?;
            } else {
                let object = self.entity(id).ok_or(InvalidId)?;
                let blocked = if object.kind == WorldObjectKind::Agent {
                    let body_radius = self.locomotion_body_radius();
                    bail_if!(
                        self.masonry_hit(hold.last_ground, ground, body_radius, |from, to| {
                            let next = sphere_distance_squared(to, Vec3f::ZERO);
                            (next <= 1.0 && next < sphere_distance_squared(from, Vec3f::ZERO)).then_some(1.)
                        })
                        .is_some(),
                        InvalidId
                    );
                    self.objects.values().any(|o| {
                        if o.kind != WorldObjectKind::Obstacle || o.consumed {
                            return false;
                        }
                        let r2 = f64::from(o.radius + body_radius).powi(2);
                        let (prev, next) = (
                            sphere_distance_squared(hold.last_ground, o.position),
                            sphere_distance_squared(ground, o.position),
                        );
                        next <= r2 && (prev > r2 || next < prev)
                    })
                } else {
                    self.objects.values().any(|o| o.blocks_position(ground))
                };
                bail_if!(blocked, InvalidId);
                if let Some(owner) = object.organism_id {
                    let (prev_grip, next_grip) =
                        (self.carry_grip(hold.last_ground, object.body_yaw), self.carry_grip(ground, object.body_yaw));
                    bail_if!(
                        self.objects.values().any(|item| {
                            item.carried_by == Some(owner)
                                && !item.consumed
                                && (!self.physical_contact_reachable(ground, next_grip)
                                    || !self.carried_static_pose_clear(prev_grip, next_grip, item.radius))
                        }),
                        InvalidId
                    );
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
    fn check_resident_landing(&self, id: WorldEntityId, ground: Vec3f) -> ContractResult<()> {
        alife_core::reject_if(
            self.entity(id).is_some_and(|o| o.kind == WorldObjectKind::Agent)
                && self
                    .masonry_hit(ground, ground, self.locomotion_body_radius(), |_, at| {
                        (sphere_distance_squared(at, Vec3f::ZERO) < 1.).then_some(0.)
                    })
                    .is_some(),
            InvalidActionDecision,
        )
    }
    pub fn release_player_hold(&mut self) -> ContractResult<Option<WorldEntityId>> {
        self.release_player_hold_to(ReleaseTo::Ground)
    }
    pub(super) fn release_player_hold_to(&mut self, destination: ReleaseTo) -> ContractResult<Option<WorldEntityId>> {
        let Some(hold) = self.player_hold.clone() else { return Ok(None) };
        if self.player_holds_original_chime() {
            self.revalidate_original_chime_seat(hold.object_id, hold.last_ground, hold.last_ground, false)?;
        }
        if self.entity(hold.object_id).is_some() {
            if self.organism_registry.get_by_world_entity_id(hold.object_id).is_none_or(|r| r.lifecycle().is_alive()) {
                self.check_resident_landing(hold.object_id, hold.last_ground)?;
            }
            self.set_player_object_position(hold.object_id, hold.last_ground)?;
            self.finish_village_pickup(hold.object_id, destination);
        }
        self.player_hold = None;
        Ok(Some(hold.object_id))
    }
    pub(super) fn validate_player_hold(&self) -> ContractResult<()> {
        let Some(hold) = &self.player_hold else { return Ok(()) };
        let object = self.entity(hold.object_id).ok_or(InvalidId)?;
        let ground = hold.last_ground;
        bail_if!(
            CHIME_PLACEMENT_REVIEW
                && object.kind == WorldObjectKind::ActivityToy
                && (!self.original_player_chime(object) || self.chime_terrain_foot(ground) != Some(ground)),
            InvalidId
        );
        let mut expected = ground;
        if let Some(terrain) = &self.terrain {
            if let Some(y) = self.held_boat_water_height(hold.object_id, ground) {
                if ground.y != y && !(ground.y == 0. && terrain.surface().water_level == Some(0.)) {
                    return Err(InvalidId);
                }
            } else if (!terrain.walkable(ground.x, ground.z) && !self.can_lift_stranded(hold.object_id, ground))
                || terrain.surface().height(ground.x, ground.z).is_none_or(|h| (h - ground.y).abs() > 0.001)
            {
                return Err(InvalidId);
            }
            expected.y += 1.3;
        } else {
            bail_if!(ground.z != 0.0, InvalidId);
            expected.z += 1.3;
        }
        let err = subtract(expected, object.position);
        alife_core::reject_if(err.x * err.x + err.y * err.y + err.z * err.z > 0.000001, InvalidId)
    }
    fn set_player_object_position(&mut self, id: WorldEntityId, position: Vec3f) -> ContractResult<()> {
        let object = self.objects.get_mut(&id.raw()).ok_or(InvalidId)?;
        let d = subtract(position, object.position);
        if d.x * d.x + d.y * d.y + d.z * d.z < 0.000001 {
            return Ok(());
        }
        let organism = object.organism_id;
        object.position = position;
        object.grounded_physical.velocity = Vec3f::ZERO;
        if let Some(organism) = organism {
            self.sync_carried_pose(organism)?;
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
