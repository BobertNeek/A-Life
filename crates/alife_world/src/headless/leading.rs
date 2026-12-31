//! Player leading is a world-owned physical constraint, never a neural action.
use super::*;

const LEAD_ARRIVAL_EPSILON: f32 = 1e-4;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct PlayerLead {
    pub(super) creature_id: WorldEntityId,
    pub(super) target: Vec3f,
}

impl HeadlessWorld {
    /// Begins or updates a world-owned hand-lead constraint toward `target`.
    /// Movement occurs only on world ticks at twice the current maximum speed; this never teleports.
    pub fn lead_by_hand(&mut self, id: WorldEntityId, target: Vec3f) -> bool {
        if id.validate().is_err() || target.validate().is_err() {
            return false;
        }
        if !self.can_lead_creature(id) {
            if self.player_lead.is_some_and(|lead| lead.creature_id == id) {
                self.player_lead = None;
            }
            return false;
        }
        self.player_lead = Some(PlayerLead { creature_id: id, target });
        true
    }

    /// Releases any active hand-lead constraint so neural locomotion can resume.
    pub fn stop_leading(&mut self) {
        self.player_lead = None;
    }

    /// Currently led creature entity, if the constraint is active and still valid.
    pub fn led_creature(&self) -> Option<WorldEntityId> {
        self.player_lead.map(|lead| lead.creature_id).filter(|&id| self.can_lead_creature(id))
    }

    pub(super) fn clear_lead_if_creature(&mut self, id: WorldEntityId) {
        if self.player_lead.is_some_and(|lead| lead.creature_id == id) {
            self.player_lead = None;
        }
    }

    pub(super) fn prune_invalid_lead(&mut self) {
        if self.player_lead.is_some_and(|lead| !self.can_lead_creature(lead.creature_id)) {
            self.player_lead = None;
        }
    }

    fn can_lead_creature(&self, id: WorldEntityId) -> bool {
        if self.player_hold.is_some() {
            return false;
        }
        let Some(object) = self.entity(id) else {
            return false;
        };
        let Some(organism_id) = object.organism_id else {
            return false;
        };
        object.kind == WorldObjectKind::Agent
            && !object.consumed
            && object.carried_by.is_none()
            && self.organism_registry.get(organism_id).is_none_or(|record| record.lifecycle().is_alive())
    }

    fn led_step(&self, organism_id: OrganismId) -> f32 {
        let carrying = self.objects.values().any(|object| !object.consumed && object.carried_by == Some(organism_id));
        let Some(record) = self.organism_registry.get(organism_id) else {
            let speed = voluntary_speed(alife_core::DevelopmentStage::Adult, carrying, 1.0, true);
            return 2.0 * MOVE_STEP * (speed / WALK_SPEED_UNITS_PER_SECOND);
        };
        let biology = record.biochemistry();
        let phenotype = record.phenotype();
        let embodiment = record.embodiment();
        let gain = (embodiment.effector_gain(EffectorCapability::Translation) * embodiment.proprioceptive_gain())
            .clamp(0.0, 1.0);
        if gain <= 0.0 {
            return 0.0;
        }
        let locomotor_capacity =
            biology.graph_state().locomotor_capacity(&phenotype.chemistry.biochemical).ok().flatten().map_or(
                1.0,
                |chemical| {
                    let organ = biology.body.organ(alife_core::OrganKind::Locomotor);
                    let reserve = (organ.energy / (0.5 + 0.5 * phenotype.body.metabolic_efficiency)).clamp(0.0, 1.0);
                    (chemical * reserve * organ.integrity).clamp(0.0, 1.0)
                },
            );
        let stage = crate::presentation::life_stage(phenotype, record.birth_tick(), self.tick())
            .unwrap_or(alife_core::DevelopmentStage::Adult);
        let speed = voluntary_speed(stage, carrying, 1.0, true);
        2.0 * (MOVE_STEP * gain * locomotor_capacity * (speed / WALK_SPEED_UNITS_PER_SECOND)).clamp(0.0, MOVE_STEP)
    }

    /// Test the same stride, turn, terrain and carried payload as a live hand lead.
    pub fn lead_step_blocked(&self, target: Vec3f) -> bool {
        let Some(body) = self.led_creature().and_then(|id| self.entity(id)) else { return false };
        let Some(organism_id) = body.organism_id else { return false };
        let start = body.position;
        let Some((_, yaw, step, max_step)) = self.lead_motion(organism_id, start, body.body_yaw, target) else {
            return false;
        };
        step > 1e-6
            && self
                .resolve_led_destination(organism_id, start, step_toward_planar(start, target, step), max_step, yaw)
                .is_none()
    }

    fn lead_motion(
        &self,
        organism_id: OrganismId,
        start: Vec3f,
        initial_yaw: f32,
        target: Vec3f,
    ) -> Option<(f32, f32, f32, f32)> {
        let max_step = self.led_step(organism_id);
        let dx = target.x - start.x;
        let dz = target.z - start.z;
        let planar = dx.hypot(dz);
        if !planar.is_finite() || planar <= LEAD_ARRIVAL_EPSILON || max_step <= 0.0 {
            return None;
        }
        let desired_yaw = dz.atan2(dx);
        let error = signed_turn(initial_yaw, desired_yaw);
        let turn = error.clamp(-BODY_TURN_STEP, BODY_TURN_STEP);
        let yaw = if turn == 0.0 { initial_yaw } else { signed_turn(0.0, initial_yaw + turn) };
        let taper = ((90.0 - error.to_degrees().abs()) / 60.0).clamp(0.0, 1.0);
        let step = max_step * taper;
        Some((turn, yaw, step, max_step))
    }

    fn resolve_led_destination(
        &self,
        organism_id: OrganismId,
        start: Vec3f,
        proposed: Vec3f,
        max_step: f32,
        yaw: f32,
    ) -> Option<Vec3f> {
        let bounded = self.bounded_translation_endpoint(start, proposed, max_step, 1.0)?;
        let grounded = match self.terrain.as_ref() {
            Some(terrain) => terrain.resolve_move(start, bounded)?,
            None => bounded,
        };
        let bounded = self.bounded_translation_endpoint(start, grounded, max_step, 1.0)?;
        if self.first_motion_blocker(start, bounded).is_some() {
            return None;
        }
        if !self.carried_pose_reachable(organism_id, bounded, yaw) {
            return None;
        }
        Some(bounded)
    }

    pub(super) fn advance_player_lead(&mut self) {
        let Some(lead) = self.player_lead else {
            return;
        };
        if !self.can_lead_creature(lead.creature_id) {
            self.player_lead = None;
            return;
        }
        let Some((start, initial_yaw, Some(organism_id))) = self
            .objects
            .get(&lead.creature_id.raw())
            .map(|object| (object.position, object.body_yaw, object.organism_id))
        else {
            self.player_lead = None;
            return;
        };
        let Some((turn, yaw, step, max_step)) = self.lead_motion(organism_id, start, initial_yaw, lead.target) else {
            let _ = self.commit_current_interval_velocity(organism_id, Vec3f::ZERO);
            return;
        };
        let carried_positions = self.carried_interval_positions(organism_id, None);
        if step > 1e-6 {
            // Follow the player's line, easing into the walk while the body
            // turns. Walking along the previous heading can orbit a near aim.
            let proposed = step_toward_planar(start, lead.target, step);
            if let Some(destination) = self.resolve_led_destination(organism_id, start, proposed, max_step, yaw) {
                if let Some(agent) = self.objects.get_mut(&lead.creature_id.raw()) {
                    agent.position = destination;
                    agent.body_yaw = yaw;
                    agent.local_steering = None;
                }
                let _ = self.sync_carried_pose(organism_id);
                let displacement = subtract(destination, start);
                let _ = self.commit_current_interval_velocity(organism_id, displacement);
                self.commit_carried_interval_velocity(organism_id, &carried_positions);
                return;
            }
        }
        if turn != 0.0 && self.carried_pose_reachable(organism_id, start, yaw) {
            if let Some(agent) = self.objects.get_mut(&lead.creature_id.raw()) {
                agent.body_yaw = yaw;
            }
            let _ = self.sync_carried_pose(organism_id);
            let _ = self.commit_current_interval_velocity(organism_id, Vec3f::ZERO);
            self.commit_carried_interval_velocity(organism_id, &carried_positions);
        } else {
            let _ = self.commit_current_interval_velocity(organism_id, Vec3f::ZERO);
        }
    }
}

