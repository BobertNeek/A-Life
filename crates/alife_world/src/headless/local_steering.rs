//! Bounded actuator clearance toward a currently observed destination.
//! No map, route, hidden destination pose, or semantic goal enters the selector.
use super::*;

const LOCAL_HORIZON: f32 = 1.5;
const MAX_NON_PROGRESS_STEPS: u8 = 16;
const STEERING_ANGLES: [f32; 9] = [0.0, -30.0, 30.0, -60.0, 60.0, -90.0, 90.0, -105.0, 105.0];
const TERRAIN_PROBE_DISTANCES: [f32; 4] = [0.35, 0.70, 1.10, LOCAL_HORIZON];

/// A physical-controller safety limit, not a route or cognitive destination.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LocalSteeringState {
    pub target: WorldEntityId,
    pub non_progress_steps: u8,
    pub best_observed_distance: f32,
}

impl LocalSteeringState {
    pub(crate) fn validate(self) -> Result<(), ScaffoldContractError> {
        self.target.validate()?;
        if self.non_progress_steps > MAX_NON_PROGRESS_STEPS
            || !self.best_observed_distance.is_finite()
            || self.best_observed_distance < 0.0
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        Ok(())
    }
}

impl HeadlessWorld {
    /// Rebuild only the immutable canonical visual admission, without a second
    /// tracked-object observation or a remembered/world-pose fallback.
    pub(super) fn visible_motion_target_cached(
        &self,
        organism: OrganismId,
        target: WorldEntityId,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> Result<Option<Vec3f>, ScaffoldContractError> {
        let observer = self.agent_for(organism)?;
        let record = self.organism_registry.get(organism);
        if observer.consumed || record.is_some_and(|record| !record.lifecycle().is_alive()) {
            return Ok(None);
        }
        let gain = record.map_or(1.0, |record| record.embodiment().sensor_gain(alife_core::SensorCapability::Vision));
        if !gain.is_finite() || gain <= 0.0 {
            return Ok(None);
        }
        let Some(target_obj) = self.objects.get(&target.raw()) else {
            return Ok(None);
        };
        if target_obj.id == observer.id || target_obj.consumed {
            return Ok(None);
        }
        let target_distance = distance(observer.position, target_obj.position);
        if target_distance > HEADLESS_VISION_RADIUS {
            return Ok(None);
        }
        let sight_cache = motor_cache.map(|cache| self.build_observer_sight_cache_from_motor(observer, cache));
        let is_visible = |candidate: &WorldObject| -> bool {
            match sight_cache.as_ref() {
                Some(cache) => self.object_in_sight_with_cache(observer, candidate, None, cache),
                None => self.object_in_sight_with_opaque(observer, candidate, None, None),
            }
        };
        if !is_visible(target_obj) {
            return Ok(None);
        }
        let confidence = Confidence::new(proximity_salience(target_distance, HEADLESS_VISION_RADIUS).max(0.1))?;
        if (confidence.raw() * gain).clamp(0.0, 1.0) <= 0.0 {
            return Ok(None);
        }
        // Check exact `MAX_VISIBLE_ENTITIES` truncation rank (matching
        // `physical_observation_snapshot_from_objects` sort + carried swap).
        let target_carried = target_obj.carried_by == Some(organism);
        let mut closer_visible = 0usize;
        let mut earlier_carried = false;
        let mut later_carried = false;
        let obs_pos = observer.position;
        let mut inspect_object = |object: &WorldObject| -> bool {
            if object.id == observer.id || object.id == target_obj.id || object.consumed {
                return true;
            }
            if (object.position.x - obs_pos.x).abs() > HEADLESS_VISION_RADIUS
                || (object.position.z - obs_pos.z).abs() > HEADLESS_VISION_RADIUS
                || (object.position.y - obs_pos.y).abs() > HEADLESS_VISION_RADIUS
            {
                return true;
            }
            let dist = distance(obs_pos, object.position);
            if dist > HEADLESS_VISION_RADIUS {
                return true;
            }
            let ord = dist.total_cmp(&target_distance).then_with(|| object.tracking_key.cmp(&target_obj.tracking_key));
            if ord.is_lt() {
                if !is_visible(object) {
                    return true;
                }
                closer_visible += 1;
                if object.carried_by == Some(organism) {
                    earlier_carried = true;
                }
                if !target_carried && closer_visible >= MAX_VISIBLE_ENTITIES {
                    return false;
                }
            } else if !target_carried
                && !later_carried
                && object.carried_by == Some(organism)
                && is_visible(object)
            {
                later_carried = true;
            }
            true
        };
        if let Some(cache) = motor_cache {
            let min_cell = perception_cell(Vec3f::new(
                obs_pos.x - HEADLESS_VISION_RADIUS,
                obs_pos.y - HEADLESS_VISION_RADIUS,
                obs_pos.z - HEADLESS_VISION_RADIUS,
            ));
            let max_cell = perception_cell(Vec3f::new(
                obs_pos.x + HEADLESS_VISION_RADIUS,
                obs_pos.y + HEADLESS_VISION_RADIUS,
                obs_pos.z + HEADLESS_VISION_RADIUS,
            ));
            let dx = i64::from(max_cell.0) - i64::from(min_cell.0) + 1;
            let dy = i64::from(max_cell.1) - i64::from(min_cell.1) + 1;
            let dz = i64::from(max_cell.2) - i64::from(min_cell.2) + 1;
            if dx > 0 && dy > 0 && dz > 0 && dx * dy * dz <= 125 {
                for cx in min_cell.0..=max_cell.0 {
                    for cy in min_cell.1..=max_cell.1 {
                        for cz in min_cell.2..=max_cell.2 {
                            if let Some(ids) = cache.static_object_cells.get(&(cx, cy, cz)) {
                                for id in ids {
                                    if let Some(object) = self.objects.get(id) {
                                        if !inspect_object(object) {
                                            return Ok(None);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                for id in &cache.dynamic_object_ids {
                    if let Some(object) = self.objects.get(id) {
                        if !inspect_object(object) {
                            return Ok(None);
                        }
                    }
                }
            } else {
                for object in self.objects.values() {
                    if !inspect_object(object) {
                        return Ok(None);
                    }
                }
            }
        } else {
            for object in self.objects.values() {
                if !inspect_object(object) {
                    return Ok(None);
                }
            }
        }
        if target_carried {
            if closer_visible >= MAX_VISIBLE_ENTITIES && earlier_carried {
                return Ok(None);
            }
        } else if closer_visible == MAX_VISIBLE_ENTITIES - 1 && !earlier_carried && later_carried {
            return Ok(None);
        }
        Ok(Some(subtract(target_obj.position, observer.position)))
    }

    /// Only nearest physical clearance ranges leave this bounded sensor query.
    /// Optical transparency does not turn a solid surface into free space.
    fn local_clearance_ranges_cached(
        &self,
        observer: &WorldObject,
        bearing: f32,
        step: f32,
        candidates: &[Vec3f; 9],
        valid: &[bool; 9],
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> [f32; 9] {
        let body_radius = self.locomotion_body_radius();
        // Conservative swept envelope while carrying. Ordinary grip-arc and
        // terrain checks still validate the one selected step before mutation.
        let mut radius = body_radius;
        let mut obstacles = Vec::new();
        if let Some(cache) = motor_cache {
            if let Some(carrier) = observer.organism_id {
                for id in cache.carried_ids_for(carrier) {
                    if let Some(object) = self.objects.get(&id) {
                        if !object.consumed && object.carried_by == Some(carrier) {
                            radius = radius.max(CARRY_GRIP_DISTANCE + object.radius);
                        }
                    }
                }
            }
            for object in cache.local_obstacles(observer.position, LOCAL_HORIZON + radius + 1e-3, self) {
                let reach = LOCAL_HORIZON + object.radius + radius + 1e-3;
                if (object.position.x - observer.position.x).abs() <= reach
                    && (object.position.z - observer.position.z).abs() <= reach
                {
                    obstacles.push(object);
                }
            }
        } else {
            for object in self.objects.values() {
                if object.consumed {
                    continue;
                }
                if object.carried_by == observer.organism_id {
                    radius = radius.max(CARRY_GRIP_DISTANCE + object.radius);
                }
                if object.kind == WorldObjectKind::Obstacle {
                    obstacles.push(object);
                }
            }
        }
        let mut ranges = [0.0; 9];
        if !radius.is_finite() {
            return ranges;
        }
        let terrain_boxes: Vec<[f32; 6]> = match &self.terrain {
            Some(terrain) => {
                let reach = LOCAL_HORIZON + radius + 1e-3;
                let min_x = observer.position.x - reach;
                let max_x = observer.position.x + reach;
                let min_z = observer.position.z - reach;
                let max_z = observer.position.z + reach;
                let mut raw = Vec::new();
                terrain.surface().collect_obstacles_in_aabb(min_x, max_x, min_z, max_z, &mut raw);
                raw.into_iter()
                    .map(|bounds| {
                        // Match TerrainSurface::obstacle_at's 2D footprint so
                        // uphill/downhill solid barriers are not missed by flat rays.
                        [
                            bounds[0] - radius,
                            bounds[1] - radius,
                            bounds[2] + radius,
                            bounds[3] + radius,
                            f32::NEG_INFINITY,
                            f32::INFINITY,
                        ]
                    })
                    .collect()
            }
            None => Vec::new(),
        };
        for (index, degrees) in STEERING_ANGLES.iter().enumerate() {
            if !valid[index] {
                continue;
            }
            let yaw = bearing + degrees.to_radians();
            let gaze_delta = (yaw - observer.body_yaw - observer.head_yaw + std::f32::consts::PI)
                .rem_euclid(std::f32::consts::TAU)
                - std::f32::consts::PI;
            if gaze_delta.abs() > VISION_HALF_ANGLE {
                continue; // Unknown/out-of-view directions are not free corridors.
            }
            let flat_direction = Vec3f::new(yaw.cos(), 0.0, yaw.sin());
            let step_delta = subtract(candidates[index], observer.position);
            let step_len_3d = distance(Vec3f::ZERO, step_delta);
            let (ray_direction, cos_pitch) = if step_len_3d > f32::EPSILON {
                let dir = scale(step_delta, 1.0 / step_len_3d);
                (dir, dir.x.hypot(dir.z).max(f32::EPSILON))
            } else {
                (flat_direction, 1.0)
            };
            let mut nearest = LOCAL_HORIZON;
            for object in &obstacles {
                let expanded_radius = object.radius + radius;
                if let Some(entry) =
                    motion_sphere_entry(observer.position, candidates[index], object.position, expanded_radius)
                {
                    nearest = nearest.min(entry as f32 * step);
                    continue;
                }
                match sphere_start_escape(
                    observer.position,
                    [f64::from(step_delta.x), f64::from(step_delta.y), f64::from(step_delta.z)],
                    object.position,
                    expanded_radius,
                ) {
                    Some(true) => continue,
                    Some(false) => {
                        nearest = 0.0;
                        continue;
                    }
                    None => {}
                }
                if let Some(hit) = sight_sphere_hit(
                    observer.position,
                    ray_direction,
                    object.position,
                    expanded_radius,
                    nearest / cos_pitch,
                ) {
                    nearest = nearest.min(hit * cos_pitch);
                }
            }
            for expanded in &terrain_boxes {
                if let Some(hit) = sight_box_hit(observer.position, flat_direction, *expanded, nearest) {
                    nearest = nearest.min(hit);
                }
            }
            if nearest >= step + 0.005 {
                if let Some(terrain) = &self.terrain {
                    match terrain.resolve_move(observer.position, candidates[index]) {
                        None => nearest = 0.0,
                        Some(mut probe_prev) => {
                            let mut prev_d = step;
                            for &probe_d in &TERRAIN_PROBE_DISTANCES {
                                if probe_d <= step || probe_d > nearest {
                                    continue;
                                }
                                let probe_target = Vec3f::new(
                                    observer.position.x + flat_direction.x * probe_d,
                                    probe_prev.y,
                                    observer.position.z + flat_direction.z * probe_d,
                                );
                                match terrain.resolve_move(probe_prev, probe_target) {
                                    Some(next_pos) => {
                                        probe_prev = next_pos;
                                        prev_d = probe_d;
                                    }
                                    None => {
                                        nearest = nearest.min(prev_d.max(step + 0.005).min(probe_d));
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            ranges[index] = nearest;
        }
        ranges
    }
    #[expect(clippy::too_many_arguments)]
    pub(super) fn steer_visible_step_cached(
        &self,
        organism: OrganismId,
        target: WorldEntityId,
        relative: Vec3f,
        original: Vec3f,
        speed: f32,
        duration: f32,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> Result<Option<(Vec3f, bool)>, ScaffoldContractError> {
        let observer = self.agent_for(organism)?;
        let step = (original.x - observer.position.x).hypot(original.z - observer.position.z);
        if step <= f32::EPSILON {
            return Ok(Some((original, false)));
        }
        let bearing = relative.z.atan2(relative.x);
        let mut candidates = local_step_candidates(observer.position, original, bearing, step);
        let mut valid = [true; 9];
        if let Some(terrain) = &self.terrain {
            for (index, candidate) in candidates.iter_mut().enumerate() {
                match terrain.surface().height(candidate.x, candidate.z) {
                    Some(height) => candidate.y = height,
                    None => valid[index] = false,
                }
            }
        }
        for (index, candidate) in candidates.iter_mut().enumerate() {
            if !valid[index] {
                continue;
            }
            match self.bounded_translation_endpoint(observer.position, *candidate, speed, duration) {
                Some(endpoint) => *candidate = endpoint,
                None => valid[index] = false,
            }
        }
        let ranges = self.local_clearance_ranges_cached(observer, bearing, step, &candidates, &valid, motor_cache);
        let exhausted = observer
            .local_steering
            .is_some_and(|state| state.target == target && state.non_progress_steps >= MAX_NON_PROGRESS_STEPS);
        Ok(select_clearance_step(ranges, step, exhausted).map(|index| (candidates[index], index != 0)))
    }
    pub(super) fn commit_local_steering(
        &mut self,
        organism: OrganismId,
        observed_goal: Option<(WorldEntityId, Vec3f)>,
        displacement: Vec3f,
        detour: bool,
    ) -> Result<(), ScaffoldContractError> {
        let agent = self.agent_entity_id(organism)?;
        let object = self.objects.get_mut(&agent.raw()).expect("agent exists");
        if let Some((target, relative)) = observed_goal {
            let before = relative.x.hypot(relative.z);
            let after = (relative.x - displacement.x).hypot(relative.z - displacement.z);
            let previous = object.local_steering.filter(|state| state.target == target);
            let best = previous.map_or(before, |state| state.best_observed_distance.min(before));
            // Replenish only on net improvement beyond the best observed range.
            // An outward/inward cycle cannot refresh this finite allowance.
            let progress = after + 0.001 < best;
            let count = previous.map_or(0, |state| state.non_progress_steps);
            object.local_steering = Some(LocalSteeringState {
                target,
                non_progress_steps: if progress {
                    0
                } else if detour || count > 0 {
                    count.saturating_add(1).min(MAX_NON_PROGRESS_STEPS)
                } else {
                    count
                },
                best_observed_distance: if progress { after } else { best },
            });
        } else if displacement.x.hypot(displacement.z) > 0.000_01 {
            // A successful creature-chosen intermediate movement is a new
            // choice. Repeating a blocked command or losing sight is not.
            object.local_steering = None;
        }
        Ok(())
    }
    pub(super) fn blocked_local_move_with_effort(
        &mut self,
        command: ActionCommand,
        blocker: Option<WorldEntityId>,
        effort: f32,
    ) -> Result<HeadlessActionResult, ScaffoldContractError> {
        let effort = effort.clamp(0.0, 1.0);
        let touched = blocker.into_iter().collect();
        self.finish_action(
            command,
            false,
            Some(ReferenceActionFailure::Blocked),
            physical(PhysicalContactKind::Blocked, blocker, Vec3f::ZERO, 0.08 * effort)?,
            OutcomeProfile::blocked_with_effort(effort),
            touched,
        )
    }
}

/// Construct once for both clearance and execution. In particular, preserve
/// step_toward's exact original endpoint: rebuilding its direction with trig
/// can add an inward lateral component to an otherwise perpendicular escape.
fn local_step_candidates(start: Vec3f, original: Vec3f, bearing: f32, step: f32) -> [Vec3f; 9] {
    std::array::from_fn(|index| {
        if index == 0 {
            original
        } else {
            let yaw = bearing + STEERING_ANGLES[index].to_radians();
            Vec3f::new(start.x + yaw.cos() * step, original.y, start.z + yaw.sin() * step)
        }
    })
}

/// Pure bounded actuator choice. It cannot query geometry, target objects,
/// history, rewards, or a route. A blocked selected step gets no second search.
fn select_clearance_step(ranges: [f32; 9], step: f32, exhausted: bool) -> Option<usize> {
    let clear = |index: usize| ranges[index].is_finite() && ranges[index] >= step + 0.005;
    if clear(0) {
        return Some(0);
    }
    if exhausted {
        return None;
    }
    for pair in [1, 3, 5, 7] {
        match (clear(pair), clear(pair + 1)) {
            (true, true) => {
                return Some(if ranges[pair + 1] > ranges[pair] + 1e-4 { pair + 1 } else { pair });
            }
            (true, false) => return Some(pair),
            (false, true) => return Some(pair + 1),
            (false, false) => {}
        }
    }
    None
}
