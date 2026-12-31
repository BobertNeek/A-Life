//! Bounded actuator clearance toward a currently observed destination.
use super::*;
use alife_core::ContractResult;

const LOCAL_HORIZON: f32 = 1.5;
const MAX_NON_PROGRESS_STEPS: u8 = 16;
const STEERING_ANGLES: [f32; 9] = [0.0, -30.0, 30.0, -60.0, 60.0, -90.0, 90.0, -105.0, 105.0];
const TERRAIN_PROBE_DISTANCES: [f32; 4] = [0.35, 0.70, 1.10, LOCAL_HORIZON];

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LocalSteeringState {
    pub target: WorldEntityId,
    pub non_progress_steps: u8,
    pub best_observed_distance: f32,
}

impl LocalSteeringState {
    pub(crate) fn validate(self) -> ContractResult<()> {
        self.target.validate()?;
        alife_core::reject_if(
            self.non_progress_steps > MAX_NON_PROGRESS_STEPS
                || !self.best_observed_distance.is_finite()
                || self.best_observed_distance < 0.0,
            ContractError::InvalidId,
        )
    }
}

impl HeadlessWorld {
    pub(super) fn visible_motion_target_cached(
        &self,
        organism: OrganismId,
        target: WorldEntityId,
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> ContractResult<Option<Vec3f>> {
        let observer = self.agent_for(organism)?;
        let record = self.organism_registry.get(organism);
        if observer.consumed || record.is_some_and(|r| !r.lifecycle().is_alive()) {
            return Ok(None);
        }
        let gain = record.map_or(1.0, |r| r.embodiment().sensor_gain(alife_core::SensorCapability::Vision));
        let Some(target_obj) = self.objects.get(&target.raw()) else { return Ok(None) };
        if !gain.is_finite() || gain <= 0.0 || target_obj.id == observer.id || target_obj.consumed {
            return Ok(None);
        }
        let target_distance = distance(observer.position, target_obj.position);
        if target_distance > HEADLESS_VISION_RADIUS {
            return Ok(None);
        }
        let sight_cache = motor_cache.map(|c| self.build_observer_sight_cache_from_motor(observer, c));
        let is_visible = |cand: &WorldObject| match sight_cache.as_ref() {
            Some(c) => self.object_in_sight_with_cache(observer, cand, None, c),
            None => self.object_in_sight(observer, cand, None),
        };
        if !is_visible(target_obj) {
            return Ok(None);
        }
        let conf = Confidence::new(proximity_salience(target_distance, HEADLESS_VISION_RADIUS).max(0.1))?;
        if (conf.raw() * gain).clamp(0.0, 1.0) <= 0.0 {
            return Ok(None);
        }
        let (target_carried, obs_pos) = (target_obj.carried_by == Some(organism), observer.position);
        let (mut closer_visible, mut earlier_carried, mut later_carried) = (0usize, false, false);
        let mut inspect = |o: &WorldObject| -> bool {
            if o.id == observer.id
                || o.id == target_obj.id
                || o.consumed
                || (o.position.x - obs_pos.x).abs() > HEADLESS_VISION_RADIUS
                || (o.position.z - obs_pos.z).abs() > HEADLESS_VISION_RADIUS
                || (o.position.y - obs_pos.y).abs() > HEADLESS_VISION_RADIUS
            {
                return true;
            }
            let dist = distance(obs_pos, o.position);
            if dist > HEADLESS_VISION_RADIUS {
                return true;
            }
            let ord = dist.total_cmp(&target_distance).then_with(|| o.tracking_key.cmp(&target_obj.tracking_key));
            if ord.is_lt() {
                if !is_visible(o) {
                    return true;
                }
                closer_visible += 1;
                earlier_carried |= o.carried_by == Some(organism);
                if !target_carried && closer_visible >= MAX_VISIBLE_ENTITIES {
                    return false;
                }
            } else if !target_carried && !later_carried && o.carried_by == Some(organism) && is_visible(o) {
                later_carried = true;
            }
            true
        };
        let mut use_full_scan = motor_cache.is_none();
        if let Some(cache) = motor_cache {
            let min = perception_cell(Vec3f::new(
                obs_pos.x - HEADLESS_VISION_RADIUS,
                obs_pos.y - HEADLESS_VISION_RADIUS,
                obs_pos.z - HEADLESS_VISION_RADIUS,
            ));
            let max = perception_cell(Vec3f::new(
                obs_pos.x + HEADLESS_VISION_RADIUS,
                obs_pos.y + HEADLESS_VISION_RADIUS,
                obs_pos.z + HEADLESS_VISION_RADIUS,
            ));
            let (dx, dy, dz) = (
                i64::from(max.0) - i64::from(min.0) + 1,
                i64::from(max.1) - i64::from(min.1) + 1,
                i64::from(max.2) - i64::from(min.2) + 1,
            );
            if dx > 0 && dy > 0 && dz > 0 && dx * dy * dz <= 125 {
                for cx in min.0..=max.0 {
                    for cy in min.1..=max.1 {
                        for cz in min.2..=max.2 {
                            if let Some(ids) = cache.static_object_cells.get(&(cx, cy, cz)) {
                                for id in ids {
                                    if let Some(o) = self.objects.get(id) {
                                        if !inspect(o) {
                                            return Ok(None);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                for id in &cache.dynamic_object_ids {
                    if let Some(o) = self.objects.get(id) {
                        if !inspect(o) {
                            return Ok(None);
                        }
                    }
                }
            } else {
                use_full_scan = true;
            }
        }
        if use_full_scan && self.objects.values().any(|o| !inspect(o)) {
            return Ok(None);
        }
        let truncated = if target_carried {
            closer_visible >= MAX_VISIBLE_ENTITIES && earlier_carried
        } else {
            closer_visible == MAX_VISIBLE_ENTITIES - 1 && !earlier_carried && later_carried
        };
        Ok((!truncated).then(|| subtract(target_obj.position, observer.position)))
    }

    fn local_clearance_ranges_cached(
        &self,
        observer: &WorldObject,
        bearing: f32,
        step: f32,
        candidates: &[Vec3f; 9],
        valid: &[bool; 9],
        motor_cache: Option<&HeadlessMotorCache>,
    ) -> [f32; 9] {
        let mut radius = self.locomotion_body_radius();
        let mut obstacles = Vec::new();
        if let Some(cache) = motor_cache {
            if let Some(carrier) = observer.organism_id {
                for id in cache.carried_ids_for(carrier) {
                    if let Some(o) = self.objects.get(&id).filter(|o| !o.consumed && o.carried_by == Some(carrier)) {
                        radius = radius.max(CARRY_GRIP_DISTANCE + o.radius);
                    }
                }
            }
            for o in cache.local_obstacles(observer.position, LOCAL_HORIZON + radius + 1e-3, self) {
                let reach = LOCAL_HORIZON + o.radius + radius + 1e-3;
                if (o.position.x - observer.position.x).abs() <= reach
                    && (o.position.z - observer.position.z).abs() <= reach
                {
                    obstacles.push(o);
                }
            }
        } else {
            for o in self.objects.values().filter(|o| !o.consumed) {
                if o.carried_by == observer.organism_id {
                    radius = radius.max(CARRY_GRIP_DISTANCE + o.radius);
                }
                if o.kind == WorldObjectKind::Obstacle {
                    obstacles.push(o);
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
                let mut raw = Vec::new();
                terrain.surface().collect_obstacles_in_aabb(
                    observer.position.x - reach,
                    observer.position.x + reach,
                    observer.position.z - reach,
                    observer.position.z + reach,
                    &mut raw,
                );
                raw.into_iter()
                    .map(|b| {
                        [b[0] - radius, b[1] - radius, b[2] + radius, b[3] + radius, f32::NEG_INFINITY, f32::INFINITY]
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
                continue;
            }
            let flat_dir = Vec3f::new(yaw.cos(), 0.0, yaw.sin());
            let step_delta = subtract(candidates[index], observer.position);
            let step_len_3d = distance(Vec3f::ZERO, step_delta);
            let (ray_dir, cos_pitch) = if step_len_3d > f32::EPSILON {
                let dir = scale(step_delta, 1.0 / step_len_3d);
                (dir, dir.x.hypot(dir.z).max(f32::EPSILON))
            } else {
                (flat_dir, 1.0)
            };
            let mut nearest = LOCAL_HORIZON;
            for o in &obstacles {
                let exp_r = o.radius + radius;
                if let Some(entry) = motion_sphere_entry(observer.position, candidates[index], o.position, exp_r) {
                    nearest = nearest.min(entry as f32 * step);
                    continue;
                }
                match sphere_start_escape(
                    observer.position,
                    [f64::from(step_delta.x), f64::from(step_delta.y), f64::from(step_delta.z)],
                    o.position,
                    exp_r,
                ) {
                    Some(true) => continue,
                    Some(false) => {
                        nearest = 0.0;
                        continue;
                    }
                    None => {}
                }
                if let Some(hit) = sight_sphere_hit(observer.position, ray_dir, o.position, exp_r, nearest / cos_pitch)
                {
                    nearest = nearest.min(hit * cos_pitch);
                }
            }
            for expanded in &terrain_boxes {
                if let Some(hit) = sight_box_hit(observer.position, flat_dir, *expanded, nearest) {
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
                                    observer.position.x + flat_dir.x * probe_d,
                                    probe_prev.y,
                                    observer.position.z + flat_dir.z * probe_d,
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
    ) -> ContractResult<Option<(Vec3f, bool)>> {
        let observer = self.agent_for(organism)?;
        let step = (original.x - observer.position.x).hypot(original.z - observer.position.z);
        if step <= f32::EPSILON {
            return Ok(Some((original, false)));
        }
        let bearing = relative.z.atan2(relative.x);
        let mut candidates = local_step_candidates(observer.position, original, bearing, step);
        let mut valid = [true; 9];
        for (i, c) in candidates.iter_mut().enumerate() {
            if let Some(terrain) = &self.terrain {
                match terrain.surface().height(c.x, c.z) {
                    Some(h) => c.y = h,
                    None => {
                        valid[i] = false;
                        continue;
                    }
                }
            }
            match self.bounded_translation_endpoint(observer.position, *c, speed, duration) {
                Some(endpoint) => *c = endpoint,
                None => valid[i] = false,
            }
        }
        let ranges = self.local_clearance_ranges_cached(observer, bearing, step, &candidates, &valid, motor_cache);
        let exhausted = observer
            .local_steering
            .is_some_and(|s| s.target == target && s.non_progress_steps >= MAX_NON_PROGRESS_STEPS);
        Ok(select_clearance_step(ranges, step, exhausted).map(|i| (candidates[i], i != 0)))
    }

    pub(super) fn commit_local_steering(
        &mut self,
        organism: OrganismId,
        observed_goal: Option<(WorldEntityId, Vec3f)>,
        displacement: Vec3f,
        detour: bool,
    ) -> ContractResult<()> {
        let agent = self.agent_entity_id(organism)?;
        let object = self.objects.get_mut(&agent.raw()).expect("agent exists");
        if let Some((target, relative)) = observed_goal {
            let (before, after) =
                (relative.x.hypot(relative.z), (relative.x - displacement.x).hypot(relative.z - displacement.z));
            let previous = object.local_steering.filter(|s| s.target == target);
            let best = previous.map_or(before, |s| s.best_observed_distance.min(before));
            let progress = after + 0.001 < best;
            let count = previous.map_or(0, |s| s.non_progress_steps);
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
            object.local_steering = None;
        }
        Ok(())
    }

    pub(super) fn blocked_local_move_with_effort(
        &mut self,
        command: ActionCommand,
        blocker: Option<WorldEntityId>,
        effort: f32,
    ) -> ContractResult<HeadlessActionResult> {
        let effort = effort.clamp(0.0, 1.0);
        self.finish_action(
            command,
            false,
            Some(ReferenceActionFailure::Blocked),
            physical(PhysicalContactKind::Blocked, blocker, Vec3f::ZERO, 0.08 * effort)?,
            OutcomeProfile::blocked_with_effort(effort),
            blocker.into_iter().collect(),
        )
    }
}

fn local_step_candidates(start: Vec3f, original: Vec3f, bearing: f32, step: f32) -> [Vec3f; 9] {
    std::array::from_fn(|i| {
        if i == 0 {
            original
        } else {
            let yaw = bearing + STEERING_ANGLES[i].to_radians();
            Vec3f::new(start.x + yaw.cos() * step, original.y, start.z + yaw.sin() * step)
        }
    })
}

fn select_clearance_step(ranges: [f32; 9], step: f32, exhausted: bool) -> Option<usize> {
    let clear = |i: usize| ranges[i].is_finite() && ranges[i] >= step + 0.005;
    if clear(0) {
        return Some(0);
    }
    if exhausted {
        return None;
    }
    for pair in [1, 3, 5, 7] {
        match (clear(pair), clear(pair + 1)) {
            (true, true) => return Some(if ranges[pair + 1] > ranges[pair] + 1e-4 { pair + 1 } else { pair }),
            (true, false) => return Some(pair),
            (false, true) => return Some(pair + 1),
            (false, false) => {}
        }
    }
    None
}
