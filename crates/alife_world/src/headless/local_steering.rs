//! Bounded actuator clearance toward a currently observed destination.
//! No map, route, hidden destination pose, or semantic goal enters the selector.
use super::*;

const LOCAL_HORIZON: f32 = 1.5;
const MAX_NON_PROGRESS_STEPS: u8 = 16;
const STEERING_ANGLES: [f32; 9] = [0.0, -30.0, 30.0, -60.0, 60.0, -90.0, 90.0, -105.0, 105.0];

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
    #[cfg(test)]
    pub(super) fn visible_motion_target(
        &self,
        organism: OrganismId,
        target: WorldEntityId,
    ) -> Result<Option<Vec3f>, ScaffoldContractError> {
        self.visible_motion_target_cached(organism, target, None)
    }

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
        let gain = record.map_or(1.0, |record| {
            record
                .embodiment()
                .sensor_gain(alife_core::SensorCapability::Vision)
        });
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
        let opaque_ids = motor_cache.map(|cache| cache.opaque.as_slice());
        if target_distance > HEADLESS_VISION_RADIUS
            || !self.object_in_sight_with_opaque(observer, target_obj, None, opaque_ids)
        {
            return Ok(None);
        }
        let confidence =
            Confidence::new(proximity_salience(target_distance, HEADLESS_VISION_RADIUS).max(0.1))?;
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
        for object in self.objects.values() {
            if object.id == observer.id || object.id == target_obj.id || object.consumed {
                continue;
            }
            if (object.position.x - obs_pos.x).abs() > HEADLESS_VISION_RADIUS
                || (object.position.z - obs_pos.z).abs() > HEADLESS_VISION_RADIUS
                || (object.position.y - obs_pos.y).abs() > HEADLESS_VISION_RADIUS
            {
                continue;
            }
            let dist = distance(obs_pos, object.position);
            if dist > HEADLESS_VISION_RADIUS {
                continue;
            }
            let ord = dist
                .total_cmp(&target_distance)
                .then_with(|| object.tracking_key.cmp(&target_obj.tracking_key));
            if ord.is_lt() {
                if !self.object_in_sight_with_opaque(observer, object, None, opaque_ids) {
                    continue;
                }
                closer_visible += 1;
                if object.carried_by == Some(organism) {
                    earlier_carried = true;
                }
                if !target_carried && closer_visible >= MAX_VISIBLE_ENTITIES {
                    return Ok(None);
                }
            } else if !target_carried && !later_carried && object.carried_by == Some(organism) {
                if self.object_in_sight_with_opaque(observer, object, None, opaque_ids) {
                    later_carried = true;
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
        candidates: &[Vec3f; 9],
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
            for &id in &cache.obstacles {
                if let Some(object) = self.objects.get(&id) {
                    if !object.consumed && object.kind == WorldObjectKind::Obstacle {
                        let reach = LOCAL_HORIZON + object.radius + radius + 1e-3;
                        if (object.position.x - observer.position.x).abs() <= reach
                            && (object.position.z - observer.position.z).abs() <= reach
                        {
                            obstacles.push(object);
                        }
                    }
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
                terrain
                    .surface()
                    .obstacles
                    .iter()
                    .filter(|bounds| {
                        bounds[2] >= min_x
                            && bounds[0] <= max_x
                            && bounds[3] >= min_z
                            && bounds[1] <= max_z
                    })
                    .map(|bounds| {
                        [
                            bounds[0] - radius,
                            bounds[1] - radius,
                            bounds[2] + radius,
                            bounds[3] + radius,
                            bounds[4],
                            bounds[5],
                        ]
                    })
                    .collect()
            }
            None => Vec::new(),
        };
        for (index, degrees) in STEERING_ANGLES.iter().enumerate() {
            let yaw = bearing + degrees.to_radians();
            let gaze_delta = (yaw - observer.body_yaw - observer.head_yaw + std::f32::consts::PI)
                .rem_euclid(std::f32::consts::TAU)
                - std::f32::consts::PI;
            if gaze_delta.abs() > VISION_HALF_ANGLE {
                continue; // Unknown/out-of-view directions are not free corridors.
            }
            let direction = Vec3f::new(yaw.cos(), 0.0, yaw.sin());
            let mut nearest = LOCAL_HORIZON;
            for object in &obstacles {
                match sphere_start_escape(
                    observer.position,
                    [
                        f64::from(candidates[index].x) - f64::from(observer.position.x),
                        f64::from(candidates[index].y) - f64::from(observer.position.y),
                        f64::from(candidates[index].z) - f64::from(observer.position.z),
                    ],
                    object.position,
                    object.radius + radius,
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
                    direction,
                    object.position,
                    object.radius + radius,
                    nearest,
                ) {
                    nearest = nearest.min(hit);
                }
            }
            for expanded in &terrain_boxes {
                if let Some(hit) = sight_box_hit(observer.position, direction, *expanded, nearest) {
                    nearest = nearest.min(hit);
                }
            }
            ranges[index] = nearest;
        }
        ranges
    }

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
        if let Some(terrain) = &self.terrain {
            for candidate in &mut candidates {
                // Match resolve_move's endpoint projection without searching or
                // validating nine routes. The sole selected step still receives
                // full terrain support, slope, water and sweep validation.
                if let Some(height) = terrain.surface().height(candidate.x, candidate.z) {
                    candidate.y = height;
                }
            }
        }
        let mut valid = [true; 9];
        for (index, candidate) in candidates.iter_mut().enumerate() {
            match self.bounded_translation_endpoint(observer.position, *candidate, speed, duration)
            {
                Some(endpoint) => *candidate = endpoint,
                None => valid[index] = false,
            }
        }
        let mut ranges =
            self.local_clearance_ranges_cached(observer, bearing, &candidates, motor_cache);
        for (index, range) in ranges.iter_mut().enumerate() {
            if !valid[index] {
                *range = 0.0;
            }
        }
        let exhausted = observer.local_steering.is_some_and(|state| {
            state.target == target && state.non_progress_steps >= MAX_NON_PROGRESS_STEPS
        });
        Ok(select_clearance_step(ranges, step, exhausted)
            .map(|index| (candidates[index], index != 0)))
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
                } else if detour {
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

    pub(super) fn blocked_local_move(
        &mut self,
        command: ActionCommand,
    ) -> Result<HeadlessActionResult, ScaffoldContractError> {
        self.finish_action(
            command,
            false,
            Some(ReferenceActionFailure::Blocked),
            physical(PhysicalContactKind::Blocked, None, Vec3f::ZERO, 0.08)?,
            OutcomeProfile::blocked(),
            Vec::new(),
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
            Vec3f::new(
                start.x + yaw.cos() * step,
                original.y,
                start.z + yaw.sin() * step,
            )
        }
    })
}

/// Pure bounded actuator choice. It cannot query geometry, target objects,
/// history, rewards, or a route. A blocked selected step gets no second search.
fn select_clearance_step(ranges: [f32; 9], step: f32, exhausted: bool) -> Option<usize> {
    let clear = |index: usize| ranges[index].is_finite() && ranges[index] >= step + 0.005;
    if clear(0) {
        Some(0)
    } else if exhausted {
        None
    } else {
        (1..ranges.len()).find(|index| clear(*index))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alife_core::{ActionTarget, DurationTicks};

    const ORGANISM: OrganismId = OrganismId(1);

    fn world(obstacles: Vec<[f32; 6]>, radius: f32) -> (HeadlessWorld, WorldEntityId) {
        let mut world = HeadlessScenarioBuilder::new(191_020)
            .agent("actor", ORGANISM, Vec3f::ZERO)
            .food("destination", Vec3f::new(2.0, 0.0, 0.0), 0.6)
            .build()
            .unwrap();
        world.terrain = Some(
            crate::WorldTerrain::new(
                crate::TerrainData {
                    width: 3,
                    depth: 3,
                    origin_x: -4.0,
                    origin_z: -4.0,
                    spacing: 4.0,
                    heights: vec![0.0; 9],
                    obstacles,
                    water_level: None,
                },
                crate::LocomotionLimits {
                    body_radius: radius,
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        let target = world.entity_id("destination").unwrap();
        (world, target)
    }

    fn command(
        action: ActionId,
        target: Option<WorldEntityId>,
        point: Option<Vec3f>,
    ) -> ActionCommand {
        ActionCommand::structured(
            ORGANISM,
            action,
            ActionKind::Move,
            ActionTarget::new(target, point),
            Intensity::new(1.0).unwrap(),
            DurationTicks::new(1),
            Confidence::new(1.0).unwrap(),
            0,
            None,
            None,
            None,
        )
        .unwrap()
    }

    fn approach(target: WorldEntityId) -> ActionCommand {
        command(HeadlessActionIds::APPROACH, Some(target), None)
    }

    #[test]
    fn opposite_commands_pivot_before_advancing_and_never_flip() {
        for sign in [-1., 1.] {
            let (mut world, _) = world(vec![], 0.2);
            let back = command(
                ActionKind::Move.canonical_id(),
                None,
                Some(Vec3f::new(-3., 0., sign * 0.)),
            );
            for n in 1..=9 {
                let result = world.apply_command(&back).unwrap();
                let agent = world.agent_for(ORGANISM).unwrap();
                assert!(result.execution.succeeded);
                assert!(signed_turn(agent.body_yaw, n as f32 * BODY_TURN_STEP).abs() < 1e-5);
                if n <= 5 {
                    assert_eq!(result.execution.physical.displacement, Vec3f::ZERO);
                }
            }
            assert!(world.agent_for(ORGANISM).unwrap().position.x < 0.);
        }
        let (mut world, _) = world(vec![], 0.2);
        world.terrain = None;
        // Relative goals keep both targets in range throughout the test.
        for n in 0..200 {
            let agent = world.agent_for(ORGANISM).unwrap();
            let before = agent.body_yaw;
            let point = add(
                agent.position,
                Vec3f::new(if n % 2 == 0 { -1. } else { 1. }, 0., 0.),
            );
            let cmd = command(ActionKind::Move.canonical_id(), None, Some(point));
            let step = world.apply_command(&cmd).unwrap();
            let after = world.agent_for(ORGANISM).unwrap().body_yaw;
            assert!(step.execution.succeeded);
            assert!(signed_turn(before, after).abs() <= BODY_TURN_STEP + 1e-6);
            assert!(step.execution.physical.displacement.x >= 0.);
            if n % 2 == 0 {
                assert_eq!(step.execution.physical.displacement, Vec3f::ZERO);
            }
            world.try_advance_tick().unwrap();
        }
    }

    #[test]
    fn embodied_gaits_follow_growth_carry_and_arousal() {
        use alife_core::DevelopmentStage::*;
        for (stage, scale) in [
            (Hatchling, 0.56),
            (Juvenile, 0.68),
            (Adolescent, 0.86),
            (Adult, 1.),
            (Elder, 0.99),
        ] {
            for (carrying, walk) in [(false, 0.8), (true, 0.6)] {
                for (arousal, flee, speed) in [
                    (0.35, false, walk),
                    (0.575, false, (walk + 2.) / 2.),
                    (0.8, false, 2.),
                    (0., true, 2.),
                ] {
                    assert!(
                        (voluntary_speed(stage, carrying, arousal, flee) - scale * speed).abs()
                            < 1e-5
                    );
                }
            }
        }
    }

    #[test]
    fn retreat_from_contact_can_start_with_a_backward_step() {
        let (mut world, target) = world(vec![], 0.2);
        let contact = Vec3f::new(0.25, 0., 0.);
        world.editor_move_object(target, contact).unwrap();
        let flee = command(HeadlessActionIds::FLEE, Some(target), None);
        let result = world.apply_command(&flee).unwrap();
        let movement = result.execution.physical.displacement;
        assert!(result.execution.succeeded && movement.x < 0.);
        assert!(distance(movement, Vec3f::ZERO) <= MOVE_STEP + 1e-5);
        assert_eq!(world.agent_for(ORGANISM).unwrap().body_yaw, 0.);
    }

    #[test]
    fn voluntary_flee_turns_before_escape() {
        let (mut world, target) = world(vec![], 0.2);
        let flee = command(
            HeadlessActionIds::FLEE,
            Some(target),
            Some(Vec3f::new(2., 0., 0.)),
        );
        let result = world.apply_command(&flee).unwrap();
        assert!(result.execution.succeeded);
        assert_eq!(result.execution.physical.displacement, Vec3f::ZERO);
        assert!((world.agent_for(ORGANISM).unwrap().body_yaw - BODY_TURN_STEP).abs() < 1e-6);
    }

    fn low_blocker() -> [f32; 6] {
        [0.26, -0.15, 0.45, 0.15, 0.0, 0.2]
    }

    #[test]
    fn visible_destination_over_low_obstacle_gets_only_bounded_local_steps() {
        let (mut world, target) = world(vec![low_blocker()], 0.2);
        assert!(world
            .visible_motion_target(ORGANISM, target)
            .unwrap()
            .is_some());
        let first = world.apply_command(&approach(target)).unwrap();
        assert!(first.execution.succeeded);
        assert!((world.agent_for(ORGANISM).unwrap().body_yaw.abs() - BODY_TURN_STEP).abs() < 1e-5);
        assert!(distance(first.execution.physical.displacement, Vec3f::ZERO) <= MOVE_STEP + 0.0001);
        assert!(world
            .agent_for(ORGANISM)
            .unwrap()
            .local_steering
            .is_none_or(|s| s.non_progress_steps == 0));
        for _ in 0..60 {
            let before = world.agent_for(ORGANISM).unwrap().position;
            if distance(before, world.entity(target).unwrap().position) < 0.2 {
                break;
            }
            let step = world.apply_command(&approach(target)).unwrap();
            assert!(
                step.execution.succeeded,
                "position={before:?}, result={step:?}"
            );
            let after = world.agent_for(ORGANISM).unwrap().position;
            assert!(distance(before, after) <= MOVE_STEP + 0.0001);
            assert!(world.terrain.as_ref().unwrap().walkable(after.x, after.z));
        }
        assert!(
            distance(
                world.agent_for(ORGANISM).unwrap().position,
                world.entity(target).unwrap().position
            ) < 0.2
        );
        assert!(!world.entity(target).unwrap().consumed);
    }

    #[test]
    fn opaque_corner_and_remembered_bearing_do_not_enable_detours() {
        let wall = [0.26, -1.5, 0.45, 1.5, 0.0, 2.0];
        let (mut world, target) = world(vec![wall], 0.2);
        assert!(world
            .visible_motion_target(ORGANISM, target)
            .unwrap()
            .is_none());
        let before = world.agent_for(ORGANISM).unwrap().position;
        let hidden = world.apply_command(&approach(target)).unwrap();
        assert_eq!(
            hidden.execution.failure,
            Some(ReferenceActionFailure::Blocked)
        );
        assert_eq!(hidden.execution.physical.displacement, Vec3f::ZERO);
        let remembered = command(
            HeadlessActionIds::APPROACH,
            Some(target),
            Some(Vec3f::new(2.0, 0.0, 0.0)),
        );
        let result = world.apply_command(&remembered).unwrap();
        assert!(!result.execution.succeeded);
        assert_eq!(world.agent_for(ORGANISM).unwrap().position, before);
        // Moving an unseen target changes no automatic bearing or detour.
        world.objects.get_mut(&target.raw()).unwrap().position.z = 0.3;
        assert_eq!(
            world.apply_command(&approach(target)).unwrap().execution,
            hidden.execution
        );
        // A learned intermediate movement remains possible through physics.
        let intermediate = command(
            ActionKind::Move.canonical_id(),
            None,
            Some(Vec3f::new(0.0, 0.0, -1.0)),
        );
        assert!(
            world
                .apply_command(&intermediate)
                .unwrap()
                .execution
                .succeeded
        );
        assert!(world.agent_for(ORGANISM).unwrap().body_yaw < 0.0);
        assert!(
            world
                .apply_command(&intermediate)
                .unwrap()
                .execution
                .succeeded
        );
        assert!(world.agent_for(ORGANISM).unwrap().position.z < 0.0);
    }

    #[test]
    fn carry_clearance_changes_local_step_without_dropping_the_object() {
        let (mut bare, target) = world(vec![[1.06, -0.1, 1.26, 0.1, 0.0, 0.2]], 0.2);
        let actor = bare.agent_entity_id(ORGANISM).unwrap();
        bare.objects.get_mut(&actor.raw()).unwrap().position.x = 0.2;
        bare.objects.get_mut(&target.raw()).unwrap().position.x = 3.0;
        let ball = bare
            .spawn_toy("carried", Vec3f::new(0.7, 0.0, 0.0), true)
            .unwrap();
        let mut carrying = bare.clone();
        let grab = command(HeadlessActionIds::GRAB, Some(ball), None);
        assert!(carrying.apply_command(&grab).unwrap().execution.succeeded);
        let direct = bare.apply_command(&approach(target)).unwrap();
        assert!(direct.execution.succeeded);
        assert!(direct.execution.physical.displacement.x > 0.09);
        let protected = carrying.apply_command(&approach(target)).unwrap();
        assert!(protected.execution.succeeded);
        assert!((carrying.entity(actor).unwrap().body_yaw.abs() - BODY_TURN_STEP).abs() < 1e-5);
        assert_eq!(carrying.entity(ball).unwrap().carried_by, Some(ORGANISM));
        assert!(!carrying.entity(ball).unwrap().activity_hold);
        assert!(protected.grip_transfers.is_empty());
    }
}
