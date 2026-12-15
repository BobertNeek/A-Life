//! Public-world tasks for retained lives. No teacher actions, body relocation, or private-state edits.
//! MovingPrey is an externally propelled edible Food proxy, NOT autonomous prey ecology.
use crate::foundation_training::food_outcome::{
    ownership, FoodOutcomeObservation, FoodOwnershipSnapshot, FoundationFoodOutcome,
};
use alife_core::{ExperiencePatch, OrganismId, Tick, Vec3f, WorldEntityId};
use alife_world::{HeadlessWorld, WorldEditorSpawnSpec, WorldObjectKind};
use serde::{Deserialize, Serialize};
type Result<T> = std::result::Result<T, String>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskKind {
    LCorner,
    TwoTurnMaze,
    /// Isolated optical-control variant: identical ground footprint plus eye-height wall layers.
    TwoTurnVisibleMaze,
    MovingPrey,
    /// Native world-owned reactive/wandering edible critter, not a neural organism.
    AutonomousPrey,
    /// Experiment-only fixed geometry: a right-angle corridor.
    DoglegCorridor,
    /// Experiment-only fixed geometry: enter an away-facing U by reversing course.
    UDetour,
    /// Experiment-only fixed geometry: two perpendicular room doorways.
    DoorwayChambers,
    /// Alternating openings with turning space around the meal in the final chamber.
    WideTwoTurnMaze,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskSpec {
    pub kind: TaskKind,
    /// Public geometry rotation relative to the actor's unchanged initial body heading.
    pub rotation_radians: f32,
    pub mirror: bool,
    /// Used by MovingPrey and AutonomousPrey, horizontal world metres per actual native interval (not metres/second).
    pub prey_speed_per_tick: f32,
}
impl TaskSpec {
    pub(crate) fn validate(&self) -> Result<()> {
        if !self.rotation_radians.is_finite()
            || !self.prey_speed_per_tick.is_finite()
            || !(0.0..=0.08).contains(&self.prey_speed_per_tick)
            || (matches!(self.kind, TaskKind::MovingPrey | TaskKind::AutonomousPrey)
                && self.prey_speed_per_tick <= 0.0)
            || (self.kind == TaskKind::AutonomousPrey && self.prey_speed_per_tick < 0.001)
        {
            return Err("invalid retained navigation task parameters".into());
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct RelocationReceipt {
    pub entity: WorldEntityId,
    pub before: Vec3f,
    pub after: Vec3f,
    pub reason: String,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct MotionReceipt {
    pub entity: WorldEntityId,
    pub tick: Tick,
    pub before: Vec3f,
    pub after: Vec3f,
    pub velocity: Vec3f,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct TaskState {
    pub spec: TaskSpec,
    pub actor: OrganismId,
    pub target: WorldEntityId,
    pub walls: Vec<WorldEntityId>,
    pub relocations: Vec<RelocationReceipt>,
    pub preserved_held_entities: Vec<WorldEntityId>,
    pub origin: Vec3f,
    pub goal_position: Vec3f,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route_witness: Option<RouteWitness>,
    pub geometry_yaw: f32,
    pub start_tick: Tick,
    pub last_tick: Tick,
    pub elapsed_ticks: u64,
    pub food_outcome: FoundationFoodOutcome,
    pub first_capture_tick: Option<Tick>,
    /// Native ownership telemetry, not proof of nourishment.
    pub held_ticks: u64,
    pub longest_held_ticks: u64,
    pub release_count: u64,
    pub first_meal_tick: Option<Tick>,
    pub first_traversal_tick: Option<Tick>,
    pub path_length: f32,
    pub minimum_target_distance: f32,
    pub crossed_wall_outside_span: bool,
    pub maze_gates_completed: u8,
    pub maze_route_invalid: bool,
    pub last_target_motion: Option<MotionReceipt>,
    pub autonomous_controller_seed: Option<u64>,
    previous_actor_position: Vec3f,
    previous_ownership: Option<FoodOwnershipSnapshot>,
    motion_direction: f32,
    consecutive_held_ticks: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct RouteWitness {
    pub lane_centres: Vec<Vec3f>,
    pub verified_segments: usize,
    pub length_m: f32,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct TaskObservation {
    pub kind: TaskKind,
    pub tick: Tick,
    pub elapsed_ticks: u64,
    pub target: WorldEntityId,
    pub actor_position: Vec3f,
    pub target_position: Vec3f,
    pub distance: f32,
    pub goal_distance: f32,
    pub minimum_distance: f32,
    pub path_length: f32,
    pub captured: bool,
    pub native_target_consumed: bool,
    pub food_outcome: FoundationFoodOutcome,
    pub traversed: bool,
    pub maze_gates_completed: u8,
    pub maze_route_invalid: bool,
    pub first_capture_tick: Option<Tick>,
    /// Native ownership telemetry, not proof of nourishment.
    pub held_ticks: u64,
    pub longest_held_ticks: u64,
    pub release_count: u64,
    pub first_meal_tick: Option<Tick>,
    pub first_traversal_tick: Option<Tick>,
    pub target_motion: Option<MotionReceipt>,
    pub autonomous_critter: Option<alife_world::AutonomousCritterState>,
}
fn distance(a: Vec3f, b: Vec3f) -> f32 {
    (a.x - b.x).hypot(a.z - b.z)
}
fn position(origin: Vec3f, yaw: f32, forward: f32, lateral: f32) -> Vec3f {
    let (s, c) = yaw.sin_cos();
    Vec3f::new(
        origin.x + forward * c - lateral * s,
        origin.y,
        origin.z + forward * s + lateral * c,
    )
}
fn local(origin: Vec3f, yaw: f32, p: Vec3f) -> [f32; 2] {
    let (s, c) = yaw.sin_cos();
    let x = p.x - origin.x;
    let z = p.z - origin.z;
    [x * c + z * s, z * c - x * s]
}
fn own(world: &HeadlessWorld, actor: OrganismId) -> Result<alife_world::WorldObject> {
    let mut all = world
        .object_snapshots()
        .into_iter()
        .filter(|o| o.organism_id == Some(actor));
    let first = all.next().ok_or("missing task actor")?;
    if all.next().is_some() || first.consumed {
        return Err("invalid task actor identity".into());
    }
    Ok(first)
}
fn wall_layout() -> Vec<[f32; 2]> {
    // Connected discs form a genuine L: direct start-to-goal line intersects the vertical leg.
    let mut walls = (-3..=3).map(|i| [1.5, i as f32 * 0.5]).collect::<Vec<_>>();
    walls.extend((1..=3).map(|i| [1.5 + i as f32 * 0.5, 1.5]));
    walls
}
// Enclosed 10m x 6m corridor with two alternating baffles: upper gap first,
// lower gap second. The perimeter prevents a straight outside-wall shortcut.
fn maze_layout(tip: f32) -> Vec<[f32; 2]> {
    let mut walls = Vec::new();
    for i in -3..=17 {
        walls.push([i as f32 * 0.5, -3.0]);
        walls.push([i as f32 * 0.5, 3.0]);
    }
    for i in -5..=5 {
        walls.push([-1.5, i as f32 * 0.5]);
        walls.push([8.5, i as f32 * 0.5]);
    }
    let spacing = (3.0 + tip) / 8.0;
    for i in 0..=8 {
        walls.push([2.0, -3.0 + i as f32 * spacing]);
    }
    for i in 0..=8 {
        walls.push([5.0, -tip + i as f32 * spacing]);
    }
    walls
}
// Receipts use actual actor motion, not intent or proximity to the target.
// Mirror is undone by the caller. Backtracking is allowed; skipped gates and
// an exterior route cannot earn a traversal even if the target gets consumed.
fn score_maze_segment(gates: &mut u8, invalid: &mut bool, p: [f32; 2], q: [f32; 2]) {
    if p.iter().chain(q.iter()).any(|x| !x.is_finite())
        || [p, q]
            .iter()
            .any(|v| v[0] < -1.5 || v[0] > 8.5 || v[1].abs() > 3.0)
    {
        *invalid = true;
        return;
    }
    if q[0] <= p[0] {
        return;
    }
    // Score the geometric openings, not an assumed body envelope. Native motion
    // already enforces obstacle clearance using this world's locomotion limits.
    for (index, x, low, high) in [(0u8, 2.0, 1.0, 3.0), (1u8, 5.0, -3.0, -1.0)] {
        if p[0] < x && q[0] >= x {
            let z = p[1] + (q[1] - p[1]) * (x - p[0]) / (q[0] - p[0]);
            if z <= low || z >= high || *gates < index {
                *invalid = true;
            } else if *gates == index {
                *gates += 1;
            }
        }
    }
}
// Experiment-only fixed public geometry. Existing fixture paths remain unchanged.
#[derive(Clone, Copy)]
struct ShapeGate {
    axis: usize,
    plane: f32,
    direction: f32,
    low: f32,
    high: f32,
}
struct ShapeLayout {
    walls: Vec<[f32; 2]>,
    regions: Vec<[f32; 4]>, // inclusive x_min, x_max, z_min, z_max
    gates: Vec<ShapeGate>,
    goal: [f32; 2],
    #[cfg_attr(not(test), expect(dead_code, reason = "witness for geometry tests"))]
    route: Vec<[f32; 2]>,
}
impl ShapeLayout {
    fn reached_goal(&self, gates: u8, invalid: bool, distance: f32, acquired_now: bool) -> bool {
        // A legal reach can put the target in the hand before the body reaches the marker.
        !invalid && usize::from(gates) == self.gates.len() && (distance <= 0.75 || acquired_now)
    }
}
fn wall_line(walls: &mut Vec<[f32; 2]>, p: [f32; 2], q: [f32; 2]) {
    let steps = ((q[0] - p[0]).abs().max((q[1] - p[1]).abs()) * 2.0).round() as usize;
    for i in 0..=steps {
        let t = i as f32 / steps.max(1) as f32;
        let v = [p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])];
        if !walls.contains(&v) {
            walls.push(v);
        }
    }
}
fn shape_layout(kind: TaskKind) -> Option<ShapeLayout> {
    let mut walls = Vec::new();
    let (regions, gates, goal, route) = match kind {
        TaskKind::WideTwoTurnMaze => {
            const TIP: f32 = 0.25;
            walls = maze_layout(TIP);
            let goal = [6.75, 0.0];
            (
                vec![[-1.5, 8.5, -3.0, 3.0]],
                vec![
                    ShapeGate {
                        axis: 0,
                        plane: 2.0,
                        direction: 1.0,
                        low: TIP,
                        high: 3.0,
                    },
                    ShapeGate {
                        axis: 0,
                        plane: 5.0,
                        direction: 1.0,
                        low: -3.0,
                        high: -TIP,
                    },
                ],
                goal,
                vec![[0.0, 0.0], [2.0, 1.5], [5.0, -1.5], goal],
            )
        }
        TaskKind::DoglegCorridor => {
            let corners = [
                [-1.5, -2.0],
                [5.0, -2.0],
                [5.0, 7.0],
                [2.0, 7.0],
                [2.0, 2.0],
                [-1.5, 2.0],
                [-1.5, -2.0],
            ];
            for s in corners.windows(2) {
                wall_line(&mut walls, s[0], s[1]);
            }
            (
                vec![[-1.5, 5.0, -2.0, 2.0], [2.0, 5.0, 2.0, 7.0]],
                vec![
                    ShapeGate {
                        axis: 0,
                        plane: 2.0,
                        direction: 1.0,
                        low: -2.0,
                        high: 2.0,
                    },
                    ShapeGate {
                        axis: 1,
                        plane: 2.0,
                        direction: 1.0,
                        low: 2.0,
                        high: 5.0,
                    },
                ],
                [3.5, 6.0],
                vec![[0.0, 0.0], [3.5, 0.0], [3.5, 6.0]],
            )
        }
        TaskKind::UDetour => {
            let corners = [
                [-1.5, -4.0],
                [8.5, -4.0],
                [8.5, 4.0],
                [-1.5, 4.0],
                [-1.5, -4.0],
            ];
            for s in corners.windows(2) {
                wall_line(&mut walls, s[0], s[1]);
            }
            wall_line(&mut walls, [2.0, -2.0], [2.0, 2.0]);
            wall_line(&mut walls, [2.0, -2.0], [6.0, -2.0]);
            wall_line(&mut walls, [2.0, 2.0], [6.0, 2.0]);
            (
                vec![[-1.5, 8.5, -4.0, 4.0]],
                vec![ShapeGate {
                    axis: 0,
                    plane: 6.0,
                    direction: -1.0,
                    low: -2.0,
                    high: 2.0,
                }],
                [4.0, 0.0],
                vec![[0.0, 0.0], [0.0, 3.0], [7.0, 3.0], [7.0, 0.0], [4.0, 0.0]],
            )
        }
        TaskKind::DoorwayChambers => {
            let corners = [
                [-1.5, -3.5],
                [8.5, -3.5],
                [8.5, 3.5],
                [-1.5, 3.5],
                [-1.5, -3.5],
            ];
            for s in corners.windows(2) {
                wall_line(&mut walls, s[0], s[1]);
            }
            wall_line(&mut walls, [2.0, -3.5], [2.0, -1.0]);
            wall_line(&mut walls, [2.0, 1.0], [2.0, 3.5]);
            wall_line(&mut walls, [2.0, 1.5], [5.0, 1.5]);
            wall_line(&mut walls, [7.0, 1.5], [8.5, 1.5]);
            (
                vec![[-1.5, 8.5, -3.5, 3.5]],
                vec![
                    ShapeGate {
                        axis: 0,
                        plane: 2.0,
                        direction: 1.0,
                        low: -1.0,
                        high: 1.0,
                    },
                    ShapeGate {
                        axis: 1,
                        plane: 1.5,
                        direction: 1.0,
                        low: 5.0,
                        high: 7.0,
                    },
                ],
                [3.5, 2.5],
                vec![[0.0, 0.0], [6.0, 0.0], [6.0, 2.5], [3.5, 2.5]],
            )
        }
        _ => return None,
    };
    Some(ShapeLayout {
        walls,
        regions,
        gates,
        goal,
        route,
    })
}
fn segment_distance(p: [f32; 2], q: [f32; 2], w: [f32; 2]) -> f32 {
    let d = [q[0] - p[0], q[1] - p[1]];
    let norm = d[0] * d[0] + d[1] * d[1];
    let t = if norm > 0.0 {
        (((w[0] - p[0]) * d[0] + (w[1] - p[1]) * d[1]) / norm).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (p[0] + t * d[0] - w[0]).hypot(p[1] + t * d[1] - w[1])
}
fn score_shape_segment(
    layout: &ShapeLayout,
    gates: &mut u8,
    invalid: &mut bool,
    p: [f32; 2],
    q: [f32; 2],
) {
    let inside = |v: [f32; 2]| {
        layout
            .regions
            .iter()
            .any(|r| v[0] >= r[0] && v[0] <= r[1] && v[1] >= r[2] && v[1] <= r[3])
    };
    if p.iter().chain(q.iter()).any(|x| !x.is_finite())
        || !inside(p)
        || !inside(q)
        || layout
            .walls
            .iter()
            .any(|&w| segment_distance(p, q, w) <= 0.35)
    {
        *invalid = true;
        return;
    }
    // Check gates in physical crossing order, not list order, including reverse-facing portals.
    let mut crossings = Vec::new();
    for (i, g) in layout.gates.iter().enumerate() {
        let before = g.direction * (p[g.axis] - g.plane);
        let after = g.direction * (q[g.axis] - g.plane);
        if before < 0.0 && after >= 0.0 {
            let t = (g.plane - p[g.axis]) / (q[g.axis] - p[g.axis]);
            let other = 1 - g.axis;
            let v = p[other] + t * (q[other] - p[other]);
            // Crossing the extended plane outside the portal is ordinary exploration,
            // not a completed gate. Actual walls and enclosure are checked above.
            if v > g.low && v < g.high {
                crossings.push((t, i as u8));
            }
        }
    }
    crossings.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (_, i) in crossings {
        if *gates < i {
            *invalid = true;
        } else if *gates == i {
            *gates += 1;
        }
    }
}

#[test]
fn maze_pickup_proves_arrival_only_after_a_valid_route() {
    let maze = shape_layout(TaskKind::WideTwoTurnMaze).unwrap();
    assert!(maze.reached_goal(2, false, 1.02, true));
    assert!(!maze.reached_goal(2, false, 1.02, false));
    assert!(!maze.reached_goal(1, false, 1.02, true));
    assert!(!maze.reached_goal(2, true, 1.02, true));
    assert!(maze.reached_goal(2, false, 0.75, false));
}

#[test]
fn wide_maze_requires_two_opposite_crossings() {
    let layout = shape_layout(TaskKind::WideTwoTurnMaze).unwrap();
    let check = |route: &[[f32; 2]]| {
        let (mut gates, mut invalid) = (0, false);
        for pair in route.windows(2) {
            score_shape_segment(&layout, &mut gates, &mut invalid, pair[0], pair[1]);
        }
        (gates, invalid)
    };
    assert_eq!(check(&layout.route), (2, false));
    assert_eq!(check(&[[0.0, 0.0], layout.goal]), (0, true));
    assert_eq!(check(&[[4.0, -1.5], [6.0, -1.5]]), (0, true));
}

fn spawn(
    world: &mut HeadlessWorld,
    label: String,
    kind: WorldObjectKind,
    p: Vec3f,
    radius: f32,
    nutrition: f32,
) -> Result<WorldEntityId> {
    world
        .editor_spawn_object(WorldEditorSpawnSpec {
            label,
            kind,
            organism_id: None,
            position: p,
            nutrition,
            hazard_pain: 0.0,
            radius,
            token_id: None,
        })
        .map_err(|e| e.to_string())
}
/// Atomic public scene setup on a clone. No organism pose, physiology, genetics, private state,
/// sampling stream, speech, teacher channel, or learned history is rewritten.
pub(crate) fn configure(
    world: &mut HeadlessWorld,
    actor: OrganismId,
    spec: TaskSpec,
) -> Result<TaskState> {
    spec.validate()?;
    let actor_before = own(world, actor)?;
    let origin = actor_before.position;
    let yaw = actor_before.body_yaw + spec.rotation_radians;
    let sign = if spec.mirror { -1.0 } else { 1.0 };
    let mut staged = world.clone();
    let all = world.object_snapshots();
    let player_held = world.player_held_object();
    let mut relocations = Vec::new();
    let mut held = Vec::new();
    for o in &all {
        let carries = o
            .organism_id
            .is_some_and(|id| all.iter().any(|item| item.carried_by == Some(id)));
        if o.carried_by.is_some() || o.activity_hold || player_held == Some(o.id) || carries {
            held.push(o.id);
            continue;
        }
        if o.organism_id == Some(actor) || o.consumed {
            continue;
        }

        if distance(origin, o.position) <= 10.0
            && o.organism_id.is_none()
            && o.teacher_channel.is_none()
            && o.label != "nursery-teacher"
            && matches!(o.kind, WorldObjectKind::Food | WorldObjectKind::Obstacle)
        {
            let park = position(origin, yaw, -24.0 - (relocations.len() as f32) * 1.5, 12.0);
            staged
                .editor_move_object(o.id, park)
                .map_err(|e| format!("public relocation {}: {e}", o.id.raw()))?;
            staged
                .editor_move_object(o.id, park)
                .map_err(|e| e.to_string())?; // explicit public STOP
            relocations.push(RelocationReceipt{entity:o.id,before:o.position,after:staged.entity(o.id).ok_or("relocation lost object")?.position,reason:"public classroom relocation; object, ownership history and teacher channel retained".into()});
        }
    }
    let mut walls = Vec::new();
    if matches!(
        spec.kind,
        TaskKind::LCorner | TaskKind::TwoTurnMaze | TaskKind::TwoTurnVisibleMaze
    ) {
        let layout = if matches!(
            spec.kind,
            TaskKind::TwoTurnMaze | TaskKind::TwoTurnVisibleMaze
        ) {
            maze_layout(1.0)
        } else {
            wall_layout()
        };
        for (i, p) in layout.iter().enumerate() {
            walls.push(spawn(
                &mut staged,
                format!("retained-navigation-{}-wall-{i}", world.tick().raw()),
                WorldObjectKind::Obstacle,
                position(origin, yaw, p[0], sign * p[1]),
                0.35,
                0.0,
            )?);
        }
    }
    // Append-only experimental task setup; old variants take precisely the old path.
    if let Some(layout) = shape_layout(spec.kind) {
        for (i, p) in layout.walls.iter().enumerate() {
            walls.push(spawn(
                &mut staged,
                format!("retained-navigation-{}-shape-wall-{i}", world.tick().raw()),
                WorldObjectKind::Obstacle,
                position(origin, yaw, p[0], sign * p[1]),
                0.35,
                0.0,
            )?);
        }
    }
    let target_local = if let Some(layout) = shape_layout(spec.kind) {
        layout.goal
    } else if matches!(
        spec.kind,
        TaskKind::TwoTurnMaze | TaskKind::TwoTurnVisibleMaze
    ) {
        [7.5, 0.0]
    } else if spec.kind == TaskKind::LCorner {
        [4.0, 0.0]
    } else {
        [3.0, -1.5 * sign]
    };
    let target = spawn(
        &mut staged,
        format!("retained-navigation-{}-target", world.tick().raw()),
        WorldObjectKind::Food,
        position(
            origin,
            yaw,
            target_local[0],
            if shape_layout(spec.kind).is_some() {
                sign * target_local[1]
            } else {
                target_local[1]
            },
        ),
        0.3,
        0.6,
    )?;
    // Keep original ground-wall and goal identities unchanged. Extra visible
    // layers are public geometry only; the old task remains an independent control.
    if spec.kind == TaskKind::TwoTurnVisibleMaze {
        for (i, p) in maze_layout(1.0).iter().enumerate() {
            for (layer, height) in [0.5_f32, 1.0].into_iter().enumerate() {
                let mut elevated = position(origin, yaw, p[0], sign * p[1]);
                elevated.y += height;
                walls.push(spawn(
                    &mut staged,
                    format!(
                        "retained-navigation-{}-visible-wall-{i}-{layer}",
                        world.tick().raw()
                    ),
                    WorldObjectKind::Obstacle,
                    elevated,
                    0.35,
                    0.0,
                )?);
            }
        }
    }
    let autonomous_controller_seed = if spec.kind == TaskKind::AutonomousPrey {
        let seed = (world.seed()
            ^ world.tick().raw().wrapping_mul(0x9e3779b97f4a7c15)
            ^ target.raw().wrapping_mul(0xd1b54a32d192ed03))
            | 1;
        staged
            .enable_autonomous_critter(target, seed, spec.prey_speed_per_tick, 4.0)
            .map_err(|e| e.to_string())?;
        Some(seed)
    } else {
        None
    };
    if own(&staged, actor)? != actor_before {
        return Err("task setup altered actor".into());
    }
    let minimum = distance(origin, staged.entity(target).ok_or("target")?.position);
    let route_witness = if spec.kind == TaskKind::TwoTurnVisibleMaze {
        let route = [
            [0.0, 0.0],
            [1.24, 2.16],
            [2.76, 2.16],
            [4.24, -2.16],
            [5.76, -2.16],
            target_local,
        ]
        .into_iter()
        .map(|[x, z]| position(origin, yaw, x, sign * z))
        .collect::<Vec<_>>();
        let verified_segments = route
            .windows(2)
            .filter(|p| staged.route_segment_is_clear(p[0], p[1]))
            .count();
        Some(RouteWitness {
            length_m: route.windows(2).map(|p| distance(p[0], p[1])).sum(),
            lane_centres: route,
            verified_segments,
        })
    } else {
        None
    };
    let state = TaskState {
        spec,
        actor,
        target,
        walls,
        relocations,
        preserved_held_entities: held,
        origin,
        goal_position: staged.entity(target).ok_or("target")?.position,
        route_witness,
        geometry_yaw: yaw,
        start_tick: world.tick(),
        last_tick: world.tick(),
        elapsed_ticks: 0,
        food_outcome: FoundationFoodOutcome::new(actor, target),
        first_capture_tick: None,
        held_ticks: 0,
        longest_held_ticks: 0,
        release_count: 0,
        consecutive_held_ticks: 0,
        first_meal_tick: None,
        first_traversal_tick: None,
        path_length: 0.0,
        minimum_target_distance: minimum,
        crossed_wall_outside_span: false,
        maze_gates_completed: 0,
        maze_route_invalid: false,
        last_target_motion: None,
        autonomous_controller_seed,
        previous_actor_position: origin,
        previous_ownership: ownership(&staged, target),
        motion_direction: sign,
    };
    *world = staged;
    Ok(state)
}
fn lateral_step(z: f32, direction: f32, speed: f32) -> (f32, f32) {
    let mut d = direction;
    if z >= 1.5 {
        d = -1.0;
    } else if z <= -1.5 {
        d = 1.0;
    }
    let mut next = z + d * speed;
    if z.abs() <= 1.5 {
        if next > 1.5 {
            next = 3.0 - next;
            d = -1.0;
        } else if next < -1.5 {
            next = -3.0 - next;
            d = 1.0;
        }
    }
    (next, d)
}
/// Call exactly once AFTER each actual native tick, with that tick's sealed patch when captured.
/// Scores the just-finished interval, then moves only the free proxy for the NEXT interval.
/// None means no captured patch (e.g. sleep), not permission to infer a meal from proximity.
pub(crate) fn advance_after_actual_tick(
    world: &mut HeadlessWorld,
    actor: OrganismId,
    state: &mut TaskState,
    patch: Option<&ExperiencePatch>,
) -> Result<TaskObservation> {
    if actor != state.actor
        || world.tick().raw()
            != state
                .last_tick
                .raw()
                .checked_add(1)
                .ok_or("tick overflow")?
    {
        return Err("task requires exactly one actual next world tick".into());
    }
    if let Some(p) = patch {
        if p.header().phase != alife_core::ExperiencePatchPhase::Sealed
            || p.header().organism_id != actor
            || p.header().world_tick != state.last_tick
            || p.outcome().outcome_tick != world.tick()
        {
            return Err("task patch is not this actor/interval".into());
        }
    }
    let a = own(world, actor)?;
    let target = world
        .entity(state.target)
        .ok_or("task target disappeared")?
        .clone();
    let mut next = state.clone();
    next.elapsed_ticks += 1;
    let held_now = target.carried_by == Some(actor) && !target.consumed;
    if held_now {
        next.held_ticks += 1;
        next.consecutive_held_ticks += 1;
        next.longest_held_ticks = next.longest_held_ticks.max(next.consecutive_held_ticks);
    } else {
        next.consecutive_held_ticks = 0;
    }
    // Consumption is a separate outcome, not a release. Counts observed ownership
    // transitions even when a captured decision patch is unavailable.
    if state
        .previous_ownership
        .is_some_and(|p| p.owner == Some(actor) && !p.consumed)
        && !held_now
        && !target.consumed
    {
        next.release_count += 1;
    }
    next.path_length += distance(state.previous_actor_position, a.position);
    next.minimum_target_distance = next
        .minimum_target_distance
        .min(distance(a.position, target.position));
    if let Some(p) = patch {
        next.food_outcome.observe(
            FoodOutcomeObservation {
                organism: actor,
                target: state.target,
                decision_tick: state.last_tick,
                outcome_tick: world.tick(),
                before: state.previous_ownership,
                after: ownership(world, state.target),
            },
            p,
        );
    }
    if next.food_outcome.ordinary_acquisition_events > 0 && next.first_capture_tick.is_none() {
        next.first_capture_tick = Some(world.tick());
    }
    if next.food_outcome.nourished_meal_events > 0 && next.first_meal_tick.is_none() {
        next.first_meal_tick = Some(world.tick());
    }
    let p = local(
        state.origin,
        state.geometry_yaw,
        state.previous_actor_position,
    );
    let q = local(state.origin, state.geometry_yaw, a.position);
    if state.spec.kind == TaskKind::LCorner
        && (p[0] - 1.5) * (q[0] - 1.5) <= 0.0
        && (q[0] - p[0]).abs() > 1e-6
    {
        let z = p[1] + (q[1] - p[1]) * (1.5 - p[0]) / (q[0] - p[0]);
        if z.abs() > 2.05 {
            next.crossed_wall_outside_span = true;
        }
    }
    if state.spec.kind == TaskKind::LCorner
        && next.crossed_wall_outside_span
        && distance(a.position, state.goal_position) <= 0.75
        && next.first_traversal_tick.is_none()
    {
        next.first_traversal_tick = Some(world.tick());
    }
    if matches!(
        state.spec.kind,
        TaskKind::TwoTurnMaze | TaskKind::TwoTurnVisibleMaze
    ) {
        let sign = if state.spec.mirror { -1.0 } else { 1.0 };
        score_maze_segment(
            &mut next.maze_gates_completed,
            &mut next.maze_route_invalid,
            [p[0], sign * p[1]],
            [q[0], sign * q[1]],
        );
        if next.maze_gates_completed == 2
            && !next.maze_route_invalid
            && distance(a.position, state.goal_position) <= 0.75
            && next.first_traversal_tick.is_none()
        {
            next.first_traversal_tick = Some(world.tick());
        }
    }
    if let Some(layout) = shape_layout(state.spec.kind) {
        let sign = if state.spec.mirror { -1.0 } else { 1.0 };
        score_shape_segment(
            &layout,
            &mut next.maze_gates_completed,
            &mut next.maze_route_invalid,
            [p[0], sign * p[1]],
            [q[0], sign * q[1]],
        );
        if next.first_traversal_tick.is_none()
            && layout.reached_goal(
                next.maze_gates_completed,
                next.maze_route_invalid,
                distance(a.position, state.goal_position),
                next.first_capture_tick == Some(world.tick()),
            )
        {
            next.first_traversal_tick = Some(world.tick());
        }
    }
    next.previous_actor_position = a.position;
    next.previous_ownership = ownership(world, state.target);
    next.last_tick = world.tick();
    next.last_target_motion = None;
    let scored = observe(world, actor, &next)?;
    if state.spec.kind == TaskKind::MovingPrey
        && !target.consumed
        && target.carried_by.is_none()
        && !target.activity_hold
        && world.player_held_object() != Some(target.id)
    {
        let p = local(state.origin, state.geometry_yaw, target.position);
        let (z, d) = lateral_step(p[1], state.motion_direction, state.spec.prey_speed_per_tick);
        let requested = position(state.origin, state.geometry_yaw, p[0], z);
        world
            .editor_move_object(target.id, requested)
            .map_err(|e| e.to_string())?;
        let after = world.entity(target.id).ok_or("motion target")?;
        next.motion_direction = d;
        next.last_target_motion = Some(MotionReceipt {
            entity: target.id,
            tick: world.tick(),
            before: target.position,
            after: after.position,
            velocity: after.grounded_physical.velocity,
        });
    }
    let mut result = scored;
    result.target_motion = next.last_target_motion.clone();
    *state = next;
    Ok(result)
}
pub(crate) fn observe(
    world: &HeadlessWorld,
    actor: OrganismId,
    state: &TaskState,
) -> Result<TaskObservation> {
    if actor != state.actor {
        return Err("task actor mismatch".into());
    }
    let a = own(world, actor)?;
    let t = world.entity(state.target).ok_or("task target")?;
    Ok(TaskObservation {
        kind: state.spec.kind,
        tick: world.tick(),
        elapsed_ticks: state.elapsed_ticks,
        target: state.target,
        actor_position: a.position,
        target_position: t.position,
        distance: distance(a.position, t.position),
        goal_distance: distance(a.position, state.goal_position),
        minimum_distance: state.minimum_target_distance,
        path_length: state.path_length,
        captured: state.first_capture_tick.is_some(),
        native_target_consumed: t.consumed,
        food_outcome: state.food_outcome.clone(),
        traversed: state.first_traversal_tick.is_some(),
        maze_gates_completed: state.maze_gates_completed,
        maze_route_invalid: state.maze_route_invalid,
        first_capture_tick: state.first_capture_tick,
        held_ticks: state.held_ticks,
        longest_held_ticks: state.longest_held_ticks,
        release_count: state.release_count,
        first_meal_tick: state.first_meal_tick,
        first_traversal_tick: state.first_traversal_tick,
        target_motion: state.last_target_motion.clone(),
        autonomous_critter: world.autonomous_critter(state.target).cloned(),
    })
}
