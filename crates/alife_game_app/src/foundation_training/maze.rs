//! Layout-aware planning stays private; the demonstrator moves physically.
use alife_core::{ActionCandidate, CandidateActionFamily as Fam, PerceptionFrame, Vec3f, WorldEntityId};
use alife_world::{HeadlessActionIds as Id, HeadlessWorld, WorldEditorSpawnSpec, WorldObjectKind};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

type Cell = (i32, i32);

#[derive(Default)]
pub(super) struct MazeTeacher {
    pub route: Vec<Vec3f>,
    next: usize,
    centered: bool,
}

impl MazeTeacher {
    pub fn choose<'a>(&mut self, f: &'a PerceptionFrame, food: WorldEntityId) -> Option<&'a ActionCandidate> {
        let act = |id| f.candidates().iter().find(|c| c.action_id == id);
        if !self.centered {
            self.centered = true;
            return act(Id::LOOK_CENTER);
        }
        let pos = f.body().pose.translation;
        while self.route.get(self.next).is_some_and(|t| (pos.x - t.x).hypot(pos.z - t.z) <= 0.22) {
            self.next += 1;
        }
        if let Some(t) = self.route.get(self.next) {
            let err = super::wrap_angle((t.z - pos.z).atan2(t.x - pos.x) - super::frame_yaw(f));
            return act(super::steer_action(err, 0.18));
        }
        let by = |fam| f.candidates().iter().find(|c| c.target.entity == Some(food) && c.family == fam);
        by(Fam::Ingest).or_else(|| by(Fam::Approach)).or_else(|| act(Id::LOOK_CENTER))
    }
}

pub(super) struct MazeLayout {
    pub walls: Vec<(WorldEntityId, Vec3f)>,
    pub demonstration_route: Vec<Vec3f>,
}

fn neighbors((x, z): Cell) -> [Cell; 4] {
    [(x + 1, z), (x - 1, z), (x, z + 1), (x, z - 1)]
}

fn path(open: &BTreeSet<Cell>, start: Cell, goal: Cell) -> Vec<Cell> {
    let (mut parent, mut q) = (BTreeMap::from([(start, start)]), VecDeque::from([start]));
    while let Some(c) = q.pop_front() {
        if c == goal {
            break;
        }
        for n in neighbors(c) {
            if open.contains(&n) && !parent.contains_key(&n) {
                parent.insert(n, c);
                q.push_back(n);
            }
        }
    }
    let mut res = vec![goal];
    while *res.last().unwrap() != start {
        res.push(parent[res.last().unwrap()]);
    }
    res.reverse();
    res
}

fn layout(seed: u64, rooms: i32) -> (BTreeSet<Cell>, Vec<Cell>) {
    let mut rng = seed ^ 0x6d617a65;
    let mut vis = BTreeSet::from([(0, 0)]);
    let (mut open, mut fr) = (vis.clone(), vec![(0, 0)]);
    while !fr.is_empty() {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let i = if seed & 1 == 0 { fr.len() - 1 } else { (rng as usize) % fr.len() };
        let c = fr[i];
        let ch: Vec<_> = neighbors((c.0 / 2, c.1 / 2))
            .into_iter()
            .map(|(x, z)| (2 * x, 2 * z))
            .filter(|&(x, z)| (0..2 * rooms).contains(&x) && (0..2 * rooms).contains(&z) && !vis.contains(&(x, z)))
            .collect();
        if ch.is_empty() {
            fr.remove(i);
            continue;
        }
        let n = ch[((rng >> 32) as usize) % ch.len()];
        vis.insert(n);
        open.insert(n);
        open.insert(((c.0 + n.0) / 2, (c.1 + n.1) / 2));
        fr.push(n);
    }
    let goal = (2, 0);
    let mut leaves: Vec<_> = vis
        .iter()
        .copied()
        .filter(|&c| c != (0, 0) && c != goal && neighbors(c).iter().filter(|n| open.contains(n)).count() == 1)
        .collect();
    leaves.sort_by_key(|&(x, z)| super::scenario_random(seed, (x + z * 17 + 41) as u64).to_bits());
    let mut route = Vec::new();
    for leaf in leaves.into_iter().take(2) {
        route.extend(path(&open, (0, 0), leaf).into_iter().skip(1));
        route.extend(path(&open, leaf, (0, 0)).into_iter().skip(1));
    }
    route.extend(path(&open, (0, 0), goal).into_iter().skip(1));
    (open, route)
}

pub(super) fn configure(w: &mut HeadlessWorld, seed: u64, o: Vec3f, food: WorldEntityId) -> super::Result<MazeLayout> {
    let stage = std::env::var("ALIFE_TRAINING_STAGE").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
    let rooms = if stage >= 1 { 3 } else { 2 };
    let (open, route) = layout(seed, rooms);
    let axis = (super::scenario_random(seed, 21) - 0.5) * 120.0_f32.to_radians();
    let cell = 2.6 + 0.4 * super::scenario_random(seed, 22);
    let side = if seed & 8 == 0 { 1.0 } else { -1.0 };
    let pos = |(x, z): Cell| {
        Vec3f::new(
            o.x + cell * (x as f32 * axis.cos() - z as f32 * side * axis.sin()),
            o.y,
            o.z + cell * (x as f32 * axis.sin() + z as f32 * side * axis.cos()),
        )
    };
    let ok = !route.is_empty() && route.windows(2).all(|p| (p[0].0 - p[1].0).abs() + (p[0].1 - p[1].1).abs() == 1);
    super::chk(ok, "disconnected maze route")?;
    super::move_scenario_object(w, food, pos((2, 0)))?;
    let mut walls = Vec::new();
    for x in -1..2 * rooms {
        for z in -1..2 * rooms {
            if !open.contains(&(x, z)) {
                let spec = WorldEditorSpawnSpec {
                    label: format!("maze-wall-{x}-{z}"),
                    kind: WorldObjectKind::Obstacle,
                    organism_id: None,
                    position: Vec3f::new(o.x + 100.0 + x as f32 * 4.0, o.y, o.z + 100.0 + z as f32 * 4.0),
                    nutrition: 0.0,
                    hazard_pain: 0.0,
                    radius: cell * 0.49,
                    token_id: None,
                };
                walls.push((w.editor_spawn_object(spec)?, pos((x, z))));
            }
        }
    }
    Ok(MazeLayout { walls, demonstration_route: route.into_iter().map(pos).collect() })
}
