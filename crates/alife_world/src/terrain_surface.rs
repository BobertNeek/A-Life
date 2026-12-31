//! Immutable Y-up terrain shared by physical movement and graphical presentation.
//! The baked samples come from the same vertices as the visible near terrain.
use alife_core::{ContractError, Vec3f};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, sync::Arc};

pub(crate) const CELL: f32 = 10.0;

/// Ephemeral canonical triangle interval, shared by legality and contact geometry.
/// No persistence or new terrain ownership convention.
#[derive(Debug, Clone)]
pub(crate) struct GroundedSweepSegment {
    pub(crate) from: f64,
    pub(crate) to: f64,
    pub(crate) start: [f64; 3],
    pub(crate) end: [f64; 3],
    gradient: [f32; 2],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TerrainBinding {
    pub version: u16,
    pub digest: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HeadlessScenarioBuilder, HeadlessWorld};
    use alife_core::{ActionCommand, ActionKind, ActionTarget, Confidence, DurationTicks, Intensity, OrganismId};
    fn command(target: Vec3f) -> ActionCommand {
        ActionCommand::structured(
            OrganismId(1),
            ActionKind::Move.canonical_id(),
            ActionKind::Move,
            ActionTarget::new(None, Some(target)),
            Intensity::new(1.0).unwrap(),
            DurationTicks::new(1),
            Confidence::new(0.9).unwrap(),
            0,
            None,
            None,
            None,
        )
        .unwrap()
    }
    fn world() -> HeadlessWorld {
        let mut world = HeadlessScenarioBuilder::new(17).agent("walker", OrganismId(1), Vec3f::ZERO).build().unwrap();
        world.enable_island_for_new_game().unwrap();
        world
    }
    #[test]
    fn island_triangles_and_vertical_pick_agree() {
        let terrain = crate::island_terrain();
        let s = terrain.surface();
        // Interior samples on both sides of a deliberately non-planar grid cell.
        let fixture = TerrainSurface {
            width: 2,
            depth: 2,
            origin_x: 0.0,
            origin_z: 0.0,
            spacing: 1.0,
            relief: Default::default(),
            flood: Default::default(),
            digest: 0,
            water_level: Some(0.0),
            heights: Arc::new(vec![0.0, 2.0, 4.0, 10.0]),
            obstacles: Arc::new(vec![]),
            cells: Arc::new(HashMap::new()),
        };
        assert_eq!(fixture.height(0.75, 0.25), Some(3.5));
        assert_eq!(fixture.height(0.25, 0.75), Some(4.5));
        assert_eq!(fixture.height_only(0.75, 0.25), Some(3.5));
        assert_eq!(fixture.height_only(0.25, 0.75), Some(4.5));
        for (x, z) in [(32.0, 70.0), (-200.3, -301.7), (190.8, -410.1)] {
            let h = s.height_only(x, z).unwrap();
            assert_eq!(Some(h), s.sample(x, z).map(|p| p.0));
            let hit = s.ray_hit(Vec3f::new(x, 200.0, z), Vec3f::new(0.0, -1.0, 0.0), 300.0).unwrap();
            assert!((hit.y - h).abs() < 0.001);
        }
        assert!(s.height(-501.0, 0.0).is_none());
    }
    #[test]
    fn island_actual_move_updates_authoritative_height_and_displacement() {
        let terrain = crate::island_terrain();
        let s = terrain.surface();
        let mut w = world();
        let id = w.entity_id("walker").unwrap();
        // Find a real sloping, unobstructed portion of the exported surface.
        let (start, end) = (-100..100)
            .flat_map(|z| (-100..100).map(move |x| (x as f32, z as f32)))
            .find_map(|(x, z)| {
                let a = Vec3f::new(x, s.height(x, z)?, z);
                let b = Vec3f::new(x + 0.3, s.height(x + 0.3, z)?, z);
                (s.walkable(x, z) && s.resolve_move(a, b).is_some() && (a.y - b.y).abs() > 0.01).then_some((a, b))
            })
            .expect("walkable hillside");
        w.editor_move_object(id, start).unwrap();
        let result = w.apply_command(&command(end)).unwrap();
        assert!(result.execution.succeeded);
        let actual = w.entity(id).unwrap().position;
        assert!((actual.y - s.height(actual.x, actual.z).unwrap()).abs() < 0.0001);
        assert!((actual.y - start.y).abs() > 0.005);
        assert!((result.execution.physical.displacement.y - (actual.y - start.y)).abs() < 0.0001);
    }
    #[test]
    fn island_sweep_rejects_thin_obstacle_and_water_and_steep_ground() {
        let mut s = TerrainSurface {
            width: 2,
            depth: 2,
            origin_x: 0.0,
            origin_z: 0.0,
            spacing: 10.0,
            relief: Default::default(),
            flood: Default::default(),
            digest: 0,
            water_level: Some(0.0),
            heights: Arc::new(vec![1.0; 4]),
            obstacles: Arc::new(vec![[4.95, 0.0, 5.05, 10.0, 1.0, 4.0]]),
            cells: Arc::new(HashMap::from([((0, 0), vec![0])])),
        };
        assert!(s.walkable(1.0, 1.0) && s.walkable(9.0, 1.0));
        assert!(s.resolve_move(Vec3f::new(1.0, 1.0, 1.0), Vec3f::new(9.0, 1.0, 1.0)).is_none());
        s.obstacles = Default::default();
        s.cells = Default::default();
        s.heights = Arc::new(vec![-1.0; 4]);
        assert!(!s.walkable(1.0, 1.0));
        s.heights = Arc::new(vec![1.0, 15.0, 1.0, 15.0]);
        assert!(!s.walkable(1.0, 1.0));
    }
}

impl TerrainBinding {
    /// Check the identity format. `WorldTerrain::restore` also verifies its data.
    pub fn validate(self) -> alife_core::ContractResult<()> {
        alife_core::reject_if(self.version != 2 || self.digest == 0, ContractError::InvalidId)
    }
}

#[derive(Debug, Clone)]
pub struct TerrainSurface {
    pub width: usize,
    pub depth: usize,
    pub origin_x: f32,
    pub origin_z: f32,
    pub spacing: f32,
    pub digest: u64,
    pub(crate) relief: Arc<crate::shaping::Relief>,
    pub(crate) flood: Arc<crate::shaping::Water>,
    // Installing relief or water may fork the surface while an older frame still owns it.
    // Share the immutable bake across those versions, keeping snapshots independently owned.
    pub(crate) heights: Arc<Vec<f32>>,
    pub(crate) obstacles: Arc<Vec<[f32; 6]>>,
    pub(crate) cells: Arc<HashMap<(i32, i32), Vec<usize>>>,
    pub(crate) water_level: Option<f32>,
}

impl TerrainSurface {
    /// Fast height-only query matching `sample(x, z).map(|p| p.0)` bit-for-bit
    /// without computing surface normal/gradient divisions.
    pub fn height_only(&self, x: f32, z: f32) -> Option<f32> {
        let ground = self.shaped_height_only(x, z)?;
        Some(self.bridge_deck_height(x, z).filter(|&y| y > ground).unwrap_or(ground))
    }
    pub fn height(&self, x: f32, z: f32) -> Option<f32> {
        self.height_only(x, z)
    }
    /// Height and surface gradient on the exact near-mesh triangle diagonal.
    pub fn sample(&self, x: f32, z: f32) -> Option<(f32, [f32; 2])> {
        let ground = self.shaped_sample(x, z)?;
        Some(self.bridge_deck(x, z).filter(|(y, _)| *y > ground.0).unwrap_or(ground))
    }
    /// Bare heightfield, including the river bed under the authored deck.
    pub fn bed_height(&self, x: f32, z: f32) -> Option<f32> {
        self.shaped_height_only(x, z)
    }
    fn grid_uv(&self, x: f32, z: f32) -> Option<(f32, f32)> {
        let max_u = (self.width - 1) as f32;
        let max_v = (self.depth - 1) as f32;
        if !x.is_finite()
            || !z.is_finite()
            || x < self.origin_x
            || z < self.origin_z
            || x > self.origin_x + max_u * self.spacing
            || z > self.origin_z + max_v * self.spacing
        {
            return None;
        }
        Some((
            ((x - self.origin_x) / self.spacing).clamp(0.0, max_u),
            ((z - self.origin_z) / self.spacing).clamp(0.0, max_v),
        ))
    }
    pub(crate) fn base_height_only(&self, x: f32, z: f32) -> Option<f32> {
        let (u, v) = self.grid_uv(x, z)?;
        Some(self.sample_grid_height(u, v))
    }
    pub(crate) fn base_sample(&self, x: f32, z: f32) -> Option<(f32, [f32; 2])> {
        let (u, v) = self.grid_uv(x, z)?;
        Some(self.sample_grid(u, v))
    }
    pub(crate) fn has_sanctuary_bridge(&self) -> bool {
        self.digest == crate::island::ISLAND_V2_DIGEST
    }
    fn bridge_deck_height(&self, x: f32, z: f32) -> Option<f32> {
        if self.relief.replace_bridge {
            return self.relief.bridges.iter().filter_map(|span| span.deck_height(self, x, z)).max_by(f32::total_cmp);
        }
        let [cx, cz] = crate::sanctuary::BRIDGE_XZ;
        if !self.has_sanctuary_bridge() || (x - cx).abs() > 11.0001 || (z - cz).abs() > 1.1501 {
            return None;
        }
        let west = self.bed_height(cx - 11., z)?;
        let east = self.bed_height(cx + 11., z)?;
        let t = ((x - cx + 11.) / 22.).clamp(0., 1.);
        Some((1. - t) * west + t * east + 0.055 + 2.78 * t * (1. - t))
    }
    fn bridge_deck(&self, x: f32, z: f32) -> Option<(f32, [f32; 2])> {
        if self.relief.replace_bridge {
            return self
                .relief
                .bridges
                .iter()
                .filter_map(|span| span.deck(self, x, z))
                .max_by(|a, b| a.0.total_cmp(&b.0));
        }
        let [cx, cz] = crate::sanctuary::BRIDGE_XZ;
        if !self.has_sanctuary_bridge() || (x - cx).abs() > 11.0001 || (z - cz).abs() > 1.1501 {
            return None;
        }
        let (west, gw) = self.shaped_sample(cx - 11., z)?;
        let (east, ge) = self.shaped_sample(cx + 11., z)?;
        let t = ((x - cx + 11.) / 22.).clamp(0., 1.);
        Some((
            (1. - t) * west + t * east + 0.055 + 2.78 * t * (1. - t),
            [(east - west + 2.78 * (1. - 2. * t)) / 22., (1. - t) * gw[1] + t * ge[1]],
        ))
    }
    #[inline]
    fn sample_grid_height(&self, u: f32, v: f32) -> f32 {
        let i = (u.floor() as usize).min(self.width - 2);
        let j = (v.floor() as usize).min(self.depth - 2);
        let (u, v) = (u - i as f32, v - j as f32);
        let k = j * self.width + i;
        let (a, b, c, d) =
            (self.heights[k], self.heights[k + 1], self.heights[k + self.width + 1], self.heights[k + self.width]);
        if v >= u {
            a * (1.0 - v) + d * (v - u) + c * u
        } else {
            a * (1.0 - u) + b * (u - v) + c * v
        }
    }
    fn sample_grid(&self, u: f32, v: f32) -> (f32, [f32; 2]) {
        let i = (u.floor() as usize).min(self.width - 2);
        let j = (v.floor() as usize).min(self.depth - 2);
        let (u, v) = (u - i as f32, v - j as f32);
        let k = j * self.width + i;
        let (a, b, c, d) =
            (self.heights[k], self.heights[k + 1], self.heights[k + self.width + 1], self.heights[k + self.width]);
        if v >= u {
            (a * (1.0 - v) + d * (v - u) + c * u, [(c - d) / self.spacing, (d - a) / self.spacing])
        } else {
            (a * (1.0 - u) + b * (u - v) + c * v, [(b - a) / self.spacing, (c - b) / self.spacing])
        }
    }
    fn obstacle_cell_range(&self, min_x: f32, max_x: f32, min_z: f32, max_z: f32) -> Option<(i32, i32, i32, i32, i64)> {
        if !min_x.is_finite() || !max_x.is_finite() || !min_z.is_finite() || !max_z.is_finite() || self.cells.is_empty()
        {
            return None;
        }
        let (cx0, cx1) = ((min_x / CELL).floor() as i32, (max_x / CELL).floor() as i32);
        let (cz0, cz1) = ((min_z / CELL).floor() as i32, (max_z / CELL).floor() as i32);
        let span = (i64::from(cx1) - i64::from(cx0) + 1).saturating_mul(i64::from(cz1) - i64::from(cz0) + 1);
        (span > 0 && span <= 64).then_some((cx0, cx1, cz0, cz1, span))
    }
    pub fn obstacle_at(&self, x: f32, z: f32, radius: f32) -> bool {
        // Search every cell touched by this body's clearance, not a baked radius.
        let min_x = ((x - radius) / CELL).floor() as i32;
        let max_x = ((x + radius) / CELL).floor() as i32;
        let min_z = ((z - radius) / CELL).floor() as i32;
        let max_z = ((z + radius) / CELL).floor() as i32;
        (min_z..=max_z).any(|cz| {
            (min_x..=max_x).any(|cx| {
                self.cells.get(&(cx, cz)).is_some_and(|rows| {
                    rows.iter().any(|i| {
                        let b = self.obstacles[*i];
                        let dx = (b[0] - x).max(0.0).max(x - b[2]);
                        let dz = (b[1] - z).max(0.0).max(z - b[3]);
                        dx * dx + dz * dz <= radius * radius
                    })
                })
            })
        })
    }
    pub(crate) fn collect_obstacles_in_aabb(
        &self,
        min_x: f32,
        max_x: f32,
        min_z: f32,
        max_z: f32,
        out: &mut Vec<[f32; 6]>,
    ) {
        out.clear();
        if self.obstacles.is_empty() {
            return;
        }
        let overlaps = |b: [f32; 6]| b[2] >= min_x && b[0] <= max_x && b[3] >= min_z && b[1] <= max_z;
        let Some((cx0, cx1, cz0, cz1, span)) = self.obstacle_cell_range(min_x, max_x, min_z, max_z) else {
            out.extend(self.obstacles.iter().copied().filter(|&b| overlaps(b)));
            return;
        };
        if span == 1 {
            if let Some(rows) = self.cells.get(&(cx0, cz0)) {
                out.extend(rows.iter().map(|&i| self.obstacles[i]).filter(|&b| overlaps(b)));
            }
            return;
        }
        let mut indices = Vec::new();
        for cz in cz0..=cz1 {
            for cx in cx0..=cx1 {
                if let Some(rows) = self.cells.get(&(cx, cz)) {
                    indices.extend_from_slice(rows);
                }
            }
        }
        indices.sort_unstable();
        indices.dedup();
        out.extend(indices.into_iter().map(|i| self.obstacles[i]).filter(|&b| overlaps(b)));
    }
    pub(crate) fn any_obstacle_in_aabb_matching(
        &self,
        min_x: f32,
        max_x: f32,
        min_z: f32,
        max_z: f32,
        mut predicate: impl FnMut([f32; 6]) -> bool,
    ) -> bool {
        if self.obstacles.is_empty() {
            return false;
        }
        let overlaps = |b: [f32; 6]| b[2] >= min_x && b[0] <= max_x && b[3] >= min_z && b[1] <= max_z;
        let Some((cx0, cx1, cz0, cz1, _)) = self.obstacle_cell_range(min_x, max_x, min_z, max_z) else {
            return self.obstacles.iter().copied().any(|b| overlaps(b) && predicate(b));
        };
        for cz in cz0..=cz1 {
            for cx in cx0..=cx1 {
                if let Some(rows) = self.cells.get(&(cx, cz)) {
                    if rows.iter().map(|&i| self.obstacles[i]).any(|b| overlaps(b) && predicate(b)) {
                        return true;
                    }
                }
            }
        }
        false
    }
    pub fn walkable(&self, x: f32, z: f32) -> bool {
        self.walkable_with(x, z, crate::LocomotionLimits::default())
    }
    pub fn walkable_with(&self, x: f32, z: f32, limits: crate::LocomotionLimits) -> bool {
        if limits.validate().is_err() {
            return false;
        }
        self.sample(x, z).is_some_and(|(h, g)| {
            self.water_level.is_none_or(|water| h >= water - limits.max_wading_depth)
                && (self.flood.depth.is_empty()
                    || self.water_height_at(x, z).is_none_or(|water| h >= water - limits.max_wading_depth))
                && g[0].hypot(g[1]) <= limits.max_slope
                && !self.obstacle_at(x, z, limits.body_radius)
        })
    }
    /// Sweep the full move so a fast step cannot jump across a rock or water edge.
    pub fn resolve_move(&self, start: Vec3f, end: Vec3f) -> Option<Vec3f> {
        self.resolve_move_with(start, end, crate::LocomotionLimits::default())
    }
    pub fn resolve_move_with(&self, start: Vec3f, end: Vec3f, limits: crate::LocomotionLimits) -> Option<Vec3f> {
        let distance = (end.x - start.x).hypot(end.z - start.z);
        if !distance.is_finite() || distance > 64.0 || limits.validate().is_err() {
            return None;
        }
        self.validate_terrain_sweep(start, end, limits)?;
        let step = 0.15_f32.min(limits.body_radius.max(0.001));
        let steps = (distance / step).ceil().max(1.0) as usize;
        for i in 1..=steps {
            let t = i as f32 / steps as f32;
            if !self.walkable_with(start.x + (end.x - start.x) * t, start.z + (end.z - start.z) * t, limits) {
                return None;
            }
        }
        Some(Vec3f::new(end.x, self.height(end.x, end.z)?, end.z))
    }
    fn validate_terrain_sweep(&self, start: Vec3f, end: Vec3f, limits: crate::LocomotionLimits) -> Option<()> {
        let water_floor = self.water_level.map(|water| f64::from(water - limits.max_wading_depth));
        let mut last_y: Option<f64> = None;
        for segment in self.grounded_sweep_segments(start, end)? {
            if (self.has_sanctuary_bridge() || !self.relief.bridges.is_empty())
                && last_y.is_some_and(|y| (y - segment.start[1]).abs() > 0.30)
            {
                return None;
            }
            last_y = Some(segment.end[1]);
            if segment.gradient[0].hypot(segment.gradient[1]) > limits.max_slope {
                return None;
            }
            if water_floor.is_some_and(|floor| segment.start[1] < floor || segment.end[1] < floor) {
                return None;
            }
        }
        Some(())
    }

    /// Exact X/Z/diagonal cuts and f32 grid ownership used by terrain validation.
    /// This supplies geometry; callers must retain full physical legality checks.
    pub(crate) fn grounded_sweep_segments(&self, start: Vec3f, end: Vec3f) -> Option<Vec<GroundedSweepSegment>> {
        // Public surface dimensions can be changed independently of the baked
        // samples. Fail closed before indexing malformed geometry.
        if self.width < 2
            || self.depth < 2
            || self.width.checked_mul(self.depth)? != self.heights.len()
            || !self.spacing.is_finite()
            || self.spacing <= 0.0
            || !self.origin_x.is_finite()
            || !self.origin_z.is_finite()
            || self.origin_x + self.spacing <= self.origin_x
            || self.origin_z + self.spacing <= self.origin_z
            || !(self.origin_x + (self.width - 1) as f32 * self.spacing).is_finite()
            || !(self.origin_z + (self.depth - 1) as f32 * self.spacing).is_finite()
        {
            return None;
        }
        self.sample(start.x, start.z)?;
        self.sample(end.x, end.z)?;
        // Canonicalize endpoints exactly as sample() does before widening for
        // traversal. Re-dividing in f64 changes ownership of rounded mesh edges
        // (for example, x=0.5 on a 0.1-spaced grid).
        let grid = |p: Vec3f| {
            [
                f64::from(((p.x - self.origin_x) / self.spacing).clamp(0.0, (self.width - 1) as f32)),
                f64::from(((p.z - self.origin_z) / self.spacing).clamp(0.0, (self.depth - 1) as f32)),
            ]
        };
        let a = grid(start);
        let b = grid(end);
        let delta = [b[0] - a[0], b[1] - a[1]];
        let diagonal = [a[0] - a[1], b[0] - b[1]];
        // Work is proportional to crossed boundaries, never the whole map.
        // Match the old sweep's order of maximum work (64 m / 0.001 m).
        // An excessive imported-grid traversal is rejected, not undersampled.
        const MAX_CUTS: usize = 64_000;
        let mut cuts = vec![0.0, 1.0];
        for (from, to) in [(a[0], b[0]), (a[1], b[1]), (diagonal[0], diagonal[1])] {
            if from == to {
                continue;
            }
            let refinement =
                if self.relief.heights.is_empty() && self.flood.depth.is_empty() && !self.relief.replace_bridge {
                    1.
                } else {
                    8.
                };
            let (from, to) = (from * refinement, to * refinement);
            let first = from.min(to).floor() + 1.0;
            let last = from.max(to).ceil() - 1.0;
            let count = (last - first + 1.0).max(0.0);
            if !count.is_finite() || count > (MAX_CUTS - cuts.len()) as f64 {
                return None;
            }
            for i in 0..count as usize {
                let t = (first + i as f64 - from) / (to - from);
                if t > 0.0 && t < 1.0 {
                    cuts.push(t);
                }
            }
        }
        if self.relief.replace_bridge {
            for span in &self.relief.bridges {
                let (sin, cos) = span.yaw.sin_cos();
                let half = span.length * 0.5;
                let project = |p: Vec3f| {
                    let (dx, dz) = (p.x - span.center[0], p.z - span.center[1]);
                    (dx * cos - dz * sin, dx * sin + dz * cos)
                };
                let (u0, v0) = project(start);
                let (u1, v1) = project(end);
                if u0.max(u1) >= -half - 1e-4
                    && u0.min(u1) <= half + 1e-4
                    && v0.max(v1) >= -1.1501
                    && v0.min(v1) <= 1.1501
                {
                    for (from, to, edge) in [(u0, u1, -half), (u0, u1, half), (v0, v1, -1.15), (v0, v1, 1.15)] {
                        let denom = f64::from(to - from);
                        if denom.abs() > 1e-12 {
                            let t = f64::from(edge - from) / denom;
                            if t > 0. && t < 1. {
                                cuts.push(t);
                            }
                        }
                    }
                }
            }
        } else {
            let [x, z] = crate::sanctuary::BRIDGE_XZ;
            if self.has_sanctuary_bridge()
                && start.x.max(end.x) >= x - 11.
                && start.x.min(end.x) <= x + 11.
                && start.z.max(end.z) >= z - 1.15
                && start.z.min(end.z) <= z + 1.15
            {
                for (from, to, edge) in [
                    (start.x, end.x, x - 11.),
                    (start.x, end.x, x + 11.),
                    (start.z, end.z, z - 1.15),
                    (start.z, end.z, z + 1.15),
                ] {
                    let t = f64::from(edge - from) / f64::from(to - from);
                    if t > 0. && t < 1. {
                        cuts.push(t);
                    }
                }
            }
        }
        cuts.sort_by(f64::total_cmp);
        // Do not merge merely nearby cuts: they may enclose a thin bad triangle.
        cuts.dedup();
        let mut segments = Vec::with_capacity(cuts.len().saturating_sub(1));
        for interval in cuts.windows(2) {
            let middle = (interval[0] + interval[1]) * 0.5;
            let u = a[0] + delta[0] * middle;
            let v = a[1] + delta[1] * middle;
            let i = (u.floor() as usize).min(self.width - 2);
            let j = (v.floor() as usize).min(self.depth - 2);
            let k = j * self.width + i;
            let (h0, h1, h2, h3) =
                (self.heights[k], self.heights[k + 1], self.heights[k + self.width + 1], self.heights[k + self.width]);
            // sample_grid's v >= u diagonal, with its exact f32 slope rule.
            // Interpolate u-v directly so a path on a translated diagonal
            // stays on it even when u and v round differently at the midpoint.
            let side = (diagonal[1] - diagonal[0]).mul_add(middle, diagonal[0]);
            let (du, dv, gradient) = if side <= i as f64 - j as f64 {
                (
                    f64::from(h2) - f64::from(h3),
                    f64::from(h3) - f64::from(h0),
                    [(h2 - h3) / self.spacing, (h3 - h0) / self.spacing],
                )
            } else {
                (
                    f64::from(h1) - f64::from(h0),
                    f64::from(h2) - f64::from(h1),
                    [(h1 - h0) / self.spacing, (h2 - h1) / self.spacing],
                )
            };
            let position = |t: f64| {
                let u = (a[0] + delta[0] * t - i as f64).clamp(0.0, 1.0);
                let v = (a[1] + delta[1] * t - j as f64).clamp(0.0, 1.0);
                [
                    f64::from(start.x) + (f64::from(end.x) - f64::from(start.x)) * t,
                    f64::from(h0) + du * u + dv * v,
                    f64::from(start.z) + (f64::from(end.z) - f64::from(start.z)) * t,
                ]
            };
            let mut from = position(interval[0]);
            let mut to = position(interval[1]);
            let mid = position(middle);
            if !self.relief.heights.is_empty() || self.relief.replace_bridge {
                for endpoint in [&mut from, &mut to] {
                    endpoint[1] = self.height_only(endpoint[0] as f32, endpoint[2] as f32)? as f64;
                }
                let gradient = self.sample(mid[0] as f32, mid[2] as f32)?.1;
                segments.push(GroundedSweepSegment {
                    from: interval[0],
                    to: interval[1],
                    start: from,
                    end: to,
                    gradient,
                });
                continue;
            }
            let gradient = if let Some((_, grade)) =
                self.bridge_deck(mid[0] as f32, mid[2] as f32).filter(|(y, _)| f64::from(*y) > mid[1])
            {
                for endpoint in [&mut from, &mut to] {
                    if let Some(height) = self.bridge_deck_height(endpoint[0] as f32, endpoint[2] as f32) {
                        endpoint[1] = endpoint[1].max(f64::from(height));
                    }
                }
                grade
            } else {
                gradient
            };
            segments.push(GroundedSweepSegment { from: interval[0], to: interval[1], start: from, end: to, gradient });
        }
        Some(segments)
    }
    pub fn ray_hit(&self, origin: Vec3f, direction: Vec3f, max_distance: f32) -> Option<Vec3f> {
        if origin.validate().is_err()
            || direction.validate().is_err()
            || !max_distance.is_finite()
            || max_distance <= 0.0
        {
            return None;
        }
        // Clip against the horizontal sample bounds before intersecting. A distant
        // overview camera must honor its requested ray range, not a 2 km cap.
        let mut enter: f32 = 0.0;
        let mut exit = max_distance;
        let max_x = self.origin_x + (self.width - 1) as f32 * self.spacing;
        let max_z = self.origin_z + (self.depth - 1) as f32 * self.spacing;
        for (o, d, lo, hi) in
            [(origin.x, direction.x, self.origin_x, max_x), (origin.z, direction.z, self.origin_z, max_z)]
        {
            if d == 0.0 {
                if o < lo || o > hi {
                    return None;
                }
            } else {
                let a = (lo - o) / d;
                let b = (hi - o) / d;
                enter = enter.max(a.min(b));
                exit = exit.min(a.max(b));
            }
        }
        if exit < enter {
            return None;
        }
        let point = |t: f32| {
            Vec3f::new(
                (origin.x + direction.x * t).clamp(self.origin_x, max_x),
                origin.y + direction.y * t,
                (origin.z + direction.z * t).clamp(self.origin_z, max_z),
            )
        };
        // The height gap is linear between grid edges and triangle diagonals.
        // Sampling every such boundary cannot jump over a narrow ridge.
        let mut cuts = vec![enter, exit];
        for (o, d, first, count) in [
            (origin.x - self.origin_x, direction.x, 1.0, self.width - 2),
            (origin.z - self.origin_z, direction.z, 1.0, self.depth - 2),
            (
                (origin.x - self.origin_x) - (origin.z - self.origin_z),
                direction.x - direction.z,
                -((self.depth - 2) as f32),
                self.width + self.depth - 3,
            ),
        ] {
            if d == 0.0 {
                continue;
            }
            for i in 0..count {
                let t = ((first + i as f32) * self.spacing - o) / d;
                if t > enter && t < exit {
                    cuts.push(t);
                }
            }
        }
        if !self.relief.heights.is_empty() || self.relief.replace_bridge {
            for (o, d) in
                [(origin.x, direction.x), (origin.z, direction.z), (origin.x - origin.z, direction.x - direction.z)]
            {
                if d.abs() < 1e-8 {
                    continue;
                }
                let step = crate::shaping::STEP;
                let (a, b) = ((o + d * enter) / step, (o + d * exit) / step);
                for i in a.min(b).ceil() as i32..=a.max(b).floor() as i32 {
                    let t = (i as f32 * step - o) / d;
                    if t > enter && t < exit {
                        cuts.push(t);
                    }
                }
            }
        }
        cuts.sort_by(f32::total_cmp);
        cuts.dedup();
        let mut previous = None;
        for t in cuts {
            let p = point(t);
            p.validate().ok()?;
            // Slab-boundary rounding must not reject a valid clipped endpoint.
            let u = ((p.x - self.origin_x) / self.spacing).clamp(0.0, (self.width - 1) as f32);
            let v = ((p.z - self.origin_z) / self.spacing).clamp(0.0, (self.depth - 1) as f32);
            let h = if self.relief.heights.is_empty() && !self.relief.replace_bridge {
                self.sample_grid_height(u, v)
            } else {
                self.height_only(p.x, p.z)?
            };
            let gap = f64::from(p.y) - f64::from(h);
            if gap <= 0.0 {
                if let Some((before, above)) = previous {
                    return Some(point(before + (t - before) * (above / (above - gap)) as f32));
                }
                return Some(Vec3f::new(p.x, h, p.z));
            }
            previous = Some((t, gap));
        }
        None
    }
}
