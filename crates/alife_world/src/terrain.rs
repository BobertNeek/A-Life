//! World-owned heightfields. Geometry is immutable and shared; movement limits
//! describe the body, not the map or the neural policy.
use crate::terrain_surface::CELL;
use crate::{TerrainBinding, TerrainSurface};
use alife_core::{ScaffoldContractError, Vec3f};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, sync::Arc};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TerrainData {
    pub width: usize,
    pub depth: usize,
    pub origin_x: f32,
    pub origin_z: f32,
    pub spacing: f32,
    pub heights: Vec<f32>,
    /// Solid obstacle bounds: min x/z, max x/z, min/max height.
    pub obstacles: Vec<[f32; 6]>,
    pub water_level: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LocomotionLimits {
    pub body_radius: f32,
    /// Maximum rise/run, not degrees.
    pub max_slope: f32,
    pub max_wading_depth: f32,
}
impl Default for LocomotionLimits {
    fn default() -> Self {
        Self { body_radius: 0.2, max_slope: 0.85, max_wading_depth: 0.6 }
    }
}
impl LocomotionLimits {
    pub fn validate(self) -> Result<(), ScaffoldContractError> {
        if [self.body_radius, self.max_slope, self.max_wading_depth].into_iter().any(|v| !v.is_finite() || v < 0.0)
            || self.body_radius > 64.0
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TerrainState {
    pub data: TerrainData,
    pub locomotion: LocomotionLimits,
}

#[derive(Debug, Clone)]
pub struct WorldTerrain {
    pub(crate) surface: Arc<TerrainSurface>,
    binding: TerrainBinding,
    limits: LocomotionLimits,
}

impl TerrainSurface {
    fn matches_data_bits(&self, data: &TerrainData) -> bool {
        self.width == data.width
            && self.depth == data.depth
            && self.origin_x.to_bits() == data.origin_x.to_bits()
            && self.origin_z.to_bits() == data.origin_z.to_bits()
            && self.spacing.to_bits() == data.spacing.to_bits()
            && self.water_level.map(f32::to_bits) == data.water_level.map(f32::to_bits)
            && self.heights.iter().map(|height| height.to_bits()).eq(data.heights.iter().map(|height| height.to_bits()))
            && self
                .obstacles
                .iter()
                .map(|bounds| bounds.map(f32::to_bits))
                .eq(data.obstacles.iter().map(|bounds| bounds.map(f32::to_bits)))
    }
    pub fn from_data(data: TerrainData) -> Result<Self, ScaffoldContractError> {
        let invalid = || ScaffoldContractError::InvalidId;
        let count = data.width.checked_mul(data.depth).ok_or_else(invalid)?;
        if data.width < 2
            || data.depth < 2
            || count != data.heights.len()
            || !data.spacing.is_finite()
            || data.spacing <= 0.0
            || !data.origin_x.is_finite()
            || !data.origin_z.is_finite()
            || data.origin_x + data.spacing <= data.origin_x
            || data.origin_z + data.spacing <= data.origin_z
            || !(data.origin_x + (data.width - 1) as f32 * data.spacing).is_finite()
            || !(data.origin_z + (data.depth - 1) as f32 * data.spacing).is_finite()
            || data.heights.iter().any(|h| !h.is_finite())
            || data.water_level.is_some_and(|v| !v.is_finite())
            || data
                .obstacles
                .iter()
                .any(|b| b.iter().any(|v| !v.is_finite()) || b[0] >= b[2] || b[1] >= b[3] || b[4] >= b[5])
        {
            return Err(invalid());
        }
        let mut hasher = crate::persistence::Fnv1aWriter::new();
        serde_json::to_writer(&mut hasher, &data).map_err(|_| invalid())?;
        let mut cells: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
        for (i, b) in data.obstacles.iter().enumerate() {
            let (x0, x1, z0, z1) = (
                (b[0] / CELL).floor() as i32,
                (b[2] / CELL).floor() as i32,
                (b[1] / CELL).floor() as i32,
                (b[3] / CELL).floor() as i32,
            );
            // Bound index construction for malformed/extreme imported bounds.
            if (i64::from(x1) - i64::from(x0) + 1).saturating_mul(i64::from(z1) - i64::from(z0) + 1) > 1_000_000 {
                return Err(invalid());
            }
            for z in z0..=z1 {
                for x in x0..=x1 {
                    cells.entry((x, z)).or_default().push(i);
                }
            }
        }
        Ok(Self {
            width: data.width,
            depth: data.depth,
            origin_x: data.origin_x,
            origin_z: data.origin_z,
            spacing: data.spacing,
            heights: Arc::new(data.heights),
            obstacles: Arc::new(data.obstacles),
            water_level: data.water_level,
            relief: Default::default(),
            flood: Default::default(),
            digest: hasher.finish(),
            cells: Arc::new(cells),
        })
    }
    pub fn data(&self) -> TerrainData {
        TerrainData {
            width: self.width,
            depth: self.depth,
            origin_x: self.origin_x,
            origin_z: self.origin_z,
            spacing: self.spacing,
            heights: self.heights.as_ref().clone(),
            obstacles: self.obstacles.as_ref().clone(),
            water_level: self.water_level,
        }
    }
}

impl WorldTerrain {
    pub fn new(data: TerrainData, limits: LocomotionLimits) -> Result<Self, ScaffoldContractError> {
        limits.validate()?;
        let surface = Arc::new(TerrainSurface::from_data(data)?);
        Ok(Self { binding: TerrainBinding { version: 2, digest: surface.digest }, surface, limits })
    }
    pub fn restore(
        binding: Option<TerrainBinding>,
        state: Option<&TerrainState>,
    ) -> Result<Option<Self>, ScaffoldContractError> {
        let Some(binding) = binding else {
            return if state.is_none() { Ok(None) } else { Err(ScaffoldContractError::InvalidId) };
        };
        binding.validate()?;
        let state = state.ok_or(ScaffoldContractError::InvalidId)?;
        // Continue may be the first action in the process. Initialize the shared
        // bake once for that island. The digest only selects a candidate for the
        // full comparison below. Edited terrain still validates its own data.
        let cached = [
            crate::island::cached_island_terrain(),
            (binding.digest == crate::island::ISLAND_V2_DIGEST).then(crate::island::island_v2_terrain_ref),
        ];
        if let Some(island) = cached
            .into_iter()
            .flatten()
            .find(|island| binding == island.binding && island.surface.matches_data_bits(&state.data))
        {
            // The saved data matches a previously validated surface bit for bit.
            state.locomotion.validate()?;
            return Ok(Some(Self { surface: Arc::clone(&island.surface), binding, limits: state.locomotion }));
        }
        let result = Self::new(state.data.clone(), state.locomotion)?;
        if result.binding != binding {
            return Err(ScaffoldContractError::InvalidId);
        }
        Ok(Some(result))
    }
    pub fn binding(&self) -> TerrainBinding {
        self.binding
    }
    pub fn surface(&self) -> &Arc<TerrainSurface> {
        &self.surface
    }
    /// Water-plane elevation of this terrain, when it has one. This is the
    /// same read-only scalar as the public state snapshot, without copying
    /// the full heightfield and obstacle arrays.
    pub fn water_level(&self) -> Option<f32> {
        self.surface.water_level
    }
    pub fn limits(&self) -> LocomotionLimits {
        self.limits
    }
    pub fn state(&self) -> TerrainState {
        TerrainState { data: self.surface.data(), locomotion: self.limits }
    }
    pub fn walkable(&self, x: f32, z: f32) -> bool {
        self.surface.walkable_with(x, z, self.limits)
    }
    pub fn resolve_move(&self, a: Vec3f, b: Vec3f) -> Option<Vec3f> {
        self.surface.resolve_move_with(a, b, self.limits)
    }
    pub(crate) fn grounded_move_segments(
        &self,
        a: Vec3f,
        b: Vec3f,
    ) -> Option<Vec<crate::terrain_surface::GroundedSweepSegment>> {
        let end = self.resolve_move(a, b)?;
        self.surface.grounded_sweep_segments(a, end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HeadlessScenarioBuilder;
    use alife_core::{
        ActionCommand, ActionKind, ActionTarget, Confidence, DurationTicks, Intensity, OrganismId, PhysicalContactKind,
    };
    pub(crate) fn data() -> TerrainData {
        TerrainData {
            width: 2,
            depth: 2,
            origin_x: 1000.0,
            origin_z: 2000.0,
            spacing: 10.0,
            heights: vec![2.0; 4],
            obstacles: vec![],
            water_level: None,
        }
    }
    fn command(x: f32) -> ActionCommand {
        ActionCommand::structured(
            OrganismId(1),
            ActionKind::Move.canonical_id(),
            ActionKind::Move,
            ActionTarget::new(None, Some(Vec3f::new(x, 10.35, 2001.0))),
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
    #[test]
    fn selected_terrain_controls_placement_movement_and_obstacles() {
        let base = HeadlessScenarioBuilder::new(17).agent("walker", OrganismId(1), Vec3f::ZERO).build().unwrap();
        let mut a = base.clone();
        let mut b = base;
        let first = WorldTerrain::new(data(), LocomotionLimits::default()).unwrap();
        let mut other = data();
        other.heights = vec![10.0, 12.0, 10.0, 12.0];
        other.obstacles = vec![[1002.0, 2000.0, 1002.05, 2010.0, 10.0, 14.0]];
        let second = WorldTerrain::new(other, LocomotionLimits::default()).unwrap();
        a.enable_terrain_for_new_game(first, Vec3f::new(1001.0, 0.0, 2001.0)).unwrap();
        b.enable_terrain_for_new_game(second, Vec3f::new(1001.0, 0.0, 2001.0)).unwrap();
        let id = a.entity_id("walker").unwrap();
        assert_eq!(a.entity(id).unwrap().position.y, 2.0);
        assert!((b.entity(id).unwrap().position.y - 10.2).abs() < 0.001);
        for world in [&mut a, &mut b] {
            let result = world.apply_command(&command(1001.3)).unwrap();
            assert!(result.execution.succeeded);
            let p = world.entity(id).unwrap().position;
            assert_eq!(Some(p.y), world.terrain().unwrap().surface().height(p.x, p.z));
        }
        for world in [&mut a, &mut b] {
            world.editor_move_object(id, Vec3f::new(1001.75, 0.0, 2001.0)).unwrap();
        }
        assert!(a.apply_command(&command(1002.0)).unwrap().execution.succeeded);
        let before = b.entity(id).unwrap().position;
        let blocked = b.apply_command(&command(1002.0)).unwrap();
        assert!(!blocked.execution.succeeded);
        assert_eq!(blocked.execution.physical.contact, PhysicalContactKind::Blocked);
        assert_eq!(b.entity(id).unwrap().position, before);
        a.editor_move_object(id, Vec3f::new(1004.0, -999.0, 2004.0)).unwrap();
        assert_eq!(a.entity(id).unwrap().position.y, 2.0);
        assert!(b.editor_move_object(id, Vec3f::new(1002.0, 0.0, 2004.0)).is_err());
    }
    #[test]
    fn terrain_bake_island_sculpt_and_pinned_water_share_samples() {
        use crate::shaping::{self, Brush, Relief, Water};

        let mut terrain = crate::island_v2_terrain();
        let original = terrain.clone();
        let s = original.surface();
        let (x, z) = (90., 202.5);
        let h = s.height(x, z).unwrap();
        let mut relief = Relief::default();
        let mut water = Water::default();
        relief.sculpt(s, Brush::Raise, [x, z], 2., 0.5, 0.5, 0., &mut 0., &mut water);
        relief.springs.insert(shaping::at(x, z));
        shaping::install(&mut terrain, Arc::new(relief), Arc::new(water));

        // The renderer retains the last frame until it sees a different surface.
        let dry = terrain.surface().clone();
        let mut water = dry.flood().clone();
        assert!(water.step(&dry));
        shaping::install(&mut terrain, dry.relief.clone(), Arc::new(water));
        let wet = terrain.surface();
        assert!(!Arc::ptr_eq(s, &dry) && !Arc::ptr_eq(&dry, wet));
        assert_eq!(s.height(x, z), Some(h));
        assert_eq!(dry.height(x, z), Some(h + 0.5));
        assert_eq!(dry.water_height_at(x, z), None);
        assert_eq!(wet.water_height_at(x, z), Some(h + 0.5 + 0.12));
        assert_eq!(s.heights.as_ptr(), dry.heights.as_ptr());
        assert_eq!(dry.heights.as_ptr(), wet.heights.as_ptr());
    }

    #[test]
    fn terrain_bake_preserves_snapshot_bits_obstacle_order_and_weak_identity() {
        use crate::shaping::{self, Relief};

        // The island has no baked boxes. Put these out of cell order and span four cells with the last.
        let input = TerrainData {
            origin_x: -10.,
            origin_z: -10.,
            spacing: 20.,
            heights: vec![1., 3., 9., 5.],
            obstacles: vec![[4., 4., 5., 5., 1., 2.], [-5., -5., -4., -4., 1., 2.], [-1., -1., 1., 1., -0., 2.]],
            ..data()
        };
        let mut terrain = WorldTerrain::new(input.clone(), Default::default()).unwrap();
        let mut saved = TerrainState { data: input, locomotion: terrain.limits() };
        let old = terrain.surface().clone();
        let mut relief = Relief::default();
        relief.heights.insert(shaping::at(0., 0.), 7.);
        shaping::install(&mut terrain, Arc::new(relief), Default::default());
        let edited = terrain.surface();
        assert_eq!(old.height(0., 0.), Some(3.));
        assert_eq!(edited.height(0., 0.), Some(7.));
        assert_eq!(edited.base_height(5., -5.), Some(3.));
        assert_eq!(edited.base_height(-5., 5.), Some(6.));
        let mut boxes = Vec::new();
        edited.collect_obstacles_in_aabb(-6., 6., -6., 6., &mut boxes);
        assert_eq!(boxes, saved.data.obstacles);
        assert!(edited.obstacle_at(1.25, 0., 0.25));
        assert!(!edited.obstacle_at(1.25, 0., 0.125));
        let mut detached = terrain.state();
        detached.data.heights[0] = 99.;
        detached.data.obstacles.clear();
        assert_ne!(detached, saved);
        assert_eq!(serde_json::to_vec(&terrain.state()).unwrap(), serde_json::to_vec(&saved).unwrap());
        assert!(edited.matches_data_bits(&saved.data));
        saved.data.obstacles[2][4] = 0.;
        assert!(!edited.matches_data_bits(&saved.data));

        let weak = Arc::downgrade(edited);
        shaping::install(&mut terrain, Default::default(), Default::default());
        assert!(weak.upgrade().is_none());
        assert_eq!(terrain.surface().height(0., 0.), Some(3.));
    }

    #[test]
    fn terrain_bake_lives_only_as_long_as_its_surfaces() {
        let mut input = data();
        input.obstacles.push([1., 1., 2., 2., 0., 1.]);
        let mut terrain = WorldTerrain::new(input, Default::default()).unwrap();
        let old = terrain.surface().clone();
        let heights = Arc::downgrade(&old.heights);
        let boxes = Arc::downgrade(&old.obstacles);
        let cells = Arc::downgrade(&old.cells);
        crate::shaping::install(&mut terrain, Default::default(), Default::default());
        let current = terrain.surface();
        assert!(!Arc::ptr_eq(&old, current));
        assert!(Arc::ptr_eq(&old.heights, &current.heights));
        assert!(Arc::ptr_eq(&old.obstacles, &current.obstacles));
        assert!(Arc::ptr_eq(&old.cells, &current.cells));
        drop(old);
        assert!(terrain.surface().obstacle_at(1.5, 1.5, 0.));
        drop(terrain);
        assert!(heights.upgrade().is_none() && boxes.upgrade().is_none() && cells.upgrade().is_none());
    }

    #[test]
    fn invalid_terrain_is_rejected_and_clones_share_samples() {
        let world = WorldTerrain::new(data(), Default::default()).unwrap();
        assert!(Arc::ptr_eq(world.surface(), world.clone().surface()));
        for broken in [
            TerrainData { width: 1, ..data() },
            TerrainData { spacing: 0.0, ..data() },
            TerrainData { heights: vec![f32::NAN; 4], ..data() },
            TerrainData { obstacles: vec![[0.0; 6]], ..data() },
        ] {
            assert!(WorldTerrain::new(broken, Default::default()).is_err());
        }
        assert!(WorldTerrain::restore(Some(world.binding()), None).is_err());
    }
}
