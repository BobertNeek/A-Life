//! Bounded authored layouts become world-owned solid terrain, not policy hints.
use super::*;
use alife_world::{LocomotionLimits, TerrainData, WorldTerrain};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, VecDeque};

const CLUTTER: &str = "obstacle-01 obstacle-02 hazard-01 food-02 meadow-ball meadow-activity-toy";

fn relocate_clutter(w: &mut alife_world::HeadlessWorld, o: Vec3f, grounded: bool) -> Result<()> {
    for (i, label) in CLUTTER.split(' ').enumerate() {
        if let Some(id) = w.entity_id(label) {
            let (x, z) = (o.x - 80.0 - i as f32 * 3.0, o.z - 80.0);
            if grounded {
                let mut phys = w.entity(id).ok_or("clutter missing")?.grounded_physical;
                w.editor_move_object(id, Vec3f::new(x, 0.0, z))?;
                phys.velocity = Vec3f::ZERO;
                w.set_grounded_physical_properties(id, phys)?;
            } else {
                w.editor_move_object(id, Vec3f::new(x, z, 0.0))?;
            }
        }
    }
    Ok(())
}

/// Fixed two-unit cells, X right and Z down. L anchors the fresh founder body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CpuCareLayout {
    pub rows: Vec<String>,
}

impl CpuCareLayout {
    fn cells(&self) -> Result<((usize, usize), (usize, usize))> {
        let (h, w) = (self.rows.len(), self.rows.first().map_or(0, String::len));
        let in_range = (3..=17).contains(&h) && (3..=17).contains(&w);
        ok(in_range, "layout dimensions must be 3..=17 cells")?;
        let (mut learner, mut food) = (None, None);
        for (z, row) in self.rows.iter().enumerate() {
            ok(row.len() == w, "layout rows must be rectangular")?;
            for (x, cell) in row.bytes().enumerate() {
                let edge = x == 0 || z == 0 || x + 1 == w || z + 1 == h;
                ok(!edge || cell == b'#', "open wall border")?;
                match cell {
                    b'#' | b'.' => {}
                    b'L' if learner.replace((x, z)).is_none() => {}
                    b'F' if food.replace((x, z)).is_none() => {}
                    _ => return Err("layout allows one L, one F, # and .".into()),
                }
            }
        }
        Ok((learner.ok_or("missing L")?, food.ok_or("missing F")?))
    }
    fn geometry(&self, o: Vec3f) -> Result<(WorldTerrain, Vec3f)> {
        let (learner, food) = self.cells()?;
        let pos = |(x, z): (usize, usize)| {
            Vec3f::new(o.x + 2.0 * (x as f32 - learner.0 as f32), 0.0, o.z + 2.0 * (z as f32 - learner.1 as f32))
        };
        let mut obstacles = Vec::new();
        for (z, row) in self.rows.iter().enumerate() {
            for (x, cell) in row.bytes().enumerate() {
                if cell == b'#' {
                    let p = pos((x, z));
                    obstacles.push([p.x - 1.0, p.z - 1.0, p.x + 1.0, p.z + 1.0, 0.0, 3.0]);
                }
            }
        }
        let data = TerrainData {
            width: 2,
            depth: 2,
            origin_x: -256.0,
            origin_z: -256.0,
            spacing: 512.0,
            heights: vec![0.0; 4],
            obstacles,
            water_level: None,
        };
        let terrain = WorldTerrain::new(data, LocomotionLimits::default())?;
        let (mut seen, mut q) = (BTreeSet::from([learner]), VecDeque::from([learner]));
        while let Some((x, z)) = q.pop_front() {
            if (x, z) == food {
                return Ok((terrain, pos(food)));
            }
            for (dx, dz) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                let (Some(nx), Some(nz)) = (x.checked_add_signed(dx), z.checked_add_signed(dz)) else {
                    continue;
                };
                let next = (nx, nz);
                if nz >= self.rows.len()
                    || nx >= self.rows[0].len()
                    || self.rows[nz].as_bytes()[nx] == b'#'
                    || seen.contains(&next)
                {
                    continue;
                }
                let t = pos(next);
                let ok_mv = terrain
                    .resolve_move(pos((x, z)), t)
                    .is_some_and(|p| (p.x - t.x).abs() < 1e-5 && (p.z - t.z).abs() < 1e-5);
                if ok_mv {
                    seen.insert(next);
                    q.push_back(next);
                }
            }
        }
        Err("layout food unreachable under terrain collision".into())
    }
    pub(super) fn validate(&self, l: FoundationTeacherLesson, off: Option<[f32; 2]>) -> Result<()> {
        let valid = l == FoundationTeacherLesson::Feeding && off.is_none();
        ok(valid, "layout requires feeding without food_offset")?;
        self.geometry(Vec3f::ZERO)?;
        Ok(())
    }
    pub(super) fn prepare(&self, world: &mut alife_world::HeadlessWorld) -> Result<[f32; 2]> {
        let fresh = world.terrain().is_none() && world.tick().raw() == 0;
        ok(fresh, "layout requires fresh tick-0 world")?;
        let mut p = world.clone();
        let founder = founder_entity(&p)?.1;
        let flat = entity_pos(world, founder)?;
        let o = Vec3f::new(flat.x, 0.0, flat.y);
        let (terrain, food) = self.geometry(o)?;
        relocate_clutter(&mut p, o, false)?;
        if let Some(id) = p.entity_id("food-01") {
            p.editor_move_object(id, Vec3f::new(food.x, food.z, 0.0))?;
        }
        p.enable_terrain_for_new_game(terrain, Vec3f::ZERO)?;
        ok(entity_pos(&p, founder)? == o, "anchor moved")?;
        relocate_clutter(&mut p, o, true)?;
        *world = p;
        Ok([food.x, food.z])
    }
}
