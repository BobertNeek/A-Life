//! Local refinements of the island heightfield. The authored map remains shared
//! by unedited games. Coordinates here are exact subdivisions of its triangles.
use crate::{TerrainSurface, WorldTerrain};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

pub const STEP: f32 = 2.8125 / 4.;
pub const EDGE: i32 = 640;
pub fn cell(x: i32, z: i32) -> u32 {
    ((z + EDGE) * 1281 + x + EDGE) as u32
}
pub fn coords(id: u32) -> (i32, i32) {
    ((id % 1281) as i32 - EDGE, (id / 1281) as i32 - EDGE)
}
pub fn point(id: u32) -> [f32; 2] {
    let (x, z) = coords(id);
    [x as f32 * STEP, z as f32 * STEP]
}
pub fn at(x: f32, z: f32) -> u32 {
    cell(((x / STEP).round() as i32).clamp(-EDGE, EDGE), ((z / STEP).round() as i32).clamp(-EDGE, EDGE))
}
pub fn disk([x, z]: [f32; 2], radius: f32) -> impl Iterator<Item = (u32, f32)> {
    let (i, j) = coords(at(x, z));
    let n = (radius / STEP).ceil() as i32;
    ((j - n).max(1 - EDGE)..=(j + n).min(EDGE - 1)).flat_map(move |b| {
        ((i - n).max(1 - EDGE)..=(i + n).min(EDGE - 1)).filter_map(move |a| {
            let d = (a as f32 * STEP - x).hypot(b as f32 * STEP - z);
            (d <= radius).then_some((cell(a, b), d))
        })
    })
}
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Relief {
    pub heights: BTreeMap<u32, f32>,
    pub finish: BTreeMap<u32, u8>,
    pub bridges: Vec<Span>,
    pub replace_bridge: bool,
    pub springs: BTreeSet<u32>,
    pub drains: BTreeSet<u32>,
}
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Span {
    pub center: [f32; 2],
    pub yaw: f32,
    pub length: f32,
}
impl Span {
    pub fn end(&self, sign: f32) -> [f32; 2] {
        let l = sign * self.length * 0.5;
        [self.center[0] + self.yaw.cos() * l, self.center[1] - self.yaw.sin() * l]
    }
    pub fn deck(&self, s: &TerrainSurface, x: f32, z: f32) -> Option<(f32, [f32; 2])> {
        let (sin, cos) = self.yaw.sin_cos();
        let dx = x - self.center[0];
        let dz = z - self.center[1];
        let t = (dx * cos - dz * sin) / self.length + 0.5;
        if !(-1e-4..=1.0001).contains(&t) || (dx * sin + dz * cos).abs() > 1.1501 {
            return None;
        }
        let t = t.clamp(0., 1.);
        let [a, b] = self.end(-1.);
        let [c, d] = self.end(1.);
        let lo = s.bed_height(a, b)?;
        let hi = s.bed_height(c, d)?;
        let rise = (hi - lo + 2.78 * (1. - 2. * t)) / self.length;
        Some((lo + (hi - lo) * t + 0.055 + 2.78 * t * (1. - t), [rise * cos, -rise * sin]))
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Brush {
    Raise,
    Lower,
    Level,
    Smooth,
    Ramp,
    Terrace,
    Restore,
    Scoop,
    Pour,
    Water,
    Drain,
    Spring,
    Soil,
    Stone,
    Grass,
    Sand,
}
impl Brush {
    pub(crate) fn finish(self) -> Option<u8> {
        match self {
            Self::Soil => Some(1),
            Self::Stone => Some(2),
            Self::Sand => Some(3),
            Self::Grass => Some(4),
            _ => None,
        }
    }
}
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Water {
    /// Metres above the local bed. Explicit dry cells also mask the baked river.
    pub depth: BTreeMap<u32, f32>,
    pub revision: u64,
}
impl TerrainSurface {
    pub fn relief(&self) -> &Relief {
        &self.relief
    }
    pub fn flood(&self) -> &Water {
        &self.flood
    }
    pub fn base_height(&self, x: f32, z: f32) -> Option<f32> {
        self.base_sample(x, z).map(|p| p.0)
    }
    pub(crate) fn shaped_sample(&self, x: f32, z: f32) -> Option<(f32, [f32; 2])> {
        let base = self.base_sample(x, z)?;
        if self.relief.heights.is_empty() {
            return Some(base);
        }
        let (u, v) = (x / STEP, z / STEP);
        let (i, j) = ((u.floor() as i32).clamp(-EDGE, EDGE - 1), (v.floor() as i32).clamp(-EDGE, EDGE - 1));
        let (u, v) = ((u - i as f32).clamp(0., 1.), (v - j as f32).clamp(0., 1.));
        let h = |a, b| {
            self.relief.heights.get(&cell(a, b)).copied().or_else(|| self.base_height(a as f32 * STEP, b as f32 * STEP))
        };
        let (a, b, c, d) = (h(i, j)?, h(i + 1, j)?, h(i + 1, j + 1)?, h(i, j + 1)?);
        Some(if v >= u {
            (a * (1. - v) + d * (v - u) + c * u, [(c - d) / STEP, (d - a) / STEP])
        } else {
            (a * (1. - u) + b * (u - v) + c * v, [(b - a) / STEP, (c - b) / STEP])
        })
    }
    pub fn water_height_at(&self, x: f32, z: f32) -> Option<f32> {
        let id = at(x, z);
        let depth = *self.flood.depth.get(&id)?;
        let [a, b] = point(id);
        (depth > 0.015).then(|| self.bed_height(a, b).unwrap_or(0.) + depth)
    }
}
pub(crate) struct BrushStroke {
    pub(crate) tool: Brush,
    pub(crate) radius: f32,
    pub(crate) strength: f32,
    pub(crate) softness: f32,
}

// Each sample carries the vertex, distance to the brush axis and target height.
pub(crate) fn paint_samples(center: [f32; 2], radius: f32, target: f32) -> impl Iterator<Item = (u32, f32, f32)> {
    disk(center, radius).map(move |(k, d)| (k, d, target))
}

pub(crate) fn ramp_samples(
    terrain: &WorldTerrain,
    water: &mut Water,
    start: [f32; 2],
    end: [f32; 2],
    radius: f32,
) -> Result<impl Iterator<Item = (u32, f32, f32)>, &'static str> {
    if start == end {
        return Err("Choose a different ramp end");
    }
    // Canonical order keeps even the rounded results identical in either direction.
    let (a, b) = if start < end { (start, end) } else { (end, start) };
    let h0 = terrain.surface().bed_height(a[0], a[1]).ok_or("Outside island")?;
    let h1 = terrain.surface().bed_height(b[0], b[1]).ok_or("Outside island")?;

    let samples = segment_samples(a, b, radius + WATER_MARGIN);
    water.open_cells(terrain, samples.iter().map(|&(k, _, _)| k));
    Ok(samples.into_iter().filter(move |&(_, d, _)| d < radius).map(move |(k, d, t)| (k, d, h0 + (h1 - h0) * t)))
}

// Distance and fraction along a nonzero segment, relative to its start.
fn project(u: f64, v: f64, du: f64, dv: f64) -> (f64, f64) {
    let t = ((u * du + v * dv) / (du * du + dv * dv)).clamp(0., 1.);
    ((u - t * du).hypot(v - t * dv), t)
}

pub(crate) fn segment_distance(a: [f32; 2], b: [f32; 2], x: f32, z: f32) -> f32 {
    if a == b {
        return (x - a[0]).hypot(z - a[1]);
    }
    let ([ax, az], [bx, bz]) = (a.map(f64::from), b.map(f64::from));
    project(f64::from(x) - ax, f64::from(z) - az, bx - ax, bz - az).0 as f32
}

pub(crate) fn segment_samples(a: [f32; 2], b: [f32; 2], radius: f32) -> Vec<(u32, f32, f32)> {
    if a == b {
        return paint_samples(a, radius, 0.).collect();
    }
    // Scan across the dominant axis. With slope <= 1, every point within
    // reach lies within two radii of the clamped line on that scanline.
    let (a, b) = (a.map(f64::from), b.map(f64::from));
    let major = usize::from((b[1] - a[1]).abs() > (b[0] - a[0]).abs());
    let minor = 1 - major;
    let (du, dv) = (b[major] - a[major], b[minor] - a[minor]);
    let reach = f64::from(radius);
    let step = f64::from(STEP);
    let range =
        |lo: f64, hi: f64| ((lo / step).ceil() as i32).max(1 - EDGE)..=((hi / step).floor() as i32).min(EDGE - 1);
    let mut samples = Vec::new();
    for i in range(a[major].min(b[major]) - reach, a[major].max(b[major]) + reach) {
        let u = f64::from(i) * step - a[major];
        let center = a[minor] + (u / du).clamp(0., 1.) * dv;
        for j in range(center - 2. * reach, center + 2. * reach) {
            let v = f64::from(j) * step - a[minor];
            let (d, t) = project(u, v, du, dv);
            if d <= reach {
                let k = if major == 0 { cell(i, j) } else { cell(j, i) };
                samples.push((k, d as f32, t as f32));
            }
        }
    }
    samples
}

impl Relief {
    #[expect(clippy::too_many_arguments, reason = "Assemble the brush and samples from separate inputs")]
    pub fn sculpt(
        &mut self,
        s: &TerrainSurface,
        tool: Brush,
        p: [f32; 2],
        r: f32,
        amount: f32,
        soft: f32,
        target: f32,
        clay: &mut f32,
        water: &mut Water,
    ) {
        let stroke = BrushStroke { tool, radius: r, strength: amount, softness: soft };
        self.sculpt_masked(s, stroke, paint_samples(p, r, target), clay, water, |_, _| false);
    }

    /// Returns the volume of earth displaced, excluding paint and water edits.
    pub(crate) fn sculpt_masked(
        &mut self,
        s: &TerrainSurface,
        stroke: BrushStroke,
        samples: impl Iterator<Item = (u32, f32, f32)>,
        clay: &mut f32,
        water: &mut Water,
        mut protected: impl FnMut(u32, [f32; 2]) -> bool,
    ) -> f64 {
        let BrushStroke { tool, radius: r, strength: amount, softness: soft } = stroke;
        let height_tool = matches!(
            tool,
            Brush::Raise
                | Brush::Lower
                | Brush::Level
                | Brush::Smooth
                | Brush::Ramp
                | Brush::Terrace
                | Brush::Restore
                | Brush::Scoop
                | Brush::Pour
        );
        let mut changes = Vec::new();
        for (k, d, target) in samples {
            let [x, z] = point(k);
            let Some(old) = s.bed_height(x, z) else { continue };
            let u = ((1. - d / r) / soft.max(0.001)).clamp(0., 1.);
            let weight = u * u * (3. - 2. * u);
            if weight <= 0. {
                continue;
            }
            if height_tool && protected(k, [x, z]) {
                continue;
            }
            let blend = |h: f32| old + (h - old) * (amount * weight).min(1.);
            let next = match tool {
                Brush::Raise | Brush::Pour => old + amount * weight,
                Brush::Lower | Brush::Scoop => old - amount * weight,
                Brush::Level | Brush::Ramp => blend(target),
                Brush::Terrace => blend((old / 2.).round() * 2.),
                Brush::Restore => {
                    self.finish.remove(&k);
                    self.springs.remove(&k);
                    self.drains.remove(&k);
                    if water.depth.remove(&k).is_some() {
                        water.revision = water.revision.wrapping_add(1);
                    }
                    s.base_height(x, z).unwrap_or(old)
                }
                Brush::Smooth => {
                    let mut sum = 0.0_f32;
                    let mut count = 0_u32;
                    for neighbor in [
                        s.bed_height(x - STEP, z),
                        s.bed_height(x + STEP, z),
                        s.bed_height(x, z - STEP),
                        s.bed_height(x, z + STEP),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        sum += neighbor;
                        count += 1;
                    }
                    if count == 0 {
                        old
                    } else {
                        blend(sum / count as f32)
                    }
                }
                Brush::Water | Brush::Spring | Brush::Drain => {
                    let depth = water.depth.entry(k).or_default();
                    if tool == Brush::Drain {
                        self.springs.remove(&k);
                        self.drains.insert(k);
                        *depth = 0.;
                    } else {
                        self.drains.remove(&k);
                        if tool == Brush::Spring && d <= STEP {
                            self.springs.insert(k);
                        }
                        *depth = (*depth + amount * weight).min(32.);
                    }
                    water.revision = water.revision.wrapping_add(1);
                    continue;
                }
                Brush::Soil | Brush::Stone | Brush::Sand | Brush::Grass => {
                    self.finish.insert(k, tool.finish().expect("finish brush"));
                    continue;
                }
            };
            let dh = next.clamp(-80., 240.) - old;
            if tool == Brush::Restore || dh.abs() > 0. {
                changes.push((k, old, dh));
            }
        }
        let cell_area = f64::from(STEP) * f64::from(STEP);
        let volume: f64 = changes.iter().map(|(_, _, dh)| f64::from(dh.abs()) * cell_area).sum();
        let fraction = if tool == Brush::Pour && volume > 0. { (f64::from(*clay) / volume).min(1.) } else { 1. };
        let mut moved_volume = 0.0_f64;
        let mut water_changed = false;
        for (k, h, dh) in changes {
            if tool == Brush::Restore {
                self.heights.remove(&k);
            } else {
                let new_h = (h + (f64::from(dh) * fraction) as f32).clamp(-80., 240.);
                let actual_dh = new_h - h;
                moved_volume += f64::from(actual_dh.abs()) * cell_area;
                self.heights.insert(k, new_h);
                if actual_dh > 0. {
                    if let Some(depth) = water.depth.get_mut(&k) {
                        let next_depth = (*depth - actual_dh).max(0.);
                        if *depth != next_depth {
                            *depth = next_depth;
                            water_changed = true;
                        }
                    }
                }
            }
        }
        if water_changed {
            water.revision = water.revision.wrapping_add(1);
        }
        if tool == Brush::Scoop {
            *clay = (f64::from(*clay) + moved_volume) as f32;
        } else if tool == Brush::Pour {
            *clay = (f64::from(*clay) - moved_volume).max(0.) as f32;
        }
        moved_volume
    }
}
const WATER_MARGIN: f32 = STEP * 3.;

impl Water {
    const MAX_CELLS: usize = 16_384;
    const SPRING_HEAD: f32 = 1.2;

    pub fn open(&mut self, terrain: &WorldTerrain, p: [f32; 2], radius: f32) {
        self.open_cells(terrain, disk(p, radius + WATER_MARGIN).map(|(k, _)| k));
    }

    fn open_cells(&mut self, terrain: &WorldTerrain, cells: impl Iterator<Item = u32>) {
        if !terrain.surface().has_sanctuary_bridge() {
            return;
        }
        let original = crate::island_v2_terrain();
        let mut changed = false;
        for k in cells {
            let [x, z] = point(k);
            if let Some(stage) = crate::island_climate::fresh_stage(&original, x, z) {
                self.depth.entry(k).or_insert_with(|| {
                    changed = true;
                    (stage - terrain.surface().bed_height(x, z).unwrap_or(stage)).max(0.)
                });
            }
        }
        if changed {
            self.revision = self.revision.wrapping_add(1);
        }
    }
    /// Four-way conservative flux. Outflow is limited by the donor's volume.
    /// Outside the active reach the existing river acts as an open boundary.
    pub fn step(&mut self, s: &TerrainSurface) -> bool {
        if self.depth.is_empty() && s.relief.springs.is_empty() {
            return false;
        }
        let mut delta = BTreeMap::<u32, f32>::new();
        let is_island_v2 = s.has_sanctuary_bridge();
        let base = is_island_v2.then(crate::island_v2_terrain);
        let sea = s.water_level.unwrap_or(0.);
        for (&k, &depth) in &self.depth {
            let [x, z] = point(k);
            let Some(bed) = s.bed_height(x, z) else { continue };
            let (i, j) = coords(k);
            if i.abs() >= EDGE || j.abs() >= EDGE {
                continue;
            }
            let k_natural = base.as_ref().and_then(|b| crate::island_climate::fresh_stage(b, x, z));
            for n in [k - 1, k + 1, k - 1281, k + 1281] {
                let [nx, nz] = point(n);
                let nb = s.bed_height(nx, nz).unwrap_or(bed);
                let bound = !self.depth.contains_key(&n);
                let natural = if bound {
                    base.as_ref().and_then(|b| crate::island_climate::fresh_stage(b, nx, nz))
                } else {
                    None
                };
                let stage = natural.unwrap_or_else(|| {
                    if bound && nb <= sea {
                        sea
                    } else {
                        nb + self.depth.get(&n).copied().unwrap_or(0.)
                    }
                });
                let diff = bed + depth - stage;
                if diff > 0.001 && depth > 0.002 {
                    if bound && natural.is_none() && nb > sea && depth <= 0.015 {
                        continue;
                    }
                    let flux = (diff * 0.17).min(depth * 0.245);
                    *delta.entry(k).or_default() -= flux;
                    if natural.is_none() && nb > sea {
                        *delta.entry(n).or_default() += flux;
                    }
                } else if diff < -0.001
                    && natural.is_some()
                    && stage > nb
                    && k_natural.is_none_or(|ks| stage >= ks - 0.001)
                {
                    *delta.entry(k).or_default() += (-diff * 0.17).min((stage - nb).max(0.) * 0.245);
                }
            }
        }
        for &k in &s.relief.springs {
            if s.relief.drains.contains(&k) {
                continue;
            }
            let current = self.depth.get(&k).copied().unwrap_or(0.);
            let add = (Self::SPRING_HEAD - current).clamp(0., 0.12);
            if add > 0. {
                *delta.entry(k).or_default() += add;
            }
        }
        let mut changed = false;
        for (k, d) in delta {
            let existing = self.depth.get(&k).copied();
            if existing.is_none() && self.depth.len() >= Self::MAX_CELLS {
                continue;
            }
            let old = existing.unwrap_or(0.);
            let new = if s.relief.drains.contains(&k) { 0. } else { (old + d).clamp(0., 128.) };
            if existing.is_none() && new <= 0. {
                continue;
            }
            if old != new {
                self.depth.insert(k, new);
                changed = true;
            }
        }
        if changed {
            self.revision = self.revision.wrapping_add(1);
        }
        changed
    }
}

pub(crate) fn install(terrain: &mut WorldTerrain, relief: Arc<Relief>, water: Arc<Water>) {
    let surface = Arc::make_mut(&mut terrain.surface);
    surface.relief = relief;
    surface.flood = water;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pond_plants_and_lotus_bulb_survive_drain_history_and_reload() {
        use crate::{FoodVariety, HeadlessWorld, IslandWater, Shape};

        let mut w = HeadlessWorld::new(26);
        w.enable_island_v2_for_new_game().unwrap();
        let pond = [90., 202.5];
        let bank = [pond[0] + 3. * STEP, pond[1]];
        let paint = |tool| Shape::Paint { tool, center: pond, radius: 2.8, strength: 0.15, softness: 0.65, target: 0. };
        // Low density gives one sample exactly at each brush center.
        let grow =
            |kind: &str, center| Shape::Grow { kind: kind.into(), center, radius: 2.8, density: 0.24, erase: false };
        let lotus = grow("lotus_pad_bloom", pond);
        let reeds = grow("marsh_reeds", bank);
        w.shape_island(paint(Brush::Scoop)).unwrap();
        assert!(w.village_snapshot().clay > 0.);
        for plant in [lotus.clone(), reeds.clone()] {
            assert_eq!(w.shape_island(plant), Err("Needs open, suitable ground"));
        }
        w.shape_island(paint(Brush::Spring)).unwrap();
        assert_eq!(w.shape_island(grow("sunberry_bush", pond)), Err("Needs open, suitable ground"));
        w.shape_island(lotus).unwrap();
        let before_reeds = w.shape_island(reeds).unwrap();
        let pad = before_reeds.latest();
        let reed = w.village_snapshot().latest();
        // Drain before maturity. Even a held Grow brush cannot advance a
        // stranded root, including after a save. Undo restores the water.
        w.advance_shaping(0.4, None, Some((pond, 2.8))).unwrap();
        let growing = w.shape_island(paint(Brush::Drain)).unwrap();
        let bytes = serde_json::to_vec(&w.save_state()).unwrap();
        let mut w = HeadlessWorld::from_save_state(&serde_json::from_slice(&bytes).unwrap()).unwrap();
        w.advance_shaping(33., None, None).unwrap();
        w.advance_shaping(2., None, Some((pond, 2.8))).unwrap();
        for id in [pad, reed] {
            assert_eq!(w.village_snapshot().progress(id), growing.progress(id));
            assert!(growing.progress(id) > 0. && growing.progress(id) < 1.);
        }
        assert!(w.entity_id(&format!("village-fruit-{pad}")).is_none());
        w.restore_village(growing).unwrap();
        w.advance_shaping(2., None, Some((pond, 2.8))).unwrap();
        let plants = w.village_snapshot();
        assert_eq!(plants.pieces[&pad].kind, "lotus_pad_bloom");
        assert_eq!(plants.pieces[&reed].kind, "marsh_reeds");
        let label = format!("village-fruit-{pad}");
        let bulb = w.entity_id(&label).unwrap();
        assert_eq!(w.island_food(bulb).unwrap().variety, FoodVariety::LotusBulb);
        assert!(w.entity_id(&format!("village-fruit-{reed}")).is_none());

        // Undo the reeds using the snapshot from before the lotus matured.
        w.restore_village(before_reeds).unwrap();
        assert!(!w.village_snapshot().pieces.contains_key(&reed));
        assert_eq!(w.village_snapshot().progress(pad), 1.);
        assert_eq!(w.entity_id(&label), Some(bulb));
        w.restore_village(plants.clone()).unwrap();
        let wet = w.shape_island(paint(Brush::Drain)).unwrap();
        let dry = w.village_snapshot();
        let check = |w: &HeadlessWorld, flowing: bool| {
            let v = w.village_snapshot();
            assert_eq!(v.terrain.springs.contains(&at(pond[0], pond[1])), flowing);
            for (id, [x, z]) in [(pad, pond), (reed, bank)] {
                assert_eq!(w.island_water_at(x, z), flowing.then_some(IslandWater::Fresh));
                assert_eq!(v.pieces[&id], plants.pieces[&id]);
                assert_eq!(v.progress(id), 1.);
            }
            assert_eq!(w.entity_id(&label), Some(bulb));
        };
        check(&w, false);
        w.restore_village(wet).unwrap();
        check(&w, true);
        w.restore_village(dry).unwrap();
        check(&w, false);
        let bytes = serde_json::to_vec(&w.save_state()).unwrap();
        let restored = HeadlessWorld::from_save_state(&serde_json::from_slice(&bytes).unwrap()).unwrap();
        check(&restored, false);
        assert_eq!(restored.village_snapshot(), w.village_snapshot());
        assert_eq!(restored.island_food(bulb), w.island_food(bulb));
    }

    fn grade(terrain: &WorldTerrain, a: u32, b: u32, radius: f32) -> Relief {
        let mut relief = terrain.surface().relief().clone();
        let mut water = Water::default();
        let samples = ramp_samples(terrain, &mut water, point(a), point(b), radius).unwrap();
        let stroke = BrushStroke { tool: Brush::Ramp, radius, strength: 1., softness: 0.5 };
        let mut seen = BTreeSet::new();
        let mut clay = 0.;
        relief.sculpt_masked(terrain.surface(), stroke, samples, &mut clay, &mut water, |k, _| {
            assert!(seen.insert(k), "duplicate ramp vertex {k}");
            false
        });
        relief
    }

    #[test]
    fn ramp_is_continuous_on_a_long_narrow_diagonal_in_either_direction() {
        let mut terrain = crate::island_v2_terrain();
        let mut source = Relief::default();
        let key = |i| cell(-512 + i, 512 - i);
        for i in 0..=1024 {
            source.heights.insert(key(i), 0.);
        }
        source.heights.insert(key(0), 4.);
        source.heights.insert(key(1024), 20.);
        install(&mut terrain, Arc::new(source), Arc::default());
        let ramp = grade(&terrain, key(0), key(1024), 0.75);
        assert_eq!(ramp, grade(&terrain, key(1024), key(0), 0.75));
        for i in 0..=1024 {
            assert_eq!(ramp.heights[&key(i)], 4. + i as f32 / 64.);
        }
    }

    #[test]
    fn ramp_blends_sides_and_round_caps_and_leaves_map_boundary_alone() {
        let mut terrain = crate::island_v2_terrain();
        let mut source = Relief::default();
        let key = |x, z| cell(EDGE - 2 + x, z);
        for x in -4..=2 {
            for z in -4..=12 {
                source.heights.insert(key(x, z), 0.);
            }
        }
        source.heights.insert(key(0, 0), 4.);
        source.heights.insert(key(0, 8), 12.);
        install(&mut terrain, Arc::new(source), Arc::default());
        let ramp = grade(&terrain, key(0, 0), key(0, 8), 4. * STEP);
        assert_eq!(ramp.heights[&key(-2, 4)], 8.);
        assert_eq!(ramp.heights[&key(-3, 4)], 4.);
        assert_eq!(ramp.heights[&key(-4, 4)], 0.);
        assert_eq!(ramp.heights[&key(0, -3)], 2.);
        assert_eq!(ramp.heights[&key(0, 11)], 6.);
        assert_eq!(ramp.heights[&key(-3, -3)], 0.);
        assert_eq!(ramp.heights[&key(2, 4)], 0.);
    }
}
