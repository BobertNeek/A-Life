//! Saved instances, earthworks and planting. Undo reconciles a design with
//! the living world. It never loads an old simulation or restores a brain.
use super::super::player_hand::ReleaseTo;
use super::*;
use crate::sanctuary::Building;
use crate::shaping::{self as land, Brush, Relief, Span, Water};
use crate::FoodVariety;
use alife_core::{Vec3f, WorldEntityId};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Piece {
    pub kind: String,
    pub x: f32,
    pub z: f32,
    pub yaw: f32,
    pub scale: f32,
    pub born: u64,
}
pub const STRUCTURES: &[&str] = &[
    "hearth_pavilion",
    "lineage_shrine",
    "egg_incubator_cradle",
    "studio",
    "celestial_sundial_ring",
    "wind_chime_arch",
    "rope_swing",
    "wooden_bridge",
    "stepping_stones",
    "woven_nest_bed",
    "camp_lantern",
    "singing_stone_plate",
    "trail_cairn",
];
pub const FLORA: &[&str] = &[
    "hearth_oak",
    "silver_birch",
    "autumn_maple",
    "highland_pine",
    "river_willow",
    "coastal_cypress",
    "lantern_pear_tree",
    "golden_peach_tree",
    "sun_fig_tree",
    "sunberry_bush",
    "honey_melon_vine",
    "sweet_root_tuft",
    "woodland_fern",
    "wildflower_patch",
    "salve_moss_cushion",
    "meadow_seed_grass",
    "coastal_shrub",
    "marsh_reeds",
    "lotus_pad_bloom",
];
fn produce(kind: &str) -> Option<FoodVariety> {
    use FoodVariety::*;
    Some(match kind {
        "sunberry_bush" => Sunberry,
        "honey_melon_vine" => HoneyMelon,
        "lantern_pear_tree" => LanternPear,
        "golden_peach_tree" => GoldenPeach,
        "sun_fig_tree" => SunFig,
        "sweet_root_tuft" => SweetRoot,
        "hearth_oak" => HearthAcorn,
        "highland_pine" => PineNut,
        "salve_moss_cushion" => SalveMoss,
        "meadow_seed_grass" => MeadowSeed,
        "lotus_pad_bloom" => LotusBulb,
        _ => return None,
    })
}
// Only the original drop belongs to the design. Stored fruit can carry any of these labels.
fn produce_source(label: &str) -> Option<u64> {
    if let Some(rolled) = label.strip_prefix("village-rolled-") {
        return rolled.split_once('-')?.0.parse().ok();
    }
    label.strip_prefix("village-fruit-").or_else(|| label.strip_prefix("village-picked-"))?.parse().ok()
}

// A picked crop stays identifiable after its tree changes or disappears.
// A rolled crop also records when its source was planted. Label collisions
// can append dashes. An ordinary satchel label alone proves nothing.
fn gathered_label(label: &str, id: WorldEntityId) -> bool {
    let label = label.trim_end_matches('-');
    if let Some(n) = label.strip_prefix("harvest-") {
        return n.parse::<u64>().ok() == Some(id.raw());
    }
    if label.starts_with("village-picked-") {
        return produce_source(label).is_some();
    }
    label
        .strip_prefix("village-rolled-")
        .and_then(|s| s.split_once('-'))
        .is_some_and(|(piece, born)| piece.parse::<u64>().is_ok() && born.parse::<u64>().is_ok())
}

impl crate::WorldObject {
    /// This food was collected from a Shaper planting. The original drop
    /// still under the tree and orchard or basket meals are excluded.
    pub fn is_gathered_produce(&self) -> bool {
        self.kind == WorldObjectKind::Food && gathered_label(&self.label, self.id)
    }
}

// A roll takes a world tick. Redo restores the planting tick, while a new
// planting reusing this piece number after the roll gets its own crop.
fn rolled_label(id: u64, p: &Piece) -> String {
    format!("village-rolled-{id}-{}", p.born)
}

fn authored(kind: &str) -> Option<&'static crate::island_dressing::IslandPlacement> {
    island_dressing().iter().find(|r| r.kind == kind)
}
fn pond_plant(kind: &str) -> bool {
    matches!(kind, "marsh_reeds" | "lotus_pad_bloom")
}

impl Piece {
    /// Growth can resume at this same root when the player refills the pond.
    pub fn needs_water(&self, world: &HeadlessWorld) -> bool {
        pond_plant(&self.kind) && world.island_water_at(self.x, self.z).is_none()
    }

    pub fn plant(&self) -> bool {
        FLORA.contains(&self.kind.as_str())
    }
    pub fn tree(&self) -> bool {
        is_tree(&self.kind)
    }
    pub fn care(&self) -> Option<IslandCareKind> {
        authored(&self.kind)?.care()
    }
    pub fn radius(&self) -> f32 {
        let r = Building::ALL.into_iter().find(|b| b.asset() == self.kind).map(|b| b.radius()).unwrap_or(
            match self.kind.as_str() {
                "wooden_bridge" => 11.,
                "studio" => 2.15,
                "stepping_stones" => 1.5,
                "woven_nest_bed" => 0.67,
                "camp_lantern" => 0.32,
                _ => 0.48,
            },
        );
        r * self.scale
    }
    pub fn extent(&self) -> [f32; 2] {
        match self.kind.as_str() {
            "wooden_bridge" => [11. * self.scale, 1.15],
            "hearth_pavilion" => [3.8 * self.scale, 3.1 * self.scale],
            "studio" => [2.15 * self.scale, 1.7 * self.scale],
            _ => [self.radius(); 2],
        }
    }
    pub fn distance(&self, x: f32, z: f32) -> f32 {
        let (x, z) = (x - self.x, z - self.z);
        let (sn, cs) = self.yaw.sin_cos();
        let [w, h] = self.extent();
        let (a, b) = ((x * cs - z * sn).abs() - w, (x * sn + z * cs).abs() - h);
        a.max(0.).hypot(b.max(0.)) + a.max(b).min(0.)
    }
    fn span(&self) -> Span {
        Span { center: [self.x, self.z], yaw: self.yaw, length: 22. * self.scale }
    }
    pub fn hearth(&self) -> [f32; 2] {
        [self.x - 2.01 * self.yaw.sin(), self.z - 2.01 * self.yaw.cos()]
    }
    pub(super) fn overlaps(&self, other: &Self) -> bool {
        if matches!(
            (self.kind.as_str(), other.kind.as_str()),
            ("hearth_pavilion", "woven_nest_bed" | "egg_incubator_cradle" | "camp_lantern")
                | ("woven_nest_bed" | "egg_incubator_cradle" | "camp_lantern", "hearth_pavilion")
        ) {
            return false;
        }
        self.overlaps_rect([other.x, other.z], other.yaw, other.extent())
    }
    fn overlaps_rect(&self, [x, z]: [f32; 2], yaw: f32, half: [f32; 2]) -> bool {
        let extent = |[w, h]: [f32; 2], angle: f32| {
            let (s, c) = angle.sin_cos();
            w * c.abs() + h * s.abs()
        };
        let own = self.extent();
        [self.yaw, yaw].into_iter().all(|a| {
            [a, a + std::f32::consts::FRAC_PI_2].into_iter().all(|b| {
                let (s, c) = b.sin_cos();
                ((self.x - x) * c - (self.z - z) * s).abs() + 0.015 < extent(own, self.yaw - b) + extent(half, yaw - b)
            })
        })
    }
}
#[derive(Clone, Default, Debug, PartialEq, Serialize, Deserialize)]
pub struct Village {
    pub pieces: BTreeMap<u64, Piece>,
    pub forming: BTreeMap<u64, f32>,
    pub growth: BTreeMap<u64, f32>,
    pub cleared: BTreeSet<usize>,
    pub terrain: Arc<Relief>,
    pub water: Arc<Water>,
    pub clay: f32,
    pub revision: u64,
    next: u64,
}
#[derive(Clone, Debug)]
pub enum Shape {
    Place(Piece, Option<u64>),
    Remove(u64),
    Paint { tool: Brush, center: [f32; 2], radius: f32, strength: f32, softness: f32, target: f32 },
    Path { tool: Brush, start: [f32; 2], end: [f32; 2], radius: f32 },
    Ramp { start: [f32; 2], end: [f32; 2], radius: f32, softness: f32 },
    Grow { kind: String, center: [f32; 2], radius: f32, density: f32, erase: bool },
}
fn clearable(kind: &str) -> bool {
    FLORA.contains(&kind)
        || matches!(
            kind,
            "mossy_boulder_a"
                | "mossy_boulder_b"
                | "bramble_thicket"
                | "pine_nut_cone"
                | "hearth_acorn"
                | "golden_chantrelle"
                | "alpine_star_berry"
                | "salve_moss_sprig"
                | "venom_puff_shroom"
        )
}
pub(super) fn piece_label(id: u64, p: &Piece) -> String {
    if let Some(row) = id.checked_sub(1).and_then(|i| island_dressing().get(i as usize)).filter(|r| r.kind == p.kind) {
        if p.kind == "hearth_pavilion" {
            return "island-landmark-pavilion_hearth".into();
        }
        if p.kind == "trail_cairn" {
            return format!("island-landmark-{}-{}", row.kind, row.id);
        }
        return row.id.clone();
    }
    format!("village-{id}")
}
fn protected_landmark(x: f32, z: f32, protect_bed_sites: bool) -> bool {
    let [ex, ez] = crate::sanctuary::EMBERSTONE_XZ;
    if (x - ex).hypot(z - ez) < 1.1 {
        return true;
    }
    // A long grade checks thousands of vertices. Only these fixed sites
    // need checking from the full scenery manifest.
    struct Site {
        center: [f32; 2],
        radius: f32,
        bed: bool,
    }
    static SITES: std::sync::OnceLock<Vec<Site>> = std::sync::OnceLock::new();
    let sites = SITES.get_or_init(|| {
        island_dressing()
            .iter()
            .filter_map(|row| {
                let radius = match row.kind.as_str() {
                    "ancient_mother_tree" => 3.0,
                    "garden_bed_wood" => 1.5,
                    "volcanic_emberstone" => 1.1,
                    _ => return None,
                };
                Some(Site {
                    center: [row.position[0], row.position[2]],
                    radius: radius * row.scale,
                    bed: row.kind == "garden_bed_wood",
                })
            })
            .collect()
    });
    sites.iter().any(|s| (!s.bed || protect_bed_sites) && (x - s.center[0]).hypot(z - s.center[1]) < s.radius)
}
fn protected_foundation(v: &Village, x: f32, z: f32, ignore_piece: Option<u64>) -> bool {
    v.pieces
        .iter()
        .any(|(&id, p)| Some(id) != ignore_piece && !p.plant() && p.kind != "wooden_bridge" && p.distance(x, z) < 0.4)
        || protected_landmark(x, z, true)
}
const INITIAL_STUDIO_XZ: [f32; 2] = [97.07, 179.8];

fn initial_studio_piece() -> Piece {
    Piece { kind: "studio".into(), x: INITIAL_STUDIO_XZ[0], z: INITIAL_STUDIO_XZ[1], yaw: 0., scale: 1., born: 0 }
}

// Raised timber rails span 2.18 x 1.50. Allow for the dowels and a little
// lean on slopes. Both orientations of the frame have the same footprint.
const BED_HALF: [f32; 2] = [1.15, 0.80];

fn bed_center(tile: VoxelTileCoord) -> [f32; 2] {
    // Authored beds sit at their exact site, even when off the tile center.
    static SITES: std::sync::OnceLock<BTreeMap<VoxelTileCoord, [f32; 2]>> = std::sync::OnceLock::new();
    let sites = SITES.get_or_init(|| {
        island_dressing()
            .iter()
            .filter(|r| r.kind == "garden_bed_wood")
            .map(|r| {
                let [x, _, z] = r.position;
                (VoxelTileCoord::new(x.floor() as i32, z.floor() as i32), [x, z])
            })
            .collect()
    });
    sites.get(&tile).copied().unwrap_or([tile.x as f32 + 0.5, tile.z as f32 + 0.5])
}

// Authored trees have solid trunks but no Village piece. Shaper erasure
// and undo toggle them through the cleared rows instead.
const AUTHORED_TRUNK_RADIUS: f32 = 0.32;

fn authored_tree_hits_bed(row: &crate::island_dressing::IslandPlacement, [x, z]: [f32; 2]) -> bool {
    let dx = ((row.position[0] - x).abs() - BED_HALF[0]).max(0.);
    let dz = ((row.position[2] - z).abs() - BED_HALF[1]).max(0.);
    let r = AUTHORED_TRUNK_RADIUS * row.scale;
    dx * dx + dz * dz < r * r && is_tree(&row.kind)
}

impl HeadlessWorld {
    pub(in crate::headless) fn orchard_frame_fits(&self, tile: VoxelTileCoord, moving: Option<VoxelTileCoord>) -> bool {
        if self.island_dressing_state().is_none() {
            return true;
        }
        let [x, z] = bed_center(tile);
        // Reserve the full footprint even while a sapling is growing.
        let v = self.village_snapshot();
        !v.pieces.values().any(|p| p.overlaps_rect([x, z], 0., BED_HALF))
            && !island_dressing()
                .iter()
                .enumerate()
                .any(|(i, row)| authored_tree_hits_bed(row, [x, z]) && !v.cleared.contains(&i))
            && !self.ecology.orchard_beds.iter().any(|bed| {
                let [bx, bz] = bed_center(bed.tile);
                Some(bed.tile) != moving && (x - bx).abs() < 2. * BED_HALF[0] && (z - bz).abs() < 2. * BED_HALF[1]
            })
    }

    pub(super) fn overlaps_orchard(&self, p: &Piece) -> bool {
        self.ecology.orchard_beds.iter().any(|bed| p.overlaps_rect(bed_center(bed.tile), 0., BED_HALF))
    }

    pub(in crate::headless) fn orchard_side_clear(&self, at: Vec3f) -> bool {
        use super::buildings::OFFER_RADIUS;
        if self.island_dressing_state().is_none() {
            return true;
        }
        // The loose pear reaches 0.165 m from its center. Leave room for
        // rail tilt while keeping a centered bed's 1 m front/back drops.
        const RAIL_GAP: f32 = 0.20;
        if self.ecology.orchard_beds.iter().any(|bed| {
            let [x, z] = bed_center(bed.tile);
            (at.x - x).abs() < BED_HALF[0] + RAIL_GAP && (at.z - z).abs() < BED_HALF[1] + RAIL_GAP
        }) {
            return false;
        }
        // A new fruit has no incoming path. Check just its resting disk,
        // including the Kiln and hearth beyond their smaller object markers.
        self.terrain().is_some_and(|t| !t.surface().obstacle_at(at.x, at.z, OFFER_RADIUS))
            && self.food_offer_clears_fixtures(at, at)
            && self
                .masonry_hit(at, at, OFFER_RADIUS, |_, p| (sphere_distance_squared(p, Vec3f::ZERO) <= 1.).then_some(0.))
                .is_none()
    }

    pub fn village_snapshot(&self) -> Arc<Village> {
        if let Some(v) = self.island_dressing_state().and_then(|s| s.village.as_ref()) {
            return v.clone();
        }
        let mut v = Village { next: island_dressing().len() as u64 + 1, ..Default::default() };
        for (i, row) in island_dressing().iter().enumerate().filter(|(_, r)| STRUCTURES.contains(&r.kind.as_str())) {
            let at = if let Some(b) = Building::ALL.into_iter().find(|b| b.asset() == row.kind) {
                self.building_position(b)
            } else {
                self.entity_id(&row.id).and_then(|id| self.entity(id)).map_or(row.at(), |o| o.position)
            };
            v.pieces.insert(
                i as u64 + 1,
                Piece { kind: row.kind.clone(), x: at.x, z: at.z, yaw: row.yaw, scale: row.scale, born: 0 },
            );
        }
        let studio = initial_studio_piece();
        if !v.pieces.values().any(|q| !q.plant() && studio.overlaps(q)) {
            let id = v.next;
            v.next += 1;
            v.pieces.insert(id, studio);
        }
        Arc::new(v)
    }
    /// Confirm a specific displayed structure against the same footprint and
    /// nesting exceptions used by preview_piece. Never nominate a replacement.
    pub fn placement_blocked_by(&self, p: &Piece, moving: Option<u64>, id: u64) -> bool {
        let v = self.village_snapshot();
        let Some(q) = v.pieces.get(&id) else { return false };
        Some(id) != moving
            && !q.plant()
            && p.overlaps(q)
            && match self.entity_id(&piece_label(id, q)) {
                Some(entity) => {
                    self.player_held_object() != Some(entity)
                        && self.entity(entity).is_some_and(|o| !o.consumed && o.carried_by.is_none())
                }
                None => q.care().is_none() || v.forming.contains_key(&id),
            }
    }

    pub fn preview_piece(&self, p: &Piece, moving: Option<u64>) -> Result<usize, &'static str> {
        let v = self.village_snapshot();
        let Some(t) = self.terrain() else { return Err("No terrain") };
        if !STRUCTURES.contains(&p.kind.as_str())
            || !p.valid()
            || moving.is_some_and(|id| v.pieces.get(&id).is_none_or(|m| m.kind != p.kind))
        {
            return Err("Unknown structure");
        }
        if moving
            .and_then(|id| self.entity_id(&piece_label(id, p)))
            .and_then(|id| self.entity(id))
            .is_some_and(|o| o.carried_by.is_some())
        {
            return Err("In a creature's hands");
        }
        let [w, h] = p.extent();
        let (s, c) = p.yaw.sin_cos();
        for a in [-w, w] {
            for b in [-h, h] {
                let (x, z) = (p.x + c * a + s * b, p.z - s * a + c * b);
                if x.abs() >= 449.
                    || z.abs() >= 449.
                    || self.island_water_at(x, z).is_some()
                    || t.surface().bed_height(x, z).is_none_or(|h| h <= 0.)
                    || (p.kind != "wooden_bridge" && t.surface().obstacle_at(x, z, 0.2))
                {
                    return Err("Needs dry footing");
                }
            }
        }
        if p.kind != "wooden_bridge"
            && (self.island_water_at(p.x, p.z).is_some() || t.surface().obstacle_at(p.x, p.z, 0.2))
        {
            return Err("Under water");
        }
        if v.pieces.iter().any(|(&id, q)| Some(id) != moving && !q.plant() && p.overlaps(q)) {
            return Err("Overlaps another structure");
        }
        let [ex, ez] = crate::sanctuary::EMBERSTONE_XZ;
        if p.distance(ex, ez) <= 0.45 || self.overlaps_orchard(p) {
            return Err("Protected landmark or garden");
        }
        let mut count = 0;
        for (i, row) in island_dressing().iter().enumerate() {
            if v.cleared.contains(&i) || p.distance(row.position[0], row.position[2]) > 0.45 {
                continue;
            }
            if clearable(&row.kind) {
                count += 1;
            }
            if matches!(row.kind.as_str(), "ancient_mother_tree" | "volcanic_emberstone") {
                return Err("Protected landmark or garden");
            }
        }
        Ok(count + v.pieces.values().filter(|q| q.plant() && p.distance(q.x, q.z) < 0.45).count())
    }
    pub fn shape_island(&mut self, edit: Shape) -> Result<Arc<Village>, &'static str> {
        let old = self.village_snapshot();
        let mut v = (*old).clone();
        let t = self.terrain().ok_or("No terrain")?;
        let s = t.surface();
        match edit {
            Shape::Place(mut p, id) => {
                self.preview_piece(&p, id)?;
                let center = [p.x, p.z];
                let height = s.bed_height(p.x, p.z).ok_or("Outside island")?;
                let reach = p.extent()[0].hypot(p.extent()[1]) + 1.8;
                if p.kind != "wooden_bridge" {
                    let water = Arc::make_mut(&mut v.water);
                    water.open(t, center, reach);
                    let relief = Arc::make_mut(&mut v.terrain);
                    for (k, _) in land::disk(center, reach) {
                        let [x, z] = land::point(k);
                        let d = p.distance(x, z);
                        if d > 1.65 || protected_foundation(&old, x, z, id) {
                            continue;
                        }
                        let h = s.bed_height(x, z).unwrap_or(height);
                        let u = ((1.65 - d) / 1.15).clamp(0., 1.);
                        let new_h = h + (height - h) * u * u * (3. - 2. * u);
                        relief.heights.insert(k, new_h);
                        if new_h > h {
                            if let Some(depth) = water.depth.get_mut(&k) {
                                *depth = (*depth - (new_h - h)).max(0.);
                            }
                        }
                        if d <= 0.35 {
                            relief.finish.insert(k, 1);
                        }
                    }
                }
                for (i, r) in island_dressing().iter().enumerate() {
                    if clearable(&r.kind) && p.distance(r.position[0], r.position[2]) < 0.45 {
                        v.cleared.insert(i);
                    }
                }
                v.pieces.retain(|_, q| !q.plant() || p.distance(q.x, q.z) >= 0.45);
                // Move supplies a new pose, but the construction began at placement.
                p.born = id.map_or(self.tick.raw(), |key| old.pieces[&key].born);
                let key = id.unwrap_or_else(|| {
                    v.next += 1;
                    v.next - 1
                });
                v.pieces.insert(key, p);
                if id.is_none() {
                    v.forming.insert(key, 0.);
                }
            }
            Shape::Remove(id) => {
                v.pieces.remove(&id).ok_or("Select a structure")?;
            }
            Shape::Paint { tool, center, radius, strength, softness, target } => {
                if !brush_valid(center, radius, strength) || !softness.is_finite() || !target.is_finite() {
                    return Err("Invalid brush");
                }
                if tool == Brush::Pour && v.clay <= 0. {
                    return Err("Scoop some clay first");
                }
                let water = Arc::make_mut(&mut v.water);
                if !matches!(tool, Brush::Soil | Brush::Grass | Brush::Sand | Brush::Stone | Brush::Restore) {
                    water.open(t, center, radius);
                }
                Arc::make_mut(&mut v.terrain).sculpt_masked(
                    s,
                    land::BrushStroke { tool, radius, strength, softness },
                    land::paint_samples(center, radius, target),
                    &mut v.clay,
                    water,
                    |_, [x, z]| protected_foundation(&old, x, z, None),
                );
                if matches!(tool, Brush::Soil | Brush::Stone) {
                    v.clear_for_paving(center, center, radius);
                }
            }
            Shape::Path { tool, start, end, radius } => {
                let finish = tool.finish();
                if (finish.is_none() && tool != Brush::Restore)
                    || !brush_footprint_valid(start, radius)
                    || !brush_footprint_valid(end, radius)
                {
                    return Err("Invalid path");
                }
                // A path only edits the finish, even on a protected foundation.
                let (a, b) = if start < end { (start, end) } else { (end, start) };
                let mut edits = land::segment_samples(a, b, radius);
                edits.retain(|&(k, d, _)| d < radius && old.terrain.finish.get(&k).copied() != finish);
                if matches!(tool, Brush::Soil | Brush::Stone) {
                    v.clear_for_paving(a, b, radius);
                }
                if edits.is_empty() && v.cleared.len() == old.cleared.len() && v.pieces.len() == old.pieces.len() {
                    return Err(if finish.is_none() { "No path here" } else { "Path already here" });
                }
                let map = &mut Arc::make_mut(&mut v.terrain).finish;
                for (k, _, _) in edits {
                    if let Some(material) = finish {
                        map.insert(k, material);
                    } else {
                        map.remove(&k);
                    }
                }
            }
            Shape::Ramp { start, end, radius, softness } => {
                if !brush_footprint_valid(start, radius)
                    || !brush_footprint_valid(end, radius)
                    || !(0. ..=1.).contains(&softness)
                {
                    return Err("Invalid ramp");
                }
                let water = Arc::make_mut(&mut v.water);
                let samples = land::ramp_samples(t, water, start, end, radius)?;
                // Also protect the supporting vertices of new and moved orchard frames.
                let beds: Vec<_> = self.ecology.orchard_beds.iter().map(|bed| bed_center(bed.tile)).collect();
                let volume = Arc::make_mut(&mut v.terrain).sculpt_masked(
                    s,
                    land::BrushStroke { tool: Brush::Ramp, radius, strength: 1., softness },
                    samples,
                    &mut v.clay,
                    water,
                    |_, [x, z]| {
                        protected_foundation(&old, x, z, None)
                            || beds.iter().any(|&[bx, bz]| {
                                (x - bx).abs() <= BED_HALF[0] + land::STEP && (z - bz).abs() <= BED_HALF[1] + land::STEP
                            })
                    },
                );
                if volume == 0. {
                    return Err("No height change. Try open ground.");
                }
            }
            Shape::Grow { kind, center, radius, density, erase } => {
                if !brush_valid(center, radius, density) || (!FLORA.contains(&kind.as_str()) && kind != "mixed") {
                    return Err("Invalid planting");
                }
                let hit = |x: f32, z: f32, k: &str| {
                    (x - center[0]).hypot(z - center[1]) <= radius && (kind == "mixed" || k == kind)
                };
                if erase {
                    for (i, r) in island_dressing().iter().enumerate() {
                        if FLORA.contains(&r.kind.as_str()) && hit(r.position[0], r.position[2], &r.kind) {
                            v.cleared.insert(i);
                        }
                    }
                    v.pieces.retain(|_, p| !p.plant() || !hit(p.x, p.z, &p.kind));
                } else {
                    let mut seed = self.seed ^ v.next.wrapping_mul(7919) ^ self.tick.raw();
                    let mut rand = || {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        (seed >> 40) as f32 / 16777216.
                    };
                    let n = (radius * radius * density * 0.65).clamp(1., 128.) as usize;
                    for i in 0..n {
                        let angle = rand() * std::f32::consts::TAU;
                        let r = if i == 0 { 0. } else { rand().sqrt() * radius };
                        let (x, z) = (center[0] + angle.cos() * r, center[1] + angle.sin() * r);
                        let species =
                            if kind == "mixed" { FLORA[(rand() * FLORA.len() as f32) as usize] } else { kind.as_str() };
                        let wet = pond_plant(species);
                        if x.abs() > 448.
                            || z.abs() > 448.
                            || self.island_water_at(x, z).is_some() != wet
                            || (!wet && !t.walkable(x, z))
                            || protected_landmark(x, z, false)
                            || v.pieces.values().any(|q| q.distance(x, z) < 0.4)
                        {
                            continue;
                        }
                        let p = Piece {
                            kind: species.into(),
                            x,
                            z,
                            yaw: rand() * 6.2831855,
                            scale: 0.78 + rand() * 0.44,
                            born: self.tick.raw(),
                        };
                        // Use the actual beds, including moved planters. Skip only
                        // this sample so a stroke can still plant alongside a rail.
                        if self.overlaps_orchard(&p) {
                            continue;
                        }
                        v.growth.insert(v.next, 0.);
                        v.pieces.insert(v.next, p);
                        v.next += 1;
                    }
                    if v.next == old.next {
                        return Err("Needs open, suitable ground");
                    }
                }
            }
        }
        self.restore_village(Arc::new(v))?;
        Ok(old)
    }
}
fn brush_footprint_valid([x, z]: [f32; 2], r: f32) -> bool {
    x.abs() < 449. && z.abs() < 449. && (0.5..=40.).contains(&r)
}
fn brush_valid(center: [f32; 2], r: f32, a: f32) -> bool {
    brush_footprint_valid(center, r) && (0.01..=8.).contains(&a)
}
impl Piece {
    fn valid(&self) -> bool {
        self.x.abs() <= 450. && self.z.abs() <= 450. && self.yaw.is_finite() && (0.1..=10.).contains(&self.scale)
    }
}

impl Village {
    pub fn latest(&self) -> u64 {
        self.next.saturating_sub(1)
    }
    pub fn includes_row(&self, index: usize) -> bool {
        !self.cleared.contains(&index) && !STRUCTURES.contains(&island_dressing()[index].kind.as_str())
    }
    pub fn duration(p: &Piece) -> f32 {
        (10. + (p.radius() - 0.65).max(0.) * 10.).min(40.)
    }
    pub fn progress(&self, id: u64) -> f32 {
        self.forming.get(&id).or_else(|| self.growth.get(&id)).copied().unwrap_or(1.)
    }
    fn clear_for_paving(&mut self, a: [f32; 2], b: [f32; 2], radius: f32) {
        let hit = |x, z| land::segment_distance(a, b, x, z) < radius;
        for (i, r) in island_dressing().iter().enumerate() {
            if clearable(&r.kind) && hit(r.position[0], r.position[2]) {
                self.cleared.insert(i);
            }
        }
        self.pieces.retain(|_, p| !p.plant() || !hit(p.x, p.z));
    }
    fn sync_spans(&mut self) {
        let r = Arc::make_mut(&mut self.terrain);
        r.replace_bridge = true;
        r.bridges = self
            .pieces
            .iter()
            .filter(|(id, p)| p.kind == "wooden_bridge" && !self.forming.contains_key(id))
            .map(|(_, p)| p.span())
            .collect();
    }
    fn valid(&self) -> bool {
        let max_cell = 1281 * 1281;
        self.clay.is_finite()
            && self.clay >= 0.
            && self.pieces.iter().all(|(&id, p)| {
                id > 0 && id < self.next && p.valid() && (p.plant() || STRUCTURES.contains(&p.kind.as_str()))
            })
            && self
                .forming
                .iter()
                .chain(&self.growth)
                .all(|(id, t)| self.pieces.contains_key(id) && (0. ..=1.).contains(t))
            && self.forming.keys().all(|id| !self.growth.contains_key(id))
            && self.cleared.iter().all(|&i| island_dressing().get(i).is_some_and(|r| clearable(&r.kind)))
            && self.terrain.heights.iter().all(|(&k, &h)| k < max_cell && (-500. ..=500.).contains(&h))
            && self.terrain.finish.keys().all(|&k| k < max_cell)
            && self.terrain.springs.iter().all(|&k| k < max_cell)
            && self.terrain.drains.iter().all(|&k| k < max_cell)
            && self.terrain.bridges.iter().all(|b| {
                b.center[0].is_finite()
                    && b.center[1].is_finite()
                    && b.yaw.is_finite()
                    && b.length.is_finite()
                    && b.length > 0.
            })
            && self.water.depth.iter().all(|(&k, &d)| k < max_cell && (0. ..=256.).contains(&d))
    }
}
impl HeadlessWorld {
    fn village(&self) -> Option<&Village> {
        self.island_dressing_state()?.village.as_deref()
    }
    pub(in crate::headless) fn restore_relief(&mut self) -> Result<(), ScaffoldContractError> {
        let Some(v) = self.island_dressing_state().and_then(|s| s.village.clone()) else { return Ok(()) };
        if !v.valid() {
            return Err(ScaffoldContractError::InvalidId);
        }
        let terrain = self.terrain.as_mut().ok_or(ScaffoldContractError::InvalidId)?;
        land::install(terrain, v.terrain.clone(), v.water.clone());
        Ok(())
    }
    pub(in crate::headless) fn village_shelter(&self, p: Vec3f) -> Option<crate::IslandShelter> {
        self.island_floor_contact(p)?;
        self.village_cover(p)
    }
    pub(in crate::headless) fn village_cover(&self, p: Vec3f) -> Option<crate::IslandShelter> {
        let Some(v) = self.village() else { return super::super::island_life::shelter_at(p, self.pavilion_xz()) };
        if v.pieces
            .iter()
            .any(|(id, q)| q.kind == "hearth_pavilion" && !v.forming.contains_key(id) && q.distance(p.x, p.z) <= 0.)
        {
            return Some(crate::IslandShelter::Pavilion);
        }
        super::super::island_life::shelter_at(p, [f32::MAX; 2])
    }
    pub(in crate::headless) fn is_pavilion_hearth_object(&self, object: &WorldObject) -> bool {
        if object.label == "island-landmark-pavilion_hearth" {
            return true;
        }
        self.village().is_some_and(|v| {
            v.pieces.iter().any(|(&id, p)| {
                p.kind == "hearth_pavilion" && !v.forming.contains_key(&id) && piece_label(id, p) == object.label
            })
        })
    }
    pub(in crate::headless) fn village_warmth(&self, p: Vec3f, r: f32) -> bool {
        self.village().map_or_else(
            || self.near_ground_source(p, self.hearth_xz(), r),
            |v| {
                v.pieces.iter().any(|(id, q)| {
                    q.kind == "hearth_pavilion"
                        && !v.forming.contains_key(id)
                        && self.near_ground_source(p, q.hearth(), r)
                })
            },
        )
    }
    fn relabel_produce(&mut self, fruit: WorldEntityId, mut name: String) {
        while self.labels.contains_key(&name) {
            name.push('-');
        }
        let object = self.objects.get_mut(&fruit.raw()).unwrap();
        self.labels.remove(&object.label);
        self.labels.insert(name.clone(), fruit);
        object.label = name;
    }

    // Record the transfer on successful set-down, including the release
    // inside store_held_item. A failed pickup never changes ownership.
    pub(in crate::headless) fn finish_village_pickup(&mut self, item: WorldEntityId, destination: ReleaseTo) {
        let Some(o) = self.entity(item) else { return };
        let care = self.island_care(item);
        if care.is_some_and(|c| c.kind == IslandCareKind::LeafBoat) {
            // Resolve the approved X/Z now, before a paused save or satchel transfer.
            if let Some(y) = self.terrain().and_then(|t| Self::leaf_boat_height(t, o.position.x, o.position.z)) {
                self.objects.get_mut(&item.raw()).unwrap().position.y = y;
            }
            return;
        }
        if let Some(care) = care.filter(|c| matches!(c.kind, IslandCareKind::Lantern | IslandCareKind::Nest)) {
            // Like storage, carrying a finished prop away releases its footprint.
            // A lift and release in place still belongs to the building.
            let Some(v) = self.village() else { return };
            let Some((&id, _)) = v.pieces.iter().find(|&(&id, p)| {
                p.kind == care.kind.asset()
                    && (destination == ReleaseTo::Satchel || (p.x, p.z) != (o.position.x, o.position.z))
                    && piece_label(id, p) == o.label
            }) else {
                return;
            };
            let v = Arc::make_mut(self.dressing_mut().village.as_mut().unwrap());
            v.pieces.remove(&id);
            v.revision = v.revision.wrapping_add(1);
            return;
        }
        self.claim_village_produce(item, false);
    }

    pub(in crate::headless) fn claim_village_produce(&mut self, item: WorldEntityId, rolled: bool) {
        let Some(o) = self.entity(item).filter(|o| o.kind == WorldObjectKind::Food) else { return };
        let Some(id) = o.label.strip_prefix("village-fruit-").and_then(|s| s.parse::<u64>().ok()) else { return };
        if let Some(p) = self.village().and_then(|v| v.pieces.get(&id)) {
            let label = if rolled { rolled_label(id, p) } else { format!("village-picked-{id}") };
            self.relabel_produce(item, label);
        }
    }

    fn picked_produce(&self, id: u64) -> Option<WorldEntityId> {
        self.entity_id(&format!("village-picked-{id}")).filter(|&fruit| self.island_food(fruit).is_some())
    }

    fn has_harvest(&self, id: u64, p: &Piece) -> bool {
        self.picked_produce(id).is_some() || self.entity_id(&rolled_label(id, p)).is_some()
    }

    pub(super) fn produce_slot_taken(&self, label: &str) -> bool {
        produce_source(label).is_some_and(|id| {
            self.entity_id(&format!("village-fruit-{id}")).is_some()
                || self.village().and_then(|v| v.pieces.get(&id)).is_none_or(|p| self.has_harvest(id, p))
        })
    }

    pub fn restore_village(&mut self, design: Arc<Village>) -> Result<(), &'static str> {
        let state = self
            .island_dressing_state()
            .filter(|s| s.editing_ball.is_none() && self.player_held_object().is_none())
            .ok_or("Put down the held object first")?;
        let mut staged = self.clone();
        let mut v = (*design).clone();
        let old = self.village_snapshot();
        v.revision = old.revision.wrapping_add(1);
        // A collected prop still owns its label, whether loose or packed.
        // History must neither pull it back nor build a second copy.
        v.pieces.retain(|&id, p| {
            if old.pieces.contains_key(&id) || !matches!(p.kind.as_str(), "camp_lantern" | "woven_nest_bed") {
                return true;
            }
            let label = piece_label(id, p);
            self.entity_id(&label).is_none() && !state.satchel.values().any(|item| item.object.label == label)
        });
        // Undoing the original placement must not give the next build the
        // loose object's label. Ordinary removed pieces can still reuse IDs.
        if v.next < old.next {
            let live = state.care.keys().filter_map(|id| self.objects.get(id).map(|o| &o.label));
            let packed = state.satchel.values().map(|item| &item.object.label);
            for id in live.chain(packed).filter_map(|label| label.strip_prefix("village-")?.parse::<u64>().ok()) {
                if id < old.next && !old.pieces.contains_key(&id) {
                    v.next = v.next.max(id + 1);
                }
            }
        }
        v.growth.retain(|id, _| v.pieces.contains_key(id));
        v.forming.retain(|id, _| v.pieces.contains_key(id));
        for (&id, p) in &v.pieces {
            let current = old.pieces.get(&id);
            // A moved footprint still has to clear beds planted since the edit.
            if current != Some(p) && self.overlaps_orchard(p) {
                return Err("Protected landmark or garden");
            }
            // Restore the pose while keeping work done since the edit. Piece
            // numbers can be reused after undo. Plants have no Move operation.
            let (target, live) = if p.plant() {
                if current != Some(p) || !v.growth.contains_key(&id) {
                    continue;
                }
                (&mut v.growth, &old.growth)
            } else {
                if current.is_none_or(|q| q.kind != p.kind || q.scale != p.scale || q.born != p.born) {
                    continue;
                }
                (&mut v.forming, &old.forming)
            };
            if let Some(&progress) = live.get(&id) {
                target.insert(id, progress);
            } else {
                target.remove(&id);
            }
        }
        if old.cleared.difference(&v.cleared).any(|&i| {
            let row = &island_dressing()[i];
            self.ecology.orchard_beds.iter().any(|bed| authored_tree_hits_bed(row, bed_center(bed.tile)))
        }) {
            return Err("Protected landmark or garden");
        }
        v.sync_spans();
        if !v.valid() {
            return Err("Invalid island design");
        }
        staged.apply_design(&old, Arc::new(v)).map_err(|_| "No safe ground nearby")?;
        *self = staged;
        Ok(())
    }
    fn apply_design(&mut self, old: &Village, v: Arc<Village>) -> Result<(), ScaffoldContractError> {
        let err = ScaffoldContractError::InvalidActionDecision;
        let old_terrain = self.terrain().ok_or(ScaffoldContractError::InvalidId)?.clone();
        self.dressing_mut().village = Some(v.clone());
        self.restore_relief()?;
        for &i in v.cleared.difference(&old.cleared) {
            let row = &island_dressing()[i];
            let drop = row.food_drop();
            let name = if drop.is_some() {
                format!("{}-food", row.id)
            } else {
                format!("island-landmark-{}-{}", row.kind, row.id)
            };
            let Some(o) = self.entity_id(&name).and_then(|id| self.entity(id)) else { continue };
            // The label follows the fruit for regrowth. Only the drop still at
            // its original X/Z belongs to the row, regardless of terrain height.
            if o.carried_by.is_none()
                && !o.consumed
                && drop.is_none_or(|(_, at)| (o.position.x, o.position.z) == (at.x, at.z))
            {
                self.editor_remove_object(o.id)?;
            }
        }
        for &i in old.cleared.difference(&v.cleared) {
            let row = &island_dressing()[i];
            if row.food().is_some() || row.growing_food().is_some() {
                let name = format!("{}-food", row.id);
                // Packed food keeps its source and resumes its own clock on release.
                let packed = self
                    .island_dressing_state()
                    .is_some_and(|s| s.satchel.values().any(|item| item.object.label == name));
                if self.entity_id(&name).is_none() && !packed {
                    self.grow_dressed_food(i as u16)?;
                }
            } else if row.kind.contains("boulder") || row.kind == "bramble_thicket" || is_tree(&row.kind) {
                let name = format!("island-landmark-{}-{}", row.kind, row.id);
                if self.entity_id(&name).is_none() {
                    let r = if row.kind == "bramble_thicket" {
                        1.35
                    } else if row.kind.contains("boulder") {
                        0.92
                    } else {
                        AUTHORED_TRUNK_RADIUS
                    } * row.scale;
                    self.clear_circle_occupants(&v, [row.position[0], row.position[2]], r)?;
                    self.spawn_solid(name, row.at(), r, false)?;
                }
            }
        }
        for (&id, p) in &old.pieces {
            if v.pieces.contains_key(&id) {
                continue;
            }
            if let Some(physical) = self.entity_id(&piece_label(id, p)) {
                if self.entity(physical).is_some_and(|o| o.carried_by.is_some()) {
                    return Err(err);
                }
                self.editor_remove_object(physical)?;
            }
            if let Some(fruit) = self.entity_id(&format!("village-fruit-{id}")) {
                if self.entity(fruit).is_some_and(|o| o.carried_by.is_none() && !o.consumed) {
                    self.editor_remove_object(fruit)?;
                }
            }
            // Undo can reuse a piece number. A harvest must neither be
            // removed with its tree nor occupy a future plant's fruit slot.
            if let Some(fruit) = self.picked_produce(id) {
                self.relabel_produce(fruit, format!("harvest-{}", fruit.raw()));
            }
        }
        for item in self.dressing_mut().satchel.values_mut() {
            if item.food.is_some() && produce_source(&item.object.label).is_some_and(|id| !v.pieces.contains_key(&id)) {
                item.object.label = format!("harvest-{}", item.object.id.raw());
            }
        }
        for (&id, p) in &v.pieces {
            let pending = v.forming.contains_key(&id) || v.growth.contains_key(&id);
            if pending {
                if let Some(physical) = self.entity_id(&piece_label(id, p)) {
                    if self.entity(physical).is_some_and(|o| o.carried_by.is_some()) {
                        return Err(err);
                    }
                    self.editor_remove_object(physical)?;
                }
            }
            let changed = old.pieces.get(&id) != Some(p);
            let completing = !pending && (old.forming.contains_key(&id) || old.growth.contains_key(&id));
            if (!p.plant() && (changed || completing)) || (is_tree(&p.kind) && completing) {
                self.clear_occupants(&v, p)?;
            }
            if !pending && (changed || completing) {
                self.activate_piece(id, p)?;
            }
        }
        self.reseat_grounded(&v, Some(&old_terrain))?;
        let primary = Building::ALL
            .into_iter()
            .filter_map(|b| {
                let p = v.pieces.values().find(|p| p.kind == b.asset())?;
                let mut y = self.terrain()?.surface().height(p.x, p.z)?;
                if b == Building::Pavilion {
                    y -= 0.1;
                }
                Some((b, Vec3f::new(p.x, y, p.z)))
            })
            .collect();
        self.dressing_mut().buildings = primary;
        let shelters = self
            .island_life
            .as_ref()
            .unwrap()
            .bodies
            .iter()
            .map(|(&id, b)| {
                let pos = self
                    .organism_registry
                    .get(OrganismId(id))
                    .and_then(|r| self.entity(r.world_entity_id()))
                    .map_or(b.last_position, |o| o.position);
                (id, self.village_shelter(pos))
            })
            .collect::<Vec<_>>();
        for (id, s) in shelters {
            self.island_life.as_mut().unwrap().bodies.get_mut(&id).unwrap().shelter = s;
        }
        Ok(())
    }
    fn spawn_solid(
        &mut self,
        label: String,
        position: Vec3f,
        radius: f32,
        hearth: bool,
    ) -> Result<(), ScaffoldContractError> {
        let id = self.editor_spawn_object(WorldEditorSpawnSpec {
            label,
            kind: WorldObjectKind::Obstacle,
            organism_id: None,
            position,
            radius,
            nutrition: 0.,
            hazard_pain: 0.,
            token_id: None,
        })?;
        if hearth {
            self.apply_hearth_physical_properties(id)
        } else {
            self.neutralize_island_landmark_sensory(id)
        }
    }
    // Shaping changes the layout between ticks. Preserve editor validation
    // and contact cleanup without leaving the edit displacement in perception.
    pub(super) fn place_stationary(&mut self, id: WorldEntityId, pos: Vec3f) -> Result<(), ScaffoldContractError> {
        self.editor_move_object(id, pos)?;
        let object = self.objects.get_mut(&id.raw()).ok_or(ScaffoldContractError::InvalidId)?;
        object.grounded_physical.velocity = Vec3f::ZERO;
        Ok(())
    }
    fn activate_piece(&mut self, id: u64, p: &Piece) -> Result<(), ScaffoldContractError> {
        let name = piece_label(id, p);
        let fire = p.kind == "hearth_pavilion";
        let [x, z] = if fire { p.hearth() } else { [p.x, p.z] };
        let pos = Vec3f::new(x, self.terrain().unwrap().surface().height(x, z).unwrap_or(0.), z);
        if let Some(existing) = self.entity_id(&name) {
            // Restoring a design bypasses preview. It must not teleport the
            // physical source while its owner retains the same grip.
            if self.entity(existing).is_some_and(|o| o.carried_by.is_some()) {
                return Err(ScaffoldContractError::InvalidActionDecision);
            }
            self.place_stationary(existing, pos)?;
            if let Some(c) = self.dressing_mut().care.get_mut(&existing.raw()) {
                c.yaw = p.yaw;
            }
        } else if let Some(kind) = p.care() {
            let note = if kind == IslandCareKind::SingingStone {
                if let Some(index) =
                    id.checked_sub(1).filter(|&i| island_dressing().get(i as usize).is_some_and(|r| r.kind == p.kind))
                {
                    island_dressing()[..index as usize]
                        .iter()
                        .filter(|r| r.care() == Some(IslandCareKind::SingingStone))
                        .count() as u8
                } else {
                    (id % 5) as u8
                }
            } else {
                0
            };
            self.spawn_island_care(name, kind, pos, p.yaw, p.scale, note)?;
        } else if fire
            || is_tree(&p.kind)
            || matches!(p.kind.as_str(), "trail_cairn" | "lineage_shrine" | "celestial_sundial_ring")
        {
            self.spawn_solid(name, pos, if fire { 0.65 } else { 0.36 * p.scale }, fire)?;
        }
        self.grow_produce(id, p)
    }
    // Collect nearby footprints once per due tree, even when every landing is blocked.
    // Movement cores alone miss roots, including those of neighboring authored trees.
    fn tree_drop_obstacles(&self, p: &Piece, reach: f32, fruit_radius: f32) -> Vec<(f32, f32, f32)> {
        let mut disks = Vec::new();
        let mut reserve = |x: f32, z: f32, radius: f32| {
            let gap = radius + fruit_radius;
            if (x - p.x).abs() <= reach + gap && (z - p.z).abs() <= reach + gap {
                disks.push((x, z, gap));
            }
        };
        let village = self.village_snapshot();
        for other in village.pieces.values().filter(|q| q.tree()) {
            reserve(other.x, other.z, root_radius(&other.kind) * other.scale);
        }
        for (i, row) in island_dressing().iter().enumerate() {
            let radius = match row.kind.as_str() {
                // Same stone extents as orchard harvest_radius.
                "mossy_boulder_a" => 1.67,
                "mossy_boulder_b" => 1.96,
                kind => root_radius(kind),
            };
            if radius > 0. && !village.cleared.contains(&i) {
                reserve(row.position[0], row.position[2], radius * row.scale);
            }
        }
        for o in self.objects.values().filter(|o| !o.consumed && o.carried_by.is_none()) {
            reserve(o.position.x, o.position.z, o.radius);
        }
        disks
    }
    fn grow_produce(&mut self, id: u64, p: &Piece) -> Result<(), ScaffoldContractError> {
        if let Some(variety) = produce(&p.kind) {
            let name = format!("village-fruit-{id}");
            if self.entity_id(&name).is_none() && !self.has_harvest(id, p) && !p.needs_water(self) {
                let terrain = self.terrain().unwrap();
                // Terrain walkability alone misses trunks, rocks and hearths.
                // Only test solids when fruit is due. An obstructed site can
                // produce on the usual retry after the obstruction is removed.
                const FRUIT_RADIUS: f32 = 0.2;
                let tree = p.tree();
                let (radii, steps) = if tree {
                    let inner = root_radius(&p.kind) * p.scale + FRUIT_RADIUS + 0.1;
                    ([inner, inner + 0.5], 32)
                } else {
                    ([0.7, 1.2], 8)
                };
                let obstacles = tree.then(|| self.tree_drop_obstacles(p, radii[1], FRUIT_RADIUS));
                let open = |x, z| {
                    terrain.walkable(x, z)
                        && terrain.surface().height(x, z).is_some_and(|y| {
                            let at = Vec3f::new(x, y, z);
                            if let Some(disks) = &obstacles {
                                return disks.iter().all(|&(cx, cz, gap)| (x - cx).hypot(z - cz) > gap)
                                    && self.island_water_at(x, z).is_none()
                                    && self.orchard_side_clear(at);
                            }
                            self.objects.values().all(|o| {
                                o.kind != WorldObjectKind::Obstacle
                                    || o.consumed
                                    || distance(o.position, at) > o.radius + FRUIT_RADIUS
                            })
                        })
                };
                let mut site = None;
                'search: for radius in radii {
                    for step in 0..steps {
                        let angle = p.yaw + step as f32 * (std::f32::consts::TAU / steps as f32);
                        let x = p.x + radius * angle.cos();
                        let z = p.z + radius * angle.sin();
                        if open(x, z) {
                            site = Some((x, z));
                            break 'search;
                        }
                    }
                }
                if site.is_none() && !tree && open(p.x, p.z) {
                    site = Some((p.x, p.z));
                }
                if let Some((x, z)) = site {
                    self.grow_fruit(name, Vec3f::new(x, 0., z), FRUIT_RADIUS, variety)?;
                }
            }
        }
        Ok(())
    }
    pub(super) fn safe_spot(&self, v: &Village, ignore: WorldEntityId, origin: Vec3f, r: f32) -> Option<Vec3f> {
        self.nearby_ground(v, ignore, origin, r, None)
    }

    /// A station's center can hold a ball but would hide the newborn inside
    /// the model. Try the opening first, then alternate sides of the door.
    pub(super) fn station_exit(&self, ball: WorldEntityId, at: Vec3f) -> Option<Vec3f> {
        let village = self.island_dressing_state()?.village.as_deref()?;
        let (_, piece) = village.pieces.iter().find(|(id, p)| {
            matches!(p.kind.as_str(), "egg_incubator_cradle" | "studio")
                && !village.forming.contains_key(id)
                && p.distance(at.x, at.z) < 0.38
        })?;
        let door = std::f32::consts::FRAC_PI_2 - piece.yaw;
        self.nearby_ground(village, ball, Vec3f::new(piece.x, at.y, piece.z), 0.38, Some(door))
    }

    fn nearby_ground(
        &self,
        v: &Village,
        ignore: WorldEntityId,
        origin: Vec3f,
        r: f32,
        door: Option<f32>,
    ) -> Option<Vec3f> {
        let t = self.terrain()?;
        let carrier = self.entity(ignore).and_then(|o| o.organism_id);
        for ring in 1..=64 {
            for i in 0..ring * 6 {
                let step = if door.is_none() {
                    i
                } else if i % 2 == 0 {
                    i / 2
                } else {
                    -(i + 1) / 2
                };
                let angle = door.unwrap_or(0.) + std::f32::consts::TAU * step as f32 / (ring * 6) as f32;
                let (x, z) = (origin.x + ring as f32 * 0.55 * angle.cos(), origin.z + ring as f32 * 0.55 * angle.sin());
                if x.abs() >= 448.
                    || z.abs() >= 448.
                    || !t.walkable(x, z)
                    || self.island_water_at(x, z).is_some()
                    || (door.is_some() && t.surface().obstacle_at(x, z, r))
                    || v.pieces.values().any(|p| {
                        if door.is_some() && p.kind == "hearth_pavilion" {
                            // A Kiln can stand under this open roof. Keep
                            // the baby away from the hearth at its back.
                            let [hx, hz] = p.hearth();
                            return (x - hx).hypot(z - hz) < r + 0.83;
                        }
                        (!p.plant() || is_tree(&p.kind)) && p.distance(x, z) < r + 0.15
                    })
                {
                    continue;
                }
                if self.objects.values().any(|o| {
                    o.id != ignore
                        && !o.consumed
                        && o.carried_by.is_none()
                        && (carrier.is_none() || o.carried_by != carrier)
                        && (x - o.position.x).hypot(z - o.position.z) < r + o.radius + 0.12
                }) {
                    continue;
                }
                return Some(Vec3f::new(x, t.surface().height(x, z)?, z));
            }
        }
        None
    }
    fn relocate(&mut self, v: &Village, id: WorldEntityId) -> Result<(), ScaffoldContractError> {
        let o = self.entity(id).ok_or(ScaffoldContractError::InvalidId)?;
        let organism = o.organism_id;
        let safe = self.safe_spot(v, id, o.position, o.radius).ok_or(ScaffoldContractError::InvalidActionDecision)?;
        self.place_stationary(id, safe)?;
        if let Some(org) = organism {
            let shelter = self.village_shelter(safe);
            if let Some(body) = self.island_life.as_mut().and_then(|life| life.bodies.get_mut(&org.raw())) {
                body.last_position = safe;
                body.shelter = shelter;
            }
        }
        Ok(())
    }
    fn fixed_piece_entities(&self, v: &Village) -> BTreeSet<u64> {
        v.pieces.iter().filter_map(|(&id, p)| self.entity_id(&piece_label(id, p))).map(|id| id.raw()).collect()
    }
    fn is_loose_relocatable(&self, fixed: &BTreeSet<u64>, o: &WorldObject) -> bool {
        if fixed.contains(&o.id.raw()) {
            return false;
        }
        if let Some(care) = self.island_care(o.id) {
            return care.kind.portable() && care.kind != IslandCareKind::LeafBoat;
        }
        matches!(
            o.kind,
            WorldObjectKind::Agent
                | WorldObjectKind::Food
                | WorldObjectKind::Ball
                | WorldObjectKind::Token
                | WorldObjectKind::ActivityToy
        )
    }
    fn clear_circle_occupants(
        &mut self,
        v: &Village,
        [cx, cz]: [f32; 2],
        radius: f32,
    ) -> Result<(), ScaffoldContractError> {
        let fixed = self.fixed_piece_entities(v);
        let editing = self.island_dressing_state().and_then(|s| s.editing_ball);
        let ids = self
            .objects
            .values()
            .filter(|o| {
                !o.consumed
                    && o.carried_by.is_none()
                    && Some(o.id) != self.player_held_object()
                    && Some(o.id) != editing
                    && self.is_loose_relocatable(&fixed, o)
                    && (o.position.x - cx).hypot(o.position.z - cz) < radius + o.radius + 0.12
            })
            .map(|o| o.id)
            .collect::<Vec<_>>();
        for id in ids {
            self.relocate(v, id)?;
        }
        Ok(())
    }
    fn clear_occupants(&mut self, v: &Village, p: &Piece) -> Result<(), ScaffoldContractError> {
        let fixed = self.fixed_piece_entities(v);
        let editing = self.island_dressing_state().and_then(|s| s.editing_ball);
        let ids = self
            .objects
            .values()
            .filter(|o| {
                !o.consumed
                    && o.carried_by.is_none()
                    && Some(o.id) != self.player_held_object()
                    && Some(o.id) != editing
                    && !fixed.contains(&o.id.raw())
                    && !matches!(o.kind, WorldObjectKind::Obstacle | WorldObjectKind::Hazard)
                    && self.island_care(o.id).is_none_or(|c| c.kind != IslandCareKind::LeafBoat)
                    && p.distance(o.position.x, o.position.z) < o.radius + 0.12
            })
            .map(|o| o.id)
            .collect::<Vec<_>>();
        for id in ids {
            self.relocate(v, id)?;
        }
        Ok(())
    }
    fn reseat_grounded(
        &mut self,
        v: &Village,
        old_terrain: Option<&crate::WorldTerrain>,
    ) -> Result<(), ScaffoldContractError> {
        let terrain = self.terrain().ok_or(ScaffoldContractError::InvalidId)?;
        let s = terrain.surface();
        let flood_only = old_terrain.is_none();
        let fixed = self.fixed_piece_entities(v);
        let editing = self.island_dressing_state().and_then(|s| s.editing_ball);
        let moves = self
            .objects
            .values()
            .filter_map(|o| {
                if o.consumed
                    || o.carried_by.is_some()
                    || Some(o.id) == self.player_held_object()
                    || Some(o.id) == editing
                {
                    return None;
                }
                let mut pos = o.position;
                let k = land::at(pos.x, pos.z);
                let flood = v.water.depth.contains_key(&k);
                if flood_only && !flood {
                    return None;
                }
                if self.island_care(o.id).is_some_and(|c| c.kind == IslandCareKind::LeafBoat) {
                    // Both a masked dry cell and the unedited river have no
                    // flood height. Compare their actual supports on edit/undo.
                    let y = Self::leaf_boat_height(terrain, pos.x, pos.z)?;
                    if old_terrain.is_some_and(|old| Self::leaf_boat_height(old, pos.x, pos.z) == Some(y)) {
                        return None;
                    }
                    if (y - pos.y).abs() > 0.001 {
                        pos.y = y;
                        return Some((o.id, Some(pos)));
                    }
                    return None;
                }
                let contact = s.height(pos.x, pos.z)?;
                let new_water = s.water_height_at(pos.x, pos.z);
                let (surface_changed, became_unwalkable) = if let Some(old) = old_terrain {
                    let old_s = old.surface();
                    let old_contact = old_s.height(pos.x, pos.z).unwrap_or(contact);
                    let old_water = old_s.water_height_at(pos.x, pos.z);
                    let surface_changed = (contact - old_contact).abs() > 0.001;
                    let water_changed = match (old_water, new_water) {
                        (Some(a), Some(b)) => (a - b).abs() > 0.001,
                        (None, None) => false,
                        _ => true,
                    };
                    let became_unwalkable = !s.walkable(pos.x, pos.z) && old_s.walkable(pos.x, pos.z);
                    if !surface_changed && !water_changed && !became_unwalkable {
                        return None;
                    }
                    (surface_changed, became_unwalkable)
                } else {
                    (false, false)
                };
                let loose = self.is_loose_relocatable(&fixed, o);
                let deep_flood = flood && new_water.is_some_and(|h| h > contact + 0.22);
                let unsafe_site = loose && (deep_flood || (!flood_only && became_unwalkable));
                if unsafe_site {
                    return Some((o.id, None));
                }
                if !flood_only && surface_changed && (contact - pos.y).abs() > 0.001 {
                    pos.y = contact;
                    return Some((o.id, Some(pos)));
                }
                None
            })
            .collect::<Vec<_>>();
        for (id, dest) in moves {
            if let Some(pos) = dest {
                let organism = self.objects.get(&id.raw()).and_then(|o| o.organism_id);
                self.objects.get_mut(&id.raw()).unwrap().position = pos;
                if let Some(org) = organism {
                    self.sync_carried_pose(org)?;
                    if let Some(body) = self.island_life.as_mut().and_then(|life| life.bodies.get_mut(&org.raw())) {
                        body.last_position.y = pos.y;
                    }
                }
            } else if let Err(e) = self.relocate(v, id) {
                if !flood_only {
                    return Err(e);
                }
            }
        }
        Ok(())
    }
    pub fn advance_shaping(
        &mut self,
        seconds: f32,
        held: Option<u64>,
        growth: Option<([f32; 2], f32)>,
    ) -> Result<(), ScaffoldContractError> {
        let Some(current) = self.island_dressing_state().and_then(|s| s.village.as_ref()) else { return Ok(()) };
        // A drained bed can stay dry for days. Avoid cloning the village
        // every frame when there is nothing left to advance.
        if !seconds.is_finite()
            || seconds <= 0.
            || (current.forming.is_empty() && current.growth.keys().all(|id| current.pieces[id].needs_water(self)))
        {
            return Ok(());
        }
        let mut v = (**current).clone();
        let mut done = Vec::new();
        for (&id, t) in &mut v.forming {
            *t += seconds / if held == Some(id) { 2.4 } else { Village::duration(&v.pieces[&id]) };
            if *t >= 1. {
                done.push(id)
            }
        }
        for (&id, t) in &mut v.growth {
            let p = &v.pieces[&id];
            // The same water needed to plant a lotus or reeds must still be
            // at the root. Draining leaves the plant and its progress intact.
            if p.needs_water(self) {
                continue;
            }
            let accelerated = growth.is_some_and(|([x, z], r)| (p.x - x).hypot(p.z - z) <= r);
            *t += seconds
                / if accelerated {
                    1.6
                } else if is_tree(&p.kind) {
                    80.
                } else {
                    32.
                };
            if *t >= 1. {
                done.push(id)
            }
        }
        if !done.is_empty() {
            for &id in &done {
                v.forming.remove(&id);
                v.growth.remove(&id);
            }
            v.revision += 1;
            v.sync_spans();
            let old = self.village_snapshot();
            let mut staged = self.clone();
            staged.apply_design(&old, Arc::new(v))?;
            *self = staged;
        } else {
            self.dressing_mut().village = Some(Arc::new(v));
        }
        Ok(())
    }
    pub(super) fn advance_village(&mut self) -> Result<(), ScaffoldContractError> {
        if self.village().is_none() || !self.tick.raw().is_multiple_of(3) {
            return Ok(());
        }
        let mut v = self.village_snapshot();
        if self.tick.raw().is_multiple_of(120) {
            for (&id, p) in &v.pieces {
                if p.plant() && !v.growth.contains_key(&id) {
                    self.grow_produce(id, p)?;
                }
            }
        }
        if (!v.water.depth.is_empty() || !v.terrain.springs.is_empty())
            && Arc::make_mut(&mut Arc::make_mut(&mut v).water).step(self.terrain().unwrap().surface())
        {
            // A stationary Hand gets no new mouse sample. Keep both halves of
            // the hold in step with the changing river before a save can see it.
            let floating = self.player_hold.as_ref().and_then(|hold| {
                let p = hold.last_ground;
                if !v.water.depth.contains_key(&land::at(p.x, p.z))
                    || self.island_care(hold.object_id)?.kind != IslandCareKind::LeafBoat
                {
                    return None;
                }
                Some((hold.object_id, p, Self::leaf_boat_height(self.terrain()?, p.x, p.z)?))
            });
            self.dressing_mut().village = Some(v.clone());
            self.restore_relief()?;
            if let Some((id, p, before)) = floating {
                let y = Self::leaf_boat_height(self.terrain().unwrap(), p.x, p.z)
                    .ok_or(ScaffoldContractError::InvalidId)?;
                if before != y {
                    let o = self.objects.get_mut(&id.raw()).ok_or(ScaffoldContractError::InvalidId)?;
                    o.position.y = y + 1.3;
                    self.player_hold.as_mut().unwrap().last_ground.y = y;
                }
            }
            self.reseat_grounded(&v, None)?;
        }
        Ok(())
    }
}
// Outer wood/root reach at ground level across the island-v2 GLB detail levels,
// rounded up in metres at unit scale. Only used to site new loose tree fruit.
fn root_radius(kind: &str) -> f32 {
    match kind {
        "hearth_oak" => 3.42,
        "highland_pine" => 2.03,
        "lantern_pear_tree" => 1.36,
        "golden_peach_tree" => 0.96,
        "sun_fig_tree" => 2.18,
        "silver_birch" => 1.33,
        "autumn_maple" => 1.83,
        "river_willow" => 3.57,
        "coastal_cypress" => 3.64,
        "ancient_mother_tree" => 8.56,
        _ => 0.,
    }
}
fn is_tree(k: &str) -> bool {
    FLORA[..9].contains(&k)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{create_canonical_new_game, CanonicalNewGameConfig};
    fn world() -> HeadlessWorld {
        let config = CanonicalNewGameConfig::phase3(20261209, 4).unwrap();
        let f = alife_core::FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut w = create_canonical_new_game(&config, &f).unwrap().world;
        w.enable_island_v2_for_new_game().unwrap();
        w
    }
    fn reload(w: &HeadlessWorld) -> HeadlessWorld {
        let bytes = serde_json::to_vec(&w.save_state()).unwrap();
        HeadlessWorld::from_save_state(&serde_json::from_slice(&bytes).unwrap()).unwrap()
    }
    fn free(w: &HeadlessWorld, kind: &str) -> Piece {
        for x in 60..140 {
            for z in 160..210 {
                let p = Piece { kind: kind.into(), x: x as f32, z: z as f32, yaw: 0.4, scale: 1., born: 0 };
                if w.preview_piece(&p, None).is_ok() && w.terrain().unwrap().walkable(p.x, p.z) {
                    return p;
                }
            }
        }
        panic!("no site")
    }
    fn brush(tool: Brush, p: &Piece) -> Shape {
        Shape::Paint { tool, center: [p.x, p.z], radius: 3., strength: 0.8, softness: 0.7, target: 0. }
    }

    #[test]
    fn harvest_clears_the_authored_rail_before_first_hand_pickup() {
        use crate::orchard::OrchardReceipt;
        let mut w = HeadlessWorld::new(26);
        w.enable_island_v2_for_new_game().unwrap();
        w.tick = Tick::new(440);
        let tile = VoxelTileCoord::new(116, 83);
        // The first tile center (116.5, 84.5) is 0.725 m south of this
        // off-center bed, inside its 0.61..0.75 m timber rail.
        let OrchardReceipt::Picked(pear) = w.tend_orchard(tile).unwrap() else { panic!("expected a pear") };
        let at = w.entity(pear).unwrap().position;
        assert_eq!((at.x, at.z), (116.5, 82.5));
        assert_eq!(Some(at.y), w.terrain().unwrap().surface().height(at.x, at.z));
        let bed = *w.ecology.orchard_beds.iter().find(|b| b.tile == tile).unwrap();
        assert_eq!(bed.last_fruit, Some(pear));
        assert!(!w.orchard_crop_clears_planter(bed, tile));
        assert_eq!(w.player_held_object(), None);
        w.begin_player_hold(pear).unwrap();
        assert_eq!(w.player_held_object(), Some(pear));
    }

    #[test]
    fn harvest_skips_end_rails_and_retries_after_shaper_removal() {
        use crate::orchard::{OrchardGesture, OrchardReceipt};
        let mut w = HeadlessWorld::new(26);
        w.enable_island_v2_for_new_game().unwrap();
        let tile = VoxelTileCoord::new(110, 83);
        assert_eq!(w.tend_orchard(tile), Ok(OrchardReceipt::Sown));
        w.tick = Tick::new(440);
        // With south occupied, the old second choice was inside the east rail.
        let mut busy = w.clone();
        busy.spawn_toy("south", Vec3f::new(110.5, 0., 84.5), true).unwrap();
        let OrchardReceipt::Picked(pear) = busy.tend_orchard(tile).unwrap() else { panic!("expected a pear") };
        let at = busy.entity(pear).unwrap().position;
        assert_eq!((at.x, at.z), (110.5, 82.5));
        busy.begin_player_hold(pear).unwrap();
        assert_eq!(busy.player_held_object(), Some(pear));

        // A forming lamp can occupy that same landing without an object yet.
        let lamp = Piece {
            kind: "camp_lantern".into(),
            x: 110.5,
            z: 84.85,
            yaw: std::f32::consts::FRAC_PI_4,
            scale: 1.,
            born: 0,
        };
        w.shape_island(Shape::Place(lamp, None)).unwrap();
        let id = w.village_snapshot().latest();
        for (x, z) in [(110.5, 82.5), (109.5, 82.5), (111.5, 82.5), (109.5, 84.5), (111.5, 84.5)] {
            w.spawn_toy(&format!("block-{x}-{z}"), Vec3f::new(x, 0., z), true).unwrap();
        }
        let before = (w.ecology.orchard_beds.clone(), w.object_count());
        assert_eq!(w.orchard_gesture(tile), Some(OrchardGesture::Watch));
        assert_eq!(w.tend_orchard(tile), Ok(OrchardReceipt::Watching));
        assert_eq!((w.ecology.orchard_beds.clone(), w.object_count()), before);
        w.shape_island(Shape::Remove(id)).unwrap();
        assert_eq!(w.orchard_gesture(tile), Some(OrchardGesture::Pick));
        let OrchardReceipt::Picked(pear) = w.tend_orchard(tile).unwrap() else { panic!("expected a pear") };
        let at = w.entity(pear).unwrap().position;
        assert_eq!((at.x, at.z), (110.5, 84.5));
    }

    #[test]
    fn harvest_avoids_the_stone_beyond_a_boulder_core() {
        use crate::orchard::OrchardReceipt;
        let mut w = HeadlessWorld::new(26);
        w.enable_island_v2_for_new_game().unwrap();
        let tile = VoxelTileCoord::new(88, 76);
        assert_eq!(w.tend_orchard(tile), Ok(OrchardReceipt::Sown));
        w.tick = Tick::new(440);
        let OrchardReceipt::Picked(pear) = w.tend_orchard(tile).unwrap() else { panic!("expected a pear") };
        let at = w.entity(pear).unwrap().position;
        assert_eq!((at.x, at.z), (88.5, 75.5));
    }

    #[test]
    fn orchard_rejects_pavilion_post_and_frame_overlap_but_keeps_old_beds_tendable() {
        use crate::orchard::{OrchardGesture, OrchardReceipt};
        let mut w = HeadlessWorld::new(26);
        w.enable_island_v2_for_new_game().unwrap();
        let post = VoxelTileCoord::new(98, 182);
        let before = w.ecology.orchard_beds.clone();
        for tile in [post, VoxelTileCoord::new(99, 182), VoxelTileCoord::new(97, 179)] {
            assert_eq!(w.orchard_gesture(tile), None);
            assert!(w.tend_orchard(tile).is_err());
        }
        assert_eq!(w.ecology.orchard_beds, before);
        let clear = VoxelTileCoord::new(100, 182);
        assert_eq!(w.orchard_gesture(clear), Some(OrchardGesture::Sow));
        assert_eq!(w.tend_orchard(clear), Ok(OrchardReceipt::Sown));
        assert_eq!(w.orchard_gesture(VoxelTileCoord::new(102, 182)), None);
        assert!(w.move_building(Building::Chimes, 100.5, 182.5).is_err());

        // Recreate a save with a pre-fix bed at the captured corner.
        let bed = w.ecology.orchard_beds.iter_mut().find(|b| b.tile == clear).unwrap();
        bed.tile = post;
        bed.watered = false;
        w.ecology.orchard_beds.sort_by_key(|b| b.tile);
        let mut w = reload(&w);
        w.tick = Tick::new(80);
        assert_eq!(w.tend_orchard(post), Ok(OrchardReceipt::Watered));
        w.tick = Tick::new(440);
        for tile in [post, VoxelTileCoord::new(101, 187), VoxelTileCoord::new(116, 83)] {
            assert!(matches!(w.tend_orchard(tile), Ok(OrchardReceipt::Picked(_))), "{tile:?}");
        }
    }

    #[cfg(feature = "qualia-village-review")]
    #[test]
    fn orchard_move_releases_the_authored_frame_and_keeps_the_crop() {
        use crate::orchard::OrchardReceipt;
        let mut w = HeadlessWorld::new(26);
        w.enable_island_v2_for_new_game().unwrap();
        let nursery = w.movable_orchard_planter(VoxelTileCoord::new(101, 187)).unwrap();
        assert!(w.reseat_orchard_planter(nursery, VoxelTileCoord::new(98, 182)).is_err());

        let source = w.movable_orchard_planter(VoxelTileCoord::new(116, 83)).unwrap();
        // Hits the off-center authored rail, but misses a tile-centered frame.
        let lamp = Piece { kind: "camp_lantern".into(), x: 118.2, z: 83.775, yaw: 0., scale: 1., born: 0 };
        assert_eq!(w.preview_piece(&lamp, None), Err("Protected landmark or garden"));
        let target = VoxelTileCoord::new(113, 83);
        let moved = w.reseat_orchard_planter(source, target).unwrap();
        assert_eq!(moved, crate::orchard::OrchardBed { tile: target, ..source });
        assert!(w.preview_piece(&lamp, None).is_ok());
        assert!(w.preview_piece(&Piece { x: 113.5, ..lamp }, None).is_err());
        w.tick = Tick::new(440);
        assert!(matches!(w.tend_orchard(target), Ok(OrchardReceipt::Picked(_))));
    }

    fn grow_at(kind: &str, center: [f32; 2], erase: bool) -> Shape {
        Shape::Grow { kind: kind.into(), center, radius: 0.6, density: 1., erase }
    }

    #[test]
    fn orchard_can_expand_past_sixteen_beds_and_keeps_new_plots_after_reload() {
        use crate::orchard::{OrchardGesture, OrchardReceipt};
        let mut w = world();
        let before = w.ecology.orchard_beds.len();
        let mut sites =
            (60..140).step_by(5).flat_map(|x| (160..210).step_by(5).map(move |z| VoxelTileCoord::new(x, z)));
        let mut last = None;
        for _ in 0..17 {
            let tile = sites.find(|&t| w.orchard_gesture(t) == Some(OrchardGesture::Sow)).unwrap();
            assert_eq!(w.tend_orchard(tile), Ok(OrchardReceipt::Sown));
            last = Some(tile);
        }
        assert_eq!(w.ecology.orchard_beds.len(), before + 17);
        let mut restored = reload(&w);
        assert_eq!(restored.ecology.orchard_beds, w.ecology.orchard_beds);
        let last = last.unwrap();
        let at = bed_center(last);
        assert_eq!(restored.shape_island(grow_at("hearth_oak", at, false)), Err("Needs open, suitable ground"));
        assert_eq!(restored.tend_orchard(last), Ok(OrchardReceipt::Watching));
    }

    #[test]
    fn orchard_grow_skips_occupied_samples_and_keeps_clear_ground() {
        use crate::orchard::OrchardReceipt;
        let mut w = HeadlessWorld::new(26);
        w.enable_island_v2_for_new_game().unwrap();
        let tile = VoxelTileCoord::new(110, 83);
        assert_eq!(w.tend_orchard(tile), Ok(OrchardReceipt::Sown));
        let before = w.village_snapshot();
        let beds = w.ecology.orchard_beds.clone();
        // The last sample clips the off-center authored frame at (116.918, 83.775)
        // but misses both its old 1.5 m exclusion circle and a tile-centered frame.
        for at in [[110.5, 83.5], [111.85, 83.5], [118.34, 84.34]] {
            assert_eq!(w.shape_island(grow_at("hearth_oak", at, false)), Err("Needs open, suitable ground"));
        }
        assert_eq!(w.village_snapshot(), before);
        w.shape_island(Shape::Grow {
            kind: "mixed".into(),
            center: [110.5, 83.5],
            radius: 4.,
            density: 1.,
            erase: false,
        })
        .unwrap();
        let after = w.village_snapshot();
        assert!(after.latest() > before.latest());
        for (_, p) in after.pieces.range(before.next..) {
            assert!(!p.overlaps_rect([110.5, 83.5], 0., BED_HALF));
        }
        assert_eq!(w.ecology.orchard_beds, beds);
    }

    #[test]
    fn orchard_grow_reserves_plants_before_and_after_maturity() {
        use crate::orchard::OrchardGesture;
        let mut w = HeadlessWorld::new(26);
        w.enable_island_v2_for_new_game().unwrap();
        let tile = VoxelTileCoord::new(110, 83);
        let at = [111.85, 83.5]; // Trunk clips the rail, clear of the soil center.
        for kind in ["silver_birch", "woodland_fern"] {
            let empty = w.shape_island(grow_at(kind, at, false)).unwrap();
            assert_eq!(w.orchard_gesture(tile), None);
            assert!(w.tend_orchard(tile).is_err());
            assert_eq!(w.orchard_gesture(VoxelTileCoord::new(109, 83)), Some(OrchardGesture::Sow));
            w.advance_shaping(2., None, Some((at, 1.))).unwrap();
            assert_eq!(w.orchard_gesture(tile), None);
            w.restore_village(empty).unwrap();
            assert_eq!(w.orchard_gesture(tile), Some(OrchardGesture::Sow));
        }
    }

    #[test]
    fn orchard_grow_rejects_undo_and_redo_over_new_beds() {
        use crate::orchard::OrchardReceipt;
        let mut w = HeadlessWorld::new(26);
        w.enable_island_v2_for_new_game().unwrap();
        let tile = VoxelTileCoord::new(110, 83);
        let at = [110.5, 83.5];
        let before = w.shape_island(grow_at("silver_birch", at, false)).unwrap();
        let redo = w.village_snapshot();
        w.restore_village(before).unwrap();
        let mut erased = w.clone();
        erased.restore_village(redo.clone()).unwrap();
        erased.advance_shaping(2., None, Some((at, 1.))).unwrap();
        let undo = erased.shape_island(grow_at("silver_birch", at, true)).unwrap();
        for (world, entry) in [(&mut w, redo), (&mut erased, undo)] {
            assert_eq!(world.tend_orchard(tile), Ok(OrchardReceipt::Sown));
            let current = world.village_snapshot();
            let beds = world.ecology.orchard_beds.clone();
            assert_eq!(world.restore_village(entry), Err("Protected landmark or garden"));
            assert_eq!(world.village_snapshot(), current);
            assert_eq!(world.ecology.orchard_beds, beds);
        }
    }

    #[test]
    fn orchard_grow_allows_tending_and_removing_an_old_overlap_after_reload() {
        use crate::orchard::OrchardReceipt;
        let mut w = HeadlessWorld::new(26);
        w.enable_island_v2_for_new_game().unwrap();
        let tile = VoxelTileCoord::new(110, 83);
        let mut old = w.clone();
        assert_eq!(old.tend_orchard(tile), Ok(OrchardReceipt::Sown));
        let at = [111.85, 83.5];
        w.shape_island(grow_at("silver_birch", at, false)).unwrap();
        w.advance_shaping(2., None, Some((at, 1.))).unwrap();
        // Combine the two edits to reproduce the overlap.
        w.ecology.orchard_beds = old.ecology.orchard_beds;
        let mut w = reload(&w);
        w.tick = Tick::new(440);
        let before = w.shape_island(grow_at("woodland_fern", [108.5, 83.5], false)).unwrap();
        w.restore_village(before).unwrap();
        assert!(matches!(w.tend_orchard(tile), Ok(OrchardReceipt::Picked(_))));
        w.shape_island(grow_at("silver_birch", at, true)).unwrap();
        assert!(w.village_snapshot().pieces.values().all(|p| !p.plant()));
    }

    #[test]
    fn orchard_grow_cannot_undo_uprooting_an_authored_tree_through_a_new_bed() {
        use crate::orchard::OrchardReceipt;
        let mut w = HeadlessWorld::new(26);
        w.enable_island_v2_for_new_game().unwrap();
        let tile = VoxelTileCoord::new(128, 72);
        // The trunk is 0.808 m from the soil center, inside the frame but
        // beyond the existing soil probe (0.32 * 0.9132 + 0.42 m).
        assert_eq!(w.orchard_gesture(tile), None);
        let old = w.shape_island(grow_at("lantern_pear_tree", [127.692, 72.5], true)).unwrap();
        assert_eq!(w.tend_orchard(tile), Ok(OrchardReceipt::Sown));
        let current = w.village_snapshot();
        assert_eq!(w.restore_village(old), Err("Protected landmark or garden"));
        assert_eq!(w.village_snapshot(), current);
    }

    #[cfg(feature = "qualia-village-review")]
    #[test]
    fn orchard_grow_follows_a_moved_planter() {
        let mut w = HeadlessWorld::new(26);
        w.enable_island_v2_for_new_game().unwrap();
        let source = w.movable_orchard_planter(VoxelTileCoord::new(116, 83)).unwrap();
        let target = VoxelTileCoord::new(113, 83);
        let undo = w.shape_island(grow_at("hearth_oak", [113.5, 83.5], false)).unwrap();
        assert!(w.reseat_orchard_planter(source, target).is_err());
        w.restore_village(undo).unwrap();
        w.reseat_orchard_planter(source, target).unwrap();
        assert!(w.shape_island(grow_at("hearth_oak", [113.5, 83.5], false)).is_err());
        w.shape_island(grow_at("hearth_oak", [116.918, 83.775], false)).unwrap();
    }

    #[test]
    fn orchard_and_shaper_reserve_the_same_ground_through_move_and_undo() {
        use crate::orchard::OrchardReceipt;
        let mut w = HeadlessWorld::new(26);
        w.enable_island_v2_for_new_game().unwrap();
        let tile = VoxelTileCoord::new(95, 190);
        // Only the rotated corner crosses the bed rail.
        let lamp = Piece {
            kind: "camp_lantern".into(),
            x: 97.,
            z: 190.5,
            yaw: std::f32::consts::FRAC_PI_4,
            scale: 1.,
            born: 0,
        };
        w.shape_island(Shape::Place(lamp.clone(), None)).unwrap();
        let id = w.village_snapshot().latest();
        assert_eq!(w.orchard_gesture(tile), None);
        w.advance_shaping(3., Some(id), None).unwrap();
        assert_eq!(w.orchard_gesture(tile), None);
        let away = free(&w, "camp_lantern");
        let old = w.shape_island(Shape::Place(away, Some(id))).unwrap();
        assert_eq!(w.tend_orchard(tile), Ok(OrchardReceipt::Sown));
        let current = w.village_snapshot();
        for moving in [None, Some(id)] {
            assert_eq!(w.preview_piece(&lamp, moving), Err("Protected landmark or garden"));
            assert!(w.shape_island(Shape::Place(lamp.clone(), moving)).is_err());
        }
        assert!(w.restore_village(old).is_err());
        assert_eq!(w.village_snapshot(), current);
        assert!(w.preview_piece(&Piece { yaw: 0., ..lamp }, None).is_ok());
    }

    #[test]
    fn pavilion_offers_keep_the_picked_pear_until_there_is_room() {
        use crate::orchard::OrchardReceipt;
        let mut w = world();
        let recipient = w.organism_entity_ids()[0].1;
        w.editor_move_object(recipient, Vec3f::new(97.5, 0., 186.5)).unwrap();
        w.tick = Tick::new(440);
        let OrchardReceipt::Picked(pear) = w.tend_orchard(VoxelTileCoord::new(101, 187)).unwrap() else {
            panic!("expected ripe nursery pear");
        };
        let at = w.entity(pear).unwrap().position;
        for tile in [VoxelTileCoord::new(98, 185), VoxelTileCoord::new(98, 187)] {
            assert!(w.offer_orchard_fruit(recipient, tile).is_err());
            assert_eq!(w.entity(pear).unwrap().position, at);
            assert_eq!(w.orchard_offering(recipient), Some(pear));
        }
        assert_eq!(w.offer_orchard_fruit(recipient, VoxelTileCoord::new(98, 186)).unwrap(), pear);
        let placed = w.entity(pear).unwrap();
        assert_eq!((placed.position.x, placed.position.z), (98.5, 186.5));
        assert!(!placed.consumed);
        assert_eq!(w.orchard_offering(recipient), None);
    }

    #[test]
    fn pavilion_offers_follow_rotated_benches_and_post_bases() {
        let mut w = world();
        let mut p = free(&w, "hearth_pavilion");
        p.scale = 0.8;
        let at = |x: f32, z: f32| {
            let (s, c) = p.yaw.sin_cos();
            Vec3f::new(p.x + (x * c + z * s) * p.scale, 0., p.z + (z * c - x * s) * p.scale)
        };
        w.shape_island(Shape::Place(p.clone(), None)).unwrap();
        let id = w.village().unwrap().latest();
        let (near, far) = (at(-2.1, 0.), at(-4.1, 0.));
        assert!(w.food_offer_clears_fixtures(near, far));
        w.advance_shaping(3., Some(id), None).unwrap();
        let mut w = reload(&w);
        assert!(w.food_offer_clears_fixtures(near, at(0., 0.)));
        assert!(w.food_offer_clears_fixtures(at(-4.2, 0.), far));
        assert!(!w.food_offer_clears_fixtures(near, far));
        assert!(w.food_offer_clears_fixtures(at(-3., 0.), near));
        for side in [-1., 1.] {
            assert!(!w.food_offer_clears_fixtures(at(0., 0.), at(side * 3.12, -1.6)));
            for row in [-1., 1.] {
                let inside = at(side * 2., row * 2.84);
                let outside = at(side * 4.85, row * 2.84);
                assert!(!w.food_offer_clears_fixtures(inside, at(side * 3.45, row * 2.84)));
                assert!(!w.food_offer_clears_fixtures(inside, outside));
            }
        }
        w.shape_island(Shape::Remove(id)).unwrap();
        assert!(w.food_offer_clears_fixtures(near, far));
    }

    #[test]
    fn masonry_stops_leading_and_voluntary_steps_on_island_ground() {
        let mut w = world();
        let (org, body) = w.organism_entity_ids()[0];
        let fire = w.entity_id("island-landmark-pavilion_hearth").unwrap();
        let kiln = w.entity_id(&Building::Kiln.site().id).unwrap();
        let step = HeadlessWorldCommand::structured(org, HeadlessActionIds::STEP_FORWARD, ActionKind::Move, None, None)
            .unwrap();
        // Start one step outside the stonework. The old walkthrough entered
        // the left jamb of the hearth and then walked under the Kiln door.
        for (x, z, target_x, solid) in [(93.36, 182.99, 94.139, fire), (96.14, 184.64, 96.621, kiln)] {
            w.editor_move_object(body, Vec3f::new(x, 0., z)).unwrap();
            w.objects.get_mut(&body.raw()).unwrap().body_yaw = 0.;
            let start = w.entity(body).unwrap().position;
            let target = w.terrain().unwrap().resolve_move(start, Vec3f::new(target_x, 0., z)).unwrap();
            assert!(w.grounded_unladen_endpoint(start, start).is_some());
            assert!(w.grounded_unladen_endpoint(start, target).is_none());
            assert!(w.lead_by_hand(body, target));
            w.try_advance_tick().unwrap();
            assert_eq!(w.entity(body).unwrap().position, start);
            assert_eq!(w.entity(body).unwrap().grounded_physical.velocity, Vec3f::ZERO);
            w.stop_leading();
            let result = w.apply_command(&step).unwrap();
            assert_eq!(result.execution.physical.contact, PhysicalContactKind::Blocked);
            assert_eq!(result.execution.physical.target_entity, Some(solid));
            assert_eq!(result.execution.physical.displacement, Vec3f::ZERO);
            let batch = w.begin_registered_motor_batch().unwrap();
            assert_eq!(batch.first_motion_blocker_cached(start, target, Some(&batch.cache)), Some(solid));
        }
        // Two clear endpoints do not make a clear segment through the Kiln.
        let at = w.entity(body).unwrap().position;
        let far = Vec3f::new(98.2, 0., at.z);
        assert!(w.grounded_unladen_endpoint(far, far).is_some());
        assert!(w.grounded_unladen_endpoint(at, far).is_none());
        // The apron and the passage between the two structures remain open.
        let mut at = Vec3f::new(93.05, 0., 182.99);
        for (x, z) in [(93.05, 184.17), (95.86, 184.17), (96.92, 182.99)] {
            at = w.grounded_unladen_endpoint(at, Vec3f::new(x, 0., z)).unwrap();
            assert_eq!(Some(at.y), w.terrain().unwrap().surface().height(x, z));
        }
    }

    #[test]
    fn masonry_allows_old_overlap_escape_and_tracks_shaper_removal() {
        let mut w = world();
        let (_, body) = w.organism_entity_ids()[0];
        w.editor_move_object(body, Vec3f::new(96.621, 0., 184.64)).unwrap();
        let mut w = reload(&w);
        let inside = w.entity(body).unwrap().position;
        let kiln = w.entity(w.entity_id(&Building::Kiln.site().id).unwrap()).unwrap().position;
        let outside = w.grounded_unladen_endpoint(inside, Vec3f::new(95.86, 0., 184.64)).unwrap();
        assert!(w.grounded_unladen_endpoint(inside, kiln).is_none());
        assert!(w.grounded_unladen_endpoint(outside, inside).is_none());
        w.begin_player_hold(body).unwrap();
        assert!(w.move_player_hold(kiln).is_err());
        w.move_player_hold(outside).unwrap();
        assert!(w.move_player_hold(inside).is_err());
        w.release_player_hold().unwrap();
        let (&id, _) = w.village().unwrap().pieces.iter().find(|(_, p)| p.kind == Building::Kiln.asset()).unwrap();
        let old = w.shape_island(Shape::Remove(id)).unwrap();
        assert!(w.grounded_unladen_endpoint(outside, inside).is_some());
        w.restore_village(old).unwrap();
        assert!(w.grounded_unladen_endpoint(outside, inside).is_none());
    }

    #[test]
    fn masonry_finishing_during_a_hold_invalidates_only_the_blocked_landing() {
        let mut w = world();
        let (_, body) = w.organism_entity_ids()[0];
        let v = w.village_snapshot();
        let (&id, pavilion) = v.pieces.iter().find(|(_, p)| p.kind == "hearth_pavilion").unwrap();
        w.shape_island(Shape::Remove(id)).unwrap();
        w.shape_island(Shape::Place(pavilion.clone(), None)).unwrap();
        let roof = w.village_snapshot().latest();
        w.advance_shaping(31., None, None).unwrap();
        // The Kiln can share the pavilion. Both sites still have open ground.
        let kiln = Piece { kind: "egg_incubator_cradle".into(), x: 96., z: 183., yaw: 0., scale: 1., born: 0 };
        w.shape_island(Shape::Place(kiln, None)).unwrap();
        let oven = w.village_snapshot().latest();
        w.advance_shaping(8., None, None).unwrap();
        let landing = Vec3f::new(95.33, 0., 182.85);
        w.begin_player_hold(body).unwrap();
        let raised = w.move_player_hold(landing).unwrap();
        w.advance_shaping(1.5, None, None).unwrap();
        w.advance_shaping(1., None, None).unwrap();
        for key in [roof, oven] {
            assert_eq!(w.village_snapshot().progress(key), 1.);
        }
        // Between the coals, hearth stones and Kiln, even a small step
        // necessarily moves deeper into at least one of the three solids.
        let at = Vec3f::new(landing.x, w.terrain().unwrap().surface().height(landing.x, landing.z).unwrap(), landing.z);
        for i in 0..32 {
            let (s, c) = (std::f32::consts::TAU * i as f32 / 32.).sin_cos();
            let next = w.terrain().unwrap().resolve_move(at, Vec3f::new(at.x + 0.1 * c, 0., at.z + 0.1 * s)).unwrap();
            assert!(w.first_motion_blocker(at, next).is_some());
        }
        assert!(w.release_player_hold().is_err());
        assert!(w.move_player_hold(landing).is_err());
        assert_eq!(w.player_held_object(), Some(body));
        assert_eq!(w.entity(body).unwrap().position, raised);

        // Set down on the open floor and walk out through the front.
        w.move_player_hold(Vec3f::new(pavilion.x, 0., pavilion.z)).unwrap();
        assert_eq!(w.release_player_hold().unwrap(), Some(body));
        let floor = w.entity(body).unwrap().position;
        assert_eq!((floor.x, floor.z), (pavilion.x, pavilion.z));
        assert!(w.grounded_unladen_endpoint(floor, Vec3f::new(floor.x, 0., floor.z + 3.5)).is_some());
    }

    #[test]
    fn village_kilns_relocate_occupants_and_fire_independently() {
        let mut w = world();
        let p = free(&w, "egg_incubator_cradle");
        let org = OrganismId(1);
        let agent = w.organism_registry.get(org).unwrap();
        let genome = agent.genome().clone();
        let habitat = w.habitats.membership(org).unwrap().habitat_id;
        let pos = Vec3f::new(p.x, 0., p.z);
        let egg = w.lay_island_egg(pos, habitat, genome, None, 0.).unwrap();
        let body = w.objects.values().find(|o| o.organism_id == Some(org)).unwrap().id;
        w.editor_move_object(body, pos).unwrap();
        let before = w.shape_island(Shape::Place(p.clone(), None)).unwrap();
        let id = w.village().unwrap().latest();
        for i in [egg, body] {
            let q = w.entity(i).unwrap().position;
            assert!(p.distance(q.x, q.z) > 0.);
            assert!(w.terrain().unwrap().walkable(q.x, q.z))
        }
        assert_ne!(w.entity(egg).unwrap().position, w.entity(body).unwrap().position);
        w.advance_shaping(1., None, None).unwrap();
        assert!((w.village().unwrap().progress(id) - 0.1).abs() < 0.001);
        let mut w = reload(&w);
        w.advance_shaping(2.5, Some(id), None).unwrap();
        let grounded = Vec3f::new(p.x, w.terrain().unwrap().surface().height(p.x, p.z).unwrap(), p.z);
        assert!(w.island_care_at(grounded, IslandCareKind::Incubator, 0.2).is_some());
        w.editor_move_object(egg, Vec3f::new(p.x + 0.5, 0., p.z)).unwrap();
        assert!(w.ball_at_kiln(egg));
        assert_eq!(w.village().unwrap().pieces.values().filter(|q| q.kind == p.kind).count(), 2);
        let saved = reload(&w);
        assert_eq!(saved.village(), w.village());
        w.restore_village(before).unwrap();
        assert_eq!(w.village().unwrap().pieces.values().filter(|q| q.kind == p.kind).count(), 1);
        assert!(w.entity(egg).is_some());
    }
    #[test]
    fn village_scoop_pour_growth_and_water_survive_save() {
        let mut w = world();
        let p = free(&w, "hearth_pavilion");
        let h = w.terrain().unwrap().surface().height(p.x, p.z).unwrap();
        w.shape_island(brush(Brush::Scoop, &p)).unwrap();
        assert!(w.village().unwrap().clay > 0.);
        assert!(w.terrain().unwrap().surface().height(p.x, p.z).unwrap() < h);
        w.shape_island(brush(Brush::Pour, &p)).unwrap();
        assert!(w.village().unwrap().clay < 0.001);
        let mut w = reload(&w);
        w.shape_island(Shape::Grow {
            kind: "lantern_pear_tree".into(),
            center: [p.x, p.z],
            radius: 1.,
            density: 1.,
            erase: false,
        })
        .unwrap();
        let id = w.village().unwrap().latest();
        w.advance_shaping(2., None, Some(([p.x, p.z], 2.))).unwrap();
        assert_eq!(w.village().unwrap().progress(id), 1.);
        assert!(w.entity_id(&format!("village-fruit-{id}")).is_some());
        let mut paint = brush(Brush::Water, &p);
        if let Shape::Paint { strength, .. } = &mut paint {
            *strength = 3.;
        }
        w.shape_island(paint).unwrap();
        assert!(!w.terrain().unwrap().walkable(p.x, p.z));
        let mut w = reload(&w);
        let before = w.village().unwrap().water.clone();
        w.advance_village().unwrap();
        assert_ne!(before, w.village().unwrap().water);
        assert!(w.village().unwrap().water.depth.len() > before.depth.len());
    }

    #[test]
    fn path_restore_under_studio_preserves_slope_and_water_through_undo_and_reload() {
        let mut w = world();
        let [x, z] = INITIAL_STUDIO_XZ;
        let k = land::at(x, z);
        let mut setup = (*w.village_snapshot()).clone();
        assert!(protected_foundation(&setup, x, z, None));
        let relief = Arc::make_mut(&mut setup.terrain);
        relief.heights.extend([(k, 12.), (k + 1, 13.)]);
        relief.springs.insert(k);
        relief.drains.insert(k + 1);
        relief.finish.insert(k + 2, 1);
        Arc::make_mut(&mut setup.water).depth.extend([(k, 1.25), (k + 1, 0.)]);
        w.restore_village(Arc::new(setup)).unwrap();
        let path = |tool| Shape::Path { tool, start: land::point(k), end: land::point(k + 1), radius: 0.5 };
        let before = w.shape_island(path(Brush::Sand)).unwrap();
        let paved = w.shape_island(path(Brush::Restore)).unwrap();
        let mut expected = (*before).clone();
        expected.revision += 1;
        Arc::make_mut(&mut expected.terrain).finish.extend([(k, 3), (k + 1, 3)]);
        assert_eq!(*paved, expected);
        let mut loaded = reload(&w);
        expected = (*before).clone();
        expected.revision += 2;
        assert_eq!(*loaded.village_snapshot(), expected);
        loaded.restore_village(paved.clone()).unwrap();
        expected = (*paved).clone();
        expected.revision += 2;
        assert_eq!(*loaded.village_snapshot(), expected);
    }

    #[test]
    fn path_validates_before_edit_and_covers_taps_tiny_segments_and_long_diagonals() {
        let mut w = world();
        let before = w.village_snapshot();
        let tap = |tool, end, radius| Shape::Path { tool, start: [0., 0.], end, radius };
        for bad in [
            Shape::Path { tool: Brush::Restore, start: [f32::NAN, 0.], end: [0., 0.], radius: 1. },
            tap(Brush::Raise, [0., 0.], 1.),
            tap(Brush::Grass, [449., 0.], 1.),
            tap(Brush::Grass, [0., f32::NAN], 1.),
            tap(Brush::Grass, [0., 0.], 0.49),
            tap(Brush::Grass, [0., 0.], f32::INFINITY),
        ] {
            assert_eq!(w.shape_island(bad), Err("Invalid path"));
        }
        assert_eq!(w.shape_island(tap(Brush::Restore, [0., 0.], 0.5)), Err("No path here"));
        assert_eq!(w.village_snapshot(), before);
        w.shape_island(tap(Brush::Grass, [0., 0.], 0.5)).unwrap();
        let one = w.village_snapshot();
        assert_eq!(one.terrain.finish[&land::cell(0, 0)], 4);
        assert_eq!(w.shape_island(tap(Brush::Grass, [0., f32::MIN_POSITIVE], 0.5)), Err("Path already here"));
        assert_eq!(w.village_snapshot(), one);

        let key = |i| land::cell(-512 + i, 512 - i);
        let line = |tool, i, j| Shape::Path { tool, start: land::point(key(i)), end: land::point(key(j)), radius: 0.5 };
        w.shape_island(line(Brush::Sand, 0, 1024)).unwrap();
        let paved = w.village_snapshot();
        assert_eq!(paved.revision, one.revision + 1);
        assert_eq!(paved.terrain.finish.len(), 1025 + 2 * 1024);
        for i in 0..=1024 {
            assert_eq!(paved.terrain.finish[&key(i)], 3);
        }
        w.shape_island(line(Brush::Restore, 1024, 0)).unwrap();
        assert!(w.village_snapshot().terrain.finish.is_empty());
    }

    #[test]
    fn path_clears_live_plants_only_inside_brick_and_stone() {
        let mut w = world();
        let (_, id, fruit) = grown_oak(&mut w);
        let oak = w.village_snapshot();
        let p = &oak.pieces[&id];
        let path = |tool, z| Shape::Path { tool, start: [p.x - 2., z], end: [p.x + 2., z], radius: 0.5 };
        for tool in [Brush::Sand, Brush::Grass, Brush::Restore] {
            w.shape_island(path(tool, p.z)).unwrap();
            assert_eq!(w.village_snapshot().pieces, oak.pieces);
            assert_eq!(w.village_snapshot().cleared, oak.cleared);
            assert!(w.entity(fruit).is_some());
        }
        for (tool, finish) in [(Brush::Soil, 1), (Brush::Stone, 2)] {
            let mut w = w.clone();
            w.shape_island(path(tool, p.z + 0.5)).unwrap();
            assert!(w.entity(fruit).is_some());
            w.shape_island(path(tool, p.z)).unwrap();
            let paved = w.village_snapshot();
            assert_eq!(paved.terrain.finish[&land::at(p.x, p.z)], finish);
            assert!(!paved.pieces.contains_key(&id));
            assert!(w.entity(fruit).is_none());
            assert_eq!(w.shape_island(path(tool, p.z)), Err("Path already here"));
            assert_eq!(w.village_snapshot(), paved);
            // Clearing new growth on an unchanged finish still needs an undo.
            w.shape_island(grow_at("woodland_fern", [p.x, p.z], false)).unwrap();
            let planted = w.shape_island(path(tool, p.z)).unwrap();
            assert_eq!(w.village_snapshot().pieces, paved.pieces);
            w.restore_village(planted.clone()).unwrap();
            assert_eq!(w.village_snapshot().growth, planted.growth);
        }
    }

    #[test]
    fn ramp_uses_current_bed_under_bridge_and_round_trips_as_one_edit() {
        let mut w = world();
        let [x, z] = crate::sanctuary::BRIDGE_XZ;
        let k = land::at(x, z);
        let [x, z] = land::point(k);
        let start = [x + 0.25 * land::STEP, z];
        let end = land::point(k + 8);
        let mut setup = (*w.village_snapshot()).clone();
        let relief = Arc::make_mut(&mut setup.terrain);
        relief.heights.extend([(k, 6.), (k + 1, 10.), (k + 4, 7.), (k + 8, 10.875)]);
        relief.finish.insert(k + 4, 2);
        Arc::make_mut(&mut setup.water).depth.insert(k + 4, 2.);
        setup.clay = 3.;
        w.restore_village(Arc::new(setup)).unwrap();
        let s = w.terrain().unwrap().surface();
        assert_eq!(s.bed_height(start[0], z), Some(7.));
        assert!(s.height(start[0], z).unwrap() > 7.);
        let undo = w.shape_island(Shape::Ramp { start, end, radius: 2. * land::STEP, softness: 0.5 }).unwrap();
        let redo = w.village_snapshot();
        assert_eq!(redo.revision, undo.revision + 1);
        assert_eq!(redo.terrain.heights[&(k + 4)], 8.875);
        assert_eq!(redo.water.depth[&(k + 4)], 0.125);
        // Three steps to the side lies in the river margin outside the brush.
        let margin = land::at(x, z + 3. * land::STEP);
        assert!(redo.water.depth.contains_key(&margin));
        assert!(!redo.terrain.heights.contains_key(&margin));
        assert_eq!(redo.terrain.finish, undo.terrain.finish);
        assert_eq!(redo.clay, undo.clay);
        assert_eq!(redo.pieces, undo.pieces);
        let mut loaded = reload(&w);
        assert_eq!(loaded.village_snapshot(), redo);
        loaded.restore_village(undo.clone()).unwrap();
        assert_eq!(loaded.village_snapshot().terrain, undo.terrain);
        assert_eq!(loaded.village_snapshot().water, undo.water);
        loaded.restore_village(redo.clone()).unwrap();
        assert_eq!(loaded.village_snapshot().terrain, redo.terrain);
        assert_eq!(loaded.village_snapshot().water, redo.water);
    }

    #[test]
    fn ramp_fully_under_a_foundation_cannot_open_water_or_create_a_phantom_undo() {
        let mut w = world();
        let [x, z] = INITIAL_STUDIO_XZ;
        let before = w.village_snapshot();
        let ramp = Shape::Ramp { start: [x - 0.4, z], end: [x + 0.4, z], radius: 0.75, softness: 0.5 };
        assert_eq!(w.shape_island(ramp), Err("No height change. Try open ground."));
        assert_eq!(w.village_snapshot(), before);
    }

    #[test]
    fn ramp_rejects_invalid_input_and_respects_foundations_and_live_beds() {
        let mut w = world();
        let start = [110.5, 83.5];
        let before = w.village_snapshot();
        let ramp = |end, radius, softness| Shape::Ramp { start, end, radius, softness };
        assert_eq!(w.shape_island(ramp(start, 1., 0.5)), Err("Choose a different ramp end"));
        for invalid in [
            ramp([f32::NAN, 20.], 1., 0.5),
            ramp([450., 20.], 1., 0.5),
            ramp([111., 85.], -1., 0.5),
            ramp([111., 85.], 1., f32::INFINITY),
        ] {
            assert!(w.shape_island(invalid).is_err());
            assert_eq!(w.village_snapshot(), before);
        }

        let tile = VoxelTileCoord::new(110, 83);
        w.tend_orchard(tile).unwrap();
        let [bx, bz] = bed_center(tile);
        let [px, pz] = w.pavilion_xz();
        for [x, z] in [[bx, bz], [px, pz]] {
            w.shape_island(Shape::Ramp { start: [x - 12., z], end: [x + 12., z], radius: 3., softness: 0.5 }).unwrap();
            let v = w.village_snapshot();
            assert!(!v.terrain.heights.contains_key(&land::at(x, z)));
            for &k in v.terrain.heights.keys() {
                let [a, b] = land::point(k);
                assert!(!protected_foundation(&v, a, b, None));
                assert!((a - bx).abs() > BED_HALF[0] || (b - bz).abs() > BED_HALF[1]);
            }
        }
    }

    #[test]
    fn protected_foundations_and_scoop_pour_conserve_clay_exactly() {
        let mut w = world();
        let pavilion = w.building_position(Building::Pavilion);
        let center = [pavilion.x, pavilion.z];
        let cells: Vec<(u32, f32)> = land::disk(center, 6.0)
            .map(|(k, _)| {
                let [x, z] = land::point(k);
                (k, w.terrain().unwrap().surface().bed_height(x, z).unwrap())
            })
            .collect();
        // Scooping directly inside a protected building foundation must yield zero clay and zero height change.
        w.shape_island(Shape::Paint {
            tool: Brush::Scoop,
            center,
            radius: 2.5,
            strength: 1.5,
            softness: 0.5,
            target: 0.,
        })
        .unwrap();
        assert_eq!(w.village().unwrap().clay, 0.0);
        for &(k, h0) in &cells {
            let [x, z] = land::point(k);
            assert_eq!(w.terrain().unwrap().surface().bed_height(x, z).unwrap(), h0);
        }
        // Scooping partially overlapping the pavilion foundation must protect the foundation and conserve clay.
        let edge = [pavilion.x + 4.0, pavilion.z];
        let sample_cells: Vec<(u32, f32)> = land::disk(edge, 4.0)
            .map(|(k, _)| {
                let [x, z] = land::point(k);
                (k, w.terrain().unwrap().surface().bed_height(x, z).unwrap())
            })
            .collect();
        w.shape_island(Shape::Paint {
            tool: Brush::Scoop,
            center: edge,
            radius: 3.5,
            strength: 1.2,
            softness: 0.6,
            target: 0.,
        })
        .unwrap();
        let cell_area = f64::from(land::STEP) * f64::from(land::STEP);
        let mut excavated = 0.0_f64;
        let v_after_scoop = w.village_snapshot();
        for &(k, h0) in &sample_cells {
            let [x, z] = land::point(k);
            let h1 = w.terrain().unwrap().surface().bed_height(x, z).unwrap();
            if protected_foundation(&v_after_scoop, x, z, None) {
                assert_eq!(h1, h0, "protected foundation cell moved at ({x}, {z})");
            }
            excavated += f64::from((h0 - h1).max(0.)) * cell_area;
        }
        let clay_after_scoop = f64::from(w.village().unwrap().clay);
        assert!(clay_after_scoop > 1.0);
        assert!((clay_after_scoop - excavated).abs() < 0.01, "clay={clay_after_scoop} excavated={excavated}");
        // Pouring partially overlapping the pavilion must only pour onto unblocked ground and conserve clay.
        let before_pour: Vec<(u32, f32)> = sample_cells
            .iter()
            .map(|&(k, _)| {
                let [x, z] = land::point(k);
                (k, w.terrain().unwrap().surface().bed_height(x, z).unwrap())
            })
            .collect();
        w.shape_island(Shape::Paint {
            tool: Brush::Pour,
            center: edge,
            radius: 3.5,
            strength: 0.6,
            softness: 0.6,
            target: 0.,
        })
        .unwrap();
        let mut placed = 0.0_f64;
        for &(k, h1) in &before_pour {
            let [x, z] = land::point(k);
            let h2 = w.terrain().unwrap().surface().bed_height(x, z).unwrap();
            if protected_foundation(&v_after_scoop, x, z, None) {
                assert_eq!(h2, h1);
            }
            placed += f64::from((h2 - h1).max(0.)) * cell_area;
        }
        let clay_after_pour = f64::from(w.village().unwrap().clay);
        let clay_spent = clay_after_scoop - clay_after_pour;
        assert!(placed > 0.5);
        assert!((clay_spent - placed).abs() < 0.01, "spent={clay_spent} placed={placed}");
        // Protected landmark (Ancient Mother Tree) is also immune to sculpting.
        let [mx, mz] = crate::sanctuary::MOTHER_TREE_XZ;
        let mh0 = w.terrain().unwrap().surface().bed_height(mx, mz).unwrap();
        w.shape_island(Shape::Paint {
            tool: Brush::Lower,
            center: [mx, mz],
            radius: 2.0,
            strength: 2.0,
            softness: 0.5,
            target: 0.,
        })
        .unwrap();
        assert_eq!(w.terrain().unwrap().surface().bed_height(mx, mz).unwrap(), mh0);
    }

    #[test]
    fn river_damming_pooling_spill_and_passability() {
        let mut w = world();
        let [rx, rz] = crate::SILVER_RUN_CROSSING;
        assert_eq!(w.island_water_at(rx, rz), Some(crate::IslandWater::Fresh));
        // Build an earthen dam across the river south of the crossing (z = 138).
        let dam_z = 138.0_f32;
        for dx in [-6.0_f32, -3.0, 0.0, 3.0, 6.0, 9.0, 12.0] {
            w.shape_island(Shape::Paint {
                tool: Brush::Raise,
                center: [rx + dx, dam_z],
                radius: 2.5,
                strength: 4.0,
                softness: 0.7,
                target: 0.,
            })
            .unwrap();
        }
        // Dam crest must immediately mask the baked river as dry.
        let dam_x = rx + 4.0;
        assert_eq!(w.island_water_at(dam_x, dam_z), None);
        let upstream_k = land::at(rx + 2.0, dam_z - 3.5);
        let downstream_k = land::at(rx + 6.0, dam_z + 3.5);
        let up_before = w.village().unwrap().water.depth.get(&upstream_k).copied().unwrap_or(0.);
        let down_before = w.village().unwrap().water.depth.get(&downstream_k).copied().unwrap_or(0.);
        for _ in 0..24 {
            w.advance_village().unwrap();
        }
        let up_after = w.village().unwrap().water.depth.get(&upstream_k).copied().unwrap_or(0.);
        let down_after = w.village().unwrap().water.depth.get(&downstream_k).copied().unwrap_or(0.);
        assert!(up_after >= up_before, "water should pool upstream of dam: {up_before} -> {up_after}");
        assert!(down_after <= down_before, "downstream should not back-fill uphill: {down_before} -> {down_after}");
        assert_eq!(w.island_water_at(dam_x, dam_z), None);

        // Basin pooling & spill + passability over deep water vs wooden bridge.
        let bridge = free(&w, "wooden_bridge");
        let [bx, bz] = [bridge.x, bridge.z];
        // Give the bridge two level banks. At the centre, the model arches
        // 0.75 m above the banks. Without a basin 1.85 m floods the deck.
        let bank = w.terrain().unwrap().surface().bed_height(bx, bz).unwrap().max(3.);
        for (radius, target) in [(14., bank), (3.8, bank - 1.5)] {
            w.shape_island(Shape::Paint {
                tool: Brush::Level,
                center: [bx, bz],
                radius,
                target,
                strength: 1.,
                softness: 0.1,
            })
            .unwrap();
        }
        // Shallow water (<= 0.6m) remains wadable; deep water (> 0.6m) blocks walking.
        w.shape_island(Shape::Paint {
            tool: Brush::Water,
            center: [bx, bz],
            radius: 2.5,
            strength: 0.35,
            softness: 0.5,
            target: 0.,
        })
        .unwrap();
        assert!(w.terrain().unwrap().walkable(bx, bz));
        w.shape_island(Shape::Paint {
            tool: Brush::Water,
            center: [bx, bz],
            radius: 2.5,
            strength: 1.5,
            softness: 0.5,
            target: 0.,
        })
        .unwrap();
        assert!(!w.terrain().unwrap().walkable(bx, bz));
        // Placing and completing a wooden bridge over the deep pool restores passability across the deck.
        w.shape_island(Shape::Place(bridge.clone(), None)).unwrap();
        let bid = w.village().unwrap().latest();
        assert!(!w.terrain().unwrap().walkable(bx, bz));
        w.advance_shaping(3.0, Some(bid), None).unwrap();
        let surface = w.terrain().unwrap().surface();
        assert!(surface.height(bx, bz).unwrap() > surface.water_height_at(bx, bz).unwrap());
        assert!(w.terrain().unwrap().walkable(bx, bz));
        let [ax, az] = bridge.span().end(-0.4);
        let [cx, cz] = bridge.span().end(0.4);
        let a = Vec3f::new(ax, w.terrain().unwrap().surface().height(ax, az).unwrap(), az);
        let c = Vec3f::new(cx, w.terrain().unwrap().surface().height(cx, cz).unwrap(), cz);
        assert!(w.terrain().unwrap().resolve_move(a, c).is_some());
        // Spring fills a basin and spills outward, and Restore clears painted water.
        let sp = free(&w, "camp_lantern");
        w.shape_island(Shape::Paint {
            tool: Brush::Spring,
            center: [sp.x, sp.z],
            radius: 1.5,
            strength: 0.5,
            softness: 0.5,
            target: 0.,
        })
        .unwrap();
        let initial_cells = w.village().unwrap().water.depth.len();
        for _ in 0..10 {
            w.advance_village().unwrap();
        }
        assert!(w.village().unwrap().water.depth.len() > initial_cells);
        w.shape_island(Shape::Paint {
            tool: Brush::Restore,
            center: [sp.x, sp.z],
            radius: 2.0,
            strength: 1.0,
            softness: 0.5,
            target: 0.,
        })
        .unwrap();
        assert!(!w.village().unwrap().terrain.springs.contains(&land::at(sp.x, sp.z)));
        assert!(!w.village().unwrap().water.depth.contains_key(&land::at(sp.x, sp.z)));
    }

    fn leaf_boat(w: &HeadlessWorld) -> WorldEntityId {
        w.island_dressing_state()
            .unwrap()
            .care
            .iter()
            .find_map(|(&id, c)| (c.kind == IslandCareKind::LeafBoat).then_some(WorldEntityId(id)))
            .expect("authored leaf boat")
    }

    #[test]
    fn leaf_boat_drift_tracks_the_downstream_stage_without_changing_velocity() {
        let mut w = world();
        let boat = leaf_boat(&w);
        let start = w.entity(boat).unwrap().position;
        let velocity = Vec3f::new(0.1, 0., 0.2);
        w.objects.get_mut(&boat.raw()).unwrap().grounded_physical.velocity = velocity;
        let z = start.z + 0.035;
        let stage = crate::island_climate::fresh_stage(w.terrain().unwrap(), start.x, z).unwrap();
        assert!(stage < crate::island_climate::fresh_stage(w.terrain().unwrap(), start.x, start.z).unwrap());
        w.advance_island_dressing().unwrap();
        let o = w.entity(boat).unwrap();
        assert_eq!(o.position, Vec3f::new(start.x, stage, z));
        assert_eq!(o.grounded_physical.velocity, velocity);

        let held = w.begin_player_hold(boat).unwrap();
        w.advance_island_dressing().unwrap();
        assert_eq!(w.entity(boat).unwrap().position, held);
        assert_eq!(w.player_held_object(), Some(boat));
    }

    #[test]
    fn leaf_boat_follows_river_drain_and_undo_while_paused() {
        let mut w = world();
        let boat = leaf_boat(&w);
        let at = w.entity(boat).unwrap().position;
        let stage = crate::island_climate::fresh_stage(w.terrain().unwrap(), at.x, at.z).unwrap();
        let tick = w.tick;
        let before = w
            .shape_island(Shape::Paint {
                tool: Brush::Drain,
                center: [at.x, at.z],
                radius: 2.,
                strength: 1.,
                softness: 0.5,
                target: 0.,
            })
            .unwrap();
        let bed = w.terrain().unwrap().surface().height(at.x, at.z).unwrap();
        assert!(bed < stage);
        assert!(crate::island_climate::water_column(w.terrain().unwrap(), at.x, at.z).is_none());
        assert_eq!(w.entity(boat).unwrap().position, Vec3f::new(at.x, bed, at.z));
        let mut w = reload(&w);
        w.restore_village(before).unwrap();
        assert_eq!(w.tick, tick);
        assert_eq!(w.entity(boat).unwrap().position, Vec3f::new(at.x, stage, at.z));
    }

    #[test]
    fn leaf_boat_stays_in_hand_while_edited_water_settles_and_reopens() {
        let mut w = world();
        let boat = leaf_boat(&w);
        let at = w.entity(boat).unwrap().position;
        w.shape_island(Shape::Paint {
            tool: Brush::Water,
            center: [at.x, at.z],
            radius: 2.,
            strength: 1.,
            softness: 0.5,
            target: 0.,
        })
        .unwrap();
        let level = |w: &HeadlessWorld| w.terrain().unwrap().surface().water_height_at(at.x, at.z).unwrap();
        let start = level(&w);
        w.begin_player_hold(boat).unwrap();
        // No new cursor sample. The support still moves every water step.
        w.advance_village().unwrap();
        let now = level(&w);
        assert_ne!(start, now);
        let grip = Vec3f::new(at.x, now + 1.3, at.z);
        assert_eq!(w.entity(boat).unwrap().position, grip);
        let mut restored = reload(&w);
        assert_eq!(restored.player_held_object(), Some(boat));
        assert_eq!(restored.entity(boat).unwrap().position, grip);
        assert_eq!(restored.release_player_hold().unwrap(), Some(boat));
        assert_eq!(restored.entity(boat).unwrap().position, Vec3f::new(at.x, now, at.z));
    }

    #[test]
    fn leaf_boat_from_satchel_lands_on_edited_water_before_the_next_tick() {
        let mut w = world();
        let boat = leaf_boat(&w);
        let at = w.entity(boat).unwrap().position;
        let tick = w.tick;
        w.begin_player_hold(boat).unwrap();
        w.store_held_item(boat).unwrap();
        let site = free(&w, "camp_lantern");
        w.shape_island(Shape::Paint {
            tool: Brush::Water,
            center: [at.x, at.z],
            radius: 2.,
            strength: 1.,
            softness: 0.5,
            target: 0.,
        })
        .unwrap();
        assert!(w.entity(boat).is_none());
        let mut w = reload(&w);
        let level = w.terrain().unwrap().surface().water_height_at(at.x, at.z).unwrap();
        assert!(level > at.y);
        w.take_stored_item(boat, Some(Vec3f::new(site.x, 0., site.z))).unwrap();
        w.move_player_hold(at).unwrap();
        assert_eq!(w.release_player_hold().unwrap(), Some(boat));
        let mut w = reload(&w);
        assert_eq!(w.tick, tick);
        assert_eq!(w.entity(boat).unwrap().position, Vec3f::new(at.x, level, at.z));
        w.advance_village().unwrap();
        let next = w.terrain().unwrap().surface().water_height_at(at.x, at.z).unwrap();
        assert!((w.entity(boat).unwrap().position.y - next).abs() <= 0.001);
        assert_eq!(w.entity(boat).unwrap().grounded_physical.velocity, Vec3f::ZERO);
    }

    #[test]
    fn unrelated_objects_and_leaf_boat_are_not_reseated() {
        let mut w = world();
        let boat_id = leaf_boat(&w);
        let boat_before = w.entity(boat_id).unwrap().position;
        let agent_id = w.objects.values().find(|o| o.organism_id == Some(OrganismId(1))).unwrap().id;
        let agent_before = w.entity(agent_id).unwrap().position;
        // Sculpt far away from both the agent and the leaf boat.
        let far = free(&w, "camp_lantern");
        let before = w
            .shape_island(Shape::Paint {
                tool: Brush::Raise,
                center: [far.x, far.z],
                radius: 3.0,
                strength: 1.5,
                softness: 0.6,
                target: 0.,
            })
            .unwrap();
        assert_eq!(w.entity(boat_id).unwrap().position, boat_before);
        assert_eq!(w.entity(agent_id).unwrap().position, agent_before);
        // Undo also leaves unrelated objects untouched.
        w.restore_village(before).unwrap();
        assert_eq!(w.entity(boat_id).unwrap().position, boat_before);
        assert_eq!(w.entity(agent_id).unwrap().position, agent_before);
    }

    #[test]
    fn relocation_is_gentle_and_runs_at_completion_for_creature_ball_and_item() {
        let mut w = world();
        let p = free(&w, "egg_incubator_cradle");
        w.shape_island(Shape::Place(p.clone(), None)).unwrap();
        let id = w.village().unwrap().latest();
        assert!(w.village().unwrap().forming.contains_key(&id));
        // Move a creature, a ball, and an egg onto the forming building site BEFORE completion.
        let org = OrganismId(1);
        let agent_id = w.objects.values().find(|o| o.organism_id == Some(org)).unwrap().id;
        let ball_id = w.objects.values().find(|o| o.kind == WorldObjectKind::Ball).unwrap().id;
        let genome = w.organism_registry.get(org).unwrap().genome().clone();
        let habitat = w.habitats.membership(org).unwrap().habitat_id;
        let site = Vec3f::new(p.x, 0., p.z);
        w.editor_move_object(agent_id, site).unwrap();
        w.editor_move_object(ball_id, Vec3f::new(p.x + 0.1, 0., p.z)).unwrap();
        w.objects.get_mut(&ball_id.raw()).unwrap().grounded_physical.velocity = Vec3f::new(2., 0., 1.);
        let egg_id = w.lay_island_egg(Vec3f::new(p.x - 0.1, 0., p.z), habitat, genome, None, 0.).unwrap();
        // Complete the building: all three must be gently relocated out of the completed structure.
        w.advance_shaping(3.0, Some(id), None).unwrap();
        assert_eq!(w.village().unwrap().progress(id), 1.0);
        for eid in [agent_id, ball_id, egg_id] {
            let obj = w.entity(eid).unwrap();
            assert!(p.distance(obj.position.x, obj.position.z) >= obj.radius, "still overlapping for {eid:?}");
            assert!(w.terrain().unwrap().walkable(obj.position.x, obj.position.z));
            assert_eq!(obj.grounded_physical.velocity, Vec3f::ZERO);
        }
        assert_eq!(w.island_vitals(org).unwrap().last_position, w.entity(agent_id).unwrap().position);

        // Planting non-solid wildflowers near a creature must NOT relocate the creature.
        let agent_pos = w.entity(agent_id).unwrap().position;
        let flower_pos = [agent_pos.x + 0.1, agent_pos.z + 0.1];
        if w.shape_island(Shape::Grow {
            kind: "wildflower_patch".into(),
            center: flower_pos,
            radius: 1.5,
            density: 1.5,
            erase: false,
        })
        .is_ok()
        {
            assert_eq!(w.entity(agent_id).unwrap().position, agent_pos);
        }

        // Saving while player holds an object over sculpted terrain must reload cleanly.
        let sculpt = free(&w, "camp_lantern");
        w.shape_island(Shape::Paint {
            tool: Brush::Raise,
            center: [sculpt.x, sculpt.z],
            radius: 3.0,
            strength: 1.5,
            softness: 0.6,
            target: 0.,
        })
        .unwrap();
        w.editor_move_object(ball_id, Vec3f::new(sculpt.x, 0., sculpt.z)).unwrap();
        w.begin_player_hold(ball_id).unwrap();
        let reloaded = reload(&w);
        assert_eq!(reloaded.player_held_object(), Some(ball_id));
    }

    #[test]
    fn multiple_buildings_function_independently() {
        let mut w = world();
        let pav2 = free(&w, "hearth_pavilion");
        w.shape_island(Shape::Place(pav2.clone(), None)).unwrap();
        let pid = w.village().unwrap().latest();
        let inside2 = Vec3f::new(pav2.x, w.terrain().unwrap().surface().height(pav2.x, pav2.z).unwrap(), pav2.z);
        // A rotated fireplace has a stone jamb past the radius of the
        // coals. It should only block movement once it has formed.
        let (sin, cos) = pav2.yaw.sin_cos();
        let [h2x, h2z] = pav2.hearth();
        let jamb = Vec3f::new(h2x + 1.17 * cos, inside2.y, h2z - 1.17 * sin);
        assert!(w.grounded_unladen_endpoint(jamb, jamb).is_some());
        assert_ne!(w.village_shelter(inside2), Some(crate::IslandShelter::Pavilion));
        w.advance_shaping(3.0, Some(pid), None).unwrap();
        // Both original and second pavilion provide shelter and thermal warmth.
        let pav1 = w.building_position(Building::Pavilion);
        assert_eq!(w.village_shelter(pav1), Some(crate::IslandShelter::Pavilion));
        assert_eq!(w.village_shelter(inside2), Some(crate::IslandShelter::Pavilion));
        assert!(w.grounded_unladen_endpoint(jamb, jamb).is_none());
        // Stand in front of the finished fire on real walkable ground.
        let near_h2 = w
            .grounded_unladen_endpoint(inside2, Vec3f::new(pav2.x - 0.8 * sin, inside2.y, pav2.z - 0.8 * cos))
            .unwrap();
        assert!(w.village_warmth(near_h2, crate::headless::island_life::PAVILION_HEARTH_WARMTH_RADIUS));
        // Second pavilion hearth also emits sensory radiant warmth on tactile_contact[3].
        let org = OrganismId(1);
        let agent_id = w.objects.values().find(|o| o.organism_id == Some(org)).unwrap().id;
        w.editor_move_object(agent_id, near_h2).unwrap();
        let bio = *w.organism_registry.get(org).unwrap().biochemistry();
        let frame = w
            .perception_frame_draft(org, bio.tick, alife_core::SensorProfile::GroundedTerrainVisionV1, bio.homeostasis)
            .unwrap();
        assert!(frame.sensory().channels.tactile_contact[3] > 0.2);

        // Removing the original pavilion removes its shelter and radiant warmth (no phantom hearth).
        let orig_pav_id = w
            .village()
            .unwrap()
            .pieces
            .iter()
            .find_map(|(&id, p)| (id != pid && p.kind == "hearth_pavilion").then_some(id))
            .unwrap();
        let orig_hearth = w.hearth_xz();
        w.shape_island(Shape::Remove(orig_pav_id)).unwrap();
        assert_eq!(w.village_shelter(pav1), None);
        assert_eq!(w.village_shelter(inside2), Some(crate::IslandShelter::Pavilion));
        let near_old = Vec3f::new(orig_hearth[0] + 0.9, 0., orig_hearth[1]);
        assert!(!w.village_warmth(near_old, crate::headless::island_life::PAVILION_HEARTH_WARMTH_RADIUS));
    }

    #[test]
    fn shaper_move_history_keeps_live_work_and_the_same_working_kiln() {
        let mut w = world();
        let first = free(&w, "egg_incubator_cradle");
        w.shape_island(Shape::Place(first.clone(), None)).unwrap();
        let id = w.village_snapshot().latest();
        let label = piece_label(id, &first);
        w.advance_shaping(0.6, Some(id), None).unwrap();
        w.try_advance_tick().unwrap();
        let next = free(&w, &first.kind);
        let undo = w.shape_island(Shape::Place(next.clone(), Some(id))).unwrap();
        assert_eq!(w.village_snapshot().pieces[&id].born, undo.pieces[&id].born);
        assert_eq!(w.village_snapshot().progress(id), 0.25);
        w.advance_shaping(Village::duration(&next) * 0.25, None, None).unwrap();
        let redo = w.village_snapshot();
        w.restore_village(undo).unwrap();
        assert_eq!(w.village_snapshot().forming[&id], 0.5);
        assert_eq!(w.entity_id(&label), None);
        // Even a destination snapshot without a timer cannot finish live work.
        let mut finished = redo.clone();
        Arc::make_mut(&mut finished).forming.remove(&id);
        let mut earlier = w.clone();
        earlier.restore_village(finished).unwrap();
        assert_eq!(earlier.village_snapshot().forming[&id], 0.5);
        assert_eq!(earlier.entity_id(&label), None);

        w.advance_shaping(0.6, Some(id), None).unwrap();
        let undo = w.village_snapshot();
        w.restore_village(redo).unwrap();
        assert_eq!(w.village_snapshot().forming[&id], 0.75);
        assert_eq!(w.entity_id(&label), None);

        let org = OrganismId(1);
        let genome = w.organism_registry.get(org).unwrap().genome().clone();
        let habitat = w.habitats.membership(org).unwrap().habitat_id;
        let ball = w.lay_island_egg(Vec3f::new(first.x, 0., first.z), habitat, genome, None, 0.).unwrap();
        assert!(!w.load_station_ball(ball, id));
        w.advance_shaping(0.6, Some(id), None).unwrap();
        let kiln = w.entity_id(&label).unwrap();
        let redo = w.village_snapshot();
        let mut w = reload(&w);
        for (design, site) in [(undo, first), (redo, next)] {
            w.restore_village(design).unwrap();
            assert!(!w.village_snapshot().forming.contains_key(&id));
            assert_eq!(w.entity_id(&label), Some(kiln));
            let pos = w.entity(kiln).unwrap().position;
            assert_eq!((pos.x, pos.z), (site.x, site.z));
            assert_eq!(w.entity(kiln).unwrap().grounded_physical.velocity, Vec3f::ZERO);
            assert_eq!(w.island_care_at(pos, IslandCareKind::Incubator, 0.2), Some(kiln));
            let loose = w.entity(ball).unwrap();
            assert!(site.distance(loose.position.x, loose.position.z) >= loose.radius);
            assert!(w.terrain().unwrap().walkable(loose.position.x, loose.position.z));
            assert!(w.load_station_ball(ball, id));
            assert!(w.ball_at_kiln(ball));
            assert!(w.reserve_clay_ball(None));
        }
    }

    #[test]
    fn shaper_move_history_keeps_a_lantern_finished_between_rotation_undo_and_redo() {
        let mut w = world();
        let p = free(&w, "camp_lantern");
        w.shape_island(Shape::Place(p.clone(), None)).unwrap();
        let id = w.village_snapshot().latest();
        w.advance_shaping(0.6, Some(id), None).unwrap();
        let rotated = Piece { yaw: p.yaw + std::f32::consts::PI, ..p.clone() };
        let undo = w.shape_island(Shape::Place(rotated.clone(), Some(id))).unwrap();
        let redo = w.village_snapshot();
        w.restore_village(undo).unwrap();
        let undo = w.village_snapshot();
        w.advance_shaping(Village::duration(&p), None, None).unwrap();
        let label = piece_label(id, &p);
        let lamp = w.entity_id(&label).unwrap();
        w.restore_village(redo).unwrap();
        assert_eq!(w.island_care(lamp).unwrap().yaw, rotated.yaw);
        w.begin_player_hold(lamp).unwrap();
        assert_eq!(w.restore_village(undo.clone()), Err("Put down the held object first"));
        assert_eq!(w.release_player_hold().unwrap(), Some(lamp));
        w.restore_village(undo).unwrap();
        w.advance_shaping(40., None, None).unwrap();
        assert_eq!(w.entity_id(&label), Some(lamp));
        assert_eq!(w.island_care(lamp).unwrap().yaw, p.yaw);
        assert_eq!(w.objects.values().filter(|o| o.label == label).count(), 1);
    }

    #[test]
    fn shaper_move_history_does_not_share_work_with_a_reused_piece_number() {
        let mut w = world();
        let p = free(&w, "camp_lantern");
        let empty = w.shape_island(Shape::Place(p.clone(), None)).unwrap();
        let id = w.village_snapshot().latest();
        w.advance_shaping(0.6, Some(id), None).unwrap();
        let partial = w.shape_island(Shape::Remove(id)).unwrap();
        assert!(!w.village_snapshot().forming.contains_key(&id));
        w.restore_village(partial.clone()).unwrap();
        assert_eq!(w.village_snapshot().forming[&id], 0.25);
        let other = free(&w, &p.kind);
        w.restore_village(empty.clone()).unwrap();
        w.shape_island(Shape::Place(free(&w, "woven_nest_bed"), None)).unwrap();
        assert_eq!(w.village_snapshot().latest(), id);
        w.restore_village(partial.clone()).unwrap();
        assert_eq!(w.village_snapshot().forming[&id], 0.25);
        w.restore_village(empty).unwrap();
        w.try_advance_tick().unwrap();
        w.shape_island(Shape::Place(other, None)).unwrap();
        assert_eq!(w.village_snapshot().latest(), id);
        w.advance_shaping(2.4, Some(id), None).unwrap();
        let replacement = w.entity_id(&piece_label(id, &p)).unwrap();
        w.restore_village(partial).unwrap();
        assert_eq!(w.village_snapshot().forming[&id], 0.25);
        assert!(w.entity(replacement).is_none());
    }

    #[test]
    fn moved_shaper_piece_is_stationary_for_the_observer_and_after_reload_and_undo() {
        for kind in ["woven_nest_bed", "singing_stone_plate"] {
            let mut w = world();
            let first = free(&w, kind);
            w.shape_island(Shape::Place(first.clone(), None)).unwrap();
            let id = w.village_snapshot().latest();
            w.advance_shaping(3., Some(id), None).unwrap();
            let entity = w.entity_id(&piece_label(id, &first)).unwrap();
            let original = w.entity(entity).unwrap().position;
            let next = free(&w, kind);
            let undo = w.shape_island(Shape::Place(next.clone(), Some(id))).unwrap();
            let placed = w.entity(entity).unwrap().position;
            assert_ne!(placed, original);
            assert_eq!((placed.x, placed.z), (next.x, next.z));

            // Stand the test observer beside the piece. Inspect the observed
            // world velocity, independent of the observer's own movement.
            let observer = OrganismId(1);
            let agent = w.agent_for(observer).unwrap().id;
            w.editor_move_object(agent, placed).unwrap();
            w.try_advance_tick().unwrap();
            let snapshot = w.physical_observation_snapshot(observer, w.tick()).unwrap();
            let seen = snapshot.visible.iter().find(|o| o.transport_entity == entity).unwrap();
            assert_eq!(seen.position, placed);
            assert_eq!(seen.properties.velocity, Vec3f::ZERO, "{kind}");
            let mut loaded = reload(&w);
            assert_eq!(loaded.entity(entity).unwrap().grounded_physical.velocity, Vec3f::ZERO);
            loaded.restore_village(undo).unwrap();
            let restored = loaded.entity(entity).unwrap();
            assert_eq!((restored.position.x, restored.position.z), (original.x, original.z));
            assert_eq!(restored.grounded_physical.velocity, Vec3f::ZERO);
        }
    }

    #[test]
    fn packing_an_original_prop_without_moving_it_releases_its_plot_across_history() {
        let mut w = world();
        for kind in ["camp_lantern", "woven_nest_bed"] {
            let original = w.village_snapshot();
            let (&piece, p) = original.pieces.iter().find(|(_, p)| p.kind == kind).unwrap();
            let label = piece_label(piece, p);
            let id = w.entity_id(&label).unwrap();
            let key = w.entity(id).unwrap().tracking_key;
            w.begin_player_hold(id).unwrap();
            w.store_held_item(id).unwrap();
            assert!(!w.village_snapshot().pieces.contains_key(&piece));
            w.restore_village(original).unwrap();
            assert!(!w.village_snapshot().pieces.contains_key(&piece));
            assert!(w.entity_id(&label).is_none());
            assert_eq!(w.island_dressing_state().unwrap().satchel[&id.raw()].object.tracking_key, key);
        }
    }

    #[test]
    fn shaper_history_does_not_reclaim_loose_or_stored_care() {
        for (kind, pack) in [("camp_lantern", true), ("woven_nest_bed", false)] {
            let mut w = world();
            let p = free(&w, kind);
            let before = w.shape_island(Shape::Place(p.clone(), None)).unwrap();
            let id = w.village_snapshot().latest();
            w.advance_shaping(Village::duration(&p), None, None).unwrap();
            let label = piece_label(id, &p);
            let item = w.entity_id(&label).unwrap();
            let key = w.entity(item).unwrap().tracking_key;
            w.begin_player_hold(item).unwrap();
            assert_eq!(w.release_player_hold().unwrap(), Some(item));
            let turned = Piece { yaw: p.yaw + std::f32::consts::PI, ..p.clone() };
            let undo = w.shape_island(Shape::Place(turned, Some(id))).unwrap();
            let rotated = w.village_snapshot();
            let resident = w.entity(w.organism_entity_ids()[0].1).unwrap().position;
            let at = w.safe_spot(&w.village_snapshot(), item, resident, w.entity(item).unwrap().radius).unwrap();

            w.begin_player_hold(item).unwrap();
            if pack {
                w.store_held_item(item).unwrap();
                w.restore_village(undo.clone()).unwrap();
                assert!(w.entity_id(&label).is_none());
                assert!(!w.village_snapshot().pieces.contains_key(&id));
                w.take_stored_item(item, Some(at)).unwrap();
            }
            assert_eq!(w.player_held_object(), Some(item));
            w.move_player_hold(at).unwrap();
            assert_eq!(w.release_player_hold().unwrap(), Some(item));
            assert!(w.preview_piece(&p, None).is_ok());
            if !pack {
                w.restore_village(undo).unwrap();
            }
            assert!(!w.village_snapshot().pieces.contains_key(&id));
            assert_eq!(w.entity(item).unwrap().position, at);

            w.restore_village(rotated).unwrap();
            assert!(!w.village_snapshot().pieces.contains_key(&id));
            assert_eq!(w.entity_id(&label), Some(item));
            assert_eq!(w.entity(item).unwrap().position, at);
            w.restore_village(before).unwrap();
            w.shape_island(Shape::Place(p.clone(), None)).unwrap();
            let replacement = w.village_snapshot().latest();
            w.advance_shaping(Village::duration(&p), None, None).unwrap();
            assert_ne!(w.entity_id(&piece_label(replacement, &p)).unwrap(), item);
            assert_eq!(w.entity(item).unwrap().tracking_key, key);
            assert_eq!(w.entity(item).unwrap().position, at);
        }
    }

    #[test]
    fn shaper_move_and_undo_cannot_teleport_a_carried_lantern() {
        let mut w = world();
        let first = free(&w, "camp_lantern");
        w.shape_island(Shape::Place(first.clone(), None)).unwrap();
        let id = w.village_snapshot().latest();
        w.advance_shaping(3., Some(id), None).unwrap();
        let second = free(&w, "camp_lantern");
        let undo = w.shape_island(Shape::Place(second.clone(), Some(id))).unwrap();
        let lamp = w.entity_id(&piece_label(id, &second)).unwrap();
        let org = OrganismId(1);
        let agent = w.agent_for(org).unwrap().id;
        w.editor_move_object(agent, w.entity(lamp).unwrap().position).unwrap();
        let grab =
            HeadlessWorldCommand::structured(org, HeadlessActionIds::GRAB, ActionKind::Interact, Some(lamp), None)
                .unwrap();
        assert!(w.apply_command(&grab).unwrap().execution.succeeded);
        let held = w.entity(lamp).unwrap().position;
        let design = w.village_snapshot();
        assert!(w.preview_piece(&first, Some(id)).is_err());
        assert!(w.restore_village(undo).is_err());
        assert_eq!(w.village_snapshot(), design);
        assert_eq!(w.entity(lamp).unwrap().carried_by, Some(org));
        assert_eq!(w.entity(lamp).unwrap().position, held);
    }

    #[test]
    fn shaper_water_contact_depends_on_deck_height_even_under_cover() {
        let mut w = world();
        let [x, z] = crate::sanctuary::BRIDGE_XZ;
        let [px, pz] = w.pavilion_xz();
        let mut v = w.village_snapshot();
        Arc::make_mut(&mut v).sync_spans();
        w.dressing_mut().village = Some(v.clone());
        w.restore_relief().unwrap();
        let surface = w.terrain().unwrap().surface().clone();
        let deck = Vec3f::new(x, surface.height(x, z).unwrap(), z);
        let floor = Vec3f::new(px, surface.height(px, pz).unwrap(), pz);
        assert!(deck.y - surface.bed_height(x, z).unwrap() > 0.3);
        let depth = |p: Vec3f, offset: f32| {
            let k = land::at(p.x, p.z);
            let [a, b] = land::point(k);
            (k, p.y + offset - surface.bed_height(a, b).unwrap())
        };
        for offset in [-0.08, 0.08] {
            let water = Arc::make_mut(&mut Arc::make_mut(&mut v).water);
            water.depth.extend([depth(deck, offset), depth(floor, 0.12)]);
            w.dressing_mut().village = Some(v.clone());
            w.restore_relief().unwrap();
            assert_eq!(w.island_water_at(x, z), Some(crate::IslandWater::Fresh));
            let site = w.island_thermal_site(deck).unwrap();
            assert_eq!(site.water.is_some(), offset > 0.);
            let roof = w.island_thermal_site(floor).unwrap();
            assert!(!roof.outside && roof.water.is_some());
        }
        // Lower only the bed, leaving the banks and deck in place.
        let relief = Arc::make_mut(&mut Arc::make_mut(&mut v).terrain);
        relief.heights.extend(land::disk([x, z], 2.).map(|(k, _)| (k, -1.)));
        for offset in [-0.08, 0.08] {
            let water = Arc::make_mut(&mut Arc::make_mut(&mut v).water);
            water.depth.insert(land::at(x, z), deck.y + offset + 1.);
            w.dressing_mut().village = Some(v.clone());
            w.restore_relief().unwrap();
            assert_eq!(w.island_water_at(x, z), Some(crate::IslandWater::Salt));
            assert_eq!(w.island_thermal_site(deck).unwrap().water.is_some(), offset > 0.);
        }
    }

    #[test]
    fn shaper_lotus_waits_for_water_to_replace_a_packed_bulb() {
        let mut w = HeadlessWorld::new(26);
        w.enable_island_v2_for_new_game().unwrap();
        let center = [90., 202.5];
        let water = |tool| Shape::Paint { tool, center, radius: 2.8, strength: 0.15, softness: 0.65, target: 0. };
        w.shape_island(water(Brush::Scoop)).unwrap();
        w.shape_island(water(Brush::Spring)).unwrap();
        w.shape_island(Shape::Grow { kind: "lotus_pad_bloom".into(), center, radius: 1., density: 0.24, erase: false })
            .unwrap();
        let pad = w.village_snapshot().latest();
        w.advance_shaping(2., None, Some((center, 1.))).unwrap();
        let label = format!("village-fruit-{pad}");
        let bulb = w.entity_id(&label).unwrap();
        w.begin_player_hold(bulb).unwrap();
        w.store_held_item(bulb).unwrap();
        let wet = w.shape_island(water(Brush::Drain)).unwrap();
        assert!(w.island_water_at(center[0], center[1]).is_none());
        w.tick = Tick::new(120);
        w.advance_village().unwrap();
        assert!(w.entity_id(&label).is_none());
        w.restore_village(wet).unwrap();
        w.tick = Tick::new(240);
        w.advance_village().unwrap();
        let next = w.entity_id(&label).unwrap();
        assert_ne!(next, bulb);
        assert_eq!(w.island_food(next).unwrap().variety, FoodVariety::LotusBulb);
        assert!(w.island_dressing_state().unwrap().satchel.values().any(|i| i.object.id == bulb));
    }

    #[test]
    fn shaper_fruit_waits_for_physical_space_then_regrows_at_the_plant() {
        let mut w = world();
        let mut p = free(&w, "camp_lantern");
        p.kind = "sunberry_bush".into();
        let id = w.village_snapshot().latest() + 1;
        let name = format!("village-fruit-{id}");
        let pos = Vec3f::new(p.x, 0., p.z);
        w.spawn_solid("fruit-blocker".into(), pos, 4., false).unwrap();
        let blocker = w.entity_id("fruit-blocker").unwrap();
        w.grow_produce(id, &p).unwrap();
        assert!(w.entity_id(&name).is_none());
        w.editor_remove_object(blocker).unwrap();
        w.grow_produce(id, &p).unwrap();
        let fruit = w.entity_id(&name).unwrap();
        assert_eq!(w.island_food(fruit).unwrap().variety, FoodVariety::Sunberry);
        let at = w.entity(fruit).unwrap().position;
        assert!(w.terrain().unwrap().walkable(at.x, at.z));
        assert!(w.objects.values().all(|o| !o.blocks_position(at)));
        w.grow_produce(id, &p).unwrap();
        assert_eq!(w.entity_id(&name), Some(fruit));
    }

    #[test]
    fn tree_produce_lands_on_dry_ground_just_beyond_scaled_roots() {
        let mut w = HeadlessWorld::new(26);
        w.enable_island_v2_for_new_game().unwrap();
        let mut p = free(&w, "hearth_pavilion");
        let id = w.village_snapshot().latest() + 1;
        let label = format!("village-fruit-{id}");
        for (kind, reach) in [
            ("hearth_oak", 3.4102),
            ("highland_pine", 2.0291),
            ("lantern_pear_tree", 1.3565),
            ("golden_peach_tree", 0.9587),
            ("sun_fig_tree", 2.1701),
        ] {
            p.kind = kind.into();
            for scale in [0.78, 1.22] {
                p.scale = scale;
                w.grow_produce(id, &p).unwrap();
                let fruit = w.entity_id(&label).unwrap();
                let o = w.entity(fruit).unwrap();
                let at = o.position;
                let gap = (at.x - p.x).hypot(at.z - p.z) - reach * scale;
                assert!(gap >= o.radius && gap < 0.82, "{kind} at scale {scale}, gap {gap}");
                assert_eq!(Some(at.y), w.terrain().unwrap().surface().height(at.x, at.z));
                assert!(w.terrain().unwrap().walkable(at.x, at.z) && w.island_water_at(at.x, at.z).is_none());
                w.editor_remove_object(fruit).unwrap();
            }
        }
    }

    #[test]
    fn crowded_oak_retries_without_moving_an_existing_drop() {
        let mut w = world();
        let (_, tree, first) = grown_oak(&mut w);
        let label = format!("village-fruit-{tree}");
        let oak = w.village_snapshot();
        let p = &oak.pieces[&tree];
        let at = w.entity(first).unwrap().position;
        let mut w = reload(&w);
        assert_eq!(w.entity(first).unwrap().position, at);
        w.editor_remove_object(first).unwrap();
        w.spawn_solid("blocked".into(), Vec3f::new(p.x, 0., p.z), 6., false).unwrap();
        w.tick = Tick::new(120);
        w.advance_village().unwrap();
        assert!(w.entity_id(&label).is_none());
        w.editor_remove_object(w.entity_id("blocked").unwrap()).unwrap();
        w.spawn_solid("stone".into(), at, 0.5, false).unwrap();
        w.tick = Tick::new(237);
        w.advance_village().unwrap();
        assert!(w.entity_id(&label).is_none());
        w.tick = Tick::new(240);
        w.advance_village().unwrap();
        let id = w.entity_id(&label).unwrap();
        let other = w.entity(id).unwrap().position;
        assert!((at.x - other.x).hypot(at.z - other.z) > 0.7);
        w.editor_remove_object(w.entity_id("stone").unwrap()).unwrap();
        w.tick = Tick::new(360);
        w.advance_village().unwrap();
        assert_eq!(w.entity_id(&label), Some(id));
        assert_eq!(w.entity(id).unwrap().position, other);
        w.begin_player_hold(id).unwrap();
        assert_eq!(w.player_held_object(), Some(id));
    }

    fn grown_oak(w: &mut HeadlessWorld) -> (Arc<Village>, u64, WorldEntityId) {
        let site = free(w, "hearth_pavilion");
        let at = [site.x, site.z];
        let before = w.shape_island(grow_at("hearth_oak", at, false)).unwrap();
        let tree = w.village_snapshot().latest();
        w.advance_shaping(1.6, None, Some((at, 1.))).unwrap();
        let acorn = w.entity_id(&format!("village-fruit-{tree}")).unwrap();
        assert_eq!(w.island_food(acorn).unwrap().variety, FoodVariety::HearthAcorn);
        (before, tree, acorn)
    }

    fn wild_berry(w: &HeadlessWorld) -> (WorldEntityId, Shape) {
        let resident = w.entity(w.organism_entity_ids()[0].1).unwrap().position;
        island_dressing()
            .iter()
            .filter(|row| row.kind == "sunberry_bush")
            .find_map(|row| {
                let id = w.entity_id(&format!("{}-food", row.id))?;
                let p = w.entity(id)?.position;
                (w.terrain()?.walkable(p.x, p.z) && (p.x - resident.x).hypot(p.z - resident.z) > 10.)
                    .then(|| (id, grow_at(&row.kind, [row.position[0], row.position[2]], true)))
            })
            .expect("walkable wild berry away from the nursery")
    }

    #[test]
    fn authored_food_carried_away_survives_uproot_and_regrows_only_after_eating() {
        let mut w = world();
        let (id, uproot) = wild_berry(&w);
        let berry = w.entity(id).unwrap().clone();
        let food = w.island_food(id).unwrap();
        let (org, body) = w.organism_entity_ids()[0];
        let at = w.entity(body).unwrap().position;
        w.begin_player_hold(id).unwrap();
        w.move_player_hold(at).unwrap();
        assert_eq!(w.release_player_hold().unwrap(), Some(id));
        let mut w = reload(&w);
        let before = w.shape_island(uproot).unwrap();
        let cleared = w.village_snapshot();
        assert_eq!(w.entity_id(&berry.label), Some(id));
        w.restore_village(before.clone()).unwrap();
        w.restore_village(cleared.clone()).unwrap();
        let kept = w.entity(id).unwrap();
        assert_eq!(kept.position, at);
        assert_eq!(kept.tracking_key, berry.tracking_key);
        assert_eq!(kept.grounded_physical.chemical, berry.grounded_physical.chemical);
        assert_eq!(w.island_food(id), Some(food));

        let eat = HeadlessWorldCommand::eat(org, id).unwrap();
        assert!(w.apply_command(&eat).unwrap().execution.succeeded);
        w.advance_island_food().unwrap();
        assert_eq!(w.island_food(id).unwrap().stage, FoodStage::Composted);
        for restored in [false, true] {
            let mut w = w.clone();
            if restored {
                w.restore_village(before.clone()).unwrap();
                assert_eq!(w.entity_id(&berry.label), Some(id));
            }
            w.tick = Tick::new(w.tick.raw() + crate::ISLAND_DAY_TICKS / 2);
            w.advance_island_climate();
            w.advance_island_food().unwrap();
            assert!(w.entity(id).is_none());
            let next = w.entity_id(&berry.label);
            assert_eq!(next.is_some(), restored);
            if let Some(next) = next {
                assert_eq!(w.entity(next).unwrap().position, berry.position);
                assert_eq!(w.island_food(next).unwrap().stage, FoodStage::Fresh);
            }
        }
    }

    #[test]
    fn authored_food_packed_during_undo_keeps_one_drop_across_reload_and_redo() {
        let mut w = world();
        let (id, uproot) = wild_berry(&w);
        let berry = w.entity(id).unwrap().clone();
        let food = w.island_food(id);
        w.begin_player_hold(id).unwrap();
        w.store_held_item(id).unwrap();
        let before = w.shape_island(uproot).unwrap();
        let cleared = w.village_snapshot();
        let mut w = reload(&w);
        w.restore_village(before).unwrap();
        assert!(w.entity_id(&berry.label).is_none());
        let mut w = reload(&w);
        let resident = w.entity(w.organism_entity_ids()[0].1).unwrap().position;
        w.take_stored_item(id, Some(resident)).unwrap();
        assert_eq!(w.release_player_hold().unwrap(), Some(id));
        w.restore_village(cleared).unwrap();
        assert_eq!(w.entity_id(&berry.label), Some(id));
        assert_eq!(w.entity(id).unwrap().tracking_key, berry.tracking_key);
        assert_eq!(w.island_food(id), food);
    }

    #[test]
    fn authored_food_paving_spares_real_rolls_but_uproot_removes_stationary_drops() {
        let mut w = world();
        let (berry, uproot) = wild_berry(&w);
        let original = w.entity(berry).unwrap().clone();
        w.roll_player_toy(berry, [1., 0.]).unwrap();
        let before = w.shape_island(uproot).unwrap();
        assert!(w.entity(berry).is_none() && !w.toy_rolls.contains_key(&berry.raw()));
        w.restore_village(before).unwrap();
        let replacement = w.entity_id(&original.label).unwrap();
        assert_eq!(w.entity(replacement).unwrap().position, original.position);

        // Ground drops have no bush offset. Choose a clear first step on the real island.
        let (id, center) = island_dressing()
            .iter()
            .filter(|row| row.food().is_some())
            .find_map(|row| {
                let id = w.entity_id(&format!("{}-food", row.id))?;
                w.roll_player_toy(id, [6., 0.]).unwrap();
                w.advance_toy_rolls();
                (w.entity(id)?.position.x > row.position[0] + 0.5).then_some((id, [row.position[0], row.position[2]]))
            })
            .expect("a rollable wild ground drop");
        let moving = w.entity(id).unwrap().clone();
        let before =
            w.shape_island(Shape::Path { tool: Brush::Stone, start: center, end: center, radius: 0.5 }).unwrap();
        let paved = w.village_snapshot();
        assert_eq!(w.entity_id(&moving.label), Some(id));
        let mut w = reload(&w);
        w.restore_village(before).unwrap();
        w.restore_village(paved).unwrap();
        assert_eq!(w.entity(id).unwrap().position, moving.position);
        assert_eq!(w.entity(id).unwrap().tracking_key, moving.tracking_key);
    }

    #[test]
    fn shaper_acorn_roll_survives_undo_and_uproot_without_a_second_drop() {
        let mut w = world();
        let (before, tree, acorn) = grown_oak(&mut w);
        let oak = w.village_snapshot();
        let p = &oak.pieces[&tree];
        let label = format!("village-fruit-{tree}");
        let start = w.entity(acorn).unwrap().position;
        let key = w.entity(acorn).unwrap().tracking_key;
        let food = w.island_food(acorn).unwrap();
        let gift = w.last_player_gift();
        w.roll_player_toy(acorn, [1., 0.]).unwrap();
        assert_eq!(w.entity_id(&label), Some(acorn));
        w.try_advance_tick().unwrap();
        let moving = w.entity(acorn).unwrap().position;
        assert!(moving.x > start.x);
        w.grow_produce(tree, p).unwrap();
        assert!(w.entity_id(&label).is_none());
        let count = w.object_count();
        w.restore_village(before.clone()).unwrap();
        assert_eq!(w.entity(acorn).unwrap().position, moving);
        w.restore_village(oak.clone()).unwrap();
        assert_eq!(w.entity(acorn).unwrap().position, moving);
        assert_eq!(w.object_count(), count);

        // Finish the shove, uproot the oak, then undo the uprooting and retry fruiting.
        for _ in 0..32 {
            w.advance_toy_rolls();
        }
        assert!(!w.toy_rolls.contains_key(&acorn.raw()));
        let at = w.entity(acorn).unwrap().position;
        assert!(at.x > moving.x);
        w.shape_island(grow_at("hearth_oak", [p.x, p.z], true)).unwrap();
        assert!(!w.village_snapshot().pieces.contains_key(&tree));
        assert_eq!(w.entity(acorn).unwrap().position, at);
        w.restore_village(oak.clone()).unwrap();
        w.grow_produce(tree, p).unwrap();
        assert!(w.entity_id(&label).is_none());
        assert_eq!(w.object_count(), count);
        assert_eq!(w.entity(acorn).unwrap().position, at);
        assert_eq!(w.entity(acorn).unwrap().tracking_key, key);
        assert_eq!(w.island_food(acorn), Some(food));
        assert_eq!(w.last_player_gift(), gift);

        // A new planting can reuse even the same species, site and piece number.
        w.restore_village(before).unwrap();
        let site = [p.x, p.z];
        w.shape_island(grow_at("hearth_oak", site, false)).unwrap();
        assert_eq!(w.village_snapshot().latest(), tree);
        w.advance_shaping(1.6, None, Some((site, 1.))).unwrap();
        assert_ne!(w.entity_id(&label).unwrap(), acorn);
        assert_eq!(w.entity(acorn).unwrap().position, at);
    }

    #[test]
    fn shaper_acorn_roll_requires_motion_before_undo_spares_the_drop() {
        let mut w = world();
        let (before, tree, acorn) = grown_oak(&mut w);
        let start = w.entity(acorn).unwrap().position;
        let undo = |mut world: HeadlessWorld| {
            assert_eq!(world.entity_id(&format!("village-fruit-{tree}")), Some(acorn));
            world.restore_village(before.clone()).unwrap();
            assert!(world.entity(acorn).is_none() && world.island_food(acorn).is_none());
            assert!(!world.toy_rolls.contains_key(&acorn.raw()));
        };
        undo(w.clone());
        assert!(w.roll_player_toy(acorn, [0., 0.]).is_err());
        undo(w.clone());
        w.roll_player_toy(acorn, [1., 0.]).unwrap();
        undo(w.clone());
        // The shove goes into a solid already touching the fruit at the start of its sweep.
        w.spawn_solid("acorn-stop".into(), Vec3f::new(start.x + 0.125, start.y, start.z), 0.25, false).unwrap();
        w.try_advance_tick().unwrap();
        let at = w.entity(acorn).unwrap().position;
        assert_eq!((at.x, at.z), (start.x, start.z));
        assert!(!w.toy_rolls.contains_key(&acorn.raw()));
        undo(w);
    }

    #[test]
    fn shaper_acorn_survives_set_down_and_undo_without_an_extra_crop() {
        let mut w = world();
        let (before, tree, acorn) = grown_oak(&mut w);
        let oak = w.village_snapshot();
        let p = &oak.pieces[&tree];
        let resident = w.entity(w.organism_entity_ids()[0].1).unwrap().position;
        let at = w.safe_spot(&oak, acorn, resident, w.entity(acorn).unwrap().radius).unwrap();
        let key = w.entity(acorn).unwrap().tracking_key;
        let food = w.island_food(acorn).unwrap();
        let prior_gift = w.last_player_gift();
        w.begin_player_hold(acorn).unwrap();
        w.move_player_hold(at).unwrap();
        assert_eq!(w.restore_village(before.clone()), Err("Put down the held object first"));
        assert_eq!(w.shape_island(grow_at("hearth_oak", [p.x, p.z], true)), Err("Put down the held object first"));
        assert_eq!(w.player_held_object(), Some(acorn));
        assert_eq!(w.village_snapshot(), oak);
        assert_eq!(w.release_player_hold().unwrap(), Some(acorn));
        let mut w = reload(&w);
        let count = w.object_count();
        w.grow_produce(tree, p).unwrap();
        assert_eq!(w.object_count(), count);
        w.restore_village(before.clone()).unwrap();
        assert_eq!(w.entity(acorn).unwrap().position, at);
        assert_eq!(w.entity(acorn).unwrap().tracking_key, key);
        assert_eq!(w.island_food(acorn), Some(food));
        assert_eq!(w.last_player_gift(), prior_gift);

        // Redo must own its own drop. Undo still removes that unpicked fruit.
        w.restore_village(oak).unwrap();
        let next = w.entity_id(&format!("village-fruit-{tree}")).unwrap();
        assert_ne!(next, acorn);
        w.restore_village(before).unwrap();
        assert!(w.entity(next).is_none() && w.island_food(next).is_none());
        assert_eq!(w.entity(acorn).unwrap().tracking_key, key);
    }

    #[test]
    fn shaper_crop_labels_distinguish_rolls_undo_and_unrelated_food() {
        let id = WorldEntityId(19);
        for label in ["village-picked-3", "village-rolled-3-0", "village-rolled-3-119-", "harvest-19"] {
            assert!(gathered_label(label, id), "{label}");
        }
        for label in [
            "village-fruit-3",
            "village-rolled-3",
            "village-picked-bad",
            "harvest-3",
            "satchel-item-19",
            "player-food-t0-1",
            "orchard-pear",
        ] {
            assert!(!gathered_label(label, id), "{label}");
        }
    }

    #[test]
    fn shaper_acorn_from_satchel_survives_uproot_before_and_after_retry() {
        let mut w = world();
        let (_, tree, acorn) = grown_oak(&mut w);
        let oak = w.village_snapshot();
        let p = &oak.pieces[&tree];
        let key = w.entity(acorn).unwrap().tracking_key;
        let resident = w.entity(w.organism_entity_ids()[0].1).unwrap().position;
        w.begin_player_hold(acorn).unwrap();
        w.store_held_item(acorn).unwrap();
        let packed = reload(&w);
        for retry in [false, true] {
            let mut w = packed.clone();
            assert!(w.entity(acorn).is_none() && w.player_held_object().is_none());
            let label = format!("village-fruit-{tree}");
            if retry {
                w.tick = Tick::new(120);
                // This branch also reloads the detached harvest. Keep the
                // climate at the same tick as the fruit retry, as in play.
                w.advance_island_climate();
                w.advance_village().unwrap();
            }
            let next = w.entity_id(&label);
            assert_eq!(next.is_some(), retry);
            w.take_stored_item(acorn, Some(resident)).unwrap();
            assert_eq!(w.player_held_object(), Some(acorn));
            assert_eq!(w.release_player_hold().unwrap(), Some(acorn));
            let at = w.entity(acorn).unwrap().position;
            assert_eq!(w.entity_id(&label), next);
            assert_eq!(w.entity_id(&format!("village-picked-{tree}")), (!retry).then_some(acorn));
            assert!(w.entity(acorn).unwrap().is_gathered_produce());
            if let Some(fresh) = next {
                assert!(!w.entity(fresh).unwrap().is_gathered_produce());
                assert_eq!(w.entity_id(&format!("harvest-{}", acorn.raw())), Some(acorn));
                let recovered = reload(&w);
                assert!(recovered.entity(acorn).unwrap().is_gathered_produce());
                assert_eq!(recovered.entity(acorn).unwrap().tracking_key, key);
                assert_eq!(recovered.entity_id(&label), Some(fresh));
            }
            w.shape_island(grow_at("hearth_oak", [p.x, p.z], true)).unwrap();
            assert!(!w.village_snapshot().pieces.contains_key(&tree));
            assert!(next.is_none_or(|id| w.entity(id).is_none()));
            assert_eq!(w.entity(acorn).unwrap().tracking_key, key);
            assert_eq!(w.entity(acorn).unwrap().position, at);
            assert_eq!(w.island_food(acorn).unwrap().variety, FoodVariety::HearthAcorn);
            assert!(w.take_stored_item(acorn, None).is_err());
        }
    }

    #[test]
    fn shaper_acorn_packed_during_undo_cannot_claim_a_reused_piece_number() {
        let mut w = world();
        let (before, tree, acorn) = grown_oak(&mut w);
        let p = w.village_snapshot().pieces[&tree].clone();
        w.begin_player_hold(acorn).unwrap();
        w.store_held_item(acorn).unwrap();
        w.restore_village(before).unwrap();
        let mut w = reload(&w);
        let at = [p.x, p.z];
        w.shape_island(grow_at("sunberry_bush", at, false)).unwrap();
        assert_eq!(w.village_snapshot().latest(), tree);
        w.take_stored_item(acorn, None).unwrap();
        w.release_player_hold().unwrap();
        w.advance_shaping(1.6, None, Some((at, 1.))).unwrap();
        let berry = w.entity_id(&format!("village-fruit-{tree}")).unwrap();
        assert_eq!(w.island_food(berry).unwrap().variety, FoodVariety::Sunberry);
        assert_eq!(w.island_food(acorn).unwrap().variety, FoodVariety::HearthAcorn);
    }

    #[test]
    fn food_plants_grow_fast_when_held_and_undo_cleans_fruit() {
        let mut w = world();
        let site = free(&w, "camp_lantern");
        let before = w
            .shape_island(Shape::Grow {
                kind: "sunberry_bush".into(),
                center: [site.x, site.z],
                radius: 0.6,
                density: 1.0,
                erase: false,
            })
            .unwrap();
        let id = w.village().unwrap().latest();
        let fruit_label = format!("village-fruit-{id}");
        // Passive growth is slow (32s) and does not spawn fruit prematurely.
        w.advance_shaping(1.0, None, None).unwrap();
        let passive = w.village().unwrap().progress(id);
        assert!(passive > 0.02 && passive < 0.05);
        assert!(w.entity_id(&fruit_label).is_none());
        // Held growth completes rapidly (1.6s) and spawns the edible variety.
        w.advance_shaping(1.6, None, Some(([site.x, site.z], 1.5))).unwrap();
        assert_eq!(w.village().unwrap().progress(id), 1.0);
        assert!(w.entity_id(&fruit_label).is_some());
        // Undo removes both the plant and its unpicked fruit.
        w.restore_village(before).unwrap();
        assert!(w.entity_id(&fruit_label).is_none());
    }

    #[test]
    fn original_move_building_stays_synced_with_village() {
        let mut w = world();
        let marker = free(&w, "camp_lantern");
        w.shape_island(Shape::Place(marker, None)).unwrap();
        assert!(w.village().is_some());
        let initial = w.building_position(Building::Pavilion);
        let mut dest = None;
        'search: for x in (40..170).step_by(4) {
            for z in (90..210).step_by(4) {
                if w.move_building(Building::Pavilion, x as f32, z as f32).is_ok() {
                    dest = Some((x as f32, z as f32));
                    break 'search;
                }
            }
        }
        let (dx, dz) = dest.expect("level site for pavilion");
        let moved_pos = w.building_position(Building::Pavilion);
        assert_ne!(moved_pos, initial);
        assert!((moved_pos.x - dx).abs() < 0.01 && (moved_pos.z - dz).abs() < 0.01);
        assert_eq!(w.village_shelter(moved_pos), Some(crate::IslandShelter::Pavilion));
        assert_ne!(w.village_shelter(initial), Some(crate::IslandShelter::Pavilion));
        let fire = w.entity_id("island-landmark-pavilion_hearth").unwrap();
        let fire_pos = w.entity(fire).unwrap().position;
        assert_eq!(w.entity(fire).unwrap().grounded_physical.velocity, Vec3f::ZERO);
        assert!((fire_pos.x - w.hearth_xz()[0]).abs() < 0.01 && (fire_pos.z - w.hearth_xz()[1]).abs() < 0.01);
        // A later Shaper edit must keep the moved pavilion where move_building put it.
        let other = free(&w, "trail_cairn");
        w.shape_island(Shape::Place(other, None)).unwrap();
        assert_eq!(w.building_position(Building::Pavilion), moved_pos);
        let reloaded = reload(&w);
        assert_eq!(reloaded.building_position(Building::Pavilion), moved_pos);
        assert_eq!(reloaded.village_shelter(moved_pos), Some(crate::IslandShelter::Pavilion));
    }

    #[test]
    fn fresh_village_includes_finished_studio_near_initial_kiln() {
        let kiln_idx = STRUCTURES.iter().position(|&k| k == "egg_incubator_cradle").unwrap();
        assert_eq!(STRUCTURES.get(kiln_idx + 1), Some(&"studio"));

        let w = world();
        let v = w.village_snapshot();
        assert_eq!(w.village(), Some(v.as_ref()));
        let (&studio_id, studio) = v.pieces.iter().find(|(_, p)| p.kind == "studio").expect("initial studio");
        assert!(!v.forming.contains_key(&studio_id));
        assert_eq!(v.progress(studio_id), 1.0);
        assert_eq!(studio.extent(), [2.15, 1.7]);
        assert!(studio.care().is_none());
        assert_eq!(w.preview_piece(studio, Some(studio_id)), Ok(0));

        let kiln = w.building_position(Building::Kiln);
        let dist = (studio.x - kiln.x).hypot(studio.z - kiln.z);
        assert!(dist > 2.3 && dist < 6.0, "unexpected initial studio-kiln distance: {dist}");
        for (&other_id, other) in &v.pieces {
            if other_id != studio_id && !other.plant() {
                assert!(!studio.overlaps(other), "initial studio overlaps piece {other_id} ({})", other.kind);
            }
        }

        let reloaded = reload(&w);
        assert_eq!(reloaded.village_snapshot().pieces.get(&studio_id), Some(studio));
    }

    #[test]
    fn studio_place_flush_along_kiln_move_save_restore_and_reject_overlap() {
        let mut w = world();
        // Find an open site with room for a standalone kiln + adjacent flush studio.
        let mut site = None;
        'search: for x in 65..135 {
            for z in 162..205 {
                let kiln = Piece {
                    kind: "egg_incubator_cradle".into(),
                    x: x as f32,
                    z: z as f32,
                    yaw: 0.,
                    scale: 1.,
                    born: 0,
                };
                let studio_x =
                    Piece { kind: "studio".into(), x: x as f32 + 2.8, z: z as f32, yaw: 0., scale: 1., born: 0 };
                let studio_z =
                    Piece { kind: "studio".into(), x: x as f32, z: z as f32 + 2.35, yaw: 0., scale: 1., born: 0 };
                let yaw = 0.5_f32;
                let (sn, cs) = yaw.sin_cos();
                let studio_rot = Piece {
                    kind: "studio".into(),
                    x: x as f32 + 2.8 * cs,
                    z: z as f32 - 2.8 * sn,
                    yaw,
                    scale: 1.,
                    born: 0,
                };
                if w.preview_piece(&kiln, None).is_ok()
                    && w.preview_piece(&studio_x, None).is_ok()
                    && w.preview_piece(&studio_z, None).is_ok()
                    && w.preview_piece(&studio_rot, None).is_ok()
                {
                    site = Some((kiln, studio_x, studio_z));
                    break 'search;
                }
            }
        }
        let (kiln, studio_x, studio_z) = site.expect("open site for flush kiln + studio");
        w.shape_island(Shape::Place(kiln.clone(), None)).unwrap();
        let kiln_id = w.village().unwrap().latest();
        w.advance_shaping(3.0, Some(kiln_id), None).unwrap();

        // Flush on X and flush on Z are both allowed; overlapping into the kiln is rejected.
        assert!(w.preview_piece(&studio_x, None).is_ok());
        assert!(w.preview_piece(&studio_z, None).is_ok());
        let bad_x = Piece { x: kiln.x + 2.5, ..studio_x.clone() };
        let bad_z = Piece { z: kiln.z + 2.1, ..studio_z.clone() };
        assert_eq!(w.preview_piece(&bad_x, None), Err("Overlaps another structure"));
        assert_eq!(w.preview_piece(&bad_z, None), Err("Overlaps another structure"));

        // Place flush studio, save/reload mid-forming, complete, move, save/reload, and undo.
        let before_studio = w.shape_island(Shape::Place(studio_x.clone(), None)).unwrap();
        let studio_id = w.village().unwrap().latest();
        assert!(w.village().unwrap().forming.contains_key(&studio_id));
        w.advance_shaping(2.5, None, None).unwrap();
        assert!((w.village().unwrap().progress(studio_id) - 0.1).abs() < 0.001);
        let mut w = reload(&w);
        assert!(w.village().unwrap().forming.contains_key(&studio_id));
        w.advance_shaping(2.5, Some(studio_id), None).unwrap();
        assert_eq!(w.village().unwrap().progress(studio_id), 1.0);
        assert!(w.village().unwrap().pieces[&studio_id].care().is_none());

        // Move the completed studio to the flush-Z position along the same kiln.
        w.shape_island(Shape::Place(studio_z.clone(), Some(studio_id))).unwrap();
        assert_eq!(w.village().unwrap().progress(studio_id), 1.0);
        let saved = reload(&w);
        assert_eq!(saved.village().unwrap().pieces[&studio_id].x, studio_z.x);
        assert_eq!(saved.village().unwrap().pieces[&studio_id].z, studio_z.z);

        // Restoring before placing removes the added studio while keeping the initial studio.
        w.restore_village(before_studio).unwrap();
        assert!(!w.village().unwrap().pieces.contains_key(&studio_id));
        assert_eq!(w.village().unwrap().pieces.values().filter(|q| q.kind == "studio").count(), 1);
    }
}
