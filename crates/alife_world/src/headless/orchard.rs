use super::*;
use crate::orchard::{
    valid_coordinate, OrchardBed, OrchardCourt, OrchardCourtFoot, OrchardGesture, OrchardReceipt, ORCHARD_COURT_REVIEW,
};
use crate::VoxelTileCoord;
use alife_core::ContractError::InvalidId;

const ORCHARD_SIDE_OFFSETS: [(i32, i32); 8] = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)];
const ORCHARD_SIDE_MARGIN: f32 = 0.35;
const ORCHARD_PASSAGE_RADIUS: f32 = 0.55;

fn harvest_radius(object: &WorldObject) -> f32 {
    if object.kind == WorldObjectKind::Obstacle {
        if object.label.starts_with("island-landmark-mossy_boulder_a-") {
            return object.radius * (1.67 / 0.92);
        }
        if object.label.starts_with("island-landmark-mossy_boulder_b-") {
            return object.radius * (1.96 / 0.92);
        }
    }
    object.radius
}

impl HeadlessWorld {
    pub(super) fn dry_level_foot(&self, x: f32, z: f32, r: f32, max_dh: f32) -> Option<(Vec3f, [f32; 2])> {
        let t = self.terrain()?;
        let surface = t.surface();
        let (y, rise) = surface.sample(x, z)?;
        let mut limits = t.limits();
        limits.body_radius = r;
        limits.max_wading_depth = 0.0;
        if !surface.walkable_with(x, z, limits) {
            return None;
        }
        let d = r * std::f32::consts::FRAC_1_SQRT_2;
        for (dx, dz) in [(0., 0.), (r, 0.), (-r, 0.), (0., r), (0., -r), (d, d), (d, -d), (-d, d), (-d, -d)] {
            let h = surface.height(x + dx, z + dz)?;
            if (h - y).abs() > max_dh || surface.water_level.is_some_and(|w| h <= w + 0.035) {
                return None;
            }
        }
        Some((Vec3f::new(x, y, z), rise))
    }

    fn soil_position(&self, tile: VoxelTileCoord) -> Option<Vec3f> {
        if !valid_coordinate(tile) {
            return None;
        }
        let (x, z) = (tile.x as f32 + 0.5, tile.z as f32 + 0.5);
        if self.terrain().is_some_and(|t| !t.walkable(x, z)) {
            return None;
        }
        if self.objects.values().any(|o| {
            let depth = if self.terrain().is_some() { o.position.z } else { o.position.y };
            !o.consumed
                && matches!(o.kind, WorldObjectKind::Obstacle | WorldObjectKind::Hazard)
                && (o.position.x - x).hypot(depth - z) <= o.radius + 0.42
        }) {
            return None;
        }
        Some(if self.terrain().is_some() { Vec3f::new(x, 0., z) } else { Vec3f::new(x, z, 0.) })
    }

    pub fn orchard_court(&self) -> Option<OrchardCourt> {
        if !ORCHARD_COURT_REVIEW {
            return None;
        }
        let id = self.entity_id("player-activity-toy")?;
        let table = self.entity(id)?;
        if !self.original_player_chime(table) || self.player_held_object() == Some(id) {
            return None;
        }
        self.orchard_court_at(id, table.position)
    }

    pub fn orchard_court_preview(&self, chime: WorldEntityId, aim: Vec3f) -> Option<(Vec3f, OrchardCourt)> {
        if !ORCHARD_COURT_REVIEW {
            return None;
        }
        let ground = self.surveyed_original_chime_ground(chime, aim)?;
        let court = self.orchard_court_at(chime, ground).filter(|c| c.open)?;
        Some((ground, court))
    }

    fn orchard_court_at(&self, id: WorldEntityId, at: Vec3f) -> Option<OrchardCourt> {
        let support = self.court_foot(at.x, at.z, self.entity(id)?.radius)?;
        if (support.ground.y - at.y).abs() > 0.012 {
            return None;
        }
        self.ecology
            .orchard_beds
            .iter()
            .filter_map(|bed| self.orchard_court_for_bed(id, at, bed.tile))
            .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.bed.cmp(&b.1.bed)))
            .map(|(_, court)| court)
    }

    fn court_foot(&self, x: f32, z: f32, r: f32) -> Option<OrchardCourtFoot> {
        let (ground, rise) = self.dry_level_foot(x, z, r, 0.18)?;
        Some(OrchardCourtFoot { ground, rise })
    }

    fn orchard_court_for_bed(
        &self,
        chime: WorldEntityId,
        table: Vec3f,
        bed: VoxelTileCoord,
    ) -> Option<(f32, OrchardCourt)> {
        let (x, z) = (bed.x as f32 + 0.5, bed.z as f32 + 0.5);
        let (dx, dz) = (table.x - x, table.z - z);
        let (forward, across, axis) = if dx.abs() >= dz.abs() {
            (dx, dz, [if dx >= 0.0 { 1 } else { -1 }, 0])
        } else {
            (dz, dx, [0, if dz >= 0.0 { 1 } else { -1 }])
        };
        if !(3.55..=4.55).contains(&forward.abs()) || across.abs() > 0.65 {
            return None;
        }
        let tile = |n| VoxelTileCoord::new(bed.x + axis[0] * n, bed.z + axis[1] * n);
        let (aisle, landing) = (tile(1), tile(2));
        for target in [aisle, landing] {
            self.soil_position(target)?;
            if self.ecology.orchard_beds.binary_search_by_key(&target, |b| b.tile).is_ok() {
                return None;
            }
        }
        let (sx, sz) = (axis[0] as f32, axis[1] as f32);
        self.soil_position(bed)?;
        let root = self.court_foot(x, z, 0.43)?.ground;
        let middle = self.court_foot(x + sx, z + sz, ORCHARD_PASSAGE_RADIUS)?.ground;
        let end = self.court_foot(x + 2.0 * sx, z + 2.0 * sz, 0.56)?.ground;
        let t = self.terrain()?;
        let mut passage = t.limits();
        passage.body_radius = ORCHARD_PASSAGE_RADIUS;
        passage.max_wading_depth = 0.0;
        t.surface().resolve_move_with(root, middle, passage)?;
        t.surface().resolve_move_with(middle, end, passage)?;
        let rim = |p: Vec3f, side: f32| self.court_foot(p.x - sz * side, p.z + sx * side, 0.40);
        let rims = [rim(middle, -0.77)?, rim(middle, 0.77)?, rim(end, -0.77)?, rim(end, 0.77)?];
        if self.ecology.orchard_beds.iter().filter(|other| other.tile != bed).any(|other| {
            rims.iter().any(|r| {
                (r.ground.x - (other.tile.x as f32 + 0.5)).hypot(r.ground.z - (other.tile.z as f32 + 0.5)) < 0.82
            })
        }) {
            return None;
        }
        let flat = |p: Vec3f| Vec3f::new(p.x, 0.0, p.z);
        let crosses = |o: &WorldObject| {
            distance(flat(o.position), closest_point_on_segment(flat(o.position), flat(middle), flat(end)))
                < o.radius + ORCHARD_PASSAGE_RADIUS
        };
        let loose = |o: &&WorldObject| {
            o.id != chime && !o.consumed && o.carried_by.is_none() && self.player_held_object() != Some(o.id)
        };
        if self.objects.values().filter(loose).any(|o| {
            matches!(o.kind, WorldObjectKind::Obstacle | WorldObjectKind::Hazard | WorldObjectKind::ActivityToy)
                && (crosses(o)
                    || rims
                        .iter()
                        .any(|r| (o.position.x - r.ground.x).hypot(o.position.z - r.ground.z) < o.radius + 0.40))
        }) {
            return None;
        }
        let open = !self.objects.values().filter(loose).any(crosses);
        Some((dx.hypot(dz), OrchardCourt { chime, bed, aisle, landing, landing_ground: end, axis, rims, open }))
    }

    fn harvest_space(&self, tile: VoxelTileCoord, court: Option<OrchardCourt>) -> Option<Vec3f> {
        if let Some(receiving) = court.filter(|s| s.bed == tile && s.open) {
            return Some(receiving.landing_ground);
        }
        let island = self.island_dressing_state().is_some();
        ORCHARD_SIDE_OFFSETS
            .into_iter()
            .map(|(x, z)| VoxelTileCoord::new(tile.x + x, tile.z + z))
            .filter(|t| {
                court.is_none_or(|c| !c.reserves(*t))
                    && self.ecology.orchard_beds.binary_search_by_key(t, |b| b.tile).is_err()
            })
            .filter_map(|t| self.soil_position(t))
            .filter(|p| self.orchard_side_clear(*p))
            .find(|p| {
                !self.objects.values().any(|o| {
                    let depth = if self.terrain().is_some() { o.position.z - p.z } else { o.position.y - p.y };
                    !o.consumed
                        && (o.position.x - p.x).hypot(depth)
                            < (if island { harvest_radius(o) } else { o.radius }) + ORCHARD_SIDE_MARGIN
                })
            })
    }

    pub fn orchard_offering(&self, recipient: WorldEntityId) -> Option<WorldEntityId> {
        let person = self.entity(recipient)?;
        let record = self.organism_registry().get(person.organism_id?)?;
        if person.kind != WorldObjectKind::Agent
            || person.consumed
            || !record.lifecycle().is_alive()
            || record.world_entity_id() != recipient
        {
            return None;
        }
        self.ecology
            .orchard_beds
            .iter()
            .filter(|b| !b.offered)
            .filter_map(|b| {
                let id = b.last_fruit?;
                let fruit = self.entity(id)?;
                let depth = if self.terrain().is_some() {
                    fruit.position.z - person.position.z
                } else {
                    fruit.position.y - person.position.y
                };
                let d = (fruit.position.x - person.position.x).hypot(depth);
                (fruit.kind == WorldObjectKind::Food
                    && !fruit.consumed
                    && fruit.carried_by.is_none()
                    && self.player_held_object() != Some(id)
                    && d <= 14.)
                    .then_some((d, id))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.raw().cmp(&b.1.raw())))
            .map(|(_, id)| id)
    }

    pub fn orchard_fruit_landing(&self, recipient: WorldEntityId, tile: VoxelTileCoord) -> Option<Vec3f> {
        let position = self.soil_position(tile)?;
        let person = self.entity(recipient)?;
        let depth =
            if self.terrain().is_some() { position.z - person.position.z } else { position.y - person.position.y };
        ((position.x - person.position.x).hypot(depth) <= 3.6
            && self.food_offer_clears_fixtures(person.position, position))
        .then_some(position)
    }

    pub fn offer_orchard_fruit(
        &mut self,
        recipient: WorldEntityId,
        tile: VoxelTileCoord,
    ) -> alife_core::ContractResult<WorldEntityId> {
        let id = self.orchard_offering(recipient).ok_or(InvalidId)?;
        let position = self.orchard_fruit_landing(recipient, tile).ok_or(InvalidId)?;
        let bin = self.ecology.orchard_beds.iter().position(|b| b.last_fruit == Some(id)).ok_or(InvalidId)?;
        self.editor_move_object(id, position)?;
        self.ecology.orchard_beds[bin].offered = true;
        self.record_last_player_gift(id);
        Ok(id)
    }

    pub fn orchard_gesture(&self, tile: VoxelTileCoord) -> Option<OrchardGesture> {
        self.orchard_gesture_with_court(tile, self.orchard_court())
    }
    fn orchard_gesture_with_court(&self, tile: VoxelTileCoord, court: Option<OrchardCourt>) -> Option<OrchardGesture> {
        self.soil_position(tile)?;
        let beds = &self.ecology.orchard_beds;
        match beds.binary_search_by_key(&tile, |bed| bed.tile) {
            Ok(i) => {
                let g = beds[i].gesture(self.tick);
                Some(if g == OrchardGesture::Pick && self.harvest_space(tile, court).is_none() {
                    OrchardGesture::Watch
                } else {
                    g
                })
            }
            Err(_) if court.is_none_or(|c| !c.reserves(tile)) => {
                self.orchard_frame_fits(tile, None).then_some(OrchardGesture::Sow)
            }
            _ => None,
        }
    }

    pub(super) fn orchard_crop_clears_planter(&self, bed: OrchardBed, at: VoxelTileCoord) -> bool {
        let Some(id) = bed.last_fruit else { return !bed.offered };
        let Some(fruit) = self.entity(id) else {
            return self.island_dressing_state().is_some_and(|d| d.stores_food(id));
        };
        if fruit.kind != WorldObjectKind::Food {
            return false;
        }
        if fruit.consumed {
            return true;
        }
        let crop = Vec3f::new(fruit.position.x - (at.x as f32 + 0.5), 0.0, fruit.position.z - (at.z as f32 + 0.5));
        let near_side = std::iter::once((0, 0))
            .chain(ORCHARD_SIDE_OFFSETS)
            .any(|(x, z)| (crop.x - x as f32).hypot(crop.z - z as f32) < fruit.radius + ORCHARD_SIDE_MARGIN);
        let near_apron = ORCHARD_SIDE_OFFSETS[..4].iter().any(|&(x, z)| {
            let (start, end) = (Vec3f::new(x as f32, 0.0, z as f32), Vec3f::new((2 * x) as f32, 0.0, (2 * z) as f32));
            distance(crop, closest_point_on_segment(crop, start, end)) < fruit.radius + ORCHARD_PASSAGE_RADIUS
        });
        !near_side && !near_apron
    }

    pub fn movable_orchard_planter(&self, tile: VoxelTileCoord) -> Option<OrchardBed> {
        if !ORCHARD_COURT_REVIEW
            || self.terrain().is_none()
            || self.player_held_object().is_some()
            || !valid_coordinate(tile)
        {
            return None;
        }
        let beds = &self.ecology.orchard_beds;
        let bed = beds[beds.binary_search_by_key(&tile, |b| b.tile).ok()?];
        (bed.stage(self.tick) != crate::orchard::OrchardStage::Ripe && self.orchard_crop_clears_planter(bed, tile))
            .then_some(bed)
    }

    pub fn survey_orchard_planter(&self, source: OrchardBed, target: VoxelTileCoord) -> Option<Vec3f> {
        const ROOT_PAD: f32 = 0.53;
        if self.movable_orchard_planter(source.tile) != Some(source)
            || source.tile == target
            || !valid_coordinate(target)
            || ((target.x - source.tile.x) as f32).hypot((target.z - source.tile.z) as f32) > 6.0
            || !self.orchard_crop_clears_planter(source, target)
            || !self.orchard_frame_fits(target, Some(source.tile))
            || self.orchard_court().is_some_and(|c| c.reserves(target))
        {
            return None;
        }
        let p = self.soil_position(target)?;
        let (ground, _) = self.dry_level_foot(p.x, p.z, ROOT_PAD, 0.16)?;
        let plot_gap = self.ecology.orchard_beds.iter().all(|bed| {
            bed.tile == source.tile
                || (bed.tile.x as f32 + 0.5 - p.x).hypot(bed.tile.z as f32 + 0.5 - p.z) >= ROOT_PAD + 0.42
        });
        let body_gap = self.objects.values().all(|o| {
            o.consumed
                || o.carried_by.is_some()
                || (o.position.x - p.x).hypot(o.position.z - p.z) >= o.radius + ROOT_PAD
        });
        (plot_gap && body_gap).then_some(ground)
    }

    pub fn reseat_orchard_planter(
        &mut self,
        source: OrchardBed,
        target: VoxelTileCoord,
    ) -> alife_core::ContractResult<OrchardBed> {
        self.survey_orchard_planter(source, target).ok_or(InvalidId)?;
        let beds = &mut self.ecology.orchard_beds;
        let from = beds.binary_search_by_key(&source.tile, |b| b.tile).map_err(|_| InvalidId)?;
        let mut bed = beds.remove(from);
        bed.tile = target;
        let dest = beds.partition_point(|other| other.tile < target);
        beds.insert(dest, bed);
        Ok(bed)
    }

    pub fn tend_orchard(&mut self, tile: VoxelTileCoord) -> alife_core::ContractResult<OrchardReceipt> {
        let court = self.orchard_court();
        let action = self.orchard_gesture_with_court(tile, court).ok_or(InvalidId)?;
        let slot = self.ecology.orchard_beds.binary_search_by_key(&tile, |b| b.tile);
        let raining = self.island_climate().is_some_and(|c| c.weather == crate::IslandWeather::Rain);
        match (action, slot) {
            (OrchardGesture::Sow, Err(i)) => {
                let bed =
                    OrchardBed { tile, cycle_started: self.tick, watered: raining, last_fruit: None, offered: false };
                self.ecology.orchard_beds.insert(i, bed);
                Ok(OrchardReceipt::Sown)
            }
            (OrchardGesture::Water, Ok(i)) => {
                self.ecology.orchard_beds[i].watered = true;
                Ok(OrchardReceipt::Watered)
            }
            (OrchardGesture::Watch, Ok(_)) => Ok(OrchardReceipt::Watching),
            (OrchardGesture::Pick, Ok(i)) => {
                let position = self.harvest_space(tile, court).ok_or(InvalidId)?;
                let fruit = self.spawn_player_food(position, crate::FoodVariety::Fruit)?;
                self.ecology.orchard_beds[i] = OrchardBed {
                    tile,
                    cycle_started: self.tick,
                    watered: raining,
                    last_fruit: Some(fruit),
                    offered: false,
                };
                Ok(OrchardReceipt::Picked(fruit))
            }
            _ => Err(InvalidId),
        }
    }
}
