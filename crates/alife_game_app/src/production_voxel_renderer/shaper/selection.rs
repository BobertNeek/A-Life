//! Resolve the displayed scene once, before grid snapping or a worker handoff.
use super::*;
use bevy::shape::Ray3d;
use hearthling::ferracotta::kiln;

pub(super) struct Pick {
    village: Arc<Village>,
    id: Option<u64>,
}

impl Pick {
    pub(super) fn resolve(self, current: &Village) -> Option<u64> {
        // Progress may advance between press and edit. A moved, removed or
        // replaced piece must never redirect a destructive press.
        let id = self.id?;
        (current.pieces.get(&id)? == self.village.pieces.get(&id)?).then_some(id)
    }
}

pub(super) fn footprint(v: &Village, at: Vec3) -> Option<u64> {
    v.pieces
        .iter()
        .filter(|(_, p)| !p.plant())
        .filter_map(|(&id, p)| {
            let gap = p.distance(at.x, at.z);
            (gap < 0.45).then(|| (id, gap > 0., (p.x - at.x).hypot(p.z - at.z)))
        })
        .min_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.total_cmp(&b.2)))
        .map(|hit| hit.0)
}

fn front(v: &Village, terrain: &alife_world::TerrainSurface, ray: Ray3d, ground: Option<Vec3>) -> Option<(u64, Vec3)> {
    let station = v
        .pieces
        .iter()
        .filter(|(_, p)| kiln::station(p))
        .filter_map(|(&id, p)| {
            let bed = terrain.bed_height(p.x, p.z)?;
            kiln::station_hit(p, bed, ray, v.progress(id)).map(|entry| (id, entry))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1));
    if let Some((id, entry)) = station {
        if entry <= 0. {
            return None;
        }
        if ground.is_none_or(|at| ray.origin.distance(at) > entry) {
            return Some((id, ray.get_point(entry)));
        }
    }
    let at = ground?;
    let id = footprint(v, at)?;
    let p = &v.pieces[&id];
    // A hidden station cannot be recovered via its footprint or the
    // forgiving rim around a neighbour. A real foreground footprint wins.
    if kiln::station(p) || (station.is_some() && p.distance(at.x, at.z) > 0.) {
        return None;
    }
    Some((id, at))
}

pub(super) fn sample(
    village: Arc<Village>,
    terrain: &alife_world::TerrainSurface,
    ray: Ray3d,
    ground: Option<Vec3>,
    frame: Option<&LiveBrainPresentationFrameResource>,
    surface: &creature_grounding::RenderedTerrainSurface,
    world: Option<&HeadlessWorld>,
) -> (Pick, Option<Vec3>) {
    let hit = front(&village, terrain, ray, ground);
    let id = hit.and_then(|(id, at)| {
        // A lantern, nest or Kiln has its own token. Ignore that token
        // before taking the minimum so it cannot mask another blocker.
        let p = &village.pieces[&id];
        let row = id
            .checked_sub(1)
            .and_then(|i| alife_world::island_dressing::island_dressing().get(i as usize))
            .filter(|row| row.kind == p.kind);
        let other = |o: &&alife_world::WorldObject| {
            o.kind != WorldObjectKind::Token
                || !row.map_or_else(
                    || o.label.strip_prefix("village-").and_then(|s| s.parse::<u64>().ok()) == Some(id),
                    |row| o.label == row.id,
                )
        };
        let body = if let Some(frame) = frame {
            let chime = match world {
                Some(w) => god_hand::chime_body_pick_id(w),
                None => frame
                    .current
                    .objects()
                    .find(|o| o.kind == WorldObjectKind::ActivityToy && o.label == "player-activity-toy")
                    .map(|o| o.id),
            };
            pick_object_bodies(frame.current.objects().filter(other), true, surface, &ray, at, chime)
        } else {
            let world = world?;
            pick_object_bodies(
                world.object_snapshot_map().values().filter(other),
                true,
                surface,
                &ray,
                at,
                god_hand::chime_body_pick_id(world),
            )
        };
        let depth = f64::from(ray.origin.distance(at));
        body.is_none_or(|(entry, ..)| entry >= depth).then_some(id)
    });
    (Pick { village, id }, hit.map(|(_, point)| point).or(ground))
}
