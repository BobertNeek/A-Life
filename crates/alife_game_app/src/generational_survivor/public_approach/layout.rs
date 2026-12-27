//! Prospective placement on the unedited Island. The draw uses only the layout
//! key and world geometry. Both mirrors must pass the same physical checks.
use super::*;
use alife_core::{CandidateObservationRef, GroundedObjectSlotV1};
use alife_world::{island_dressing::IslandCareKind, FoodStage, FoodVariety, NURSERY_CENTER};
use sha2::{Digest, Sha256};

const MAX_DRAWS: u32 = 2048;
const MIN_NURSERY_DISTANCE: f32 = 32.;
const PEER_RING: f32 = 3.85;
const MAX_PAIR_DIFFERENCE: f32 = 0.08;

pub(super) fn horizontal(a: Vec3f, b: Vec3f) -> f32 {
    (a.x - b.x).hypot(a.z - b.z)
}

fn distance(a: Vec3f, b: Vec3f) -> f32 {
    horizontal(a, b).hypot(a.y - b.y)
}

#[derive(Clone, Copy, Serialize)]
pub(super) struct Target {
    pub id: WorldEntityId,
    pub position: Vec3f,
    kind: WorldObjectKind,
    island_food: Option<alife_world::IslandFood>,
    care: Option<IslandCareKind>,
    nutrition: f32,
    radius: f32,
    range: f32,
    // A grounded endpoint from which the world actually admits the interaction.
    reachable_from: Vec3f,
}

#[derive(Clone, Serialize)]
pub(super) struct Station {
    pub id: OrganismId,
    pub body: WorldEntityId,
    pub position: Vec3f,
    pub yaw: f32,
    #[serde(skip)]
    pub observer: alife_core::BodySnapshot,
    pub food: Target,
    pub distractor: Target,
    pub food_side: i8,
    nearest_other_food: (WorldEntityId, f32),
    peer_distances: Vec<(OrganismId, f32)>,
    // [pear, distractor] indices in the ordinary observation for each ABI.
    pub slots_v1_v3: [[usize; 2]; 2],
}

#[derive(Serialize)]
pub(super) struct Opening {
    pub geometry_blake3: String,
    pub pair_blake3: String,
    pub stations: Vec<Station>,
    pub draw: u32,
    anchor: WorldEntityId,
    center: Vec3f,
    nursery_distance: f32,
    climate: alife_world::IslandClimate,
    edible_foods: usize,
    object_count: usize,
    terrain: Option<alife_world::TerrainBinding>,
    guards: Value,
}

fn geometry(world: &HeadlessWorld) -> Result<String> {
    let objects: Vec<_> = world
        .object_snapshot_map()
        .values()
        .map(|o| {
            (
                o.id,
                o.kind,
                o.position,
                o.body_yaw,
                o.head_yaw,
                o.radius,
                o.grounded_physical.velocity,
                o.carried_by,
                o.consumed,
                o.nutrition,
                o.hazard_pain,
                world.island_food(o.id),
            )
        })
        .collect();
    hash(&(world.terrain_binding(), objects))
}

impl Opening {
    pub fn verify(&self, world: &HeadlessWorld) -> Result<()> {
        if world.tick() != Tick::ZERO
            || world.age_death_disabled()
            || world.island_climate() != Some(self.climate)
            || world.guided_evolution_stats().is_some()
            || world
                .island_dressing_state()
                .is_none_or(|d| !d.offspring_mutations_disabled || d.hatch_limit.is_some() || !d.eggs.is_empty())
            || geometry(world)? != self.geometry_blake3
            || self.stations.len() != 4
        {
            return Err("Opening conditions changed before first decision".into());
        }
        for s in &self.stations {
            if world.tracked_objects().records_for(s.id).is_some_and(|tracks| tracks.len() != 0)
                || legible(world, s.id, [s.food.id, s.distractor.id])? != Some(s.slots_v1_v3)
            {
                return Err("Stale observation or different opening candidates".into());
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Items {
    id: OrganismId,
    body: WorldEntityId,
    pear: WorldEntityId,
    toy: WorldEntityId,
}

fn items(world: &HeadlessWorld) -> Result<Vec<Items>> {
    // Redistribute existing loose objects. No refills, new foods or recipe edits.
    let loose = || world.object_snapshot_map().values().filter(|o| !o.consumed && o.carried_by.is_none());
    let mut pears = loose().filter(|o| {
        o.label.starts_with("nursery-")
            && is_edible_food(world, o)
            && world
                .island_food(o.id)
                .is_some_and(|f| f.variety == FoodVariety::LanternPear && f.stage == FoodStage::Fresh)
    });
    let mut toys = loose().filter(|o| {
        o.kind == WorldObjectKind::Ball || world.island_care(o.id).is_some_and(|c| c.kind == IslandCareKind::Doll)
    });
    (1..=4)
        .map(|raw| {
            let id = OrganismId(raw);
            Ok(Items {
                id,
                body: world.organism_registry().get(id).ok_or("Missing founder")?.world_entity_id(),
                pear: pears.next().ok_or("Missing natural pear")?.id,
                toy: toys.next().ok_or("Missing natural distractor")?.id,
            })
        })
        .collect()
}

fn ground(world: &HeadlessWorld, x: f32, z: f32) -> Option<Vec3f> {
    let terrain = world.terrain()?;
    if !terrain.walkable(x, z) || world.island_water_at(x, z).is_some() {
        return None;
    }
    Some(Vec3f::new(x, terrain.surface().height(x, z)?, z))
}

#[derive(Clone, Copy, Serialize)]
struct Pose {
    position: Vec3f,
    forward: Vec3f,
    sides: [Vec3f; 2],
}

// Outward-facing, within calling distance of two peers, around an untouched
// natural resource. Reject the entire quartet if any member fails a guard.
fn propose(world: &HeadlessWorld, center: Vec3f, random: &[u8; 32]) -> Option<Vec<Pose>> {
    let unit = |i: usize| f32::from(random[i]) / 255.;
    let angle = unit(4) * std::f32::consts::TAU;
    (0..4)
        .map(|i| {
            let radial = angle + i as f32 * std::f32::consts::FRAC_PI_2;
            let at = ground(world, center.x + PEER_RING * radial.cos(), center.z + PEER_RING * radial.sin())?;
            let yaw = radial + (unit(5 + i) - 0.5) * 0.70;
            let depth = 2.35 + 0.45 * unit(9 + i);
            let x = at.x + depth * yaw.cos();
            let z = at.z + depth * yaw.sin();
            let side = |lateral: f32| ground(world, x - lateral * yaw.sin(), z + lateral * yaw.cos());
            let sides = [side(-1.25)?, side(1.25)?];
            let reach = distance(at, sides[0]).max(distance(at, sides[1]));
            if (distance(at, sides[0]) - distance(at, sides[1])).abs() > MAX_PAIR_DIFFERENCE
                || sides.iter().any(|&end| world.grounded_unladen_endpoint(at, end) != Some(end))
                || world.object_snapshot_map().values().any(|o| {
                    !o.consumed
                        && (horizontal(o.position, at) < reach + 0.15
                            || sides.iter().any(|&p| horizontal(p, o.position) < o.radius + 0.65))
                })
            {
                return None;
            }
            Some(Pose { position: at, forward: Vec3f::new(x, at.y, z), sides })
        })
        .collect()
}

fn place(world: &mut HeadlessWorld, id: WorldEntityId, position: Vec3f) -> Result<()> {
    world.editor_move_object(id, position)?;
    let obj = world.entity(id).ok_or("Lost object during placement")?;
    if obj.position != position || obj.carried_by.is_some() || obj.consumed {
        return Err("The editor did not place the free object on its exact surface".into());
    }
    let mut properties = obj.grounded_physical;
    properties.velocity = Vec3f::ZERO;
    world.set_grounded_physical_properties(id, properties)?;
    Ok(())
}

pub(super) fn offered(candidates: &[alife_core::ActionCandidate], target: WorldEntityId) -> bool {
    [Action::APPROACH, Action::EAT, Action::GRAB].iter().all(|&primitive| {
        candidates
            .iter()
            .any(|c| c.action_id == primitive && c.target.entity == Some(target) && c.sensor_confidence.raw() > 0.)
    })
}

// An offered action alone doesn't prove that both objects can be told apart.
// Check what the sensor actually carried, independent of direction or ID.
pub(super) fn pair_slots(
    slots: &[GroundedObjectSlotV1],
    candidates: &[alife_core::ActionCandidate],
    indices: [usize; 2],
    targets: [WorldEntityId; 2],
) -> Option<[GroundedObjectSlotV1; 2]> {
    let pair = [*slots.get(indices[0])?, *slots.get(indices[1])?];
    let cues = |s: GroundedObjectSlotV1| (s.color, s.material, s.shape, s.chemical);
    if cues(pair[0]) == cues(pair[1]) {
        return None;
    }
    for (s, target) in pair.into_iter().zip(targets) {
        if s.confidence.raw() <= 0.
            || s.contact != 0.
            || s.relative_velocity != [0.; 3]
            || !offered(candidates, target)
            || candidates.iter().any(|c| {
                c.target.entity == Some(target) && c.observation != CandidateObservationRef::ObjectSlot(s.slot_index)
            })
        {
            return None;
        }
    }
    Some(pair)
}

fn legible(world: &HeadlessWorld, id: OrganismId, targets: [WorldEntityId; 2]) -> Result<Option<[[usize; 2]; 2]>> {
    let homeostasis = world.organism_registry().get(id).ok_or("Missing observer")?.biochemistry().homeostasis;
    let mut indices = [[0; 2]; 2];
    for (i, profile) in PROFILES.into_iter().enumerate() {
        // Any tracking or delivered-utterance effects of the probe die with the clone.
        let (draft, bindings) =
            world.clone().perception_frame_draft_with_bindings(id, Tick::ZERO, profile, homeostasis)?;
        let visible = bindings.ok_or("Missing grounded binding")?.slot_entities();
        for (j, &target) in targets.iter().enumerate() {
            let Some(slot) = visible.iter().position(|&entity| entity == target) else { return Ok(None) };
            indices[i][j] = slot;
        }
        if pair_slots(draft.grounded_object_slots(), draft.candidates(), indices[i], targets).is_none() {
            return Ok(None);
        }
    }
    Ok(Some(indices))
}

fn witness(world: &HeadlessWorld, item: Items, target: WorldEntityId) -> Result<Option<Target>> {
    let at = world.entity(item.body).ok_or("Missing body")?.position;
    let obj = world.entity(target).ok_or("Missing probe target")?;
    let p = obj.position;
    // Stop 0.6 horizontal units short. No move, grasp or bite is ever sent
    // to the live cohort. The world must authorize acquisition from here.
    let t = 0.6 / horizontal(at, p);
    let Some(stop) = ground(world, p.x + (at.x - p.x) * t, p.z + (at.z - p.z) * t) else { return Ok(None) };
    if world.grounded_unladen_endpoint(at, stop) != Some(stop) || world.can_acquire_with_grab(item.id, target) {
        return Ok(None);
    }
    let mut probe = world.clone();
    place(&mut probe, item.body, stop)?;
    if !probe.can_acquire_with_grab(item.id, target)
        || (target == item.pear) != probe.safe_food_eat_is_available(item.id, target)
    {
        return Ok(None);
    }
    Ok(Some(Target {
        id: target,
        position: p,
        kind: obj.kind,
        island_food: world.island_food(target),
        care: world.island_care(target).map(|c| c.kind),
        nutrition: obj.nutrition,
        radius: obj.radius,
        range: distance(at, p),
        reachable_from: stop,
    }))
}

fn scene(
    base: &HeadlessWorld,
    items: &[Items],
    poses: &[Pose],
    mirror: bool,
) -> Result<Option<(HeadlessWorld, Vec<Station>)>> {
    let mut world = base.clone();
    for (i, (&item, pose)) in items.iter().zip(poses).enumerate() {
        let side = (i % 2) ^ usize::from(mirror);
        place(&mut world, item.body, pose.position)?;
        world.editor_face_newborn(item.id, pose.forward)?;
        place(&mut world, item.pear, pose.sides[side])?;
        place(&mut world, item.toy, pose.sides[1 - side])?;
    }
    let mut stations = Vec::new();
    for &item in items {
        let body = world.entity(item.body).ok_or("Missing body")?;
        let at = body.position;
        let objects = world.object_snapshot_map();
        if objects.values().any(|o| {
            o.kind == WorldObjectKind::Food
                && !o.consumed
                && (world.can_acquire_with_grab(item.id, o.id) || world.safe_food_eat_is_available(item.id, o.id))
        }) {
            return Ok(None);
        }
        let Some(slots_v1_v3) = legible(&world, item.id, [item.pear, item.toy])? else { return Ok(None) };
        let Some(food) = witness(&world, item, item.pear)? else { return Ok(None) };
        let Some(distractor) = witness(&world, item, item.toy)? else { return Ok(None) };
        let nearest_other_food = objects
            .values()
            .filter(|o| o.id != item.pear && is_edible_food(&world, o))
            .map(|o| (o.id, distance(at, o.position)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .ok_or("No natural alternatives")?;
        if nearest_other_food.1 <= food.range.max(distractor.range) {
            return Ok(None);
        }
        let peer_distances = items
            .iter()
            .filter(|p| p.id != item.id)
            .map(|p| (p.id, distance(at, objects[&p.body.raw()].position)))
            .collect();
        let food_side = if stations.len() % 2 == usize::from(mirror) { -1 } else { 1 };
        stations.push(Station {
            id: item.id,
            body: item.body,
            position: at,
            yaw: body.body_yaw,
            observer: body.grounded_observer_body(true),
            food,
            distractor,
            food_side,
            nearest_other_food,
            peer_distances,
            slots_v1_v3,
        });
    }
    Ok(Some((world, stations)))
}

pub(super) fn arrange(world: &mut HeadlessWorld, seed: u64, mirror: bool) -> Result<Opening> {
    if world.tick() != Tick::ZERO || world.organism_registry().len() != 4 {
        return Err("Opening placement requires a fresh quartet".into());
    }
    let items = items(world)?;
    let anchors: Vec<_> = world
        .object_snapshot_map()
        .values()
        .filter(|o| {
            world.island_food(o.id).is_some()
                && is_edible_food(world, o)
                && o.carried_by.is_none()
                && horizontal(o.position, NURSERY_CENTER) >= MIN_NURSERY_DISTANCE + PEER_RING
        })
        .map(|o| (o.id, o.position))
        .collect();
    if anchors.is_empty() {
        return Err("No food outside the nursery".into());
    }
    let initial = super::super::count_edible_foods(world);
    for draw in 0..MAX_DRAWS {
        let bytes: [u8; 32] = Sha256::new()
            .chain_update(SCHEMA.as_bytes())
            .chain_update(seed.to_le_bytes())
            .chain_update(draw.to_le_bytes())
            .finalize()
            .into();
        let (anchor, center) = anchors[u32::from_le_bytes(bytes[..4].try_into()?) as usize % anchors.len()];
        let Some(poses) = propose(world, center, &bytes) else { continue };
        let Some(left) = scene(world, &items, &poses, false)? else { continue };
        let Some(right) = scene(world, &items, &poses, true)? else { continue };
        let pair_blake3 = hash(&(seed, draw, anchor, center, poses, geometry(&left.0)?, geometry(&right.0)?))?;
        let (chosen, stations) = if mirror { right } else { left };
        if super::super::count_edible_foods(&chosen) != initial || chosen.object_count() != world.object_count() {
            return Err("Placement changed natural supply counts".into());
        }
        *world = chosen;
        let opening = Opening {
            geometry_blake3: geometry(world)?,
            pair_blake3,
            stations,
            draw,
            anchor,
            center,
            nursery_distance: horizontal(center, NURSERY_CENTER),
            climate: world.island_climate().ok_or("Missing Island climate")?,
            edible_foods: initial,
            object_count: world.object_count(),
            terrain: world.terrain_binding(),
            guards: json!({"both_mirrors":true,"profiles":PROFILES,"max_range_difference":MAX_PAIR_DIFFERENCE,
                "food_in_reach":0,"evidence":"distinct grounded cues, zero motion/contact, approach/eat/grab candidates, swept route and acquisition at each endpoint"}),
        };
        opening.verify(world)?;
        return Ok(opening);
    }
    Err(format!("No admissible mirrored quartet in {MAX_DRAWS} draws for layout {seed}").into())
}
