//! Flat physics fixtures and passive observations from research overlay 0cd14f12.
use alife_core::{OrganismId, Vec3f, WorldEntityId};
use alife_world::{HeadlessWorld, WorldEditorSpawnSpec, WorldObjectKind as Kind};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeSet;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FlatFixture {
    objects: Vec<Object>,
    opening_contacts: Vec<String>,
    /// Optional ordinary editor placement of the last allocated prop (displacement stays visible to motion sensors).
    #[serde(default)]
    last_placement_from_mm: Option<[i16; 2]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Object {
    slot: String,
    kind: Material,
    forward_mm: i16,
    left_mm: i16,
    radius_mm: u16,
    temperature_milli: i16,
    pain_milli: u16,
    nutrition_milli: u16,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Material {
    Hazard,
    Obstacle,
    Food,
}

impl Material {
    fn native(self) -> Kind {
        match self {
            Self::Hazard => Kind::Hazard,
            Self::Obstacle => Kind::Obstacle,
            Self::Food => Kind::Food,
        }
    }
}

fn check(ok: bool, msg: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(msg.into())
    }
}

fn slug(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_'))
}

fn validate_case(case: &FlatFixture) -> Result<()> {
    check((1..=4).contains(&case.objects.len()), "flat physical fixtures require one to four objects")?;
    let prior_ok = case
        .last_placement_from_mm
        .is_none_or(|[f, l]| i32::from(f).pow(2).saturating_add(i32::from(l).pow(2)) <= 3000 * 3000);
    check(prior_ok, "prior placement must be within the bounded physical room")?;
    let (mut slots, mut implied) = (BTreeSet::new(), BTreeSet::new());
    for (i, item) in case.objects.iter().enumerate() {
        let (f, l, r) = (i64::from(item.forward_mm), i64::from(item.left_mm), i64::from(item.radius_mm));
        let d = f * f + l * l;
        let stats_ok = match item.kind {
            Material::Hazard => item.pain_milli <= 250 && item.nutrition_milli == 0,
            Material::Obstacle => item.pain_milli == 0 && item.nutrition_milli == 0,
            Material::Food => item.pain_milli == 0 && (50..=1000).contains(&item.nutrition_milli),
        };
        let ok = slug(&item.slot)
            && slots.insert(item.slot.as_str())
            && (100..=750).contains(&r)
            && (100..=2600).contains(&f)
            && l.abs() <= 1600
            && d <= 3000 * 3000
            && (-900..=900).contains(&item.temperature_milli)
            && stats_ok;
        check(ok, "invalid bounded physical research object")?;
        if d <= (r - 2).pow(2) {
            check(d >= (r - 25).pow(2), "opening contact exceeds shallow placement bound")?;
            implied.insert(item.slot.as_str());
        } else {
            check(d > (r + 2).pow(2), "opening fixture is numerically ambiguous at its surface")?;
        }
        for p in &case.objects[..i] {
            let (dx, dz) = (f - i64::from(p.forward_mm), l - i64::from(p.left_mm));
            check(
                dx * dx + dz * dz > (r + i64::from(p.radius_mm) + 20).pow(2),
                "research fixture physical bodies overlap",
            )?;
        }
    }
    let contacts: BTreeSet<_> = case.opening_contacts.iter().map(String::as_str).collect();
    check(
        contacts.len() == case.opening_contacts.len() && contacts == implied,
        "research opening contact does not match physical layout",
    )
}

/// Local allocator names are bookkeeping only, never catalog or behavior data.
pub(super) fn neutral_label(ordinal: usize, mut occupied: impl FnMut(&str) -> bool) -> Option<String> {
    (0..=16).map(|n| format!("research sample {ordinal}-{n}")).find(|l| !occupied(l))
}

#[derive(Clone)]
pub(super) struct Opened {
    slots: Vec<(String, WorldEntityId)>,
    pub(super) setup: Value,
}

fn meters(v: impl Into<i32>) -> f32 {
    v.into() as f32 / 1000.0
}

fn dist(a: Vec3f, b: Vec3f) -> f32 {
    (a.x - b.x).hypot(a.z - b.z).hypot(a.y - b.y)
}

pub(super) fn configure(world: &mut HeadlessWorld, owner: OrganismId, fixture: &FlatFixture) -> Result<Opened> {
    validate_case(fixture)?;
    let tick = world.tick();
    let old = world.object_snapshots();
    let body =
        old.iter().find(|o| o.organism_id == Some(owner)).ok_or("research fixture needs the actual saved body")?;
    let clean = world.terrain().is_none()
        && world.player_held_object().is_none()
        && world.audible_utterances().is_empty()
        && world.sensory_report(owner, tick)?.contact_entities.is_empty();
    check(clean, "research fixture requires a clear, flat, unheld, quiet opening; no source normalization")?;
    let mut staged = world.clone();
    let (sin, cos) = body.body_yaw.sin_cos();
    let at = |f: i16, l: i16| {
        let (fm, lm) = (meters(f), meters(l));
        Vec3f::new(body.position.x + fm * cos - lm * sin, body.position.y, body.position.z + fm * sin + lm * cos)
    };
    let (mut slots, mut placed) = (Vec::new(), Vec::new());
    for (ord, obj) in fixture.objects.iter().enumerate() {
        let (pos, r) = (at(obj.forward_mm, obj.left_mm), meters(obj.radius_mm));
        check(
            !old.iter().any(|o| o.id != body.id && !o.consumed && dist(pos, o.position) <= o.radius + r + 0.02),
            "research layout collides with pre-existing saved-world geometry",
        )?;
        let label = neutral_label(ord, |c| staged.entity_id(c).is_some()).ok_or("label namespace exhausted")?;
        let prior = fixture.last_placement_from_mm.filter(|_| ord + 1 == fixture.objects.len()).map(|[f, l]| at(f, l));
        check(
            !prior.is_some_and(|p| {
                staged.object_snapshots().iter().any(|o| !o.consumed && dist(p, o.position) <= o.radius + r + 0.02)
            }),
            "prior placement intersects a retained or newly allocated object",
        )?;
        let id = staged.editor_spawn_object(WorldEditorSpawnSpec {
            label,
            kind: obj.kind.native(),
            organism_id: None,
            position: prior.unwrap_or(pos),
            nutrition: meters(obj.nutrition_milli),
            hazard_pain: meters(obj.pain_milli),
            radius: r,
            token_id: None,
        })?;
        if prior.is_some() {
            staged.editor_move_object(id, pos)?;
        }
        let mut phys = staged.entity(id).ok_or("missing real placed object")?.grounded_physical;
        phys.surface_temperature = meters(obj.temperature_milli);
        staged.set_grounded_physical_properties(id, phys)?;
        let a = staged.entity(id).ok_or("missing native fixture physical readback")?;
        let readback_ok = a.kind == obj.kind.native()
            && a.position == pos
            && a.radius == r
            && a.nutrition == meters(obj.nutrition_milli)
            && a.hazard_pain == meters(obj.pain_milli)
            && a.grounded_physical == phys
            && a.carried_by.is_none()
            && !a.consumed
            && a.teacher_channel.is_none()
            && a.token_id.is_none();
        check(readback_ok, "native object differs from admitted physical setup")?;
        placed.push(json!({"slot":obj.slot,"id":id,"kind":a.kind,"position":a.position,"radius":a.radius,
            "nutrition":a.nutrition,"surface_temperature":phys.surface_temperature,"hazard_pain":a.hazard_pain,
            "opening_radial_clearance_m":dist(body.position, pos)-r,"prior_placement":prior,"opening_velocity":phys.velocity}));
        slots.push((obj.slot.clone(), id));
    }
    let opening = staged.sensory_report(owner, tick)?;
    let contact: BTreeSet<_> = opening.contact_entities.iter().map(|id| id.raw()).collect();
    let expected: BTreeSet<_> =
        slots.iter().filter_map(|(s, id)| fixture.opening_contacts.contains(s).then_some(id.raw())).collect();
    let vis_ok =
        slots.iter().all(|(_, id)| contact.contains(&id.raw()) || opening.visible_entities.iter().any(|v| v.id == *id));
    let ok = contact == expected
        && vis_ok
        && opening.core_snapshot.language_context.heard_tokens.iter().all(Option::is_none)
        && staged.tick() == tick
        && staged.organism_registry().get(owner) == world.organism_registry().get(owner)
        && old.iter().all(|o| staged.entity(o.id) == Some(o));
    check(ok, "opening actual contact/visibility differs, or an original saved object, body, or time changed")?;
    let setup = json!({"kind":"bounded_body_relative_physical_fixture_v1","tick":tick,
        "body_position":body.position,"body_yaw":body.body_yaw,"objects":placed,"contacts":contact,
        "opening_body_observation":observe(&staged, owner, false, &slots)?});
    *world = staged;
    Ok(Opened { slots, setup })
}

pub(crate) fn observe(
    world: &HeadlessWorld,
    owner: OrganismId,
    decision: bool,
    slots: &[(String, WorldEntityId)],
) -> Result<Value> {
    let tick = world.tick();
    let rec = world.organism_registry().get(owner);
    let alive = rec.is_some_and(|r| r.lifecycle().is_alive());
    let body = rec.and_then(|r| world.entity(r.world_entity_id()));
    let bio = rec.map(|r| r.biochemistry());
    let contacts = if alive { Some(world.sensory_report(owner, tick)?.contact_entities) } else { None };
    let obs: Vec<_> = slots.iter().map(|(slot, id)| {
        let obj = world.entity(*id);
        json!({"slot":slot,"id":id,"present":obj.is_some(),"can_acquire_with_grab":world.can_acquire_with_grab(owner,*id),
            "consumed":obj.map(|o|o.consumed),"carrier":obj.and_then(|o|o.carried_by),"position":obj.map(|o|o.position),
            "radial_clearance_m":body.zip(obj).map(|(b,o)|dist(b.position,o.position)-o.radius)})
    }).collect();
    Ok(
        json!({"tick":tick,"alive":alive,"pose":body.map(|o|(o.position,o.body_yaw)),"head_yaw_relative_to_body":body.map(|o|o.head_yaw),
        "health":bio.map(|b|b.body.health),"injury":bio.map(|b|b.body.injury),"pain":bio.map(|b|b.homeostasis.drives.pain),
        "energy":bio.map(|b|b.body.energy),"hunger":bio.map(|b|b.homeostasis.drives.hunger),
        "fatigue":bio.map(|b|b.homeostasis.drives.fatigue),"sleeping":bio.map(|b|b.body.sleeping),
        "temperature_stress":bio.map(|b|b.homeostasis.drives.temperature_stress),
        "curiosity":bio.map(|b|b.homeostasis.drives.curiosity),"loneliness":bio.map(|b|b.homeostasis.drives.loneliness),
        "boredom":bio.map(|b|b.homeostasis.drives.extension[0]),
        "actual_contacts":contacts,"decision_paid_or_observed_in_rows":decision,"objects":obs}),
    )
}

impl Opened {
    pub(super) fn observe(&self, world: &HeadlessWorld, owner: OrganismId, decision: bool) -> Result<Value> {
        observe(world, owner, decision, &self.slots)
    }
}
