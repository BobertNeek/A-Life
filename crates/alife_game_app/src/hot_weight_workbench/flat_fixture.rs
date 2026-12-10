//! Flat physics fixtures and passive observations from research overlay 0cd14f12.
use alife_core::{OrganismId, Vec3f, WorldEntityId};
use alife_world::{HeadlessWorld, WorldEditorSpawnSpec, WorldObjectKind as Kind};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FlatFixture {
    objects: Vec<Object>,
    opening_contacts: Vec<String>,
    /// Optional ordinary editor placement of the last allocated prop. Its
    /// displacement remains visible to the normal motion sensors.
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

fn slug(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_'))
}

fn validate_case(case: &FlatFixture) -> Result<()> {
    if !(1..=4).contains(&case.objects.len()) {
        return Err("flat physical fixtures require one to four objects".into());
    }
    if case
        .last_placement_from_mm
        .is_some_and(|[f, l]| i32::from(f).pow(2).saturating_add(i32::from(l).pow(2)) > 3000 * 3000)
    {
        return Err("prior placement must be within the bounded physical room".into());
    }
    let mut slots = BTreeSet::new();
    let mut implied_contacts = BTreeSet::new();
    for (i, item) in case.objects.iter().enumerate() {
        let f = i64::from(item.forward_mm);
        let l = i64::from(item.left_mm);
        let r = i64::from(item.radius_mm);
        let d = f * f + l * l;
        if !slug(&item.slot)
            || !slots.insert(item.slot.as_str())
            || !(100..=750).contains(&r)
            || !(100..=2600).contains(&f)
            || l.abs() > 1600
            || d > 3000 * 3000
            || !(-900..=900).contains(&item.temperature_milli)
            || match item.kind {
                Material::Hazard => item.pain_milli > 250 || item.nutrition_milli != 0,
                Material::Obstacle => item.pain_milli != 0 || item.nutrition_milli != 0,
                Material::Food => {
                    item.pain_milli != 0 || !(50..=1000).contains(&item.nutrition_milli)
                }
            }
        {
            return Err("invalid bounded physical research object".into());
        }
        if d <= (r - 2).pow(2) {
            if d < (r - 25).pow(2) {
                return Err("opening contact exceeds shallow placement bound".into());
            }
            implied_contacts.insert(item.slot.as_str());
        } else if d <= (r + 2).pow(2) {
            return Err("opening fixture is numerically ambiguous at its surface".into());
        }
        for prior in &case.objects[..i] {
            let dx = f - i64::from(prior.forward_mm);
            let dz = l - i64::from(prior.left_mm);
            if dx * dx + dz * dz <= (r + i64::from(prior.radius_mm) + 20).pow(2) {
                return Err("research fixture physical bodies overlap".into());
            }
        }
    }
    let contacts = case
        .opening_contacts
        .iter()
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    if contacts.len() != case.opening_contacts.len() || contacts != implied_contacts {
        return Err("research opening contact does not match physical layout".into());
    }
    Ok(())
}

/// Local allocator names are bookkeeping only, never catalog or behavior data.
pub(super) fn neutral_label(
    ordinal: usize,
    mut occupied: impl FnMut(&str) -> bool,
) -> Option<String> {
    (0..=16)
        .map(|attempt| format!("research sample {ordinal}-{attempt}"))
        .find(|label| !occupied(label))
}

#[derive(Clone)]
pub(super) struct Opened {
    slots: Vec<(String, WorldEntityId)>,
    pub(super) setup: serde_json::Value,
}

fn meters(v: impl Into<i32>) -> f32 {
    v.into() as f32 / 1000.0
}

fn dist(a: Vec3f, b: Vec3f) -> f32 {
    (a.x - b.x).hypot(a.z - b.z).hypot(a.y - b.y)
}

pub(super) fn configure(
    world: &mut HeadlessWorld,
    owner: OrganismId,
    fixture: &FlatFixture,
) -> Result<Opened> {
    validate_case(fixture)?;
    let tick = world.tick();
    let old = world.object_snapshots();
    let body = old
        .iter()
        .find(|o| o.organism_id == Some(owner))
        .ok_or("research fixture needs the actual saved body")?;
    if world.terrain().is_some()
        || world.player_held_object().is_some()
        || !world.audible_utterances().is_empty()
        || !world
            .sensory_report(owner, tick)?
            .contact_entities
            .is_empty()
    {
        return Err("research fixture requires a clear, flat, unheld, quiet opening; no source normalization".into());
    }
    let mut staged = world.clone();
    let (sin, cos) = body.body_yaw.sin_cos();
    let mut slots = Vec::new();
    let mut placed = Vec::new();
    for (ordinal, obj) in fixture.objects.iter().enumerate() {
        let (f, l, r) = (
            meters(obj.forward_mm),
            meters(obj.left_mm),
            meters(obj.radius_mm),
        );
        let pos = Vec3f::new(
            body.position.x + f * cos - l * sin,
            body.position.y,
            body.position.z + f * sin + l * cos,
        );
        if old
            .iter()
            .any(|o| o.id != body.id && !o.consumed && dist(pos, o.position) <= o.radius + r + 0.02)
        {
            return Err("research layout collides with pre-existing saved-world geometry".into());
        }
        let label = neutral_label(ordinal, |candidate| staged.entity_id(candidate).is_some())
            .ok_or("research fixture local allocator label namespace exhausted")?;
        let prior = fixture
            .last_placement_from_mm
            .filter(|_| ordinal + 1 == fixture.objects.len())
            .map(|[f, l]| {
                Vec3f::new(
                    body.position.x + meters(f) * cos - meters(l) * sin,
                    body.position.y,
                    body.position.z + meters(f) * sin + meters(l) * cos,
                )
            });
        if prior.is_some_and(|p| {
            staged
                .object_snapshots()
                .iter()
                .any(|o| !o.consumed && dist(p, o.position) <= o.radius + r + 0.02)
        }) {
            return Err("prior placement intersects a retained or newly allocated object".into());
        }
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
        let mut physical = staged
            .entity(id)
            .ok_or("missing real placed object")?
            .grounded_physical;
        physical.surface_temperature = meters(obj.temperature_milli);
        staged.set_grounded_physical_properties(id, physical)?;
        let actual = staged
            .entity(id)
            .ok_or("missing native fixture physical readback")?;
        if actual.kind != obj.kind.native()
            || actual.position != pos
            || actual.radius != r
            || actual.nutrition != meters(obj.nutrition_milli)
            || actual.hazard_pain != meters(obj.pain_milli)
            || actual.grounded_physical != physical
            || actual.carried_by.is_some()
            || actual.consumed
            || actual.teacher_channel.is_some()
            || actual.token_id.is_some()
        {
            return Err("native object differs from admitted physical setup".into());
        }
        placed.push(serde_json::json!({"slot":obj.slot,"id": id,"kind":actual.kind,"position":actual.position,
            "radius":actual.radius,"nutrition":actual.nutrition,"surface_temperature":physical.surface_temperature,
            "hazard_pain":actual.hazard_pain,"opening_radial_clearance_m":dist(body.position, pos)-r,
            "prior_placement":prior,"opening_velocity":physical.velocity}));
        slots.push((obj.slot.clone(), id));
    }
    let opening = staged.sensory_report(owner, tick)?;
    let contact = opening
        .contact_entities
        .iter()
        .map(|id| id.raw())
        .collect::<BTreeSet<_>>();
    let expected = slots
        .iter()
        .filter_map(|(slot, id)| fixture.opening_contacts.contains(slot).then_some(id.raw()))
        .collect::<BTreeSet<_>>();
    if contact != expected
        || slots.iter().any(|(_, id)| {
            !contact.contains(&id.raw()) && !opening.visible_entities.iter().any(|v| v.id == *id)
        })
        || opening
            .core_snapshot
            .language_context
            .heard_tokens
            .iter()
            .any(Option::is_some)
        || staged.tick() != tick
        || staged.organism_registry().get(owner) != world.organism_registry().get(owner)
        || old.iter().any(|o| staged.entity(o.id) != Some(o))
    {
        return Err("opening actual contact/visibility differs, or an original saved object, body, or time changed".into());
    }
    let setup = serde_json::json!({"kind":"bounded_body_relative_physical_fixture_v1", "tick":tick,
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
) -> Result<serde_json::Value> {
    let tick = world.tick();
    let rec = world.organism_registry().get(owner);
    let alive = rec.is_some_and(|r| r.lifecycle().is_alive());
    let body = rec.and_then(|r| world.entity(r.world_entity_id()));
    let bio = rec.map(|r| r.biochemistry());
    let contacts = if alive {
        Some(world.sensory_report(owner, tick)?.contact_entities)
    } else {
        None
    };
    let obs = slots
        .iter()
        .map(|(slot, id)| (slot, id, world.entity(*id)))
        .map(|(slot, id, obj)| {
            serde_json::json!({
                "slot":slot,"id":id,"present":obj.is_some(),"can_acquire_with_grab":world.can_acquire_with_grab(owner,*id),"consumed":obj.map(|o|o.consumed),
                "carrier":obj.and_then(|o|o.carried_by),"position":obj.map(|o|o.position),
                "radial_clearance_m":body.zip(obj).map(|(b,o)|dist(b.position,o.position)-o.radius)
            })
        })
        .collect::<Vec<_>>();
    Ok(
        serde_json::json!({"tick":tick,"alive":alive,"pose":body.map(|o|(o.position,o.body_yaw)),
        "head_yaw_relative_to_body":body.map(|o|o.head_yaw),
        "health":bio.map(|b|b.body.health),"injury":bio.map(|b|b.body.injury),"pain":bio.map(|b|b.homeostasis.drives.pain),
            "energy":bio.map(|b|b.body.energy),"hunger":bio.map(|b|b.homeostasis.drives.hunger),
            "fatigue":bio.map(|b|b.homeostasis.drives.fatigue),"sleeping":bio.map(|b|b.body.sleeping),
            "temperature_stress":bio.map(|b|b.homeostasis.drives.temperature_stress),
            "curiosity":bio.map(|b|b.homeostasis.drives.curiosity),
            "loneliness":bio.map(|b|b.homeostasis.drives.loneliness),
            "boredom":bio.map(|b|b.homeostasis.drives.extension[0]),
        "actual_contacts":contacts,"decision_paid_or_observed_in_rows":decision,"objects":obs}),
    )
}

impl Opened {
    pub(super) fn observe(
        &self,
        world: &HeadlessWorld,
        owner: OrganismId,
        decision: bool,
    ) -> Result<serde_json::Value> {
        observe(world, owner, decision, &self.slots)
    }
}
