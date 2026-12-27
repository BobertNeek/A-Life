//! Precommit one listener and both sites from the unadvanced restore.
use super::{check, Result, Runtime, SPEAKER};
use alife_core::{OrganismId, SensorCapability, SleepPhase, Vec3f, WorldEntityId};
use alife_world::{HeadlessWorld, DEFAULT_SPEECH_HEARING_RADIUS as RADIUS};
use serde::Serialize;

pub(super) fn distance(a: Vec3f, b: Vec3f) -> f32 {
    ((a.x - b.x).powi(2) + (a.y - b.y).powi(2) + (a.z - b.z).powi(2)).sqrt()
}

#[derive(Debug, PartialEq, Serialize)]
pub(super) struct Plan {
    speaker: OrganismId,
    anchor: Vec3f,
    pub listener: OrganismId,
    pub entity: WorldEntityId,
    origin: Vec3f,
    origin_velocity: Vec3f,
    pub near: Vec3f,
    pub far: Vec3f,
}

impl Plan {
    pub fn select(world: &HeadlessWorld) -> Result<Self> {
        world.validate_organism_bindings()?;
        let terrain = world.terrain().ok_or("peer trial needs ordinary terrain")?;
        let registry = world.organism_registry();
        let speaker = registry.get(SPEAKER).ok_or("missing prespecified speaker")?;
        check(speaker.lifecycle().is_alive(), "prespecified speaker already retired")?;
        let anchor = world.entity(speaker.world_entity_id()).ok_or("missing speaker body")?.position;
        // Registry iteration is unordered. Break equal distances by life ID.
        let (listener, body) = registry
            .iter()
            .filter_map(|r| {
                let id = r.organism_id();
                let body = world.entity(r.world_entity_id())?;
                (id != SPEAKER
                    && r.lifecycle().is_alive()
                    && r.sleep_phase() == SleepPhase::Awake
                    && !r.biochemistry().body.sleeping
                    && r.pregnancy().is_none()
                    && r.embodiment().sensor_gain(SensorCapability::Hearing) > 0.
                    && distance(body.position, anchor) > RADIUS
                    && world.can_begin_player_hold(body.id)
                    && terrain.walkable(body.position.x, body.position.z)
                    && !world.object_snapshot_map().values().any(|o| !o.consumed && o.carried_by == Some(id)))
                .then_some((id, body))
            })
            .min_by(|(a, x), (b, y)| {
                distance(x.position, anchor).total_cmp(&distance(y.position, anchor)).then(a.raw().cmp(&b.raw()))
            })
            .ok_or("no awake unencumbered listener outside hearing")?;
        let radius = terrain.limits().body_radius.max(body.radius);
        let clear = |p: Vec3f| {
            terrain.walkable(p.x, p.z)
                && world.island_water_at(p.x, p.z).is_none()
                && world.object_snapshot_map().values().all(|o| {
                    o.consumed || o.id == body.id || (p.x - o.position.x).hypot(p.z - o.position.z) > radius + o.radius
                })
        };
        // First clear ray from +X, independent of either animal's gaze. The
        // hand carries through air. Both landings must share a walkable route.
        for i in 0..32 {
            let (z, x) = (i as f32 * std::f32::consts::TAU / 32.).sin_cos();
            let ray = |r| Vec3f::new(anchor.x + x * r, anchor.y, anchor.z + z * r);
            let Some(near) = world.grounded_unladen_endpoint(anchor, ray(0.5 * RADIUS)) else { continue };
            let Some(far) = world.grounded_unladen_endpoint(near, ray(1.5 * RADIUS)) else { continue };
            if distance(anchor, near) < RADIUS && distance(anchor, far) > RADIUS && clear(near) && clear(far) {
                return Ok(Self {
                    speaker: SPEAKER,
                    anchor,
                    listener,
                    entity: body.id,
                    origin: body.position,
                    origin_velocity: body.grounded_physical.velocity,
                    near,
                    far,
                });
            }
        }
        Err("no safe matched landing sites".into())
    }

    pub fn place(&self, runtime: &mut Runtime, destination: Vec3f) -> Result<()> {
        let before = runtime.world().clone();
        runtime.begin_player_hold(self.entity)?;
        runtime.move_player_hold(destination)?;
        check(runtime.release_player_hold()? == Some(self.entity), "wrong hand release")?;
        self.verify(&before, runtime.world(), destination)
    }

    pub fn verify(&self, before: &HeadlessWorld, after: &HeadlessWorld, destination: Vec3f) -> Result<()> {
        after.validate_organism_bindings()?;
        check(
            after.tick() == before.tick()
                && after.player_held_object().is_none()
                && after.led_creature().is_none()
                && after.object_count() == before.object_count()
                && after.next_organism_id() == before.next_organism_id()
                && after.habitat_authority() == before.habitat_authority()
                && after.organism_registry().len() == before.organism_registry().len()
                && after.audible_utterances() == before.audible_utterances(),
            "placement changed the world boundary",
        )?;
        // This is a comparison against a detached copy, never an editor write.
        let mut expected = before.entity(self.entity).ok_or("missing listener")?.clone();
        expected.position = destination;
        expected.grounded_physical.velocity = Vec3f::ZERO;
        for o in before.object_snapshot_map().values() {
            check(
                after.entity(o.id) == Some(if o.id == self.entity { &expected } else { o }),
                "unexpected object change",
            )?;
        }
        for r in before.organism_registry().iter() {
            let id = r.organism_id();
            check(
                after.organism_registry().get(id) == Some(r)
                    && after.tracked_objects().save_state(id)? == before.tracked_objects().save_state(id)?,
                "placement changed a resident or its observation history",
            )?;
        }
        Ok(())
    }
}
