//! The stimulus is a real player food. Only its color, neutral surface and
//! hidden contents are authored. The world owns its geometry and calibration.
use alife_core::{ActionCandidate, EmbodimentState, SensorCapability, Vec3f, WorldEntityId};
use alife_world::{FoodConsequence, FoodVariety, GroundedPhysicalProperties, HeadlessWorld, WorldObjectKind};
use serde::Serialize;

use super::{Runtime, LEARNER};

#[derive(Clone, Copy)]
pub(super) struct ProbeLayout {
    pub(super) variety: FoodVariety,
    pub(super) red_positive: bool,
    pub(super) bearing: f32,
    pub(super) distance: f32,
    shade: f32,
    positive_first: bool,
}

impl ProbeLayout {
    pub(super) fn new(i: usize) -> Self {
        let (bearing, distance, shade) = if i % 4 < 2 { (0.64, 0.57, 0.08) } else { (0.78, 0.68, 0.14) };
        Self {
            variety: if i < 4 { FoodVariety::Sunberry } else { FoodVariety::SunFig },
            red_positive: [true, false, false, true][i % 4],
            bearing,
            distance,
            shade,
            // i and i ^ 1 must present the same IDs at the same physical
            // positions. Cross the first side with both variety and bearing.
            positive_first: (i / 2 + i / 4).is_multiple_of(2),
        }
    }

    // Output order is always [red, blue], independent of physical spawn order.
    pub(super) fn place(self, world: &mut HeadlessWorld) -> [WorldEntityId; 2] {
        let mut ids = [WorldEntityId(0); 2];
        for positive in [self.positive_first, !self.positive_first] {
            let red = positive == self.red_positive;
            let angle = if positive { self.bearing } else { -self.bearing };
            let pos = super::position(world, angle, self.distance);
            ids[usize::from(!red)] = offer(world, pos, self.variety, red, self.shade);
        }
        ids
    }
}

pub(super) fn offer(
    world: &mut HeadlessWorld,
    pos: Vec3f,
    variety: FoodVariety,
    red: bool,
    shade: f32,
) -> WorldEntityId {
    let id = world.spawn_player_food(pos, variety).unwrap();
    // Keep the recipe's material, shape and chemistry. The two surface
    // descriptors below normally come from the spawn sequence, not the
    // geometry. Serve stationary, room-temperature fruit on a common surface.
    let mut physical = world.entity(id).unwrap().grounded_physical;
    physical.velocity = Vec3f::ZERO;
    physical.surface_temperature = 0.0;
    physical.terrain = [0.5; 2];
    physical.color = if red { [0.92 - shade, 0.15 + shade, 0.12] } else { [0.12, 0.15 + shade, 0.92 - shade] };
    world.set_grounded_physical_properties(id, physical).unwrap();
    id
}

#[derive(Clone, Copy, Serialize)]
pub(super) struct OfferedPhysical {
    pub(super) id: WorldEntityId,
    spawn_sequence: u64,
    variety: FoodVariety,
    position: Vec3f,
    radius: f32,
    optical_opacity: f32,
    #[serde(flatten)]
    physical: GroundedPhysicalProperties,
    pub(super) nutrition: f32,
    pub(super) hazard_pain: f32,
}

impl OfferedPhysical {
    pub(super) fn read(world: &HeadlessWorld, id: WorldEntityId, variety: FoodVariety) -> Self {
        let item = world.entity(id).unwrap();
        assert_eq!(item.kind, WorldObjectKind::Food);
        assert_eq!(item.radius, 0.5);
        assert_eq!(item.optical_opacity, 1.0);
        if let Some(food) = world.island_food(id) {
            assert_eq!(food.visible_variety(), variety);
            assert_eq!(food.bites_left, 1);
        }
        Self {
            id: item.id,
            spawn_sequence: item.tracking_provenance.spawn_sequence,
            variety,
            position: item.position,
            radius: item.radius,
            optical_opacity: item.optical_opacity,
            physical: item.grounded_physical,
            nutrition: item.nutrition,
            hazard_pain: item.hazard_pain,
        }
    }

    // Audit the actual EAT candidate, allowing natural variation in bearing,
    // distance, relative movement, touch and proprioception. The world masks
    // taste and temperature outside contact and applies the learner's gain.
    pub(super) fn verify_features(&self, candidate: &ActionCandidate, body: &EmbodimentState) {
        let f = candidate.features.0;
        let p = self.physical;
        assert_eq!(f[6..9], p.color);
        assert_eq!(f[9..12], p.material);
        assert_eq!(f[12..15], p.shape);
        let contact = f32::from(f[18] > 0.0);
        let gain = body.sensor_gain(SensorCapability::Chemical);
        assert_eq!(f[15..18], p.chemical.map(|v| (v * contact * gain).clamp(-1.0, 1.0)));
        assert_eq!(f[21], p.surface_temperature * contact);
        assert_eq!(f[22..24], p.terrain);
    }
}

pub(super) fn set_contents<const N: usize>(
    rt: &mut Runtime,
    variety: FoodVariety,
    changes: [FoodConsequence; N],
) -> [OfferedPhysical; N] {
    // Perception commits tracking and delivery state, so run both observations
    // on disposable copies. Include training portions in the same blind check.
    let perception = |rt: &Runtime| {
        rt.world
            .clone()
            .perception_frame_draft(
                LEARNER,
                rt.world.tick(),
                rt.sensor_profile,
                rt.residents[&LEARNER.raw()].homeostasis,
            )
            .unwrap()
            .base_digest()
    };
    let cues = perception(rt);
    rt.world.editor_set_food_consequences(&changes).unwrap();
    assert_eq!(cues, perception(rt), "food contents leaked into pre-bite perception");
    changes.map(|change| {
        let readback = OfferedPhysical::read(&rt.world, change.object, variety);
        assert_eq!(readback.nutrition, change.nutrition);
        assert_eq!(readback.hazard_pain, change.ingestion_pain);
        readback
    })
}
