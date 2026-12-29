//! Pick up the drifting boat in place after the last map visit, with time still paused.
use super::super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    id: WorldEntityId,
    origin: [u32; 3],
    phase: Phase,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Frame,
    Point,
    Press,
    Lift,
    Raised,
    Released,
}

pub(super) fn begin(w: &World) -> Stage {
    let id = scene(w).entity_id("v2-0033").expect("authored floating leaf boat");
    let origin = feet(w, id).to_array().map(f32::to_bits);
    Stage::LiveShaper(live_shaper::Step::Boat(Step { id, origin, phase: Phase::Frame }))
}

// Check the propagated model as well as the world body. The pick sphere alone
// would survive an invisible boat or a model left behind on the river.
fn model(w: &mut World, id: WorldEntityId) -> Vec3 {
    let (root, pose, _) = w
        .query_filtered::<(Entity, &GlobalTransform, &ChildOf), With<live_food_projection::CareArt>>()
        .iter(w)
        .find(|(_, _, parent)| {
            w.get::<live_food_projection::LiveCareObject>(parent.parent()).is_some_and(|o| o.0 == id)
        })
        .expect("leaf boat art");
    let at = pose.translation();
    assert!(at.distance(feet(w, id)) < 0.005, "boat model at {at:?}, token at {:?}", feet(w, id));
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        if w.get::<Mesh3d>(e).is_some() && w.get::<ViewVisibility>(e).is_some_and(|v| v.get()) {
            return at;
        }
        if let Some(children) = w.get::<Children>(e) {
            stack.extend(children.iter());
        }
    }
    panic!("no visible leaf boat mesh at {at:?}");
}

pub(super) fn advance(walk: &Walk, step: Step, w: &mut World, c: &mut Controls, tick: u64) -> Stage {
    use Phase::*;
    let id = step.id;
    let start = Vec3::from_array(step.origin.map(f32::from_bits));
    assert!(paused(w) && tick == walk.entered);
    let park = |w: &mut World| {
        w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size() * Vec2::new(0.69, 0.45)
    };
    let next = match step.phase {
        Frame => {
            let world = scene(w);
            assert_eq!(world.island_care(id).unwrap().kind, alife_world::island_dressing::IslandCareKind::LeafBoat);
            assert_eq!(world.entity(id).unwrap().kind, WorldObjectKind::Token);
            assert!(world.can_begin_player_hold(id));
            assert_eq!(world.island_water_at(start.x, start.z), Some(alife_world::IslandWater::Fresh));
            assert!(start.y > ground(w, start.x, start.z).y, "boat resting on the bed at {start:?}");
            let water = w.resource::<island::water_surface::BakedWater>().height(start.xz());
            // The baked river triangles and the simulation stage differ by up to 6 cm here.
            assert!(water > 1. && (start.y - water).abs() < 0.07, "boat at {start:?}, river at {water}");
            aim(w, start + Vec3::Y * 0.74, Vec3::new(1.5, 2.2, -4.35));
            c.at = park(w);
            Point
        }
        Point if walk.frames < 5 => return walk.stage,
        Point => {
            let at = model(w, id);
            shot(w, "54-leaf-boat");
            // Aim inside the leaf sail triangle, independently of the pick sphere.
            c.at = position(w, at + Vec3::new(-0.006, 0.185, -0.001));
            Press
        }
        Press if walk.frames < 2 => return walk.stage,
        Press => {
            assert!(!w.resource::<State>().captured);
            let hover = w.resource::<Fvr03ProductionVoxelSelectionResource>().hovered;
            assert_eq!(hover.and_then(|s| s.stable_id), Some(id), "boat hover {hover:?}");
            c.click(c.at);
            Lift
        }
        Lift if scene(w).player_held_object().is_none() => {
            assert!(walk.frames < 120, "left hold did not lift the boat");
            return walk.stage;
        }
        Lift => {
            assert_eq!(scene(w).player_held_object(), Some(id));
            Raised
        }
        Released if walk.frames < 4 => {
            // Move the Hand out of the picture only after the button-up sample.
            c.at = park(w);
            return walk.stage;
        }
        Raised if walk.frames < 3 => return walk.stage,
        Raised => {
            assert_eq!(scene(w).player_held_object(), Some(id));
            let hand = w.resource::<god_hand::HandInteraction>();
            assert_eq!(hand.held, Some(id));
            assert_eq!(hand.placement_valid, Some(true));
            let at = model(w, id);
            assert!(at.distance(start + Vec3::Y * 1.3) < 0.005, "lifted from {start:?} to {at:?}");
            shot(w, "55-leaf-boat-lifted");
            c.button = None;
            Released
        }
        Released => {
            assert_eq!(scene(w).player_held_object(), None);
            assert_eq!(w.resource::<god_hand::HandInteraction>().held, None);
            let at = model(w, id);
            assert!(at.distance(start) < 0.005, "set down at {at:?} instead of {start:?}");
            shot(w, "56-leaf-boat-set-down");
            return Stage::MenuForQuit;
        }
    };
    Stage::LiveShaper(live_shaper::Step::Boat(Step { phase: next, ..step }))
}
