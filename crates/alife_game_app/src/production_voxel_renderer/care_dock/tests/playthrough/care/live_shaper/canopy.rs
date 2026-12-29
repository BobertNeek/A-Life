//! Grow uses wall time even with the island clock stopped, just as in the oak walk.
use super::super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Open,
    Willow,
    Soil(i32, i32),
    Page(u64),
    Cypress(u64),
    Second(u64),
    Widen(u64),
    Hold(u64, usize),
    Release(u64),
    Closed(u64),
}

const GAP: f32 = 14.;

fn plot(w: &World) -> (i32, i32) {
    let world = scene(w);
    let village = world.village_snapshot();
    let objects = world.object_snapshot_map();
    let clear = |x: f32, z: f32| {
        world.terrain().unwrap().walkable(x, z)
            && world.island_water_at(x, z).is_none()
            && village.pieces.values().all(|p| p.distance(x, z) >= 1.5)
            && objects.values().all(|o| o.consumed || (o.position.x - x).hypot(o.position.z - z) > o.radius + 1.5)
    };
    (199..=203)
        .flat_map(|z| (92..=97).map(move |x| (x, z)))
        .find(|&(x, z)| clear(x as f32, z as f32) && clear(x as f32 - GAP, z as f32))
        .expect("two dry planting sites beyond the brick path")
}

pub(super) fn advance(walk: &Walk, step: Step, w: &mut World, c: &mut Controls, tick: u64) -> Stage {
    use Step::*;
    assert!(paused(w) && tick == walk.entered);
    assert_eq!(w.resource::<shaper::Tray>().active(), !matches!(step, Closed(_)));
    let v = scene(w).village_snapshot();
    let wait = walk.stage;
    // Release planting strokes over the tray to avoid painting a second spot.
    if !matches!(step, Hold(..)) && c.button.take().is_some() {
        match step {
            Page(_) => c.at = button(w, "River willow"),
            Widen(_) => c.at = button(w, "Coastal cypress"),
            _ => {}
        }
        return wait;
    }
    let next = match step {
        Open | Closed(_) if walk.frames == 0 => return wait, // F9 redraws in PostUpdate.
        Open => {
            c.click(button(w, "Grow"));
            Willow
        }
        Willow => {
            let (x, z) = plot(w);
            let left = ground(w, x as f32, z as f32);
            let right = ground(w, x as f32 - GAP, z as f32);
            aim(w, (left + right) * 0.5 + Vec3::Y * 2.8, Vec3::new(0., 16., -29.));
            c.click(button(w, "River willow"));
            Soil(x, z)
        }
        Soil(x, z) => {
            c.click(position(w, ground(w, x as f32, z as f32)));
            Page(v.latest() + 1)
        }
        Page(id) => {
            assert_eq!(v.latest(), id);
            assert_eq!(v.pieces[&id].kind, "river_willow");
            let last = button(w, "River willow");
            // The unlabeled next arrow is 74 layout units beyond the last
            // card. Measure the 104-unit pitch in the current window.
            c.click(last + (last - button(w, "Highland pine")) * (74. / 104.));
            Cypress(id)
        }
        Cypress(id) => {
            c.click(button(w, "Coastal cypress"));
            Second(id)
        }
        Second(id) => {
            let p = &v.pieces[&id];
            c.click(position(w, ground(w, p.x - GAP, p.z)));
            Widen(id)
        }
        Widen(id) => {
            assert_eq!(v.latest(), id + 1);
            assert_eq!(v.pieces[&(id + 1)].kind, "coastal_cypress");
            // Paths left a 1.4 m radius. Widen to 15.4 m (30.8 m width) after both seeds.
            if !revisit::visible(w, |s| s == "30.8 m") {
                if !walk.frames.is_multiple_of(2) {
                    c.tap(KeyCode::BracketRight);
                }
                return wait;
            }
            let p = &v.pieces[&id];
            c.click(position(w, ground(w, p.x, p.z)));
            Hold(id, 0)
        }
        Hold(id, taken) => {
            assert_eq!(c.button, Some(MouseButton::Left));
            assert_eq!(v.latest(), id + 1, "tending planted another tree");
            let (a, b) = (v.progress(id), v.progress(id + 1));
            if a.min(b) >= 1. {
                assert!(taken > 0, "missed the developing crowns");
                c.button = None;
                c.at = button(w, "Coastal cypress");
                Release(id)
            } else {
                // Skip crossed thresholds after slow frames. Never label a mature pair as opening.
                let shots = [(0.60, "47a-canopy"), (0.75, "47b-canopy"), (0.85, "47c-canopy"), (0.93, "47d-canopy")];
                let count = shots.partition_point(|&(target, _)| target <= a.min(b));
                if count <= taken || a.max(b) >= 1. {
                    return wait;
                }
                for kind in ["river_willow", "coastal_cypress"] {
                    let name = format!("Canopy_{kind}_L0");
                    assert!(
                        w.query::<(&bevy::gltf::GltfMeshName, &Mesh3d, &InheritedVisibility)>()
                            .iter(w)
                            .any(|(n, m, vis)| n.0.as_str() == name && vis.get() && m.0.path().is_none()),
                        "missing growing {kind} crown"
                    );
                }
                let name = shots[count - 1].1;
                eprintln!("{name}: willow {id} {:.2}%, cypress {} {:.2}%", a * 100., id + 1, b * 100.);
                shot(w, name);
                Hold(id, count)
            }
        }
        Release(id) => {
            c.tap(KeyCode::F9);
            Closed(id)
        }
        Closed(id) => {
            assert_eq!(v.latest(), id + 1);
            assert_eq!((v.progress(id), v.progress(id + 1)), (1., 1.));
            shot(w, "47e-canopy-mature");
            authority(w);
            return super::chime::begin(walk, w);
        }
    };
    Stage::LiveShaper(live_shaper::Step::Canopy(next))
}
