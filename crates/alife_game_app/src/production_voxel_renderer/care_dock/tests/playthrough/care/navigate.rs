//! Ordinary pointer gestures after Continue. Keep the game's arrival view
//! and pick an empty patch through the live Hand, not a staged camera.
use super::*;

// A projected point alone can be centred directly behind a timber post.
// Check the visible scene on the same frame that gets photographed.
pub(super) fn check_view(w: &mut World, subject: &'static str, target: Vec3, half_width: f32) {
    use bevy::ecs::system::RunSystemOnce;
    use bevy::picking::mesh_picking::ray_cast::{MeshRayCast, MeshRayCastSettings, RayCastVisibility};
    let (cam, tf) =
        w.query_filtered::<(&Camera, &GlobalTransform), With<Fvr03ProductionVoxelCamera>>().single(w).unwrap();
    let screen = cam.logical_viewport_size().unwrap();
    let at = cam.world_to_viewport(tf, target).unwrap();
    let metre = at.distance(cam.world_to_viewport(tf, target + Vec3::Y).unwrap());
    assert!(at.distance(screen * 0.5) < screen.y * 0.20, "{subject} at {at:?} in {screen:?}");
    assert!(metre > screen.y * 0.06, "{subject} too small at {metre:.1} px/m");
    let samples = [-half_width, 0., half_width].map(|side| {
        let p = target + tf.right() * side;
        let pixel = cam.world_to_viewport(tf, p).unwrap();
        let ray = cam.viewport_to_world(tf, pixel).unwrap();
        (ray, p.distance(ray.origin))
    });
    w.run_system_once(move |mut rays: MeshRayCast, obstacles: Query<(), With<PortraitObstacle>>| {
        assert!(!obstacles.is_empty(), "no scenery was ready for {subject}");
        let filter = |e| obstacles.contains(e);
        let settings = MeshRayCastSettings::default().with_visibility(RayCastVisibility::Visible).with_filter(&filter);
        for (ray, depth) in samples {
            let nearest = rays.cast_ray(ray, &settings).first().map(|(e, hit)| (*e, hit.distance));
            assert!(nearest.is_none_or(|(_, d)| d >= depth), "{subject} occluded at {nearest:?} before {depth}");
        }
    })
    .unwrap();
    eprintln!("{subject} at {at:?} in {screen:?}: {metre:.2} px per metre, three clear sightlines");
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    Ground,
    Pan,
    Wheel,
    Orbit,
    Release,
}

#[derive(Default)]
pub(super) struct Probe {
    ground: Vec3,
    zoom: f32,
    forward: Vec3,
}

fn camera(w: &mut World) -> (Vec3, f32) {
    let (pose, projection) =
        w.query_filtered::<(&Transform, &Projection), With<Fvr03ProductionVoxelCamera>>().single(w).unwrap();
    let zoom = match projection {
        Projection::Perspective(p) => p.fov,
        Projection::Orthographic(o) => o.scale,
        _ => panic!("expected the game's standard projection"),
    };
    (*pose.forward(), zoom)
}

impl Walk {
    pub(super) fn navigate(&mut self, step: Step, w: &mut World, c: &mut Controls, tick: u64) -> Stage {
        use Step::*;
        let wait = self.stage;
        assert!(paused(w) && tick == self.entered);
        assert!(scene(w).led_creature().is_none() && scene(w).player_held_object().is_none());
        let size = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size();
        let empty = w
            .resource::<Fvr03ProductionVoxelSelectionResource>()
            .hovered
            .is_some_and(|s| s.kind == StableVoxelRefKind::Tile && s.stable_id.is_none());
        let hand = w.resource::<god_hand::HandInteraction>();
        let next = match step {
            Ground => {
                if self.frames.is_multiple_of(3) {
                    let i = self.frames / 3;
                    assert!(i < 12, "no open ground to pan");
                    c.at = size * Vec2::new(0.28 + 0.09 * (i % 6) as f32, 0.71 - 0.34 * (i / 6) as f32);
                    return wait;
                }
                if !empty || self.frames % 3 != 2 {
                    return wait;
                }
                self.camera.ground = hand.ground.expect("pointed to bare ground");
                c.click(c.at);
                Pan
            }
            Pan => {
                if self.frames == 0 {
                    c.at += Vec2::new(120., -48.);
                    return wait;
                }
                c.button = None;
                if self.frames < 4 {
                    return wait;
                }
                let at = position(w, self.camera.ground);
                assert!(at.distance(c.at) < 5., "grab slipped: ground {at:?}, cursor {:?}", c.at);
                self.camera.zoom = camera(w).1;
                c.wheel = -2.;
                Wheel
            }
            Wheel => {
                if self.frames < 4 {
                    return wait;
                }
                let (forward, zoom) = camera(w);
                assert!(zoom > self.camera.zoom, "scroll missed the island");
                self.camera.forward = forward;
                if !empty {
                    // Move to the next visible patch of ground after zoom.
                    assert!(self.frames < 14, "no empty ground to begin a turn");
                    c.at.x += if c.at.x > size.x * 0.65 { -270. } else { 42. };
                    return wait;
                }
                c.button = Some(MouseButton::Right);
                Orbit
            }
            Orbit => {
                assert!(hand.leading.is_none() && !hand.right_claimed, "a turn became a lead");
                if self.frames == 0 {
                    c.at -= Vec2::new(170., 36.);
                    return wait;
                }
                c.button = None;
                Release
            }
            Release => {
                if self.frames < 3 {
                    return wait;
                }
                let (forward, zoom) = camera(w);
                let angle = forward.angle_between(self.camera.forward);
                assert!(angle > 0.1 && angle < 1.0, "expected a controlled turn: {angle}");
                eprintln!(
                    "mouse pan kept its anchor, wheel {:?} to {zoom}, orbit {angle:.3} rad, no creature grabbed",
                    self.camera.zoom
                );
                shot(w, "29-camera");
                return Stage::Done;
            }
        };
        Stage::Navigate(next)
    }
}
