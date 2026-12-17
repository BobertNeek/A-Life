//! Measure the actual posed surface once on Open or Frame. Static Bevy
//! culling bounds include every possible limb swing and are too large here.
use super::*;
use bevy::mesh::{skinning::SkinnedMesh, VertexAttributeValues};

struct Frame {
    lo: Vec3,
    hi: Vec3,
    // Largest camera distances required by the left, right, bottom and top
    // frustum planes, with the target initially at the origin.
    edges: Vec4,
    factor: Vec2,
}

impl Frame {
    fn new(window: Vec2, hidden: bool) -> Self {
        let margin = if hidden { window * 0.07 } else { Vec2::new(205., 102.) * ui::scale(window) };
        let room = (window * 0.5 - margin).max(window * 0.13);
        let focal = window.y * 0.5 / std::f32::consts::FRAC_PI_8.tan();
        Self { lo: Vec3::INFINITY, hi: Vec3::NEG_INFINITY, edges: Vec4::NEG_INFINITY, factor: focal / room }
    }

    fn slopes(&self, p: Vec3) -> Vec4 {
        let v = p.truncate() * self.factor;
        Vec4::new(-v.x, v.x, -v.y, v.y) + Vec4::splat(p.z)
    }

    fn include(&mut self, p: Vec3) {
        self.lo = self.lo.min(p);
        self.hi = self.hi.max(p);
        self.edges = self.edges.max(self.slopes(p));
    }

    fn finish(&self, basis: Quat) -> Option<StudioOrbitCamera> {
        let center = (self.lo + self.hi) * 0.5;
        let distance = (self.edges - self.slopes(center)).max_element();
        (center.is_finite() && distance.is_finite()).then_some(StudioOrbitCamera {
            target: basis * center,
            distance: (distance * 1.04 + 0.12).clamp(1.1, MAX_DISTANCE),
            ..default()
        })
    }
}

pub(super) const MAX_DISTANCE: f32 = 32.;

type CreatureSurface = Or<(With<CreatureBodyMesh>, With<CreatureAttachmentMesh>)>;
type Surface<'a> = (&'a Mesh3d, &'a ChildOf, &'a GlobalTransform, Option<&'a SkinnedMesh>);

pub(super) fn frame_subject(
    mut state: ResMut<StudioState>,
    mut orbit: ResMut<StudioOrbitCamera>,
    window: Query<&Window>,
    subject: Query<(&crate::CreatureVisualRig, &CreatureBlueprintComponent), With<StudioCreatureRoot>>,
    meshes: Res<Assets<Mesh>>,
    pieces: Query<Surface, CreatureSurface>,
    transforms: Query<&GlobalTransform>,
) {
    if !state.tools.frame {
        return;
    }
    let (Ok(window), Ok((rig, bp))) = (window.single(), subject.single()) else { return };
    // A file drop can leave the previous rig on screen until the new
    // procedural mesh is ready. Keep the request pending during that bake.
    if bp.dirty || window.size().min_element() <= 0. {
        return;
    }
    let view = *orbit;
    let basis = Transform::from_translation(orbit_camera_position(&view)).looking_at(view.target, Vec3::Y).rotation;
    let inv = basis.inverse();
    let mut frame = Frame::new(window.size(), state.tools.hidden);
    for (handle, parent, global, skin) in &pieces {
        if parent.parent() != rig.root {
            continue;
        }
        let Some(mesh) = meshes.get(handle) else { continue };
        let Some(VertexAttributeValues::Float32x3(positions)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else {
            continue;
        };
        if let (
            Some(skin),
            Some(VertexAttributeValues::Uint16x4(indices)),
            Some(VertexAttributeValues::Float32x4(weights)),
        ) = (skin, mesh.attribute(Mesh::ATTRIBUTE_JOINT_INDEX), mesh.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT))
        {
            // Ferracotta palettes already map mesh points directly to world space.
            // The bind matrices are identity for every generated bone.
            let palette: Vec<_> = skin.joints.iter().map(|j| transforms.get(*j).map(GlobalTransform::affine)).collect();
            for ((p, ids), ws) in positions.iter().zip(indices).zip(weights) {
                let mut world = Vec3::ZERO;
                for (&i, &w) in ids.iter().zip(ws) {
                    if w > 0. {
                        let Some(Ok(bone)) = palette.get(i as usize) else { return };
                        world += bone.transform_point3(Vec3::from_array(*p)) * w;
                    }
                }
                frame.include(inv * world);
            }
        } else {
            let matrix = global.affine();
            for p in positions {
                frame.include(inv * matrix.transform_point3(Vec3::from_array(*p)));
            }
        }
    }
    if let Some(camera) = frame.finish(basis) {
        *orbit = StudioOrbitCamera { yaw: view.yaw, pitch: view.pitch, ..camera };
        state.tools.frame = false;
    }
}

#[test]
fn wide_and_near_features_stay_in_the_clear_viewport() {
    let points = [Vec3::new(-3., 0.8, 1.), Vec3::new(2., 0.8, -0.8), Vec3::new(0., 2.6, 0.7), Vec3::ZERO];
    for size in [Vec2::new(1280., 760.), Vec2::new(540., 810.), Vec2::new(960., 540.)] {
        let mut f = Frame::new(size, false);
        for p in points {
            f.include(p);
        }
        let c = f.finish(Quat::IDENTITY).unwrap();
        for p in points {
            let relative = p - c.target;
            let screen = relative.truncate().abs() * f.factor / (c.distance - relative.z);
            assert!(screen.max_element() < 1.);
        }
        assert_eq!(c.target.x, -0.5);
    }
}
