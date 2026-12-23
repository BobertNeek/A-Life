//! Measure the posed surface on Open, Frame or a completed edit. Static Bevy
//! culling bounds include every possible limb swing and are too large here.
use super::*;
use bevy::mesh::{skinning::SkinnedMesh, VertexAttributeValues};

// Keep the optical center and the fitting planes in sync with the two trays.
// A restricted game palette uses the original narrow tray.
pub(super) fn trays(state: &StudioState) -> (f32, f32) {
    if state.active_tab == StudioTab::Sculpt && state.tools.rig.open {
        return (290., 290.);
    }
    if state.active_tab == StudioTab::Paint && state.tools.shelf.game.as_ref().is_none_or(|m| m.rules.palette.is_none())
    {
        (308., 323.)
    } else {
        (292., 166.)
    }
}

struct Frame {
    lo: Vec3,
    hi: Vec3,
    // Largest camera distances required by the left, right, bottom and top
    // frustum planes, with the target initially at the origin.
    edges: Vec4,
    factor: Vec2,
}

impl Frame {
    fn new(window: Vec2, hidden: bool, (left, right): (f32, f32)) -> Self {
        let margin =
            if hidden { window * 0.07 } else { Vec2::new((left + right) * 0.5 + 10., 102.) * ui::scale(window) };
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

    fn fits(&self, camera: &StudioOrbitCamera, basis: Quat) -> bool {
        let target = basis.inverse() * camera.target;
        (self.edges - self.slopes(target)).max_element() <= camera.distance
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

#[derive(Default)]
struct Fit {
    pending: bool,
    viewport: Vec2,
    paint: bool,
}

#[derive(SystemParam)]
pub(super) struct Framing<'w, 's> {
    fit: Local<'s, Fit>,
    orbit: ResMut<'w, StudioOrbitCamera>,
    window: Query<'w, 's, &'static Window>,
}

pub(super) fn frame_subject(
    Framing { mut fit, mut orbit, window }: Framing,
    mut state: ResMut<StudioState>,
    subject: Query<(&crate::CreatureVisualRig, Ref<CreatureBlueprintComponent>), With<StudioCreatureRoot>>,
    meshes: Res<Assets<Mesh>>,
    pieces: Query<Surface, CreatureSurface>,
    transforms: Query<&GlobalTransform>,
) {
    let (Ok(window), Ok((rig, bp))) = (window.single(), subject.single()) else { return };
    let resized = fit.viewport != window.size();
    fit.viewport = window.size();
    let painting = state.active_tab == StudioTab::Paint || state.tools.rig.open;
    let switched = painting != fit.paint;
    fit.paint = painting;
    // Give a newly lengthened limb room without shifting the picking ray
    // under a held handle. A deliberate pan or zoom lasts until Frame/Open.
    if !state.tools.frame {
        if state.tools.manual_view || state.active_tab == StudioTab::TestDrive || state.tools.hidden {
            // Recheck the fit when the editor trays return.
            fit.pending = !state.tools.manual_view;
            return;
        }
        // A brush stroke rebuilds the mesh repeatedly. Keep the view fixed while painting.
        fit.pending |= switched || resized || (!painting && bp.is_changed());
        if !fit.pending
            || state.tools.placement.is_some()
            || state.dragging_limb_joint.is_some()
            || state.dragging_node.is_some()
            || state.dragging_attachment.is_some()
            || state.scale_drag.is_some()
            || state.tools.drag.is_some()
        {
            return;
        }
    }
    // A file drop can leave the previous rig on screen until the new
    // procedural mesh is ready. Keep the request pending during that bake.
    if bp.dirty || !usable(window.size()) {
        return;
    }
    let view = *orbit;
    let basis = Transform::from_translation(orbit_camera_position(&view)).looking_at(view.target, Vec3::Y).rotation;
    let inv = basis.inverse();
    let mut frame = Frame::new(window.size(), state.tools.hidden, trays(&state));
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
    fit.pending = false;
    if !state.tools.frame && frame.fits(&view, basis) {
        return;
    }
    if let Some(camera) = frame.finish(basis) {
        state.tools.manual_view = false;
        *orbit = StudioOrbitCamera { yaw: view.yaw, pitch: view.pitch, ..camera };
    }
    // An empty surface can't be framed. Don't rescan it every frame.
    state.tools.frame = false;
}

// `f32::min` skips NaN, so check every axis.
fn usable(size: Vec2) -> bool {
    size.is_finite() && size.min_element() > 0.
}

#[test]
fn degenerate_viewports_and_empty_surfaces_are_not_framed() {
    assert!(!usable(Vec2::new(f32::NAN, 760.)));
    assert!(!usable(Vec2::new(1280., f32::INFINITY)));
    assert!(!usable(Vec2::new(0., 760.)));
    assert!(usable(Vec2::new(1280., 760.)));
    assert!(Frame::new(Vec2::new(1280., 760.), false, (292., 166.)).finish(Quat::IDENTITY).is_none());
}

#[test]
fn wide_and_near_features_stay_in_the_clear_viewport() {
    let points = [Vec3::new(-3., 0.8, 1.), Vec3::new(2., 0.8, -0.8), Vec3::new(0., 2.6, 0.7), Vec3::ZERO];
    for size in [Vec2::new(1280., 760.), Vec2::new(540., 810.), Vec2::new(960., 540.)] {
        let mut f = Frame::new(size, false, (308., 323.));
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
        assert!(f.fits(&c, Quat::IDENTITY));
        f.include(Vec3::Y * 12.);
        assert!(!f.fits(&c, Quat::IDENTITY));
        assert!(f.fits(&f.finish(Quat::IDENTITY).unwrap(), Quat::IDENTITY));
    }
}
