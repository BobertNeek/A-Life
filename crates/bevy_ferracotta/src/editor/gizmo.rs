//! Project each handle once for both drawing and hit testing. Ring curves use
//! actual local axes but stay a comfortable size as the camera zooms.
use super::*;
use ferracotta_core::{PartRole, SolvedCreaturePose, SpineNode};
use std::f32::consts::{PI, TAU};

/// A turn from the mirrored handle must match a click on its step buttons.
pub(super) fn turn(part: &mut ModularAttachment, axis: usize, radians: f32, mirrored: bool) {
    let delta = if mirrored && axis != 0 { -radians } else { radians };
    part.rotation_xyz[axis] = (part.rotation_xyz[axis] + delta + PI).rem_euclid(TAU) - PI;
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Handle {
    Rotate(u32, usize, bool),
    Shape(u32, usize),
    Roll(usize),
    Blend,
    Move(usize),
    Extend(bool),
    Free(u32, bool),
    Lift,
}
struct Path {
    kind: Handle,
    points: Vec<Vec2>,
    color: Color,
    label: &'static str,
    ring: bool,
}
/// Recover the angle in the ring's local plane. A screen-space tangent
/// alone reverses once the pointer passes a quarter turn.
struct RingDrag {
    center: Vec2,
    inverse: Mat2,
    start: Vec2,
}

impl RingDrag {
    fn begin(path: &Path, cursor: Vec2) -> Option<Self> {
        if !path.ring || path.points.len() < 5 || !cursor.is_finite() {
            return None;
        }
        let quarter = (path.points.len() - 1) / 4;
        let center = (path.points[0] + path.points[quarter * 2]) * 0.5;
        let basis = Mat2::from_cols(path.points[0] - center, path.points[quarter] - center);
        // An edge-on ring projects to a line. Drag along it instead of
        // amplifying tiny pointer movements across its narrow axis.
        let axis = basis.x_axis.length_squared().max(basis.y_axis.length_squared());
        if !basis.is_finite() || !center.is_finite() {
            return None;
        }
        if basis.determinant().abs() < axis * 0.20 || axis <= f32::EPSILON {
            return None;
        }
        let inverse = basis.inverse();
        Some(Self { center, inverse, start: inverse * (cursor - center) })
    }

    fn angle(&self, point: Vec2) -> Option<f32> {
        let v = self.inverse * (point - self.center);
        (v.length_squared() > 0.025).then(|| self.start.angle_to(v))
    }
}
pub(super) struct Overlay(Vec<Path>);
pub(super) struct Drag {
    kind: Handle,
    before: CreatureBlueprint,
    cursor: Vec2,
    last_cursor: Vec2,
    direction: Vec2,
    ring: Option<RingDrag>,
    x_step: Vec3,
    y_step: Vec3,
    rope_lengths: Vec<f32>,
    started: bool,
}

pub(super) fn plane(camera: &Camera, view: &GlobalTransform, p: Vec2) -> Option<Vec3> {
    let ray = camera.viewport_to_world(view, p).ok()?;
    let denom = ray.direction.dot(*view.forward());
    // Grazing or degenerate rays would place guides at infinity.
    if !ray.origin.is_finite() || !ray.direction.is_finite() || denom.is_nan() || denom <= 1e-4 {
        return None;
    }
    let point = ray.get_point(0.45 / denom);
    point.is_finite().then_some(point)
}
/// Local-space distance per pixel on the plane through the grabbed point.
/// A viewport ray starts on the near plane, not at the camera origin.
pub(super) fn drag_steps(
    camera: &Camera,
    view: &GlobalTransform,
    visual: &Transform,
    point: Vec3,
    cursor: Vec2,
) -> Option<(Vec3, Vec3)> {
    if !visual.scale.is_finite() || visual.scale.abs().min_element() <= 1e-5 || !cursor.is_finite() {
        return None;
    }
    let through = visual.transform_point(point);
    if !through.is_finite() {
        return None;
    }
    let at = |p| {
        let ray = camera.viewport_to_world(view, p).ok()?;
        if !ray.origin.is_finite() || !ray.direction.is_finite() {
            return None;
        }
        let distance = ray.intersect_plane(through, InfinitePlane3d::new(view.forward()))?;
        // A grazing ray meets the plane absurdly far away.
        (distance.is_finite() && distance < 1e4).then(|| ray.get_point(distance))
    };
    let origin = at(cursor)?;
    let step = |axis| {
        // Use a wider baseline to keep subpixel precision at high zoom.
        let delta = at(cursor + axis * 16.)? - origin;
        let step = visual.rotation.inverse() * delta / (16. * visual.scale);
        step.is_finite().then_some(step)
    };
    Some((step(Vec2::X)?, step(Vec2::Y)?))
}
impl Overlay {
    pub(super) fn new(
        state: &StudioState,
        bp: &CreatureBlueprint,
        pose: &SolvedCreaturePose,
        sdf: &SpineSdf,
        visual: &Transform,
        camera: &Camera,
        view: &GlobalTransform,
    ) -> Self {
        let mut paths = Vec::new();
        if state.placing_part_id.is_some() {
            return Self(paths);
        }
        let project = |p| camera.world_to_viewport(view, visual.transform_point(Vec3::from_array(p))).ok();
        let pixel_scale = camera.logical_viewport_size().map_or(1., |s| ui::scale(s).clamp(0.72, 1.55));
        let axes = [Color::srgb(1., 0.39, 0.29), Color::srgb(0.29, 1., 0.72), Color::srgb(0.48, 0.69, 1.)];
        let gold = Color::srgb(1., 0.76, 0.23);
        let ring = |paths: &mut Vec<Path>, kind, center: Vec2, rotation: Quat, i: usize, label| {
            let mut points = Vec::with_capacity(81);
            let view_space = view.rotation().inverse() * visual.rotation * rotation;
            for j in 0..=80 {
                let v = Vec2::from_angle(j as f32 * TAU / 80.);
                let unit = match i {
                    0 => Vec3::new(0., v.x, v.y),
                    1 => Vec3::new(v.y, 0., v.x),
                    _ => Vec3::new(v.x, v.y, 0.),
                };
                let d = view_space * unit;
                points.push(center + Vec2::new(d.x, -d.y) * pixel_scale * (73. + i as f32 * 5.));
            }
            paths.push(Path { kind, points, color: axes[i], label, ring: true });
        };
        if let BodyCore::SdfSpine { nodes, .. } = &bp.core {
            if state.tools.edit == Tool::Body {
                let points: Vec<_> = nodes.iter().map(|n| project(n.position)).collect();
                for (i, &p) in points.iter().enumerate() {
                    let Some(center) = p else { continue };
                    if i == 0 || i + 1 == nodes.len() {
                        let next = if i == 0 { 1 } else { i - 1 };
                        let direction =
                            points[next].map(|prev| (center - prev).normalize_or(Vec2::X)).unwrap_or(Vec2::Y);
                        paths.push(Path {
                            kind: Handle::Extend(i == 0),
                            points: vec![center + direction * 16., center + direction * 56. * pixel_scale],
                            color: gold,
                            label: "Pull to grow a new spine joint",
                            ring: false,
                        });
                    }
                    paths.push(Path {
                        kind: Handle::Move(i),
                        points: vec![center],
                        color: if state.selected_node == Some(i) { gold } else { axes[1] },
                        label: "Drag a spine point • Use free drag or Shift to move sideways",
                        ring: false,
                    });
                }
                return Self(paths);
            }
            if state.selected_attachment.is_none() {
                if let Some(index) = state.selected_node {
                    if let Some(center) = nodes.get(index).and_then(|n| project(n.position)) {
                        if state.tools.edit == Tool::Move {
                            paths.push(Path {
                                kind: Handle::Move(index),
                                points: vec![center],
                                color: gold,
                                label: "Drag to pull the spine • Use free drag or Shift to move sideways",
                                ring: false,
                            });
                        }
                        if state.tools.edit == Tool::Rotate {
                            ring(
                                &mut paths,
                                Handle::Roll(index),
                                center,
                                Quat::IDENTITY,
                                1,
                                "Twist this spine section",
                            );
                        }
                        if state.tools.edit == Tool::Morph {
                            paths.push(Path {
                                kind: Handle::Blend,
                                points: vec![center, center + Vec2::new(92., 0.) * pixel_scale],
                                color: gold,
                                label: "Softer or sharper body transitions",
                                ring: false,
                            });
                        }
                    }
                }
            }
        }
        if !matches!(state.tools.edit, Tool::Rotate | Tool::Morph) {
            return Self(paths);
        }
        let Some(part) = bp.attachments.iter().find(|p| Some(p.id) == state.selected_attachment) else {
            return Self(paths);
        };
        let target = if part.limb_chain.is_some() {
            pose.limbs
                .iter()
                .filter(|l| l.attachment_id == part.id)
                .min_by_key(|p| p.mirrored != state.selected_mirrored)
                .and_then(|l| l.joints.first().map(|&p| (p, Quat::IDENTITY, l.mirrored)))
        } else {
            resolve_attachment_points(bp, sdf, pose, part)
                .into_iter()
                .min_by_key(|p| p.mirrored != state.selected_mirrored)
                .map(|p| (p.position, Quat::from_array(part.frame_quat(p.normal)), p.mirrored))
        };
        let Some((p, rot, mirrored)) = target else { return Self(paths) };
        let Some(center) = project(p) else { return Self(paths) };
        if state.tools.edit == Tool::Rotate {
            // `quat_from_euler_xyz([x, y, z])` multiplies q_x(x) * q_y(y) * q_z(z),
            // so each subsequent channel rotates about the axis carried by the earlier ones.
            let [x, y, _] = part.rotation_xyz;
            let side = if mirrored { -1. } else { 1. };
            for (i, label) in [
                "Pitch • Target or Shift snaps to 15°",
                "Yaw • Target or Shift snaps to 15°",
                "Roll • Target or Shift snaps to 15°",
            ]
            .into_iter()
            .enumerate()
            {
                let rotation = rot
                    * if i > 0 { Quat::from_rotation_x(x) } else { Quat::IDENTITY }
                    * if i == 2 { Quat::from_rotation_y(y * side) } else { Quat::IDENTITY };
                ring(&mut paths, Handle::Rotate(part.id, i, mirrored), center, rotation, i, label);
            }
        } else {
            let labels = match part.role {
                PartRole::ManipulatorLimb | PartRole::LocomotionLimb | PartRole::Tail if part.limb_chain.is_some() => {
                    ["Bend direction", "Taper or broaden", "Lengthen or shorten"]
                }
                PartRole::VisionOrgan => ["Lift eye", "Round or narrow", "Tilt eye"],
                PartRole::Mouth => ["Curve muzzle", "Widen muzzle", "Twist muzzle"],
                PartRole::HearingOrgan => ["Curve ear", "Flare ear", "Twist ear"],
                _ => ["Bend", "Flare", "Twist"],
            };
            for (i, label) in labels.into_iter().enumerate() {
                let dir = Vec2::from_angle([-PI * 0.5, PI / 6., PI * 5. / 6.][i]);
                let v = if part.limb_chain.is_some() { 0. } else { part.design.morph[i] };
                let tip = center + dir * (82. + v * 26.) * pixel_scale;
                paths.push(Path {
                    kind: Handle::Shape(part.id, i),
                    points: vec![center + dir * 18., tip],
                    color: axes[i],
                    label,
                    ring: false,
                });
            }
        }
        Self(paths)
    }
    fn hit(&self, cursor: Vec2) -> Option<(&Path, Vec2)> {
        let mut nearest = None;
        let mut distance = 15.;
        for path in &self.0 {
            if path.ring {
                for pair in path.points.windows(2) {
                    let v = pair[1] - pair[0];
                    let t = ((cursor - pair[0]).dot(v) / v.length_squared().max(0.00001)).clamp(0., 1.);
                    let d = (pair[0] + v * t).distance(cursor);
                    if d < distance && d < 10. {
                        distance = d;
                        // Front and back arcs of an edge-on ring overlap with
                        // opposite tangents; pick one sign deterministically.
                        let t = v.normalize_or(Vec2::X);
                        let flip = if t.x.abs() >= t.y.abs() { t.x < 0. } else { t.y < 0. };
                        nearest = Some((path, if flip { -t } else { t }));
                    }
                }
            } else if let Some(&tip) = path.points.last() {
                let d = tip.distance(cursor);
                if d < distance {
                    distance = d;
                    nearest = Some((path, (tip - path.points[0]).normalize_or(Vec2::X)));
                }
            }
        }
        nearest
    }
    pub(super) fn capture(
        &self,
        cursor: Vec2,
        state: &mut StudioState,
        down: bool,
        bp: &CreatureBlueprint,
        visual: &Transform,
        (cam, view): (&Camera, &GlobalTransform),
    ) -> bool {
        if let Some((path, direction)) = self.hit(cursor) {
            state.tools.help = Some(path.label);
            if let Handle::Move(i) = path.kind {
                state.hovered_node = Some(i);
            }
            if down {
                if let Handle::Move(i) = path.kind {
                    state.selected_node = Some(i);
                    state.selected_attachment = None;
                    if let BodyCore::SdfSpine { nodes, .. } = &bp.core {
                        let point = Vec3::from_array(nodes[i].position);
                        let normal = visual.rotation.inverse() * view.forward().as_vec3();
                        state.dragging_node = Some((i, point, normal));
                    }
                }
                let mut drag = Drag::new(path.kind, cursor, direction, bp, visual, cam, view);
                drag.ring = RingDrag::begin(path, cursor);
                state.tools.drag = Some(drag);
            }
            return true;
        }
        false
    }
    pub(super) fn draw(
        &self,
        g: &mut Gizmos<game::Guides>,
        cam: &Camera,
        view: &GlobalTransform,
        cursor: Option<Vec2>,
        drag: Option<&Drag>,
    ) {
        let hit = cursor.and_then(|p| self.hit(p)).map(|(p, _)| p.kind);
        let at = |p| plane(cam, view, p);
        let mut last = None;
        for path in &self.0 {
            let active = hit == Some(path.kind) || drag.is_some_and(|d| d.kind == path.kind);
            let c = if active { Color::WHITE } else { path.color };
            let Some(&tip) = path.points.last() else { continue };
            let (Some(p), Some(edge)) = (at(tip), at(tip + Vec2::X)) else { continue };
            let px = p.distance(edge);
            if path.ring {
                g.linestrip(path.points.iter().copied().filter_map(at), c);
                if active {
                    g.linestrip(path.points.iter().copied().filter_map(|x| at(x + Vec2::Y)), c);
                }
                continue;
            }
            if matches!(path.kind, Handle::Move(_)) {
                if let Some(prev) = last {
                    g.line(prev, p, Color::srgb(0.96, 0.72, 0.26));
                }
                last = Some(p);
            } else if let Some(q) = at(path.points[0]) {
                g.arrow(q, p, c).with_tip_length(9. * px);
            }
            let iso = Isometry3d::new(p, view.rotation());
            let dark = Color::srgb(0.025, 0.08, 0.15);
            if matches!(path.kind, Handle::Move(_)) {
                for k in [1., 3., 5., 7., 9.] {
                    g.circle(iso, k * px, c);
                }
                g.circle(iso, 11. * px, dark);
            } else {
                let d = (tip - path.points[0]).normalize_or(Vec2::X);
                let side = d.perp();
                for j in 0..13 {
                    let mid = tip - d * j as f32;
                    let half = side * (0.65 * j as f32);
                    if let (Some(a), Some(b)) = (at(mid - half), at(mid + half)) {
                        g.line(a, b, c);
                    }
                }
                g.circle(iso, 13. * px, c);
            }
        }
    }
}
impl Drag {
    fn new(
        kind: Handle,
        cursor: Vec2,
        direction: Vec2,
        bp: &CreatureBlueprint,
        visual: &Transform,
        camera: &Camera,
        view: &GlobalTransform,
    ) -> Self {
        let d = match (&kind, &bp.core) {
            (Handle::Move(i), BodyCore::SdfSpine { nodes, .. }) => nodes[*i].position,
            (Handle::Extend(start), BodyCore::SdfSpine { nodes, .. }) => {
                nodes[if *start { 0 } else { nodes.len() - 1 }].position
            }
            (Handle::Free(id, mirrored), _) => {
                let sdf = SpineSdf::from_blueprint(bp);
                let pose = solve_creature_pose(bp, AnimationActivity::Idle, 0., 0., 0.);
                bp.attachments
                    .iter()
                    .find(|a| a.id == *id)
                    .and_then(|a| {
                        resolve_attachment_points(bp, &sdf, &pose, a).into_iter().find(|p| p.mirrored == *mirrored)
                    })
                    .map_or([0., 0.62, 0.], |p| p.position)
            }
            _ => [0., 0.62, 0.],
        };
        let (mut x_step, mut y_step) =
            drag_steps(camera, view, visual, Vec3::from_array(d), cursor).unwrap_or_default();
        if matches!(kind, Handle::Free(id, true) if !bp.attachments.iter().any(|a| a.id == id && matches!(a.anchor, AttachmentAnchor::PartSurface{..})))
        {
            // The blueprint stores the original side. Convert a movement
            // of its reflection back into that side's local coordinates.
            x_step.x = -x_step.x;
            y_step.x = -y_step.x;
        }
        let rope_lengths = match &bp.core {
            BodyCore::SdfSpine { nodes, .. } => nodes
                .windows(2)
                .map(|w| Vec3::from_array(w[1].position).distance(Vec3::from_array(w[0].position)).max(0.06))
                .collect(),
            _ => Vec::new(),
        };
        Self {
            kind,
            cursor,
            last_cursor: cursor,
            direction,
            ring: None,
            before: bp.clone(),
            started: false,
            x_step,
            y_step,
            rope_lengths,
        }
    }
    pub(super) fn lift(
        cursor: Vec2,
        bp: &CreatureBlueprint,
        visual: &Transform,
        camera: &Camera,
        view: &GlobalTransform,
    ) -> Self {
        Self::new(Handle::Lift, cursor, Vec2::Y, bp, visual, camera, view)
    }
    pub(super) fn move_node(
        index: usize,
        cursor: Vec2,
        bp: &CreatureBlueprint,
        visual: &Transform,
        camera: &Camera,
        view: &GlobalTransform,
    ) -> Self {
        Self::new(Handle::Move(index), cursor, Vec2::Y, bp, visual, camera, view)
    }
    pub(super) fn free(
        id: u32,
        mirrored: bool,
        cursor: Vec2,
        bp: &CreatureBlueprint,
        visual: &Transform,
        camera: &Camera,
        view: &GlobalTransform,
    ) -> Self {
        Self::new(Handle::Free(id, mirrored), cursor, Vec2::Y, bp, visual, camera, view)
    }
    pub(super) fn update(
        &mut self,
        cursor: Vec2,
        shift: bool,
        comp: &mut CreatureBlueprintComponent,
        history: &mut StudioHistory,
    ) -> Result<(), &'static str> {
        let movement = cursor - self.cursor;
        if !self.started && movement.length_squared() < 9. {
            return Ok(());
        }
        let mut next = self.before.clone();
        let delta = movement.dot(self.direction);
        let radians = if let Some(ring) = &self.ring {
            let Some(angle) = ring.angle(cursor) else { return Ok(()) };
            angle
        } else {
            delta / 61.
        };
        let angle = if shift { (radians / (PI / 12.)).round() * (PI / 12.) } else { radians };
        let wrap = |r: f32| (r + PI).rem_euclid(TAU) - PI;
        match self.kind {
            Handle::Rotate(id, i, side) => {
                let a = next.attachments.iter_mut().find(|a| a.id == id).ok_or("Select a part")?;
                turn(a, i, angle, side);
            }
            Handle::Shape(id, i) => {
                let a = next.attachments.iter_mut().find(|a| a.id == id).ok_or("Select a part")?;
                if let Some(chain) = &mut a.limb_chain {
                    let fac = (delta * 0.009).exp().clamp(0.18, 4.);
                    match i {
                        0 => {
                            a.turn_bend(angle);
                        }
                        1 => {
                            let count = chain.segments.len() as f32;
                            for (j, s) in chain.segments.iter_mut().enumerate() {
                                s.start_radius = (s.start_radius * fac.powf(j as f32 / count)).clamp(0.015, 0.40);
                                s.end_radius = (s.end_radius * fac.powf((j + 1) as f32 / count)).clamp(0.012, 0.40);
                            }
                        }
                        _ => {
                            for s in &mut chain.segments {
                                s.length = (s.length * fac).clamp(0.05, 1.5);
                            }
                        }
                    }
                } else {
                    a.design.morph[i] = (a.design.morph[i] + delta / 82.).clamp(-1., 1.);
                }
            }
            Handle::Roll(i) => {
                if let BodyCore::SdfSpine { nodes, .. } = &mut next.core {
                    nodes[i].roll_rad = wrap(nodes[i].roll_rad + angle);
                }
            }
            Handle::Blend => {
                if let BodyCore::SdfSpine { smooth_k, .. } = &mut next.core {
                    *smooth_k = (*smooth_k + delta * 0.0015).clamp(0., 0.65);
                }
            }
            Handle::Free(id, mirrored) => {
                let sdf = SpineSdf::from_blueprint(&next);
                let pose = solve_creature_pose(&next, AnimationActivity::Idle, 0., 0., 0.);
                let idx = next.attachments.iter().position(|a| a.id == id).ok_or("Select a part")?;
                let anchor = next.attachments[idx].anchor.clone();
                if let AttachmentAnchor::PartSurface {
                    parent_attachment_id,
                    mut local_offset,
                    local_normal,
                    embed_depth,
                    parent_mirrored,
                } = anchor
                {
                    let parent =
                        next.attachments.iter().find(|a| a.id == parent_attachment_id).ok_or("Select a parent part")?;
                    let ppt = resolve_attachment_points(&next, &sdf, &pose, parent)
                        .into_iter()
                        .find(|p| p.mirrored == (mirrored && parent.symmetry == SymmetryMode::BilateralX))
                        .or_else(|| resolve_attachment_points(&next, &sdf, &pose, parent).into_iter().next())
                        .ok_or("Select a parent part")?;
                    let mut pe = parent.rotation_xyz;
                    if ppt.mirrored {
                        pe[1] = -pe[1];
                        pe[2] = -pe[2];
                    }
                    let q_p = ferracotta_core::regions::region_rotation(&next, &sdf, parent).unwrap_or_else(|| {
                        math::quat_mul(parent.frame_quat(ppt.normal), math::quat_from_euler_xyz(pe))
                    });
                    let q_inv = [-q_p[0], -q_p[1], -q_p[2], q_p[3]];
                    let world_delta = self.x_step * movement.x + self.y_step * movement.y;
                    let mut local_delta = math::quat_rotate(q_inv, world_delta.to_array());
                    if mirrored {
                        local_delta[0] *= -1.;
                    }
                    for k in 0..3 {
                        let s = parent.scale[k].max(1e-4);
                        local_offset[k] = (local_offset[k] + local_delta[k] / s).clamp(-3.8, 3.8);
                    }
                    let a = &mut next.attachments[idx];
                    if a.symmetry == SymmetryMode::Centerline {
                        local_offset[0] = 0.;
                    }
                    a.anchor = AttachmentAnchor::PartSurface {
                        parent_attachment_id,
                        local_offset,
                        local_normal,
                        embed_depth,
                        parent_mirrored,
                    };
                } else {
                    let a = &mut next.attachments[idx];
                    let p = sdf
                        .resolve_anchor_scaled(&a.anchor, a.symmetry, a.scale)
                        .first()
                        .copied()
                        .ok_or("Select a body socket")?;
                    let mut v = Vec3::from_array(p.position) + self.x_step * movement.x + self.y_step * movement.y;
                    if !v.is_finite() {
                        return Ok(());
                    }
                    if a.symmetry == SymmetryMode::Centerline {
                        // The surface keeps centerline parts on x = 0.
                        v.x = 0.;
                    }
                    a.anchor = sdf.cage_anchor(v.clamp(Vec3::splat(-3.8), Vec3::splat(3.8)).to_array(), p.normal);
                }
                if next.validate().is_err() {
                    return Err("Keep the part closer to its socket");
                }
            }
            Handle::Move(_) | Handle::Extend(_) => {
                let inc = cursor - self.last_cursor;
                if inc.length_squared() < 1e-6 && self.started {
                    return Ok(());
                }
                let mut current = if self.started { comp.blueprint.clone() } else { self.before.clone() };
                let anchor = match self.kind {
                    Handle::Move(i) => i,
                    Handle::Extend(front) => {
                        let i = topology::spine(&mut current, None, true, front)?;
                        if let BodyCore::SdfSpine { nodes, .. } = &current.core {
                            self.rope_lengths = nodes
                                .windows(2)
                                .map(|w| {
                                    Vec3::from_array(w[1].position).distance(Vec3::from_array(w[0].position)).max(0.06)
                                })
                                .collect();
                        }
                        self.kind = Handle::Move(i);
                        i
                    }
                    _ => unreachable!(),
                };
                let delta_px = if self.started { inc } else { movement };
                let mut step = self.x_step * delta_px.x + self.y_step * delta_px.y;
                if !shift {
                    // Project onto the sagittal plane; z keeps both screen axes.
                    step.x = 0.;
                }
                if let BodyCore::SdfSpine { nodes, .. } = &mut current.core {
                    pull_spine_rope(nodes, anchor, step, &self.rope_lengths);
                }
                next = current;
                self.last_cursor = cursor;
            }
            Handle::Lift => {
                let mut step = self.x_step * movement.x + self.y_step * movement.y;
                if !shift {
                    // Preserve symmetry. Project motion onto the sagittal plane.
                    step.x = 0.;
                }
                if !step.is_finite() {
                    return Ok(());
                }
                // Raising the hips without extending the legs would be
                // cancelled by the floor correction in the pose solver.
                if let BodyCore::SdfSpine { nodes, .. } = &mut next.core {
                    let leg_reach = |part: &ModularAttachment| {
                        let chain = part.limb_chain.as_ref()?;
                        (part.role == PartRole::LocomotionLimb).then(|| {
                            let scale = part.scale.iter().sum::<f32>() / 3.;
                            (chain.segments.iter().map(|s| s.length).sum::<f32>() * scale * 0.86).max(0.01)
                        })
                    };
                    // Limit the lift to what both the torso and every leg can
                    // follow so the legs never stretch for a clamped torso.
                    let (mut lo, mut hi) = nodes.iter().fold((f32::NEG_INFINITY, f32::INFINITY), |(lo, hi), n| {
                        (lo.max(0.02 - n.position[1]), hi.min(3.8 - n.position[1]))
                    });
                    for part in &next.attachments {
                        let (Some(reach), Some(chain)) = (leg_reach(part), &part.limb_chain) else { continue };
                        for s in &chain.segments {
                            let len = s.length.max(1e-4);
                            lo = lo.max((0.05 / len - 1.) * reach);
                            hi = hi.min((1.5 / len - 1.) * reach);
                        }
                    }
                    let (lo, hi) = (lo.min(0.), hi.max(0.));
                    step.y = if lo <= hi { step.y.clamp(lo, hi) } else { 0. };
                    for part in &mut next.attachments {
                        let Some(reach) = leg_reach(&*part) else { continue };
                        let Some(chain) = &mut part.limb_chain else { continue };
                        let ratio = 1. + step.y / reach;
                        if !ratio.is_finite() {
                            continue;
                        }
                        for s in &mut chain.segments {
                            s.length = (s.length * ratio).clamp(0.05, 1.5);
                        }
                    }
                    for node in nodes.iter_mut() {
                        node.position = (Vec3::from_array(node.position) + step)
                            .clamp(Vec3::new(-3.8, 0.02, -3.8), Vec3::splat(3.8))
                            .to_array();
                    }
                }
            }
        }
        if !self.started {
            if next == self.before {
                return Ok(());
            }
            history.push(self.before.clone());
            self.started = true;
        }
        if next != comp.blueprint {
            comp.blueprint = next;
            comp.mark_dirty();
        }
        Ok(())
    }
}

/// Move one spine node and pull its neighbors along like a heavy rope: nearby
/// nodes curve softly with the drag while distant nodes lag by inertia until
/// the chain goes taut, keeping every segment within organic stretch/compression
/// bounds instead of snapping rigidly or kinking at one vertebra.
fn pull_spine_rope(nodes: &mut [SpineNode], anchor: usize, step: Vec3, rest_lengths: &[f32]) {
    if anchor >= nodes.len() || !step.is_finite() {
        return;
    }
    let clamp_pos = |v: Vec3| v.clamp(Vec3::new(-3.8, 0.02, -3.8), Vec3::splat(3.8));
    if nodes.len() == 1 {
        nodes[0].position = clamp_pos(Vec3::from_array(nodes[0].position) + step).to_array();
        return;
    }
    let move_len = step.length();
    if move_len <= 1e-6 {
        return;
    }
    // Keep the 0.04 resolution across the whole editable box (diagonal ~13.2).
    let substeps = (move_len.min(16.) / 0.04).ceil().clamp(1., 400.) as usize;
    let sub_step = step.clamp_length_max(16.) / substeps as f32;
    let mut pos: Vec<Vec3> = nodes.iter().map(|n| Vec3::from_array(n.position)).collect();

    let constrain_link = |pos: &mut [Vec3], parent: usize, child: usize, edge: usize, step_len: f32| {
        let rest = rest_lengths.get(edge).copied().unwrap_or(0.18).max(0.06);
        let max_len = rest * 1.08;
        let min_len = rest * 0.72;
        let delta = pos[child] - pos[parent];
        let dist = delta.length();
        let dir = if dist > 1e-4 { delta / dist } else { Vec3::new(0., 0., if child > parent { 1. } else { -1. }) };
        let relax = (step_len / rest).clamp(0., 0.5) * 0.35;
        let target_dist = if dist > max_len {
            max_len
        } else if dist > rest {
            dist - (dist - rest) * relax
        } else if dist < min_len {
            min_len
        } else if dist < rest {
            // Compressed links ease back toward rest like stretched ones.
            dist + (rest - dist) * relax
        } else {
            return;
        };
        let desired = pos[parent] + dir * target_dist;
        let mut placed = clamp_pos(desired);
        if (placed - pos[parent]).length() < min_len {
            // A floor or wall clipped the link: slide along the free axes
            // instead of collapsing the segment into the boundary.
            let clamped = desired.cmpne(placed);
            let offset = placed - pos[parent];
            let fixed = Vec3::select(clamped, offset, Vec3::ZERO);
            let mut free = Vec3::select(clamped, Vec3::ZERO, offset);
            if free.length_squared() < 1e-10 {
                let s = if child > parent { 1. } else { -1. };
                free = if !clamped.z {
                    Vec3::Z * s
                } else if !clamped.y {
                    Vec3::Y
                } else {
                    Vec3::X * s
                };
            }
            let need = target_dist * target_dist - fixed.length_squared();
            if need > 0. {
                placed = clamp_pos(pos[parent] + fixed + free * (need.sqrt() / free.length()));
            }
        }
        pos[child] = placed;
    };

    for _ in 0..substeps {
        // Neighbors follow the anchor's actual travel, so a node pinned at a
        // floor or wall cannot drag the rest of the spine flat against it.
        let old = pos[anchor];
        pos[anchor] = clamp_pos(old + sub_step);
        let actual = pos[anchor] - old;
        if actual.length_squared() <= 1e-12 {
            continue;
        }
        let step_len = actual.length();
        for (i, p) in pos.iter_mut().enumerate() {
            if i == anchor {
                continue;
            }
            let hops = i.abs_diff(anchor);
            let bend_weight = 0.28 * 0.42_f32.powi(hops as i32 - 1);
            if bend_weight > 0.004 {
                *p = clamp_pos(*p + actual * bend_weight);
            }
        }
        for _ in 0..2 {
            for child in (0..anchor).rev() {
                constrain_link(&mut pos, child + 1, child, child, step_len);
            }
            for child in (anchor + 1)..pos.len() {
                constrain_link(&mut pos, child - 1, child, child - 1, step_len);
            }
        }
    }

    for (node, p) in nodes.iter_mut().zip(pos) {
        node.position = p.to_array();
    }
}

/// Drive the actual viewport handler using pixels from the projected overlay.
#[test]
fn each_rotation_ring_and_morph_handle_moves_only_its_own_channel() {
    use super::tests::{pointer, pointer_fixture};
    for tool in [Tool::Rotate, Tool::Morph] {
        for axis in 0..3 {
            let (mut app, window, actor, _) = pointer_fixture();
            let world = app.world_mut();
            let system = world.register_system(handle_viewport_sculpt_and_snap);
            {
                let mut state = world.resource_mut::<StudioState>();
                state.select_tool(tool);
                state.selected_attachment = Some(1);
                state.selected_node = None;
            }
            if tool == Tool::Rotate {
                // Seed multi-axis non-zero Euler angles so reversed ring composition order fails.
                let mut comp = world.get_mut::<CreatureBlueprintComponent>(actor).unwrap();
                comp.blueprint.attachments[0].rotation_xyz = [0.4, -0.5, 0.3];
            }
            let before = world.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
            let d = world.get::<CreatureAnimationDriver>(actor).unwrap();
            let pose = solve_creature_pose(&before, d.activity, d.time_sec, d.speed, 0.);
            let visual = crate::runtime::visual_transform(d, &pose);
            let (cam, view) =
                world.query_filtered::<(&Camera, &GlobalTransform), With<StudioCamera>>().single(world).unwrap();
            let handles = Overlay::new(
                world.resource::<StudioState>(),
                &before,
                &pose,
                &SpineSdf::from_blueprint(&before),
                &visual,
                cam,
                view,
            );
            let expected = if tool == Tool::Rotate { Handle::Rotate(1, axis, false) } else { Handle::Shape(1, axis) };
            let path = handles.0.iter().find(|h| h.kind == expected).unwrap();
            let (point, direction) = path
                .points
                .iter()
                .rev()
                .find_map(|&point| {
                    let (hit, dir) = handles.hit(point)?;
                    (hit.kind == expected).then_some((point, dir))
                })
                .expect("control needs a reachable grip");
            let ring = RingDrag::begin(path, point);
            let at = |progress: f32| {
                if let Some(drag) = &ring {
                    // Follow the visible ellipse, past the original tangent.
                    drag.center + drag.inverse.inverse() * Vec2::from_angle(progress * PI * 0.6667).rotate(drag.start)
                } else {
                    point + direction * progress * 32.
                }
            };
            world.resource_mut::<StudioState>().tools.modifier = Some(tools::DragMode::Snap);
            for (step, down) in [(0., true), (0.25, true), (0.5, true), (0.75, true), (1., false)] {
                pointer(world, window, at(step), down);
                world.run_system(system).unwrap();
            }
            let after = world.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
            let mut part = after.attachments[0].clone();
            let original = &before.attachments[0];
            if tool == Tool::Rotate {
                let expected = if ring.is_some() { 2. * PI / 3. } else { PI / 6. };
                let mut wanted = original.clone();
                turn(&mut wanted, axis, expected, false);
                assert!((part.rotation_xyz[axis] - wanted.rotation_xyz[axis]).abs() < 0.001);
                part.rotation_xyz[axis] = original.rotation_xyz[axis];
            } else {
                assert!(part.design.morph[axis] > 0.3);
                part.design.morph[axis] = original.design.morph[axis];
            }
            assert_eq!(part, *original);
            let mut history = world.resource_mut::<StudioHistory>();
            assert_eq!(history.undo_stack.len(), 1);
            assert_eq!(history.undo(after).unwrap(), before);
            pointer(world, window, Vec2::new(905., 510.), true);
            world.run_system(system).unwrap();
            assert_eq!(world.resource::<StudioState>().selected_attachment, None);
        }
    }
}

#[test]
fn dragging_either_side_freely_tracks_the_cursor_at_the_selected_depth() {
    let (mut app, _, actor, _) = super::tests::pointer_fixture();
    let w = app.world_mut();
    let before = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    let eye = before.attachments.iter().find(|a| a.role == PartRole::VisionOrgan).unwrap();
    assert_eq!(eye.symmetry, SymmetryMode::BilateralX);
    let (camera, view) = w.query_filtered::<(&Camera, &GlobalTransform), With<StudioCamera>>().single(w).unwrap();
    let visual = Transform::from_rotation(Quat::from_rotation_y(0.48) * Quat::from_rotation_z(0.21));
    for mirrored in [false, true] {
        let project = |bp: &CreatureBlueprint| {
            let item = bp.attachments.iter().find(|a| a.id == eye.id).unwrap();
            let point = SpineSdf::from_blueprint(bp)
                .resolve_anchor_scaled(&item.anchor, item.symmetry, item.scale)
                .into_iter()
                .find(|p| p.mirrored == mirrored)
                .unwrap();
            camera.world_to_viewport(view, visual.transform_point(point.position.into())).unwrap()
        };
        let start = project(&before);
        let mut drag = Drag::free(eye.id, mirrored, start, &before, &visual, camera, view);
        let mut comp = CreatureBlueprintComponent::new(before.clone());
        let mut history = StudioHistory::default();
        for delta in [Vec2::new(16., 9.), Vec2::new(-38., -22.)] {
            drag.update(start + delta, false, &mut comp, &mut history).unwrap();
            let movement = project(&comp.blueprint) - start;
            assert!(movement.distance(delta) < 0.05, "moved by {movement:?} instead of {delta:?}");
        }
        assert_eq!(history.undo(comp.blueprint), Some(before.clone()));
    }
}

#[test]
fn dragging_a_spine_node_pulls_neighbors_like_a_heavy_rope() {
    let mut nodes: Vec<SpineNode> = (0..5).map(|i| SpineNode::new([0., 0.60, -0.50 + i as f32 * 0.25], 0.16)).collect();
    let rest: Vec<f32> =
        nodes.windows(2).map(|w| Vec3::from_array(w[1].position).distance(Vec3::from_array(w[0].position))).collect();
    let initial: Vec<Vec3> = nodes.iter().map(|n| Vec3::from_array(n.position)).collect();

    // Small upward lift of the head curves the neck without lifting the whole body rigidly.
    pull_spine_rope(&mut nodes, 4, Vec3::new(0., 0.24, 0.), &rest);
    assert!((nodes[4].position[1] - 0.84).abs() < 1e-4);
    assert!(nodes[3].position[1] > initial[3].y + 0.04, "neck should curve up with the head");
    assert!(
        nodes[0].position[1] < initial[0].y + 0.03,
        "tail should stay heavy on a short head lift: {:?}",
        nodes[0].position
    );
    assert!(nodes.iter().all(|n| n.position[0].abs() < 1e-5), "symmetric drag stays on x = 0");

    // Long forward-and-up pull drags the entire chain behind the grabbed node.
    for _ in 0..12 {
        pull_spine_rope(&mut nodes, 4, Vec3::new(0., 0.02, 0.09), &rest);
    }
    for (i, w) in nodes.windows(2).enumerate() {
        let d = Vec3::from_array(w[1].position).distance(Vec3::from_array(w[0].position));
        assert!(
            d >= rest[i] * 0.70 && d <= rest[i] * 1.10,
            "segment {i} length {d} strayed outside rope bounds around {}",
            rest[i]
        );
    }
    let head_y_travel = nodes[4].position[1] - initial[4].y;
    let tail_y_travel = nodes[0].position[1] - initial[0].y;
    let tail_z_travel = nodes[0].position[2] - initial[0].z;
    assert!(tail_z_travel > 0.35, "taut rope should pull the tail forward, got {tail_z_travel}");
    assert!(
        tail_y_travel < head_y_travel * 0.75,
        "tail should lag behind head's climb ({tail_y_travel} vs {head_y_travel}) instead of translating rigidly"
    );

    // Pushing inward compresses softly without collapsing nodes into each other.
    for _ in 0..10 {
        pull_spine_rope(&mut nodes, 4, Vec3::new(0., 0., -0.08), &rest);
    }
    for (i, w) in nodes.windows(2).enumerate() {
        let d = Vec3::from_array(w[1].position).distance(Vec3::from_array(w[0].position));
        assert!(d >= rest[i] * 0.70, "segment {i} collapsed to {d} below min spacing");
    }

    // Full drag gesture through Drag::update records a single undo snapshot.
    let (mut app, _, actor, _) = super::tests::pointer_fixture();
    let w = app.world_mut();
    let before = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    let (camera, view) = w.query_filtered::<(&Camera, &GlobalTransform), With<StudioCamera>>().single(w).unwrap();
    let visual = Transform::IDENTITY;
    let BodyCore::SdfSpine { nodes: before_nodes, .. } = &before.core else { panic!("expected spine") };
    let head_idx = before_nodes.len() - 1;
    let start = camera.world_to_viewport(view, Vec3::from_array(before_nodes[head_idx].position)).unwrap();
    let mut drag = Drag::new(Handle::Move(head_idx), start, Vec2::X, &before, &visual, camera, view);
    let mut comp = CreatureBlueprintComponent::new(before.clone());
    let mut history = StudioHistory::default();
    for step in [Vec2::new(24., -16.), Vec2::new(64., -36.), Vec2::new(112., -48.)] {
        drag.update(start + step, false, &mut comp, &mut history).unwrap();
    }
    let BodyCore::SdfSpine { nodes: after_nodes, .. } = &comp.blueprint.core else { panic!("expected spine") };
    let neck_moved = Vec3::from_array(after_nodes[head_idx - 1].position)
        .distance(Vec3::from_array(before_nodes[head_idx - 1].position));
    assert!(neck_moved > 0.02, "dragging the head handle should pull the adjacent spine node, moved {neck_moved}");
    comp.blueprint.validate().unwrap();
    assert_eq!(history.undo_stack.len(), 1);
    assert_eq!(history.undo(comp.blueprint), Some(before));
}

#[test]
fn spine_rope_rejects_bad_steps_and_respects_floor_and_walls() {
    let line = |y: f32, z0: f32, gap: f32| -> Vec<SpineNode> {
        (0..5).map(|i| SpineNode::new([0., y, z0 + i as f32 * gap], 0.16)).collect()
    };
    let rest = vec![0.25; 4];
    let positions = |nodes: &[SpineNode]| nodes.iter().map(|n| Vec3::from_array(n.position)).collect::<Vec<_>>();

    // Non-finite steps leave the chain untouched.
    for bad in [Vec3::NAN, Vec3::new(f32::INFINITY, 0., 0.), Vec3::new(0., f32::NAN, 0.1)] {
        let mut nodes = line(0.6, -0.5, 0.25);
        let before = positions(&nodes);
        pull_spine_rope(&mut nodes, 4, bad, &rest);
        assert_eq!(positions(&nodes), before);
    }

    // A large jump stays finite and inside the rope bounds.
    let mut nodes = line(0.6, -0.5, 0.25);
    pull_spine_rope(&mut nodes, 4, Vec3::new(0., 3., 4.), &rest);
    assert!(positions(&nodes).iter().all(|p| p.is_finite()));
    for (i, w) in nodes.windows(2).enumerate() {
        let d = Vec3::from_array(w[1].position).distance(Vec3::from_array(w[0].position));
        assert!(d >= rest[i] * 0.70 && d <= rest[i] * 1.10, "segment {i} length {d} after a large jump");
    }

    // A node already on the floor cannot drag its neighbors flat.
    let mut nodes = line(0.6, -0.5, 0.25);
    nodes[4].position[1] = 0.02;
    let before = positions(&nodes);
    pull_spine_rope(&mut nodes, 4, Vec3::new(0., -0.5, 0.), &rest);
    assert_eq!(positions(&nodes), before, "floor-pinned anchor should not move the spine");

    // Driving into the floor/wall corner slides links instead of collapsing them.
    let mut nodes = line(0.3, 2.8, 0.25);
    for _ in 0..5 {
        pull_spine_rope(&mut nodes, 4, Vec3::new(0., -1., 1.), &rest);
    }
    for (i, w) in nodes.windows(2).enumerate() {
        let d = Vec3::from_array(w[1].position).distance(Vec3::from_array(w[0].position));
        assert!(d >= rest[i] * 0.70, "segment {i} collapsed to {d} in the corner");
    }
    assert!(nodes.iter().all(|n| n.position[1] >= 0.02 - 1e-6 && n.position[2] <= 3.8 + 1e-6));

    // Compressed links ease back toward rest.
    let mut nodes = line(0.6, -0.4, 0.2);
    pull_spine_rope(&mut nodes, 4, Vec3::new(0., 0.05, 0.), &rest);
    let d_near = Vec3::from_array(nodes[4].position).distance(Vec3::from_array(nodes[3].position));
    let d_tail = Vec3::from_array(nodes[1].position).distance(Vec3::from_array(nodes[0].position));
    assert!(d_near > 0.204, "compressed anchor link should relax toward rest, got {d_near}");
    assert!(d_tail > 0.200, "compressed tail link should not shrink further, got {d_tail}");
}

#[test]
fn sagittal_drag_is_continuous_near_front_view_and_keeps_pitched_depth() {
    let (mut app, _, actor, _) = super::tests::pointer_fixture();
    let w = app.world_mut();
    let before = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    let (camera, view) = w.query_filtered::<(&Camera, &GlobalTransform), With<StudioCamera>>().single(w).unwrap();
    let node = |bp: &CreatureBlueprint| match &bp.core {
        BodyCore::SdfSpine { nodes, .. } => Vec3::from_array(nodes[0].position),
        _ => panic!("expected spine"),
    };
    let start = Vec2::new(400., 300.);
    let k = 0.004;
    let run = |yaw: f32, pitch: f32, movement: Vec2| {
        let mut drag = Drag::move_node(0, start, &before, &Transform::IDENTITY, camera, view);
        drag.x_step = Vec3::new(yaw.cos(), 0., -yaw.sin()) * k;
        drag.y_step = Vec3::new(0., -pitch.cos(), pitch.sin()) * k;
        let mut comp = CreatureBlueprintComponent::new(before.clone());
        let mut history = StudioHistory::default();
        drag.update(start + movement, false, &mut comp, &mut history).unwrap();
        node(&comp.blueprint) - node(&before)
    };
    let sideways = [0., 0.001, -0.001].map(|yaw| run(yaw, 0., Vec2::new(20., 0.)));
    for d in sideways {
        assert!(d.z.abs() < 1e-3 && d.x == 0., "front-view sideways drag rocketed along z: {d:?}");
    }
    assert!((sideways[1].z - sideways[2].z).abs() < 1e-3, "no sign flip across yaw = 0");
    let pitched = run(0., 0.8, Vec2::new(0., 20.));
    assert!((pitched.z - 0.8_f32.sin() * k * 20.).abs() < 1e-4, "pitched vertical drag lost depth: {pitched:?}");

    // Degenerate projections return None instead of NaN steps.
    assert!(drag_steps(camera, view, &Transform::from_scale(Vec3::ZERO), Vec3::ZERO, start).is_none());
    assert!(drag_steps(camera, view, &Transform::IDENTITY, Vec3::ZERO, Vec2::NAN).is_none());
    assert!(plane(camera, view, Vec2::NAN).is_none());
    assert!(plane(camera, view, start).is_some_and(|p| p.is_finite()));
}

#[test]
fn lifting_into_the_floor_scales_legs_only_as_far_as_the_torso_moves() {
    let (mut app, _, actor, _) = super::tests::pointer_fixture();
    let w = app.world_mut();
    let before = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    let (camera, view) = w.query_filtered::<(&Camera, &GlobalTransform), With<StudioCamera>>().single(w).unwrap();
    let start = Vec2::new(400., 300.);
    let mut drag = Drag::lift(start, &before, &Transform::IDENTITY, camera, view);
    drag.x_step = Vec3::X * 0.004;
    drag.y_step = Vec3::NEG_Y * 0.01;
    let mut comp = CreatureBlueprintComponent::new(before.clone());
    let mut history = StudioHistory::default();
    drag.update(start + Vec2::new(0., 2000.), false, &mut comp, &mut history).unwrap();
    let (BodyCore::SdfSpine { nodes: old, .. }, BodyCore::SdfSpine { nodes: new, .. }) =
        (&before.core, &comp.blueprint.core)
    else {
        panic!("expected spine")
    };
    assert!(new.iter().all(|n| n.position[1] >= 0.02 - 1e-6 && n.position[1].is_finite()));
    let dy = new[0].position[1] - old[0].position[1];
    for (a, b) in before.attachments.iter().zip(&comp.blueprint.attachments) {
        let (PartRole::LocomotionLimb, Some(ca), Some(cb)) = (a.role, &a.limb_chain, &b.limb_chain) else { continue };
        let scale = a.scale.iter().sum::<f32>() / 3.;
        let reach = (ca.segments.iter().map(|s| s.length).sum::<f32>() * scale * 0.86).max(0.01);
        for (sa, sb) in ca.segments.iter().zip(&cb.segments) {
            assert!(sb.length >= 0.05 - 1e-6);
            let ratio = sb.length / sa.length;
            assert!((ratio - (1. + dy / reach)).abs() < 1e-3, "leg ratio {ratio} does not match torso drop {dy}");
        }
    }
}
