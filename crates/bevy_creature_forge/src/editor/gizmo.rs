//! Project each handle once for both drawing and hit testing. Ring curves use
//! actual local axes but stay a comfortable size as the camera zooms.
use super::*;
use creature_forge_core::{PartRole, SolvedCreaturePose};
use std::f32::consts::{PI, TAU};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Handle {
    Rotate(u32, usize, bool),
    Shape(u32, usize),
    Roll(usize),
    Blend,
    Move(usize),
    Extend(bool),
    Free(u32),
    Lift,
}
struct Path {
    kind: Handle,
    points: Vec<Vec2>,
    color: Color,
    label: &'static str,
    ring: bool,
}
pub(super) struct Overlay(Vec<Path>);
pub(super) struct Drag {
    kind: Handle,
    before: CreatureBlueprint,
    cursor: Vec2,
    direction: Vec2,
    x_step: Vec3,
    y_step: Vec3,
    started: bool,
}

pub(super) fn plane(camera: &Camera, view: &GlobalTransform, p: Vec2) -> Option<Vec3> {
    let ray = camera.viewport_to_world(view, p).ok()?;
    Some(ray.get_point(0.45 / ray.direction.dot(*view.forward())))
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
                        label: "Drag a joint • Shift to move sideways",
                        ring: false,
                    });
                }
                return Self(paths);
            }
            if state.selected_attachment.is_none() {
                if let Some(index) = state.selected_node {
                    if let Some(center) = nodes.get(index).and_then(|n| project(n.position)) {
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
        } else if matches!(part.anchor, AttachmentAnchor::LimbJoint { .. }) {
            resolve_limb_joint_points(bp, pose, &part.anchor, part.symmetry)
                .into_iter()
                .min_by_key(|p| p.mirrored != state.selected_mirrored)
                .map(|p| (p.position, Quat::from_array(math::attachment_frame_quat(p.normal)), p.mirrored))
        } else {
            sdf.resolve_anchor_scaled(&part.anchor, part.symmetry, part.scale)
                .into_iter()
                .min_by_key(|p| p.mirrored != state.selected_mirrored)
                .map(|p| (p.position, Quat::from_array(math::attachment_frame_quat(p.normal)), p.mirrored))
        };
        let Some((p, rot, mirrored)) = target else { return Self(paths) };
        let Some(center) = project(p) else { return Self(paths) };
        if state.tools.edit == Tool::Rotate {
            // Extrinsic XYZ Euler channels use the axes after the outer rotations.
            let [_, y, z] = part.rotation_xyz;
            let side = if mirrored { -1. } else { 1. };
            for (i, label) in
                ["Pitch • Shift to snap", "Yaw • Shift to snap", "Roll • Shift to snap"].into_iter().enumerate()
            {
                let rotation = rot
                    * if i < 2 { Quat::from_rotation_z(z * side) } else { Quat::IDENTITY }
                    * if i == 0 { Quat::from_rotation_y(y * side) } else { Quat::IDENTITY };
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
                        nearest = Some((path, v.normalize_or(Vec2::X)));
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
            if down {
                if let Handle::Move(i) = path.kind {
                    state.selected_node = Some(i);
                    state.selected_attachment = None;
                }
                state.tools.drag = Some(Drag::new(path.kind, cursor, direction, bp, visual, cam, view));
            }
            return true;
        }
        false
    }
    pub(super) fn draw(
        &self,
        g: &mut Gizmos,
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
            _ => [0., 0.62, 0.],
        };
        let depth = (visual.transform_point(Vec3::from_array(d)) - view.translation()).dot(*view.forward()).max(0.05);
        let p = |u| plane(camera, view, u).unwrap_or_default();
        let scale = depth / 0.45;
        let step = |v| (visual.rotation.inverse() * (p(cursor + v) - p(cursor)) * scale) / visual.scale;
        Self {
            kind,
            cursor,
            direction,
            before: bp.clone(),
            started: false,
            x_step: step(Vec2::X),
            y_step: step(Vec2::Y),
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
    pub(super) fn free(
        id: u32,
        cursor: Vec2,
        bp: &CreatureBlueprint,
        visual: &Transform,
        camera: &Camera,
        view: &GlobalTransform,
    ) -> Self {
        Self::new(Handle::Free(id), cursor, Vec2::Y, bp, visual, camera, view)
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
        let angle = if shift { (delta / 16.).round() * PI / 12. } else { delta / 61. };
        let wrap = |r: f32| (r + PI).rem_euclid(TAU) - PI;
        match self.kind {
            Handle::Rotate(id, i, side) => {
                let a = next.attachments.iter_mut().find(|a| a.id == id).ok_or("Select a part")?;
                a.rotation_xyz[i] = wrap(a.rotation_xyz[i] + if side && i != 0 { -angle } else { angle });
            }
            Handle::Shape(id, i) => {
                let a = next.attachments.iter_mut().find(|a| a.id == id).ok_or("Select a part")?;
                if let Some(chain) = &mut a.limb_chain {
                    let fac = (delta * 0.009).exp().clamp(0.18, 4.);
                    match i {
                        0 => {
                            chain.pole_dir =
                                (Quat::from_rotation_y(angle) * Vec3::from_array(chain.pole_dir)).to_array();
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
            Handle::Free(id) => {
                let sdf = SpineSdf::from_blueprint(&next);
                let a = next.attachments.iter_mut().find(|a| a.id == id).ok_or("Select a part")?;
                let p = sdf
                    .resolve_anchor_scaled(&a.anchor, a.symmetry, a.scale)
                    .first()
                    .copied()
                    .ok_or("Select a body socket")?;
                let v = Vec3::from_array(p.position) + self.x_step * movement.x + self.y_step * movement.y;
                a.anchor = sdf.cage_anchor(v.clamp(Vec3::splat(-3.8), Vec3::splat(3.8)).to_array(), p.normal);
                if next.validate().is_err() {
                    return Err("Keep the part closer to its socket");
                }
            }
            Handle::Move(_) | Handle::Lift | Handle::Extend(_) => {
                let target = match self.kind {
                    Handle::Move(i) => Some(i),
                    Handle::Extend(front) => Some(topology::spine(&mut next, None, true, front)?),
                    _ => None,
                };
                let mut step = self.x_step * movement.x + self.y_step * movement.y;
                if !shift {
                    // Preserve symmetry. Project horizontal motion onto the sagittal plane.
                    step.z = if self.x_step.z.abs() > 1e-5 {
                        self.x_step.length() * movement.x * self.x_step.z.signum()
                    } else {
                        0.
                    };
                    step.x = 0.;
                }
                if self.kind == Handle::Lift {
                    // Raising the hips without extending the legs would be
                    // cancelled by the floor correction in the pose solver.
                    for part in &mut next.attachments {
                        if part.role != PartRole::LocomotionLimb {
                            continue;
                        }
                        let Some(chain) = &mut part.limb_chain else { continue };
                        let scale = part.scale.iter().sum::<f32>() / 3.;
                        let reach = chain.segments.iter().map(|s| s.length).sum::<f32>() * scale * 0.86;
                        let ratio = 1. + step.y / reach.max(0.01);
                        for s in &mut chain.segments {
                            s.length = (s.length * ratio).clamp(0.05, 1.5);
                        }
                    }
                }
                if let BodyCore::SdfSpine { nodes, .. } = &mut next.core {
                    for (index, node) in nodes.iter_mut().enumerate() {
                        if target.is_none() || target == Some(index) {
                            node.position = (Vec3::from_array(node.position) + step)
                                .clamp(Vec3::new(-3.8, 0.02, -3.8), Vec3::splat(3.8))
                                .to_array();
                        }
                    }
                }
            }
        }
        if !self.started {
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
            world.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::ShiftLeft);
            for (step, down) in [(0., true), (13., true), (32., true), (32., false)] {
                pointer(world, window, point + direction * step, down);
                world.run_system(system).unwrap();
            }
            let after = world.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
            let mut part = after.attachments[0].clone();
            let original = &before.attachments[0];
            if tool == Tool::Rotate {
                assert!((part.rotation_xyz[axis] - original.rotation_xyz[axis] - PI / 6.).abs() < 0.001);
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
