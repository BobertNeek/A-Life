//! Screen-sized grips share projection and hit testing. A gesture always
//! scales from the values on mouse-down, independent of rendering speed.
use super::*;
use ferracotta_core::{
    blueprint::{MAX_NODE_RADIUS, MAX_SCALE, MIN_NODE_RADIUS, MIN_SCALE},
    SolvedCreaturePose,
};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Target {
    Node(usize),
    Part(u32),
    Joint(u32, usize),
}

#[derive(Clone, Copy)]
pub(super) struct Grip {
    origin: Vec2,
    end: Vec2,
    target: Target,
    axis: Option<usize>,
}

impl Grip {
    fn direction(self) -> Vec2 {
        (self.end - self.origin).normalize_or(Vec2::X)
    }

    pub(super) fn label(self) -> &'static str {
        match (self.target, self.axis) {
            (Target::Joint(_, 0), _) => "Shoulder / hip thickness",
            (Target::Joint(..), _) => "Joint thickness",
            (_, Some(0)) => "Width",
            (_, Some(1)) => "Height",
            (_, Some(_)) => "Depth",
            _ => "Overall size",
        }
    }

    fn color(self) -> Color {
        match (self.target, self.axis) {
            (Target::Joint(..), _) => Color::srgb(0.35, 0.82, 1.0),
            (_, Some(0)) => Color::srgb(1.0, 0.51, 0.45),
            (_, Some(1)) => Color::srgb(1.0, 0.82, 0.36),
            (_, Some(_)) => Color::srgb(0.74, 0.59, 1.0),
            _ => Color::srgb(0.27, 1.0, 0.73),
        }
    }

    fn apply(self, before: &CreatureBlueprint, bp: &mut CreatureBlueprint, factor: f32) -> Option<f32> {
        if let Target::Node(index) = self.target {
            let (BodyCore::SdfSpine { nodes: original, .. }, BodyCore::SdfSpine { nodes, .. }) =
                (&before.core, &mut bp.core)
            else {
                return None;
            };
            let (old, node) = (original.get(index)?, nodes.get_mut(index)?);
            return Some(if let Some(i) = self.axis {
                node.stretch[i] = (old.stretch[i] * factor).clamp(0.35, 2.75);
                node.stretch[i]
            } else {
                node.radius = (old.radius * factor).clamp(MIN_NODE_RADIUS, MAX_NODE_RADIUS);
                node.radius
            });
        }
        let (Target::Part(id) | Target::Joint(id, _)) = self.target else { return None };
        let initial = before.attachments.iter().find(|a| a.id == id)?;
        let part = bp.attachments.iter_mut().find(|a| a.id == id)?;
        if let Target::Joint(_, joint) = self.target {
            let original = &initial.limb_chain.as_ref()?.segments;
            let segments = &mut part.limb_chain.as_mut()?.segments;
            // Adjacent bones share a joint but may have subtly different
            // radii. Preserve that taper, including when undoing a drag.
            let mut value = None;
            if joint > 0 {
                let r = (original.get(joint - 1)?.end_radius * factor).clamp(0.012, 0.40);
                segments.get_mut(joint - 1)?.end_radius = r;
                value = Some(r);
            }
            if let Some(seg) = segments.get_mut(joint) {
                seg.start_radius = (original.get(joint)?.start_radius * factor).clamp(0.015, 0.40);
                value = Some(seg.start_radius);
            }
            return value;
        }
        for (i, s) in part.scale.iter_mut().enumerate() {
            if self.axis.is_none_or(|a| a == i) {
                *s = (initial.scale[i] * factor).clamp(MIN_SCALE, MAX_SCALE);
            }
        }
        Some(part.scale[self.axis.unwrap_or(0)])
    }
}

pub(super) struct ScaleDrag {
    grip: Grip,
    start: Vec2,
    before: CreatureBlueprint,
    changed: bool,
}

impl ScaleDrag {
    pub(super) fn begin(grip: Grip, start: Vec2, bp: &CreatureBlueprint) -> Self {
        Self { grip, start, before: bp.clone(), changed: false }
    }

    pub(super) fn update(
        &mut self,
        cursor: Vec2,
        history: &mut StudioHistory,
        bp: &mut CreatureBlueprint,
    ) -> Option<String> {
        let pixels = (cursor - self.start).dot(self.grip.direction());
        if !self.changed && pixels.abs() < 3.0 {
            return None;
        }
        let factor = (pixels / 82.0).exp2();
        let value = self.grip.apply(&self.before, bp, factor)?;
        if !self.changed {
            history.push(self.before.clone());
            self.changed = true;
        }
        let units = match (self.grip.target, self.grip.axis) {
            (Target::Joint(..) | Target::Node(_), None) => " m",
            _ => "x",
        };
        Some(format!("{}  {value:.3}{units}   |   Drag outward to grow, inward to shrink", self.grip.label()))
    }
}

pub(super) fn grips(
    state: &StudioState,
    bp: &CreatureBlueprint,
    pose: &SolvedCreaturePose,
    sdf: &SpineSdf,
    visual: &Transform,
    camera: &Camera,
    view: &GlobalTransform,
) -> Vec<Grip> {
    if state.placing_part_id.is_some() || !matches!(state.tools.edit, Tool::Move | Tool::Size) {
        return Vec::new();
    }
    let mut result = Vec::new();
    let project = |p| camera.world_to_viewport(view, visual.transform_point(Vec3::from_array(p))).ok();
    let Some(size) = camera.logical_viewport_size() else { return result };
    let s = ui::scale(size);
    let x_range = 308. * s..=size.x - if state.tools.extras { 177. * s } else { 108. * s };
    let y_range = 90. * s..=size.y - 98. * s;
    let mut add = |p, target, axes: bool| {
        let Some(center) = project(p) else { return };
        let side = if center.x < size.x * 0.5 { -1.0 } else { 1.0 };
        let mut insert = |delta: Vec2, axis| {
            let mut end = center + delta;
            if !x_range.contains(&end.x) {
                end.x = center.x - delta.x;
            }
            if !y_range.contains(&end.y) {
                end.y = center.y - delta.y;
            }
            // A reflected handle near the toolbar can land on another axis.
            // Fan it out into free space and use the same location for picking.
            let overlaps = |p: Vec2| result.iter().any(|g: &Grip| g.end.distance_squared(p) < 27.0 * 27.0);
            if overlaps(end) {
                for turn in 1..12 {
                    let candidate = center + Vec2::from_angle(turn as f32 * std::f32::consts::FRAC_PI_6).rotate(delta);
                    if x_range.contains(&candidate.x) && y_range.contains(&candidate.y) && !overlaps(candidate) {
                        end = candidate;
                        break;
                    }
                }
            }
            result.push(Grip { origin: center, end, target, axis });
        };
        if matches!(target, Target::Joint(..)) {
            insert(Vec2::new(side * 50., 0.), None);
        } else {
            insert(Vec2::new(side * 49., -49.), None);
            if axes {
                insert(Vec2::new(side * 62., 0.), Some(0));
                insert(Vec2::new(0., -62.), Some(1));
                insert(Vec2::new(side * 49., 49.), Some(2));
            }
        }
    };
    if let Some(id) = state.selected_attachment {
        let Some(att) = bp.attachments.iter().find(|a| a.id == id) else { return result };
        if att.limb_chain.is_some() {
            let limb = pose
                .limbs
                .iter()
                .filter(|l| l.attachment_id == id)
                .min_by_key(|l| l.mirrored != state.selected_mirrored);
            if let Some(limb) = limb {
                add(limb.joints[0], Target::Part(id), false);
                for (j, &p) in limb.joints.iter().enumerate() {
                    add(p, Target::Joint(id, j), false);
                }
            }
        } else {
            let point = if matches!(att.anchor, AttachmentAnchor::LimbJoint { .. }) {
                resolve_limb_joint_points(bp, pose, &att.anchor, att.symmetry)
                    .into_iter()
                    .min_by_key(|p| p.mirrored != state.selected_mirrored)
                    .map(|p| p.position)
            } else {
                sdf.resolve_anchor_scaled(&att.anchor, att.symmetry, att.scale)
                    .into_iter()
                    .min_by_key(|p| p.mirrored != state.selected_mirrored)
                    .map(|p| p.position)
            };
            if let Some(p) = point {
                add(p, Target::Part(id), true);
            }
        }
    } else if let (Some(index), BodyCore::SdfSpine { nodes, .. }) = (state.selected_node, &bp.core) {
        if let Some(node) = nodes.get(index) {
            add(node.position, Target::Node(index), true);
        }
    }
    result
}

pub(super) fn hit(grips: &[Grip], cursor: Vec2) -> Option<Grip> {
    grips
        .iter()
        .copied()
        .filter(|g| g.end.distance_squared(cursor) <= 13. * 13.)
        .min_by(|a, b| a.end.distance_squared(cursor).total_cmp(&b.end.distance_squared(cursor)))
}

pub(super) fn joint_hit(grips: &[Grip], cursor: Vec2) -> Option<usize> {
    grips
        .iter()
        .filter_map(|g| {
            let Target::Joint(_, joint) = g.target else { return None };
            let distance = g.origin.distance_squared(cursor);
            (joint != 0 && distance <= 12.0 * 12.0).then_some((joint, distance))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(joint, _)| joint)
}

// Draw on a camera-facing plane so a grip remains visible outside or
// inside the silhouette, with the same click radius at any zoom.
pub(super) fn draw(
    grips: &[Grip],
    gizmos: &mut Gizmos,
    camera: &Camera,
    view: &GlobalTransform,
    cursor: Option<Vec2>,
    drag: Option<&ScaleDrag>,
) {
    let point = |p| {
        let ray = camera.viewport_to_world(view, p).ok()?;
        Some(ray.get_point(0.45 / ray.direction.dot(*view.forward())))
    };
    for &grip in grips {
        let active = drag.is_some_and(|d| d.grip.target == grip.target && d.grip.axis == grip.axis);
        let hover = cursor.is_some_and(|p| p.distance_squared(grip.end) < 13. * 13.);
        let col = if hover || active { Color::WHITE } else { grip.color() };
        let d = grip.direction();
        let end = if let (true, Some(drag), Some(p)) = (active, drag, cursor) {
            drag.grip.end + d * (p - drag.start).dot(d)
        } else {
            grip.end
        };
        let (Some(a), Some(b), Some(edge)) = (point(grip.origin + d * 13.), point(end), point(end + Vec2::X)) else {
            continue;
        };
        let px = edge.distance(b);
        let iso = Isometry3d::new(b, view.rotation());
        if let Target::Joint(_, joint) = grip.target {
            if joint > 0 {
                let over = cursor.is_some_and(|p| p.distance_squared(grip.origin) <= 12. * 12.);
                let orange = if over { Color::WHITE } else { Color::srgb(1.0, 0.60, 0.12) };
                if let Some(center) = point(grip.origin) {
                    let ring = Isometry3d::new(center, view.rotation());
                    gizmos.circle(ring, 9. * px, Color::srgb(0.16, 0.08, 0.025));
                    gizmos.circle(ring, 7. * px, orange);
                    gizmos.circle(ring, 2. * px, orange);
                }
            }
        }
        gizmos.line(a, b, col);
        for r in [8., 10.] {
            gizmos.circle(iso, r * px, col);
        }
        gizmos.circle(iso, 12. * px, Color::srgb(0.055, 0.075, 0.10));
        let v = view.rotation() * Vec3::new(d.x, -d.y, 0.) * px;
        let w = view.forward().cross(v);
        gizmos.line(b - v * 6., b + v * 6., col);
        for side in [-1., 1.] {
            let tip = b + v * (6. * side);
            gizmos.line(tip, tip - v * (3. * side) + w * 3., col);
            gizmos.line(tip, tip - v * (3. * side) - w * 3., col);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_from_pressed_size_with_one_undo_per_drag() {
        let original = CreatureBlueprint::preset_biped();
        let grip = |target, axis| Grip { origin: Vec2::ZERO, end: Vec2::X * 60., target, axis };
        for control in [
            grip(Target::Node(2), None),
            grip(Target::Node(2), Some(0)),
            grip(Target::Part(1), Some(1)),
            grip(Target::Part(2), Some(2)),
            grip(Target::Part(4), None),
            grip(Target::Joint(4, 0), None),
            grip(Target::Joint(4, 1), None),
            grip(Target::Joint(4, 2), None),
        ] {
            let mut bp = original.clone();
            let mut history = StudioHistory::default();
            let start = control.end;
            let mut drag = ScaleDrag::begin(hit(&[control], start).unwrap(), start, &bp);
            assert!(drag.update(start + Vec2::X, &mut history, &mut bp).is_none());
            assert!(history.undo_stack.is_empty());
            for dx in [12., 24., 48., 82.] {
                drag.update(start + Vec2::X * dx, &mut history, &mut bp).unwrap();
            }
            let mut once = original.clone();
            control.apply(&original, &mut once, 2.).unwrap();
            assert_eq!(bp, once);
            assert_ne!(bp, original);
            bp.validate().unwrap();
            let restored = history.undo(bp.clone()).unwrap();
            assert_eq!(restored, original);
            assert!(history.undo_stack.is_empty());
            assert_eq!(history.redo(restored).unwrap(), bp);
        }
    }

    #[test]
    fn viewport_mouse_down_motion_release_resizes_the_selected_shoulder() {
        // A standalone ECS world has no window backend or desktop input.
        let mut app = App::new();
        app.add_plugins(bevy::app::TaskPoolPlugin::default());
        app.add_plugins(FerracottaEditorPlugin::default());
        let world = app.world_mut();
        world.init_resource::<Assets<Mesh>>();
        world.init_resource::<ButtonInput<MouseButton>>();
        world.init_resource::<ButtonInput<KeyCode>>();
        world.insert_resource(CreaturePartRegistry::starter());
        world.resource_mut::<StudioState>().selected_attachment = Some(4);
        let bp = CreatureBlueprint::preset_biped();
        let pose = solve_creature_pose(&bp, AnimationActivity::Idle, 0.0, 0.75, 0.0);
        let driver = CreatureAnimationDriver::default();
        let visual = crate::runtime::visual_transform(&driver, &pose);
        let mut camera = Camera::default();
        camera.computed.target_info =
            Some(bevy::camera::RenderTargetInfo { physical_size: UVec2::new(1280, 760), scale_factor: 1.0 });
        camera.computed.clip_from_view = bevy::math::proj::perspective_infinite_reverse(0.8, 1280. / 760., 0.1);
        let view = GlobalTransform::from(Transform::from_xyz(0., 0.7, -3.).looking_at(Vec3::Y * 0.7, Vec3::Y));
        let handles =
            grips(world.resource::<StudioState>(), &bp, &pose, &SpineSdf::from_blueprint(&bp), &visual, &camera, &view);
        let shoulder = handles.into_iter().find(|g| g.target == Target::Joint(4, 0)).unwrap();
        let window = world.spawn(Window { resolution: (1280, 760).into(), ..default() }).id();
        world.spawn((camera, view, StudioCamera));
        let creature = world.spawn((StudioCreatureRoot, CreatureBlueprintComponent::new(bp.clone()), driver)).id();
        let system = world.register_system(handle_viewport_sculpt_and_snap);
        for (distance, pressed) in [(0., true), (20., true), (38., true), (38., false), (65., false)] {
            world
                .get_mut::<Window>(window)
                .unwrap()
                .set_cursor_position(Some(shoulder.end + distance * shoulder.direction()));
            let mut buttons = world.resource_mut::<ButtonInput<MouseButton>>();
            buttons.clear();
            if pressed {
                buttons.press(MouseButton::Left);
            } else {
                buttons.release(MouseButton::Left);
            }
            world.run_system(system).unwrap();
        }
        let edited = &world.get::<CreatureBlueprintComponent>(creature).unwrap().blueprint;
        // Projecting a pixel coordinate onto a diagonal handle rounds at
        // f32 precision. Check the gesture in pixels and everything else exactly.
        let arm = bp.attachments.iter().position(|a| a.id == 4).unwrap();
        let actual = edited.attachments[arm].limb_chain.as_ref().unwrap().segments[0].start_radius;
        let mut expected = bp;
        let radius = &mut expected.attachments[arm].limb_chain.as_mut().unwrap().segments[0].start_radius;
        let pixels = 82. * (actual / *radius).log2();
        assert!((pixels - 38.).abs() < 0.001, "projected drag was {pixels} px");
        *radius = actual;
        assert_eq!(edited, &expected);
        assert_eq!(world.resource::<StudioHistory>().undo_stack.len(), 1);
        assert!(world.resource::<StudioState>().scale_drag.is_none());
    }

    #[test]
    fn shoulder_resize_changes_both_sides_without_lengthening_the_arm() {
        let original = CreatureBlueprint::preset_biped();
        let mut bp = original.clone();
        let grip = Grip { origin: Vec2::ZERO, end: Vec2::X, target: Target::Joint(4, 0), axis: None };
        grip.apply(&original, &mut bp, 1.4).unwrap();
        let arm_length = |bp: &CreatureBlueprint| {
            bp.attachments.iter().find(|a| a.id == 4).unwrap().limb_chain.as_ref().unwrap().total_length()
        };
        assert_eq!(arm_length(&bp), arm_length(&original));
        let before = SpineSdf::from_blueprint(&original);
        let after = SpineSdf::from_blueprint(&bp);
        let pose = solve_creature_pose(&original, AnimationActivity::Idle, 0., 0., 0.);
        for arm in pose.limbs.iter().filter(|l| l.attachment_id == 4) {
            let mut probe = arm.joints[0];
            probe[0] += probe[0].signum() * 0.12;
            assert!(after.eval(probe) < before.eval(probe) - 0.02);
            let cap = before.nearest_surface(probe);
            assert_eq!(shoulder_at(&original, &pose, cap), Some((4, arm.mirrored)));
        }
    }
}
