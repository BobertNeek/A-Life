//! Direct manipulation and snap targets use the same posed joint centres.
use super::*;
use ferracotta_core::{PartRole, SolvedCreaturePose, SolvedLimbPose};

#[derive(Debug, Clone)]
pub struct DraggingLimbJoint {
    pub attachment_id: u32,
    pub mirrored: bool,
    pub joint_index: usize,
    start: Vec2,
    pub(super) height: f32,
    before: ModularAttachment,
    pose: SolvedLimbPose,
    x_step: Vec3,
    y_step: Vec3,
    changed: bool,
}

impl DraggingLimbJoint {
    fn begin(
        part: &ModularAttachment,
        pose: &SolvedLimbPose,
        joint_index: usize,
        cursor: Vec2,
        visual: &Transform,
        camera: &Camera,
        view: &GlobalTransform,
    ) -> Option<Self> {
        // Fix the drag plane at the grabbed joint, even when changing leg
        // length causes the entire creature to be regrounded.
        let (x_step, y_step) =
            gizmo::drag_steps(camera, view, visual, Vec3::from_array(pose.joints[joint_index]), cursor)?;
        Some(Self {
            attachment_id: part.id,
            mirrored: pose.mirrored,
            joint_index,
            start: cursor,
            height: visual.translation.y,
            before: part.clone(),
            pose: pose.clone(),
            x_step,
            y_step,
            changed: false,
        })
    }

    pub(super) fn update(
        &mut self,
        cursor: Vec2,
        comp: &mut CreatureBlueprintComponent,
        history: &mut StudioHistory,
    ) -> Result<(), &'static str> {
        let pixels = cursor - self.start;
        if !self.changed && pixels.length_squared() < 9. {
            return Ok(());
        }
        let delta = self.x_step * pixels.x + self.y_step * pixels.y;
        let next = self.before.with_joint_offset(&self.pose, self.joint_index, delta.to_array())?;
        let i = comp
            .blueprint
            .attachments
            .iter()
            .position(|a| a.id == self.attachment_id)
            .ok_or("This limb is no longer attached")?;
        if comp.blueprint.attachments[i] != next {
            if !self.changed {
                history.push(comp.blueprint.clone());
                self.changed = true;
            }
            comp.blueprint.attachments[i] = next;
            comp.mark_dirty();
        }
        Ok(())
    }
}

/// Pause breathing and turntable motion only if the editor started the pause.
pub(super) fn hold_pose(
    state: Res<StudioState>,
    mut subjects: Query<(Entity, &mut CreatureAnimationDriver), With<StudioCreatureRoot>>,
    mut resume: Local<Option<Entity>>,
) {
    let Ok((id, mut driver)) = subjects.single_mut() else { return };
    if state.dragging_limb_joint.is_some() {
        if !driver.paused {
            driver.paused = true;
            *resume = Some(id);
        }
    } else if resume.take() == Some(id) {
        driver.paused = false;
    }
}

/// Keep the torso under the pointer while moving a joint or trying a
/// different limb. The stand follows the posed surface during this hold.
/// Drive restores the studio parent on release.
pub(super) fn hold_height(
    state: Res<StudioState>,
    mut subjects: Query<(&crate::CreatureVisualRig, &mut Transform), With<StudioCreatureRoot>>,
    transforms: Query<&Transform, Without<StudioCreatureRoot>>,
) {
    let height = state
        .dragging_limb_joint
        .as_ref()
        .map(|d| d.height)
        .or_else(|| state.tools.placement.as_ref().map(|(_, y)| *y));
    let Some(height) = height else { return };
    let Ok((rig, mut parent)) = subjects.single_mut() else { return };
    if let Ok(child) = transforms.get(rig.root) {
        parent.translation.y = height - child.translation.y;
    }
}

fn hint(limb: &SolvedLimbPose, joint: usize) -> &'static str {
    if joint == 0 {
        return "Drag the socket to move the whole limb • S to resize";
    }
    let tip = joint + 1 == limb.joints.len();
    match (limb.role, tip) {
        (PartRole::ManipulatorLimb, true) => "Drag hand • Wheel to resize the hand",
        (PartRole::LocomotionLimb, true) => "Drag foot • Wheel to resize the foot",
        (PartRole::ManipulatorLimb, false) => "Drag elbow • The hand stays put",
        (PartRole::LocomotionLimb, false) => "Drag knee • The foot stays put",
        (_, true) => "Drag tip • Wheel to resize",
        _ => "Drag joint • Wheel to adjust thickness",
    }
}

pub(super) fn limb(pose: &SolvedCreaturePose, id: u32, mirrored: bool) -> Option<&SolvedLimbPose> {
    pose.limbs.iter().filter(|l| l.attachment_id == id).min_by_key(|l| l.mirrored != mirrored)
}

pub(super) struct Handles<'a> {
    pub camera: &'a Camera,
    pub view: &'a GlobalTransform,
    pub visual: &'a Transform,
    pub pose: &'a SolvedCreaturePose,
}

impl Handles<'_> {
    fn center(&self, joint: [f32; 3]) -> Option<Vec2> {
        self.camera.world_to_viewport(self.view, self.visual.transform_point(Vec3::from_array(joint))).ok()
    }

    fn scale(&self) -> f32 {
        self.camera.logical_viewport_size().map_or(1., |s| ui::scale(s).clamp(0.84, 1.65))
    }

    pub(super) fn nearest(&self, l: &SolvedLimbPose, p: Vec2) -> Option<usize> {
        let radius = 16. * self.scale();
        l.joints
            .iter()
            .enumerate()
            .filter_map(|(i, &j)| {
                let d = self.center(j)?.distance(p);
                (d <= radius).then_some((i, d))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    }

    /// A selected handle may sit over the torso. For a fresh pick only the
    /// visible surface can start a drag, so the far leg cannot intercept it.
    pub fn selected(&self, state: &StudioState, cursor: Vec2) -> Option<(u32, bool, usize)> {
        let id = state.selected_attachment?;
        let l = limb(self.pose, id, state.selected_mirrored)?;
        self.nearest(l, cursor).map(|i| (id, l.mirrored, i))
    }

    pub fn interact(
        &self,
        target: (u32, bool, usize),
        cursor: Vec2,
        state: &mut StudioState,
        bp: &CreatureBlueprint,
        press: bool,
        ctrl: bool,
    ) {
        let (id, mirrored, i) = target;
        let Some(l) = limb(self.pose, id, mirrored) else { return };
        let Some(a) = bp.attachments.iter().find(|a| a.id == id) else { return };
        state.hovered_node = None;
        state.hovered_attachment = Some(id);
        state.tools.hover_joint = Some(target);
        state.tools.help = Some(hint(l, i));
        if press {
            state.selected_attachment = Some(id);
            state.selected_mirrored = mirrored;
            state.selected_node = None;
            if ctrl {
                state.tools.section = Some(topology::Section { id, index: i, start: cursor });
            } else if i == 0 {
                state.dragging_attachment = Some(id);
                state.tools.copy_on_move = false;
            } else {
                state.dragging_limb_joint =
                    DraggingLimbJoint::begin(a, l, i, cursor, self.visual, self.camera, self.view);
            }
        }
    }

    pub fn draw(&self, state: &StudioState, g: &mut Gizmos<game::Guides>) {
        if !matches!(state.tools.edit, Tool::Move | Tool::Body) || state.placing_part_id.is_some() {
            return;
        }
        let active = state
            .dragging_limb_joint
            .as_ref()
            .map(|d| (d.attachment_id, d.mirrored, d.joint_index))
            .or(state.tools.hover_joint);
        let target =
            active.map(|(id, m, _)| (id, m)).or(state.selected_attachment.map(|id| (id, state.selected_mirrored)));
        let Some(l) = target.and_then(|(id, m)| limb(self.pose, id, m)) else { return };
        let at = |p| gizmo::plane(self.camera, self.view, p);
        let dark = Color::srgb(0.075, 0.038, 0.04);
        let gold = Color::srgb(1., 0.67, 0.17);
        let mint = Color::srgb(0.30, 1., 0.77);
        let s = self.scale();
        for pair in l.joints.windows(2) {
            if let (Some(a), Some(b)) = (self.center(pair[0]), self.center(pair[1])) {
                let side = (b - a).normalize_or(Vec2::X).perp() * s;
                for (offset, c) in [(-1., dark), (1., dark), (0., gold)] {
                    if let (Some(start), Some(end)) = (at(a + side * offset), at(b + side * offset)) {
                        g.line(start, end, c);
                    }
                }
            }
        }
        for (i, &j) in l.joints.iter().enumerate() {
            let Some(p) = self.center(j) else { continue };
            let (Some(center), Some(edge)) = (at(p), at(p + Vec2::X * s)) else { continue };
            let unit = center.distance(edge);
            let iso = Isometry3d::new(center, self.view.rotation());
            let hot = active.is_some_and(|(_, _, k)| k == i);
            let tip = i + 1 == l.joints.len();
            let col = if hot {
                Color::WHITE
            } else if tip {
                mint
            } else {
                gold
            };
            let r = if i == 0 {
                7.5
            } else if tip {
                12.
            } else {
                10.
            };
            for (radius, color) in [(r + 1.5, dark), (r, col), (r - 1.5, col), (r - 3., dark)] {
                g.circle(iso, radius * unit, color);
            }
            if tip {
                for axis in [Vec2::X, Vec2::Y] {
                    if let (Some(a), Some(b)) = (at(p - axis * 5. * s), at(p + axis * 5. * s)) {
                        g.line(a, b, col);
                    }
                }
            } else {
                g.circle(iso, 2. * unit, col);
            }
        }
    }
}

impl Handles<'_> {
    fn sockets(&self, desc: &ferracotta_core::PartDescriptor) -> impl Iterator<Item = (&SolvedLimbPose, Vec2)> {
        let role = topology::tip_for(desc).map(|_| {
            if desc.default_role == PartRole::ManipulatorLimb {
                PartRole::ManipulatorLimb
            } else {
                PartRole::LocomotionLimb
            }
        });
        self.pose.limbs.iter().filter_map(move |l| {
            if Some(l.role) != role {
                return None;
            }
            Some((l, self.center(*l.joints.last()?)?))
        })
    }

    pub fn snap(&self, desc: &ferracotta_core::PartDescriptor, cursor: Vec2) -> Option<HoverSnapTarget> {
        let s = self.scale();
        let depth = |l: &SolvedLimbPose| {
            let tip = Vec3::from_array(*l.joints.last()?);
            let d = (self.visual.transform_point(tip) - self.view.translation()).dot(*self.view.forward());
            d.is_finite().then_some(d)
        };
        let near: Vec<_> =
            self.sockets(desc).map(|(l, p)| (l, p.distance(cursor))).filter(|&(_, d)| d <= s * 26.).collect();
        let best = near.iter().map(|&(_, d)| d).min_by(f32::total_cmp)?;
        // Left and right sockets overlap in side views. Prefer the one in
        // front instead of snapping onto the occluded far limb.
        let (limb, _) = near.into_iter().filter(|&(_, d)| d <= best + s * 10.).min_by(|a, b| {
            let (da, db) = (depth(a.0).unwrap_or(f32::MAX), depth(b.0).unwrap_or(f32::MAX));
            da.total_cmp(&db).then(a.1.total_cmp(&b.1))
        })?;
        let seg = limb.joints.len().checked_sub(2)?;
        let tip = *limb.joints.last()?;
        let normal = math::normalize_or(math::sub(tip, limb.joints[seg]), [0., 0., -1.]);
        Some(HoverSnapTarget::Limb {
            parent_attachment_id: limb.attachment_id,
            segment_index: seg as u8,
            t: 1.,
            position: tip,
            normal,
            parent_mirrored: limb.mirrored,
        })
    }

    // Unoccupied matching wrists and ankles are targets. Once the part
    // snaps, the renderer shows the actual replacement instead of guides.
    pub fn draw_sockets(&self, desc: &ferracotta_core::PartDescriptor, g: &mut Gizmos<game::Guides>) {
        let s = self.scale();
        for (_, p) in self.sockets(desc) {
            let at = |pos| gizmo::plane(self.camera, self.view, pos);
            let (Some(center), Some(edge)) = (at(p), at(p + Vec2::X * s)) else { continue };
            let unit = center.distance(edge);
            let iso = Isometry3d::new(center, self.view.rotation());
            let c = Color::srgb(1., 0.75, 0.36);
            let dark = Color::srgb(0.075, 0.04, 0.03);
            for (rad, col) in [(14.5, dark), (13., c), (11.5, c), (10., dark), (3., c)] {
                g.circle(iso, rad * unit, col);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::editor::tests::{pointer, pointer_fixture, wheel};

    fn handle_at(w: &mut World, actor: Entity, role: PartRole, joint: usize, side: bool) -> (u32, Vec2) {
        let bp = &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint;
        let d = w.get::<CreatureAnimationDriver>(actor).unwrap();
        let pose = solve_creature_pose(bp, d.activity, d.time_sec, d.speed, d.ground_y);
        let mut visual = crate::runtime::visual_transform(d, &pose);
        if let Some(drag) = &w.resource::<StudioState>().dragging_limb_joint {
            visual.translation.y = drag.height;
        }
        let limb = pose.limbs.iter().find(|l| l.role == role && l.mirrored == side).unwrap();
        let (camera, view) = w.query_filtered::<(&Camera, &GlobalTransform), With<StudioCamera>>().single(w).unwrap();
        let handles = Handles { camera, view, visual: &visual, pose: &pose };
        (limb.attachment_id, handles.center(limb.joints[joint]).unwrap())
    }

    #[test]
    fn grab_real_joint_pixels_without_a_prior_selection_then_undo() {
        for role in [PartRole::ManipulatorLimb, PartRole::LocomotionLimb] {
            for i in [2, 1] {
                for side in [false, true] {
                    let (mut app, win, actor, _) = pointer_fixture();
                    let w = app.world_mut();
                    w.resource_mut::<StudioState>().select_tool(Tool::Body);
                    let sys = w.register_system(handle_viewport_sculpt_and_snap);
                    let (id, origin) = handle_at(w, actor, role, i, side);
                    let before = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
                    let delta = Vec2::new(if side { 19. } else { -19. }, -8.);
                    pointer(w, win, origin, true);
                    w.run_system(sys).unwrap();
                    let grab = w
                        .resource::<StudioState>()
                        .dragging_limb_joint
                        .as_ref()
                        .unwrap_or_else(|| panic!("missing {role:?} {i} side {side} at {origin:?}"));
                    assert_eq!((grab.attachment_id, grab.mirrored, grab.joint_index), (id, side, i));
                    for (d, down) in [(0.4, true), (0.75, true), (1., false)] {
                        pointer(w, win, origin + delta * d, down);
                        w.run_system(sys).unwrap();
                        if down {
                            let (_, at) = handle_at(w, actor, role, i, side);
                            assert!(at.distance(origin + delta * d) < 0.05, "{role:?} {i} missed cursor at {at:?}");
                        }
                    }
                    let edited = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
                    edited.validate().unwrap();
                    let after = solve_creature_pose(&edited, AnimationActivity::Idle, 0., 0., 0.);
                    let start = solve_creature_pose(&before, AnimationActivity::Idle, 0., 0., 0.);
                    let (a, b) = (limb(&start, id, side).unwrap(), limb(&after, id, side).unwrap());
                    assert!(math::distance(a.joints[i], b.joints[i]) > 0.025);
                    assert!(math::distance(a.joints[3 - i], b.joints[3 - i]) < 1e-5);
                    let mut history = w.resource_mut::<StudioHistory>();
                    assert_eq!(history.undo_stack.len(), 1);
                    assert_eq!(history.undo(edited.clone()).unwrap(), before);
                    assert_eq!(history.redo(before).unwrap(), edited);
                }
            }
        }
    }

    #[test]
    fn a_drag_holds_the_pose_and_respects_an_existing_pause() {
        let (mut app, win, actor, _) = pointer_fixture();
        let w = app.world_mut();
        w.resource_mut::<StudioState>().select_tool(Tool::Body);
        let pick = w.register_system(handle_viewport_sculpt_and_snap);
        let hold = w.register_system(hold_pose);
        let (_, origin) = handle_at(w, actor, PartRole::LocomotionLimb, 2, false);
        for paused in [true, false] {
            w.get_mut::<CreatureAnimationDriver>(actor).unwrap().paused = paused;
            pointer(w, win, origin, true);
            w.run_system(pick).unwrap();
            w.run_system(hold).unwrap();
            assert!(w.get::<CreatureAnimationDriver>(actor).unwrap().paused);
            pointer(w, win, origin, false);
            w.run_system(pick).unwrap();
            w.run_system(hold).unwrap();
            assert_eq!(w.get::<CreatureAnimationDriver>(actor).unwrap().paused, paused);
            assert!(w.resource::<StudioHistory>().undo_stack.is_empty());
        }
    }

    #[test]
    fn drop_near_a_mirrored_ankle_replaces_one_tip_when_symmetry_is_off() {
        let (mut app, win, actor, _) = pointer_fixture();
        let w = app.world_mut();
        w.init_resource::<Messages<MouseMotion>>();
        w.init_resource::<Messages<MouseWheel>>();
        let sys = w.register_system(placement::adjust.pipe(handle_viewport_sculpt_and_snap));
        let (id, p) = handle_at(w, actor, PartRole::LocomotionLimb, 2, true);
        let before = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
        let mut state = w.resource_mut::<StudioState>();
        state.placing_part_id = Some("foot-pad".into());
        state.tools.pair = false;
        state.tools.palette_start = Some(Vec2::splat(75.));
        let near = p + Vec2::new(18., 9.);
        pointer(w, win, near, true);
        w.run_system(sys).unwrap();
        assert!(matches!(w.resource::<StudioState>().hover_snap,Some(HoverSnapTarget::Limb {
            parent_attachment_id, parent_mirrored:true, ..
        }) if parent_attachment_id==id));
        assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint, before);
        w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Middle);
        w.write_message(MouseMotion { delta: Vec2::new(20., -10.) });
        w.write_message(wheel(win, bevy::input::mouse::MouseScrollUnit::Line, 3.));
        w.run_system(sys).unwrap();
        w.resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Middle);
        let preview = w.resource::<StudioState>().tools.placement.as_ref().unwrap().0.clone();
        pointer(w, win, near, false);
        w.run_system(sys).unwrap();
        let edited = &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint;
        assert_eq!(edited, preview.as_ref());
        edited.validate().unwrap();
        let leg = edited.attachments.iter().find(|p| p.design.tip_transform.is_some()).unwrap();
        let original = before.attachments.iter().find(|p| p.id == id).unwrap();
        assert_eq!(leg.scale, original.scale);
        assert_eq!(leg.rotation_xyz, original.rotation_xyz);
        let tip = leg.design.tip_transform.unwrap();
        assert!((tip.scale - 0.3f32.exp()).abs() < 1e-5);
        assert!((tip.yaw - 0.2).abs() < 1e-5 && (tip.pitch + 0.1).abs() < 1e-5);
        assert_eq!(
            edited
                .attachments
                .iter()
                .filter(|a| a.limb_chain.as_ref().is_some_and(|c| c.end_effector == EndEffectorKind::Pad))
                .count(),
            1
        );
        assert_eq!(
            edited.attachments.iter().find(|a| a.id == id).unwrap().limb_chain,
            before.attachments.iter().find(|a| a.id == id).unwrap().limb_chain
        );
    }
}
