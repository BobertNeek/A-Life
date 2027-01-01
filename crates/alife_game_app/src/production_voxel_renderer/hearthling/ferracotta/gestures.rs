//! Additive presentation only. Authored walk, blink and signal bindings stay on the driver.
use super::*;
use bevy_ferracotta::ferracotta_core::{PartRole, SolvedCreaturePose};
use std::f32::consts::PI;

pub(super) fn eye_joint(bp: &CreatureBlueprint) -> Option<usize> {
    use bevy_ferracotta::ferracotta_core::{AttachmentAnchor, BodyCore};
    if bp.design.rig.is_some() {
        return None;
    }
    let BodyCore::SdfSpine { nodes, .. } = &bp.core else { return None };
    let last = nodes.len().checked_sub(1)?;
    let mut eyes = bp.attachments.iter().filter(|a| a.role == PartRole::VisionOrgan);
    let anchor = |eye: &bevy_ferracotta::ferracotta_core::ModularAttachment| {
        let mut at = eye;
        // A Studio face can be a separate sculpt with eyes on its surface.
        // Walk to the same root socket used by the runtime skinning weights.
        for _ in 0..bp.attachments.len() {
            match at.anchor {
                AttachmentAnchor::Cage { u, .. } => return Some((u * last as f32).round() as usize),
                AttachmentAnchor::SdfSurface { spine_segment, t, .. } => {
                    return Some(spine_segment as usize + usize::from(t >= 0.5))
                }
                AttachmentAnchor::PartSurface { parent_attachment_id, .. } => {
                    at = bp.attachments.iter().find(|p| p.id == parent_attachment_id)?;
                }
                _ => return None,
            }
        }
        None
    };
    let joint = anchor(eyes.next()?)?;
    (last >= 2 && joint <= last && eyes.all(|a| anchor(a) == Some(joint))).then_some(joint)
}

fn ease(t: f32) -> f32 {
    let u = t.clamp(0., 1.);
    u * u * (3. - 2. * u)
}

// Ingestion can be atomic in the world. Animate the follow-through only after
// a sealed receipt. Two diminishing chews let the jaw settle before release.
pub(super) fn bite(remaining: f32) -> (f32, f32) {
    let t = (1. - remaining / INGESTION_FEEDBACK_SECONDS).clamp(0., 1.);
    let lift = ease(t / 0.42) * ease((1. - t) / 0.27);
    let chew = ((t - 0.30) / 0.65).clamp(0., 1.);
    (lift, (2. * PI * chew).sin().powi(2) * (1. - 0.46 * chew) * lift)
}

// Use a shoulder-relative arc in model space. Never assume bone indices,
// symmetry, absolute metres or even the presence of hands.
fn reach(pose: &SolvedCreaturePose, lift: f32, extent: f32) -> Option<Vec3> {
    let arm = pose
        .limbs
        .iter()
        .filter(|l| l.role == PartRole::ManipulatorLimb && l.joints.len() >= 2)
        .max_by(|a, b| a.joints[0][0].total_cmp(&b.joints[0][0]))?;
    let origin = Vec3::from(arm.joints[0]);
    let radius: f32 = arm.joints.windows(2).map(|p| Vec3::from(p[0]).distance(Vec3::from(p[1]))).sum();
    if !radius.is_finite() || radius < 0.001 {
        return None;
    }
    let side = origin.x.signum();
    let low = Vec3::new(0.22 * side, -0.89, -0.29);
    let high = Vec3::new((-origin.x / radius).clamp(-0.48, 0.48), 0.26, -0.65);
    let arc = low.lerp(high, lift) - Vec3::Z * (0.26 * (PI * lift).sin());
    Some(origin + radius * low.lerp(arc, extent).clamp_length_max(0.97))
}

pub(super) fn apply(v: &HearthlingVisual, d: &mut Driver, pose: Option<&SolvedCreaturePose>, led: bool) {
    if d.activity == AnimationActivity::Sleeping || v.body_language.carried_by_hand {
        return;
    }
    d.gaze.x = v.motion.gaze();
    if led {
        return;
    }
    let (lift, chew) = bite(v.feedback.ingestion_remaining);
    let t = (1. - v.feedback.ingestion_remaining / INGESTION_FEEDBACK_SECONDS).clamp(0., 1.);
    let reach_weight = if v.carrying { 1. } else { ease(t / 0.12) * ease((1. - t) / 0.16) };
    if reach_weight > 0. && d.activity != AnimationActivity::Signaling {
        d.target = pose.and_then(|p| reach(p, if v.carrying { lift.max(0.48) } else { lift }, reach_weight));
        d.grip = if v.carrying { 1. } else { ease(t / 0.24) * ease((1. - t) / 0.26) };
        d.gaze.y = -reach_weight * (0.85 - 0.52 * lift);
    }
    let fb = &v.feedback;
    let touch = (PI * (fb.care_remaining / CARE_FEEDBACK_SECONDS).clamp(0., 1.)).sin();
    let flinch = fb.last_care_kind.is_some_and(|k| k.is_negative());
    let youth = match v.stage {
        "Baby" | "Child" => 1.18,
        "Elder" => 0.76,
        _ => 1.,
    };
    let intensity = youth * (1. - 0.36 * v.body_language.fatigue_intensity) * (1. + 0.18 * v.body_language.vigilance);
    let pitch =
        (0.15 * reach_weight - 0.18 * lift + 0.064 * chew + touch * if flinch { -0.17 } else { -0.056 }) * intensity;
    let roll = touch * if flinch { -0.067 } else { 0.052 + 0.035 * v.familiarity.unwrap_or(0.).clamp(0., 1.) };
    d.body_rotation *= v.motion.weight_shift() * Quat::from_euler(EulerRot::XYZ, pitch, 0., roll);
}

#[derive(Default)]
pub(super) struct Attention {
    pub(super) food: Option<(WorldEntityId, Vec3)>,
    gaze: Vec2,
    amount: f32,
    extension: f32,
}

fn aim(root: &Transform, at: Vec3, distance: f32) -> Option<(f32, Vec2)> {
    let local = root.rotation.inverse() * (at - root.translation);
    let range = local.xz().length();
    if range > distance || local.z < 0.25 * range || local.y.abs() > distance {
        return None;
    }
    let yaw = -local.x.atan2(local.z);
    let pitch = (local.y - 0.65 * root.scale.y.abs()).atan2(range.max(0.2));
    Some((range, Vec2::new(yaw, pitch).clamp(Vec2::splat(-0.85), Vec2::splat(0.85))))
}

impl Attention {
    // Visual response only. The current snapshot decides ownership and eating.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn update(
        &mut self,
        d: &mut Driver,
        root: &Transform,
        model: &Transform,
        pose: &SolvedCreaturePose,
        hand: Option<Vec3>,
        things: impl Iterator<Item = (WorldEntityId, Vec3, bool)>,
        carrying: bool,
        owned: bool,
        dt: f32,
    ) {
        if d.paused {
            return;
        }
        let scale = root.scale.y.abs().clamp(0.55, 1.6);
        let near = things
            .filter_map(|(id, at, food)| {
                let (range, gaze) = aim(root, at, 2.6 * scale)?;
                Some((range, id, at, food, gaze))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));
        let look = hand.and_then(|at| aim(root, at, 2.8 * scale)).map(|p| p.1).or_else(|| near.map(|p| p.4));
        let blend = 1. - (-dt * 12.).exp();
        if let Some(look) = look {
            self.gaze = self.gaze.lerp(look, blend);
        }
        let notice = look.is_some() && d.target.is_none() && d.activity != AnimationActivity::Signaling;
        self.amount += (if notice { 1. } else { 0. } - self.amount) * blend;
        let weight = self.amount * (1. - d.gaze.x.abs()).max(0.) * 0.77;
        d.gaze = d.gaze.lerp(self.gaze, weight);
        if let Some((_, yaw)) = &mut d.head_turn {
            *yaw += self.gaze.x * weight * 0.31;
        }
        let mut strength = 0.;
        if carrying {
            if !owned {
                self.food = None;
                self.extension = 0.;
            }
        } else if let Some((range, id, at, true, _)) =
            near.filter(|p| p.0 < 1.55 * scale && notice && d.activity == AnimationActivity::Moving)
        {
            if self.food.is_none_or(|(old, _)| old != id) {
                self.extension = 0.;
            }
            self.food = Some((id, at));
            strength = ease((1.55 - range / scale) / 0.78);
        }
        self.extension += (strength - self.extension) * (1. - (-dt * if carrying { 8. } else { 19. }).exp());
        if self.extension < 0.005 {
            self.food = None;
            return;
        }
        let Some((_, at)) = self.food else { return };
        if !carrying && (d.target.is_some() || d.activity == AnimationActivity::Signaling) {
            return;
        }
        let transform = root.compute_affine() * model.compute_affine();
        if transform.matrix3.determinant().abs() < 1e-8 {
            return;
        }
        let local = transform.inverse().transform_point3(at);
        let Some(arm) =
            pose.limbs.iter().filter(|l| l.role == PartRole::ManipulatorLimb && l.joints.len() >= 2).min_by(|a, b| {
                Vec3::from(a.joints[0])
                    .distance_squared(local)
                    .total_cmp(&Vec3::from(b.joints[0]).distance_squared(local))
            })
        else {
            return;
        };
        let shoulder = Vec3::from(arm.joints[0]);
        let length: f32 = arm.joints.windows(2).map(|p| Vec3::from(p[0]).distance(Vec3::from(p[1]))).sum();
        if !length.is_finite() || length < 0.001 {
            return;
        }
        let rest = d.target.unwrap_or(shoulder - Vec3::Y * length * 0.91);
        let reach = shoulder + (local - shoulder).clamp_length_max(length * 0.99);
        d.target = Some(rest.lerp(reach, self.extension));
        d.body_rotation *= Quat::from_rotation_x(0.11 * self.extension);
    }
}

#[test]
fn attention_tracks_world_direction_and_rejects_objects_behind() {
    let root = Transform::from_rotation(Quat::from_rotation_y(PI / 2.));
    assert!(aim(&root, Vec3::X, 2.).is_some());
    assert!(aim(&root, -Vec3::X, 2.).is_none());
    assert!(aim(&root, Vec3::X * 3., 2.).is_none());
}

// Only move a real carried object. Atomic bites have no residual food to
// duplicate. Without a wrist, keep the ordinary body-relative placement.
#[allow(clippy::type_complexity)]
pub(super) fn hold(
    frame: Option<Res<PresentationFrames>>,
    hand: Option<Res<god_hand::HandInteraction>>,
    roots: Query<
        (&CreatureVisualMarker, &Transform, &Driver, &bevy_ferracotta::CreatureVisualRig),
        Without<live_food_projection::LiveCareObject>,
    >,
    bones: Query<&Transform, Without<live_food_projection::LiveCareObject>>,
    mut things: Query<(&live_food_projection::LiveCareObject, &mut Transform)>,
) {
    let Some(frame) = frame else { return };
    for (obj, mut tf) in &mut things {
        let Some(owner) = frame.current.object(obj.0).filter(|o| !o.consumed).and_then(|o| o.carried_by) else {
            continue;
        };
        let Some((marker, root, driver, rig)) = roots.iter().find(|(m, ..)| m.organism_id == owner) else { continue };
        if hand.as_ref().is_some_and(|h| h.leading == Some(marker.stable_id) || h.held == Some(marker.stable_id)) {
            continue;
        }
        let (Some(target), Some(pose), Ok(model)) = (driver.target, rig.last_pose.as_ref(), bones.get(rig.root)) else {
            continue;
        };
        if let Some(wrist) = pose
            .limbs
            .iter()
            .filter(|l| l.role == PartRole::ManipulatorLimb)
            .filter_map(|arm| arm.joints.last().copied().map(Vec3::from_array))
            .min_by(|a, b| a.distance_squared(target).total_cmp(&b.distance_squared(target)))
        {
            tf.translation = root.transform_point(model.transform_point(wrist));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ferracotta::ferracotta_core::SolvedLimbPose;
    #[test]
    fn gestures_preserve_studio_forms_and_authored_bindings() {
        let card = Path::new(env!("CARGO_MANIFEST_DIR")).join("../ferracotta/assets/creatures/Nova.png");
        let mut families = load(&card).unwrap().0;
        let baby = families[0].form(Form::Baby);
        assert!(eye_joint(&baby).is_some(), "eyes mounted on a sculpted face need a head joint");
        for starter in ["biped", "quadruped", "serpent", "glider"] {
            families.extend(load(Path::new(starter)).unwrap().0);
        }
        families.push(Family::new(kilnkin().clone()).unwrap());
        for family in families {
            for form in [Form::Baby, Form::AdultMale, Form::AdultFemale, Form::Pregnant, Form::Elder] {
                let bp = family.form(form);
                let original = bp.clone();
                let mut d = Driver::default();
                let mut focus = Attention::default();
                for frame in 0..12 {
                    set_stride(&mut d, &bp, frame as f32 / 12.);
                    let pose = bevy_ferracotta::ferracotta_core::ik::solve_with_skin(
                        &bp,
                        AnimationActivity::Moving,
                        d.time_sec,
                        d.speed,
                        0.,
                        0.,
                        None,
                    );
                    let target = reach(&pose, frame as f32 / 12., 1.);
                    assert!(target.is_none_or(|v| v.is_finite()));
                    assert!(pose.root_y_offset.is_finite());
                    d.activity = AnimationActivity::Moving;
                    d.target = None;
                    d.paused = false;
                    focus.update(
                        &mut d,
                        &Transform::IDENTITY,
                        &Transform::from_rotation(Quat::from_rotation_y(PI)),
                        &pose,
                        None,
                        std::iter::once((WorldEntityId(77), Vec3::new(0.15, 0.16, 0.56), true)),
                        false,
                        false,
                        1. / 30.,
                    );
                    assert_eq!(d.target.is_some(), target.is_some());
                    assert!(d.target.is_none_or(|point| point.is_finite()));
                    assert!(d.gaze.is_finite());
                    if !pose.limbs.iter().any(|l| l.role == PartRole::ManipulatorLimb) {
                        assert!(target.is_none());
                    }
                }
                assert!(bp == original);
            }
        }
    }

    #[test]
    fn reach_uses_only_a_real_arm_and_scales_with_its_form() {
        let mut p = SolvedCreaturePose {
            root_y_offset: 0.,
            root_rotation_xyz: [0.; 3],
            spine_positions: vec![],
            limbs: vec![],
        };
        assert!(reach(&p, 1., 1.).is_none());
        p.limbs.push(SolvedLimbPose {
            attachment_id: 17,
            mirrored: false,
            role: PartRole::LocomotionLimb,
            joints: vec![[0.; 3], [0., -0.2, 0.]],
        });
        assert!(reach(&p, 1., 1.).is_none());
        p.limbs[0].role = PartRole::ManipulatorLimb;
        for i in 0..=60 {
            let (lift, jaw) = bite(INGESTION_FEEDBACK_SECONDS * i as f32 / 60.);
            let point = reach(&p, lift, 1.).unwrap();
            assert!(point.length() < 0.2 && point.z < 0. && (0.0..=1.0).contains(&jaw));
        }
        assert_eq!(bite(0.), (0., 0.));
        assert_eq!(bite(INGESTION_FEEDBACK_SECONDS), (0., 0.));
    }
}
