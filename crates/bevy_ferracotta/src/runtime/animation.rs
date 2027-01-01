//! Pose updates only write transforms. Mesh assets and material handles stay
//! immutable through locomotion, including the geometry of moving hands.
use super::*;

fn expression(
    tf: &mut Transform,
    part: &ferracotta_core::ModularAttachment,
    mirrored: bool,
    driver: &CreatureAnimationDriver,
    sleep: f32,
) {
    let t = driver.time_sec;
    let side = if mirrored { -1. } else { 1. };
    if sleep > 0. {
        tf.rotation =
            Quat::from_array(ferracotta_core::ik::sleep_rotation(part, tf.translation.x, sleep)) * tf.rotation;
    }
    match part.role {
        PartRole::HearingOrgan => {
            let awake = driver.activity != AnimationActivity::Sleeping;
            let alert = matches!(
                driver.expression,
                CreatureExpression::Afraid | CreatureExpression::Pained | CreatureExpression::Curious
            );
            let drowsy =
                if awake && !alert && driver.drowsiness.is_finite() { driver.drowsiness.clamp(0.0, 1.0) } else { 0.0 };
            let yawn = if awake && !alert && driver.yawn.is_finite() { driver.yawn.clamp(0.0, 1.0) } else { 0.0 };
            let base_mood: f32 = match driver.expression {
                CreatureExpression::Afraid | CreatureExpression::Pained => 0.52,
                CreatureExpression::Tired => 0.26,
                CreatureExpression::Curious => -0.22,
                CreatureExpression::Happy => -0.10,
                _ => 0.,
            };
            let drowsy_droop = 0.30 * drowsy * (1.0 - 0.75 * yawn);
            let mood = if driver.expression == CreatureExpression::Tired {
                base_mood.max(drowsy_droop) - 0.22 * yawn
            } else {
                base_mood + drowsy_droop - 0.22 * yawn
            };
            let flick = (t * 2.15 + side * 0.73).sin().max(0.).powi(34) * (1.0 - 0.65 * drowsy);
            let relax = if driver.activity == AnimationActivity::Sleeping { 0.6 } else { 0. };
            tf.rotate_local_x(mood + relax + 0.04 * (t * 3.1).sin() + 0.16 * flick);
            tf.rotate_local_z(side * (0.04 * (t * 2.1 + side).sin() + 0.12 * flick + mood * 0.6));
        }
        PartRole::VisionOrgan => {
            let tilt = match driver.expression {
                CreatureExpression::Afraid => 0.16,
                CreatureExpression::Pained => -0.15,
                CreatureExpression::Curious => 0.06 + side * 0.08,
                CreatureExpression::Happy => 0.10,
                _ => 0.,
            };
            tf.rotate_local_z(tilt * side);
            tf.rotate_local_y(driver.gaze.x.clamp(-1., 1.) * 0.12);
            tf.rotate_local_x(driver.gaze.y.clamp(-1., 1.) * 0.08);
        }
        PartRole::WingOrFin => {
            tf.rotate_local_z(side * (t * 3.5).sin() * 0.084 * (1. - sleep));
        }
        PartRole::ChemicalSensor => tf.translation.y += 0.0018 * (t * 8.2).sin(),
        _ => {}
    }
}

fn reach(bp: &CreatureBlueprint, pose: &mut SolvedCreaturePose, driver: &CreatureAnimationDriver) {
    let Some(target) = driver.target.filter(|p| p.is_finite()) else { return };
    let Some(limb) = pose.limbs.iter_mut().filter(|l| l.role == PartRole::ManipulatorLimb).min_by(|a, b| {
        Vec3::from_array(a.joints[0])
            .distance_squared(target)
            .total_cmp(&Vec3::from_array(b.joints[0]).distance_squared(target))
    }) else {
        return;
    };
    let Some(att) = bp.attachments.iter().find(|a| a.id == limb.attachment_id) else { return };
    let Some(chain) = &att.limb_chain else { return };
    let scale = att.scale.iter().sum::<f32>() / 3.;
    let lengths: Vec<_> = chain.segments.iter().map(|s| (s.length * scale).max(0.03)).collect();
    let mut pole = chain.pole_dir;
    if limb.mirrored {
        pole[0] *= -1.;
    }
    limb.joints = ferracotta_core::solve_fabrik(limb.joints[0], &lengths, target.to_array(), pole, 6);
}

type AnimatedRoot<'a> = (
    &'a CreatureBlueprintComponent,
    &'a mut CreatureAnimationDriver,
    &'a mut CreatureVisualRig,
    Ref<'a, GlobalTransform>,
    Option<Ref<'a, CreatureGround>>,
    Option<&'a PlacementPreview>,
    Option<&'a RigPlayback>,
    Option<&'a EyelidClosure>,
);

pub(super) fn animate_creatures(
    time: Res<Time>,
    mut roots: Query<AnimatedRoot, Without<CreatureBuildError>>,
    mut transforms: Query<&mut Transform>,
) {
    let dt = time.delta_secs().min(0.08);
    for (bp, mut driver, mut rig, world, ground, preview, playback, closure) in &mut roots {
        if !driver.time_sec.is_finite() {
            driver.time_sec = 0.;
        }
        if !driver.turntable_yaw.is_finite() {
            driver.turntable_yaw = 0.;
        }
        if !driver.paused {
            driver.time_sec += dt;
            if driver.turntable_spin_rad_per_sec.is_finite() && driver.turntable_spin_rad_per_sec != 0. {
                driver.turntable_yaw =
                    (driver.turntable_yaw + driver.turntable_spin_rad_per_sec * dt).rem_euclid(std::f32::consts::TAU);
            }
        }
        let target: f32 = if driver.activity == AnimationActivity::Sleeping { 1. } else { 0. };
        // An explicit host cue can change or disappear with time paused.
        let eye_override = closure.map(|c| c.0);
        if playback.is_none()
            && rig.last_eye_override == eye_override
            && rig.sleep == target
            && rig.last_driver.as_ref() == Some(&*driver)
            && rig.had_ground == ground.is_some()
            && !ground.as_ref().is_some_and(|g| g.is_changed() || world.is_changed())
        {
            continue;
        }
        rig.since_pose += dt;
        if !driver.paused
            && rig.last_eye_override == eye_override
            && rig.since_pose < rig.tier.period()
            && rig.last_driver.as_ref().is_some_and(|d| d.activity == driver.activity && !d.paused)
        {
            continue;
        }
        // A bake may be pending. Keep posing the previous mesh only while
        // its topology matches. Otherwise hold the last whole pose.
        if bp.dirty {
            continue;
        }
        // Paused previews and newly spawned sleepers must show the complete pose.
        let step = rig.since_pose / 0.72;
        rig.sleep = if driver.paused || rig.last_driver.is_none() {
            target
        } else {
            target.clamp(rig.sleep - step, rig.sleep + step)
        };
        let sleep = rig.sleep * rig.sleep * (3. - 2. * rig.sleep);
        rig.since_pose =
            if rig.sleep != target { 0. } else { (rig.since_pose - rig.tier.period()).clamp(0., rig.tier.period()) };
        let bp = preview.map_or(&bp.blueprint, |p| p.0.as_ref());
        // Feet, keyed animation and the GPU use a single pose, even when paused.
        let rig = &mut *rig;
        let body = rig.parts.get(&PartKey::Body).and_then(|piece| piece.skin.as_ref());
        let palette = body.zip(bp.design.rig.as_deref()).map(|(skin, authored)| {
            let lids = eye_step(&driver, rig.tier, false, closure);
            skin.authored_palette(authored, &driver, playback, lids)
        });
        let mut pose = ferracotta_core::ik::solve_with_skin(
            bp,
            driver.activity,
            driver.time_sec,
            driver.speed,
            driver.ground_y,
            sleep,
            body.and_then(|skin| skin.ground.as_deref()).zip(palette.as_deref()),
        );
        if sleep == 0. {
            reach(bp, &mut pose, &driver);
        }
        let feet = if let Some(g) = ground.as_ref().filter(|_| rig.tier != RenderTier::Far && sleep == 0.) {
            ground::plant(bp, &mut pose, &driver, &world, g, &mut rig.stance)
        } else {
            rig.stance.clear();
            HashMap::new()
        };
        if let Ok(mut tf) = transforms.get_mut(rig.root) {
            let mut shown = visual_transform(&driver, &pose);
            // A captured body no longer has separate locomotion attachments.
            // Slouch and lean rotate the skinned feet as well as the spine.
            // Keep intentional body lift (carrying, bouncing) after grounding.
            if driver.body_rotation != Quat::IDENTITY && bp.attachments.is_empty() {
                let up = (shown.rotation.inverse() * Vec3::Y).to_array();
                let surface = body.and_then(|skin| skin.ground.as_deref());
                if let Some(low) = surface.zip(palette.as_deref()).and_then(|(s, p)| s.projected_minimum(up, p)) {
                    let lift = if driver.body_offset.is_finite() { driver.body_offset.y } else { 0. };
                    shown.translation.y = (driver.ground_y - low) * shown.scale.y + lift;
                }
            }
            tf.set_if_neq(shown);
        }
        let turn = driver
            .head_turn
            .filter(|(i, yaw)| palette.is_none() && *i < pose.spine_positions.len() && yaw.is_finite())
            .map(|(i, yaw)| (i, Quat::from_rotation_y(yaw.clamp(-0.32, 0.32) * (1. - sleep))));
        for (key, piece) in &rig.parts {
            if let Some(skin) = &piece.skin {
                if let PartKey::Part(id, mirrored) = *key {
                    if let Some(limb) = pose.limbs.iter().find(|l| l.attachment_id == id && l.mirrored == mirrored) {
                        skin.limb(
                            limb,
                            &driver,
                            feet.get(key).copied().unwrap_or(driver.foot_rotation),
                            &mut transforms,
                        );
                    }
                } else if matches!(key, PartKey::Body) {
                    // Welded selections already use these exact same joints.
                    if let Some(ref palette) = palette {
                        skin.authored(palette, &mut transforms);
                    } else {
                        skin.spine(&pose, turn, &mut transforms);
                        skin.pivots(&pose, &mut transforms);
                    }
                }
                continue;
            }
            let (PartKey::Part(id, mirrored) | PartKey::Jaw(id, mirrored)) = *key else { continue };
            let Some(att) = bp.attachments.iter().find(|a| a.id == id) else { continue };
            let mut tf = base_pose(piece, bp, &pose, &rig.spine, att, mirrored);
            // Match the bind-space skinning of the selected spine joint.
            // This moves eyes, lids, jaws and ornaments together even when
            // their rest pivots have been manually adjusted in Studio.
            if let (Some((index, rotation)), Some(sample)) = (turn, piece.follow) {
                if !piece.mounted {
                    if let Some(bind) = rig.spine.get(index) {
                        let weight = sample
                            .joint_indices
                            .into_iter()
                            .zip(sample.joint_weights)
                            .filter(|(i, _)| *i as usize == index)
                            .map(|(_, w)| w)
                            .sum::<f32>()
                            .clamp(0., 1.);
                        let arm = piece.rest.translation - *bind;
                        tf.translation += (rotation * arm - arm) * weight;
                        tf.rotation = Quat::IDENTITY.slerp(rotation, weight) * tf.rotation;
                    }
                }
            }
            expression(&mut tf, att, mirrored, &driver, sleep);
            if matches!(key, PartKey::Jaw(..)) {
                let t = driver.time_sec;
                let mut jaw = match driver.activity {
                    AnimationActivity::Signaling => 0.30 + 0.19 * (t * 13.0).sin(),
                    AnimationActivity::Interacting => 0.21 + 0.20 * (t * 9.6).sin(),
                    AnimationActivity::Afraid | AnimationActivity::Hurt => 0.33,
                    AnimationActivity::Moving => 0.08 + 0.16 * driver.speed.clamp(0., 1.) + 0.07 * (t * 8.5).cos(),
                    AnimationActivity::Sleeping => 0.06 + 0.05 * (t * 2.2).cos(),
                    _ => match driver.expression {
                        CreatureExpression::Happy => 0.29,
                        CreatureExpression::Hungry => 0.16 + 0.115 * (t * 5.3).sin(),
                        CreatureExpression::Afraid | CreatureExpression::Pained => 0.42,
                        _ => 0.017 * (1. + (t * 2.4).sin()),
                    },
                };
                if driver.activity != AnimationActivity::Sleeping && driver.yawn.is_finite() && driver.yawn > 0.0 {
                    jaw = jaw.max(0.56 * driver.yawn.clamp(0.0, 1.0));
                }
                apply_jaw_hinge(&mut tf, &att.part_id, jaw);
            }
            // Pieces share the visual root. Compose each ancestor's animation
            // around its posed socket, inside out, independent of map iteration order.
            // The base pose already includes limb IK and breathing.
            let mut child = att;
            let mut side = mirrored;
            while let ferracotta_core::AttachmentAnchor::PartSurface { parent_attachment_id, .. } = child.anchor {
                let Some(parent) = bp.attachments.iter().find(|a| a.id == parent_attachment_id) else { break };
                let Some(parent_piece) = rig.parts.get(&PartKey::Part(parent.id, side)).or_else(|| {
                    side = !side;
                    rig.parts.get(&PartKey::Part(parent.id, side))
                }) else {
                    break;
                }; // welded parents already follow the skin
                let base = base_pose(parent_piece, bp, &pose, &rig.spine, parent, side);
                let mut animated = base;
                expression(&mut animated, parent, side, &driver, sleep);
                if animated != base {
                    let delta = animated.rotation * base.rotation.inverse();
                    tf.translation = animated.translation + delta * (tf.translation - base.translation);
                    tf.rotation = delta * tf.rotation;
                }
                child = parent;
            }
            if let Ok(mut actual) = transforms.get_mut(piece.entity) {
                actual.set_if_neq(tf);
            }
        }
        rig.last_pose = Some(pose);
        rig.last_driver = playback.is_none().then(|| driver.clone());
        rig.last_eye_override = eye_override;
        rig.had_ground = ground.is_some();
    }
}

fn base_pose(
    piece: &Piece,
    bp: &CreatureBlueprint,
    pose: &SolvedCreaturePose,
    spine: &[Vec3],
    att: &ferracotta_core::ModularAttachment,
    mirrored: bool,
) -> Transform {
    let mut tf = piece.rest;
    if piece.mounted {
        if let Some(pt) = resolve_mounted_points(bp, pose, att).iter().find(|p| p.mirrored == mirrored) {
            tf = attachment_transform(att, pt.position, pt.normal, mirrored);
        }
    } else if let Some(sample) = piece.follow {
        for (i, w) in sample.joint_indices.into_iter().zip(sample.joint_weights) {
            if let (Some(pos), Some(rest)) = (pose.spine_positions.get(i as usize), spine.get(i as usize)) {
                tf.translation += (Vec3::from_array(*pos) - *rest) * w;
            }
        }
    }
    tf
}

fn apply_jaw_hinge(tf: &mut Transform, part_id: &str, jaw: f32) {
    let companion_muzzle = matches!(part_id, "mouth-kit" | "mouth-whisker" | "mouth-skipper");
    let angle = if companion_muzzle { jaw * 0.55 } else { jaw };
    let pivot = Vec3::new(0., -0.028, if companion_muzzle { -0.075 } else { 0.012 }) * tf.scale;
    let r = Quat::from_rotation_x(angle);
    tf.translation += tf.rotation * (pivot - r * pivot);
    tf.rotation *= r;
}
