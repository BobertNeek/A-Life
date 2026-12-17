//! Pose updates only write transforms. Mesh assets and material handles stay
//! immutable through locomotion, including the geometry of moving hands.
use super::*;

fn expression(tf: &mut Transform, role: PartRole, mirrored: bool, driver: &CreatureAnimationDriver) {
    let t = driver.time_sec;
    let side = if mirrored { -1. } else { 1. };
    match role {
        PartRole::HearingOrgan => {
            let mood = match driver.expression {
                CreatureExpression::Afraid | CreatureExpression::Pained => 0.52,
                CreatureExpression::Tired => 0.26,
                CreatureExpression::Curious => -0.22,
                CreatureExpression::Happy => -0.10,
                _ => 0.,
            };
            let flick = (t * 2.15 + side * 0.73).sin().max(0.).powi(34);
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
        PartRole::WingOrFin => tf.rotate_local_z(side * (t * 3.5).sin() * 0.084),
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
    let lengths: Vec<_> = chain.segments.iter().map(|s| s.length * scale).collect();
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
);

pub(super) fn animate_creatures(
    time: Res<Time>,
    mut roots: Query<AnimatedRoot, Without<CreatureBuildError>>,
    mut transforms: Query<&mut Transform>,
) {
    let dt = time.delta_secs().min(0.08);
    for (bp, mut driver, mut rig, world, ground) in &mut roots {
        if !driver.paused {
            driver.time_sec += dt;
            if driver.turntable_spin_rad_per_sec != 0. {
                driver.turntable_yaw =
                    (driver.turntable_yaw + driver.turntable_spin_rad_per_sec * dt).rem_euclid(std::f32::consts::TAU);
            }
        }
        if rig.last_driver.as_ref() == Some(&*driver)
            && !ground.as_ref().is_some_and(|g| g.is_changed() || world.is_changed())
        {
            continue;
        }
        rig.since_pose += dt;
        if !driver.paused
            && rig.since_pose < rig.tier.period()
            && rig.last_driver.as_ref().is_some_and(|d| d.activity == driver.activity && !d.paused)
        {
            continue;
        }
        // A bake may be pending. Keep posing the previous mesh only while
        // its topology is compatible, otherwise hold the last whole pose.
        if bp.dirty {
            continue;
        }
        rig.since_pose = (rig.since_pose - rig.tier.period()).clamp(0., rig.tier.period());
        let bp = &bp.blueprint;
        let mut pose = solve_creature_pose(bp, driver.activity, driver.time_sec, driver.speed, driver.ground_y);
        reach(bp, &mut pose, &driver);
        let feet = ground
            .as_ref()
            .filter(|_| rig.tier != RenderTier::Far)
            .map(|g| ground::plant(bp, &mut pose, &driver, &world, g))
            .unwrap_or_default();
        if let Ok(mut tf) = transforms.get_mut(rig.root) {
            tf.set_if_neq(visual_transform(&driver, &pose));
        }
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
                    skin.spine(&pose, &mut transforms);
                    skin.pivots(&pose, &mut transforms);
                }
                continue;
            }
            let (PartKey::Part(id, mirrored) | PartKey::Jaw(id, mirrored)) = *key else { continue };
            let Some(att) = bp.attachments.iter().find(|a| a.id == id) else { continue };
            let mut tf = piece.rest;
            if piece.mounted {
                if let Some(pt) = resolve_limb_joint_points(bp, &pose, &att.anchor, att.symmetry)
                    .iter()
                    .find(|p| p.mirrored == mirrored)
                {
                    tf = attachment_transform(pt.position, pt.normal, mirrored, att.rotation_xyz, att.scale);
                }
            } else if let Some(sample) = piece.follow {
                for (i, w) in sample.joint_indices.into_iter().zip(sample.joint_weights) {
                    if let (Some(pos), Some(rest)) = (pose.spine_positions.get(i as usize), rig.spine.get(i as usize)) {
                        tf.translation += (Vec3::from_array(*pos) - *rest) * w;
                    }
                }
            }
            expression(&mut tf, att.role, mirrored, &driver);
            if matches!(key, PartKey::Jaw(..)) {
                let t = driver.time_sec;
                let jaw = match driver.activity {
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
                let pivot = Vec3::new(0., -0.028, 0.012) * tf.scale;
                let r = Quat::from_rotation_x(jaw);
                tf.translation += tf.rotation * (pivot - r * pivot);
                tf.rotation *= r;
            }
            if let Ok(mut actual) = transforms.get_mut(piece.entity) {
                actual.set_if_neq(tf);
            }
        }
        rig.last_pose = Some(pose);
        rig.last_driver = Some(driver.clone());
    }
}
