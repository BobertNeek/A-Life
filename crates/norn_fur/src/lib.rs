//! Secondary motion for the Norn Panda's four-joint fur locks.
use bevy::{
    app::AnimationSystems,
    prelude::*,
    scene::SceneInstanceReady,
    transform::{helper::TransformHelper, TransformSystems},
};
use std::collections::BTreeMap;

/// Add this to a Norn Panda scene root. The default uses the authored fur tracks.
#[derive(Component, Default)]
pub struct NornFur {
    pub simulate: bool,
}

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct NornFurSystems;

pub struct NornFurPlugin;

impl Plugin for NornFurPlugin {
    fn build(&self, app: &mut App) {
        app.add_observer(bind_locks).add_systems(
            PostUpdate,
            follow_locks
                .in_set(NornFurSystems)
                .after(AnimationSystems)
                .before(TransformSystems::Propagate),
        );
    }
}

struct Joint {
    entity: Entity,
    length: f32,
    tip: Option<Vec3>,
    velocity: Vec3,
    last_rotation: Option<Quat>,
    sampled_rotation: Quat,
}

struct Lock {
    attachment: Entity,
    joints: Vec<Joint>,
}

#[derive(Component)]
struct Locks {
    chains: Vec<Lock>,
    head: Entity,
    jaw: Entity,
    chest: Entity,
    pelvis: Entity,
    last_origin: Option<Vec3>,
    was_simulating: bool,
}

fn bind_locks(
    event: On<SceneInstanceReady>,
    mut commands: Commands,
    roots: Query<(), With<NornFur>>,
    children: Query<&Children>,
    bones: Query<(&Name, &ChildOf, &Transform)>,
) {
    if roots.get(event.entity).is_err() {
        return;
    }
    let mut named = BTreeMap::new();
    let mut groups: BTreeMap<String, Vec<(u8, Entity, Entity, f32)>> = BTreeMap::new();
    for entity in children.iter_descendants(event.entity) {
        let Ok((name, parent, transform)) = bones.get(entity) else {
            continue;
        };
        named.insert(name.as_str(), entity);
        let Some((label, number)) = name
            .as_str()
            .strip_prefix("Fur.")
            .and_then(|s| s.rsplit_once('.'))
        else {
            continue;
        };
        let Ok(index) = number.parse::<u8>() else {
            continue;
        };
        groups.entry(label.to_owned()).or_default().push((
            index,
            entity,
            parent.parent(),
            transform.translation.length(),
        ));
    }
    let (Some(&head), Some(&jaw), Some(&chest), Some(&pelvis)) = (
        named.get("Head"),
        named.get("Jaw"),
        named.get("Chest"),
        named.get("Pelvis"),
    ) else {
        return;
    };
    let mut chains = Vec::new();
    for mut group in groups.into_values() {
        group.sort_by_key(|entry| entry.0);
        if group.len() != 4 || group.windows(2).any(|p| p[1].2 != p[0].1) {
            continue;
        }
        let joints = group
            .iter()
            .enumerate()
            .map(|(i, entry)| Joint {
                entity: entry.1,
                length: group[(i + 1).min(3)].3,
                tip: None,
                velocity: Vec3::ZERO,
                last_rotation: None,
                sampled_rotation: Quat::IDENTITY,
            })
            .collect();
        chains.push(Lock {
            attachment: group[0].2,
            joints,
        });
    }
    if chains.is_empty() {
        return;
    }
    commands.entity(event.entity).insert(Locks {
        chains,
        head,
        jaw,
        chest,
        pelvis,
        last_origin: None,
        was_simulating: false,
    });
}

const MAX_SWING: f32 = 0.60;

#[derive(Clone, Copy)]
struct Capsule {
    start: Vec3,
    end: Vec3,
    radius: f32,
}

impl Capsule {
    fn offset(self, point: Vec3) -> Vec3 {
        let axis = self.end - self.start;
        let along =
            ((point - self.start).dot(axis) / axis.length_squared().max(1e-8)).clamp(0.0, 1.0);
        point - (self.start + axis * along)
    }

    fn clearance(self, point: Vec3) -> f32 {
        self.offset(point).length() - self.radius
    }

    fn deflect(self, origin: Vec3, length: f32, authored: Vec3, swing: Vec3) -> Vec3 {
        let offset = self.offset(origin + swing * length);
        let gap = offset.length() - self.radius;
        if gap >= 0.0 {
            return swing;
        }
        let normal = offset
            .try_normalize()
            .or_else(|| self.offset(origin).try_normalize())
            .unwrap_or(authored);
        // Intersect the fixed-length sphere with the capsule's supporting plane.
        // The bias keeps rounding from putting an exact contact inside again.
        let normal_part = swing.dot(normal);
        let required = (normal_part + (self.radius * 1e-4 - gap) / length).clamp(-1.0, 1.0);
        let tangent = normal
            .cross(swing)
            .cross(normal)
            .try_normalize()
            .unwrap_or_else(|| normal.any_orthonormal_vector());
        let projected = normal * required + tangent * (1.0 - required * required).sqrt();
        let limited = limit_swing(authored, projected);
        if limited.dot(normal) >= required - 1e-6 {
            limited
        } else {
            // The rim in the direction of the normal gives the most clearance
            // from the supporting plane that the swing limit allows.
            limit_swing(authored, normal)
        }
    }
}

fn limit_swing(authored: Vec3, desired: Vec3) -> Vec3 {
    let arc = Quat::from_rotation_arc(authored, desired);
    let angle = arc.angle_between(Quat::IDENTITY);
    Quat::IDENTITY.slerp(arc, (MAX_SWING / angle.max(0.0001)).min(1.0)) * authored
}

fn constrain_tip(
    tip: Vec3,
    origin: Vec3,
    length: f32,
    authored: Vec3,
    capsules: [Capsule; 2],
) -> Vec3 {
    if length <= 1e-8 {
        return origin;
    }
    let position = |swing: Vec3| origin + swing * length;
    let clearance = |point| {
        capsules[0]
            .clearance(point)
            .min(capsules[1].clearance(point))
    };
    let desired = (tip - origin).try_normalize().unwrap_or(authored);
    let mut swing = limit_swing(authored, desired);
    let mut best = position(swing);
    let mut best_gap = clearance(best);
    if best_gap >= 0.0 {
        return best;
    }

    // A correction for one capsule can steer into the other. Keep the best
    // direction seen when the pose and swing cone leave no clear endpoint.
    for _ in 0..4 {
        for capsule in capsules {
            swing = capsule.deflect(origin, length, authored, swing);
            let point = position(swing);
            let gap = clearance(point);
            if gap >= 0.0 {
                return point;
            }
            if gap > best_gap {
                best = point;
                best_gap = gap;
            }
        }
    }
    let target = position(authored);
    if clearance(target) > best_gap {
        target
    } else {
        best
    }
}

fn follow_locks(
    time: Res<Time>,
    mut roots: Query<(&NornFur, &mut Locks)>,
    mut transforms: ParamSet<(TransformHelper, Query<&mut Transform>)>,
) {
    let elapsed = time.delta_secs().clamp(0.0, 1.0 / 15.0);
    for (settings, mut locks) in &mut roots {
        if !settings.simulate {
            if !locks.was_simulating {
                // O(1) fast path: inactive or distant scenes skip TransformHelper completely.
                continue;
            }
            let mut locals = transforms.p1();
            for chain in &mut locks.chains {
                for j in &mut chain.joints {
                    if let (Some(last), Ok(mut local)) = (j.last_rotation, locals.get_mut(j.entity))
                    {
                        if last.dot(local.rotation).abs() > 0.9999999 {
                            local.rotation = j.sampled_rotation;
                        }
                    }
                    j.tip = None;
                    j.velocity = Vec3::ZERO;
                    j.last_rotation = None;
                }
            }
            locks.last_origin = None;
            locks.was_simulating = false;
            continue;
        }
        let (head, jaw, chest, hips, attachments) = {
            let helper = transforms.p0();
            let point = |e| {
                helper
                    .compute_global_transform(e)
                    .ok()
                    .map(|g| g.translation())
            };
            let (Some(head), Some(jaw), Some(chest), Some(hips)) = (
                point(locks.head),
                point(locks.jaw),
                point(locks.chest),
                point(locks.pelvis),
            ) else {
                continue;
            };
            let attachments: Vec<_> = locks
                .chains
                .iter()
                .map(|c| helper.compute_global_transform(c.attachment).ok())
                .collect();
            (head, jaw, chest, hips, attachments)
        };
        locks.was_simulating = true;
        let scale = (chest.distance(hips) / 0.18).clamp(0.02, 100.0);
        let capsules = [
            Capsule {
                start: head.lerp(jaw, 0.25) + Vec3::Y * 0.067 * scale,
                end: head + Vec3::Y * 0.145 * scale,
                radius: 0.108 * scale,
            },
            Capsule {
                start: hips,
                end: chest,
                radius: 0.085 * scale,
            },
        ];
        let teleport = locks
            .last_origin
            .is_some_and(|p| p.distance(hips) > 0.5 * scale);
        locks.last_origin = Some(hips);
        let mut locals = transforms.p1();
        for (chain, attachment) in locks.chains.iter_mut().zip(attachments) {
            let Some(mut parent) = attachment else {
                continue;
            };
            for j in &mut chain.joints {
                let Ok(mut local) = locals.get_mut(j.entity) else {
                    break;
                };
                // A paused clip can leave the preceding secondary rotation in the component.
                let base = if j
                    .last_rotation
                    .is_some_and(|r| r.dot(local.rotation).abs() > 0.9999999)
                {
                    j.sampled_rotation
                } else {
                    local.rotation
                };
                j.sampled_rotation = base;
                local.rotation = base;
                let authored = parent * *local;
                let (world_scale, rot, origin) = authored.to_scale_rotation_translation();
                let direction = rot * Vec3::NEG_Z;
                let length = j.length * world_scale.z.abs();
                let target = origin + direction * length;
                if settings.simulate && !teleport && elapsed > 0.0 && j.tip.is_some() {
                    let mut tip = j.tip.unwrap_or(target);
                    let steps = (elapsed * 120.0).ceil().max(1.0) as usize;
                    let dt = elapsed / steps as f32;
                    for _ in 0..steps {
                        let previous = tip;
                        j.velocity += ((target - tip) * 420.0 + Vec3::NEG_Y * 0.85 * scale) * dt;
                        j.velocity *= (-14.0 * dt).exp();
                        tip += j.velocity * dt;
                        tip = constrain_tip(tip, origin, length, direction, capsules);
                        j.velocity = ((tip - previous) / dt).clamp_length_max(1.8 * scale);
                    }
                    let delta = Quat::from_rotation_arc(
                        direction,
                        (tip - origin).try_normalize().unwrap_or(direction),
                    );
                    let pr = parent.rotation();
                    local.rotation = (pr.inverse() * delta * pr * base).normalize();
                    j.tip = Some(tip);
                    j.last_rotation = Some(local.rotation);
                } else {
                    j.tip = settings.simulate.then_some(target);
                    j.velocity = Vec3::ZERO;
                    j.last_rotation = None;
                }
                parent = parent * *local;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn single_joint(attachment_transform: Transform) -> (App, Entity, Entity, Entity) {
        let mut app = App::new();
        app.insert_resource(Time::<()>::default())
            .add_systems(Update, follow_locks);
        let world = app.world_mut();
        let body = world.spawn(Transform::IDENTITY).id();
        let make = |world: &mut World, x, y, z| {
            world
                .spawn((ChildOf(body), Transform::from_xyz(x, y, z)))
                .id()
        };
        let head = make(world, 0., 0.65, 0.);
        let jaw = make(world, 0., 0.62, 0.08);
        let chest = make(world, 0., 0.38, 0.);
        let hips = make(world, 0., 0.20, 0.);
        let attachment = world.spawn((ChildOf(body), attachment_transform)).id();
        let bone = world.spawn((ChildOf(attachment), Transform::IDENTITY)).id();
        world.entity_mut(body).insert((
            NornFur { simulate: true },
            Locks {
                chains: vec![Lock {
                    attachment,
                    joints: vec![Joint {
                        entity: bone,
                        length: 0.025,
                        tip: None,
                        velocity: Vec3::ZERO,
                        last_rotation: None,
                        sampled_rotation: Quat::IDENTITY,
                    }],
                }],
                head,
                jaw,
                chest,
                pelvis: hips,
                last_origin: None,
                was_simulating: false,
            },
        ));
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(Duration::from_millis(8));
        (app, body, attachment, bone)
    }

    #[test]
    fn attached_tip_lags_a_moving_parent_and_releases_back_to_the_clip() {
        let (mut app, body, attachment, bone) = single_joint(Transform::from_xyz(0.31, 0.48, 0.));
        app.update();
        app.world_mut()
            .get_mut::<Transform>(attachment)
            .unwrap()
            .translation
            .x += 0.012;
        app.update();
        let rotation = app.world().get::<Transform>(bone).unwrap().rotation;
        assert!(rotation.angle_between(Quat::IDENTITY) > 0.05);
        let joint = &app.world().get::<Locks>(body).unwrap().chains[0].joints[0];
        let root = app
            .world()
            .get::<Transform>(attachment)
            .unwrap()
            .translation;
        assert!((joint.tip.unwrap().distance(root) - 0.025).abs() < 1e-5);
        app.world_mut().get_mut::<NornFur>(body).unwrap().simulate = false;
        app.update();
        assert!(
            app.world()
                .get::<Transform>(bone)
                .unwrap()
                .rotation
                .angle_between(Quat::IDENTITY)
                < 1e-5
        );
    }

    #[test]
    fn oblique_contact_preserves_clearance_on_the_simulated_bone() {
        for root_x in [0.09, 0.08] {
            let origin = Vec3::new(root_x, 0.29, 0.);
            let authored = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
            let (mut app, body, _, bone) =
                single_joint(Transform::from_translation(origin).with_rotation(authored));
            app.world_mut().get_mut::<Locks>(body).unwrap().chains[0].joints[0].tip =
                Some(Vec3::new(0.08, 0.31, 0.));
            app.update();

            let world = app.world();
            let joint = &world.get::<Locks>(body).unwrap().chains[0].joints[0];
            let tip = joint.tip.unwrap();
            let rotation = authored * world.get::<Transform>(bone).unwrap().rotation;
            let bone_tip = origin + rotation * Vec3::NEG_Z * joint.length;
            assert!(
                tip.distance(bone_tip) < 1e-6,
                "{tip:?} differs from {bone_tip:?}"
            );
            assert!((tip.distance(origin) - joint.length).abs() < 1e-6);
            assert!(rotation.angle_between(authored) <= 0.60 + 1e-5);
            assert!(
                tip.x >= 0.085 - 1e-6,
                "tip {tip:?} entered torso from {origin:?}"
            );
        }
    }

    #[test]
    fn head_capsule_preserves_clear_tips() {
        let head = Capsule {
            start: Vec3::new(0., 0.7, 0.),
            end: Vec3::new(0., 0.8, 0.),
            radius: 0.1,
        };
        let origin = Vec3::new(0.13, 0.75, 0.);
        let tip = origin + Vec3::Z * 0.025;
        assert_eq!(constrain_tip(tip, origin, 0.025, Vec3::Z, [head; 2]), tip);
    }
}
