//! Tiered zero-overhead secondary spring motion for the Norn Panda's four-joint fur locks.
//!
//! Only the closest visible LOD0 creatures within close-up range simulate live spring
//! physics. Every distant creature early-exits before touching `TransformHelper`, keeping
//! 50-creature worlds locked at 60 FPS while close-ups get lush wind/inertia fur motion.
use super::*;
use bevy::{
    app::AnimationSystems,
    scene::SceneInstanceReady,
    transform::{helper::TransformHelper, TransformSystems},
};

const MAX_ACTIVE_SIMULATED_CREATURES: usize = 3;
const SIMULATE_RANGE_M: f32 = 8.5;

/// Add to a Norn Panda LOD0 scene entity. `simulate` is budgeted per-frame by distance.
#[derive(Component, Default)]
pub(super) struct NornFur {
    pub(super) simulate: bool,
}

pub(super) fn install(app: &mut App) {
    app.add_observer(bind_locks).add_systems(
        PostUpdate,
        (budget_active_locks, follow_locks)
            .chain()
            .after(AnimationSystems)
            .before(TransformSystems::Propagate),
    );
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

fn select_nearest_candidates(
    candidates: impl Iterator<Item = (f32, Entity)>,
) -> [Option<Entity>; MAX_ACTIVE_SIMULATED_CREATURES] {
    let limit = SIMULATE_RANGE_M * SIMULATE_RANGE_M;
    let mut best = [(limit, Entity::PLACEHOLDER); MAX_ACTIVE_SIMULATED_CREATURES];
    for candidate in candidates.filter(|(d2, _)| *d2 < limit) {
        let index = best.partition_point(|other| *other <= candidate);
        if index < MAX_ACTIVE_SIMULATED_CREATURES {
            best[index..].rotate_right(1);
            best[index] = candidate;
        }
    }
    best.map(|(d2, entity)| (d2 < limit).then_some(entity))
}

fn budget_active_locks(
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
    cameras: Query<(&Transform, &Projection), With<Fvr03ProductionVoxelCamera>>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    roots: Query<&Transform, With<HearthlingVisual>>,
    mut scenes: Query<(Entity, &ChildOf, &HearthlingModel, &mut NornFur)>,
) {
    let paused = ux.as_ref().is_some_and(|ux| ux.settings.paused);
    let Some(camera) = cameras.iter().next() else {
        return;
    };
    if paused {
        for (_, _, _, mut fur) in &mut scenes {
            if fur.simulate {
                fur.simulate = false;
            }
        }
        return;
    }
    let eye = island::viewing_eye(
        camera.0,
        camera.1,
        terrain.as_ref().map(|t| t.0.surface().as_ref()),
    );
    let forward = *camera.0.forward();
    let active = select_nearest_candidates(scenes.iter().filter_map(|(entity, parent, model, _)| {
        if model.lod() != 0 {
            return None;
        }
        let pose = roots.get(parent.parent()).ok()?;
        let offset = pose.translation - eye;
        (offset.dot(forward) >= -0.75).then(|| (offset.length_squared(), entity))
    }));
    for (entity, _, model, mut fur) in &mut scenes {
        let want = model.lod() == 0 && active.contains(&Some(entity));
        if fur.simulate != want {
            fur.simulate = want;
        }
    }
}

fn outside_capsule(point: Vec3, a: Vec3, b: Vec3, radius: f32, fallback: Vec3) -> Vec3 {
    let axis = b - a;
    let along = ((point - a).dot(axis) / axis.length_squared().max(1e-8)).clamp(0.0, 1.0);
    let nearest = a + axis * along;
    let offset = point - nearest;
    if offset.length_squared() < radius * radius {
        nearest + offset.try_normalize().unwrap_or(fallback) * radius
    } else {
        point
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
                // O(1) fast path: distant creatures skip TransformHelper completely.
                continue;
            }
            // Transitioning off: restore the last sampled clip rotation once and clear state.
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
                if !teleport && elapsed > 0.0 && j.tip.is_some() {
                    let mut tip = j.tip.unwrap_or(target);
                    let steps = (elapsed * 120.0).ceil().max(1.0) as usize;
                    let dt = elapsed / steps as f32;
                    for _ in 0..steps {
                        let previous = tip;
                        j.velocity += ((target - tip) * 420.0 + Vec3::NEG_Y * 0.85 * scale) * dt;
                        j.velocity *= (-14.0 * dt).exp();
                        tip += j.velocity * dt;
                        tip = outside_capsule(
                            tip,
                            head.lerp(jaw, 0.25) + Vec3::Y * 0.067 * scale,
                            head + Vec3::Y * 0.145 * scale,
                            0.108 * scale,
                            direction,
                        );
                        tip = outside_capsule(tip, hips, chest, 0.085 * scale, direction);
                        let desired = (tip - origin).try_normalize().unwrap_or(direction);
                        let arc = Quat::from_rotation_arc(direction, desired);
                        let angle = arc.angle_between(Quat::IDENTITY);
                        let limited =
                            Quat::IDENTITY.slerp(arc, (0.60 / angle.max(0.0001)).min(1.0));
                        tip = origin + limited * direction * length;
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
                    j.tip = Some(target);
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

    #[test]
    fn attached_tip_lags_a_moving_parent_and_releases_back_to_the_clip() {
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
        let attachment = make(world, 0.31, 0.48, 0.);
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
            .advance_by(Duration::from_secs_f32(1. / 60.));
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
        assert!(!app.world().get::<Locks>(body).unwrap().was_simulating);
    }

    #[test]
    fn head_capsule_projects_a_tip_outside_and_preserves_clear_tips() {
        let head = Vec3::new(0., 0.7, 0.);
        let crown = head + Vec3::Y * 0.1;
        let inside = head.lerp(crown, 0.4) + Vec3::X * 0.03;
        let projected = outside_capsule(inside, head, crown, 0.1, Vec3::X);
        assert!((projected.x - 0.1).abs() < 1e-6 && (projected.y - inside.y).abs() < 1e-6);
        assert_eq!(outside_capsule(Vec3::X, head, crown, 0.1, Vec3::X), Vec3::X);
    }

    #[test]
    fn budget_selects_at_most_three_closest_creatures_within_close_range() {
        let mut world = World::new();
        let entities = [3.0_f32, 12.0, 5.5, 2.0, 7.0, 4.0]
            .map(|d| (d * d, world.spawn_empty().id()));
        let selected = select_nearest_candidates(entities.into_iter());
        assert_eq!(
            selected,
            [Some(entities[3].1), Some(entities[0].1), Some(entities[5].1)]
        );
    }
}
