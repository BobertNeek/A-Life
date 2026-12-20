//! Secondary motion for the Norn Panda's four-joint fur locks.
use bevy::{
    app::AnimationSystems,
    prelude::*,
    transform::{helper::TransformHelper, TransformSystems},
    world_serialization::WorldInstanceReady,
};
use std::collections::BTreeMap;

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
            follow_locks.in_set(NornFurSystems).after(AnimationSystems).before(TransformSystems::Propagate),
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
    attachments: Vec<Option<GlobalTransform>>,
    head: Entity,
    jaw: Entity,
    chest: Entity,
    pelvis: Entity,
    last_origin: Option<Vec3>,
    was_simulating: bool,
}

fn bind_locks(
    event: On<WorldInstanceReady>,
    mut commands: Commands,
    roots: Query<(), With<NornFur>>,
    children: Query<&Children>,
    bones: Query<(&Name, &ChildOf, &Transform)>,
) {
    if roots.get(event.entity).is_err() {
        return;
    }
    let mut named = BTreeMap::new();
    let mut groups = BTreeMap::<String, Vec<_>>::new();
    for e in children.iter_descendants(event.entity) {
        let Ok((name, parent, tf)) = bones.get(e) else { continue };
        named.insert(name.as_str(), e);
        let Some((label, num)) = name.as_str().strip_prefix("Fur.").and_then(|s| s.rsplit_once('.')) else { continue };
        let Ok(idx) = num.parse::<u8>() else { continue };
        groups.entry(label.to_owned()).or_default().push((idx, e, parent.parent(), tf.translation.length()));
    }
    let (Some(&head), Some(&jaw), Some(&chest), Some(&pelvis)) =
        (named.get("Head"), named.get("Jaw"), named.get("Chest"), named.get("Pelvis"))
    else {
        return;
    };
    let chains: Vec<_> = groups
        .into_values()
        .filter_map(|mut g| {
            g.sort_by_key(|e| e.0);
            (g.len() == 4 && g.windows(2).all(|p| p[1].2 == p[0].1)).then(|| Lock {
                attachment: g[0].2,
                joints: g
                    .iter()
                    .enumerate()
                    .map(|(i, e)| Joint {
                        entity: e.1,
                        length: g[(i + 1).min(3)].3,
                        tip: None,
                        velocity: Vec3::ZERO,
                        last_rotation: None,
                        sampled_rotation: Quat::IDENTITY,
                    })
                    .collect(),
            })
        })
        .collect();
    if chains.is_empty() {
        return;
    }
    let attachments = Vec::with_capacity(chains.len());
    commands.entity(event.entity).insert(Locks {
        chains,
        attachments,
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
    fn offset(self, p: Vec3) -> Vec3 {
        let a = self.end - self.start;
        p - (self.start + a * ((p - self.start).dot(a) / a.length_squared().max(1e-8)).clamp(0.0, 1.0))
    }
    fn clearance(self, p: Vec3) -> f32 {
        self.offset(p).length() - self.radius
    }
    fn deflect(self, origin: Vec3, len: f32, authored: Vec3, swing: Vec3) -> Vec3 {
        let off = self.offset(origin + swing * len);
        let gap = off.length() - self.radius;
        if gap >= 0.0 {
            return swing;
        }
        let n = off.try_normalize().or_else(|| self.offset(origin).try_normalize()).unwrap_or(authored);
        let req = (swing.dot(n) + (self.radius * 1e-4 - gap) / len).clamp(-1.0, 1.0);
        let tan = n.cross(swing).cross(n).try_normalize().unwrap_or_else(|| n.any_orthonormal_vector());
        let lim = limit_swing(authored, n * req + tan * (1.0 - req * req).sqrt());
        if lim.dot(n) >= req - 1e-6 {
            lim
        } else {
            limit_swing(authored, n)
        }
    }
}

fn limit_swing(authored: Vec3, desired: Vec3) -> Vec3 {
    let arc = Quat::from_rotation_arc(authored, desired);
    Quat::IDENTITY.slerp(arc, (MAX_SWING / arc.angle_between(Quat::IDENTITY).max(0.0001)).min(1.0)) * authored
}

fn constrain_tip(tip: Vec3, origin: Vec3, len: f32, authored: Vec3, capsules: [Capsule; 2]) -> Vec3 {
    if len <= 1e-8 {
        return origin;
    }
    let clr = |p| capsules[0].clearance(p).min(capsules[1].clearance(p));
    let mut swing = limit_swing(authored, (tip - origin).try_normalize().unwrap_or(authored));
    let (mut best, mut best_gap) = (origin + swing * len, clr(origin + swing * len));
    if best_gap >= 0.0 {
        return best;
    }
    for _ in 0..4 {
        for c in capsules {
            swing = c.deflect(origin, len, authored, swing);
            let p = origin + swing * len;
            let gap = clr(p);
            if gap >= 0.0 {
                return p;
            }
            if gap > best_gap {
                best = p;
                best_gap = gap;
            }
        }
    }
    let target = origin + authored * len;
    if clr(target) > best_gap {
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
                continue;
            }
            let mut locals = transforms.p1();
            for c in &mut locks.chains {
                for j in &mut c.joints {
                    if let (Some(last), Ok(mut loc)) = (j.last_rotation, locals.get_mut(j.entity)) {
                        if last.dot(loc.rotation).abs() > 0.9999999 {
                            loc.rotation = j.sampled_rotation;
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
        let (head, jaw, chest, hips) = {
            let h = transforms.p0();
            let pt = |e| h.compute_global_transform(e).ok().map(|g| g.translation());
            let (Some(hd), Some(jw), Some(ch), Some(hp)) =
                (pt(locks.head), pt(locks.jaw), pt(locks.chest), pt(locks.pelvis))
            else {
                continue;
            };
            let Locks { chains, attachments, .. } = &mut *locks;
            attachments.clear();
            attachments.extend(chains.iter().map(|c| h.compute_global_transform(c.attachment).ok()));
            (hd, jw, ch, hp)
        };
        locks.was_simulating = true;
        let scale = (chest.distance(hips) / 0.18).clamp(0.02, 100.0);
        let capsules = [
            Capsule {
                start: head.lerp(jaw, 0.25) + Vec3::Y * 0.067 * scale,
                end: head + Vec3::Y * 0.145 * scale,
                radius: 0.108 * scale,
            },
            Capsule { start: hips, end: chest, radius: 0.085 * scale },
        ];
        let teleport = locks.last_origin.is_some_and(|p| p.distance(hips) > 0.5 * scale);
        locks.last_origin = Some(hips);
        let mut locals = transforms.p1();
        let Locks { chains, attachments, .. } = &mut *locks;
        for (chain, &att) in chains.iter_mut().zip(attachments.iter()) {
            let Some(mut parent) = att else { continue };
            for j in &mut chain.joints {
                let Ok(mut loc) = locals.get_mut(j.entity) else { break };
                let base = if j.last_rotation.is_some_and(|r| r.dot(loc.rotation).abs() > 0.9999999) {
                    j.sampled_rotation
                } else {
                    loc.rotation
                };
                j.sampled_rotation = base;
                loc.rotation = base;
                let (ws, rot, origin) = (parent * *loc).to_scale_rotation_translation();
                let (dir, len) = (rot * Vec3::NEG_Z, j.length * ws.z.abs());
                let target = origin + dir * len;
                if !teleport && elapsed > 0.0 && j.tip.is_some() {
                    let mut tip = j.tip.unwrap_or(target);
                    let steps = (elapsed * 120.0).ceil().max(1.0) as usize;
                    let dt = elapsed / steps as f32;
                    for _ in 0..steps {
                        let prev = tip;
                        j.velocity = (j.velocity + ((target - tip) * 420.0 + Vec3::NEG_Y * 0.85 * scale) * dt)
                            * (-14.0 * dt).exp();
                        tip = constrain_tip(tip + j.velocity * dt, origin, len, dir, capsules);
                        j.velocity = ((tip - prev) / dt).clamp_length_max(1.8 * scale);
                    }
                    let pr = parent.rotation();
                    let delta = Quat::from_rotation_arc(dir, (tip - origin).try_normalize().unwrap_or(dir));
                    loc.rotation = (pr.inverse() * delta * pr * base).normalize();
                    j.tip = Some(tip);
                    j.last_rotation = Some(loc.rotation);
                } else {
                    j.tip = Some(target);
                    j.velocity = Vec3::ZERO;
                    j.last_rotation = None;
                }
                parent = parent * *loc;
            }
        }
    }
}

#[cfg(test)]
#[test]
fn fur_locks_lag_release_and_preserve_capsule_clearance() {
    use std::time::Duration;
    let single_joint = |att_tf: Transform| {
        let mut app = App::new();
        app.insert_resource(Time::<()>::default()).add_systems(Update, follow_locks);
        let w = app.world_mut();
        let body = w.spawn(Transform::IDENTITY).id();
        let mut pt = |x, y, z| w.spawn((ChildOf(body), Transform::from_xyz(x, y, z))).id();
        let (head, jaw, chest, pelvis) = (pt(0., 0.65, 0.), pt(0., 0.62, 0.08), pt(0., 0.38, 0.), pt(0., 0.20, 0.));
        let att = w.spawn((ChildOf(body), att_tf)).id();
        let bone = w.spawn((ChildOf(att), Transform::IDENTITY)).id();
        w.entity_mut(body).insert((
            NornFur { simulate: true },
            Locks {
                chains: vec![Lock {
                    attachment: att,
                    joints: vec![Joint {
                        entity: bone,
                        length: 0.025,
                        tip: None,
                        velocity: Vec3::ZERO,
                        last_rotation: None,
                        sampled_rotation: Quat::IDENTITY,
                    }],
                }],
                attachments: Vec::new(),
                head,
                jaw,
                chest,
                pelvis,
                last_origin: None,
                was_simulating: false,
            },
        ));
        app.world_mut().resource_mut::<Time>().advance_by(Duration::from_millis(8));
        (app, body, att, bone)
    };
    let (mut app, body, att, bone) = single_joint(Transform::from_xyz(0.31, 0.48, 0.));
    app.update();
    app.world_mut().get_mut::<Transform>(att).unwrap().translation.x += 0.012;
    app.update();
    assert!(app.world().get::<Transform>(bone).unwrap().rotation.angle_between(Quat::IDENTITY) > 0.05);
    assert!(
        (app.world().get::<Locks>(body).unwrap().chains[0].joints[0]
            .tip
            .unwrap()
            .distance(app.world().get::<Transform>(att).unwrap().translation)
            - 0.025)
            .abs()
            < 1e-5
    );
    app.world_mut().get_mut::<NornFur>(body).unwrap().simulate = false;
    app.update();
    assert!(app.world().get::<Transform>(bone).unwrap().rotation.angle_between(Quat::IDENTITY) < 1e-5);
    for root_x in [0.09, 0.08] {
        let (origin, authored) = (Vec3::new(root_x, 0.29, 0.), Quat::from_rotation_x(std::f32::consts::FRAC_PI_2));
        let (mut app, body, _, bone) = single_joint(Transform::from_translation(origin).with_rotation(authored));
        app.world_mut().get_mut::<Locks>(body).unwrap().chains[0].joints[0].tip = Some(Vec3::new(0.08, 0.31, 0.));
        app.update();
        let j = &app.world().get::<Locks>(body).unwrap().chains[0].joints[0];
        let (tip, rot) = (j.tip.unwrap(), authored * app.world().get::<Transform>(bone).unwrap().rotation);
        assert!(
            tip.distance(origin + rot * Vec3::NEG_Z * j.length) < 1e-6
                && (tip.distance(origin) - j.length).abs() < 1e-6
                && rot.angle_between(authored) <= 0.60 + 1e-5
                && tip.x >= 0.085 - 1e-6
        );
    }
    let head = Capsule { start: Vec3::new(0., 0.7, 0.), end: Vec3::new(0., 0.8, 0.), radius: 0.1 };
    let (o, t) = (Vec3::new(0.13, 0.75, 0.), Vec3::new(0.13, 0.75, 0.025));
    assert_eq!(constrain_tip(t, o, 0.025, Vec3::Z, [head; 2]), t);
}
