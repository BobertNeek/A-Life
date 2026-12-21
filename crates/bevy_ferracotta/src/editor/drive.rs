//! A presentation-only play space. Its props, poses, and locomotion don't
//! participate in a host game's simulation or change the edited document.
use super::*;
use crate::{CreatureExpression, CreatureGround, GroundHit, RenderTier};
use stage::Tint;
use theme::mix;

#[derive(Component)]
pub(super) struct Field;
#[derive(Component)]
pub(super) struct Follower;
#[derive(Default, Resource)]
pub(super) struct Drive {
    active: bool,
    prior: Option<StudioOrbitCamera>,
    destination: Option<Vec2>,
    facing: f32,
    airborne: f32,
    vertical_speed: f32,
    locomotion: bool,
    performing: bool,
    imitating: Option<(AnimationActivity, CreatureExpression, f32)>,
    response: f32,
    last_parts: Option<usize>,
}
const POOL: Vec2 = Vec2::new(-2.34, 0.92);
const DUMMY: Vec2 = Vec2::new(-1.51, -1.30);
const RAMP_Z: f32 = 1.42;
const RAMP_LOW: f32 = 0.74;
const RAMP_HIGH: f32 = 2.64;
const HEIGHT: f32 = 0.52;

// Shared by click placement, the host transform and the foot probes.
fn terrain(p: Vec2) -> GroundHit {
    if (p.y - RAMP_Z).abs() < 0.74 && (RAMP_LOW..=3.74).contains(&p.x) {
        let slope = HEIGHT / (RAMP_HIGH - RAMP_LOW);
        if p.x < RAMP_HIGH {
            return GroundHit { height: (p.x - RAMP_LOW) * slope, normal: Vec3::new(-slope, 1., 0.).normalize() };
        }
        return GroundHit { height: HEIGHT, normal: Vec3::Y };
    }
    GroundHit { height: 0., normal: Vec3::Y }
}

pub(super) fn setup(mut cmd: Commands, mut meshes: ResMut<Assets<Mesh>>, mut mats: ResMut<Assets<StandardMaterial>>) {
    let root = cmd.spawn((game::Owned, Field, Name::new("Test garden"), Visibility::Hidden, Transform::default())).id();
    let mut add = |mesh: Mesh, pos: Vec3, rot: Quat, tint: Tint, water: bool| {
        let mat = StandardMaterial {
            base_color: Color::WHITE.with_alpha(if water { 0.71 } else { 1. }),
            alpha_mode: if water { AlphaMode::Blend } else { AlphaMode::Opaque },
            perceptual_roughness: if water { 0.14 } else { 0.85 },
            ..default()
        };
        cmd.spawn((
            tint,
            Mesh3d(meshes.add(mesh)),
            MeshMaterial3d(mats.add(mat)),
            Transform::from_translation(pos).with_rotation(rot),
            ChildOf(root),
        ));
    };
    let straight = Quat::IDENTITY;
    add(
        Cylinder::new(5.85, 0.25).mesh().resolution(128).build(),
        Vec3::NEG_Y * 0.125,
        straight,
        Tint(|t| t.arena),
        false,
    );
    for (radius, color) in
        [(5.54, Tint(|t| t.rim)), (5.66, Tint(|t| t.trim)), (0.85, Tint(|t| mix(t.arena, t.rim, 0.6)))]
    {
        add(Torus::new(radius - 0.009, radius + 0.009).into(), Vec3::ZERO, straight, color, false);
    }
    let span = RAMP_HIGH - RAMP_LOW;
    let angle = HEIGHT.atan2(span);
    let rot = Quat::from_rotation_z(angle);
    add(
        Cuboid::new(span.hypot(HEIGHT), 0.1, 1.48).into(),
        Vec3::new(RAMP_LOW + span * 0.5, HEIGHT * 0.5, RAMP_Z) - rot * Vec3::Y * 0.05,
        rot,
        Tint(|t| t.ramp),
        false,
    );
    for i in 1..=8 {
        let x = span * i as f32 / 9.;
        add(
            Cuboid::new(0.014, 0.006, 1.46).into(),
            Vec3::new(RAMP_LOW + x, x * HEIGHT / span, RAMP_Z),
            rot,
            Tint(|t| mix(t.ramp, t.ink, 0.45)),
            false,
        );
    }
    add(
        Cuboid::new(1.1, HEIGHT, 1.48).into(),
        Vec3::new(RAMP_HIGH + 0.55, HEIGHT * 0.5, RAMP_Z),
        straight,
        Tint(|t| mix(t.ramp, t.ink, 0.24)),
        false,
    );
    let pool = Vec3::new(POOL.x, 0., POOL.y);
    add(Cylinder::new(1.21, 0.08).mesh().resolution(64).build(), pool, straight, Tint(|t| t.water), true);
    add(Torus::new(1.19, 1.28).into(), pool + Vec3::Y * 0.02, straight, Tint(|t| mix(t.water, t.muted, 0.7)), false);
    for i in 0..5 {
        let p = pool + Vec3::new((i as f32 * 1.6).sin() * 0.92, 0.045, (i as f32 * 1.34).cos() * 0.84);
        add(
            Cylinder::new(0.087 + i as f32 * 0.016, 0.018).into(),
            p,
            straight,
            Tint(|t| mix(t.water, t.muted, 0.44)),
            false,
        );
    }
    let post = Vec3::new(DUMMY.x, 0., DUMMY.y);
    add(Cylinder::new(0.3, 0.10).into(), post, straight, Tint(|t| t.ramp), false);
    add(Cylinder::new(0.076, 1.0).into(), post + 0.5 * Vec3::Y, straight, Tint(|t| mix(t.ramp, t.ink, 0.24)), false);
    add(Capsule3d::new(0.17, 0.27).into(), post + 0.77 * Vec3::Y, straight, Tint(|t| t.rim), false);
    for h in [0.64, 0.9] {
        add(Cylinder::new(0.174, 0.04).into(), post + Vec3::Y * h, straight, Tint(|t| t.highlight), false);
    }
    for i in 0..27 {
        let t = i as f32 * std::f32::consts::TAU / 27.;
        let p = Vec3::new(5.20 * t.sin(), 0., 5.20 * t.cos());
        let h = 0.07 + 0.075 * (i as f32 * 0.8).sin().abs();
        add(
            Sphere::new(h).mesh().ico(1).unwrap(),
            p,
            straight,
            if i % 3 == 0 { Tint(|t| mix(t.rim, t.muted, 0.38)) } else { Tint(|t| mix(t.arena, t.ink, 0.25)) },
            false,
        );
    }
}

fn goal(ray: Ray3d) -> Option<Vec2> {
    let inside = |p: Vec3| (p.xz().length() < 5.62).then_some(p.xz().clamp_length_max(4.9));
    // March over the height field, then refine the first crossing. Looking
    // above the horizon should never send the subject to the far rim.
    // Nothing stands above the platform, so a far camera starts just over it.
    let mut t = if ray.direction.y < -1e-4 { ((ray.origin.y - HEIGHT - 0.02) / -ray.direction.y).max(0.) } else { 0. };
    for _ in 0..180 {
        let p = ray.get_point(t);
        let d = p.y - terrain(p.xz()).height;
        if d < 0.005 {
            return inside(p);
        }
        t += (d * 0.8).clamp(0.008, 0.14);
    }
    // A grazing ray can outrun the march. Intersect the surfaces directly.
    surface(ray).and_then(inside)
}

// The nearest crossing of the platform top, the ramp or the floor that lies
// on the height field itself.
fn surface(ray: Ray3d) -> Option<Vec3> {
    let (o, d) = (ray.origin, *ray.direction);
    if o.y <= 0. {
        return None;
    }
    let slope = HEIGHT / (RAMP_HIGH - RAMP_LOW);
    [(HEIGHT - o.y) / d.y, (slope * (o.x - RAMP_LOW) - o.y) / (d.y - slope * d.x), -o.y / d.y]
        .into_iter()
        .filter(|t| t.is_finite() && *t > 0.)
        .map(|t| (t, ray.get_point(t)))
        .filter(|(_, p)| (p.y - terrain(p.xz()).height).abs() < 1e-3)
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, p)| p)
}

impl Drive {
    fn jump(&mut self, trigger: bool, dt: f32) {
        if trigger && self.airborne <= 0. {
            self.vertical_speed = 2.67;
        }
        if self.vertical_speed > 0. || self.airborne > 0. {
            self.vertical_speed -= 6.8 * dt;
            self.airborne = (self.airborne + self.vertical_speed * dt).max(0.);
            if self.airborne == 0. {
                self.vertical_speed = 0.;
            }
        }
    }
    fn walk(&mut self, at: &mut Vec2, axis: Vec2, yaw: f32, run: bool, dt: f32) -> bool {
        let dir = if axis.length_squared() > 0. {
            self.destination = None;
            Vec2::from_angle(-yaw).rotate(axis.normalize())
        } else if let Some(target) = self.destination {
            if target.distance(*at) < 0.055 {
                self.destination = None;
                return false;
            }
            (target - *at).normalize_or_zero()
        } else {
            return false;
        };
        let speed = if run { 2.35 } else { 1.16 };
        let mut next =
            (*at + dir * (speed * dt).min(self.destination.map_or(f32::MAX, |t| at.distance(t)))).clamp_length_max(4.9);
        let diff = next - DUMMY;
        if diff.length() < 0.44 {
            next = DUMMY + diff.normalize_or(Vec2::Y) * 0.44;
            self.destination = None;
        }
        let old_h = terrain(*at).height;
        let new_h = terrain(next).height;
        if new_h - old_h > 0.12 + self.airborne {
            self.destination = None;
            return false;
        }
        if old_h - new_h > 0.05 {
            self.airborne += old_h - new_h;
        }
        *at = next;
        let to = (-dir.x).atan2(-dir.y);
        let turn = to - self.facing;
        self.facing += turn.sin().atan2(turn.cos()) * (1. - (-16. * dt).exp());
        true
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn update(
    mut commands: Commands,
    mut state: ResMut<StudioState>,
    mut drive: ResMut<Drive>,
    mut orbit: ResMut<StudioOrbitCamera>,
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    camera: Query<(&Camera, &GlobalTransform), With<StudioCamera>>,
    windows: Query<&Window>,
    mut subject: Query<
        (Entity, Ref<CreatureBlueprintComponent>, &mut Transform, &mut CreatureAnimationDriver, Has<CreatureGround>),
        (With<StudioCreatureRoot>, Without<Follower>),
    >,
    mut scenery: Query<(&mut Visibility, Has<Field>), Or<(With<stage::Stage>, With<Field>)>>,
    mut follower: Query<
        (Entity, &mut Transform, &mut CreatureAnimationDriver, &mut CreatureBlueprintComponent, Has<CreatureGround>),
        (With<Follower>, Without<StudioCreatureRoot>),
    >,
    bank: Res<StudioFormBank>,
) {
    let Ok((id, bp, mut tf, mut driver, grounded)) = subject.single_mut() else { return };
    let test = state.active_tab == StudioTab::TestDrive;
    let enabled = test
        && !state.tools.quick_help
        && !state.tools.gallery
        && !state.tools.confirm_autogen
        && state.tools.import.is_none()
        && !state.tools.hidden;
    let axis = |a, b| keys.pressed(a) as u8 as f32 - keys.pressed(b) as u8 as f32;
    let mut axis2 = Vec2::ZERO;
    if enabled && !super::shortcut(&keys) {
        use KeyCode::*;
        axis2 = Vec2::new(axis(KeyD, KeyA) + axis(ArrowRight, ArrowLeft), axis(KeyS, KeyW) + axis(ArrowDown, ArrowUp));
        if axis2 != Vec2::ZERO {
            state.tools.arena = true;
            driver.paused = false;
        }
    }
    // An explicit pose takes priority over a previous click destination
    // and the automatic return to idle at the end of a dance.
    if std::mem::take(&mut state.tools.pose_selected) {
        drive.destination = None;
        drive.locomotion = false;
        drive.performing = false;
        axis2 = Vec2::ZERO;
    }
    let arena = test && state.tools.arena;
    let reset = arena != drive.active || state.tools.home;
    if reset {
        if arena && !drive.active {
            drive.prior = Some(*orbit);
            orbit.pitch = 0.35;
            orbit.distance = 4.75;
        } else if !arena {
            if let Some(old) = drive.prior.take() {
                *orbit = old;
            }
        }
        for (mut vis, field) in &mut scenery {
            *vis = if arena == field { Visibility::Inherited } else { Visibility::Hidden };
        }
        if drive.locomotion || drive.performing {
            driver.activity = AnimationActivity::Idle;
            driver.grip = 0.;
            driver.speed = 0.;
        }
        drive.active = arena;
        drive.destination = None;
        drive.facing = 0.;
        drive.locomotion = false;
        drive.performing = false;
        drive.airborne = 0.;
        drive.vertical_speed = 0.;
        state.tools.home = false;
        *tf = Transform::IDENTITY;
        driver.turntable_yaw = 0.;
        driver.target = None;
    }
    let dt = if driver.paused || state.tools.gallery || state.tools.import.is_some() {
        0.
    } else {
        time.delta_secs().min(0.06)
    };
    let count = bp.blueprint.attachments.len();
    if drive.last_parts.replace(count).is_some_and(|n| n < count) && !test && !driver.paused {
        drive.response = 0.36;
    }
    if !test {
        if drive.locomotion || drive.performing {
            driver.activity = AnimationActivity::Idle;
            driver.grip = 0.;
            driver.speed = 0.;
        }
        drive.locomotion = false;
        drive.performing = false;
        drive.airborne = 0.;
        drive.vertical_speed = 0.;
        if drive.response > 0. {
            drive.response = (drive.response - dt).max(0.);
            driver.expression =
                if drive.response > 0. { CreatureExpression::Curious } else { CreatureExpression::Neutral };
            let k = (drive.response * std::f32::consts::PI / 0.36).sin().max(0.) * 0.045;
            // A released hold or tilt must not float through the bounce.
            tf.translation = Vec3::ZERO;
            tf.rotation = Quat::IDENTITY;
            tf.scale = Vec3::new(1. - k * 0.42, 1. + k, 1. - k * 0.42);
        } else if *tf != Transform::IDENTITY {
            *tf = Transform::IDENTITY;
        }
    } else {
        drive.response = 0.;
        if enabled && arena && !state.tools.over_ui && state.left(&mouse).press {
            if let (Ok((cam, view)), Ok(window)) = (camera.single(), windows.single()) {
                drive.destination =
                    state.cursor(window).and_then(|p| cam.viewport_to_world(view, p).ok()).and_then(goal);
                if drive.destination.is_some() {
                    driver.paused = false;
                }
            }
        }
        let mut pos = tf.translation.xz();
        let run = state.tools.sprint || keys.any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]);
        let moving = arena && dt > 0. && drive.walk(&mut pos, axis2, orbit.yaw, run, dt);
        let animate = state.tools.dance || state.tools.sing;
        let t = driver.time_sec;
        let jump_clicked = dt > 0. && std::mem::take(&mut state.tools.jump);
        drive.jump(jump_clicked, dt);
        let water = arena && pos.distance(POOL) < 1.15;
        let mut height = if arena { terrain(pos).height } else { 0. } + drive.airborne;
        let mut lean = 0.;
        if moving {
            driver.turntable_spin_rad_per_sec = 0.;
            driver.turntable_yaw = 0.;
            driver.activity = AnimationActivity::Moving;
            driver.grip = 0.;
            driver.speed = if water {
                0.34
            } else if run {
                1.
            } else {
                0.45
            };
            state.tools.dance = false;
            state.tools.sing = false;
        } else if animate {
            driver.activity = AnimationActivity::Signaling;
            driver.speed = 0.;
            lean = if state.tools.dance { 0.158 * (t * 5.4).sin() } else { 0.056 * (t * 3.2).cos() };
            height += if state.tools.dance { 0.14 * (t * 5.4).sin().abs() } else { 0.012 * (t * 8.7).cos().abs() };
            driver.grip = 0.5 + (t * 4.7).cos() * 0.5;
        } else if (drive.locomotion || drive.performing) && dt > 0. {
            driver.activity = AnimationActivity::Idle;
            driver.speed = 0.;
            driver.grip = 0.;
        }
        if dt > 0. {
            drive.locomotion = moving;
            drive.performing = animate && !moving;
        }
        if water {
            height += 0.035 + 0.013 * (t * 3.).cos();
        }
        tf.translation = Vec3::new(pos.x, height, pos.y);
        tf.rotation = Quat::from_rotation_y(drive.facing) * Quat::from_rotation_z(lean);
        tf.scale = Vec3::ONE;
        if arena {
            let target = Vec3::new(pos.x, terrain(pos).height + 0.56, pos.y);
            orbit.target = if reset { target } else { orbit.target.lerp(target, 1. - (-8. * dt).exp()) };
            driver.target = if driver.activity == AnimationActivity::Interacting && pos.distance(DUMMY) < 0.96 {
                Some(tf.rotation.inverse() * (Vec3::new(DUMMY.x, 0.77, DUMMY.y) - tf.translation))
            } else {
                None
            };
        }
    }
    let needs_ground = arena && drive.airborne <= 0. && !state.tools.dance;
    if needs_ground && !grounded {
        commands.entity(id).insert(CreatureGround::new(|p| Some(terrain(p.xz()))));
    } else if !needs_ground && grounded {
        commands.entity(id).remove::<CreatureGround>();
    }
    if test && state.tools.companion {
        let side = Vec3::new(orbit.yaw.cos(), 0., -orbit.yaw.sin());
        let mut dst = tf.translation + 0.58 * side + tf.rotation * Vec3::Z * 0.26;
        dst.y = if arena { terrain(dst.xz()).height } else { 0. };
        let source = if bank.active_form == CreatureFormId::Baby { &bp.blueprint } else { &bank.baby };
        if let Ok((fe, mut child, mut child_driver, mut mesh, f_grounded)) = follower.single_mut() {
            if arena && !f_grounded {
                commands.entity(fe).insert(CreatureGround::new(|p| Some(terrain(p.xz()))));
            } else if !arena && f_grounded {
                commands.entity(fe).remove::<CreatureGround>();
            }
            if (bank.is_changed() || bp.is_changed()) && mesh.blueprint != *source {
                mesh.blueprint = source.clone();
                mesh.mark_dirty();
            }
            child.translation = child.translation.lerp(dst, 1. - (-5.5 * dt).exp());
            child.rotation = child.rotation.slerp(tf.rotation, 1. - (-5. * dt).exp());
            let different = driver.activity != child_driver.activity || driver.expression != child_driver.expression;
            if different && drive.imitating.is_none() {
                drive.imitating = Some((driver.activity, driver.expression, 0.24));
            }
            if let Some((a, e, wait)) = drive.imitating {
                drive.imitating = if wait <= dt {
                    child_driver.activity = a;
                    child_driver.expression = e;
                    None
                } else {
                    Some((a, e, wait - dt))
                };
            }
            child_driver.speed = driver.speed;
            child_driver.paused = driver.paused;
            child_driver.turntable_yaw = driver.turntable_yaw;
        } else {
            drive.imitating = None;
            let mut child = commands.spawn((
                game::Owned,
                Follower,
                Name::new("Youngster"),
                RenderTier::Near,
                Transform::from_translation(dst),
                CreatureBlueprintComponent::new(source.clone()),
                CreatureAnimationDriver { visual_scale: 0.72, ..default() },
            ));
            if arena {
                child.insert(CreatureGround::new(|p| Some(terrain(p.xz()))));
            }
        }
    } else if let Ok((e, _, _, _, _)) = follower.single_mut() {
        commands.entity(e).try_despawn();
    }
}

#[test]
fn movement_follows_the_view_honors_ramp_and_returns_to_ground() {
    let mut d = Drive::default();
    let mut p = Vec2::ZERO;
    d.walk(&mut p, Vec2::NEG_Y, std::f32::consts::PI, false, 0.05);
    assert!(p.y > 0.);
    p = Vec2::new(0.7, RAMP_Z);
    for _ in 0..40 {
        d.walk(&mut p, Vec2::X, 0., false, 0.05);
    }
    assert!((terrain(p).height - HEIGHT).abs() < 0.001);
    d.jump(true, 0.02);
    assert!(d.airborne > 0.);
    for _ in 0..90 {
        d.jump(false, 0.02);
    }
    assert_eq!(d.airborne, 0.);
    // Stepping off the raised platform converts the vertical drop into smooth falling airborne height.
    p = Vec2::new(RAMP_HIGH + 0.5, RAMP_Z + 0.72);
    assert!((terrain(p).height - HEIGHT).abs() < 0.001);
    d.walk(&mut p, Vec2::Y, 0., false, 0.05);
    assert!(terrain(p).height < 0.05);
    assert!(d.airborne > 0.4, "stepping off platform should enter smooth fall, airborne={}", d.airborne);
    for _ in 0..90 {
        d.jump(false, 0.02);
    }
    assert_eq!(d.airborne, 0.);
    d.destination = Some(Vec2::new(-1., -0.5));
    p = Vec2::ZERO;
    for _ in 0..60 {
        d.walk(&mut p, Vec2::ZERO, 0., false, 0.025);
    }
    assert!(d.destination.is_none() && p.distance(Vec2::new(-1., -0.5)) < 0.06);
}

#[test]
fn far_clicks_land_on_the_raised_platform_and_ramp() {
    // A zoomed-out camera (framing::MAX_DISTANCE) aimed at the platform top.
    let top = Vec3::new(RAMP_HIGH + 0.55, HEIGHT, RAMP_Z);
    let back = Vec3::new(0., 0.35f32.sin(), 0.35f32.cos());
    let ray = Ray3d::new(top + back * framing::MAX_DISTANCE, Dir3::new(-back).unwrap());
    let hit = goal(ray).expect("far ray should land on the platform");
    assert!(hit.distance(top.xz()) < 0.02, "expected {:?}, got {hit:?}", top.xz());
    assert_eq!(terrain(hit).height, HEIGHT);
    // A grazing ray onto the ramp intersects the ramp, not the floor beneath it.
    let slope = HEIGHT / (RAMP_HIGH - RAMP_LOW);
    let mid = Vec3::new(1.69, (1.69 - RAMP_LOW) * slope, RAMP_Z);
    let dir = Vec3::new(0.05f32.cos(), -0.05f32.sin(), 0.);
    let ray = Ray3d::new(mid - dir * framing::MAX_DISTANCE, Dir3::new(dir).unwrap());
    let p = surface(ray).expect("grazing ray should meet the ramp");
    assert!(p.distance(mid) < 1e-3, "expected {mid:?}, got {p:?}");
    // Looking above the horizon still never lands.
    let up = Ray3d::new(Vec3::new(0., 2., 9.), Dir3::new(Vec3::new(0., 0.2, -1.)).unwrap());
    assert_eq!(surface(up), None);
}

#[test]
fn arena_exit_while_performing_jump_pause_and_follower_ground() {
    use bevy::ecs::system::RunSystemOnce;
    // 1. A far/high camera ray lands even though it starts beyond 180 raymarch steps (25.2m).
    let far_ray = Ray3d::new(Vec3::new(0.0, 35.0, 20.0), Dir3::new(Vec3::new(0.0, -35.0, -20.0)).unwrap());
    let hit = goal(far_ray).expect("far camera ray should land via analytic plane fallback");
    assert!(hit.length() < 0.1, "expected origin hit, got {hit:?}");

    // 2. Stage-mode exit while performing clears activity/grip/speed, paused jump waits, and Follower gets CreatureGround.
    let (mut app, _win, actor, _) = crate::editor::tests::pointer_fixture();
    let w = app.world_mut();
    w.init_resource::<Drive>();
    w.init_resource::<Time>();
    w.resource_mut::<Time>().advance_by(std::time::Duration::from_millis(33));

    // Enter TestDrive stage mode, start dancing (performing = true), then switch straight back to Sculpt.
    {
        let mut st = w.resource_mut::<StudioState>();
        st.active_tab = StudioTab::TestDrive;
        st.tools.arena = false;
        st.tools.dance = true;
    }
    w.run_system_once(update).unwrap();
    assert_eq!(w.get::<CreatureAnimationDriver>(actor).unwrap().activity, AnimationActivity::Signaling);
    w.resource_mut::<StudioState>().active_tab = StudioTab::Sculpt;
    w.run_system_once(update).unwrap();
    let drv = w.get::<CreatureAnimationDriver>(actor).unwrap();
    assert_eq!(drv.activity, AnimationActivity::Idle);
    assert_eq!(drv.grip, 0.0);
    assert_eq!(drv.speed, 0.0);

    // Clicking Jump while paused must preserve `state.tools.jump` until resumed, and Follower spawns grounded in arena.
    {
        let mut st = w.resource_mut::<StudioState>();
        st.active_tab = StudioTab::TestDrive;
        st.tools.arena = true;
        st.tools.dance = false;
        st.tools.companion = true;
        st.tools.jump = true;
    }
    w.get_mut::<CreatureAnimationDriver>(actor).unwrap().paused = true;
    w.run_system_once(update).unwrap();
    assert!(w.resource::<StudioState>().tools.jump, "jump click was silently swallowed while paused");
    let follower_grounded = w.query_filtered::<Has<CreatureGround>, With<Follower>>().single(w).unwrap();
    assert!(follower_grounded, "Follower should carry CreatureGround on frame 1 in arena");

    // Unpause -> queued jump executes cleanly.
    w.get_mut::<CreatureAnimationDriver>(actor).unwrap().paused = false;
    w.run_system_once(update).unwrap();
    assert!(!w.resource::<StudioState>().tools.jump);
    assert!(w.resource::<Drive>().airborne > 0.0);
}
