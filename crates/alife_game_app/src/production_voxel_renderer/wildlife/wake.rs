//! A pair of low, broken crests following the swimmer's actual track.
use super::{
    island::water_surface::BakedWater, motion::smooth, Fvr04ProductionRuntimeSceneRoot,
    WildlifeActor,
};
use bevy::{
    asset::RenderAssetUsages,
    camera::{primitives::Aabb, visibility::NoAutoAabb},
    ecs::system::SystemParam,
    light::NotShadowCaster,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};

// Half a second at 20 Hz. Each arm has a trough, a pale crest and two soft edges.
const ROWS: usize = 11;
const VERTICES: usize = 2 * ROWS * 4;

#[derive(Clone, Copy)]
pub(super) struct Swimmer {
    id: u16,
    at: Vec3,
    distance: f32,
    swim: f32,
}

// The three home ranges are over 140 m apart. Keep a single mesh even if
// a future island puts two otters in the same pool.
pub(super) fn select(best: &mut Option<Swimmer>, id: u16, at: Vec3, swim: f32, eye: Vec3) {
    let distance = at.distance(eye);
    if distance < 60. && best.is_none_or(|other| distance < other.distance) {
        *best = Some(Swimmer {
            id,
            at,
            distance,
            swim,
        });
    }
}

struct Trail {
    id: u16,
    tick: u64,
    path: [Vec2; ROWS],
    steps: usize,
}

impl Trail {
    fn start(id: u16, tick: u64, at: Vec2) -> Self {
        Self {
            id,
            tick,
            path: [at; ROWS],
            steps: 0,
        }
    }

    fn advance(&mut self, id: u16, tick: u64, at: Vec2) -> f32 {
        let elapsed = tick.saturating_sub(self.tick);
        let old = self.path[0];
        let speed = old.distance(at) / (0.05 * elapsed.max(1) as f32);
        // Do not connect two different animals, a reload, or a long simulation skip.
        if id != self.id || !(1..=6).contains(&elapsed) || !(0.1..=4.).contains(&speed) {
            *self = Self::start(id, tick, at);
            return 0.;
        }
        let n = elapsed as usize;
        self.path.copy_within(..ROWS - n, n);
        for i in 0..n {
            self.path[i] = at.lerp(old, i as f32 / n as f32);
        }
        self.steps = (self.steps + n).min(ROWS - 1);
        self.tick = tick;
        speed
    }

    fn ribbon(
        &self,
        speed: f32,
        strength: f32,
        rain: bool,
        wet: impl Fn(Vec2) -> Option<(f32, f32)>,
    ) -> (Vec<[f32; 3]>, Vec<[f32; 4]>) {
        let mut points = Vec::with_capacity(VERTICES);
        let mut colors = Vec::with_capacity(VERTICES);
        let power = smooth(0.25, 2.6, speed);
        let intensity = strength * (0.28 + 0.72 * power) * if rain { 0.64 } else { 1. };
        // Near a slow turn the inside crest can fold across itself. Ease
        // its direction toward the chord through the recent swim path.
        let axis = (self.path[0] - self.path[self.steps]).normalize_or_zero();
        // Match the freshwater swell's positive X/Z drift. Only older ripples
        // drift appreciably, keeping the bow wave seated at the shoulders.
        let drift = Vec2::new(0.068, 0.38) * if rain { 1.25 } else { 1. };
        for side in [-1., 1.] {
            let start = points.len();
            let mut last_height = None;
            for i in 0..=self.steps {
                let u = i as f32 / (ROWS - 1) as f32;
                let tangent = (self.path[i.saturating_sub(1)] - self.path[(i + 1).min(self.steps)])
                    .normalize_or_zero();
                let forward = axis.lerp(tangent, 0.22 + 0.78 * power).normalize_or_zero();
                let age = i as f32 * 0.05;
                let phase =
                    (self.tick.wrapping_sub(i as u64) % 32) as f32 * std::f32::consts::TAU / 32.;
                let chop = (phase * 3. + side * 1.6).sin();
                let center = self.path[i] + forward * (0.36 - 0.89 * u) + drift * age;
                let lateral = forward.perp() * side;
                let spread = 0.66 * u + 0.34 * u.sqrt();
                let span = 0.12 + (0.43 + 0.32 * power) * spread + 0.024 * chop * u;
                let width = 0.038 + 0.09 * u + 0.016 * chop;
                let inside = center + lateral * (span - width);
                let outside = center + lateral * (span + width);
                // Stop each arm independently at the first exposed bank.
                let edge = wet(inside).zip(wet(outside));
                let Some(((lo, depth_a), (hi, depth_b))) = edge else {
                    break;
                };
                let height = (lo + hi) * 0.5;
                if last_height.is_some_and(|h: f32| (height - h).abs() > 0.16) {
                    break;
                }
                last_height = Some(height);
                let fade = smooth(0.08, 0.34, depth_a.min(depth_b))
                    * smooth(0., 0.14, u)
                    * smooth(1., 0.37, u)
                    * smooth(0., 3., self.steps as f32 - i as f32);
                let alpha = intensity * fade * (0.82 + 0.18 * chop);
                let foam = [0.68, 0.88, 0.91, 0.46 * alpha];
                for (t, rise, color) in [
                    (0., 0., [0.02, 0.11, 0.14, 0.]),
                    (0.32, 0., [0.02, 0.11, 0.14, 0.24 * alpha]),
                    (0.59, 0.018 * fade, foam),
                    (1., 0., [foam[0], foam[1], foam[2], 0.]),
                ] {
                    let p = inside.lerp(outside, t);
                    points.push([p.x, lo + (hi - lo) * t + rise + 0.005, p.y]);
                    colors.push(color);
                }
                if depth_a.min(depth_b) <= 0.08 {
                    break;
                }
            }
            // Also soften an abrupt cut at a missing water triangle. Pad
            // with invisible vertices so the index buffer stays fixed.
            for color in colors[start..].iter_mut().rev().take(4) {
                color[3] = 0.;
            }
            let end = start + VERTICES / 2;
            let point = points.last().copied().unwrap_or_default();
            points.resize(end, point);
            colors.resize(end, [0.; 4]);
        }
        (points, colors)
    }
}

#[derive(Component)]
struct Wake;

#[derive(SystemParam)]
pub(crate) struct Wakes<'w, 's> {
    trail: Local<'s, Option<Trail>>,
    meshes: Option<ResMut<'w, Assets<Mesh>>>,
    materials: Option<ResMut<'w, Assets<StandardMaterial>>>,
    wake: Query<
        'w,
        's,
        (&'static Mesh3d, &'static mut Visibility, &'static mut Aabb),
        (With<Wake>, Without<WildlifeActor>),
    >,
}

impl Wakes<'_, '_> {
    pub(super) fn clear(&mut self) {
        *self.trail = None;
        self.hide();
    }

    fn hide(&mut self) {
        for (_, mut visible, _) in &mut self.wake {
            visible.set_if_neq(Visibility::Hidden);
        }
    }

    pub(super) fn update(
        &mut self,
        commands: &mut Commands,
        swimmer: Swimmer,
        tick: u64,
        ground: &alife_world::TerrainSurface,
        water: &BakedWater,
        rain: bool,
    ) {
        let Swimmer {
            id,
            at,
            distance,
            swim,
        } = swimmer;
        let trail = self
            .trail
            .get_or_insert_with(|| Trail::start(id, tick, at.xz()));
        if trail.id == id && trail.tick == tick && trail.path[0] == at.xz() {
            return;
        }
        let speed = trail.advance(id, tick, at.xz());
        if trail.steps < 2 {
            self.hide();
            return;
        }
        let (Some(meshes), Some(materials)) = (&mut self.meshes, &mut self.materials) else {
            return;
        };
        let strength = swim * smooth(60., 35., distance);
        let (points, colors) = trail.ribbon(speed, strength, rain, |p| {
            let h = water.height(p);
            let depth = h - ground.bed_height(p.x, p.y)?;
            (h > 0. && depth > 0.).then_some((h, depth))
        });
        if colors.iter().all(|color| color[3] == 0.) {
            self.hide();
            return;
        }
        let bounds = Aabb {
            center: at.into(),
            half_extents: bevy::math::Vec3A::splat(4.),
        };
        let write = |mesh: &mut Mesh| {
            mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, points);
            mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
        };
        if let Ok((handle, mut visible, mut aabb)) = self.wake.single_mut() {
            if let Some(mesh) = meshes.get_mut(&handle.0) {
                write(mesh);
                *aabb = bounds;
                visible.set_if_neq(Visibility::Inherited);
            }
            return;
        }
        let mut mesh = topology();
        write(&mut mesh);
        commands.spawn((
            Wake,
            Name::new("Otter wake"),
            Fvr04ProductionRuntimeSceneRoot,
            Mesh3d(meshes.add(mesh)),
            bounds,
            NoAutoAabb,
            MeshMaterial3d(materials.add(StandardMaterial {
                alpha_mode: AlphaMode::Blend,
                // The blended inland sheet is sorted by its island-wide
                // bounds center, up to 115 m away from the river swimmer.
                depth_bias: 128.,
                perceptual_roughness: 0.55,
                reflectance: 0.23,
                ..default()
            })),
            NotShadowCaster,
            bevy::picking::Pickable::IGNORE,
        ));
    }
}

fn indices() -> Vec<u16> {
    let mut indices = Vec::with_capacity((ROWS - 1) * 36);
    for arm in 0..2 {
        for row in 0..ROWS - 1 {
            for k in 0..3 {
                let a = ((arm * ROWS + row) * 4 + k) as u16;
                let b = a + 4;
                if arm == 0 {
                    indices.extend([a, a + 1, b, a + 1, b + 1, b]);
                } else {
                    indices.extend([a, b, a + 1, a + 1, b, b + 1]);
                }
            }
        }
    }
    indices
}

fn topology() -> Mesh {
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0., 1., 0.]; VERTICES])
    .with_inserted_indices(Indices::U16(indices()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skipped_ticks_interpolate_but_jumps_and_changes_restart_the_wake() {
        let mut trail = Trail::start(25, 1, Vec2::ZERO);
        let speed = trail.advance(25, 4, Vec2::X * 0.3);
        assert!((speed - 2.).abs() < 0.001);
        assert!(trail.path[1].distance(Vec2::X * 0.2) < 0.001);
        for (id, tick, x) in [(25, 5, 8.), (27, 6, 8.1), (27, 1, 8.2), (27, 2, 8.2)] {
            assert_eq!(trail.advance(id, tick, Vec2::X * x), 0.);
            assert_eq!(trail.steps, 0);
        }
    }

    #[test]
    fn crests_fade_at_the_bank_and_never_restart_beyond_a_gap() {
        let mut trail = Trail::start(27, 0, Vec2::ZERO);
        for tick in 1..=10 {
            trail.advance(27, tick, Vec2::X * (tick as f32 * 0.1));
        }
        let (points, colors) = trail.ribbon(2., 1., false, |p| {
            (!(0.25..0.6).contains(&p.x)).then_some((18., 1.))
        });
        assert_eq!(points.len(), VERTICES);
        assert_eq!(colors.len(), VERTICES);
        for arm in colors.chunks_exact(VERTICES / 2) {
            assert!(arm.iter().any(|rgba| rgba[3] > 0.1));
            assert!(arm[4 * 4..].iter().all(|rgba| rgba[3] == 0.));
        }
        for (p, rgba) in points.iter().zip(&colors) {
            assert!(rgba[3] == 0. || p[0] >= 0.6 && (18.0..18.03).contains(&p[1]));
        }
    }

    #[test]
    fn visible_faces_stay_up_through_the_otters_turn() {
        let indices = indices();
        let mut trail = Trail::start(27, 0, Vec2::new(0., 5.2));
        for tick in 1..=240 {
            let phase = tick as f32 * 0.05 * 0.53;
            let speed = trail.advance(27, tick, Vec2::new(0.75 * phase.sin(), 5.2 * phase.cos()));
            let (points, colors) = trail.ribbon(speed, 1., true, |_| Some((18., 2.)));
            for tri in indices.chunks_exact(3) {
                if tri.iter().any(|&i| colors[i as usize][3] > 0.) {
                    let [a, b, c] =
                        [tri[0], tri[1], tri[2]].map(|i| Vec3::from_array(points[i as usize]));
                    assert!((b - a).cross(c - a).y > 0.);
                }
            }
        }
    }
}
