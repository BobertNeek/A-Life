//! Wet clay outside the solid infant. All lengths are in the owner's local
//! space. The envelope and pigments are sampled from this particular ball.
use super::{ease, pulse, Slip};
use bevy::{
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use std::f32::consts::{PI, TAU};

pub(super) const START: f32 = 2.84;
pub(super) const END: f32 = 6.52;

pub(super) struct Wheel {
    pub center: Vec3,
    pub half: Vec2,
    pub height: f32,
    pub floor: f32,
    // Linear colors of the actual painted surface. Even a completely
    // repainted import can shed different clay from its default coat.
    base: Vec3,
    swirl: Vec3,
    edge: Vec3,
}

impl Wheel {
    /// Keep a column of clay in contact with the belly while the legs
    /// unfold. A longer leg leaves more space to fill before footfall.
    pub(super) fn support(&self, t: f32) -> (f32, f32) {
        let height = (self.floor + self.height * 0.26).clamp(self.height * 0.47, self.height * 0.90);
        let start = 3.65 + 1.10 * ease(0.02, 0.37, self.floor / self.height);
        (height, ease(start, super::BASE_END, t))
    }

    pub fn measure(points: &[Vec3], painted: &[Slip]) -> Self {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for &p in points {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let half = ((hi - lo) * 0.5).xz().max(Vec2::splat(0.05));
        let height = hi.y.max(0.18);
        let floor = lo.y.clamp(0., height * 0.77);
        let mut colors: Vec<_> = painted.iter().map(|p| Vec4::from(p.pigment).truncate()).collect();
        // Pick real samples, preserving saturated spot/stripe colors.
        let light = |v: &Vec3| v.dot(Vec3::new(0.213, 0.715, 0.072));
        colors.sort_unstable_by(|a, b| light(a).total_cmp(&light(b)));
        let n = colors.len();
        let base = colors[n / 2];
        let edge = colors[n * 96 / 100];
        let swirl = colors[n * 3 / 100];
        Self { center: (lo + hi) * 0.5, half, height, floor, base, edge, swirl }
    }

    // A section leaves near the shoulder or hip and broadens as it peels
    // away. Its trailing end is pulled back into the body before the tip.
    fn curl(&self, arm: usize, u: f32, t: f32) -> (Vec3, Vec3, f32) {
        let k = arm as f32;
        let release = ease(START + 0.13 * k + 0.30 * u, 3.70 + 0.12 * k + 0.37 * u, t);
        let return_to_skin = ease(4.76 + 0.26 * u + 0.07 * k, 5.59 + 0.34 * u + 0.05 * k, t);
        let free = release * (1. - return_to_skin);
        let phase = (t - 3.) * 3.55 - k * 2.24;
        let a = phase + u * (4.85 + 1.27 * free + k * 0.49) + 0.17 * (8.0 * u - t * 6.).sin();
        let outward = Vec3::new(a.sin(), 0., a.cos());
        let ripple = (u * 12.6 + phase * 0.81).sin();
        let eddy = (25.1 * u - 0.66 * phase + k).cos();
        let ridge = (43.5 * u + 1.41 * phase).sin();
        let reach = free * (0.57 + 0.38 * u + 0.16 * ripple + 0.061 * eddy + 0.041 * ridge);
        let width = self.height * 0.23;
        let radii = self.half * (0.46 + 0.63 * free) + Vec2::splat(width * (reach + k * 0.093 * free));
        let level = match arm {
            0 => 0.04 + 0.77 * u,
            1 => 0.43 + 0.69 * u,
            _ => 0.12 + 0.76 * u,
        };
        let rise = level
            + 0.071 * ripple
            + 0.071 * (phase * 0.75).sin()
            + 0.033 * (a * 2.).sin()
            + 0.018 * eddy
            + 0.012 * ridge;
        let y = (0.33 + k * 0.11) * (1. - free) + (rise.max(0.055)) * free;
        let p = Vec3::new(self.center.x + outward.x * radii.x, self.height * y, self.center.z + outward.z * radii.y);
        (p, outward, free)
    }

    fn color(&self, wave: f32, vein: f32) -> Vec3 {
        let hue = self.base.lerp(self.swirl, ease(0.58, 0.98, wave) * 0.77);
        hue.lerp(self.edge, 0.92 * ease(0.66, 0.96, vein))
    }

    fn streamers(&self, buf: &mut ClayMesh, t: f32) {
        for arm in 0..3 {
            let k = arm as f32;
            let mut strip = None;
            for i in 0..=76 {
                let u = i as f32 / 76.;
                let (p, normal, free) = self.curl(arm, u, t);
                let tangent = (self.curl(arm, u + 0.003, t).0 - self.curl(arm, u - 0.003, t).0).normalize_or(Vec3::X);
                let up = normal.cross(tangent).normalize_or(Vec3::Y);
                let out = tangent.cross(up);
                let phase = 6.3 * u + k - t * 3.8;
                let theta = 0.56 * phase.sin() + 0.47 * (phase * 2.8 + k).cos() + 0.19 * (phase * 5.1).sin();
                let (s, c) = theta.sin_cos();
                let taper = (PI * u).sin().max(0.).sqrt();
                let thickness = self.height
                    * free
                    * taper
                    * [0.074, 0.065, 0.031][arm]
                    * (1. + 0.36 * (1.57 * phase).cos() + 0.19 * (4.3 * phase).sin() + 0.10 * (phase * 9.1).cos());
                let a = (c * out + s * up) * thickness * 0.52;
                let b = (c * up - s * out) * thickness;
                // A slightly fluted fold with marbling running lengthwise.
                buf.ring::<14>(&mut strip, |angle| {
                    let (y, x) = angle.sin_cos();
                    let fold = 0.28 * (y * 6. + phase).sin() + 0.14 * (angle * 3. - phase).cos();
                    let point = p + a * (x + fold) + b * (y + 0.085 * (angle * 3. + phase * 5.4).sin());
                    let color = self.color((angle * 2. + phase * 0.83).cos(), (angle * 3. + phase * 1.04 + fold).sin());
                    (point, color)
                });
            }
        }
    }

    fn pool(&self, buf: &mut ClayMesh, t: f32) {
        let spread = ease(2.93, 4.03, t) * (1. - ease(5.28, 6.40, t));
        let wave = t * 3.5;
        // Shallow, closed, scalloped puddle. Each radius undulates with
        // the rotation instead of just animating a circle's opacity.
        let mut surface = None;
        for i in 0..=16 {
            let v = i as f32 / 16.;
            buf.ring::<88>(&mut surface, |angle| {
                let (s, c) = angle.sin_cos();
                let ripple = (5. * angle - 0.82 * wave - 4.5 * v).cos();
                let lobe =
                    1. + 0.082 * (angle * 3. + wave * 0.18).sin() + 0.064 * ripple + 0.039 * (angle * 9. + wave).sin();
                let xy = (self.half + Vec2::splat(self.height * 0.30)) * lobe * spread * (v * PI).sin().max(0.).sqrt();
                let swirl = angle * 2. + v * 34. - wave;
                let depth = (0.024 + 0.008 * ripple + 0.004 * swirl.cos()) * ((v * PI).cos() + 1.);
                let point = Vec3::new(self.center.x + s * xy.x, self.height * spread * depth, self.center.z + c * xy.y);
                let color = self.color((swirl + angle).cos(), (swirl + 0.62 * ripple).sin());
                (point, color)
            });
        }
        // Narrow threads snap back from the spreading foot of the vessel.
        for j in 0..5 {
            let k = j as f32;
            let a = TAU * k / 5. + 0.33 * wave;
            let height = pulse(3.02 + k * 0.21, 5.41 + k * 0.15, t) * (0.87 + 0.13 * (wave + 2. * k).cos());
            let mut strip = None;
            for i in 0..=14 {
                let u = i as f32 / 14.;
                let phi = a + u * u * 1.36;
                let (s, c) = phi.sin_cos();
                let xz = (self.half + Vec2::splat(self.height * (0.14 - 0.09 * u))) * spread * Vec2::new(s, c);
                let radius = (0.006 + 0.054 * (1. - u).powi(3) + 0.011 * u.powi(9)) * self.height * height;
                let p =
                    Vec3::new(self.center.x + xz.x, self.height * height * (u * 0.53 + 0.016), self.center.z + xz.y);
                buf.ring::<9>(&mut strip, |a| {
                    let (s, c) = a.sin_cos();
                    (p + Vec3::new(c, 0., s) * radius, self.color(c, (a + u * 1.9).sin()))
                });
            }
        }
    }

    fn spatter(&self, buf: &mut ClayMesh, t: f32) {
        // Re-evaluate the launch point at emission time. Droplets retain
        // tangential velocity even as the ribbon reverses and draws in.
        for j in 0..80 {
            let k = j as f32;
            let launch = 3.32 + 2.29 * ((k * 0.618034).fract());
            let dt = t - launch;
            if !(0.0..0.85).contains(&dt) {
                continue;
            }
            let u = 0.08 + 0.88 * (0.3 + k * 0.754878).fract();
            let (origin, out, amount) = self.curl(j % 3, u, launch);
            let h = self.height;
            let speed = h * (0.33 + 0.34 * (k * 0.4329).fract());
            let mut velocity =
                Vec3::Y.cross(out) * speed + out * speed * 0.53 + Vec3::Y * h * (0.65 + 0.28 * (k * 2.4).sin());
            let mut p = origin + velocity * dt;
            p.y -= 2.88 * h * dt * dt;
            velocity.y -= 5.76 * h * dt;
            let weight = amount * ease(0., 0.058, dt) * (1. - ease(0.61, 0.84, dt));
            let radius = h * (0.006 + 0.017 * (k * 0.3167).fract()) * weight;
            if p.y <= 0. || radius < 0.0001 {
                continue;
            }
            let land = 1. - ease(0., 0.058 * h, p.y);
            let axis = velocity.normalize_or(Vec3::Y);
            let axis = axis.lerp(Vec3::NEG_Y, land).normalize_or(Vec3::Y);
            let (a, b) = axis.any_orthonormal_pair();
            let length = radius * (1.12 + 0.64 * velocity.length() / h) * (1. - 0.93 * land);
            let width = radius * (1. + 1.72 * land);
            let color = self.color(k.cos(), (k * 0.8).sin());
            let mut bead = None;
            for i in 0..=6 {
                let (r, y) = (PI * i as f32 / 6.).sin_cos();
                buf.ring::<8>(&mut bead, |theta| {
                    let (s, c) = theta.sin_cos();
                    (p + axis * length * y + (a * c + b * s) * width * r, color)
                });
            }
        }
    }

    pub fn surface(&self, t: f32) -> Mesh {
        let mut buf = ClayMesh::default();
        self.pool(&mut buf, t);
        self.streamers(&mut buf, t);
        self.spatter(&mut buf, t);
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, buf.positions)
            .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, buf.colors)
            .with_inserted_indices(Indices::U32(buf.indices));
        mesh.compute_area_weighted_normals();
        mesh
    }
}

#[derive(Default)]
struct ClayMesh {
    positions: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    indices: Vec<u32>,
}

impl ClayMesh {
    fn ring<const N: u32>(&mut self, last: &mut Option<u32>, sample: impl Fn(f32) -> (Vec3, Vec3)) {
        let start = self.positions.len() as u32;
        for i in 0..N {
            let (point, color) = sample(TAU * i as f32 / N as f32);
            self.positions.push(point.to_array());
            self.colors.push(color.extend(1.).to_array());
            if let Some(prev) = *last {
                let next = (i + 1) % N;
                self.indices.extend([prev + i, start + i, prev + next, prev + next, start + i, start + next]);
            }
        }
        *last = Some(start);
    }
}
