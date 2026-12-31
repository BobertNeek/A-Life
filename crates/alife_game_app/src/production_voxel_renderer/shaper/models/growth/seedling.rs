//! Temporary first growth in the authored leader's local space. All tints are linear RGB.
use super::ease;
use bevy::{
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use std::f32::consts::{PI, TAU};

const SIDES: u32 = 8;

#[derive(Default)]
struct Shoot {
    positions: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    indices: Vec<u32>,
}

impl Shoot {
    fn point(&mut self, p: Vec3, color: Vec3) -> u32 {
        self.positions.push(p.to_array());
        self.colors.push(color.extend(1.).to_array());
        self.positions.len() as u32 - 1
    }

    // Consecutive rings share the same frame, including through the bends of the leader.
    fn stalk(&mut self, axis: Vec3, rings: &[(Vec3, f32, Vec3)]) {
        let (u, v) = axis.any_orthonormal_pair();

        for (row, &(center, radius, tint)) in rings.iter().enumerate() {
            let start = self.positions.len() as u32;
            for i in 0..SIDES {
                // Stagger the rings so a ray aimed down the middle of the
                // stem cannot follow one shared triangle edge up its length.
                let phase = if row % 2 == 0 { 0. } else { 0.5 };
                let (s, c) = (TAU * (i as f32 + phase) / SIDES as f32).sin_cos();
                self.point(center + radius * (c * u + s * v), tint * (0.92 + 0.08 * c));
                if row > 0 {
                    let a = start + i;
                    let b = start + (i + 1) % SIDES;
                    self.indices.extend([a - SIDES, b - SIDES, a, a, b - SIDES, b]);
                }
            }
        }
    }

    fn finish(self) -> Mesh {
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.positions)
            .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.colors)
            .with_inserted_indices(Indices::U32(self.indices));
        if mesh.count_vertices() == 0 {
            mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, Vec::<[f32; 3]>::new());
        } else {
            mesh.compute_area_weighted_normals();
        }
        mesh
    }
}

struct Blade {
    // Half widths at eighths along the midrib, between pointed ends.
    widths: [f32; 7],
    tint: Vec3,
    lift: f32,
}

fn foliage(kind: &str) -> Blade {
    let (widths, tint, lift) = match kind {
        "hearth_oak" => ([0.13, 0.25, 0.19, 0.34, 0.24, 0.31, 0.18], [0.16, 0.43, 0.045], 0.),
        "silver_birch" => ([0.25, 0.36, 0.32, 0.31, 0.22, 0.17, 0.08], [0.25, 0.54, 0.09], 0.09),
        "autumn_maple" => ([0.16, 0.42, 0.27, 0.48, 0.19, 0.22, 0.09], [0.65, 0.28, 0.045], 0.06),
        "highland_pine" => ([0.05, 0.07, 0.08, 0.08, 0.07, 0.05, 0.03], [0.045, 0.32, 0.17], 0.32),
        "river_willow" => ([0.08, 0.13, 0.15, 0.14, 0.12, 0.09, 0.05], [0.21, 0.49, 0.15], -0.34),
        "coastal_cypress" => ([0.08, 0.12, 0.09, 0.12, 0.08, 0.09, 0.04], [0.06, 0.36, 0.22], 0.51),
        "lantern_pear_tree" => ([0.19, 0.29, 0.34, 0.33, 0.27, 0.18, 0.08], [0.15, 0.48, 0.065], 0.08),
        "golden_peach_tree" => ([0.11, 0.18, 0.21, 0.20, 0.16, 0.10, 0.05], [0.28, 0.47, 0.06], -0.13),
        "sun_fig_tree" => ([0.30, 0.43, 0.29, 0.42, 0.25, 0.27, 0.17], [0.085, 0.39, 0.085], -0.04),
        _ => unreachable!("only the nine tree species have a seedling"),
    };
    Blade { widths, tint: Vec3::from_array(tint), lift }
}

impl Blade {
    fn unfurl(&self, shoot: &mut Shoot, base: Vec3, yaw: f32, length: f32, open: f32) {
        let (s, c) = yaw.sin_cos();
        let out = Vec3::new(c, 0., s);
        let side = Vec3::Y.cross(out);
        let light = Vec3::new(0.68, 0.81, 0.15);
        let mut mid = base;
        let root = shoot.point(base, self.tint * 0.58);
        // Integrate the curling midrib. The margins fold in toward the vein before opening.
        for i in 0..8 {
            let t = (i + 1) as f32 / 8.;
            let pitch = (1. - open) * (1.20 + 0.65 * t) + open * (0.88 + self.lift - 1.40 * t);
            let (rise, run) = pitch.sin_cos();
            let along = out * run + Vec3::Y * rise;
            mid += along * (length / 8.);
            let row = shoot.positions.len() as u32;
            let tint = self.tint.lerp(light, 0.36 * t) * (0.74 + 0.26 * t);
            if i == 7 {
                shoot.point(mid, tint);
            } else {
                let normal = along.cross(side);
                let width = length * self.widths[i];
                for (x, shade) in [(-1_f32, 0.78), (-0.10, 1.), (0., 1.), (0.10, 0.93), (1., 0.69)] {
                    let fold = x.abs() * (0.76 - open) + x * (0.24 * t + 0.12 * s);
                    let rib = if x == 0. { 0.068 } else { 0. };
                    let p = mid + width * (side * x * (0.22 + 0.78 * open) + normal * (fold + rib));
                    shoot.point(p, if x == 0. { tint.lerp(light, 0.54) } else { tint * shade });
                }
            }
            for j in 0..4 {
                let b = row + j;
                if i == 0 {
                    shoot.indices.extend([root, b, b + 1]);
                } else if i == 7 {
                    shoot.indices.extend([b - 5, row, b - 4]);
                } else {
                    shoot.indices.extend([b - 5, b, b + 1, b - 5, b + 1, b - 4]);
                }
            }
        }
    }
}

pub(super) fn mesh(kind: &str, progress: f32, leader: [Vec3; 4]) -> Mesh {
    let mut shoot = Shoot::default();
    let blade = foliage(kind);
    let seed_leaf = Blade {
        widths: [0.17, 0.28, 0.34, 0.37, 0.36, 0.31, 0.22],
        tint: Vec3::new(0.31, 0.62, 0.075).lerp(blade.tint, 0.38),
        lift: 0.04,
    };
    let green = Vec3::new(0.18, 0.42, 0.045);
    let lime = Vec3::new(0.48, 0.72, 0.085);
    let flush = Vec3::new(0.90, 0.65, 0.11).lerp(blade.tint, 0.34);
    let vigor = ease(progress, 0., 0.33);
    let r = (0.037 + 0.032 * ease(progress, 0., 0.18)) * (1. - ease(progress, 0.12, 0.26));
    if r > 0.0005 {
        shoot.stalk(
            Vec3::Y,
            &[
                (leader[0], r, green * 0.52),
                (leader[1], r * 0.85, green * 0.82),
                (leader[2], r * 0.71, green),
                (leader[3], r * 0.47, lime),
            ],
        );
    }

    // A pointed terminal bud stays on the live tip through the woody handoff.
    let bud = (0.16 + 0.12 * vigor) * (1. - ease(progress, 0.36, 0.56));
    if bud > 0.001 {
        let axis = (leader[3] - leader[2]).normalize_or(Vec3::Y);
        let top = leader[3];
        shoot.stalk(
            axis,
            &[
                (top - axis * (0.09 * bud), bud * 0.12, green),
                (top + axis * (0.32 * bud), bud * 0.39, lime),
                (top + axis * (0.68 * bud), bud * 0.27, flush),
            ],
        );
        let tip = shoot.point(top + (axis + Vec3::X * 0.13) * bud, flush);
        for j in 0..SIDES {
            shoot.indices.extend([tip - SIDES + j, tip - SIDES + (j + 1) % SIDES, tip]);
        }
    }

    // Opposite seed leaves, then a spiral of true leaves along the last leader segment.
    for i in 0..9 {
        let pair = i < 2;
        let order = i as f32 - 2.;
        let birth = 0.018 + 0.034 * order;
        let open = if pair {
            1. - (0.20 - 0.13 * i as f32) * (1. - ease(progress, 0., 0.09))
        } else {
            ease(progress, birth, birth + 0.123)
        };
        let emerge = if pair { 1. } else { ease(progress, birth, birth + 0.092) };
        let fade = 0.32 + 0.013 * i as f32;
        let size = if pair { 0.39 + 0.14 * vigor } else { 0.44 + 0.42 * vigor };
        let length = size * emerge * (1. - ease(progress, fade, fade + 0.136));
        if length < 0.004 {
            continue;
        }
        let yaw = if pair { 0.37 + PI * i as f32 } else { 1.92 + order * 2.40 };
        let node = if pair { leader[2] } else { leader[2].lerp(leader[3], 0.16 + order * 0.132) };
        let (s, c) = yaw.sin_cos();
        let direction = Vec3::new(c, 1.24 - 0.69 * open, s).normalize();
        let base = node + direction * (length * 0.23);
        shoot.stalk(direction, &[(node, length * 0.041, green), (base, length * 0.022, lime)]);
        if pair {
            seed_leaf.unfurl(&mut shoot, base, yaw, length, open);
        } else {
            blade.unfurl(&mut shoot, base, yaw, length, open);
            if matches!(kind, "highland_pine" | "coastal_cypress") {
                for sign in [-1., 1.] {
                    blade.unfurl(&mut shoot, base, yaw + sign * 0.32 * open, length * 0.81, open);
                }
            }
        }
    }
    shoot.finish()
}

