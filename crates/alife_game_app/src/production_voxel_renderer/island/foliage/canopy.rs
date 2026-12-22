//! Distant trees in authored local metres with bent normal fields.
use super::scatter;
use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::{Mesh, Quat, Vec3},
};
use std::collections::BTreeMap;
use std::f32::consts::TAU;

pub(super) fn species(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "hearth_oak" => "hearth-oak",
        "autumn_maple" => "autumn-maple",
        "highland_pine" => "highland-pine",
        "silver_birch" => "silver-birch",
        "river_willow" => "river-willow",
        "coastal_cypress" => "coastal-cypress",
        "golden_peach_tree" => "golden-peach-tree",
        "lantern_pear_tree" => "lantern-pear-tree",
        "sun_fig_tree" => "sun-fig-tree",
        _ => return None,
    })
}

pub(super) fn batches(village: Option<&alife_world::Village>) -> impl Iterator<Item = (&'static str, Mesh)> {
    let mut forest = BTreeMap::<_, Branches>::new();
    for (i, row) in alife_world::island_dressing::island_dressing().iter().enumerate() {
        if village.is_some_and(|v| !v.includes_row(i)) {
            continue;
        }
        let Some(sp) = species(&row.kind) else { continue };
        let b = forest.entry(sp).or_default();
        (b.root, b.yaw, b.scale) = (Vec3::from_array(row.position), Quat::from_rotation_y(row.yaw), row.scale);
        b.tree(sp, (i as u32).wrapping_mul(673));
    }
    forest.into_iter().map(|(sp, b)| {
        (
            sp,
            Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
                .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, b.points)
                .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, b.normals)
                .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, b.colors)
                .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, b.uv)
                .with_inserted_attribute(Mesh::ATTRIBUTE_UV_1, b.roots)
                .with_inserted_indices(Indices::U32(b.indices)),
        )
    })
}

#[derive(Default)]
struct Branches {
    points: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    uv: Vec<[f32; 2]>,
    roots: Vec<[f32; 2]>,
    indices: Vec<u32>,
    root: Vec3,
    yaw: Quat,
    scale: f32,
    tint: Vec3,
}

fn radial(a: f32) -> Vec3 {
    Vec3::new(a.cos(), 0., a.sin())
}
const BARK: Vec3 = Vec3::new(0.069, 0.043, 0.026);
const TURN: f32 = 2.399963;

impl Branches {
    fn vertex(&mut self, p: Vec3, n: Vec3, dye: Vec3, uv: [f32; 2], leaf: bool) {
        self.points.push((self.root + self.yaw * p * self.scale).to_array());
        self.normals.push((self.yaw * n.normalize()).to_array());
        self.colors.push(dye.extend(f32::from(leaf)).to_array());
        self.uv.push(uv);
        self.roots.push([self.root.x, self.root.z]);
    }

    fn wood(&mut self, from: Vec3, to: Vec3, radius: f32, dye: Vec3) {
        let (base, axis) = (self.points.len() as u32, Quat::from_rotation_arc(Vec3::Y, (to - from).normalize()));
        for i in 0..3 {
            let n = axis * radial(i as f32 * TAU / 3.);
            self.vertex(from + n * radius, n, dye * 0.74, [0.; 2], false);
            self.vertex(to + n * radius * 0.34, n, dye, [0.; 2], false);
            let (a, b) = (base + 2 * i, base + 2 * ((i + 1) % 3));
            self.indices.extend([a, a + 1, b, b, a + 1, b + 1]);
        }
    }

    fn spray(&mut self, stem: Vec3, tip: Vec3, wing: Vec3, light: f32, pendant: bool) {
        let (base, side, n, color) =
            (self.points.len() as u32, wing.normalize(), Vec3::Y + (tip - stem).normalize() * 0.65, self.tint * light);
        let (v, u) = (f32::from(pendant), f32::from(scatter(base) < 0.5));
        let shift = if pendant { 0.0 } else { (1. - 2. * u) * 0.36 };
        for (p, t, gain) in [(stem + wing * shift, 1. - v, 0.48), (tip, v, if pendant { 0.69 } else { 1.24 })] {
            self.vertex(p - wing, n - side * 0.62, color * gain, [u, t], true);
            self.vertex(p + wing, n + side * 0.62, color * gain, [1. - u, t], true);
        }
        self.indices.extend([base, base + 1, base + 2, base + 2, base + 1, base + 3]);
    }

    fn tree(&mut self, species: &str, seed: u32) {
        let up = Vec3::Y;
        let hue = scatter(seed);
        self.tint =
            Vec3::new(0.45 + 0.25 * hue, 0.59 + hue * 0.13, 0.49 - hue * 0.10) * (0.87 + scatter(seed + 1) * 0.27);
        let (lean, breadth, stature) =
            (radial(scatter(seed + 301) * TAU), 0.90 + 0.19 * scatter(seed + 302), 0.94 + 0.12 * scatter(seed + 303));
        match species {
            "highland-pine" => {
                let top = Vec3::new(0.42, 13.3 * stature, 0.19) + lean * 0.58;
                self.wood(-up * 0.33, top, 0.40, BARK);
                for i in 0..76 {
                    let t = i as f32 / 75.;
                    let out = radial(i as f32 * TURN + 0.47 * scatter(seed + i + 170));
                    let reach = (4.52 - 3.94 * t) * breadth * (0.71 + 0.43 * scatter(seed + 2 + i));
                    let start = top * (0.228 + 0.753 * t);
                    let end =
                        start + out * reach - up * (reach * (0.36 + 0.29 * scatter(seed + i + 330)) - 0.72 * t * t);
                    self.spray(
                        start,
                        end,
                        (up.cross(out) + up * (scatter(seed + 84 + i) - 0.5)) * reach * 0.45,
                        0.58 + 0.61 * t,
                        false,
                    );
                }
            }
            "silver-birch" => {
                self.tint *= Vec3::new(1.23, 1.09, 1.04);
                for i in 0..3 {
                    let out = radial(-0.28 + i as f32 * TAU / 3.);
                    let (foot, top) = (
                        out * 0.64 - up * 0.24,
                        out * (2.34 * breadth) + up * (8.19 - i as f32 * 0.55) * stature + lean * 0.41,
                    );
                    self.wood(foot, top, 0.224, Vec3::new(0.32, 0.29, 0.23));
                    for j in 0..24 {
                        let (t, bud) = (j as f32 / 23., seed + 31 * i + j);
                        let dir = radial(j as f32 * TURN + i as f32 + 0.7 * scatter(bud + 100));
                        let start = foot.lerp(top, 0.36 + 0.57 * t);
                        self.spray(
                            start,
                            start + dir * (1.70 - 0.46 * t) + up * (0.32 + 1.16 * scatter(bud)),
                            up.cross(dir) + up * (scatter(bud + 200) - 0.5),
                            0.62 + 0.51 * t,
                            false,
                        );
                    }
                }
            }
            "coastal-cypress" => {
                let fork = Vec3::new(0.2, 2.84, -0.15);
                self.wood(-up * 0.28, fork + up * 0.18, 0.68, BARK);
                for i in 0..8 {
                    let end = Vec3::new(2.57, 4.29 + 3.28 * scatter(seed + 2 + i), -0.23)
                        + radial(i as f32 * TURN + 0.35 * scatter(seed + 11 + i)) * Vec3::new(3.75, 0., 2.16) * breadth;
                    self.wood(fork, end, 0.28, BARK);
                    for j in 0..7 {
                        let (bud, dir) = (seed + 21 + i * 7 + j, radial(j as f32 * TURN + i as f32));
                        self.spray(
                            end - dir * 0.67,
                            end + dir * 1.95 + Vec3::new(0.75, 0.37 + 1.84 * scatter(bud), -0.13),
                            up.cross(dir) * 1.56 + up * (scatter(bud + 84) - 0.5),
                            0.15 * end.y,
                            false,
                        );
                    }
                }
            }
            _ => {
                let willow = species == "river-willow";
                let (span, h, radius) = match species {
                    "river-willow" => (5.9, 9.0, 0.82),
                    "hearth-oak" => (5.72, 10.1, 0.91),
                    "autumn-maple" => (3.9, 10.4, 0.46),
                    "lantern-pear-tree" => (3.02, 6.19, 0.27),
                    "golden-peach-tree" => (2.15, 4.25, 0.21),
                    _ => (3.22, 4.42, 0.24),
                };
                let (b, s, ln) = if willow {
                    (0.5 + 0.5 * breadth, 0.5 + 0.5 * stature, lean * 0.5)
                } else {
                    (breadth, stature, lean)
                };
                let (width, height) = (span * b, h * s);
                let axis = Vec3::new(width * 0.11, height, -width * 0.059) + ln * width * 0.09;
                self.wood(-up * 0.24, axis * 0.74, radius, BARK);
                for i in 0..8 {
                    let (dir, t) = (radial(i as f32 * TURN + 0.38 * scatter(seed + 10 + i)), i as f32 / 7.);
                    let at = axis * (0.44 + 0.24 * t + 0.10 * scatter(seed + i + 1))
                        + dir
                            * width
                            * (if willow { 0.57 } else { 0.58 - 0.38 * t })
                            * (0.87 + 0.25 * scatter(seed + i + 21));
                    self.wood(axis * (0.26 + 0.26 * t), at, radius * 0.4, BARK);
                    self.spray(
                        axis * 0.57,
                        at + up * height * 0.19,
                        up.cross(dir) * width * 0.28,
                        0.71 + 0.19 * t,
                        false,
                    );
                    for j in 0..if willow { 3 } else { 7 } {
                        let bud = seed + i * 8 + j + 31;
                        let d = radial(j as f32 * TURN + i as f32 + scatter(bud) * 0.61);
                        let tip = at
                            + d * width * (0.31 + 0.13 * scatter(bud + 128))
                            + up * height * (0.025 + 0.245 * scatter(bud + 64));
                        self.spray(
                            at - d * width * 0.15,
                            tip,
                            (up.cross(d) + up * (scatter(bud + 192) - 0.5)) * width * 0.315,
                            0.67 + 0.41 * t,
                            false,
                        );
                    }
                    if willow {
                        for j in 0..6 {
                            let (bud, d) = (seed + i * 6 + j + 330, radial(i as f32 * TURN + (j as f32 - 2.5) * 0.24));
                            let stem = at + d * (0.98 + 0.81 * scatter(bud)) + up * (0.83 + 0.89 * scatter(bud + 48));
                            let drop = (2.82 + 2.45 * scatter(bud + 96)).min(stem.y - 0.58);
                            self.spray(stem, stem + d * 0.78 - up * drop, up.cross(d) * 1.31, 1.02, true);
                        }
                    }
                }
            }
        }
    }
}
