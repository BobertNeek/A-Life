//! Distant trees in authored local metres. Each spray carries a whole textured
//! branch and a bent normal field, avoiding a faceted crown or a facing billboard.
use super::scatter;
use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::{Mesh, Quat, Vec3},
};
use std::collections::BTreeMap;

pub(super) fn batches() -> impl Iterator<Item = (&'static str, Mesh)> {
    let mut forest = BTreeMap::<_, Branches>::new();
    for (i, row) in alife_world::island_dressing::island_dressing()
        .iter()
        .enumerate()
    {
        let species = match row.kind.as_str() {
            "hearth_oak" => "hearth-oak",
            "autumn_maple" => "autumn-maple",
            "highland_pine" => "highland-pine",
            "silver_birch" => "silver-birch",
            "river_willow" => "river-willow",
            "coastal_cypress" => "coastal-cypress",
            "golden_peach_tree" | "lantern_pear_tree" | "sun_fig_tree" => "sun-fig-tree",
            _ => continue,
        };
        let batch = forest.entry(species).or_default();
        batch.root = Vec3::from_array(row.position);
        batch.yaw = Quat::from_rotation_y(row.yaw);
        batch.scale = row.scale;
        batch.tree(species, (i as u32).wrapping_mul(673));
    }
    forest.into_iter().map(|(species, b)| {
        let mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::RENDER_WORLD,
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, b.points)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, b.normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, b.colors)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, b.uv)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_1, b.roots)
        .with_inserted_indices(Indices::U32(b.indices));
        (species, mesh)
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

fn radial(angle: f32) -> Vec3 {
    Vec3::new(angle.cos(), 0., angle.sin())
}

const BARK: Vec3 = Vec3::new(0.069, 0.043, 0.026);
const TURN: f32 = 2.399963;

impl Branches {
    fn vertex(&mut self, p: Vec3, n: Vec3, dye: Vec3, uv: [f32; 2], leaf: bool) {
        self.points
            .push((self.root + self.yaw * p * self.scale).to_array());
        self.normals.push((self.yaw * n.normalize()).to_array());
        self.colors.push(dye.extend(f32::from(leaf)).to_array());
        self.uv.push(uv);
        self.roots.push([self.root.x, self.root.z]);
    }

    fn wood(&mut self, from: Vec3, to: Vec3, radius: f32, dye: Vec3) {
        let base = self.points.len() as u32;
        let axis = Quat::from_rotation_arc(Vec3::Y, (to - from).normalize());
        for i in 0..3 {
            let n = axis * radial(i as f32 * std::f32::consts::TAU / 3.);
            self.vertex(from + n * radius, n, dye * 0.74, [0.; 2], false);
            self.vertex(to + n * radius * 0.34, n, dye, [0.; 2], false);
            let a = base + 2 * i;
            let b = base + 2 * ((i + 1) % 3);
            self.indices.extend([a, a + 1, b, b, a + 1, b + 1]);
        }
    }

    // The texture's stem starts at v=1. Willow pendants grow from v=0.
    fn spray(&mut self, stem: Vec3, tip: Vec3, wing: Vec3, light: f32, pendant: bool) {
        let base = self.points.len() as u32;
        let side = wing.normalize();
        let n = Vec3::Y + (tip - stem).normalize() * 0.49;
        let color = self.tint * light;
        let v = f32::from(pendant);
        for (p, t, gain) in [
            (stem, 1. - v, 0.52),
            (tip, v, if pendant { 0.69 } else { 1.16 }),
        ] {
            self.vertex(p - wing, n - side * 0.46, color * gain, [0., t], true);
            self.vertex(p + wing, n + side * 0.46, color * gain, [1., t], true);
        }
        self.indices
            .extend([base, base + 1, base + 2, base + 2, base + 1, base + 3]);
    }

    fn tree(&mut self, species: &str, seed: u32) {
        let up = Vec3::Y;
        let hue = scatter(seed);
        self.tint = Vec3::new(0.41 + 0.22 * hue, 0.64 + hue * 0.12, 0.46)
            * (0.85 + scatter(seed + 1) * 0.32);
        match species {
            "highland-pine" => {
                let top = Vec3::new(0.42, 13.3, 0.19);
                self.wood(-up * 0.33, top, 0.40, BARK);
                // Descending whorls. Offset each layer in azimuth to leave sky
                // windows between adjacent boughs even when viewed from above.
                for i in 0..56 {
                    let t = i as f32 / 55.;
                    let out = radial(i as f32 * TURN);
                    let reach = (4.36 - 3.58 * t) * (0.77 + 0.33 * scatter(seed + 2 + i));
                    let wing = (up.cross(out) + up * (scatter(seed + 84 + i) - 0.5)) * reach * 0.43;
                    let start = top * (0.228 + 0.766 * t);
                    let end = start + out * reach - up * (0.53 + 0.43 * reach);
                    self.spray(start, end, wing, 0.68 + 0.48 * t, false);
                }
            }
            "silver-birch" => {
                self.tint *= Vec3::new(1.23, 1.09, 1.04);
                for i in 0..3 {
                    let out = radial(-0.28 + i as f32 * std::f32::consts::TAU / 3.);
                    let foot = out * 0.64 - up * 0.24;
                    let top = out * 2.49 + up * (8.19 - i as f32 * 0.55);
                    self.wood(foot, top, 0.224, Vec3::new(0.32, 0.29, 0.23));
                    for j in 0..17 {
                        let t = j as f32 / 16.;
                        let dir = radial(j as f32 * TURN + i as f32);
                        let start = foot.lerp(top, 0.36 + 0.57 * t);
                        let tip = start
                            + dir * (1.58 - 0.47 * t)
                            + up * (0.25 + scatter(seed + 31 * i + j));
                        self.spray(start, tip, up.cross(dir) * 0.96, 0.70 + 0.37 * t, false);
                    }
                }
            }
            "coastal-cypress" => {
                let fork = Vec3::new(0.2, 2.84, -0.15);
                self.wood(-up * 0.28, fork + up * 0.18, 0.68, BARK);
                for i in 0..8 {
                    let d = radial(i as f32 * TURN);
                    let end = Vec3::new(2.57, 4.29 + 2.85 * scatter(seed + 2 + i), -0.23)
                        + d * Vec3::new(3.75, 0., 2.16);
                    self.wood(fork, end, 0.28, BARK);
                    for j in 0..5 {
                        let dir = radial(j as f32 * TURN + i as f32);
                        let tip = end + dir * 1.95 + Vec3::new(0.62, 0.98 + dir.z, -0.13);
                        self.spray(
                            end - dir * 0.67,
                            tip,
                            up.cross(dir) * 1.56,
                            0.15 * end.y,
                            false,
                        );
                    }
                }
            }
            _ => {
                let willow = species == "river-willow";
                let (width, height, radius) = match species {
                    "river-willow" => (5.9, 9.0, 0.82),
                    "hearth-oak" => (5.72, 10.1, 0.91),
                    "autumn-maple" => (3.9, 10.4, 0.46),
                    _ => (2.24, 4.24, 0.21),
                };
                let axis = Vec3::new(width * 0.11, height, -width * 0.059);
                self.wood(-up * 0.24, axis * 0.74, radius, BARK);
                for i in 0..8 {
                    let dir = radial(i as f32 * TURN);
                    let t = i as f32 / 7.;
                    let at = axis * (0.46 + 0.25 * t + 0.07 * scatter(seed + i + 1))
                        + dir * width * (if willow { 0.57 } else { 0.58 - 0.38 * t });
                    self.wood(axis * (0.26 + 0.26 * t), at, radius * 0.4, BARK);
                    for j in 0..5 {
                        let d = radial(j as f32 * TURN + i as f32);
                        let rise = 0.04 + 0.22 * scatter(seed + i * 8 + j + 18);
                        let tip = at + d * width * 0.38 + up * height * rise;
                        let wing = (up.cross(d) + up * (scatter(seed + 99 + i * 8 + j) - 0.5))
                            * width
                            * 0.315;
                        self.spray(at - d * width * 0.15, tip, wing, 0.67 + 0.41 * t, false);
                    }
                    if willow {
                        for j in 0..4 {
                            let d = radial(i as f32 * TURN + (j as f32 - 1.5) * 0.22);
                            let stem = at + d * 1.42 + up * 1.2;
                            let tip = stem + d * 0.78
                                - up * (2.49 + 2.49 * scatter(seed + i * 4 + j + 229));
                            self.spray(stem, tip, up.cross(d) * 1.22, 1.06, true);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn tree_sprays_are_finite_and_clip_as_one_unit() {
    for species in [
        "river-willow",
        "highland-pine",
        "silver-birch",
        "coastal-cypress",
        "hearth-oak",
        "autumn-maple",
        "sun-fig-tree",
    ] {
        let mut batch = Branches {
            root: Vec3::new(101., 3., -67.),
            scale: 1.,
            ..Default::default()
        };
        batch.tree(species, 673);
        assert!(batch.indices.len() <= 216 * 3);
        for tri in batch.indices.chunks_exact(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|index| {
                let i = index as usize;
                assert_eq!(batch.roots[i], [101., -67.]);
                assert!(Vec3::from_array(batch.normals[i]).is_normalized());
                Vec3::from_array(batch.points[i])
            });
            assert!((b - a).cross(c - a).length() > 0.0001);
        }
    }
}
