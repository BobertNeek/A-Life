//! Jointed ledges on the steep, non-walkable sides of the island.
//! Generate once in world coordinates, with separate bounds for each group.
use super::super::{falls::CHUTES, foliage::scatter, Fvr04ProductionRuntimeSceneRoot};
use super::TerrainMaterial;
use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use std::collections::BTreeMap;

#[derive(Default)]
struct Stone {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    indices: Vec<u32>,
}

impl Stone {
    fn face(&mut self, points: [Vec3; 4], tint: Vec3, wet: f32) {
        let [a, b, c, d] = points;
        let normal = (b - a).cross(c - a).normalize_or_zero();
        let other = (b - c).cross(d - c).normalize_or_zero();
        if normal == Vec3::ZERO || other == Vec3::ZERO {
            return;
        }
        let common = (normal + other).normalize_or(normal);
        let first = self.positions.len() as u32;
        for (p, n) in points.into_iter().zip([normal, common, common, other]) {
            self.positions.push(p.to_array());
            self.normals.push(n.to_array());
            self.colors.push(tint.extend(wet).to_array());
        }
        self.indices
            .extend([first, first + 1, first + 2, first + 2, first + 1, first + 3]);
    }

    // Build individual fractured slabs. Two broken bevels catch highlights,
    // while the cap and the underside meet the next band at different depths.
    fn slab(&mut self, center: Vec3, front: Vec3, half: Vec3, seed: u32, wet: f32) {
        let front = Quat::from_rotation_y((scatter(seed) - 0.5) * 0.84) * front;
        let side = Vec3::Y.cross(front);
        let tilt = (scatter(seed + 1) - 0.5) * 0.74;
        let lean = (scatter(seed + 2) - 0.5) * 0.53;
        // Exposed bedding dips down the slope. Erode one shoulder more
        // than the other, leaving wedges instead of level, square ledges.
        let dip = 0.12 + scatter(seed + 5) * 0.41;
        let shoulder = 0.38 + scatter(seed + 64) * 0.44;
        let crown = 0.09 + scatter(seed + 65) * 0.29;
        let hue = scatter(seed + 3);
        let pigment = Vec3::new(0.101, 0.115, 0.136).lerp(Vec3::new(0.256, 0.201, 0.149), hue)
            * (0.67 + 0.61 * scatter(seed + 4));
        let mut rings = [[Vec3::ZERO; 8]; 4];
        let mut caps = [Vec3::ZERO; 2];
        for (i, (x, z)) in [
            (-0.72, -0.9),
            (0.58, -0.9),
            (1., -0.49),
            (0.98, 0.52),
            (0.56, 1.),
            (-0.62, 0.94),
            (-0.97, 0.51),
            (-1., -0.48),
        ]
        .into_iter()
        .enumerate()
        {
            let k = seed + 6 + i as u32 * 7;
            let x = x + (scatter(k) - 0.5) * 0.31;
            let z = z + (scatter(k + 1) - 0.5) * 0.28;
            let top = 0.59 + scatter(k + 2) * 0.55;
            let bottom = -0.61 - scatter(k + 3) * 0.62;
            for (j, (y, r)) in [
                (bottom, 0.57 + 0.22 * scatter(k + 1)),
                (bottom + 0.26 + 0.29 * scatter(k + 2), 0.97),
                (top - 0.25 - 0.31 * scatter(k + 3), 0.94),
                (top, shoulder),
            ]
            .into_iter()
            .enumerate()
            {
                let width = r + (scatter(k + 4 + j as u32) - 0.5) * 0.23;
                let pos = center
                    + side * (half.x * (x * width + lean * y))
                    + front * (half.z * (z * width - 0.22 * y))
                    + Vec3::Y * (y * half.y + width * (tilt * x * half.x - dip * z * half.z));
                rings[j][i] = pos;
                if j == 0 || j == 3 {
                    caps[j / 3] += pos * 0.125;
                }
            }
        }
        for j in 0..3 {
            for i in 0..8 {
                let n = (i + 1) % 8;
                self.face(
                    [rings[j][i], rings[j + 1][i], rings[j][n], rings[j + 1][n]],
                    pigment * [0.49, 0.88, 1.02][j],
                    wet,
                );
            }
        }
        caps[1].y += crown * half.y;
        // Close the block even when viewed uphill from under an overhang.
        for (j, &ring) in [0, 3].iter().enumerate() {
            for i in 0..8 {
                let a = rings[ring][i];
                let b = rings[ring][(i + 1) % 8];
                let mut normal = (b - caps[j]).cross(a - caps[j]).normalize();
                if j == 0 {
                    normal = -normal;
                }
                let first = self.positions.len() as u32;
                for p in [caps[j], b, a] {
                    self.positions.push(p.to_array());
                    self.normals.push(normal.to_array());
                    self.colors.push(
                        (pigment * if j == 0 { 0.33 } else { 1.03 })
                            .extend(wet)
                            .to_array(),
                    );
                }
                if j == 0 {
                    self.indices.extend([first, first + 2, first + 1]);
                } else {
                    self.indices.extend([first, first + 1, first + 2]);
                }
            }
        }
    }

    fn mesh(self) -> Mesh {
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::RENDER_WORLD,
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.colors)
        .with_inserted_indices(Indices::U32(self.indices))
    }
}

fn terraces(surface: &alife_world::TerrainSurface) -> BTreeMap<(usize, usize), Stone> {
    let mut chunks = BTreeMap::<_, Stone>::new();
    // Sample a staggered grid. Large cuts run across the grade. The lower
    // bands are pushed into the hillside so the crags have buried roots.
    for row in (2..surface.depth - 2).step_by(2) {
        for col in (2..surface.width - 2).step_by(2) {
            let seed = (((row * surface.width + col) as u32) * 283) + 351;
            let x = surface.origin_x
                + (col as f32 + 0.42 * (scatter(seed) - 0.5) + 0.43 * ((row / 2) % 2) as f32)
                    * surface.spacing;
            let z = surface.origin_z
                + (row as f32 + 0.52 * (scatter(seed + 1) - 0.5)) * surface.spacing;
            let Some((y, [dx, dz])) = surface.sample(x, z) else {
                continue;
            };
            let slope = dx.hypot(dz);
            let in_gorge = z > -209. && z < -96. && x.abs() < 33.;
            let band = (x * 0.096 + z * 0.065).sin() * (z * 0.17 - x * 0.08).cos();
            let threshold = if in_gorge {
                0.56
            } else {
                0.97 + 0.31 * band + 0.37 * scatter(seed + 2)
            };
            if y < 4. || slope < threshold {
                continue;
            }
            if CHUTES.iter().any(|f| {
                let u = ((z - f.lip.z) / (f.impact.z - f.lip.z)).clamp(0., 1.);
                let mid = f.lip.lerp(f.impact, u);
                (mid.x - x).abs() < f.width * 0.5 + 4.6 && (mid.z - z).abs() < 4.0
            }) {
                continue;
            }
            let front = Vec3::new(-dx, 0., -dz).normalize();
            let side = Vec3::Y.cross(front);
            let center = Vec3::new(x, y, z);
            let height = (surface.spacing * slope).clamp(1.8, 9.7);
            let thickness = 1.08 + 1.18 * scatter(seed + 4);
            let group = chunks.entry((row / 32, col / 32)).or_default();
            let bands = if height > 5.4 {
                3
            } else if height > 3.2 {
                2
            } else {
                1
            };
            for j in 0..bands {
                let k = seed + 10 + j * 70;
                let t = (j as f32 + 0.5) / bands as f32 - 0.5;
                let rise = t * height * 1.73;
                let mut pos = center
                    + side * ((scatter(k) - 0.5) * 2.32)
                    + front * (0.17 - rise / slope)
                    + Vec3::Y * rise;
                // Anchor each offset band on the real surface, including
                // concave gullies. Leave space above it for trail crossings.
                let Some((bed, [sx, sz])) = surface.sample(pos.x, pos.z) else {
                    continue;
                };
                if sx.hypot(sz) < 0.54 {
                    continue;
                }
                pos.y = bed - 0.58;
                let half = Vec3::new(
                    3.2 + scatter(k + 1) * 2.64,
                    (height / bands as f32) * (0.64 + 0.61 * scatter(k + 2)),
                    thickness * (0.66 + 0.52 * scatter(k + 3)),
                );
                group.slab(pos, front, half, k + 4, 0.);
            }
        }
    }
    chunks
}

// Separate broken buttresses on both banks, open down the centre. The
// foreground boulders interrupt the spray at the actual impact elevation.
fn gorge() -> Stone {
    let mut stone = Stone::default();
    for (i, fall) in CHUTES.into_iter().enumerate() {
        let rise = fall.lip.y - fall.impact.y;
        for sign in [-1.0_f32, 1.] {
            let seed = 7109 + i as u32 * 8000 + if sign < 0. { 1 } else { 3920 };
            let front = Vec3::new(-0.44 * sign, 0., 1.).normalize();
            for j in 0..6 {
                let k = seed + j * 390;
                let t = (j as f32 + 0.41) / 6.;
                let mut mid = fall.lip.lerp(fall.impact, t);
                mid.z -= 1.0 + 1.7 * t;
                for m in 0..3 {
                    let s = k + m * 100;
                    let width = 2.05 + scatter(s) * 1.52;
                    let distance =
                        fall.width * 0.46 + width * 0.75 + m as f32 * 4.12 + 0.9 * scatter(s + 1);
                    let p = mid
                        + Vec3::new(
                            sign * distance,
                            scatter(s + 2) - 0.64,
                            scatter(s + 3) * 1.85,
                        );
                    stone.slab(
                        p,
                        front,
                        Vec3::new(
                            width,
                            rise * (0.112 + 0.033 * scatter(s + 4)),
                            1.67 + 1.25 * scatter(s + 5),
                        ),
                        s + 8,
                        1. - m as f32 * 0.42,
                    );
                }
            }
            for j in 0..11 {
                let s = seed + 2470 + j * 108;
                let scale = 0.34 + 1.31 * scatter(s);
                let x = sign * (fall.width * 0.33 + scatter(s + 1) * 3.8);
                let p = fall.impact + Vec3::new(x, 0.04 - scale * 0.38, scatter(s + 2) * 4.5 - 2.2);
                stone.slab(
                    p,
                    front,
                    Vec3::new(scale, scale * 0.95, scale * 0.83),
                    s + 10,
                    1.,
                );
            }
        }
    }
    stone
}

pub(super) fn spawn(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    material: &Handle<TerrainMaterial>,
    surface: &alife_world::TerrainSurface,
) {
    for stone in terraces(surface)
        .into_values()
        .chain(std::iter::once(gorge()))
    {
        if stone.positions.is_empty() {
            continue;
        }
        commands.spawn((
            Name::new("Island fractured stone"),
            Mesh3d(meshes.add(stone.mesh())),
            MeshMaterial3d(material.clone()),
            bevy::picking::Pickable::IGNORE,
            Fvr04ProductionRuntimeSceneRoot,
        ));
    }
}

#[test]
fn ledges_have_closed_caps_and_finite_facets() {
    let stone = gorge();
    assert_eq!(stone.positions.len(), 3 * 2 * (18 + 11) * 144);
    assert!(stone
        .normals
        .iter()
        .all(|n| Vec3::from_array(*n).is_normalized()));
    for face in stone.indices.chunks_exact(3) {
        let at = |i: usize| Vec3::from_array(stone.positions[face[i] as usize]);
        let normal = Vec3::from_array(stone.normals[face[0] as usize]);
        assert!((at(1) - at(0)).cross(at(2) - at(0)).dot(normal) > 0.);
    }
}
