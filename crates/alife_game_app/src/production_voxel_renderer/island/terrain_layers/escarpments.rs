//! Jointed ledges on the steep, non-walkable sides of the island.
use super::super::{falls::CHUTES, foliage::scatter, Fvr04ProductionRuntimeSceneRoot};
use super::TerrainMaterial;
use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use std::collections::BTreeMap;

const SLAB_RING: [(f32, f32); 8] =
    [(-0.72, -0.9), (0.58, -0.9), (1., -0.49), (0.98, 0.52), (0.56, 1.), (-0.62, 0.94), (-0.97, 0.51), (-1., -0.48)];

#[derive(Default)]
struct Stone {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    indices: Vec<u32>,
}

impl Stone {
    fn river_stone(&mut self, center: Vec3, radius: f32, seed: u32) {
        let ((sides, rings), start, angle) = (
            if radius > 0.67 { (18, 9) } else { (10, 5) },
            self.positions.len() as u32,
            scatter(seed) * std::f32::consts::TAU,
        );
        let (turn, stretch, tint) = (
            Quat::from_rotation_y(angle),
            radius
                * Vec3::new(
                    0.91 + 0.31 * scatter(seed + 1),
                    0.72 + 0.23 * scatter(seed + 2),
                    0.68 + 0.25 * scatter(seed + 3),
                ),
            Vec3::new(0.083, 0.11, 0.133).lerp(Vec3::new(0.236, 0.199, 0.143), scatter(seed + 4)),
        );
        let planes = [
            (Vec3::new(0.82, 0.51, -0.24).normalize(), 0.82),
            (Vec3::new(-0.26, 0.94, 0.19).normalize(), 0.89),
            (Vec3::new(-0.93, 0.13, 0.42).normalize(), 0.86),
        ];
        let mut vtx = |dir: Vec3| {
            let eroded = planes
                .iter()
                .fold((dir * dir).length().sqrt().recip(), |r, (ax, cut)| r.min(cut / dir.dot(*ax).max(0.1)));
            let ripple =
                0.036 * (dir.x * 5.1 + dir.z * 3.3 + angle).sin() + 0.029 * (dir.y * 6.2 - dir.z * 4.4 + angle).cos();
            let mut p = dir * (0.33 + 0.67 * eroded + ripple);
            (p.x, p.y) = (p.x + p.y * 0.16, p.y + p.z * 0.13);
            self.positions.push((center + turn * (p * stretch)).to_array());
            self.colors.push((tint * (0.8 + 0.24 * dir.y)).extend(1.).to_array());
            self.normals.push([0.; 3]);
        };
        vtx(Vec3::NEG_Y);
        for j in 1..=rings {
            let (h, w) = (std::f32::consts::PI * (j as f32 / (rings + 1) as f32 - 0.5)).sin_cos();
            for i in 0..sides {
                let (s, c) = (std::f32::consts::TAU * i as f32 / sides as f32).sin_cos();
                vtx(Vec3::new(w * c, h, w * s));
            }
        }
        vtx(Vec3::Y);
        let end = start + 1 + rings * sides;
        let mut tri = |a: u32, b: u32, c: u32| {
            let at = |i: u32| Vec3::from_array(self.positions[i as usize]);
            let f = (at(b) - at(a)).cross(at(c) - at(a));
            for i in [a, b, c] {
                let n = &mut self.normals[i as usize];
                *n = (Vec3::from_array(*n) + f).to_array();
                self.indices.push(i);
            }
        };
        for i in 0..sides {
            let (mut a, mut b) = (start + 1 + i, start + 1 + (i + 1) % sides);
            tri(start, a, b);
            for _ in 1..rings {
                tri(a, a + sides, b);
                tri(b, a + sides, b + sides);
                a += sides;
                b += sides;
            }
            tri(end, b, a);
        }
        for n in &mut self.normals[start as usize..=end as usize] {
            *n = Vec3::from_array(*n).normalize().to_array();
        }
    }

    fn face(&mut self, mut pts: [Vec3; 4], mut corners: [Vec3; 4], tint: Vec3, wet: f32) {
        let [a, b, c, d] = pts;
        let (mut n1, mut n2) = ((b - a).cross(c - a).normalize_or_zero(), (b - c).cross(d - c).normalize_or_zero());
        if n1.dot(n2) < 0. {
            let (f1, f2) = ((d - b).cross(a - b).normalize_or_zero(), (d - a).cross(c - a).normalize_or_zero());
            if f1.dot(f2) > 0. {
                (pts, corners, n1, n2) = ([b, d, a, c], [corners[1], corners[3], corners[0], corners[2]], f1, f2);
            }
        }
        if n1 == Vec3::ZERO || n2 == Vec3::ZERO {
            return;
        }
        let (mid, first) = ((n1 + n2).normalize_or(n1), self.positions.len() as u32);
        for ((p, n), corner) in pts.into_iter().zip([n1, mid, mid, n2]).zip(corners) {
            self.positions.push(p.to_array());
            self.normals.push(worn_edge(n, corner).to_array());
            self.colors.push(tint.extend(wet).to_array());
        }
        self.indices.extend([first, first + 1, first + 2, first + 2, first + 1, first + 3]);
    }

    fn slab(
        &mut self,
        center: Vec3,
        front: Vec3,
        half: Vec3,
        seed: u32,
        wet: f32,
        surface: Option<&alife_world::TerrainSurface>,
    ) {
        let front = Quat::from_rotation_y((scatter(seed) - 0.5) * 0.35) * front;
        let side = Vec3::Y.cross(front);
        let reach = |sign: f32| {
            let e = center + side * (sign * half.x);
            surface
                .and_then(|s| s.height(e.x, e.z))
                .map_or(1., |bed| (half.y / (half.y + (center.y - half.y - bed).max(0.))).max(0.38))
        };
        let (ends, bedding) = ([reach(-1.), reach(1.)], (center.x * 0.104 - center.z * 0.083 + center.y * 0.029).sin());
        let (tilt, lean, dip) = (
            bedding * 0.105 + (scatter(seed + 1) - 0.5) * 0.23,
            (scatter(seed + 2) - 0.5) * 0.38,
            0.09 + scatter(seed + 5) * 0.28,
        );
        let (shoulder, bside, bdepth, thick) = (
            0.72 + scatter(seed + 64) * 0.17,
            if scatter(seed + 65) < 0.5 { -1. } else { 1. },
            0.08 + 0.22 * scatter(seed + 66),
            0.80 + 0.22 * scatter(seed + 67),
        );
        let pigment = Vec3::new(0.112, 0.129, 0.148)
            .lerp(Vec3::new(0.238, 0.184, 0.139), 0.25 + 0.22 * bedding + 0.49 * scatter(seed + 3))
            * (0.84 + 0.32 * scatter(seed + 4));
        let (mut rings, mut caps) = ([[Vec3::ZERO; 8]; 4], [Vec3::ZERO; 2]);
        for (i, (rx, rz)) in SLAB_RING.into_iter().enumerate() {
            let k = seed + 6 + i as u32 * 7;
            let (x, z) =
                ((rx + (scatter(k) - 0.5) * 0.31) * ends[usize::from(rx > 0.)], rz + (scatter(k + 1) - 0.5) * 0.28);
            let broken = (bside * x + 0.3 * z - 0.28).clamp(0., 1.) * bdepth;
            let (top, bot) = (thick - broken + 0.10 * (scatter(k + 2) - 0.5), -0.79 - scatter(k + 3) * 0.28);
            for (j, (y, r)) in [
                (bot, 0.61 + 0.17 * scatter(k + 1)),
                (bot + 0.18 + 0.23 * scatter(k + 2), 1.02),
                (top - 0.12 - 0.19 * scatter(k + 3), 0.97),
                (top, shoulder - 0.45 * broken),
            ]
            .into_iter()
            .enumerate()
            {
                let w = r + (scatter(k + 4 + j as u32) - 0.5) * 0.14;
                let pos = center
                    + side * (half.x * (x * w + lean * y))
                    + front * (half.z * (z * w - 0.22 * y))
                    + Vec3::Y * (y * half.y + w * (tilt * x * half.x - dip * z * half.z));
                rings[j][i] = pos;
                if j == 0 || j == 3 {
                    caps[j / 3] += pos * 0.125;
                }
            }
        }
        let mut corners = [[Vec3::ZERO; 8]; 4];
        for j in 0..4 {
            for i in 0..8 {
                let (below, above) =
                    (if j == 0 { caps[0] } else { rings[j - 1][i] }, if j == 3 { caps[1] } else { rings[j + 1][i] });
                corners[j][i] =
                    (above - below).cross(rings[j][(i + 1) % 8] - rings[j][(i + 7) % 8]).normalize_or_zero();
            }
        }
        for j in 0..3 {
            for i in 0..8 {
                let n = (i + 1) % 8;
                self.face(
                    [rings[j][i], rings[j + 1][i], rings[j][n], rings[j + 1][n]],
                    [corners[j][i], corners[j + 1][i], corners[j][n], corners[j + 1][n]],
                    pigment * [0.61, 0.93, 1.0][j],
                    wet,
                );
            }
        }
        for (j, ring) in [0, 3].into_iter().enumerate() {
            let (first, color, mut fan, mut axis) = (
                self.positions.len() as u32,
                (pigment * if j == 0 { 0.33 } else { 1.03 }).extend(wet).to_array(),
                [Vec3::ZERO; 8],
                Vec3::ZERO,
            );
            for (i, normal) in fan.iter_mut().enumerate() {
                let (a, b) = if j == 0 { (i, (i + 1) % 8) } else { ((i + 1) % 8, i) };
                let n = (rings[ring][a] - caps[j]).cross(rings[ring][b] - caps[j]);
                axis += n;
                *normal = n.normalize();
                self.indices.extend([first, first + 1 + a as u32, first + 1 + b as u32]);
            }
            self.positions.push(caps[j].to_array());
            self.normals.push(axis.normalize().to_array());
            self.colors.push(color);
            for i in 0..8 {
                self.positions.push(rings[ring][i].to_array());
                self.normals.push(worn_edge((fan[i] + fan[(i + 7) % 8]).normalize(), corners[ring][i]).to_array());
                self.colors.push(color);
            }
        }
    }

    fn mesh(self) -> Mesh {
        Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.positions)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals)
            .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.colors)
            .with_inserted_indices(Indices::U32(self.indices))
    }
}

fn worn_edge(face: Vec3, corner: Vec3) -> Vec3 {
    face.lerp(corner, 0.38 * face.dot(corner).clamp(0., 1.)).normalize_or(face)
}
fn in_chute(x: f32, z: f32) -> bool {
    CHUTES.iter().any(|f| {
        let m = f.lip.lerp(f.impact, ((z - f.lip.z) / (f.impact.z - f.lip.z)).clamp(0., 1.));
        (m.x - x).abs() < f.width * 0.5 + 4.6 && (m.z - z).abs() < 4.0
    })
}

fn ribs(surface: &alife_world::TerrainSurface, mut place: impl FnMut(usize, usize, Vec3, Vec3, Vec3, u32)) {
    let step = surface.spacing;
    let face = |p: Vec3| {
        surface.sample(p.x, p.z).map_or(Vec3::ZERO, |(_, [dx, dz])| Vec3::new(-dx, 0., -dz).normalize_or_zero())
    };
    for row in 1..surface.depth - 1 {
        for col in 1..surface.width - 1 {
            let (x, z) = (surface.origin_x + col as f32 * step, surface.origin_z + row as f32 * step);
            let Some(y) = surface.bed_height(x, z).filter(|&y| y >= 4.) else { continue };
            for (axis, offset) in [Vec3::X, Vec3::Z].into_iter().enumerate() {
                let end = Vec3::new(x, y, z) + offset * step;
                let Some(other) = surface.bed_height(end.x, end.z) else { continue };
                let rise = (other - y).abs();
                if other < 4. || rise < 8. || rise < 2.5 * step {
                    continue;
                }
                let (a, b) = (Vec3::new(x, y, z), Vec3::new(end.x, other, end.z));
                let ((foot, crown), seed) =
                    (if y < other { (a, b) } else { (b, a) }, ((row * surface.width + col) * 2 + axis) as u32 * 512);
                let count = (rise / (3.64 + 1.06 * scatter(seed + 490))).round().clamp(2., 5.) as u32;
                let (span, delta) = (rise / count as f32, Vec3::Y.cross(offset) * (step * 0.31));
                for j in 0..count {
                    let k = seed + j * 91;
                    let t = (j as f32 + 0.38 + 0.25 * scatter(k)) / count as f32;
                    let root = foot.lerp(crown, t);
                    let front = (face(root - delta) + face(root + delta) + face(root)).normalize_or_zero();
                    if front == Vec3::ZERO || in_chute(root.x, root.z) || surface.walkable(root.x, root.z) {
                        continue;
                    }
                    place(
                        row,
                        col,
                        root,
                        front,
                        Vec3::new(
                            step * (0.74 + 0.61 * scatter(k + 1)),
                            span * (0.52 + 0.21 * scatter(k + 2)),
                            (0.85 + 1.27 * scatter(k + 3)) * (1.18 - t * 0.37),
                        ),
                        k + 4,
                    );
                }
            }
        }
    }
}

fn terraces(surface: &alife_world::TerrainSurface) -> BTreeMap<(usize, usize), Stone> {
    let mut chunks = BTreeMap::<_, Stone>::new();
    ribs(surface, |r, c, root, front, half, seed| {
        chunks.entry((r / 32, c / 32)).or_default().slab(
            root - Vec3::Y * (0.13 * half.y),
            front,
            half,
            seed,
            0.,
            Some(surface),
        )
    });
    for row in (2..surface.depth - 2).step_by(2) {
        for col in (2..surface.width - 2).step_by(2) {
            let seed = (((row * surface.width + col) as u32) * 283) + 351;
            let x = surface.origin_x
                + (col as f32 + 0.42 * (scatter(seed) - 0.5) + 0.43 * ((row / 2) % 2) as f32) * surface.spacing;
            let z = surface.origin_z + (row as f32 + 0.52 * (scatter(seed + 1) - 0.5)) * surface.spacing;
            let Some((y, [dx, dz])) = surface.sample(x, z) else { continue };
            let slope = dx.hypot(dz);
            let threshold = if z > -209. && z < -96. && x.abs() < 33. {
                0.56
            } else {
                0.97 + 0.31 * (x * 0.096 + z * 0.065).sin() * (z * 0.17 - x * 0.08).cos() + 0.37 * scatter(seed + 2)
            };
            if y < 4. || slope < threshold || in_chute(x, z) {
                continue;
            }
            let (front, center, height, thick) = (
                Vec3::new(-dx, 0., -dz).normalize(),
                Vec3::new(x, y, z),
                (surface.spacing * slope).clamp(1.8, 9.7),
                1.08 + 1.18 * scatter(seed + 4),
            );
            let (side, group, bands) = (
                Vec3::Y.cross(front),
                chunks.entry((row / 32, col / 32)).or_default(),
                if height > 5.4 {
                    3
                } else if height > 3.2 {
                    2
                } else {
                    1
                },
            );
            for j in 0..bands {
                let (k, rise) = (seed + 10 + j * 70, ((j as f32 + 0.5) / bands as f32 - 0.5) * height * 1.73);
                let mut pos =
                    center + side * ((scatter(k) - 0.5) * 2.32) + front * (0.17 - rise / slope) + Vec3::Y * rise;
                let Some((bed, [sx, sz])) = surface.sample(pos.x, pos.z) else { continue };
                let grade = sx.hypot(sz);
                if grade < 0.54 || surface.walkable(pos.x, pos.z) {
                    continue;
                }
                let exp = ((grade - 0.54) / 0.85).clamp(0., 1.);
                let half = Vec3::new(
                    (3.2 + scatter(k + 1) * 2.64) * (0.73 + 0.27 * exp),
                    (height / bands as f32) * (0.68 + 0.46 * scatter(k + 2)),
                    thick * (0.61 + 0.44 * scatter(k + 3)),
                );
                pos.y = bed - 0.42 - half.y * (0.41 - 0.20 * exp);
                group.slab(pos, Vec3::new(-sx, 0., -sz) / grade, half, k + 4, 0., Some(surface));
            }
        }
    }
    chunks
}

fn gorge() -> Stone {
    let mut stone = Stone::default();
    for (i, fall) in CHUTES.into_iter().enumerate() {
        let rise = fall.lip.y - fall.impact.y;
        for sign in [-1.0_f32, 1.] {
            let (seed, front) = (
                7109 + i as u32 * 8000 + if sign < 0. { 1 } else { 3920 },
                Vec3::new(-0.44 * sign, 0., 1.).normalize(),
            );
            for j in 0..6 {
                let (k, t) = (seed + j * 390, (j as f32 + 0.41) / 6.);
                let mut mid = fall.lip.lerp(fall.impact, t);
                mid.z -= 1.0 + 1.7 * t;
                for m in 0..3 {
                    let (s, w) = (k + m * 100, 2.05 + scatter(k + m * 100) * 1.52);
                    let d = fall.width * 0.46 + w * 0.75 + m as f32 * 4.12 + 0.9 * scatter(s + 1);
                    stone.slab(
                        mid + Vec3::new(sign * d, scatter(s + 2) - 0.64, scatter(s + 3) * 1.85),
                        front,
                        Vec3::new(w, rise * (0.112 + 0.033 * scatter(s + 4)), 1.67 + 1.25 * scatter(s + 5)),
                        s + 8,
                        1. - m as f32 * 0.42,
                        None,
                    );
                }
            }
            for j in 0..11 {
                let s = seed + 2470 + j * 108;
                let (scale, x) = (0.34 + 1.31 * scatter(s), sign * (fall.width * 0.33 + scatter(s + 1) * 3.8));
                let p = fall.impact + Vec3::new(x, -scale * 0.26, scatter(s + 2) * 4.5 - 2.2);
                stone.river_stone(p, scale, s + 10);
                if scale > 0.85 {
                    let sm = scale * (0.17 + 0.22 * scatter(s + 3));
                    stone.river_stone(
                        fall.impact
                            + Vec3::new(x - sign * scale * 0.57, -sm * 0.26, p.z - fall.impact.z + scale * 0.83),
                        sm,
                        s + 20,
                    );
                }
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
    for stone in terraces(surface).into_values().chain(std::iter::once(gorge())) {
        if !stone.positions.is_empty() {
            commands.spawn((
                Name::new("Island fractured stone"),
                Mesh3d(meshes.add(stone.mesh())),
                MeshMaterial3d(material.clone()),
                bevy::picking::Pickable::IGNORE,
                Fvr04ProductionRuntimeSceneRoot,
            ));
        }
    }
}

#[test]
fn escarpments_ribs_cliffs_and_gorge_stones_are_watertight_and_bounded() {
    let terrain = alife_world::island_v2_terrain();
    let surface = terrain.surface();
    let (mut rib_count, mut wall) = (0, [false; 3]);
    ribs(surface, |_, _, root, front, half, _| {
        rib_count += 1;
        assert!(
            front.is_normalized()
                && half.min_element() > 0.
                && !surface.walkable(root.x, root.z)
                && !in_chute(root.x, root.z)
                && (surface.height(root.x, root.z).unwrap() - root.y).abs() < 0.001
        );
        if root.xz().distance(Vec2::new(70., -248.)) < 4. {
            for (hit, y) in wall.iter_mut().zip([100., 105., 110.]) {
                *hit |= (root.y - y).abs() < half.y;
            }
        }
    });
    assert!(wall.into_iter().all(|h| h) && rib_count * 64 < 100_000);
    let (mut tris, mut verts) = (0, 0);
    for stone in terraces(surface).into_values() {
        tris += stone.indices.len() / 3;
        verts += stone.positions.len();
        let mut edges = BTreeMap::new();
        for f in stone.indices.as_chunks::<3>().0 {
            let p = |i: usize| stone.positions[f[i] as usize];
            let area = (Vec3::from_array(p(1)) - Vec3::from_array(p(0)))
                .cross(Vec3::from_array(p(2)) - Vec3::from_array(p(0)));
            assert!(area.is_finite() && area.length_squared() > 0.);
            for (i, &index) in f.iter().enumerate() {
                assert!(Vec3::from_array(stone.normals[index as usize]).is_normalized());
                let (a, b) = (p(i).map(f32::to_bits), p((i + 1) % 3).map(f32::to_bits));
                *edges.entry((a.min(b), a.max(b))).or_insert(0) += if a < b { 1 } else { -1 };
            }
        }
        assert!(edges.values().all(|&b| b == 0));
    }
    assert!(tris > 0 && tris < 300_000 && verts < 540_000);
    for r in [0.15, 0.66, 0.68, 1.65] {
        let (mut s, c, mut edges) = (Stone::default(), CHUTES[0].impact, BTreeMap::new());
        s.river_stone(c, r, 827);
        for f in s.indices.as_chunks::<3>().0 {
            let at = |i: usize| Vec3::from_array(s.positions[f[i] as usize]) - c;
            assert!(at(0).dot(at(1).cross(at(2))) > 0.);
            for i in 0..3 {
                let (a, b) = (f[i], f[(i + 1) % 3]);
                let n = Vec3::from_array(s.normals[a as usize]);
                assert!(n.is_normalized() && n.dot(at(i)) > 0.);
                *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        assert!(!edges.is_empty() && edges.values().all(|&cnt| cnt == 2));
    }
    let g = gorge();
    assert!(
        g.positions.len() > 3 * 2 * 18 * 144
            && g.indices.len() / 3 < 32_000
            && g.normals.iter().all(|n| Vec3::from_array(*n).is_normalized())
    );
    for f in g.indices.as_chunks::<3>().0 {
        let at = |i: usize| Vec3::from_array(g.positions[f[i] as usize]);
        assert!((at(1) - at(0)).cross(at(2) - at(0)).dot(Vec3::from_array(g.normals[f[0] as usize])) > 0.);
    }
}
