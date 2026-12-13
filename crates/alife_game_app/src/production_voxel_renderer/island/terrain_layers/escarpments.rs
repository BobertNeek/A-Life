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
    // Water rounds off loose blocks, leaving broad faces where the rock
    // split. Share the rings and both poles so the wet highlights can
    // travel over the shoulders without a seam or a flat bottom cap.
    fn river_stone(&mut self, center: Vec3, radius: f32, seed: u32) {
        let (sides, rings) = if radius > 0.67 { (18, 9) } else { (10, 5) };
        let start = self.positions.len() as u32;
        let angle = scatter(seed) * std::f32::consts::TAU;
        let turn = Quat::from_rotation_y(angle);
        let stretch = radius
            * Vec3::new(
                0.91 + 0.31 * scatter(seed + 1),
                0.72 + 0.23 * scatter(seed + 2),
                0.68 + 0.25 * scatter(seed + 3),
            );
        let tint =
            Vec3::new(0.083, 0.11, 0.133).lerp(Vec3::new(0.236, 0.199, 0.143), scatter(seed + 4));
        let planes = [
            (Vec3::new(0.82, 0.51, -0.24).normalize(), 0.82),
            (Vec3::new(-0.26, 0.94, 0.19).normalize(), 0.89),
            (Vec3::new(-0.93, 0.13, 0.42).normalize(), 0.86),
        ];
        let mut vertex = |dir: Vec3| {
            let squared = dir * dir;
            let block = squared.length().sqrt().recip();
            let eroded = planes
                .iter()
                .fold(block, |r, (axis, cut)| r.min(cut / dir.dot(*axis).max(0.1)));
            let ripple = 0.036 * (dir.x * 5.1 + dir.z * 3.3 + angle).sin()
                + 0.029 * (dir.y * 6.2 - dir.z * 4.4 + angle).cos();
            let mut p = dir * (0.33 + 0.67 * eroded + ripple);
            p.x += p.y * 0.16;
            p.y += p.z * 0.13;
            self.positions
                .push((center + turn * (p * stretch)).to_array());
            self.colors
                .push((tint * (0.8 + 0.24 * dir.y)).extend(1.).to_array());
            self.normals.push([0.; 3]);
        };
        vertex(Vec3::NEG_Y);
        for j in 1..=rings {
            let latitude = std::f32::consts::PI * (j as f32 / (rings + 1) as f32 - 0.5);
            let (height, width) = latitude.sin_cos();
            for i in 0..sides {
                let theta = std::f32::consts::TAU * i as f32 / sides as f32;
                vertex(Vec3::new(width * theta.cos(), height, width * theta.sin()));
            }
        }
        vertex(Vec3::Y);
        let end = start + 1 + rings * sides;
        let mut triangle = |a: u32, b: u32, c: u32| {
            let at = |i: u32| Vec3::from_array(self.positions[i as usize]);
            let face = (at(b) - at(a)).cross(at(c) - at(a));
            for i in [a, b, c] {
                let n = &mut self.normals[i as usize];
                *n = (Vec3::from_array(*n) + face).to_array();
                self.indices.push(i);
            }
        };
        for i in 0..sides {
            let mut a = start + 1 + i;
            let mut b = start + 1 + (i + 1) % sides;
            triangle(start, a, b);
            for _ in 1..rings {
                triangle(a, a + sides, b);
                triangle(b, a + sides, b + sides);
                a += sides;
                b += sides;
            }
            triangle(end, b, a);
        }
        for n in &mut self.normals[start as usize..=end as usize] {
            *n = Vec3::from_array(*n).normalize().to_array();
        }
    }

    fn face(&mut self, mut points: [Vec3; 4], mut corners: [Vec3; 4], tint: Vec3, wet: f32) {
        let [a, b, c, d] = points;
        let mut normal = (b - a).cross(c - a).normalize_or_zero();
        let mut other = (b - c).cross(d - c).normalize_or_zero();
        // Uneven bevels can fold back on themselves across the b-c split.
        // Use the a-d diagonal only where it restores a continuous face.
        if normal.dot(other) < 0. {
            let first = (d - b).cross(a - b).normalize_or_zero();
            let second = (d - a).cross(c - a).normalize_or_zero();
            if first.dot(second) > 0. {
                points = [b, d, a, c];
                corners = [corners[1], corners[3], corners[0], corners[2]];
                normal = first;
                other = second;
            }
        }
        if normal == Vec3::ZERO || other == Vec3::ZERO {
            return;
        }
        let common = (normal + other).normalize_or(normal);
        let first = self.positions.len() as u32;
        for ((p, n), corner) in points
            .into_iter()
            .zip([normal, common, common, other])
            .zip(corners)
        {
            self.positions.push(p.to_array());
            self.normals.push(worn_edge(n, corner).to_array());
            self.colors.push(tint.extend(wet).to_array());
        }
        self.indices
            .extend([first, first + 1, first + 2, first + 2, first + 1, first + 3]);
    }

    // Build individual fractured slabs. Two broken bevels catch highlights,
    // while the cap and the underside meet the next band at different depths.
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
        // A single steep triangle can point across a switchback. Pull in
        // just the unsupported end when its underside clears the ground.
        // The falls use their own authored water elevations.
        let reach = |sign: f32| {
            let end = center + side * (sign * half.x);
            let Some(bed) = surface.and_then(|s| s.height(end.x, end.z)) else {
                return 1.;
            };
            let gap = (center.y - half.y - bed).max(0.);
            (half.y / (half.y + gap)).max(0.38)
        };
        let ends = [reach(-1.), reach(1.)];
        // Neighbouring fractures share the same bedding plane. Keep small
        // differences between blocks without pitching their ends into space.
        let bedding = (center.x * 0.104 - center.z * 0.083 + center.y * 0.029).sin();
        let tilt = bedding * 0.105 + (scatter(seed + 1) - 0.5) * 0.23;
        let lean = (scatter(seed + 2) - 0.5) * 0.38;
        // Broad beds split along a plane. Carry the dip across the whole
        // cap, then knock a wedge off one end instead of raising a peak.
        let dip = 0.09 + scatter(seed + 5) * 0.28;
        let shoulder = 0.72 + scatter(seed + 64) * 0.17;
        let break_side = if scatter(seed + 65) < 0.5 { -1. } else { 1. };
        let break_depth = 0.08 + 0.22 * scatter(seed + 66);
        let thickness = 0.80 + 0.22 * scatter(seed + 67);
        let hue = 0.25 + 0.22 * bedding + 0.49 * scatter(seed + 3);
        let pigment = Vec3::new(0.112, 0.129, 0.148).lerp(Vec3::new(0.238, 0.184, 0.139), hue)
            * (0.84 + 0.32 * scatter(seed + 4));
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
            let x = (x + (scatter(k) - 0.5) * 0.31) * ends[usize::from(x > 0.)];
            let z = z + (scatter(k + 1) - 0.5) * 0.28;
            let broken = (break_side * x + 0.3 * z - 0.28).clamp(0., 1.) * break_depth;
            let top = thickness - broken + 0.10 * (scatter(k + 2) - 0.5);
            let bottom = -0.79 - scatter(k + 3) * 0.28;
            for (j, (y, r)) in [
                (bottom, 0.61 + 0.17 * scatter(k + 1)),
                (bottom + 0.18 + 0.23 * scatter(k + 2), 1.02),
                (top - 0.12 - 0.19 * scatter(k + 3), 0.97),
                (top, shoulder - 0.45 * broken),
            ]
            .into_iter()
            .enumerate()
            {
                let width = r + (scatter(k + 4 + j as u32) - 0.5) * 0.14;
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
        // One shared normal per corner of the broken bevel, before duplicating
        // vertices for each facet. This adds no geometry or runtime mesh work.
        let mut corners = [[Vec3::ZERO; 8]; 4];
        for j in 0_usize..4 {
            for i in 0..8 {
                let around = rings[j][(i + 1) % 8] - rings[j][(i + 7) % 8];
                let below = if j == 0 { caps[0] } else { rings[j - 1][i] };
                let above = if j == 3 { caps[1] } else { rings[j + 1][i] };
                corners[j][i] = (above - below).cross(around).normalize_or_zero();
            }
        }
        for j in 0..3 {
            for i in 0..8 {
                let n = (i + 1) % 8;
                self.face(
                    [rings[j][i], rings[j + 1][i], rings[j][n], rings[j + 1][n]],
                    [
                        corners[j][i],
                        corners[j + 1][i],
                        corners[j][n],
                        corners[j + 1][n],
                    ],
                    pigment * [0.61, 0.93, 1.0][j],
                    wet,
                );
            }
        }
        // Share one centre and eight rim vertices per cap. The averaged
        // normals keep a continuous highlight across the broken plane.
        for (j, &ring) in [0, 3].iter().enumerate() {
            let first = self.positions.len() as u32;
            let color = (pigment * if j == 0 { 0.33 } else { 1.03 }).extend(wet);
            let mut fan = [Vec3::ZERO; 8];
            let mut axis = Vec3::ZERO;
            for i in 0..8 {
                let next = (i + 1) % 8;
                let (a, b) = if j == 0 { (i, next) } else { (next, i) };
                let normal = (rings[ring][a] - caps[j]).cross(rings[ring][b] - caps[j]);
                axis += normal;
                fan[i] = normal.normalize();
                self.indices
                    .extend([first, first + 1 + a as u32, first + 1 + b as u32]);
            }
            self.positions.push(caps[j].to_array());
            self.normals.push(axis.normalize().to_array());
            self.colors.push(color.to_array());
            for i in 0..8 {
                let n = (fan[i] + fan[(i + 7) % 8]).normalize();
                self.positions.push(rings[ring][i].to_array());
                self.normals.push(worn_edge(n, corners[ring][i]).to_array());
                self.colors.push(color.to_array());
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

fn worn_edge(face: Vec3, corner: Vec3) -> Vec3 {
    // Keep the split sharp where the two sides of a fracture oppose each other.
    face.lerp(corner, 0.38 * face.dot(corner).clamp(0., 1.))
        .normalize_or(face)
}

fn in_chute(x: f32, z: f32) -> bool {
    CHUTES.iter().any(|f| {
        let u = ((z - f.lip.z) / (f.impact.z - f.lip.z)).clamp(0., 1.);
        let mid = f.lip.lerp(f.impact, u);
        (mid.x - x).abs() < f.width * 0.5 + 4.6 && (mid.z - z).abs() < 4.0
    })
}

// A staggered sample can miss a whole ravine wall when its horizontal
// footprint is just one cell. Follow each tall grid edge once, working up
// the actual incline. The common edge belongs to both triangles, so their
// roots meet even where the two sides face in very different directions.
fn ribs(
    surface: &alife_world::TerrainSurface,
    mut place: impl FnMut(usize, usize, Vec3, Vec3, Vec3, u32),
) {
    let step = surface.spacing;
    for row in 1..surface.depth - 1 {
        for col in 1..surface.width - 1 {
            let x = surface.origin_x + col as f32 * step;
            let z = surface.origin_z + row as f32 * step;
            let Some(y) = surface.bed_height(x, z) else {
                continue;
            };
            if y < 4. {
                continue;
            }
            for (axis, offset) in [Vec3::X, Vec3::Z].into_iter().enumerate() {
                let end = Vec3::new(x, y, z) + offset * step;
                let Some(other) = surface.bed_height(end.x, end.z) else {
                    continue;
                };
                let rise = (other - y).abs();
                if other < 4. || rise < 8. || rise < 2.5 * step {
                    continue;
                }
                let a = Vec3::new(x, y, z);
                let b = Vec3::new(end.x, other, end.z);
                let (foot, crown) = if y < other { (a, b) } else { (b, a) };
                let seed = ((row * surface.width + col) * 2 + axis) as u32 * 512;
                // Stagger the joints across adjacent ribs. When every grid
                // edge has the same number of cuts the wall reads as a fence.
                let bed = 3.64 + 1.06 * scatter(seed + 490);
                let count = (rise / bed).round().clamp(2., 5.) as u32;
                let span = rise / count as f32;
                for j in 0..count {
                    let k = seed + j * 91;
                    let t = (j as f32 + 0.38 + 0.25 * scatter(k)) / count as f32;
                    let root = foot.lerp(crown, t);
                    // Take the bisector of the incident faces, so a rib
                    // wraps around an exposed corner rather than jutting out.
                    let delta = Vec3::Y.cross(offset) * (step * 0.31);
                    let face = |p: Vec3| {
                        surface
                            .sample(p.x, p.z)
                            .map(|(_, [dx, dz])| Vec3::new(-dx, 0., -dz).normalize_or_zero())
                            .unwrap_or_default()
                    };
                    let front =
                        (face(root - delta) + face(root + delta) + face(root)).normalize_or_zero();
                    if front == Vec3::ZERO
                        || in_chute(root.x, root.z)
                        || surface.walkable(root.x, root.z)
                    {
                        continue;
                    }
                    let half = Vec3::new(
                        step * (0.74 + 0.61 * scatter(k + 1)),
                        span * (0.52 + 0.21 * scatter(k + 2)),
                        (0.85 + 1.27 * scatter(k + 3)) * (1.18 - t * 0.37),
                    );
                    place(row, col, root, front, half, k + 4);
                }
            }
        }
    }
}

fn terraces(surface: &alife_world::TerrainSurface) -> BTreeMap<(usize, usize), Stone> {
    let mut chunks = BTreeMap::<_, Stone>::new();
    ribs(surface, |row, col, root, front, half, seed| {
        chunks.entry((row / 32, col / 32)).or_default().slab(
            root - Vec3::Y * (0.13 * half.y),
            front,
            half,
            seed,
            0.,
            Some(surface),
        );
    });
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
            if in_chute(x, z) {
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
                let local_grade = sx.hypot(sz);
                if local_grade < 0.54 || surface.walkable(pos.x, pos.z) {
                    continue;
                }
                let downhill = Vec3::new(-sx, 0., -sz) / local_grade;
                // On a convex turn, a long slab tangent to the original
                // contour can jut across the trail. Follow the new contour
                // and shorten the ends where the grade eases into a shelf.
                let exposure = ((local_grade - 0.54) / 0.85).clamp(0., 1.);
                let half = Vec3::new(
                    (3.2 + scatter(k + 1) * 2.64) * (0.73 + 0.27 * exposure),
                    (height / bands as f32) * (0.68 + 0.46 * scatter(k + 2)),
                    thickness * (0.61 + 0.44 * scatter(k + 3)),
                );
                pos.y = bed - 0.42 - half.y * (0.41 - 0.20 * exposure);
                group.slab(pos, downhill, half, k + 4, 0., Some(surface));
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
                        None,
                    );
                }
            }
            for j in 0..11 {
                let s = seed + 2470 + j * 108;
                let scale = 0.34 + 1.31 * scatter(s);
                let x = sign * (fall.width * 0.33 + scatter(s + 1) * 3.8);
                let p = fall.impact + Vec3::new(x, -scale * 0.26, scatter(s + 2) * 4.5 - 2.2);
                stone.river_stone(p, scale, s + 10);
                if scale > 0.85 {
                    let small = scale * (0.17 + 0.22 * scatter(s + 3));
                    let toe = Vec3::new(
                        x - sign * scale * 0.57,
                        -small * 0.26,
                        p.z - fall.impact.z + scale * 0.83,
                    );
                    stone.river_stone(fall.impact + toe, small, s + 20);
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
fn cliff_ribs_stay_on_steep_ground_and_fit_the_geometry_budget() {
    let terrain = alife_world::island_v2_terrain();
    let surface = terrain.surface();
    let mut count = 0;
    let mut wall = [false; 3];
    ribs(surface, |_, _, root, front, half, _| {
        count += 1;
        assert!(front.is_normalized() && half.min_element() > 0.);
        assert!(!surface.walkable(root.x, root.z) && !in_chute(root.x, root.z));
        assert!((surface.height(root.x, root.z).unwrap() - root.y).abs() < 0.001);
        // The sheer bend above the northern trail used to miss entire bands.
        if root.xz().distance(Vec2::new(70., -248.)) < 4. {
            for (hit, y) in wall.iter_mut().zip([100., 105., 110.]) {
                *hit |= (root.y - y).abs() < half.y;
            }
        }
    });
    assert!(wall.into_iter().all(|hit| hit));
    assert!(count * 64 < 100_000);
}

#[test]
fn dry_cliffs_keep_closed_surfaces_with_shared_caps() {
    let terrain = alife_world::island_v2_terrain();
    let mut triangles = 0;
    let mut vertices = 0;
    for stone in terraces(terrain.surface()).into_values() {
        triangles += stone.indices.len() / 3;
        vertices += stone.positions.len();
        // Facets split their normals at hard edges. Match the actual
        // positions to catch a missing or reversed seam across a split.
        let mut edges = BTreeMap::new();
        for face in stone.indices.chunks_exact(3) {
            let p = |i: usize| stone.positions[face[i] as usize];
            let at = |i| Vec3::from_array(p(i));
            let area = (at(1) - at(0)).cross(at(2) - at(0));
            assert!(area.is_finite() && area.length_squared() > 0.);
            for i in 0..3 {
                assert!(Vec3::from_array(stone.normals[face[i] as usize]).is_normalized());
                let a = p(i).map(f32::to_bits);
                let b = p((i + 1) % 3).map(f32::to_bits);
                *edges.entry((a.min(b), a.max(b))).or_insert(0) += if a < b { 1 } else { -1 };
            }
        }
        assert!(edges.values().all(|&balance| balance == 0));
    }
    assert!(triangles > 0 && triangles < 300_000 && vertices < 540_000);
}

#[test]
fn pool_stones_have_watertight_seams_and_outward_normals() {
    for radius in [0.15, 0.66, 0.68, 1.65] {
        let mut stone = Stone::default();
        let center = CHUTES[0].impact;
        stone.river_stone(center, radius, 827);
        let mut edges = BTreeMap::new();
        for face in stone.indices.chunks_exact(3) {
            let at = |i: usize| Vec3::from_array(stone.positions[face[i] as usize]) - center;
            assert!(at(0).dot(at(1).cross(at(2))) > 0.);
            for i in 0..3 {
                let a = face[i];
                let b = face[(i + 1) % 3];
                let normal = Vec3::from_array(stone.normals[a as usize]);
                assert!(normal.is_normalized() && normal.dot(at(i)) > 0.);
                *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        assert!(!edges.is_empty() && edges.values().all(|&count| count == 2));
    }
}

#[test]
fn ledges_have_closed_caps_and_finite_facets() {
    let stone = gorge();
    assert!(stone.positions.len() > 3 * 2 * 18 * 144);
    assert!(stone.indices.len() / 3 < 32_000);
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
