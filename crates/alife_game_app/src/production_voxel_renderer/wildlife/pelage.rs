//! Shape and groom a copy of each authored mesh once. Keep the source UVs,
//! tangents and PBR atlas. Guard hairs, quills and flight feathers join the
//! same indexed draw as the skin and move with the same joints.
use super::motion::{smooth, weights};
use alife_world::WildlifeKind::{self, *};
use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology, VertexAttributeValues},
    prelude::*,
};

#[derive(Clone, Copy)]
struct Vertex {
    p: Vec3,
    anchor: Vec3,
    n: Vec3,
    uv: Vec2,
    tangent: Vec4,
    tint: Vec3,
}

impl Vertex {
    fn tile(self, kind: WildlifeKind) -> u16 {
        let rows = if matches!(kind, ForestSongbird | CoastalGull) {
            2.
        } else {
            3.
        };
        (self.uv.x * 3.) as u16 + 3 * (self.uv.y * rows) as u16
    }

    fn sculpt(&mut self, kind: WildlifeKind) {
        let p = self.p;
        let tile = self.tile(kind);
        match kind {
            RiverOtter if tile == 0 => {
                // A broad, low muscled neck, deep rib cage and heavier tail root.
                let torso = smooth(-0.46, -0.22, p.x) * smooth(0.59, 0.35, p.x);
                self.p.z *= 1. + 0.16 * torso;
                self.p.y += 0.18 * (p.y - 0.22) * torso;
                let throat = smooth(0.2, -0.68, self.n.y) * smooth(0.06, -0.39, p.x);
                self.tint = Vec3::new(0.54, 0.64, 0.8).lerp(Vec3::new(1., 1.06, 1.12), throat);
            }
            RiverOtter if tile == 1 => {
                self.tint = Vec3::new(0.53, 0.64, 0.81);
                if p.x > 0.7 {
                    // Uncurl the pinched tip and draw it out into a rudder.
                    // Follow the UV rings to preserve cross-sectional volume.
                    let tip = smooth(0.48, 0.68, self.uv.x);
                    let bend = Quat::from_rotation_y(1.32 * tip);
                    let elbow = Vec3::new(0.87, 0.077, 0.132);
                    self.p = elbow + bend * (p - elbow) + Vec3::Y * 0.014 * tip;
                    self.n = bend * self.n;
                    self.tangent = (bend * self.tangent.truncate()).extend(self.tangent.w);
                }
            }
            MeadowBunny if tile == 0 => {
                // Dark guard coat over buff flanks, pale bib and dark ear tips.
                let bib = smooth(0.21, -0.52, self.n.y) * smooth(0.03, -0.13, p.x);
                let saddle = smooth(0.08, 0.32, p.y) * (1. - bib);
                self.tint = Vec3::new(0.94, 0.87, 0.78).lerp(Vec3::new(0.43, 0.35, 0.27), saddle)
                    * (1. - 0.64 * smooth(0.48, 0.57, p.y));
            }
            MeadowBunny if tile == 8 => {
                // A darker upper brush and a white flash beneath the tail.
                self.tint = Vec3::ONE.lerp(Vec3::new(0.52, 0.42, 0.34), smooth(0.16, 0.24, p.y));
            }
            BristleBoar if tile == 0 => {
                let mantle = smooth(0.57, 0.92, p.y) * smooth(0.52, -0.25, p.x);
                self.tint = Vec3::new(0.72, 0.77, 0.81).lerp(Vec3::new(0.36, 0.43, 0.51), mantle)
                    * (0.71 + 0.45 * smooth(0.1, 0.75, p.y));
            }
            ForestSongbird if tile == 0 => {
                let crown = smooth(0.093, 0.132, p.y);
                self.tint = Vec3::new(1.12, 1., 0.81).lerp(Vec3::new(0.34, 0.39, 0.45), crown);
            }
            ForestSongbird if tile == 1 && p.y < 0.045 => {
                // Rotate the whole leg into the belly. Translating just the
                // toes stretches the short tarsus into a trailing spike.
                let hip = Vec3::new(-0.017, 0.039, 0.);
                let tuck = Quat::from_rotation_z(1.78);
                self.p = hip + tuck * (p - hip);
                self.n = tuck * self.n;
                self.tangent = (tuck * self.tangent.truncate()).extend(self.tangent.w);
            }
            CoastalGull if tile == 0 => {
                // Cool the shaded belly while retaining a warm ivory head.
                self.tint = Vec3::new(0.68, 0.82, 1.06)
                    .lerp(Vec3::new(0.96, 1., 1.08), smooth(0.02, 0.13, p.y));
            }
            ReedDragonfly | SunButterfly if matches!(tile, 4 | 5) => {
                let span = smooth(0.004, 0.112, p.z.abs());
                self.tint = if kind == ReedDragonfly {
                    Vec3::new(0.32, 0.69, 0.76).lerp(Vec3::new(0.85, 1.04, 1.1), span)
                } else {
                    Vec3::new(0.72, 0.38, 0.23).lerp(Vec3::new(1.12, 0.98, 0.81), span)
                };
            }
            _ => {}
        }
    }

    fn blend(self, b: Self, t: f32) -> Self {
        Self {
            p: self.p.lerp(b.p, t),
            anchor: self.anchor.lerp(b.anchor, t),
            n: self.n.lerp(b.n, t).normalize_or(self.n),
            uv: self.uv.lerp(b.uv, t),
            tangent: self.tangent,
            tint: self.tint.lerp(b.tint, t),
        }
    }
}

pub(super) fn build(mesh: &Mesh, kind: WildlifeKind) -> Option<Mesh> {
    let positions = mesh.attribute(Mesh::ATTRIBUTE_POSITION)?.as_float3()?;
    let normals = mesh.attribute(Mesh::ATTRIBUTE_NORMAL)?.as_float3()?;
    let VertexAttributeValues::Float32x2(uv) = mesh.attribute(Mesh::ATTRIBUTE_UV_0)? else {
        return None;
    };
    let tangents = match mesh.attribute(Mesh::ATTRIBUTE_TANGENT) {
        Some(VertexAttributeValues::Float32x4(t)) => Some(t),
        _ => None,
    };
    let mut vertices: Vec<_> = (0..positions.len())
        .map(|i| {
            let n = Vec3::from_array(normals[i]);
            let mut vertex = Vertex {
                p: Vec3::from_array(positions[i]),
                anchor: Vec3::from_array(positions[i]),
                n,
                uv: Vec2::from_array(uv[i]),
                tangent: tangents.map_or_else(
                    || n.any_orthonormal_vector().extend(1.),
                    |t| Vec4::from_array(t[i]),
                ),
                tint: Vec3::ONE,
            };
            vertex.sculpt(kind);
            vertex
        })
        .collect();
    let mut indices: Vec<u32> = mesh.indices()?.iter().map(|i| i as u32).collect();
    if matches!(kind, MeadowBunny | RiverOtter | BristleBoar) {
        groom(kind, &mut vertices, &mut indices);
    } else if matches!(kind, ForestSongbird | CoastalGull) {
        feathers(kind, &mut vertices, &mut indices);
    }
    let (joint_ids, influences): (Vec<_>, Vec<_>) = vertices
        .iter()
        .map(|v| {
            // All three vertices in each lock pivot with its root, including
            // on either side of the leg and ear seams.
            let (base, joint, influence) = weights(kind, v.anchor, v.tile(kind));
            ([base, joint, 0, 0], [1. - influence, influence, 0., 0.])
        })
        .unzip();
    Some(
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::RENDER_WORLD,
        )
        .with_inserted_attribute(
            Mesh::ATTRIBUTE_POSITION,
            vertices.iter().map(|v| v.p.to_array()).collect::<Vec<_>>(),
        )
        .with_inserted_attribute(
            Mesh::ATTRIBUTE_NORMAL,
            vertices.iter().map(|v| v.n.to_array()).collect::<Vec<_>>(),
        )
        .with_inserted_attribute(
            Mesh::ATTRIBUTE_TANGENT,
            vertices
                .iter()
                .map(|v| v.tangent.to_array())
                .collect::<Vec<_>>(),
        )
        .with_inserted_attribute(
            Mesh::ATTRIBUTE_UV_0,
            vertices.iter().map(|v| v.uv.to_array()).collect::<Vec<_>>(),
        )
        .with_inserted_attribute(
            Mesh::ATTRIBUTE_COLOR,
            vertices
                .iter()
                .map(|v| v.tint.extend(1.).to_array())
                .collect::<Vec<_>>(),
        )
        .with_inserted_attribute(
            Mesh::ATTRIBUTE_JOINT_INDEX,
            VertexAttributeValues::Uint16x4(joint_ids),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT, influences)
        .with_inserted_indices(Indices::U32(indices)),
    )
}

// Fixed per-mesh sampling. Larger triangles get more locks, so seams and
// dense facial topology don't grow an outsized fringe.
fn groom(kind: WildlifeKind, vertices: &mut Vec<Vertex>, indices: &mut Vec<u32>) {
    let mut state = 0x836b_7ce1_u32;
    let mut random = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 / 16777216.
    };
    let (density, length) = match kind {
        RiverOtter => (4200., 0.027),
        MeadowBunny => (11500., 0.036),
        _ => (1450., 0.066),
    };
    for i in (0..indices.len()).step_by(3) {
        let [a, b, c] = [0, 1, 2].map(|j| vertices[indices[i + j] as usize]);
        let tile = a.tile(kind);
        if !(tile == 0
            || kind == RiverOtter && matches!(tile, 1 | 3)
            || kind == MeadowBunny && tile == 8)
        {
            continue;
        }
        let area = (b.p - a.p).cross(c.p - a.p).length() * 0.5;
        let count = (density * area + random()) as usize;
        for _ in 0..count {
            let mut v = a.blend(b.blend(c, random()), random().sqrt());
            let p = v.p;
            let n = v.n;
            let (trim, lay, lift) = match kind {
                RiverOtter if tile == 3 => (0.34, Vec3::new(0.5, -0.6, p.z.signum()), 0.42),
                RiverOtter => (
                    smooth(-0.55, -0.31, p.x) * smooth(1.14, 0.63, p.x),
                    Vec3::new(1., -0.17, 0.),
                    0.31,
                ),
                MeadowBunny if tile == 8 => (0.75, Vec3::new(0.8, 0.65, 0.), 0.83),
                MeadowBunny if p.y > 0.39 => {
                    (0.32 * smooth(0.60, 0.51, p.y), Vec3::new(0.25, 1., 0.), 0.4)
                }
                MeadowBunny => (
                    smooth(-0.243, -0.16, p.x) * smooth(0.5, 0.32, p.y),
                    Vec3::new(1., -0.47, 0.),
                    0.56,
                ),
                _ => {
                    // Grow stiff, upswept guard hairs along the spine, shorter
                    // locks down the flanks and a compact beard under the jaw.
                    let ridge = smooth(0.70, 0.96, p.y) * smooth(0.2, 0.04, p.z.abs());
                    let beard = smooth(0.47, 0.32, p.y) * smooth(-0.51, -0.72, p.x);
                    let trim = smooth(-0.81, -0.56, p.x) * (0.82 + 0.68 * ridge + 0.48 * beard);
                    (
                        trim,
                        Vec3::new(1., -0.56 + 0.88 * ridge - 0.53 * beard, 0.),
                        0.5 + 0.53 * ridge,
                    )
                }
            };
            let len = length * trim * (0.65 + 0.64 * random()) * smooth(0.02, 0.12, p.y);
            if len < 0.006 {
                continue;
            }
            let flow = lay + Vec3::new(0., 0.36 * random(), (random() - 0.5) * 0.44);
            let comb = (flow - n * n.dot(flow)).normalize_or(n.any_orthonormal_vector());
            let width = n.cross(comb) * len * (0.054 + random() * 0.073);
            let tip = p + (comb + n * (lift + random() * 0.22)) * len;
            v.tint *= 0.68 + random() * 0.47;
            let start = vertices.len() as u32;
            // Counter-clockwise when viewed from outside the coat.
            vertices.extend([
                Vertex {
                    p: p + width - n * 0.0006,
                    ..v
                },
                Vertex {
                    p: p - width - n * 0.0006,
                    ..v
                },
                Vertex {
                    p: tip,
                    tint: v.tint * 1.31,
                    n: (n + comb * 0.14).normalize(),
                    ..v
                },
            ]);
            indices.extend([start, start + 1, start + 2]);
        }
    }
}

// Overlapping, slightly cambered vanes. The gull already has a long planar
// wing, while the songbird GLB has folded wings and needs a full flight fan.
fn feathers(kind: WildlifeKind, vertices: &mut Vec<Vertex>, indices: &mut Vec<u32>) {
    let gull = kind == CoastalGull;
    for side in [-1., 1.] {
        for j in 0..14 {
            let t = j as f32 / 13.;
            let (base, tip, width) = if gull {
                (
                    Vec3::new(
                        -0.094 + 0.17 * t,
                        0.218 - 0.058 * t,
                        side * (0.47 - 0.28 * t),
                    ),
                    Vec3::new(
                        0.093 + 0.17 * t,
                        0.212 - 0.11 * t,
                        side * (0.922 - 0.68 * t),
                    ),
                    0.048,
                )
            } else {
                (
                    Vec3::new(-0.036 + 0.076 * t, 0.083 - 0.016 * t, 0.038 * side),
                    Vec3::new(
                        -0.014 + 0.18 * t,
                        0.118 - 0.064 * t,
                        side * (0.27 - 0.18 * t * t),
                    ),
                    0.021,
                )
            };
            // Narrow the outer fingers and stagger the tips. The inner
            // secondaries overlap to form a continuous trailing edge.
            let finger = smooth(0.53, 0., t);
            let tip = tip
                + Vec3::new(0.32, -0.12, side)
                    * width
                    * (0.49 * (j as f32 * 2.4).sin() + 0.33)
                    * finger;
            let width = width * (1. - 0.25 * finger);
            let along = (tip - base).normalize();
            let lateral = Vec3::Y.cross(along).normalize();
            let n = along.cross(lateral);
            let mut previous = vertices.len() as u32;
            for (k, (u, radius)) in [
                (0., 0.49),
                (0.37, 1.),
                (0.76, 0.82),
                (0.94, 0.43),
                (1., 0.036),
            ]
            .into_iter()
            .enumerate()
            {
                let arch = u * (1. - u) * width;
                let center =
                    base.lerp(tip, u) + Vec3::Y * (arch * 1.34) - Vec3::X * (arch * (0.7 + finger));
                let start = vertices.len() as u32;
                for offset in [-1_f32, 0., 1.] {
                    let p = center + lateral * (offset * width * radius)
                        - n * (offset.abs() * width * 0.095);
                    let shaft = if offset == 0. { 0.16 } else { 0. };
                    let shade = (0.86 - 0.23 * u + shaft) * (1. - 0.27 * finger * u);
                    let bar = if gull {
                        0.
                    } else {
                        smooth(0.30, 0.37, u) * smooth(0.65, 0.37, u)
                    };
                    let tint = Vec3::new(0.77, 0.87, 1.03).lerp(Vec3::new(1.5, 1.42, 1.15), bar);
                    vertices.push(Vertex {
                        p,
                        anchor: p,
                        n: (n + lateral * (offset * 0.28)).normalize(),
                        uv: Vec2::new(
                            if gull && j < 6 { 0.83 } else { 0.5 } + offset * 0.043,
                            0.56 + u * 0.38,
                        ),
                        tangent: lateral.extend(-1.),
                        tint: tint * shade,
                    });
                }
                if k > 0 {
                    for d in [0, 1] {
                        let a = previous + d;
                        let b = start + d;
                        indices.extend([a, b, a + 1, a + 1, b, b + 1]);
                    }
                }
                previous = start;
            }
        }
    }
}
