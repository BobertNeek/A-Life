//! Sculpted procedural full heads in local attachment space, built via 3D SDF
//! CSG and meshed with Surface Nets.
//!
//! `+Z` points forward out of the neck socket, `+Y` is up, and `[0, 0, 0]`
//! sits inside the rear base of the skull so heads seat cleanly on any spine tip.
//! Every head shapes gentle, flush flat landing pads for eyes, mouths/beaks,
//! and ears so attached parts sit cleanly without hollow craters.

use super::*;
use crate::math::dot;

type V3 = [f32; 3];

fn smooth(a: f32, b: f32, value: f32) -> f32 {
    let t = ((value - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k.max(1e-6);
    a.min(b) - h * h * k * 0.25
}

fn smax(a: f32, b: f32, k: f32) -> f32 {
    -smin(-a, -b, k)
}

fn sd_ellipsoid(p: V3, center: V3, radii: V3) -> f32 {
    let q = sub(p, center);
    let k0 = len([q[0] / radii[0], q[1] / radii[1], q[2] / radii[2]]);
    if k0 < 1e-6 {
        return -radii[0].min(radii[1]).min(radii[2]);
    }
    let k1 = len([q[0] / (radii[0] * radii[0]), q[1] / (radii[1] * radii[1]), q[2] / (radii[2] * radii[2])]);
    k0 * (k0 - 1.0) / k1.max(1e-6)
}

fn sd_tapered_capsule(p: V3, a: V3, b: V3, ra: f32, rb: f32) -> f32 {
    let pa = sub(p, a);
    let ba = sub(b, a);
    let h = (dot(pa, ba) / dot(ba, ba).max(1e-9)).clamp(0.0, 1.0);
    len(sub(pa, scale(ba, h))) - lerp(ra, rb, h)
}

/// Flatten a flush elliptical landing plane on the head surface with a soft
/// clay bevel so attached parts snap cleanly without carving deep skull holes.
/// `center` lies on the finished flat plane; `normal` points outward from it.
fn cut_flat_pad(d: f32, p: V3, center: V3, normal: V3, rx: f32, ry: f32, bevel: f32) -> (f32, f32) {
    let n = normalize_or(normal, [0.0, 0.0, 1.0]);
    let rel = sub(p, center);
    let plane_d = dot(rel, n);
    let tangent = sub(rel, scale(n, plane_d));
    let up_ref = if n[1].abs() > 0.92 { [0.0, 0.0, -1.0] } else { [0.0, 1.0, 0.0] };
    let right = normalize_or(cross(up_ref, n), [1.0, 0.0, 0.0]);
    let up = cross(n, right);
    let u = dot(tangent, right) / rx.max(1e-4);
    let v = dot(tangent, up) / ry.max(1e-4);
    let norm_r = u.hypot(v);
    let qx = (norm_r - 1.0) * rx.min(ry);
    let qy = -plane_d;
    let sd_cut = qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0);
    let out_d = smax(d, -sd_cut, bevel);
    let on_pad = (1.0 - smooth(0.65, 1.05, norm_r)) * (1.0 - smooth(0.008, 0.032, plane_d.abs()));
    (out_d, on_pad)
}

/// Extract a watertight, outward-wound `BakedMesh` from a local head SDF via Surface Nets.
fn bake_sdf_head(
    bmin: V3,
    bmax: V3,
    resolution: usize,
    eval: impl Fn(V3) -> f32,
    color_at: impl Fn(V3, V3) -> V3,
) -> BakedMesh {
    let n = resolution.clamp(16, 48);
    let stride = n + 1;
    let extent = sub(bmax, bmin);
    let step = [extent[0] / n as f32, extent[1] / n as f32, extent[2] / n as f32];

    let mut field = vec![0.0f32; stride * stride * stride];
    let grid_idx = |x: usize, y: usize, z: usize| -> usize { (z * stride + y) * stride + x };
    for z in 0..=n {
        let pz = bmin[2] + z as f32 * step[2];
        for y in 0..=n {
            let py = bmin[1] + y as f32 * step[1];
            let row = (z * stride + y) * stride;
            for x in 0..=n {
                let px = bmin[0] + x as f32 * step[0];
                field[row + x] = eval([px, py, pz]);
            }
        }
    }

    let grad = |p: V3| -> V3 {
        let e = 0.0018;
        let dx = eval([p[0] + e, p[1], p[2]]) - eval([p[0] - e, p[1], p[2]]);
        let dy = eval([p[0], p[1] + e, p[2]]) - eval([p[0], p[1] - e, p[2]]);
        let dz = eval([p[0], p[1], p[2] + e]) - eval([p[0], p[1], p[2] - e]);
        normalize_or([dx, dy, dz], [0.0, 0.0, 1.0])
    };

    const CORNERS: [[usize; 3]; 8] =
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
    const EDGES: [[usize; 2]; 12] =
        [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];

    let mut cell_to_vert = vec![u32::MAX; n * n * n];
    let cell_idx = |x: usize, y: usize, z: usize| -> usize { (z * n + y) * n + x };
    let mut mesh = BakedMesh::empty();

    for cz in 0..n {
        for cy in 0..n {
            for cx in 0..n {
                let mut vals = [0.0f32; 8];
                let mut mask = 0u8;
                for (ci, off) in CORNERS.iter().enumerate() {
                    let v = field[grid_idx(cx + off[0], cy + off[1], cz + off[2])];
                    vals[ci] = v;
                    if v < 0.0 {
                        mask |= 1 << ci;
                    }
                }
                if mask == 0 || mask == 0xFF {
                    continue;
                }

                let mut sum = [0.0f32; 3];
                let mut crossings = 0u32;
                for [a, b] in EDGES {
                    let va = vals[a];
                    let vb = vals[b];
                    if (va < 0.0) != (vb < 0.0) {
                        let denom = va - vb;
                        let t = if denom.abs() > 1e-8 { (va / denom).clamp(0.0, 1.0) } else { 0.5 };
                        let ca = CORNERS[a];
                        let cb = CORNERS[b];
                        sum[0] += lerp(ca[0] as f32, cb[0] as f32, t);
                        sum[1] += lerp(ca[1] as f32, cb[1] as f32, t);
                        sum[2] += lerp(ca[2] as f32, cb[2] as f32, t);
                        crossings += 1;
                    }
                }
                let inv = 1.0 / crossings.max(1) as f32;
                let mut pos = [
                    bmin[0] + (cx as f32 + sum[0] * inv) * step[0],
                    bmin[1] + (cy as f32 + sum[1] * inv) * step[1],
                    bmin[2] + (cz as f32 + sum[2] * inv) * step[2],
                ];
                for _ in 0..3 {
                    let d = eval(pos);
                    if d.abs() < 1e-4 {
                        break;
                    }
                    let normal = grad(pos);
                    pos = sub(pos, scale(normal, d * 0.78));
                }

                let normal = grad(pos);
                let col = color_at(pos, normal);
                let u = ((pos[0] - bmin[0]) / extent[0].max(1e-4)).clamp(0.0, 1.0);
                let v = ((pos[2] - bmin[2]) / extent[2].max(1e-4)).clamp(0.0, 1.0);
                let vert_id = mesh.positions.len() as u32;
                cell_to_vert[cell_idx(cx, cy, cz)] = vert_id;
                mesh.positions.push(pos);
                mesh.normals.push(normal);
                mesh.uvs.push([u, v]);
                mesh.colors.push([col[0], col[1], col[2], 1.0]);
                mesh.joint_indices.push([0; 4]);
                mesh.joint_weights.push([1.0, 0.0, 0.0, 0.0]);
            }
        }
    }

    let emit_quad = |indices: &mut Vec<u32>, q: [u32; 4], flip: bool| {
        if q.contains(&u32::MAX) {
            return;
        }
        if !flip {
            indices.extend_from_slice(&[q[0], q[1], q[2], q[0], q[2], q[3]]);
        } else {
            indices.extend_from_slice(&[q[0], q[3], q[2], q[0], q[2], q[1]]);
        }
    };

    for z in 1..n {
        for y in 1..n {
            for x in 0..n {
                let d0 = field[grid_idx(x, y, z)];
                let d1 = field[grid_idx(x + 1, y, z)];
                if (d0 < 0.0) != (d1 < 0.0) {
                    let q = [
                        cell_to_vert[cell_idx(x, y - 1, z - 1)],
                        cell_to_vert[cell_idx(x, y, z - 1)],
                        cell_to_vert[cell_idx(x, y, z)],
                        cell_to_vert[cell_idx(x, y - 1, z)],
                    ];
                    emit_quad(&mut mesh.indices, q, d0 >= 0.0);
                }
            }
        }
    }
    for z in 1..n {
        for y in 0..n {
            for x in 1..n {
                let d0 = field[grid_idx(x, y, z)];
                let d1 = field[grid_idx(x, y + 1, z)];
                if (d0 < 0.0) != (d1 < 0.0) {
                    let q = [
                        cell_to_vert[cell_idx(x - 1, y, z - 1)],
                        cell_to_vert[cell_idx(x - 1, y, z)],
                        cell_to_vert[cell_idx(x, y, z)],
                        cell_to_vert[cell_idx(x, y, z - 1)],
                    ];
                    emit_quad(&mut mesh.indices, q, d0 >= 0.0);
                }
            }
        }
    }
    for z in 0..n {
        for y in 1..n {
            for x in 1..n {
                let d0 = field[grid_idx(x, y, z)];
                let d1 = field[grid_idx(x, y, z + 1)];
                if (d0 < 0.0) != (d1 < 0.0) {
                    let q = [
                        cell_to_vert[cell_idx(x - 1, y - 1, z)],
                        cell_to_vert[cell_idx(x, y - 1, z)],
                        cell_to_vert[cell_idx(x, y, z)],
                        cell_to_vert[cell_idx(x - 1, y, z)],
                    ];
                    emit_quad(&mut mesh.indices, q, d0 >= 0.0);
                }
            }
        }
    }

    mesh.recompute_bounds();
    mesh
}

fn fox_eval(p: V3) -> (f32, f32, f32, f32) {
    let sp = [p[0].abs(), p[1], p[2]];
    // Full vulpine cranium + smooth neck base.
    let cranium = sd_ellipsoid(p, [0.0, 0.068, 0.172], [0.202, 0.186, 0.190]);
    let neck = sd_ellipsoid(p, [0.0, -0.004, 0.042], [0.145, 0.135, 0.118]);
    let mut d = smin(cranium, neck, 0.075);

    // Gentle brow arches framing the eye planes.
    let brow = sd_tapered_capsule(sp, [0.040, 0.148, 0.305], [0.145, 0.125, 0.258], 0.034, 0.028);
    d = smin(d, brow, 0.042);

    // Swept vulpine cheek fur ruffs flaring cleanly past the jaw.
    let cheek_upper = sd_tapered_capsule(sp, [0.128, -0.008, 0.255], [0.262, -0.026, 0.132], 0.058, 0.022);
    let cheek_lower = sd_tapered_capsule(sp, [0.112, -0.052, 0.235], [0.222, -0.078, 0.128], 0.046, 0.018);
    d = smin(d, cheek_upper, 0.048);
    d = smin(d, cheek_lower, 0.042);

    // Sleek tapered fox snout with clean forehead stop and chin.
    let snout = sd_tapered_capsule(p, [0.0, 0.005, 0.260], [0.0, -0.018, 0.432], 0.104, 0.066);
    let bridge = sd_tapered_capsule(p, [0.0, 0.048, 0.275], [0.0, 0.014, 0.422], 0.060, 0.040);
    let jaw = sd_tapered_capsule(p, [0.0, -0.072, 0.215], [0.0, -0.066, 0.402], 0.084, 0.048);
    d = smin(d, snout, 0.048);
    d = smin(d, bridge, 0.036);
    d = smin(d, jaw, 0.044);

    // Flush, gently beveled attachment planes for eyes, front mouth/nose, and ears.
    let (d, eye_pad) = cut_flat_pad(d, sp, [0.098, 0.072, 0.326], [0.36, 0.06, 0.93], 0.058, 0.052, 0.024);
    let (d, mouth_pad) = cut_flat_pad(d, p, [0.0, -0.036, 0.482], [0.0, -0.10, 0.995], 0.064, 0.050, 0.024);
    let (d, ear_pad) = cut_flat_pad(d, sp, [0.126, 0.218, 0.172], [0.54, 0.83, 0.12], 0.052, 0.046, 0.024);
    (d, eye_pad, mouth_pad, ear_pad)
}

fn feline_eval(p: V3) -> (f32, f32, f32, f32) {
    let sp = [p[0].abs(), p[1], p[2]];
    // Plush broad feline cranium + neck base.
    let cranium = sd_ellipsoid(p, [0.0, 0.064, 0.176], [0.224, 0.200, 0.196]);
    let neck = sd_ellipsoid(p, [0.0, -0.010, 0.046], [0.150, 0.136, 0.120]);
    let mut d = smin(cranium, neck, 0.072);

    // Soft brow arches and plush rounded cheeks.
    let brow = sd_tapered_capsule(sp, [0.044, 0.146, 0.316], [0.155, 0.122, 0.275], 0.036, 0.030);
    let cheek = sd_ellipsoid(sp, [0.180, -0.026, 0.208], [0.086, 0.074, 0.100]);
    d = smin(d, brow, 0.046);
    d = smin(d, cheek, 0.054);

    // Short, cute cat muzzle with rounded whisker pillows and soft chin.
    let muzzle = sd_ellipsoid(p, [0.0, -0.028, 0.332], [0.140, 0.098, 0.112]);
    let whisker_pad = sd_ellipsoid(sp, [0.066, -0.038, 0.365], [0.068, 0.056, 0.074]);
    let chin = sd_ellipsoid(p, [0.0, -0.102, 0.308], [0.088, 0.052, 0.080]);
    d = smin(d, muzzle, 0.048);
    d = smin(d, whisker_pad, 0.034);
    d = smin(d, chin, 0.038);

    // Flush forward-facing flat eye planes, mouth pad, and upper ear mounts.
    let (d, eye_pad) = cut_flat_pad(d, sp, [0.102, 0.064, 0.348], [0.26, 0.04, 0.965], 0.064, 0.058, 0.024);
    let (d, mouth_pad) = cut_flat_pad(d, p, [0.0, -0.044, 0.432], [0.0, -0.10, 0.995], 0.076, 0.054, 0.024);
    let (d, ear_pad) = cut_flat_pad(d, sp, [0.148, 0.224, 0.178], [0.58, 0.80, 0.10], 0.054, 0.048, 0.024);
    (d, eye_pad, mouth_pad, ear_pad)
}

fn dragon_eval(p: V3) -> (f32, f32, f32, f32) {
    let sp = [p[0].abs(), p[1], p[2]];
    // Sculpted reptilian cranium + neck base.
    let cranium = sd_ellipsoid(p, [0.0, 0.068, 0.172], [0.186, 0.168, 0.194]);
    let neck = sd_ellipsoid(p, [0.0, 0.0, 0.038], [0.142, 0.132, 0.116]);
    let mut d = smin(cranium, neck, 0.066);

    // Continuous swept-back dragon brow crests and angular cheek/jaw spurs.
    let brow_crest = sd_tapered_capsule(sp, [0.052, 0.142, 0.305], [0.155, 0.196, 0.048], 0.042, 0.024);
    let cheek_spur = sd_tapered_capsule(sp, [0.128, -0.048, 0.242], [0.228, -0.022, 0.055], 0.054, 0.022);
    d = smin(d, brow_crest, 0.038);
    d = smin(d, cheek_spur, 0.040);

    // Sleek organic tapered dragon snout (upper ridge + side maxillae + strong jaw).
    let snout_bridge = sd_tapered_capsule(p, [0.0, 0.052, 0.250], [0.0, 0.024, 0.478], 0.074, 0.056);
    let maxilla = sd_tapered_capsule(sp, [0.062, 0.004, 0.268], [0.044, -0.008, 0.472], 0.068, 0.050);
    let jaw = sd_tapered_capsule(p, [0.0, -0.072, 0.218], [0.0, -0.068, 0.450], 0.088, 0.056);
    let chin = sd_ellipsoid(p, [0.0, -0.082, 0.422], [0.076, 0.042, 0.068]);
    d = smin(d, snout_bridge, 0.040);
    d = smin(d, maxilla, 0.036);
    d = smin(d, jaw, 0.040);
    d = smin(d, chin, 0.034);

    // Flush side-forward eye planes under brow ridge, front snout mouth pad, and temple ear/horn pads
    // positioned cleanly below the brow crest so the crest stays intact.
    let (d, eye_pad) = cut_flat_pad(d, sp, [0.124, 0.068, 0.312], [0.54, 0.04, 0.84], 0.056, 0.048, 0.022);
    let (d, mouth_pad) = cut_flat_pad(d, p, [0.0, -0.026, 0.514], [0.0, -0.08, 0.996], 0.068, 0.054, 0.024);
    let (d, ear_pad) = cut_flat_pad(d, sp, [0.168, 0.118, 0.122], [0.84, 0.44, -0.32], 0.048, 0.042, 0.024);
    (d, eye_pad, mouth_pad, ear_pad)
}

fn owl_eval(p: V3) -> (f32, f32, f32, f32) {
    let sp = [p[0].abs(), p[1], p[2]];
    // Wide, friendly domed avian/owl head + feathered heart-disc silhouette.
    let cranium = sd_ellipsoid(p, [0.0, 0.064, 0.184], [0.236, 0.212, 0.200]);
    let neck = sd_ellipsoid(p, [0.0, -0.016, 0.052], [0.158, 0.140, 0.120]);
    let mut d = smin(cranium, neck, 0.068);

    // Sweeping V-brow into tufted crown corners + soft facial-disc cheeks.
    let brow_v = sd_tapered_capsule(sp, [0.020, 0.098, 0.362], [0.165, 0.212, 0.210], 0.038, 0.034);
    let ruff_cheek = sd_tapered_capsule(sp, [0.198, 0.088, 0.248], [0.182, -0.076, 0.255], 0.056, 0.048);
    let lower_chin = sd_ellipsoid(p, [0.0, -0.094, 0.280], [0.148, 0.074, 0.112]);
    d = smin(d, brow_v, 0.038);
    d = smin(d, ruff_cheek, 0.048);
    d = smin(d, lower_chin, 0.050);

    // Big flush forward-facing facial-disc eye planes, central flat beak/mouth pad, and crown ear pads.
    let (d, eye_pad) = cut_flat_pad(d, sp, [0.104, 0.064, 0.364], [0.20, 0.02, 0.98], 0.070, 0.064, 0.024);
    let (d, mouth_pad) = cut_flat_pad(d, p, [0.0, -0.042, 0.382], [0.0, -0.10, 0.995], 0.062, 0.052, 0.024);
    let (d, ear_pad) = cut_flat_pad(d, sp, [0.166, 0.220, 0.185], [0.62, 0.78, 0.08], 0.050, 0.046, 0.024);
    (d, eye_pad, mouth_pad, ear_pad)
}

fn axolotl_eval(p: V3) -> (f32, f32, f32, f32) {
    let sp = [p[0].abs(), p[1], p[2]];
    // Broad, smooth, cheerful amphibian dome with wide cheeks and smiling snout.
    let cranium = sd_ellipsoid(p, [0.0, 0.050, 0.182], [0.268, 0.172, 0.198]);
    let neck = sd_ellipsoid(p, [0.0, -0.008, 0.044], [0.176, 0.126, 0.118]);
    let mut d = smin(cranium, neck, 0.074);

    // Wide rounded snout + soft cheek gill-collar swellings + smooth lower jaw.
    let snout = sd_ellipsoid(p, [0.0, -0.014, 0.305], [0.214, 0.116, 0.144]);
    let cheek = sd_ellipsoid(sp, [0.224, 0.004, 0.158], [0.080, 0.084, 0.104]);
    let jaw = sd_ellipsoid(p, [0.0, -0.080, 0.266], [0.178, 0.056, 0.128]);
    d = smin(d, snout, 0.058);
    d = smin(d, cheek, 0.056);
    d = smin(d, jaw, 0.050);

    // Wide-set flush eye planes, broad front smile pad, and flush side gill/ear pads.
    let (d, eye_pad) = cut_flat_pad(d, sp, [0.144, 0.068, 0.354], [0.42, 0.16, 0.89], 0.058, 0.052, 0.026);
    let (d, mouth_pad) = cut_flat_pad(d, p, [0.0, -0.036, 0.436], [0.0, -0.10, 0.995], 0.098, 0.052, 0.026);
    let (d, ear_pad) = cut_flat_pad(d, sp, [0.284, 0.028, 0.135], [0.94, 0.16, -0.30], 0.058, 0.064, 0.026);
    (d, eye_pad, mouth_pad, ear_pad)
}

fn beast_eval(p: V3) -> (f32, f32, f32, f32) {
    let sp = [p[0].abs(), p[1], p[2]];
    // Strong, sculptural hound/bear/beast skull with heavy brow and sturdy muzzle.
    let cranium = sd_ellipsoid(p, [0.0, 0.076, 0.172], [0.218, 0.208, 0.196]);
    let neck = sd_ellipsoid(p, [0.0, 0.0, 0.038], [0.168, 0.156, 0.122]);
    let mut d = smin(cranium, neck, 0.072);

    // Heavy overhanging brow bar and broad rounded cheekbones.
    let brow = sd_tapered_capsule(sp, [0.030, 0.152, 0.320], [0.168, 0.138, 0.275], 0.048, 0.040);
    let cheek = sd_ellipsoid(sp, [0.188, -0.026, 0.212], [0.084, 0.080, 0.104]);
    d = smin(d, brow, 0.038);
    d = smin(d, cheek, 0.050);

    // Organic broad bear/hound muzzle (smooth bridge + side jowls + strong chin, no boxy corners).
    let muzzle_top = sd_tapered_capsule(p, [0.0, 0.012, 0.258], [0.0, -0.008, 0.432], 0.118, 0.092);
    let jowl = sd_ellipsoid(sp, [0.082, -0.034, 0.365], [0.076, 0.068, 0.098]);
    let jaw = sd_tapered_capsule(p, [0.0, -0.088, 0.228], [0.0, -0.086, 0.408], 0.102, 0.072);
    d = smin(d, muzzle_top, 0.044);
    d = smin(d, jowl, 0.042);
    d = smin(d, jaw, 0.044);

    // Flush under-brow eye planes, broad front muzzle/mouth pad, and sturdy upper ear/horn pads.
    let (d, eye_pad) = cut_flat_pad(d, sp, [0.112, 0.072, 0.344], [0.34, 0.04, 0.94], 0.060, 0.054, 0.024);
    let (d, mouth_pad) = cut_flat_pad(d, p, [0.0, -0.036, 0.498], [0.0, -0.08, 0.996], 0.084, 0.062, 0.024);
    let (d, ear_pad) = cut_flat_pad(d, sp, [0.162, 0.232, 0.170], [0.62, 0.78, 0.08], 0.054, 0.048, 0.024);
    (d, eye_pad, mouth_pad, ear_pad)
}

pub(super) fn bake_head(id: &str, coat: &CoatAppearance) -> Option<BakedMesh> {
    let primary = rgb_u8_to_srgb_f32(coat.primary_rgb);
    let secondary = rgb_u8_to_srgb_f32(coat.secondary_rgb);
    let accent = rgb_u8_to_srgb_f32(coat.accent_rgb);
    let pad_tint = lerp3(primary, secondary, 0.22);

    let mesh = match id {
        "head-round" | "head-long" => {
            let (center, radii) = if id == "head-long" {
                ([0., 0.018, 0.228], [0.168, 0.193, 0.293])
            } else {
                ([0., 0.018, 0.151], [0.216, 0.216, 0.216])
            };
            bake_sdf_head(
                [-0.26, -0.24, -0.11],
                [0.26, 0.28, center[2] + radii[2] + 0.04],
                36,
                |p| sd_ellipsoid(p, center, radii),
                |p, _| lerp3(primary, accent, 0.28 * smooth(0.03, -0.17, p[1])),
            )
        }
        "head-fox" => bake_sdf_head(
            [-0.31, -0.18, -0.11],
            [0.31, 0.30, 0.54],
            32,
            |p| fox_eval(p).0,
            |p, n| {
                let (_, eye_pad, mouth_pad, _) = fox_eval(p);
                let lower_face = smooth(0.02, -0.10, p[1]) * smooth(0.08, 0.30, p[2]);
                let cheek_fluff = smooth(0.13, 0.25, p[0].abs()) * smooth(0.08, -0.06, p[1]);
                let col = lerp3(primary, accent, (lower_face * 0.85 + cheek_fluff * 0.72).clamp(0.0, 0.9));
                let col = lerp3(col, accent, mouth_pad * 0.22);
                let col = lerp3(col, pad_tint, eye_pad * 0.22);
                lerp3(col, secondary, smooth(0.15, 0.28, n[1]) * 0.08)
            },
        ),
        "head-feline" => bake_sdf_head(
            [-0.30, -0.20, -0.11],
            [0.30, 0.31, 0.49],
            32,
            |p| feline_eval(p).0,
            |p, _| {
                let (_, eye_pad, mouth_pad, _) = feline_eval(p);
                let muzzle_cream = smooth(0.22, 0.38, p[2]) * smooth(0.04, -0.10, p[1]);
                let col = lerp3(primary, accent, (muzzle_cream * 0.82 + mouth_pad * 0.22).clamp(0.0, 0.88));
                lerp3(col, pad_tint, eye_pad * 0.20)
            },
        ),
        "head-dragon" => bake_sdf_head(
            [-0.30, -0.19, -0.11],
            [0.30, 0.30, 0.58],
            32,
            |p| dragon_eval(p).0,
            |p, _| {
                let (_, eye_pad, mouth_pad, _) = dragon_eval(p);
                let underjaw = smooth(-0.02, -0.12, p[1]);
                let crest = smooth(0.10, 0.22, p[1]) * smooth(0.06, 0.18, p[0].abs());
                let col = lerp3(primary, secondary, crest * 0.52);
                let col = lerp3(col, accent, (underjaw * 0.65 + mouth_pad * 0.16).clamp(0.0, 0.78));
                lerp3(col, pad_tint, eye_pad * 0.26)
            },
        ),
        "head-owl" => bake_sdf_head(
            [-0.31, -0.21, -0.11],
            [0.31, 0.32, 0.45],
            32,
            |p| owl_eval(p).0,
            |p, _| {
                let (_, eye_pad, mouth_pad, _) = owl_eval(p);
                let disc = smooth(0.22, 0.35, p[2]) * (1.0 - smooth(0.15, 0.25, p[0].abs().hypot(p[1] - 0.03)));
                let col = lerp3(primary, accent, (disc * 0.72 + mouth_pad * 0.20).clamp(0.0, 0.84));
                lerp3(col, pad_tint, eye_pad * 0.16)
            },
        ),
        "head-axolotl" => bake_sdf_head(
            [-0.35, -0.19, -0.11],
            [0.35, 0.27, 0.50],
            32,
            |p| axolotl_eval(p).0,
            |p, _| {
                let (_, eye_pad, mouth_pad, ear_pad) = axolotl_eval(p);
                let belly = smooth(0.0, -0.12, p[1]);
                let col = lerp3(primary, accent, (belly * 0.72 + mouth_pad * 0.18).clamp(0.0, 0.82));
                let col = lerp3(col, secondary, ear_pad * 0.18);
                lerp3(col, pad_tint, eye_pad * 0.18)
            },
        ),
        "head-beast" => bake_sdf_head(
            [-0.32, -0.21, -0.11],
            [0.32, 0.33, 0.56],
            32,
            |p| beast_eval(p).0,
            |p, _| {
                let (_, eye_pad, mouth_pad, _) = beast_eval(p);
                let muzzle_front = smooth(0.26, 0.46, p[2]) * smooth(0.06, -0.10, p[1]);
                let brow_band = smooth(0.10, 0.20, p[1]) * smooth(0.16, 0.32, p[2]);
                let col = lerp3(primary, secondary, brow_band * 0.42);
                let col = lerp3(col, accent, (muzzle_front * 0.62 + mouth_pad * 0.20).clamp(0.0, 0.80));
                lerp3(col, pad_tint, eye_pad * 0.24)
            },
        ),
        _ => return None,
    };
    Some(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sculpted_heads_have_flat_eye_and_mouth_attachment_pads() {
        type HeadEval = fn(V3) -> (f32, f32, f32, f32);
        struct PadCase(&'static str, HeadEval, V3, V3, V3, V3);
        let coat = CoatAppearance::default();
        let cases = [
            PadCase(
                "head-fox",
                fox_eval,
                [0.098, 0.072, 0.326],
                [0.36, 0.06, 0.93],
                [0.0, -0.036, 0.482],
                [0.0, -0.10, 0.995],
            ),
            PadCase(
                "head-feline",
                feline_eval,
                [0.102, 0.064, 0.348],
                [0.26, 0.04, 0.965],
                [0.0, -0.044, 0.432],
                [0.0, -0.10, 0.995],
            ),
            PadCase(
                "head-dragon",
                dragon_eval,
                [0.124, 0.068, 0.312],
                [0.54, 0.04, 0.84],
                [0.0, -0.026, 0.514],
                [0.0, -0.08, 0.996],
            ),
            PadCase(
                "head-owl",
                owl_eval,
                [0.104, 0.064, 0.364],
                [0.20, 0.02, 0.98],
                [0.0, -0.042, 0.382],
                [0.0, -0.10, 0.995],
            ),
            PadCase(
                "head-axolotl",
                axolotl_eval,
                [0.144, 0.068, 0.354],
                [0.42, 0.16, 0.89],
                [0.0, -0.036, 0.436],
                [0.0, -0.10, 0.995],
            ),
            PadCase(
                "head-beast",
                beast_eval,
                [0.112, 0.072, 0.344],
                [0.34, 0.04, 0.94],
                [0.0, -0.036, 0.498],
                [0.0, -0.08, 0.996],
            ),
        ];

        for PadCase(id, eval_fn, eye_c, eye_n, mouth_c, mouth_n) in cases {
            let mesh = bake_head(id, &coat).expect(id);
            assert!(mesh.triangle_count() > 500, "{id} should have rich sculpted geometry");
            for (label, c, n_raw) in [("eye", eye_c, eye_n), ("mouth", mouth_c, mouth_n)] {
                let n = normalize_or(n_raw, [0.0, 0.0, 1.0]);
                let d0 = eval_fn(c).0;
                assert!(d0.abs() < 0.022, "{id} {label} pad center is not on surface: d={d0}");
                let e = 0.002;
                let g = normalize_or(
                    [
                        eval_fn([c[0] + e, c[1], c[2]]).0 - eval_fn([c[0] - e, c[1], c[2]]).0,
                        eval_fn([c[0], c[1] + e, c[2]]).0 - eval_fn([c[0], c[1] - e, c[2]]).0,
                        eval_fn([c[0], c[1], c[2] + e]).0 - eval_fn([c[0], c[1], c[2] - e]).0,
                    ],
                    [0.0, 0.0, 1.0],
                );
                assert!(dot(g, n) > 0.92, "{id} {label} pad normal {g:?} does not match flat plane {n:?}");
            }
        }
    }
}
