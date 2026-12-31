//! Sculpted procedural full heads built via 3D SDF CSG and Surface Nets (`+Z` forward, `+Y` up).

use super::smoothstep as smooth;
use super::*;
use crate::math::dot;

type V3 = [f32; 3];

#[derive(Clone, Copy)]
enum Prim {
    Ell(bool, V3, V3, f32),
    Cap(bool, V3, V3, f32, f32, f32),
}

#[derive(Clone, Copy)]
struct Pad(bool, V3, V3, f32, f32, f32);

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

/// Flatten a flush elliptical landing plane on the head surface with a soft bevel.
fn cut_flat_pad(d: f32, p: V3, sp: V3, pad: Pad) -> (f32, f32) {
    let Pad(sym, center, normal, rx, ry, bevel) = pad;
    let n = normalize_or(normal, [0.0, 0.0, 1.0]);
    let rel = sub(if sym { sp } else { p }, center);
    let plane_d = dot(rel, n);
    let tangent = sub(rel, scale(n, plane_d));
    let up_ref = if n[1].abs() > 0.92 { [0.0, 0.0, -1.0] } else { [0.0, 1.0, 0.0] };
    let right = normalize_or(cross(up_ref, n), [1.0, 0.0, 0.0]);
    let up = cross(n, right);
    let norm_r = (dot(tangent, right) / rx.max(1e-4)).hypot(dot(tangent, up) / ry.max(1e-4));
    let qx = (norm_r - 1.0) * rx.min(ry);
    let qy = -plane_d;
    let sd_cut = qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0);
    let on_pad = (1.0 - smooth(0.65, 1.05, norm_r)) * (1.0 - smooth(0.008, 0.032, plane_d.abs()));
    (smax(d, -sd_cut, bevel), on_pad)
}

fn eval_head(p: V3, base: (V3, V3), prims: &[Prim], pads: [Pad; 3]) -> (f32, f32, f32, f32) {
    let sp = [p[0].abs(), p[1], p[2]];
    let mut d = sd_ellipsoid(p, base.0, base.1);
    for &prim in prims {
        let (pd, k) = match prim {
            Prim::Ell(sym, c, r, k) => (sd_ellipsoid(if sym { sp } else { p }, c, r), k),
            Prim::Cap(sym, a, b, ra, rb, k) => (sd_tapered_capsule(if sym { sp } else { p }, a, b, ra, rb), k),
        };
        d = smin(d, pd, k);
    }
    let (d, p0) = cut_flat_pad(d, p, sp, pads[0]);
    let (d, p1) = cut_flat_pad(d, p, sp, pads[1]);
    let (d, p2) = cut_flat_pad(d, p, sp, pads[2]);
    (d, p0, p1, p2)
}

fn bake_sdf_head(
    bmin: V3,
    bmax: V3,
    resolution: usize,
    eval: impl Fn(V3) -> f32,
    color_at: impl Fn(V3, V3) -> V3,
) -> BakedMesh {
    let extent = sub(bmax, bmin);
    let grad = |p: V3| -> V3 {
        let e = 0.0018;
        normalize_or(
            [
                eval([p[0] + e, p[1], p[2]]) - eval([p[0] - e, p[1], p[2]]),
                eval([p[0], p[1] + e, p[2]]) - eval([p[0], p[1] - e, p[2]]),
                eval([p[0], p[1], p[2] + e]) - eval([p[0], p[1], p[2] - e]),
            ],
            [0.0, 0.0, 1.0],
        )
    };
    super::surface_nets(bmin, bmax, resolution.clamp(16, 48), 3, 0.78, &eval, grad, |pos, normal, mesh| {
        let col = color_at(pos, normal);
        let u = ((pos[0] - bmin[0]) / extent[0].max(1e-4)).clamp(0.0, 1.0);
        let v = ((pos[2] - bmin[2]) / extent[2].max(1e-4)).clamp(0.0, 1.0);
        mesh.push_vertex(pos, normal, [u, v], [col[0], col[1], col[2], 1.0]);
    })
}

pub(super) fn bake_head(id: &str, coat: &CoatAppearance) -> Option<BakedMesh> {
    use Prim::*;
    let primary = rgb_u8_to_srgb_f32(coat.primary_rgb);
    let secondary = rgb_u8_to_srgb_f32(coat.secondary_rgb);
    let accent = rgb_u8_to_srgb_f32(coat.accent_rgb);
    let pad_tint = lerp3(primary, secondary, 0.22);

    if matches!(id, "head-round" | "head-long") {
        let (center, radii) = if id == "head-long" {
            ([0., 0.018, 0.228], [0.168, 0.193, 0.293])
        } else {
            ([0., 0.018, 0.151], [0.216; 3])
        };
        return Some(bake_sdf_head(
            [-0.26, -0.24, -0.11],
            [0.26, 0.28, center[2] + radii[2] + 0.04],
            36,
            |p| sd_ellipsoid(p, center, radii),
            |p, _| lerp3(primary, accent, 0.28 * smooth(0.03, -0.17, p[1])),
        ));
    }

    let (bmin, bmax, base, prims, pads): (V3, V3, (V3, V3), &[Prim], [Pad; 3]) = match id {
        "head-fox" => (
            [-0.31, -0.18, -0.11],
            [0.31, 0.30, 0.54],
            ([0., 0.068, 0.172], [0.202, 0.186, 0.190]),
            &[
                Ell(false, [0., -0.004, 0.042], [0.145, 0.135, 0.118], 0.075),
                Cap(true, [0.040, 0.148, 0.305], [0.145, 0.125, 0.258], 0.034, 0.028, 0.042),
                Cap(true, [0.128, -0.008, 0.255], [0.262, -0.026, 0.132], 0.058, 0.022, 0.048),
                Cap(true, [0.112, -0.052, 0.235], [0.222, -0.078, 0.128], 0.046, 0.018, 0.042),
                Cap(false, [0., 0.005, 0.260], [0., -0.018, 0.432], 0.104, 0.066, 0.048),
                Cap(false, [0., 0.048, 0.275], [0., 0.014, 0.422], 0.060, 0.040, 0.036),
                Cap(false, [0., -0.072, 0.215], [0., -0.066, 0.402], 0.084, 0.048, 0.044),
            ],
            [
                Pad(true, [0.098, 0.072, 0.326], [0.36, 0.06, 0.93], 0.058, 0.052, 0.024),
                Pad(false, [0., -0.036, 0.482], [0., -0.10, 0.995], 0.064, 0.050, 0.024),
                Pad(true, [0.126, 0.218, 0.172], [0.54, 0.83, 0.12], 0.052, 0.046, 0.024),
            ],
        ),
        "head-feline" => (
            [-0.30, -0.20, -0.11],
            [0.30, 0.31, 0.49],
            ([0., 0.064, 0.176], [0.224, 0.200, 0.196]),
            &[
                Ell(false, [0., -0.010, 0.046], [0.150, 0.136, 0.120], 0.072),
                Cap(true, [0.044, 0.146, 0.316], [0.155, 0.122, 0.275], 0.036, 0.030, 0.046),
                Ell(true, [0.180, -0.026, 0.208], [0.086, 0.074, 0.100], 0.054),
                Ell(false, [0., -0.028, 0.332], [0.140, 0.098, 0.112], 0.048),
                Ell(true, [0.066, -0.038, 0.365], [0.068, 0.056, 0.074], 0.034),
                Ell(false, [0., -0.102, 0.308], [0.088, 0.052, 0.080], 0.038),
            ],
            [
                Pad(true, [0.102, 0.064, 0.348], [0.26, 0.04, 0.965], 0.064, 0.058, 0.024),
                Pad(false, [0., -0.044, 0.432], [0., -0.10, 0.995], 0.076, 0.054, 0.024),
                Pad(true, [0.148, 0.224, 0.178], [0.58, 0.80, 0.10], 0.054, 0.048, 0.024),
            ],
        ),
        "head-dragon" => (
            [-0.30, -0.19, -0.11],
            [0.30, 0.30, 0.58],
            ([0., 0.068, 0.172], [0.186, 0.168, 0.194]),
            &[
                Ell(false, [0., 0., 0.038], [0.142, 0.132, 0.116], 0.066),
                Cap(true, [0.052, 0.142, 0.305], [0.155, 0.196, 0.048], 0.042, 0.024, 0.038),
                Cap(true, [0.128, -0.048, 0.242], [0.228, -0.022, 0.055], 0.054, 0.022, 0.040),
                Cap(false, [0., 0.052, 0.250], [0., 0.024, 0.478], 0.074, 0.056, 0.040),
                Cap(true, [0.062, 0.004, 0.268], [0.044, -0.008, 0.472], 0.068, 0.050, 0.036),
                Cap(false, [0., -0.072, 0.218], [0., -0.068, 0.450], 0.088, 0.056, 0.040),
                Ell(false, [0., -0.082, 0.422], [0.076, 0.042, 0.068], 0.034),
            ],
            [
                Pad(true, [0.124, 0.068, 0.312], [0.54, 0.04, 0.84], 0.056, 0.048, 0.022),
                Pad(false, [0., -0.026, 0.514], [0., -0.08, 0.996], 0.068, 0.054, 0.024),
                Pad(true, [0.168, 0.118, 0.122], [0.84, 0.44, -0.32], 0.048, 0.042, 0.024),
            ],
        ),
        "head-owl" => (
            [-0.31, -0.21, -0.11],
            [0.31, 0.32, 0.45],
            ([0., 0.064, 0.184], [0.236, 0.212, 0.200]),
            &[
                Ell(false, [0., -0.016, 0.052], [0.158, 0.140, 0.120], 0.068),
                Cap(true, [0.020, 0.098, 0.362], [0.165, 0.212, 0.210], 0.038, 0.034, 0.038),
                Cap(true, [0.198, 0.088, 0.248], [0.182, -0.076, 0.255], 0.056, 0.048, 0.048),
                Ell(false, [0., -0.094, 0.280], [0.148, 0.074, 0.112], 0.050),
            ],
            [
                Pad(true, [0.104, 0.064, 0.364], [0.20, 0.02, 0.98], 0.070, 0.064, 0.024),
                Pad(false, [0., -0.042, 0.382], [0., -0.10, 0.995], 0.062, 0.052, 0.024),
                Pad(true, [0.166, 0.220, 0.185], [0.62, 0.78, 0.08], 0.050, 0.046, 0.024),
            ],
        ),
        "head-axolotl" => (
            [-0.35, -0.19, -0.11],
            [0.35, 0.27, 0.50],
            ([0., 0.050, 0.182], [0.268, 0.172, 0.198]),
            &[
                Ell(false, [0., -0.008, 0.044], [0.176, 0.126, 0.118], 0.074),
                Ell(false, [0., -0.014, 0.305], [0.214, 0.116, 0.144], 0.058),
                Ell(true, [0.224, 0.004, 0.158], [0.080, 0.084, 0.104], 0.056),
                Ell(false, [0., -0.080, 0.266], [0.178, 0.056, 0.128], 0.050),
            ],
            [
                Pad(true, [0.144, 0.068, 0.354], [0.42, 0.16, 0.89], 0.058, 0.052, 0.026),
                Pad(false, [0., -0.036, 0.436], [0., -0.10, 0.995], 0.098, 0.052, 0.026),
                Pad(true, [0.284, 0.028, 0.135], [0.94, 0.16, -0.30], 0.058, 0.064, 0.026),
            ],
        ),
        "head-beast" => (
            [-0.32, -0.21, -0.11],
            [0.32, 0.33, 0.56],
            ([0., 0.076, 0.172], [0.218, 0.208, 0.196]),
            &[
                Ell(false, [0., 0., 0.038], [0.168, 0.156, 0.122], 0.072),
                Cap(true, [0.030, 0.152, 0.320], [0.168, 0.138, 0.275], 0.048, 0.040, 0.038),
                Ell(true, [0.188, -0.026, 0.212], [0.084, 0.080, 0.104], 0.050),
                Cap(false, [0., 0.012, 0.258], [0., -0.008, 0.432], 0.118, 0.092, 0.044),
                Ell(true, [0.082, -0.034, 0.365], [0.076, 0.068, 0.098], 0.042),
                Cap(false, [0., -0.088, 0.228], [0., -0.086, 0.408], 0.102, 0.072, 0.044),
            ],
            [
                Pad(true, [0.112, 0.072, 0.344], [0.34, 0.04, 0.94], 0.060, 0.054, 0.024),
                Pad(false, [0., -0.036, 0.498], [0., -0.08, 0.996], 0.084, 0.062, 0.024),
                Pad(true, [0.162, 0.232, 0.170], [0.62, 0.78, 0.08], 0.054, 0.048, 0.024),
            ],
        ),
        _ => return None,
    };

    let eval = |p| eval_head(p, base, prims, pads);
    Some(bake_sdf_head(
        bmin,
        bmax,
        32,
        |p| eval(p).0,
        |p, n| {
            let (_, eye_pad, mouth_pad, ear_pad) = eval(p);
            match id {
                "head-fox" => {
                    let lower = smooth(0.02, -0.10, p[1]) * smooth(0.08, 0.30, p[2]);
                    let fluff = smooth(0.13, 0.25, p[0].abs()) * smooth(0.08, -0.06, p[1]);
                    let col = lerp3(primary, accent, (lower * 0.85 + fluff * 0.72).clamp(0.0, 0.9));
                    let col = lerp3(lerp3(col, accent, mouth_pad * 0.22), pad_tint, eye_pad * 0.22);
                    lerp3(col, secondary, smooth(0.15, 0.28, n[1]) * 0.08)
                }
                "head-feline" => {
                    let cream = smooth(0.22, 0.38, p[2]) * smooth(0.04, -0.10, p[1]);
                    lerp3(
                        lerp3(primary, accent, (cream * 0.82 + mouth_pad * 0.22).clamp(0.0, 0.88)),
                        pad_tint,
                        eye_pad * 0.20,
                    )
                }
                "head-dragon" => {
                    let crest = smooth(0.10, 0.22, p[1]) * smooth(0.06, 0.18, p[0].abs());
                    let col = lerp3(primary, secondary, crest * 0.52);
                    let col =
                        lerp3(col, accent, (smooth(-0.02, -0.12, p[1]) * 0.65 + mouth_pad * 0.16).clamp(0.0, 0.78));
                    lerp3(col, pad_tint, eye_pad * 0.26)
                }
                "head-owl" => {
                    let disc = smooth(0.22, 0.35, p[2]) * (1.0 - smooth(0.15, 0.25, p[0].abs().hypot(p[1] - 0.03)));
                    lerp3(
                        lerp3(primary, accent, (disc * 0.72 + mouth_pad * 0.20).clamp(0.0, 0.84)),
                        pad_tint,
                        eye_pad * 0.16,
                    )
                }
                "head-axolotl" => {
                    let col =
                        lerp3(primary, accent, (smooth(0.0, -0.12, p[1]) * 0.72 + mouth_pad * 0.18).clamp(0.0, 0.82));
                    lerp3(lerp3(col, secondary, ear_pad * 0.18), pad_tint, eye_pad * 0.18)
                }
                _ => {
                    let muzzle = smooth(0.26, 0.46, p[2]) * smooth(0.06, -0.10, p[1]);
                    let brow = smooth(0.10, 0.20, p[1]) * smooth(0.16, 0.32, p[2]);
                    let col = lerp3(
                        lerp3(primary, secondary, brow * 0.42),
                        accent,
                        (muzzle * 0.62 + mouth_pad * 0.20).clamp(0.0, 0.80),
                    );
                    lerp3(col, pad_tint, eye_pad * 0.24)
                }
            }
        },
    ))
}
