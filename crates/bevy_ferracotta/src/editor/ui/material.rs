//! Material swatches emphasize large features that survive a 36px preview.
//! Keep the coat tint, but use a characteristic undertone and light response
//! for each finish so black or white coats still have readable thumbnails.
use super::{SurfaceTexture, Vec2, Vec3};
use SurfaceTexture::*;

pub(super) fn pixels(surface: SurfaceTexture, tint: [u8; 3]) -> Vec<u8> {
    let pigment: [u8; 3] = match surface {
        Fur => [222, 137, 62],
        Woolly => [255, 232, 190],
        Feathery => [65, 163, 190],
        Scales => [66, 182, 123],
        SmoothSkin => [244, 157, 127],
        Slime => [84, 227, 126],
        Chitin => [117, 93, 202],
        Pebbled => [170, 161, 143],
        Bark => [180, 109, 56],
        Crystal => [77, 180, 255],
        Terracotta => [232, 103, 51],
        Metal => [175, 194, 217],
    };
    let base = Vec3::from_array(pigment.map(f32::from)).lerp(Vec3::from_array(tint.map(f32::from)), 0.24) / 255.;
    let mut pixels = Vec::with_capacity(128 * 128 * 4);
    for j in 0..128 {
        for i in 0..128 {
            let x = (i as f32 - 63.5) / 63.;
            let y = (63.5 - j as f32) / 63.;
            let r2 = x * x + y * y;
            if r2 >= 1. {
                pixels.extend([0; 4]);
                continue;
            }
            let color = shade(surface, base, x, y, (1. - r2).sqrt());
            pixels.extend(color.to_array().map(|v| (255. * v).round() as u8));
            pixels.push(255);
        }
    }
    pixels
}

fn line(distance: f32, width: f32) -> f32 {
    (0.5 + (width - distance.abs()) * 32.).clamp(0., 1.)
}

// Rounded fleece, individual stones and clay cracks all use the same
// irregular cells. The two closest centers determine the distance to a seam.
fn cells(p: Vec2) -> (Vec2, f32) {
    let mut nearest = Vec2::splat(3.);
    let mut second = 18.;
    for j in -1..=1 {
        for i in -1..=1 {
            let grid = p.floor() + Vec2::new(i as f32, j as f32);
            let seed = grid.dot(Vec2::new(31.3, 17.7));
            let offset = Vec2::new(seed.sin(), (seed * 3.9).cos()) * 0.34;
            let d = p - (grid + 0.5 + offset);
            let r2 = d.length_squared();
            if r2 < nearest.length_squared() {
                second = nearest.length_squared();
                nearest = d;
            } else {
                second = second.min(r2);
            }
        }
    }
    (nearest, second.sqrt() - nearest.length())
}

fn shade(surface: SurfaceTexture, base: Vec3, x: f32, y: f32, z: f32) -> Vec3 {
    let p = Vec2::new(x, y);
    let light = 0.58 + 0.46 * z + 0.31 * y - 0.19 * x;
    let shine = (-0.43 * x + 0.52 * y + 0.738 * z).max(0.);
    let white = Vec3::ONE;
    match surface {
        Fur => {
            // Tapered tufts with finer strands following the same curved comb.
            let curl = x + 0.24 * y + 0.08 * (5. * y + 3. * x).sin();
            let tip = (curl * 3.5).round() - curl * 3.5;
            let lock = (y * 12. + tip.abs() * 5. + (curl * 11.).sin()).sin();
            let strand = (curl * 59. + y * 3. + lock).cos();
            base * light * (0.86 + 0.30 * lock + 0.17 * strand) + 0.20 * shine.powi(5)
        }
        Woolly => {
            let (d, edge) = cells(p * 2.45);
            let roll = (d.length() * 13. + d.y.atan2(d.x)).cos();
            base * light * (0.84 + 0.17 * roll + 0.27 * (d.y - d.x) - 0.30 * line(edge, 0.09)) + 0.15 * z
        }
        Feathery => {
            let along = 0.58 * x + 0.81 * y;
            let across = 0.81 * x - 0.58 * y + 0.13 * along * along;
            let vane = across.abs() + 0.49 * along * along;
            let barbs = along - 1.18 * across.abs();
            let gaps = line(barbs + 0.64, 0.15 * across.abs()) + line(barbs + 0.14, 0.10 * across.abs());
            let plume = base * (1.03 + 0.22 * (barbs * 28.).sin() + 0.24 * across.signum()) + 0.12;
            let body = (base * 0.30).lerp(plume, line(vane, 0.46) * (1. - gaps)) * light;
            body.lerp(white, line(across, 0.048 - 0.023 * along))
        }
        Scales => {
            // Each row overlaps the one below it by half a scale.
            let mut color = base;
            for row in -3..=3 {
                let row = row as f32;
                let u = x / 0.52 + 0.5 * row;
                let dx = (u - u.round()) * 2.;
                let dy = (y - row * 0.36) / 0.43;
                let rim = dx * dx + dy * dy;
                if dy <= 0. && rim < 1. {
                    color = base * (1.17 + 0.51 * dy - 0.20 * dx) + 0.23 * line(rim - 0.85, 0.08);
                }
            }
            color * light
        }
        SmoothSkin => {
            let (d, _) = cells(p * 5.);
            let pore = line(d.length(), 0.16) * (1. - shine.powi(3));
            base * (light - 0.24 * pore) + 0.17 * shine.powi(6)
        }
        Slime => {
            let mut gel = base * (0.64 * light + 0.52 * (1. - z) + 0.49 * (-y).max(0.));
            for (cx, cy, radius) in [(0.34, 0.14, 0.25), (-0.34, -0.35, 0.17), (0.10, -0.61, 0.09)] {
                let d = (p - Vec2::new(cx, cy)) / radius;
                gel += line(d.length() - 0.89, 0.09) * (0.32 - 0.22 * d.y);
                gel += line((d - Vec2::new(-0.32, 0.39)).length(), 0.23) * 0.75;
            }
            gel + 0.85 * shine.powi(38) + 0.26 * line(z, 0.26)
        }
        Chitin => {
            let seam = y - 0.43 + 0.52 * x * x;
            let ridge = if seam < 0. { x.abs().min(-seam) } else { seam };
            let plate = base.lerp(Vec3::new(0.18, 0.92, 0.84), 0.82 * (1. - z));
            let streak = Vec2::new(5. * (x.abs() - 0.39 + 0.32 * y * y), 1.9 * (y + 0.08));
            let reflection = (1. - streak.length_squared()).max(0.).powi(3);
            (plate * (0.63 * light + 0.36 * line(ridge - 0.09, 0.04)) + 0.55 * reflection + 0.54 * shine.powi(20))
                * (1. - 0.87 * line(ridge, 0.044))
        }
        Pebbled => {
            let (d, edge) = cells(p * 2.1);
            let bump = 0.91 + 0.42 * (d.y - d.x) - 0.46 * d.length_squared();
            base * light * (bump + 0.25 * line(edge - 0.18, 0.08)) * (1. - 0.76 * line(edge, 0.12))
        }
        Bark => {
            let knot = Vec2::new(x + 0.15, (y - 0.12) * 0.56).length();
            let grain = x + 0.06 * (8. * y + x * 7.).sin() + 0.12 * (6. * knot).sin();
            let rings = if knot < 0.33 { knot * 39. } else { grain * 20. };
            base * light * (0.77 + 0.30 * rings.cos() + 0.17 * (rings * 2.3).sin())
        }
        Crystal => {
            let sector = y.atan2(x) * 4. / std::f32::consts::PI;
            let facet = sector.round();
            let depth = p.length() * ((sector - facet) * std::f32::consts::FRAC_PI_4).cos();
            let face = if depth < 0.49 {
                0.91 + 0.3 * y
            } else if depth < 0.93 {
                0.79 + 0.51 * (facet * 2.35).sin()
            } else {
                0.42
            };
            base * face + 0.46 * line(depth - 0.49, 0.027) + 0.62 * shine.powi(18)
        }
        Terracotta => {
            let (_, edge) = cells(p * 1.32);
            let clay = base * (light - 0.48 * line(edge, 0.045) + 0.18 * line(edge - 0.09, 0.035));
            let band = y + 0.36 - 0.22 * x * x;
            clay.lerp(Vec3::new(1., 0.82, 0.49) * light, line(band.abs() - 0.103, 0.036))
        }
        Metal => {
            let t = y - 0.18 * x + 0.09 * z;
            let reflection = 0.61 + 0.32 * t + 0.58 * line(t - 0.38, 0.18) - 0.43 * line(t - 0.04, 0.13)
                + 0.48 * line(t + 0.51, 0.17);
            base * (reflection + 0.065 * (143. * t).sin()) + 0.53 * shine.powi(24) + 0.36 * (1. - z)
        }
    }
}
