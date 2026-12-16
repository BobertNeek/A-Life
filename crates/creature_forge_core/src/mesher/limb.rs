//! A continuous sweep along the chain. Rings share vertices at the joints.
//! Influences follow the chain index, so an elbow beside the ribcage cannot
//! accidentally pick up weights from the torso (or from another limb).
use super::*;
use crate::math::dot;

const SIDES: usize = 14;
const STEPS: usize = 8;

fn profile(id: &str, tip: EndEffectorKind, i: usize, u: f32, t: f32) -> (f32, f32) {
    let arch = (t * PI).sin().max(0.);
    let belly = arch * (1.36 - 0.72 * t);
    let gain = match id {
        "leg-pillar" | "arm-tentacle" | "leg-insect" | "tail-whip" => 0.035,
        "leg-digitigrade" | "leg-hoof" | "leg-hopper" if i == 0 => 0.34,
        "leg-digitigrade" | "leg-hoof" if i >= 2 => -0.10,
        "tail-plume" => return (1. + 1.84 * (PI * u).sin().max(0.) * u, 1. + 2.42 * (PI * u).sin().max(0.) * u),
        _ if tip == EndEffectorKind::Tip => 0.025,
        _ if i == 0 => 0.19,
        _ => 0.16,
    };
    (1. + gain * belly, 1. + gain * belly * 1.28)
}

pub(super) fn shaft(
    id: &str,
    joints: &[[f32; 3]],
    chain: &LimbChain,
    size: f32,
    primary: [f32; 3],
    secondary: [f32; 3],
    accent: [f32; 3],
) -> BakedMesh {
    let count = chain.segments.len().min(joints.len().saturating_sub(1));
    if count == 0 {
        return BakedMesh::empty();
    }
    let mut out = BakedMesh::empty();
    let dirs: Vec<_> = joints.windows(2).map(|ab| normalize_or(sub(ab[1], ab[0]), [0., -1., 0.])).collect();
    let tangent = |j: usize| {
        let a = dirs[j.saturating_sub(1)];
        normalize_or(add(a, dirs[j.min(count - 1)]), a)
    };
    let mut right = basis_from_forward(dirs[0]).0;
    let rows = count * STEPS + 1;
    for row in 0..rows {
        let i = (row / STEPS).min(count - 1);
        let t = (row - i * STEPS) as f32 / STEPS as f32;
        let u = row as f32 / (rows - 1) as f32;
        let f = normalize_or(lerp3(tangent(i), tangent(i + 1), t), dirs[i]);
        right = normalize_or(sub(right, scale(f, dot(right, f))), basis_from_forward(f).0);
        let up = normalize_or(cross(f, right), [0., 0., 1.]);
        let seg = &chain.segments[i];
        let a = if i == 0 { seg.start_radius } else { (seg.start_radius + chain.segments[i - 1].end_radius) * 0.5 };
        let b =
            if i + 1 == count { seg.end_radius } else { (seg.end_radius + chain.segments[i + 1].start_radius) * 0.5 };
        let radius = lerp(a, b, t) * size;
        let (rx, ry) = profile(id, chain.end_effector, i, u, t);
        // Ease the axial line into the neighbouring segment without rounding
        // the entire shaft like a hose. A single row marks each joint.
        let bow = add(scale(sub(tangent(i), dirs[i]), 1. - t), scale(sub(dirs[i], tangent(i + 1)), t));
        let center = add(lerp3(joints[i], joints[i + 1], t), scale(bow, t * (1. - t) * seg.length * size * 0.58));
        let (j, w) = if i > 0 && t < 0.5 { (i - 1, 0.5 + t) } else { (i, (t - 0.5).max(0.)) };
        let w = w * w * (3. - 2. * w);
        let fade = ((u - 0.28) / 0.72).clamp(0., 1.);
        let tint = if id == "tail-plume" { 0.35 * u } else { 0.71 * fade * fade * (3. - 2. * fade) };
        let mut color = lerp3(primary, secondary, tint);
        if id == "tail-plume" {
            color = lerp3(color, accent, ((u - 0.645) / 0.15).clamp(0., 1.));
        }
        let v = if i + 1 == count && matches!(chain.end_effector, EndEffectorKind::Hand | EndEffectorKind::Paw) {
            -0.9 * t * t
        } else {
            u
        };
        for s in 0..SIDES {
            let angle = TAU * s as f32 / SIDES as f32;
            let (sin, cos) = angle.sin_cos();
            let n = add(scale(right, cos), scale(up, sin));
            out.positions.push(add(center, add(scale(right, radius * rx * cos), scale(up, radius * ry * sin))));
            out.normals.push(n);
            out.uvs.push([s as f32 / SIDES as f32, v]);
            out.colors.push([color[0], color[1], color[2], 1.]);
            out.joint_indices.push([j as u16, (j + 1) as u16, 0, 0]);
            out.joint_weights.push([1. - w, w, 0., 0.]);
        }
    }
    for row in 0..rows {
        for s in 0..SIDES {
            let at = |r, s| r * SIDES + s % SIDES;
            let a = at(row, s);
            let b = at(row, s + 1);
            let around = sub(out.positions[b], out.positions[at(row, s + SIDES - 1)]);
            let along = sub(out.positions[at((row + 1).min(rows - 1), s)], out.positions[at(row.saturating_sub(1), s)]);
            let normal = normalize_or(cross(around, along), out.normals[a]);
            if dot(normal, out.normals[a]) > 0. {
                out.normals[a] = normal;
            }
            if row + 1 < rows {
                let (a, b, c, d) = (a as u32, b as u32, (a + SIDES) as u32, (b + SIDES) as u32);
                out.indices.extend([a, b, c, c, b, d]);
            }
        }
    }
    // Seal the ends for short limbs even when a tip is smaller than the wrist.
    for (row, dir, bone) in [(0, scale(dirs[0], -1.), 0), ((rows - 1), dirs[count - 1], count)] {
        let center = out.positions.len() as u32;
        out.positions.push(joints[bone]);
        out.normals.push(dir);
        out.uvs.push(out.uvs[row * SIDES]);
        out.colors.push(out.colors[row * SIDES]);
        out.joint_indices.push([bone as u16, 0, 0, 0]);
        out.joint_weights.push([1., 0., 0., 0.]);
        for s in 0..SIDES {
            let a = (row * SIDES + s) as u32;
            let b = (row * SIDES + (s + 1) % SIDES) as u32;
            out.indices.extend(if row == 0 { [center, b, a] } else { [center, a, b] });
        }
    }
    out.recompute_bounds();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::PartCatalog;

    #[test]
    fn all_chains_bind_their_own_joints_and_tips() {
        let catalog = PartCatalog::starter_library();
        for part in catalog.iter() {
            let Some(chain) = &part.default_limb_chain else { continue };
            let n = chain.segments.len();
            let joints: Vec<_> = (0..=n).map(|i| [0.12, (n - i) as f32 * 0.2, i as f32 * 0.035]).collect();
            let m = bake_profiled_limb(&part.id, &joints, chain, 1., &CoatAppearance::default());
            assert_eq!(m.positions.len(), m.joint_weights.len());
            for (&indices, weights) in m.joint_indices.iter().zip(&m.joint_weights) {
                assert!(indices.iter().all(|i| usize::from(*i) <= n));
                assert!((weights.iter().sum::<f32>() - 1.).abs() < 1e-6);
            }
            assert!(m.joint_weights.iter().any(|w| w[1] > 0.01));
            assert_eq!(m.joint_indices.last().unwrap()[0] as usize, n);
        }
    }
}
