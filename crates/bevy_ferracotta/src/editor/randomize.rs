//! Dice rolls are siblings of one design. Never breed a variation with itself.
use super::*;
use ferracotta_core::PartRole;

pub(super) struct Variation {
    original: Arc<CreatureBlueprint>,
    // Hosts may also edit the active blueprint outside Studio's undo stack.
    result: [u8; 32],
}

pub(super) fn roll(history: &mut StudioHistory, current: &mut CreatureBlueprint, seed: u64) {
    let original = match &history.variation {
        Some(v) if v.result == current.digest() => v.original.clone(),
        _ => Arc::new(current.clone()),
    };
    let mut rng = math::SplitMix64::new(seed);
    let mut next = reshape(&original, &mut rng);
    recolor(&mut next.coat, current.coat.primary_rgb, &mut rng);
    let picked = palette::colors(&next.coat);
    next.coat = current.coat;
    palette::set_colors(&mut next.coat, picked, current.design.style.locks);
    history.push(std::mem::replace(current, next));
    history.variation = Some(Variation { original, result: current.digest() });
}

fn recolor(coat: &mut CoatAppearance, previous: [u8; 3], rng: &mut math::SplitMix64) {
    // Borrow coordinated pigments, retaining the author's material, markings and part overrides.
    let start = rng.next_u64() as usize % COAT_THEMES.len();
    let weight = 0.72 + 0.26 * rng.next_f32();
    let tint =
        |a: [u8; 3], b: [u8; 3]| std::array::from_fn(|i| math::lerp(a[i] as f32, b[i] as f32, weight).round() as u8);
    for i in 0..COAT_THEMES.len() {
        let palette = COAT_THEMES[(start + i) % COAT_THEMES.len()].coat;
        let primary = tint(coat.primary_rgb, palette.primary_rgb);
        if math::distance(primary.map(f32::from), previous.map(f32::from)) < 55.0 {
            continue;
        }
        coat.primary_rgb = primary;
        coat.secondary_rgb = tint(coat.secondary_rgb, palette.secondary_rgb);
        coat.accent_rgb = tint(coat.accent_rgb, palette.accent_rgb);
        coat.iris_rgb = tint(coat.iris_rgb, palette.iris_rgb);
        break;
    }
}

fn reshape(base: &CreatureBlueprint, rng: &mut math::SplitMix64) -> CreatureBlueprint {
    // Fitted meshes, welded selections and body-space brush strokes depend on exact geometry.
    if !matches!(base.core, BodyCore::SdfSpine { .. })
        || base.design.source.is_some()
        || !base.design.regions.is_empty()
        || base.design.stamp_count() > 0
        || base.attachments.iter().any(|a| a.design.source.is_some())
    {
        return base.clone();
    }
    let reference = landmarks(base);
    let build = rng.next_signed();
    let taper = rng.next_signed();
    let reach = rng.next_signed();
    let ears = rng.next_signed();
    let tail = rng.next_signed();
    for strength in [1.0, 0.5, 0.25] {
        let mut next = base.clone();
        let BodyCore::SdfSpine { nodes, .. } = &mut next.core else { unreachable!() };
        // One smooth profile from base to tip. Keep every segment, stretch ratio and roll.
        let intervals = (nodes.len() - 1) as f32;
        let origin = nodes[0].position;
        for (i, node) in nodes.iter_mut().enumerate() {
            let u = i as f32 / intervals;
            node.radius *= 1.0 + strength * (0.09 * build + 0.06 * taper * (2.0 * u - 1.0));
            node.position = math::lerp3(origin, node.position, 1.0 - strength * 0.085 * build);
        }
        for part in &mut next.attachments {
            // A shared isotropic factor keeps paired limbs and their joint chains in proportion.
            let change = match part.role {
                PartRole::LocomotionLimb | PartRole::ManipulatorLimb => 0.09 * reach - 0.05 * build,
                PartRole::HearingOrgan | PartRole::WingOrFin => 0.19 * ears,
                PartRole::Tail => 0.18 * tail,
                _ => continue,
            };
            part.scale = math::scale(part.scale, 1.0 + strength * change);
        }
        if next.validate().is_ok() && fits(&reference, &landmarks(&next)) {
            return next;
        }
    }
    base.clone()
}

struct Landmark {
    position: [f32; 3],
    normal: [f32; 3],
    clearance: f32,
}

// A valid anchor can still jump to another surface when two spine volumes blend.
// Check the actual sockets and solved tips, including both sides of mirrored parts.
fn landmarks(bp: &CreatureBlueprint) -> Vec<Landmark> {
    let pose = solve_creature_pose(bp, AnimationActivity::Idle, 0., 0., 0.);
    let sdf = SpineSdf::from_blueprint(bp);
    let body = SpineSdf::from_blueprint_spine_only(bp);
    let mut points = Vec::new();
    for part in &bp.attachments {
        for p in resolve_attachment_points(bp, &sdf, &pose, part) {
            points.push(Landmark { position: p.position, normal: p.normal, clearance: body.eval(p.position) });
        }
    }
    for limb in &pose.limbs {
        if let Some(&position) = limb.joints.last() {
            points.push(Landmark { position, normal: [0., 1., 0.], clearance: body.eval(position) });
        }
    }
    points
}

fn fits(before: &[Landmark], after: &[Landmark]) -> bool {
    before.len() == after.len()
        && before.iter().zip(after).enumerate().all(|(i, (a, b))| {
            math::dot(a.normal, b.normal) >= 0.94
                && b.clearance >= a.clearance.min(0.) - 0.015
                && math::distance(a.position, b.position) <= 0.16
                && (0..i).all(|j| {
                    let old = math::sub(a.position, before[j].position);
                    let new = math::sub(b.position, after[j].position);
                    // Preserve separation along the original axis, so pairs cannot swap sides.
                    math::dot(old, new) >= 0.8 * math::dot(old, old)
                })
        })
}

