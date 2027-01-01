//! Early reflections are baked into the short effect bank, never allocated on the audio thread.
use super::*;
use bevy::prelude::Quat;

fn crosses(start: Vec2, end: Vec2, half: Vec2) -> bool {
    let mut near = 0.0f32;
    let mut far = 1.0f32;
    for axis in 0..2 {
        let v = end[axis] - start[axis];
        if v.abs() < 1e-5 {
            if start[axis].abs() > half[axis] {
                return false;
            }
        } else {
            let a = (-half[axis] - start[axis]) / v;
            let b = (half[axis] - start[axis]) / v;
            near = near.max(a.min(b));
            far = far.min(a.max(b));
        }
    }
    near <= far
}

pub(super) fn path(world: &alife_world::HeadlessWorld, from: Vec3, to: Vec3) -> Option<usize> {
    let gap = from.xz().distance(to.xz());
    if gap > 68. {
        return None;
    }
    let mut indoor = false;
    if let Some(v) = world.island_dressing_state().and_then(|d| d.village.as_ref()) {
        for (id, p) in &v.pieces {
            if !matches!(p.kind.as_str(), "studio" | "hearth_pavilion" | "egg_incubator_cradle" | "lineage_shrine")
                || v.forming.contains_key(id)
            {
                continue;
            }
            let local = |point: Vec3| (Quat::from_rotation_y(-p.yaw) * (point - Vec3::new(p.x, 0., p.z))).xz();
            let half = Vec2::from(p.extent());
            let (a, b) = (local(from), local(to));
            if a.abs().cmple(half).all() && b.abs().cmple(half).all() {
                indoor = true;
            } else if p.kind != "hearth_pavilion" && crosses(a, b, half) {
                return Some(0);
            }
        }
    }
    if indoor {
        return Some(1);
    }
    if gap > 3. {
        let mid = (from + to) * 0.5;
        if world.island_water_at(mid.x, mid.z).is_some() {
            return Some(2);
        }
    }
    None
}

pub(super) fn filter(input: &[f32], room: usize) -> Arc<[f32]> {
    let mut result = vec![0.; input.len() + SAMPLE_RATE as usize / 7];
    let mut low = 0.;
    for (i, &sample) in input.iter().enumerate() {
        low += (sample - low) * 0.18;
        match room {
            0 => result[i] = low,
            1 => {
                result[i] += sample * 0.84;
                for (ms, mix) in [(21, 0.21), (37, -0.14), (62, 0.12), (93, 0.07), (127, -0.04)] {
                    result[i + ms * SAMPLE_RATE as usize / 1000] += sample * mix;
                }
            }
            _ => {
                result[i] += sample;
                result[i + SAMPLE_RATE as usize / 13] += 0.19 * low;
            }
        }
    }
    result.into()
}

#[cfg(test)]
#[test]
fn walls_muffle_rooms_reflect_and_clear_paths_pass() {
    assert!(crosses(-Vec2::X * 4., Vec2::X * 3., Vec2::ONE));
    assert!(!crosses(Vec2::new(2., 2.), Vec2::new(2., -2.), Vec2::ONE));
    let impulse = [1., -1., 1., -1.];
    assert!(filter(&impulse, 0).iter().all(|v| v.abs() < 0.2));
    for mode in [1, 2] {
        assert!(filter(&impulse, mode)[100..].iter().any(|x| x.abs() > 0.01));
    }
}
