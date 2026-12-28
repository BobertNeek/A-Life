//! A saved walk can be much shorter than the default Kilnkin stride.
//! Measure the travel on assignment or growth, never on a render tick.
use bevy_ferracotta::ferracotta_core::{math, AnimationActivity, CreatureBlueprint, SpineSdf};

const SAMPLES: usize = 20;
type Point = [f32; 3];

fn median(values: &mut [f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable_by(f32::total_cmp);
    Some(0.5 * (values[(values.len() - 1) / 2] + values[values.len() / 2]))
}

// A foot planted in the world moves backward relative to the body. Require
// the *same* patch to be down at both ends of a sample. A foot in the air
// and a change in which foot is carrying the weight tell us nothing.
fn measure(frames: &[Vec<Point>], clearance: f32) -> Option<f32> {
    let mut strides = Vec::with_capacity(frames.len());
    let low = |frame: &[Point]| frame.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    for (a, b) in frames.iter().zip(frames.iter().cycle().skip(1)) {
        let (y, next) = (low(a), low(b));
        let mut candidates = Vec::new();
        for (p, q) in a.iter().zip(b) {
            if p[1] <= y + clearance && q[1] <= next + clearance {
                candidates.push((q[2] - p[2]) * frames.len() as f32);
            }
        }
        if let Some(z) = median(&mut candidates) {
            strides.push(z);
        }
    }
    let length = median(&mut strides)?;
    // Respect swivels, hops, reversed cycles and unusual motion. If support
    // is ambiguous the default clock still gives a smooth, complete cycle.
    let agree = strides.iter().filter(|&&z| (z - length).abs() < 0.2 * length).count();
    (length > clearance * 4. && agree * 5 >= frames.len() * 3).then_some(length)
}

pub(super) fn authored_stride(bp: &CreatureBlueprint) -> Option<f32> {
    let rig = bp.design.rig.as_deref()?;
    let walk = rig.animations.iter().find(|clip| clip.walk)?;
    let model = bp.design.source.as_deref()?;
    let sdf = SpineSdf::from_blueprint(bp);
    let nodes = sdf.nodes();
    // One low point per joint bounds the sampling cost, even on a dense
    // imported skin. Ignore loose points with no face.
    let mut supports = vec![None::<(Point, usize)>; rig.bones.len()];
    let mut high = f32::NEG_INFINITY;
    let mut low = f32::INFINITY;
    for (i, used) in model.surface_vertices().into_iter().enumerate() {
        if used {
            let j = rig.skin[i].dominant()?.0 as usize;
            let p = model.fitted_position(model.vertices[i], nodes);
            high = high.max(p[1]);
            low = low.min(p[1]);
            if supports[j].is_none_or(|(q, _)| p[1] < q[1]) {
                supports[j] = Some((p, i));
            }
        }
    }
    let rest = rig.rest(model, nodes);
    let fit = rig.walk_fit(model, nodes);
    let mut frames = Vec::with_capacity(SAMPLES);
    for i in 0..SAMPLES {
        let t = walk.duration() * i as f32 / SAMPLES as f32;
        let pose = rig.fitted_palette(&rest, AnimationActivity::Moving, t, 0., 0., fit);
        frames.push(
            supports
                .iter()
                .flatten()
                .map(|&(p, i)| {
                    rig.skin[i]
                        .iter()
                        .fold([0.; 3], |sum, (j, w)| math::add(sum, math::scale(pose[j as usize].point(p), w)))
                })
                .collect(),
        );
    }
    measure(&frames, (high - low) * 0.008)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alternating_feet_recover_travel_but_a_swing_or_reversed_loop_does_not() {
        let step = |i: usize, side: usize| {
            let phase = (i + side * 5) % 10;
            [side as f32, if phase <= 5 { 0. } else { 0.07 }, (phase.min(10 - phase) as f32) * 0.04]
        };
        let mut frames: Vec<_> = (0..10).map(|i| vec![step(i, 0), step(i, 1)]).collect();
        assert!((measure(&frames, 0.005).unwrap() - 0.4).abs() < 1e-6);
        frames.reverse();
        assert!(measure(&frames, 0.005).is_none());
        assert!(measure(&vec![vec![[0.; 3]]; 10], 0.005).is_none());
        assert!(authored_stride(&CreatureBlueprint::preset_quadruped()).is_none());
    }
}
