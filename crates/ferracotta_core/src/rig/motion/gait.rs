//! A walk is keyed on the original body. An enlarged belly or a baby
//! spine changes the reach of the two pairs of legs by different amounts.
//! Preserve the original paw paths and solve the fitted legs back to them.
use super::*;
use crate::ik::solve_two_bone_ik;

fn relative([x, y, z, w]: Q, rotation: Q) -> Q {
    quat_normalize(quat_mul([-x, -y, -z, w], rotation))
}

impl Rig {
    pub(super) fn fit_walk(&self, rest: &[V], pose: &mut [Transform], fit: WalkFit) {
        if !self.procedural
            || self.feet.len() != 4
            || rest.iter().zip(&self.bones).all(|(&v, b)| distance(v, b.position) < 1e-5)
        {
            return;
        }
        let parent = |i: usize| self.bones[i].parent.map(usize::from);
        let mut legs = Vec::with_capacity(4);
        let mut used = BTreeSet::new();
        let mut stride = f32::INFINITY;
        for &foot in &self.feet {
            let tip = foot as usize;
            let Some(knee) = parent(tip) else { return };
            let Some(hip) = parent(knee) else { return };
            let Some(body) = parent(hip) else { return };
            if [hip, knee, tip].into_iter().any(|j| !used.insert(j)) {
                return;
            }
            let leg = |a, b, c| distance(a, b) + distance(b, c);
            let span = leg(self.bones[hip].position, self.bones[knee].position, self.bones[tip].position);
            let fitted = leg(rest[hip], rest[knee], rest[tip]);
            if span < 0.002 || fitted < 0.002 {
                return;
            }
            stride = stride.min(fitted / span);
            legs.push((body, hip, knee, tip));
        }
        if legs.iter().any(|(body, ..)| used.contains(body)) {
            return;
        }
        // The sole under an ankle can grow faster than the leg. Give all
        // four pads the same stride and lift the body just enough for the
        // shortest leg. Tilting the whole animal at each change of support
        // would otherwise turn a longer stride into an earlier touchdown.
        let offsets: [f32; 4] = std::array::from_fn(|i| {
            let tip = legs[i].3;
            let [original, fitted] = fit.0.map_or([self.bones[tip].position[1], rest[tip][1]], |soles| soles[i]);
            fitted - original * stride
        });
        let plane = offsets.into_iter().fold(f32::NEG_INFINITY, f32::max);
        let Ok(order) = self.order() else { return };
        let original: Vec<_> = self.bones.iter().map(|b| b.position).collect();
        let mut keyed = pose.to_vec();
        for (i, p) in keyed.iter_mut().enumerate() {
            p.translation = parent(i).map_or(original[i], |j| sub(original[i], original[j]));
        }
        let keyed = Self::globalize(&original, &self.bones, &order, keyed);
        let fitted = Self::globalize(rest, &self.bones, &order, pose.to_vec());
        for ((body, hip, knee, tip), offset) in legs.into_iter().zip(offsets) {
            let at = |i: usize| fitted[i].point(rest[i]);
            let (a, b, c) = (at(hip), at(knee), at(tip));
            let authored = keyed[tip].point(original[tip]);
            let mut target = add(rest[tip], scale(sub(authored, original[tip]), stride));
            target[1] += plane - offset;
            let [_, mid, end] = solve_two_bone_ik(a, target, distance(a, b), distance(b, c), sub(b, a));
            let upper = quat_mul(quat_from_rotation_arc(sub(b, a), sub(mid, a)), fitted[hip].rotation);
            let lower = quat_mul(quat_from_rotation_arc(sub(c, b), sub(end, mid)), fitted[knee].rotation);
            pose[hip].rotation = relative(fitted[body].rotation, upper);
            pose[knee].rotation = relative(upper, lower);
            pose[tip].rotation = relative(lower, fitted[tip].rotation);
        }
    }
}
