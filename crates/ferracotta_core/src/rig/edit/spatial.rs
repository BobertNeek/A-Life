//! Spatial queries shared by skin transfer and edge reduction.
use super::fuse::bounds;
use super::*;

type Face = [u32; 3];

pub(super) struct Tree<'a> {
    lo: V,
    hi: V,
    pub(super) faces: &'a [Face],
    pub(super) children: Option<Box<[Tree<'a>; 2]>>,
}

impl<'a> Tree<'a> {
    pub(super) fn new(p: &[V], faces: &'a mut [Face]) -> Self {
        let (lo, hi) = bounds(faces.iter().flatten().map(|&i| p[i as usize]));
        if faces.len() <= 8 {
            return Self { lo, hi, faces, children: None };
        }
        let span = sub(hi, lo);
        let axis = (0..3).max_by(|&i, &j| span[i].total_cmp(&span[j])).unwrap();
        let center = |f: &Face| f.iter().map(|&i| p[i as usize][axis]).sum::<f32>();
        let mid = faces.len() / 2;
        faces.select_nth_unstable_by(mid, |a, b| center(a).total_cmp(&center(b)).then(a.cmp(b)));
        let (a, b) = faces.split_at_mut(mid);
        Self { lo, hi, faces: &[], children: Some(Box::new([Self::new(p, a), Self::new(p, b)])) }
    }

    pub(super) fn distance(&self, p: V) -> f32 {
        len_sq(std::array::from_fn(|i| p[i] - p[i].clamp(self.lo[i], self.hi[i])))
    }

    // An endpoint can move only once per round. Cover its possible destinations
    // up front so later queries still see faces moved by earlier collapses.
    pub(super) fn cover(&mut self, ranges: &[(V, V)]) {
        if let Some(children) = &mut self.children {
            for node in children.iter_mut() {
                node.cover(ranges);
                self.lo = min3(self.lo, node.lo);
                self.hi = max3(self.hi, node.hi);
            }
        } else {
            for &i in self.faces.iter().flatten() {
                let (lo, hi) = ranges[i as usize];
                self.lo = min3(self.lo, lo);
                self.hi = max3(self.hi, hi);
            }
        }
    }

    pub(super) fn any(&self, lo: V, hi: V, visit: &impl Fn(Face) -> bool) -> bool {
        if separated((lo, hi), (self.lo, self.hi)) {
            return false;
        }
        if let Some(children) = &self.children {
            return children.iter().any(|node| node.any(lo, hi, visit));
        }
        self.faces.iter().copied().any(visit)
    }
}

fn separated((lo, hi): (V, V), (other_lo, other_hi): (V, V)) -> bool {
    (0..3).any(|i| lo[i] > other_hi[i] || other_lo[i] > hi[i])
}

// Separating axes for two triangles. Include in-plane edge normals to
// distinguish disjoint triangles when both lie in the same flat panel.
pub(super) fn intersects(a: [V; 3], b: [V; 3], limits: (V, V)) -> bool {
    if separated(limits, bounds(b.into_iter())) {
        return false;
    }
    let origin = a[0];
    let a = a.map(|p| sub(p, origin));
    let b = b.map(|p| sub(p, origin));
    let apart = |axis| {
        let [x, y, z] = a.map(|p| dot(axis, p));
        let [u, v, w] = b.map(|p| dot(axis, p));
        x.max(y).max(z) < u.min(v).min(w) || u.max(v).max(w) < x.min(y).min(z)
    };
    let edges = |[x, y, z]: [V; 3]| [sub(y, x), sub(z, y), sub(x, z)];
    let (e, f) = (edges(a), edges(b));
    let n = cross(e[0], e[1]);
    let m = cross(f[0], f[1]);
    !apart(n)
        && !apart(m)
        && !e.iter().any(|&p| f.iter().any(|&q| apart(cross(p, q))))
        && !e.iter().any(|&p| apart(cross(n, p)))
        && !f.iter().any(|&p| apart(cross(m, p)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nearby_sheets_only_block_actual_contact() {
        let a = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        let hits = |b| intersects(a, b, bounds(a.into_iter()));
        assert!(hits([[0.2, 0.2, -0.1], [0.2, 0.2, 0.1], [2., 0.2, 0.]]));
        assert!(hits([[0.2, 0.2, 0.], [0.2, 1., 0.], [1., 0.2, 0.]]));
        assert!(!hits([[0.6, 0.6, 0.], [0.6, 1., 0.], [1., 0.6, 0.]]));
        assert!(!hits([[0.6, 0.6, -1.], [0.6, 1., 1.], [1., 0.6, 0.]]));
    }
}
