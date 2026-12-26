//! Reproject the old skin and finish onto the fused surface. The nearest
//! triangle, not the nearest corner, also handles the six broad sides of a box.
use super::*;
type Face = [u32; 3];

struct Tree<'a> {
    lo: V,
    hi: V,
    faces: &'a [Face],
    children: Option<Box<[Tree<'a>; 2]>>,
}
struct Hit {
    distance: f32,
    face: Face,
    bary: V,
}

impl<'a> Tree<'a> {
    fn new(p: &[V], faces: &'a mut [Face]) -> Self {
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
    fn distance(&self, p: V) -> f32 {
        len_sq(std::array::from_fn(|i| p[i] - p[i].clamp(self.lo[i], self.hi[i])))
    }
    fn closest(&self, p: V, vertices: &[V], hit: &mut Hit) {
        if let Some(children) = &self.children {
            let [a, b] = children.each_ref().map(|node| node.distance(p));
            let first = usize::from(b < a);
            for i in [first, 1 - first] {
                if [a, b][i] <= hit.distance {
                    children[i].closest(p, vertices, hit);
                }
            }
            return;
        }
        for &face in self.faces {
            let tri = face.map(|v| vertices[v as usize]);
            let [a, b, c] = tri;
            let (u, v, d) = (sub(b, a), sub(c, a), sub(p, a));
            let normal = cross(u, v);
            let det = len_sq(normal);
            let mut consider = |q: V, bary: V| {
                let distance = len_sq(sub(p, q));
                if distance < hit.distance || (distance == hit.distance && face < hit.face) {
                    *hit = Hit { distance, face, bary };
                }
            };
            if det > 1e-20 {
                let x = dot(cross(d, v), normal) / det;
                let y = dot(cross(u, d), normal) / det;
                if x >= 0. && y >= 0. && x + y <= 1. {
                    consider(add(a, add(scale(u, x), scale(v, y))), [1. - (x + y), x, y]);
                    continue;
                }
            }
            for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                let edge = sub(tri[j], tri[i]);
                let t = (dot(sub(p, tri[i]), edge) / len_sq(edge).max(1e-20)).clamp(0., 1.);
                let mut bary = [0.; 3];
                bary[i] = 1. - t;
                bary[j] = t;
                consider(lerp3(tri[i], tri[j], t), bary);
            }
        }
    }
}

pub(super) fn paint(s: &mut SourceMesh, r: &mut Rig, points: &[V], adjacent: &[Vec<usize>], smooth: f32) {
    let mut faces = s.triangles.clone();
    let tree = Tree::new(&s.vertices, &mut faces);
    let mut colors = Vec::with_capacity(points.len());
    let mut skin = Vec::with_capacity(points.len());
    let mut surfaces = vec![];
    let mut emission = vec![];
    for &p in points {
        let mut hit = Hit { distance: f32::INFINITY, face: [0; 3], bary: [0.; 3] };
        tree.closest(p, &s.vertices, &mut hit);
        let ids = hit.face.map(|i| i as usize);
        let corners = || ids.into_iter().zip(hit.bary);
        colors.push(std::array::from_fn(|k| {
            corners().map(|(i, t)| s.colors[i][k] as f32 * t).sum::<f32>().round() as u8
        }));
        skin.push(Weights::combine(corners().flat_map(|(i, t)| r.skin[i].iter().map(move |(j, w)| (j, w * t)))));
        if !r.surfaces.is_empty() {
            let (i, _) = corners().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
            surfaces.push(r.surfaces[i]);
        }
        if !r.emission.is_empty() {
            emission.push(corners().map(|(i, t)| r.emission[i] * t).sum());
        }
    }
    // Blur weights across new seams on the surface graph, never through
    // empty space between neighbouring fingers.
    let mut spare = skin.clone();
    for _ in 0..(smooth * 8.).round() as usize {
        for (i, ring) in adjacent.iter().enumerate() {
            let from_ring = ring.iter().flat_map(|&k| skin[k].iter().map(|(j, w)| (j, w / ring.len() as f32)));
            spare[i] = Weights::combine(skin[i].iter().chain(from_ring));
        }
        std::mem::swap(&mut skin, &mut spare);
    }
    s.colors = colors;
    r.skin = Arc::new(skin);
    r.surfaces = Arc::new(surfaces);
    r.emission = Arc::new(emission);
}
