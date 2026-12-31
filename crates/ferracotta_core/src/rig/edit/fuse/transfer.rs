//! Reproject the old skin and finish onto the fused surface. The nearest
//! triangle, not the nearest corner, also handles the six broad sides of a box.
use super::*;
use crate::rig::edit::spatial::Tree;
type Face = [u32; 3];

struct Hit {
    distance: f32,
    face: Face,
    bary: V,
}

impl Tree<'_> {
    fn nearest(&self, p: V, vertices: &[V]) -> Hit {
        let mut hit = Hit { distance: f32::INFINITY, face: [0; 3], bary: [0.; 3] };
        self.closest(p, vertices, &mut hit);
        hit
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

/// The shortest principal axis of a thin piece, independent of the view or bone axes.
/// Inverse iteration uses the adjugate, so it also works on a perfectly flat patch.
fn thickness_axis(points: &[V], center: V, span: f32) -> V {
    let mut m = [[0.; 3]; 3];
    for &p in points {
        let d = scale(sub(p, center), 1. / span);
        for (row, v) in m.iter_mut().zip(d) {
            *row = add(*row, scale(d, v));
        }
    }
    let inverse = [cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])];
    let mut axis = *inverse.iter().max_by(|&&a, &&b| len_sq(a).total_cmp(&len_sq(b))).unwrap();
    for _ in 0..4 {
        axis = normalize_or(inverse.map(|row| dot(row, axis)), [0.; 3]);
    }
    axis
}

/// Drape the middle of a separate detail onto one support. Both faces follow
/// the same surface, so the piece keeps its thickness and bends with the host.
pub(in crate::rig::edit) fn fit(s: &mut SourceMesh, r: &mut Rig, selection: &[bool]) -> Result<(), String> {
    let ids: Vec<_> = selection.iter().enumerate().filter_map(|(i, &keep)| keep.then_some(i)).collect();
    let points: Vec<_> = ids.iter().map(|&i| s.vertices[i]).collect();
    let (lo, hi) = bounds(points.iter().copied());
    let span = len(sub(hi, lo));
    let center = scale(points.iter().copied().fold([0.; 3], add), 1. / points.len() as f32);
    if span < 1e-6 || !span.is_finite() || !all_finite(center) {
        return Err("Use a flat piece with a visible width".into());
    }
    let axis = thickness_axis(&points, center, span);
    let height = |p| dot(sub(p, center), axis);
    let (low, high) = points
        .iter()
        .map(|&p| height(p))
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), z| (lo.min(z), hi.max(z)));
    if len_sq(axis) < 0.5 || high - low > span * 0.4 {
        return Err("Flatten the piece along one axis before fitting it".into());
    }
    let mut faces: Vec<_> = s.triangles.iter().copied().filter(|f| !selection[f[0] as usize]).collect();
    if faces.is_empty() {
        return Err("Fit needs a separate piece over another surface".into());
    }
    let near = Tree::new(&s.vertices, &mut faces).nearest(center, &s.vertices);
    if near.distance > span * span {
        return Err("Move this piece closer to the surface first".into());
    }
    // Stay on this shell even when another scale or claw is closer at one edge.
    let support = mesh::shell(s, near.face[0] as usize)?;
    faces.retain(|f| support[f[0] as usize]);
    let tree = Tree::new(&s.vertices, &mut faces);
    let skin = Arc::make_mut(&mut r.skin);
    for (i, p) in ids.into_iter().zip(points) {
        let h = height(p) - 0.5 * (low + high);
        let hit = tree.nearest(sub(p, scale(axis, h)), &s.vertices);
        let corners = || hit.face.into_iter().zip(hit.bary);
        let base = corners().fold([0.; 3], |v, (j, w)| add(v, scale(s.vertices[j as usize], w)));
        s.vertices[i] = add(base, scale(axis, h));
        skin[i] = Weights::combine(corners().flat_map(|(k, t)| skin[k as usize].iter().map(move |(j, w)| (j, w * t))));
    }
    Ok(())
}

pub(super) fn paint(s: &mut SourceMesh, r: &mut Rig, points: &[V], adjacent: &[Vec<usize>], smooth: f32) {
    let mut faces = s.triangles.clone();
    let tree = Tree::new(&s.vertices, &mut faces);
    let mut colors = Vec::with_capacity(points.len());
    let mut skin = Vec::with_capacity(points.len());
    let mut surfaces = vec![];
    let mut emission = vec![];
    for &p in points {
        let hit = tree.nearest(p, &s.vertices);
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
