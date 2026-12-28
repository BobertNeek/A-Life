//! Collapse independent edges in rounds. Keep the original surface planes
//! throughout so repeated edits of a curved surface do not cut it flat.
use super::*;

type Face = [u32; 3];

fn compact(
    s: &mut SourceMesh,
    r: &mut Rig,
    protected: &mut Vec<bool>,
    planes: &mut Vec<Planes>,
    pieces: &mut Vec<usize>,
) {
    let mut remap = vec![u32::MAX; s.vertices.len()];
    for &i in s.triangles.iter().flatten() {
        remap[i as usize] = 0;
    }
    let mut n = 0;
    let skin = Arc::make_mut(&mut r.skin);
    let heat = Arc::make_mut(&mut r.emission);
    let surfaces = Arc::make_mut(&mut r.surfaces);
    for (i, id) in remap.iter_mut().enumerate() {
        if *id == u32::MAX {
            continue;
        }
        *id = n as u32;
        s.vertices[n] = s.vertices[i];
        s.colors[n] = s.colors[i];
        skin[n] = skin[i];
        protected[n] = protected[i];
        pieces[n] = pieces[i];
        planes[n] = planes[i];
        if !heat.is_empty() {
            heat[n] = heat[i];
        }
        if !surfaces.is_empty() {
            surfaces[n] = surfaces[i];
        }
        n += 1;
    }
    s.vertices.truncate(n);
    s.colors.truncate(n);
    skin.truncate(n);
    protected.truncate(n);
    pieces.truncate(n);
    planes.truncate(n);
    heat.truncate(n);
    surfaces.truncate(n);
    for id in s.triangles.iter_mut().flatten() {
        *id = remap[*id as usize];
    }
}
fn normal([a, b, c]: [V; 3]) -> V {
    cross(sub(b, a), sub(c, a))
}
fn unique([a, b, c]: Face) -> bool {
    a != b && b != c && a != c
}

// A small error on a flat surface can still shorten a claw until it no
// longer meets its mate. Keep each joint's six extreme vertices at rest
// and in full Flex. Evaluate the actual weighted positions in both poses.
fn extremities(s: &SourceMesh, r: &Rig) -> Vec<bool> {
    let rest: Vec<_> = r.bones.iter().map(|b| b.position).collect();
    let flex = r.palette(&rest, AnimationActivity::Idle, 0., 1.);
    let mut outer = vec![[(f32::NEG_INFINITY, None); 12]; r.bones.len()];
    for (i, (&p, skin)) in s.vertices.iter().zip(r.skin.iter()).enumerate() {
        let Some((joint, _)) = skin.dominant() else { continue };
        let q = skin.iter().fold([0.; 3], |sum, (j, w)| add(sum, scale(flex[j as usize].point(p), w)));
        let axes = p.into_iter().chain(q).flat_map(|x| [x, -x]);
        for (best, value) in outer[joint as usize].iter_mut().zip(axes) {
            if value > best.0 {
                *best = (value, Some(i));
            }
        }
    }
    let mut mask = vec![false; s.vertices.len()];
    for i in outer.into_iter().flatten().filter_map(|(_, i)| i) {
        mask[i] = true;
    }
    mask
}

pub(super) fn reduce(s: &mut SourceMesh, r: &mut Rig, fraction: f32) -> Result<(), String> {
    if !(0.05..=0.95).contains(&fraction) {
        return Err("Keep 5–95% of the triangles".into());
    }
    let start = s.triangles.len();
    let target = ((start as f32 * fraction).ceil() as usize).max(4);
    let mut planes = Planes::accumulate(s);
    let mut protected = extremities(s, r);
    let mut pieces = protect_pieces(s, &mut protected);
    for _ in 0..48 {
        if s.triangles.len() <= target + 1 {
            break;
        }
        let n = s.vertices.len();
        let mut faces = vec![Vec::new(); n];
        let mut edges = Vec::with_capacity(s.triangles.len() * 3);
        let mut neighbors = vec![Vec::new(); n];
        let mut normals = Vec::with_capacity(s.triangles.len());
        for (i, &face) in s.triangles.iter().enumerate() {
            let [a, b, c] = face.map(|v| v as usize);
            normals.push(normal(face.map(|v| s.vertices[v as usize])));
            for (u, v) in [(a, b), (b, c), (c, a)] {
                faces[u].push(i);
                edges.push((u.min(v), u.max(v)));
            }
        }
        // Leave open boundaries and non-manifold neighbourhoods alone.
        edges.sort_unstable();
        let mut used = vec![false; n];
        for group in edges.chunk_by(|a, b| a == b) {
            let (a, b) = group[0];
            neighbors[a].push(b);
            neighbors[b].push(a);
            if group.len() != 2 {
                used[a] = true;
                used[b] = true;
            }
        }
        edges.dedup();
        // A protected vertex can absorb a neighbour, but cannot move or
        // change its influence. Reuse the existing skin and pigment there.
        let mut candidates = Vec::with_capacity(edges.len());
        for (a, b) in edges {
            if used[a]
                || used[b]
                || (protected[a] && protected[b])
                || r.surfaces.get(a) != r.surfaces.get(b)
                || r.emission.get(a) != r.emission.get(b)
                || neighbors[a].len() < 4
                || neighbors[b].len() < 4
            {
                continue;
            }
            let delta = sub(s.vertices[a], s.vertices[b]);
            let pigment = s.colors[a].iter().zip(s.colors[b]).map(|(x, y)| x.abs_diff(y)).max().unwrap_or_default();
            if pigment > 58 {
                continue;
            }
            // Twice the mass that would have to move between joints.
            // Include weights present on only one side of this edge.
            let weight = 2. * r.skin[a].iter().map(|(j, w)| (w - r.skin[b].influence(j)).max(0.)).sum::<f32>();
            if weight > 0.78 {
                continue;
            }
            let (a, b) = if protected[b] { (b, a) } else { (a, b) };
            let mid = lerp3(s.vertices[a], s.vertices[b], 0.5);
            let q = planes[a].offset(sub(mid, s.vertices[a])).combine(planes[b].offset(sub(mid, s.vertices[b])));
            let shift = if protected[a] { sub(s.vertices[a], mid) } else { q.choose(len_sq(delta).sqrt()) };
            let p = if protected[a] {
                s.vertices[a]
            } else {
                let lo = min3(s.vertices[a], s.vertices[b]);
                let hi = max3(s.vertices[a], s.vertices[b]);
                min3(hi, max3(lo, add(mid, shift)))
            };
            let shift = sub(p, mid);
            let cost = (q.offset(shift).error + len_sq(delta) * 0.14) * (1. + weight * 3. + pigment as f32 * 0.09);
            candidates.push((cost, a, b, p));
        }
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut ranges: Vec<_> = s.vertices.iter().map(|&p| (p, p)).collect();
        for &(_, a, b, p) in &candidates {
            for i in [a, b] {
                let (lo, hi) = &mut ranges[i];
                *lo = min3(*lo, p);
                *hi = max3(*hi, p);
            }
        }
        let mut source_faces = s.triangles.clone();
        let mut tree = spatial::Tree::new(&s.vertices, &mut source_faces);
        tree.cover(&ranges);
        let mut map: Vec<_> = (0..n as u32).collect();
        let mut removed = 0;
        for (_, a, b, p) in candidates {
            // Re-rank after a fraction of the mesh has changed. Let cheap
            // regions simplify again before consuming an expensive crease.
            if removed >= (s.triangles.len() / 6).max(4) {
                break;
            }
            if s.triangles.len() - removed <= target + 1 {
                break;
            }
            if used[a] || used[b] || neighbors[a].iter().filter(|v| neighbors[b].contains(v)).count() != 2 {
                continue;
            }
            let valid = faces[a].iter().chain(&faces[b]).all(|&i| {
                let tri = s.triangles[i].map(|v| if v as usize == b { a as u32 } else { v });
                if !unique(tri) {
                    return true;
                }
                let xyz = tri.map(|v| if v as usize == a { p } else { s.vertices[v as usize] });
                let m = normal(xyz);
                let [x, y, z] = xyz;
                // Reject slivers with altitude below 5% of the longest edge.
                let longest = len_sq(sub(x, y)).max(len_sq(sub(y, z))).max(len_sq(sub(x, z)));
                if len_sq(m) < 0.0025 * longest * longest {
                    return false;
                }
                let q = normals[i];
                if dot(q, m) <= 0.35 * (len_sq(q) * len_sq(m)).sqrt() {
                    return false;
                }
                // A closed foot or ear can still fold through the opposite side.
                // Keep independently layered pieces free to overlap as authored.
                let (lo, hi) = fuse::bounds(xyz.into_iter());
                !tree.any(lo, hi, &|f| {
                    if pieces[f[0] as usize] != pieces[a] {
                        return false;
                    }
                    let other = f.map(|j| if j as usize == b { a as u32 } else { map[j as usize] });
                    if !unique(other) || other.iter().any(|k| tri.contains(k)) {
                        return false;
                    }
                    spatial::intersects(xyz, other.map(|j| s.vertices[j as usize]), (lo, hi))
                })
            });
            if !valid {
                continue;
            }
            for &k in neighbors[a].iter().chain(&neighbors[b]) {
                used[k] = true;
            }
            map[b] = a as u32;
            planes[a] = planes[a].offset(sub(p, s.vertices[a])).combine(planes[b].offset(sub(p, s.vertices[b])));
            if !protected[a] {
                let d = sub(s.vertices[b], s.vertices[a]);
                let t = (dot(sub(p, s.vertices[a]), d) / len_sq(d).max(1e-15)).clamp(0., 1.);
                s.vertices[a] = p;
                s.colors[a] =
                    std::array::from_fn(|k| lerp(s.colors[a][k] as f32, s.colors[b][k] as f32, t).round() as u8);
                let w = r.skin[a].blend(&r.skin[b], t);
                Arc::make_mut(&mut r.skin)[a] = w;
            }
            removed += 2;
        }
        if removed == 0 {
            break;
        }
        s.triangles.retain_mut(|t| {
            *t = t.map(|i| map[i as usize]);
            unique(*t)
        });
        compact(s, r, &mut protected, &mut planes, &mut pieces);
    }
    if s.triangles.len() >= start {
        return Err("No safe collapses remain. Boundaries, creases and joint seams are protected.".into());
    }
    Ok(())
}

// A small pupil can share a joint with an entire head. Preserve a sample
// of each connected piece in the 26 directions around a cube, so none
// collapses to a sliver before the rest of the model has simplified.
fn protect_pieces(s: &SourceMesh, mask: &mut [bool]) -> Vec<usize> {
    let mut links = vec![Vec::new(); s.vertices.len()];
    for &[a, b, c] in &s.triangles {
        for (j, k) in [(a, b), (b, c), (c, a)] {
            links[j as usize].push(k as usize);
            links[k as usize].push(j as usize);
        }
    }
    let mut pieces = vec![usize::MAX; s.vertices.len()];
    let mut stack = Vec::new();
    for seed in 0..s.vertices.len() {
        if pieces[seed] != usize::MAX || links[seed].is_empty() {
            continue;
        }
        stack.push(seed);
        let mut ends = [(f32::NEG_INFINITY, seed); 26];
        while let Some(i) = stack.pop() {
            if pieces[i] != usize::MAX {
                continue;
            }
            pieces[i] = seed;
            let axes = (0..27).filter(|&j| j != 13).map(|id| {
                let axis = [id % 3, id / 3 % 3, id / 9].map(|v| v as f32 - 1.);
                dot(axis, s.vertices[i])
            });
            for (best, v) in ends.iter_mut().zip(axes) {
                if v > best.0 || v == best.0 && i < best.1 {
                    *best = (v, i);
                }
            }
            stack.extend_from_slice(&links[i]);
        }
        for (_, i) in ends {
            mask[i] = true;
        }
    }
    pieces
}

/// Sum of squared distances to the original face planes in coordinates
/// relative to the current vertex. Local coordinates keep small embedded
/// details accurate even when authored a long way from the origin.
#[derive(Clone, Copy, Default)]
struct Planes {
    rows: [V; 3],
    gradient: V,
    error: f32,
}

impl Planes {
    fn accumulate(s: &SourceMesh) -> Vec<Self> {
        let mut data = vec![Self::default(); s.vertices.len()];
        for &face in &s.triangles {
            let v = normal(face.map(|x| s.vertices[x as usize]));
            let n = scale(v, 1. / len_sq(v).sqrt().max(1e-12));
            for i in face {
                let q = &mut data[i as usize];
                for (r, d) in q.rows.iter_mut().zip(n) {
                    *r = add(*r, scale(n, d));
                }
            }
        }
        data
    }
    fn offset(self, d: V) -> Self {
        let slope = self.rows.map(|r| dot(r, d));
        Self {
            rows: self.rows,
            gradient: add(self.gradient, slope),
            error: (self.error + dot(d, add(scale(self.gradient, 2.), slope))).max(0.),
        }
    }
    fn combine(self, other: Self) -> Self {
        Self {
            rows: std::array::from_fn(|i| add(self.rows[i], other.rows[i])),
            gradient: add(self.gradient, other.gradient),
            error: self.error + other.error,
        }
    }
    // Minimise the plane error near the midpoint. The diagonal penalty
    // keeps flat regions solvable. Also bound the displacement to half
    // an edge so opposing planes cannot eject a vertex from a thin fold.
    fn choose(self, length: f32) -> V {
        let mut matrix = self.rows;
        for (i, r) in matrix.iter_mut().enumerate() {
            r[i] += 0.32;
        }
        let [u, v, w] = matrix;
        let det = dot(u, cross(v, w));
        if det.abs() < 1e-8 {
            return [0.; 3];
        }
        let shift = [cross(v, w), cross(w, u), cross(u, v)].map(|r| -dot(r, self.gradient) / det);
        scale(shift, (0.48 * length / len_sq(shift).sqrt().max(1e-12)).min(1.))
    }
}
