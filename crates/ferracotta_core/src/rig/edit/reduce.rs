//! Deterministic, topology-aware edge collapses. Collapse independent
//! neighbourhoods per pass, never unrelated vertices in the same spatial cell.
use super::*;
use std::collections::BTreeMap;
type Face = [u32; 3];

pub(super) fn compact(s: &mut SourceMesh, r: &mut Rig) {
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

pub(super) fn reduce(s: &mut SourceMesh, r: &mut Rig, fraction: f32) -> Result<(), String> {
    if !(0.05..=0.95).contains(&fraction) {
        return Err("Keep 5–95% of the triangles".into());
    }
    let start = s.triangles.len();
    let target = ((start as f32 * fraction).ceil() as usize).max(4);
    for _ in 0..48 {
        if s.triangles.len() <= target + 1 {
            break;
        }
        let n = s.vertices.len();
        let mut faces = vec![Vec::new(); n];
        let mut edges = BTreeMap::<(usize, usize), usize>::new();
        let mut neighbors = vec![Vec::new(); n];
        let mut normals = Vec::with_capacity(s.triangles.len());
        for (i, &face) in s.triangles.iter().enumerate() {
            let [a, b, c] = face.map(|v| v as usize);
            normals.push(normal(face.map(|v| s.vertices[v as usize])));
            for (u, v) in [(a, b), (b, c), (c, a)] {
                faces[u].push(i);
                let count = edges.entry((u.min(v), u.max(v))).or_default();
                if *count == 0 {
                    neighbors[u].push(v);
                    neighbors[v].push(u);
                }
                *count += 1;
            }
        }
        let mut lock = vec![false; n];
        for (&(a, b), &count) in &edges {
            if count != 2 {
                lock[a] = true;
                lock[b] = true;
            }
        }
        let mut candidates = Vec::new();
        for ((a, b), _) in edges {
            if lock[a]
                || lock[b]
                || r.surfaces.get(a) != r.surfaces.get(b)
                || r.emission.get(a) != r.emission.get(b)
                || neighbors[a].len() < 4
                || neighbors[b].len() < 4
            {
                continue;
            }
            let delta = sub(s.vertices[a], s.vertices[b]);
            let pigment = s.colors[a].iter().zip(s.colors[b]).map(|(x, y)| x.abs_diff(y)).max().unwrap_or_default();
            if pigment > 38 {
                continue;
            }
            let weight = r.skin[a].iter().map(|(j, w)| (w - r.skin[b].influence(j)).abs()).sum::<f32>();
            if weight > 0.55 {
                continue;
            }
            let error = faces[a]
                .iter()
                .chain(&faces[b])
                .map(|&i| {
                    let norm = normals[i];
                    dot(delta, norm).powi(2) / len_sq(norm).max(1e-25)
                })
                .sum::<f32>();
            let cost = error * 12. + len_sq(delta) * (1. + weight * 2. + pigment as f32 * 0.06);
            candidates.push((cost, a, b));
        }
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut map: Vec<_> = (0..n as u32).collect();
        let mut removed = 0;
        for (_, a, b) in candidates {
            if s.triangles.len() - removed <= target + 1 {
                break;
            }
            if lock[a] || lock[b] || neighbors[a].iter().filter(|v| neighbors[b].contains(v)).count() != 2 {
                continue;
            }
            let p = lerp3(s.vertices[a], s.vertices[b], 0.5);
            let valid = faces[a].iter().chain(&faces[b]).all(|&i| {
                let tri = s.triangles[i].map(|v| if v as usize == b { a as u32 } else { v });
                if !unique(tri) {
                    return true;
                }
                let m = normal(tri.map(|v| if v as usize == a { p } else { s.vertices[v as usize] }));
                let q = normals[i];
                dot(q, m) > 0.35 * (len_sq(q) * len_sq(m)).sqrt()
            });
            if !valid {
                continue;
            }
            for &k in neighbors[a].iter().chain(&neighbors[b]) {
                lock[k] = true;
            }
            map[b] = a as u32;
            s.vertices[a] = p;
            s.colors[a] = std::array::from_fn(|k| s.colors[a][k].midpoint(s.colors[b][k]));
            let w = r.skin[a].blend(&r.skin[b], 0.5);
            Arc::make_mut(&mut r.skin)[a] = w;
            removed += 2;
        }
        if removed == 0 {
            break;
        }
        s.triangles.retain_mut(|t| {
            *t = t.map(|i| map[i as usize]);
            unique(*t)
        });
        compact(s, r);
    }
    if s.triangles.len() >= start {
        return Err("No safe collapses remain. Boundaries, creases and joint seams are protected.".into());
    }
    Ok(())
}
