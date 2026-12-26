//! Grow an open sleeve out of an existing surface. The old vertex fan
//! becomes the base loop, its edges are shared, and only the tip is capped.
use super::*;
use std::collections::BTreeMap;
use std::f32::consts::TAU;

const CAP_LENGTH: f32 = 0.76;
const RIM: f32 = 0.54;

// Extending a rounded tip through its original cap ring leaves a narrow waist
// at every knuckle. Only open up an intact cap made by Grow. A reshaped tip
// or ordinary patch of palm must keep its original boundary.
fn extend_cap(s: &mut SourceMesh, ring: &[u32], a: V, tip: V, axis: V, radius: f32) -> Option<(V, f32)> {
    let previous = distance(a, tip);
    let forward = normalize_or(sub(tip, a), [0.; 3]);
    if ring.len() < 12 || previous < 0.0001 || dot(forward, axis) < 0.45 {
        return None;
    }
    let rim = previous * RIM / CAP_LENGTH;
    let center = add(a, scale(forward, rim));
    for &v in ring {
        let d = sub(s.vertices[v as usize], center);
        if (len(d) - rim).abs() > rim * 0.02 || dot(d, forward).abs() > rim * 0.02 {
            return None;
        }
    }
    let width = lerp(previous, radius.clamp(0.65 * previous, 1.35 * previous), 0.35);
    // Bisect the bend so neither side of the knuckle folds back through
    // the incoming sleeve. Continue from the pivot along the new drag.
    let tangent = normalize_or(add(forward, axis), forward);
    let turn = quat_from_rotation_arc(forward, tangent);
    let next = add(a, scale(tangent, rim));
    for &v in ring {
        let p = &mut s.vertices[v as usize];
        *p = add(next, scale(quat_rotate(turn, sub(*p, center)), width / rim));
    }
    Some((add(a, scale(axis, previous)), width))
}

pub(super) fn join(s: &mut SourceMesh, r: &mut Rig, parent: u16, id: u16, radius: f32) -> Result<(), String> {
    let a = r.bones[parent as usize].position;
    let b = r.bones[id as usize].position;
    let axis = normalize_or(sub(b, a), [0.; 3]);
    if axis == [0.; 3] || radius < 0.001 {
        return Err("Choose a positive thickness and drag out of the surface".into());
    }
    let mut normals = vec![[0.; 3]; s.vertices.len()];
    let mut degree = vec![0u8; s.vertices.len()];
    for tri in &s.triangles {
        let [x, y, z] = tri.map(|i| s.vertices[i as usize]);
        let n = cross(sub(y, x), sub(z, x));
        for &i in tri {
            normals[i as usize] = add(normals[i as usize], n);
            degree[i as usize] = degree[i as usize].saturating_add(1);
        }
    }
    // Pick the outward, parent-weighted patch crossed by the proposed branch.
    let mut choices = vec![];
    for (i, &p) in s.vertices.iter().enumerate() {
        let along = dot(sub(p, a), axis);
        let remaining = dot(sub(b, p), axis);
        let facing = dot(normalize_or(normals[i], [0.; 3]), axis);
        if along < -radius * 1.5 || remaining < radius * 0.15 || facing < 0.18 {
            continue;
        }
        let radial = distance(p, add(a, scale(axis, along)));
        let lead = r.skin[i].influence(parent);
        let cost = radial + 0.05 * remaining + radius * (1. - facing + 2. * (1. - lead));
        choices.push((cost, i));
    }
    choices.sort_by(|a, b| a.0.total_cmp(&b.0));
    // On an angled drag the nearest patch can be the *side* of the tip.
    // Prefer a complete cap belonging to this joint, even when its hub is
    // slightly further away. Ring validation precedes any vertex change.
    let reach = distance(a, b);
    let extension =
        choices.iter().take(64).filter(|&&(_, i)| degree[i] >= 12 && r.skin[i].influence(parent) > 0.99).find_map(
            |&(_, i)| {
                let tip = s.vertices[i];
                if distance(a, tip) + radius * 0.15 > reach {
                    return None;
                }
                let ring = fan(s, i as u32)?;
                let (origin, width) = extend_cap(s, &ring, a, tip, axis, radius)?;
                Some((i, ring, origin, Some(width)))
            },
        );
    let (center, ring, origin, base_width) = extension
        .or_else(|| choices.iter().take(64).find_map(|&(_, i)| fan(s, i as u32).map(|v| (i, v, s.vertices[i], None))))
        .ok_or("Drag past the outside of a closed surface to weld a branch")?;
    let dir = normalize_or(sub(b, origin), axis);
    let start = sub(s.vertices[ring[0] as usize], origin);
    let ortho = normalize_or(cross(dir, start), basis_from_forward(dir).0);
    let u = cross(ortho, dir);
    let rgb = s.colors[center];
    let finish = r.surfaces.get(center).copied().flatten();
    let heat = r.emission.get(center).copied().unwrap_or_default();
    let root = r.skin[center];
    let tip = Weights::rigid(id);
    s.triangles.retain(|t| !t.contains(&(center as u32)));
    // Reuse the removed hub for the end cap. Existing point IDs stay stable.
    s.vertices[center] = add(b, scale(dir, radius * CAP_LENGTH));
    Arc::make_mut(&mut r.skin)[center] = tip;
    let mut prev = ring;
    let n = prev.len();
    let steps = n.max(12).div_ceil(n);
    for row in 0..=6 {
        let t = [0.14, 0.3, 0.5, 0.7, 0.88, 1., 1.][row];
        let mut point = lerp3(origin, b, t);
        if row == 6 {
            point = add(b, scale(dir, radius * RIM));
        }
        let w = root.blend(&tip, t * t * (3. - 2. * t));
        let mut width = if row == 6 { RIM } else { 1. - t * (1. - CAP_LENGTH) };
        if let Some(w) = base_width {
            width = lerp(w / radius, width, (t * 2.).min(1.));
        }
        let mut next = Vec::with_capacity(n * steps);
        for k in 0..n * steps {
            let (sn, cs) = (TAU * k as f32 / (n * steps) as f32).sin_cos();
            let p = add(point, scale(add(scale(u, cs), scale(ortho, sn)), radius * width));
            let j = mesh::push(s, r, p, w, rgb, heat);
            if !r.surfaces.is_empty() {
                Arc::make_mut(&mut r.surfaces)[j as usize] = finish;
            }
            next.push(j);
        }
        let stride = next.len() / prev.len();
        for i in 0..prev.len() {
            let j = (i + 1) % prev.len();
            s.triangles.push([prev[i], prev[j], next[j * stride]]);
            for k in i * stride..(i + 1) * stride {
                s.triangles.push([prev[i], next[(k + 1) % next.len()], next[k]]);
            }
        }
        prev = next;
    }
    for (i, &v) in prev.iter().enumerate() {
        s.triangles.push([v, prev[(i + 1) % prev.len()], center as u32]);
    }
    Ok(())
}
fn fan(s: &SourceMesh, center: u32) -> Option<Vec<u32>> {
    let mut edges = BTreeMap::new();
    for t in &s.triangles {
        if let Some(i) = t.iter().position(|v| *v == center) {
            let a = t[(i + 1) % 3];
            let b = t[(i + 2) % 3];
            if a == b || edges.insert(a, b).is_some() {
                return None;
            }
        }
    }
    if !(3..=48).contains(&edges.len()) {
        return None;
    }
    let mut curr = *edges.keys().next()?;
    let mut result = Vec::new();
    while !edges.is_empty() {
        result.push(curr);
        curr = edges.remove(&curr)?;
    }
    (curr == result[0]).then_some(result)
}
