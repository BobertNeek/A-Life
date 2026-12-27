use super::*;
use std::f32::consts::{PI, TAU};

/// Vertex indices and falloff for one brush dab, measured in rest space.
/// Flood only connected triangles within
/// the brush so nearby fingertips on a different surface stay untouched.
pub fn selection(s: &SourceMesh, vertex: usize, radius: f32) -> Result<Vec<(usize, f32)>, String> {
    let mut picked = vec![];
    paint(&s.vertices, &s.triangles, vertex, radius, &[], |j, t| picked.push((j, t)))?;
    Ok(picked)
}

pub(super) fn paint(
    points: &[V],
    faces: &[[u32; 3]],
    vertex: usize,
    radius: f32,
    via: &[usize],
    mut hit: impl FnMut(usize, f32),
) -> Result<(), String> {
    let centers = via.iter().copied().chain(std::iter::once(vertex));
    if let Some(i) = centers.clone().find(|&i| i >= points.len()) {
        return Err(format!("Unknown vertex {i}. Expected a zero-based index below {}", points.len()));
    }
    if !(0.0..=2.).contains(&radius) {
        return Err("Use a brush radius from 0 to 2 m".into());
    }
    if radius == 0. {
        for i in centers {
            hit(i, 1.);
        }
        return Ok(());
    }
    // Build a flat list of incident corners once for the whole pointer event.
    // Visit neighbours only inside each dab, even if two fingers almost touch.
    let mut first = vec![usize::MAX; points.len()];
    let mut next = Vec::with_capacity(faces.len() * 3);
    for (corner, &v) in faces.iter().flatten().enumerate() {
        let slot = first.get_mut(v as usize).ok_or_else(|| format!("Unknown triangle vertex {v}"))?;
        next.push(std::mem::replace(slot, corner));
    }
    let mut seen = vec![0; points.len()];
    let mut todo = Vec::new();
    for (sample, seed) in centers.enumerate() {
        let origin = points[seed];
        todo.push(seed);
        while let Some(j) = todo.pop() {
            if seen[j] == sample + 1 {
                continue;
            }
            seen[j] = sample + 1;
            let d = len_sq(sub(points[j], origin));
            if d >= radius * radius && j != seed {
                continue;
            }
            let t = (1. - d.sqrt() / radius).clamp(0., 1.);
            hit(j, t * t * (3. - 2. * t));
            let mut corner = first[j];
            while corner != usize::MAX {
                let tri = faces[corner / 3];
                todo.push(tri[(corner + 1) % 3] as usize);
                todo.push(tri[(corner + 2) % 3] as usize);
                corner = next[corner];
            }
        }
    }
    Ok(())
}

pub(super) fn auto_weight(src: &SourceMesh, r: &mut Rig, parent: u16, id: u16, radius: f32) {
    let center = r.bones[id as usize].position;
    let closest = (0..src.vertices.len())
        .filter(|&i| r.skin[i].influence(parent) > 0.)
        .min_by(|&i, &j| len_sq(sub(src.vertices[i], center)).total_cmp(&len_sq(sub(src.vertices[j], center))));
    let Some(closest) = closest else { return };
    let d = distance(src.vertices[closest], center);
    // Joint pivots usually sit inside the mesh. Project to its nearest
    // parent-weighted patch, leaving distant joints as free handles.
    if d > radius.max(distance(center, r.bones[parent as usize].position)) {
        return;
    }
    if let Ok(selection) = selection(src, closest, radius) {
        let skin = Arc::make_mut(&mut r.skin);
        for (i, t) in selection {
            let original = skin[i];
            let taken = original.influence(parent) * t;
            if taken > 0. {
                skin[i] = Weights::combine(
                    original.iter().map(|(j, w)| (j, if j == parent { w - taken } else { w })).chain([(id, taken)]),
                );
            }
        }
    }
}

/// Blend the skin across edges. A brush can sample its immediate neighbours
/// outside the stroke, but never writes to them or jumps a gap between pieces.
pub(super) fn soften(
    s: &SourceMesh,
    rig: &mut Rig,
    vertex: usize,
    passes: u8,
    radius: Option<f32>,
) -> Result<(), String> {
    if !(1..=96).contains(&passes) {
        return Err("Choose from 1 to 96 smoothing passes".into());
    }
    let picked = match radius {
        Some(radius) => selection(s, vertex, radius)?,
        None => shell(s, vertex)?.into_iter().enumerate().filter_map(|(i, keep)| keep.then_some((i, 1.))).collect(),
    };
    let mut links = vec![Vec::new(); s.vertices.len()];
    for &[a, b, c] in &s.triangles {
        for (j, k) in [(a, b), (b, c), (c, a)] {
            if j != k {
                links[j as usize].push(k as usize);
                links[k as usize].push(j as usize);
            }
        }
    }
    let mut edges = Vec::new();
    let mut rows = Vec::with_capacity(picked.len());
    for (i, falloff) in picked {
        let neighbors = &mut links[i];
        if neighbors.is_empty() {
            continue;
        }
        neighbors.sort_unstable();
        neighbors.dedup();
        let start = edges.len();
        let mut sum = 0.;
        for &j in neighbors.iter() {
            let w = 1. / distance(s.vertices[i], s.vertices[j]).max(1e-5);
            sum += w;
            edges.push((j, w));
        }
        // Keep some of the original influence to damp oscillation across
        // narrow strips. Short edges have more say on irregular triangles.
        let t = 0.78 * falloff;
        for (_, w) in &mut edges[start..] {
            *w *= t / sum;
        }
        edges.push((i, 1. - t));
        rows.push((i, start..edges.len()));
    }
    let skin = Arc::make_mut(&mut rig.skin);
    let mut next = Vec::with_capacity(rows.len());
    for _ in 0..passes {
        for (_, range) in &rows {
            let values =
                edges[range.clone()].iter().flat_map(|&(j, t)| skin[j].iter().map(move |(bone, w)| (bone, w * t)));
            next.push(Weights::combine(values));
        }
        for ((i, _), value) in rows.iter().zip(next.drain(..)) {
            skin[*i] = value;
        }
    }
    Ok(())
}

pub(super) fn smooth(s: &mut SourceMesh, vertex: usize, strength: f32, radius: f32) -> Result<(), String> {
    if !(0.0..=1.).contains(&strength) {
        return Err("Use smoothing strength between 0 and 1".into());
    }
    let picked = selection(s, vertex, radius)?;
    let mut sum = vec![([0.; 3], 0u32); s.vertices.len()];
    for &[a, b, c] in &s.triangles {
        for (i, j, k) in [(a, b, c), (b, c, a), (c, a, b)] {
            let item = &mut sum[i as usize];
            item.0 = add(item.0, add(s.vertices[j as usize], s.vertices[k as usize]));
            item.1 += 2;
        }
    }
    for (i, t) in picked {
        let (p, n) = sum[i];
        if n != 0 {
            s.vertices[i] = lerp3(s.vertices[i], scale(p, 1. / n as f32), strength * t);
        }
    }
    Ok(())
}

pub(super) fn push(s: &mut SourceMesh, r: &mut Rig, p: V, w: Weights, rgb: [u8; 3], heat: f32) -> u32 {
    let id = s.vertices.len() as u32;
    s.vertices.push(p);
    s.colors.push(rgb);
    if !r.surfaces.is_empty() {
        Arc::make_mut(&mut r.surfaces).push(None);
    }
    Arc::make_mut(&mut r.skin).push(w);
    if !r.emission.is_empty() {
        Arc::make_mut(&mut r.emission).push(heat);
    }
    id
}

pub(super) fn split(s: &mut SourceMesh, r: &mut Rig, face: usize) -> Result<(), String> {
    let tri = *s
        .triangles
        .get(face)
        .ok_or_else(|| format!("Unknown face {face}. Expected a zero-based index below {}", s.triangles.len()))?;
    let [a, b, c] = tri;
    let p = scale(tri.iter().fold([0.; 3], |p, &i| add(p, s.vertices[i as usize])), 1. / 3.);
    let rgb = std::array::from_fn(|k| (tri.iter().map(|&i| u32::from(s.colors[i as usize][k])).sum::<u32>() / 3) as u8);
    let w = Weights::combine(tri.iter().flat_map(|&i| r.skin[i as usize].iter()));
    let heat = tri.iter().map(|&i| r.emission.get(i as usize).copied().unwrap_or_default()).sum::<f32>() / 3.;
    let v = push(s, r, p, w, rgb, heat);
    if !r.surfaces.is_empty() {
        let m = r.surfaces[a as usize];
        Arc::make_mut(&mut r.surfaces)[v as usize] = m;
    }
    s.triangles[face] = [a, b, v];
    s.triangles.extend([[b, c, v], [c, a, v]]);
    Ok(())
}

pub(super) fn extrude(s: &mut SourceMesh, r: &mut Rig, face: usize, amount: f32) -> Result<(), String> {
    if !(0.0001..=2.).contains(&amount.abs()) {
        return Err("Use a nonzero extrusion up to 2 m".into());
    }
    let tri = *s
        .triangles
        .get(face)
        .ok_or_else(|| format!("Unknown face {face}. Expected a zero-based index below {}", s.triangles.len()))?;
    let [a, b, c] = tri.map(|i| s.vertices[i as usize]);
    let n = normalize_or(cross(sub(b, a), sub(c, a)), [0.; 3]);
    if n == [0.; 3] {
        return Err("Cannot extrude a face with no area".into());
    }
    let cap = tri.map(|index| {
        let i = index as usize;
        push(
            s,
            r,
            add(s.vertices[i], scale(n, amount)),
            r.skin[i],
            s.colors[i],
            r.emission.get(i).copied().unwrap_or_default(),
        )
    });
    if !r.surfaces.is_empty() {
        let finishes = Arc::make_mut(&mut r.surfaces);
        for (a, b) in tri.into_iter().zip(cap) {
            finishes[b as usize] = finishes[a as usize];
        }
    }
    s.triangles[face] = cap;
    for i in 0..3 {
        let j = (i + 1) % 3;
        s.triangles.extend([[tri[i], tri[j], cap[j]], [tri[i], cap[j], cap[i]]]);
    }
    Ok(())
}

const CLAY: [u8; 3] = [208, 125, 81];

pub(super) fn primitive(
    s: &mut SourceMesh,
    r: &mut Rig,
    shape: Primitive,
    id: u16,
    center: V,
    size: f32,
) -> Result<(), String> {
    if !(0.01..=2.).contains(&size) || !all_finite(center) {
        return Err("Choose a shape size between 0.01 and 2 m".into());
    }
    let w = Weights::rigid(id);
    let start = s.vertices.len() as u32;
    let h = size * 0.5;
    match shape {
        Primitive::Box => {
            for i in 0..8 {
                let p = std::array::from_fn(|axis| if (i & (1 << axis)) != 0 { h } else { -h });
                push(s, r, add(center, p), w, CLAY, 0.);
            }
            for [a, b, c, d] in [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]] {
                s.triangles.extend([[start + a, start + b, start + c], [start + a, start + c, start + d]]);
            }
        }
        Primitive::Ring => {
            // A hollow band around Y. Rounded lips leave two continuous
            // highlights even on a very short band or an elliptical cuff.
            const SIDES: u32 = 40;
            let profile = [
                (1., -0.30),
                (1., 0.30),
                (0.988, 0.34),
                (0.96, 0.369),
                (0.92, 0.38),
                (0.88, 0.38),
                (0.84, 0.369),
                (0.812, 0.34),
                (0.8, 0.30),
                (0.8, -0.30),
                (0.812, -0.34),
                (0.84, -0.369),
                (0.88, -0.38),
                (0.92, -0.38),
                (0.96, -0.369),
                (0.988, -0.34),
            ];
            for (i, (radius, y)) in profile.into_iter().enumerate() {
                let row = start + i as u32 * SIDES;
                let next = start + (i as u32 + 1) % profile.len() as u32 * SIDES;
                for j in 0..SIDES {
                    let (sin, cos) = (j as f32 * TAU / SIDES as f32).sin_cos();
                    let p = add(center, scale([radius * cos, y, radius * sin], h));
                    push(s, r, p, w, CLAY, 0.);
                    let k = (j + 1) % SIDES;
                    s.triangles.extend([[row + j, next + j, next + k], [row + j, next + k, row + k]]);
                }
            }
        }
        Primitive::Ball | Primitive::Rod => {
            let rod = shape == Primitive::Rod;
            let rings = if rod { 8 } else { 14 };
            loft(
                s,
                r,
                (0..=rings)
                    .map(|i| {
                        let t = i as f32 / rings as f32;
                        let a = PI * t;
                        let (y, radius) = if rod {
                            ((t * 2. - 1.) * h, if i == 0 || i == rings { 0. } else { 0.37 * h })
                        } else {
                            (-h * a.cos(), h * a.sin())
                        };
                        (add(center, [0., y, 0.]), radius, w)
                    })
                    .collect(),
            );
        }
    }
    Ok(())
}

pub(super) fn branch(s: &mut SourceMesh, r: &mut Rig, parent: u16, id: u16, radius: f32) -> Result<(), String> {
    let (a, b) = (r.bones[parent as usize].position, r.bones[id as usize].position);
    let axis = normalize_or(sub(b, a), [0.; 3]);
    if axis == [0.; 3] || radius < 0.001 {
        return Err("Drag away from the parent and choose a nonzero thickness".into());
    }
    let mut profiles = vec![(sub(a, scale(axis, radius)), 0., Weights::rigid(parent))];
    profiles.push((sub(a, scale(axis, radius * 0.70)), radius * 0.71, Weights::rigid(parent)));
    for i in 0..=6 {
        let t = i as f32 / 6.;
        profiles.push((
            lerp3(a, b, t),
            radius * (1. - 0.24 * t),
            Weights::rigid(parent).blend(&Weights::rigid(id), t * t * (3. - 2. * t)),
        ));
    }
    profiles.push((add(b, scale(axis, radius * 0.54)), radius * 0.54, Weights::rigid(id)));
    profiles.push((add(b, scale(axis, radius * 0.76)), 0., Weights::rigid(id)));
    loft(s, r, profiles);
    Ok(())
}

fn loft(s: &mut SourceMesh, r: &mut Rig, profiles: Vec<(V, f32, Weights)>) {
    const SIDES: u32 = 20;
    let dir = normalize_or(sub(profiles.last().unwrap().0, profiles[0].0), [0., 1., 0.]);
    let (u, _, _) = basis_from_forward(dir);
    let v = cross(dir, u);
    let mut last = 0;
    for (i, &(p, radius, w)) in profiles.iter().enumerate() {
        let start = s.vertices.len() as u32;
        let pole = i == 0 || i + 1 == profiles.len();
        for j in 0..if pole { 1 } else { SIDES } {
            let (sin, cos) = (j as f32 * TAU / SIDES as f32).sin_cos();
            let delta = if pole { [0.; 3] } else { scale(add(scale(u, cos), scale(v, sin)), radius) };
            push(s, r, add(p, delta), w, CLAY, 0.);
        }
        if i != 0 {
            for j in 0..SIDES {
                let k = (j + 1) % SIDES;
                if i == 1 {
                    s.triangles.push([last, start + k, start + j]);
                } else if pole {
                    s.triangles.push([last + j, last + k, start]);
                } else {
                    s.triangles.extend([[last + j, last + k, start + k], [last + j, start + k, start + j]]);
                }
            }
        }
        last = start;
    }
}

pub(super) fn shell(s: &SourceMesh, seed: usize) -> Result<Vec<bool>, String> {
    piece_mask(s, &[seed])
}

/// Mark exactly the connected shells under the selected vertex IDs.
pub fn piece_mask(s: &SourceMesh, seeds: &[usize]) -> Result<Vec<bool>, String> {
    let count = s.vertices.len();
    if seeds.iter().any(|&id| id >= count) {
        return Err(format!("Shell vertex must be below {count}"));
    }
    let mut keep = vec![false; count];
    let mut neighbors = vec![Vec::new(); count];
    for &[a, b, c] in &s.triangles {
        if a.max(b).max(c) as usize >= count {
            return Err("Surface has an invalid triangle".into());
        }
        for (j, k) in [(a, b), (b, c), (c, a)] {
            neighbors[j as usize].push(k as usize);
            neighbors[k as usize].push(j as usize);
        }
    }
    let mut stack = seeds.to_vec();
    while let Some(j) = stack.pop() {
        if !std::mem::replace(&mut keep[j], true) {
            stack.extend_from_slice(&neighbors[j]);
        }
    }
    Ok(keep)
}

// One mask controls both pigment and surface. A bone covers every shell
// led by that bone. A shell follows connectivity even across joint borders.
#[allow(clippy::too_many_arguments)]
pub(super) fn finish(
    s: &mut SourceMesh,
    r: &mut Rig,
    mask: &Mask,
    vertex: Option<usize>,
    radius: Option<f32>,
    surface: Option<SurfaceTexture>,
    rgb: Option<[u8; 3]>,
    strength: f32,
    via: &[usize],
) -> Result<(), String> {
    if !(0.0..=1.).contains(&strength) {
        return Err("Use a strength between 0 and 1".into());
    }
    let count = s.vertices.len();
    let mut keep = vec![true; count];
    match mask {
        Mask::Brush if vertex.is_none() => return Err("Choose a vertex for the brush".into()),
        Mask::Bone(name) => {
            let id = r.index(name)? as u16;
            for (k, w) in keep.iter_mut().zip(r.skin.iter()) {
                *k = w.dominant().is_some_and(|v| v.0 == id);
            }
        }
        Mask::Shell(seed) => keep = shell(s, *seed)?,
        _ => {}
    }
    let materials = Arc::make_mut(&mut r.surfaces);
    if surface.is_some() {
        materials.resize(count, None);
    }
    let mut hit = false;
    let mut dab = |i: usize, t: f32| {
        if !keep[i] || t <= 0. {
            return;
        }
        hit = true;
        if !materials.is_empty() && (surface.is_some() || rgb.is_none()) {
            materials[i] = surface;
        }
        if let Some(c) = rgb {
            s.colors[i] = std::array::from_fn(|k| lerp(s.colors[i][k] as f32, c[k] as f32, t * strength).round() as u8);
        }
    };
    if let Some(v) = vertex {
        paint(&s.vertices, &s.triangles, v, radius.unwrap_or(0.), via, dab)?;
    } else if radius.is_some() {
        return Err("A radius needs a brush vertex".into());
    } else {
        for i in 0..count {
            dab(i, 1.);
        }
    }
    if !hit {
        return Err("No vertices in this mask at the chosen location".into());
    }
    if materials.iter().all(Option::is_none) {
        materials.clear();
    }
    Ok(())
}
