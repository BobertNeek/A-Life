//! Rebuild a continuous skin from overlapping closed pieces. Integrate
//! coverage along four rays per column, then extract the outside surface.
//! A winding count (rather than parity) keeps overlapping clay solid.
use super::*;
use std::collections::HashMap;
mod transfer;
pub(super) use transfer::fit;

pub(super) fn bounds(points: impl Iterator<Item = V>) -> (V, V) {
    points.fold(([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]), |(mut lo, mut hi), p| {
        for i in 0..3 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
        (lo, hi)
    })
}

fn closed(tris: &[[u32; 3]]) -> bool {
    let mut edges = HashMap::<(u32, u32), u8>::new();
    for &[a, b, c] in tris {
        for (j, k) in [(a, b), (b, c), (c, a)] {
            let entry = edges.entry((j.min(k), j.max(k))).or_default();
            let bit = if j < k { 1 } else { 2 };
            if j == k || *entry & bit != 0 {
                return false;
            }
            *entry |= bit;
        }
    }
    edges.values().all(|v| *v == 3)
}

struct Grid {
    origin: V,
    step: f32,
    dims: [usize; 3],
    field: Vec<f32>,
}

impl Grid {
    fn bake(s: &SourceMesh, detail: u16) -> Result<Self, String> {
        let (lo, hi) = bounds(s.vertices.iter().copied());
        let extent = sub(hi, lo);
        let step = extent.into_iter().fold(0., f32::max) / detail as f32;
        if step < 1e-7 {
            return Err("The piece is too small to fuse".into());
        }
        let dims = extent.map(|a| (a / step).ceil() as usize + 6);
        let origin = sub(lo, [2.5 * step; 3]);
        let mut grid = Self { origin, step, dims, field: vec![0.; dims.iter().product()] };
        let xyz: Vec<_> = s.vertices.iter().map(|&p| scale(sub(p, origin), step.recip()).map(f64::from)).collect();
        let [nx, ny, _] = dims;
        // Non-dyadic offsets keep rays off the exact seams of symmetric primitives.
        for (dx, dy) in [(-0.24993, -0.25017), (0.25007, -0.25017), (-0.24993, 0.24983), (0.25007, 0.24983)] {
            let mut columns = vec![Vec::<(f32, i32)>::new(); nx * ny];
            let mut hits = 0usize;
            for tri in &s.triangles {
                let [a, b, c] = tri.map(|i| xyz[i as usize]);
                let det = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                if det.abs() < 1e-12 {
                    continue;
                }
                let range = |i: usize, offset: f64| {
                    let l = a[i].min(b[i]).min(c[i]) - offset;
                    let h = a[i].max(b[i]).max(c[i]) - offset;
                    l.ceil() as usize..=h.floor() as usize
                };
                for y in range(1, dy) {
                    for x in range(0, dx) {
                        let (u, v) = (x as f64 + dx - a[0], y as f64 + dy - a[1]);
                        let s = (u * (c[1] - a[1]) - v * (c[0] - a[0])) / det;
                        let t = ((b[0] - a[0]) * v - (b[1] - a[1]) * u) / det;
                        if s < 0. || t < 0. || s + t > 1. {
                            continue;
                        }
                        let z = a[2] + s * (b[2] - a[2]) + t * (c[2] - a[2]);
                        columns[y * nx + x].push((z as f32, if det < 0. { 1 } else { -1 }));
                        hits += 1;
                        if hits > grid.field.len() * 2 {
                            return Err("Too many overlapping layers. Fuse smaller groups first.".into());
                        }
                    }
                }
            }
            for (i, mut events) in columns.into_iter().enumerate() {
                events.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let mut winding = 0;
                let mut start = 0.;
                for (end, sign) in events {
                    if winding == 0 {
                        start = end;
                    }
                    winding += sign;
                    if winding == 0 {
                        for z in start.round() as usize..=end.round() as usize {
                            let base = z as f32 - 0.5;
                            let covered = end.min(base + 1.) - start.max(base);
                            grid.field[z * nx * ny + i] += 0.25 * covered.max(0.);
                        }
                    }
                }
                if winding != 0 {
                    return Err("Ambiguous surface crossing. Adjust detail or close gaps first.".into());
                }
            }
        }
        grid.separate_corners();
        Ok(grid)
    }

    // A surface net has one vertex per cell. Two sheets meeting only at
    // an edge would share four faces there. Two sheets meeting only at a
    // corner would pinch into one vertex. Bias ties toward keeping a gap,
    // so grazing fingers never acquire a bridge through this repair.
    fn separate_corners(&mut self) {
        let [nx, ny, nz] = self.dims;
        let offsets = [0, 1, nx, nx + 1, nx * ny, nx * ny + 1, nx * ny + nx, nx * ny + nx + 1];
        let ambiguous: [u8; 256] = std::array::from_fn(|mask| {
            let mask = mask as u8;
            // Opposite corners of each face, in 4*z + 2*y + x order.
            for (a, b) in [(9, 6), (144, 96), (33, 18), (132, 72), (65, 20), (130, 40)] {
                let on = mask & (a | b);
                if on == a || on == b {
                    return on;
                }
            }
            if [129, 66, 36, 24].iter().any(|&diag| mask == diag || !mask == diag) {
                mask
            } else {
                0
            }
        });
        let mut revisit = Vec::new();
        let repair = |i: usize, field: &mut [f32], pending: &mut Vec<usize>| {
            let mask =
                offsets.iter().enumerate().fold(0usize, |bits, (k, &o)| bits | (usize::from(field[i + o] > 0.5) << k));
            let choices = ambiguous[mask];
            if choices == 0 {
                return;
            }
            let mut weakest = choices.trailing_zeros() as usize;
            for (k, &o) in offsets.iter().enumerate() {
                if choices & (1 << k) != 0 && field[i + o] < field[i + offsets[weakest]] {
                    weakest = k;
                }
            }
            let sample = i + offsets[weakest];
            field[sample] = 0.4;
            // Bake pads the grid on every side. Each change removes one
            // solid sample, so even a chain of edge contacts terminates.
            pending.extend(offsets.map(|k| sample - k));
        };
        for z in 0..nz - 1 {
            for y in 0..ny - 1 {
                for x in 0..nx - 1 {
                    repair(z * nx * ny + y * nx + x, &mut self.field, &mut revisit);
                    while let Some(i) = revisit.pop() {
                        repair(i, &mut self.field, &mut revisit);
                    }
                }
            }
        }
    }

    // One vertex in each mixed cell. Each edge leaving the low corner
    // already has all four neighbouring cells available in traversal order.
    fn outside(&self) -> Result<(Vec<V>, Vec<[u32; 3]>), String> {
        let [nx, ny, nz] = self.dims;
        let stride = [1, nx, nx * ny];
        let mut ids = vec![u32::MAX; self.field.len()];
        let mut points = Vec::new();
        let mut faces = Vec::new();
        let offsets = [0, 1, nx, nx + 1, nx * ny, nx * ny + 1, nx * ny + nx, nx * ny + nx + 1];
        for z in 0..nz - 1 {
            for y in 0..ny - 1 {
                for x in 0..nx - 1 {
                    let i = z * nx * ny + y * nx + x;
                    let v = offsets.map(|k| self.field[i + k] - 0.5);
                    if v.iter().all(|a| *a <= 0.) || v.iter().all(|a| *a > 0.) {
                        continue;
                    }
                    let mut sum = [0.; 3];
                    let mut count = 0;
                    for axis in 0..3 {
                        let bit = 1 << axis;
                        for j in 0..8 {
                            if j & bit != 0 || (v[j] > 0.) == (v[j | bit] > 0.) {
                                continue;
                            }
                            let mut p = std::array::from_fn(|k| ((j >> k) & 1) as f32);
                            p[axis] = v[j] / (v[j] - v[j | bit]);
                            sum = add(sum, p);
                            count += 1;
                        }
                    }
                    if points.len() >= crate::MAX_SOURCE_VERTICES {
                        return Err("Too many points after fusion. Reduce Detail and try again.".into());
                    }
                    ids[i] = points.len() as u32;
                    let pos = add([x as f32, y as f32, z as f32], scale(sum, 1. / count as f32));
                    points.push(add(self.origin, scale(pos, self.step)));
                    for axis in 0..3 {
                        if (v[0] > 0.) == (v[1 << axis] > 0.) {
                            continue;
                        }
                        let u = stride[(axis + 1) % 3];
                        let w = stride[(axis + 2) % 3];
                        let mut q = [ids[i - u - w], ids[i - w], ids[i], ids[i - u]];
                        if v[0] <= 0. {
                            q.swap(1, 3);
                        }
                        faces.extend([[q[0], q[1], q[2]], [q[0], q[2], q[3]]]);
                    }
                }
            }
        }
        if faces.is_empty() || !closed(&faces) {
            return Err("A thin edge vanished or met another edge. Change Detail or thicken the clay.".into());
        }
        Ok((points, faces))
    }
}

// Keep the untouched triangles, paint and weights in their original order.
// Only the chosen shells contribute to the sampling grid and its bounds.
pub(super) fn join(s: &mut SourceMesh, r: &mut Rig, detail: u16, smooth: f32, pieces: &[usize]) -> Result<(), String> {
    if pieces.is_empty() {
        return remesh(s, r, detail, smooth);
    }
    let mask = mesh::piece_mask(s, pieces)?;
    let mut picked =
        SourceMesh { vertices: vec![], triangles: vec![], colors: vec![], contacts: vec![], rest: s.rest.clone() };
    let mut skin = Rig::default();
    let mut map = vec![0; mask.len()];
    let mut append = |part: &mut SourceMesh, weights: &mut Rig, selected: bool| {
        let skin = Arc::make_mut(&mut weights.skin);
        let glow = Arc::make_mut(&mut weights.emission);
        let finish = Arc::make_mut(&mut weights.surfaces);
        for (i, &hit) in mask.iter().enumerate() {
            if hit == selected {
                map[i] = part.vertices.len() as u32;
                part.vertices.push(s.vertices[i]);
                part.colors.push(s.colors[i]);
                skin.push(r.skin[i]);
                if !r.emission.is_empty() {
                    glow.push(r.emission[i]);
                }
                if !r.surfaces.is_empty() {
                    finish.push(r.surfaces[i]);
                }
            }
        }
        for tri in &s.triangles {
            if mask[tri[0] as usize] == selected {
                part.triangles.push(tri.map(|i| map[i as usize]));
            }
        }
    };
    append(&mut picked, &mut skin, true);
    remesh(&mut picked, &mut skin, detail, smooth)?;
    append(&mut picked, &mut skin, false);
    if picked.vertices.len() > crate::MAX_SOURCE_VERTICES {
        return Err("Too many vertices after joining. Reduce Detail and try again.".into());
    }
    *s = picked;
    r.skin = skin.skin;
    r.emission = skin.emission;
    r.surfaces = skin.surfaces;
    Ok(())
}

fn remesh(s: &mut SourceMesh, r: &mut Rig, detail: u16, smooth: f32) -> Result<(), String> {
    if !(24..=192).contains(&detail) || !(0.0..=1.).contains(&smooth) {
        return Err("Use detail from 24 to 192 and smoothing from 0 to 1".into());
    }
    if s.triangles.is_empty() || !closed(&s.triangles) {
        return Err("Fuse needs closed surfaces. Close holes or use separate closed shapes.".into());
    }
    let (mut points, faces) = Grid::bake(s, detail)?.outside()?;
    let mut adjacent = vec![Vec::new(); points.len()];
    for &[a, b, c] in &faces {
        for (v, n) in [(a, b), (b, c), (c, a)] {
            adjacent[v as usize].push(n as usize);
        }
    }
    let mut spare = points.clone();
    for pass in 0..(smooth * 14.).ceil() as usize {
        let strength = (smooth * 14. - pass as f32).min(1.) * 0.47;
        for (i, ring) in adjacent.iter().enumerate() {
            let p = ring.iter().fold([0.; 3], |sum, &k| add(sum, points[k]));
            spare[i] = lerp3(points[i], scale(p, 1. / ring.len() as f32), strength);
        }
        std::mem::swap(&mut points, &mut spare);
    }
    transfer::paint(s, r, &points, &adjacent, smooth);
    s.vertices = points;
    s.triangles = faces;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_local_corner_pattern_has_a_closed_outer_surface() {
        for pattern in 1..=255 {
            let mut grid = Grid { origin: [0.; 3], step: 1., dims: [6; 3], field: vec![0.; 216] };
            for j in 0..8 {
                if pattern & (1 << j) != 0 {
                    grid.field[86 + (j & 1) + 6 * ((j >> 1) & 1) + 36 * (j >> 2)] = 1.;
                }
            }
            grid.separate_corners();
            let (points, faces) = grid.outside().unwrap_or_else(|err| panic!("pattern {pattern}: {err}"));
            assert!(closed(&faces));
            // No two disjoint fans of triangles may touch at one vertex.
            for id in 0..points.len() as u32 {
                let mut next = HashMap::new();
                for face in &faces {
                    if let Some(j) = face.iter().position(|&k| k == id) {
                        assert!(next.insert(face[(j + 1) % 3], face[(j + 2) % 3]).is_none());
                    }
                }
                let first = *next.keys().next().unwrap();
                let mut node = first;
                while let Some(n) = next.remove(&node) {
                    node = n;
                }
                assert_eq!(node, first);
                assert!(next.is_empty(), "pinched vertex for pattern {pattern}");
            }
        }
    }
}
