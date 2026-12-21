//! Editable selections on a welded import. Keep each source vertex once.
//! A boundary is one position, normal and set of spine weights, even when
//! the renderer needs two drawables for picking or different materials.
use crate::{math::*, *};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// A contiguous run of the fitted surface's triangles. The importer
/// groups the faces without moving, resampling or cutting any vertices.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceRegion {
    pub part_id: String,
    pub first: u32,
    pub count: u32,
    pub pivot: [f32; 3],
}

impl SurfaceRegion {
    fn faces(&self) -> std::ops::Range<usize> {
        self.first as usize..(self.first as usize).saturating_add(self.count as usize)
    }
    pub(crate) fn hash(&self, h: &mut blake3::Hasher) {
        h.update(b"fitted-region");
        h.update(&(self.part_id.len() as u32).to_le_bytes());
        h.update(self.part_id.as_bytes());
        h.update(&self.first.to_le_bytes());
        h.update(&self.count.to_le_bytes());
        for p in self.pivot {
            h.update(&p.to_le_bytes());
        }
    }
}

impl BodyDesign {
    pub fn region(&self, a: &ModularAttachment) -> Option<&SurfaceRegion> {
        self.regions.iter().find(|r| r.part_id == a.part_id)
    }

    pub(crate) fn validate_regions(&self) -> Result<(), BlueprintError> {
        if self.regions.is_empty() {
            return Ok(());
        }
        let body = self.source.as_ref().ok_or(BlueprintError::InvalidSource)?;
        let mut end = self.regions[0].first as usize;
        if end == 0 {
            return Err(BlueprintError::InvalidSource);
        }
        let mut ids = std::collections::BTreeSet::new();
        if self.regions.len() > blueprint::MAX_ATTACHMENTS {
            return Err(BlueprintError::InvalidSource);
        }
        for r in &self.regions {
            if !r.part_id.starts_with("region-")
                || !blueprint::is_valid_identifier(&r.part_id)
                || !ids.insert(&r.part_id)
                || !all_finite(r.pivot)
                || r.pivot.iter().any(|x| x.abs() > 8.)
                || r.count == 0
                || r.faces().start != end
                || r.faces().end > body.triangles.len()
            {
                return Err(BlueprintError::InvalidSource);
            }
            end = r.faces().end;
        }
        if end != body.triangles.len() {
            return Err(BlueprintError::InvalidSource);
        }
        Ok(())
    }

    /// Independent model-space mesh for a shelf entry or a duplicated
    /// selection. Unreferenced vertices, including all other parts, stay out.
    pub fn extract(&self, part: Option<&SurfaceRegion>) -> Result<SourceMesh, BlueprintError> {
        let source = self.source.as_ref().ok_or(BlueprintError::InvalidSource)?;
        let mut map = HashMap::new();
        let mut out =
            SourceMesh { vertices: vec![], triangles: vec![], colors: vec![], rest: vec![], contacts: vec![] };
        let end = self.regions.first().map_or(source.triangles.len(), |r| r.first as usize);
        let range = part.map_or(0..end, SurfaceRegion::faces);
        for &tri in source.triangles.get(range).ok_or(BlueprintError::InvalidSource)? {
            if tri.iter().any(|&i| i as usize >= source.vertices.len()) {
                return Err(BlueprintError::InvalidSource);
            }
            out.triangles.push(tri.map(|old| {
                *map.entry(old).or_insert_with(|| {
                    let i = out.vertices.len() as u32;
                    out.vertices.push(source.vertices[old as usize]);
                    if let Some(c) = source.colors.get(old as usize) {
                        out.colors.push(*c)
                    }
                    i
                })
            }));
        }
        Ok(out)
    }

    /// A clone has no shared seam. Keep its local edits and use the same
    /// pivot, so the first frame after an Alt-drag has no spatial jump.
    pub(crate) fn detach(&self, a: &mut ModularAttachment) -> Result<(), &'static str> {
        let Some(r) = self.region(a) else { return Ok(()) };
        let mut mesh = self.extract(Some(r)).map_err(|_| "Invalid region")?;
        for v in &mut mesh.vertices {
            *v = sub(*v, r.pivot);
            if !v.iter().all(|c| c.is_finite() && c.abs() <= 8.0) {
                return Err("Detached region exceeds bounds");
            }
        }
        mesh.fit_contacts();
        a.part_id = a.part_id.replacen("region-", "model-", 1);
        a.design.source = Some(std::sync::Arc::new(mesh));
        Ok(())
    }
}

/// Rotation about a welded selection's pivot. Its triangles are already
/// in creature space, so there is no separate mesh entity transform to use.
pub fn region_rotation(bp: &CreatureBlueprint, sdf: &SpineSdf, part: &ModularAttachment) -> Option<[f32; 4]> {
    let region = bp.design.region(part)?;
    let src = bp.design.source.as_ref()?;
    let rest = SpineSdf::new(src.rest.clone(), 0.04);
    let anchor = rest.cage_anchor(region.pivot, [0., 0., 1.]);
    let from = sdf.resolve_anchor(&anchor, SymmetryMode::Single).first().copied()?;
    let to = sdf.resolve_anchor(&part.anchor, SymmetryMode::Single).first().copied()?;
    Some(pivot_rotation(from.normal, to.normal, part.rotation_xyz))
}

fn pivot_rotation(from: [f32; 3], to: [f32; 3], angles: [f32; 3]) -> [f32; 4] {
    quat_mul(quat_from_rotation_arc(from, to), quat_from_euler_xyz(angles))
}

/// A skinned submesh with its paint masks. None denotes the body.
pub struct SurfacePiece {
    pub id: Option<u32>,
    pub mesh: BakedMesh,
    pub masks: Vec<FinishMask>,
}

struct Surface {
    mesh: BakedMesh,
    masks: Vec<FinishMask>,
    faces: BTreeMap<Option<u32>, Vec<u32>>,
}

impl Surface {
    fn split(self) -> Vec<SurfacePiece> {
        let m = &self.mesh;
        self.faces
            .into_iter()
            .filter(|(_, indices)| !indices.is_empty())
            .map(|(id, indices)| {
                let mut mesh = BakedMesh::empty();
                let mut masks = vec![];
                let mut map = HashMap::new();
                for old in indices {
                    let i = old as usize;
                    let index = *map.entry(old).or_insert_with(|| {
                        let index = mesh.positions.len() as u32;
                        mesh.positions.push(m.positions[i]);
                        mesh.normals.push(m.normals[i]);
                        mesh.uvs.push(m.uvs[i]);
                        mesh.colors.push(m.colors[i]);
                        if !m.emission.is_empty() {
                            mesh.emission.push(m.emission[i]);
                        }
                        mesh.joint_indices.push(m.joint_indices[i]);
                        mesh.joint_weights.push(m.joint_weights[i]);
                        masks.push(self.masks[i]);
                        index
                    });
                    mesh.indices.push(index);
                }
                mesh.recompute_bounds();
                SurfacePiece { id, mesh, masks }
            })
            .collect()
    }
}

/// Reconstruct one continuous surface before drawing its editable pieces.
pub fn bake_regions(bp: &CreatureBlueprint) -> Option<Vec<SurfacePiece>> {
    evaluate(bp).map(Surface::split)
}

pub(crate) fn combined(bp: &CreatureBlueprint) -> Option<BakedMesh> {
    evaluate(bp).map(|s| s.mesh)
}

// Map material seams back onto the same geometric boundary. Two corners
// at identical positions may carry different colors in Blender.
fn geometric_ids(src: &SourceMesh) -> Vec<usize> {
    let mut points = HashMap::new();
    src.vertices.iter().enumerate().map(|(i, p)| *points.entry(p.map(|x| (x + 0.).to_bits())).or_insert(i)).collect()
}

fn evaluate(bp: &CreatureBlueprint) -> Option<Surface> {
    let src = bp.design.source.as_ref()?;
    if bp.design.regions.is_empty() || bp.design.validate_regions().is_err() {
        return None;
    }
    let sdf = SpineSdf::from_blueprint_spine_only(bp);
    let mut mesh = src.bake(sdf.nodes(), &bp.coat);
    if bp.design.style.has_pattern_edits() {
        src.colorize_styled(&mut mesh, &bp.coat, &bp.design.style);
    }
    if mesh.is_empty() {
        return None;
    }
    let regions = &bp.design.regions;
    let membership: Vec<_> = regions.iter().map(|r| bp.attachments.iter().find(|a| a.part_id == r.part_id)).collect();
    let n = mesh.positions.len();
    let ids = geometric_ids(src);
    let mut face_group = vec![0usize; src.triangles.len()];
    for (i, region) in regions.iter().enumerate() {
        face_group[region.faces()].fill(i + 1)
    }
    let mut owner = vec![usize::MAX; n];
    for (&face, &group) in src.triangles.iter().zip(&face_group) {
        for index in face {
            let slot = &mut owner[ids[index as usize]];
            if *slot == usize::MAX {
                *slot = group;
            } else if *slot != group {
                *slot = 0;
            }
        }
    }
    // Use graph distance from the shared seam so a dense sculpt does not
    // put the entire flex in a two-triangle strip. Never cross a narrow
    // air gap between neighboring fingers.
    let mut depth = vec![32u8; n];
    let mut adjacent = vec![Vec::new(); n];
    let mut queue = std::collections::VecDeque::new();
    for &tri in &src.triangles {
        let [a, b, c] = tri.map(|i| ids[i as usize]);
        for (i, j) in [(a, b), (b, c), (c, a)] {
            if owner[i] != 0 || owner[j] != 0 {
                adjacent[i].push(j);
                adjacent[j].push(i);
            }
        }
    }
    for (j, &group) in owner.iter().enumerate() {
        if group == 0 && !adjacent[j].is_empty() {
            depth[j] = 0;
            queue.push_back(j)
        }
    }
    while let Some(i) = queue.pop_front() {
        for &j in &adjacent[i] {
            if depth[j] > depth[i] + 1 {
                depth[j] = depth[i] + 1;
                queue.push_back(j);
            }
        }
    }
    let mut vertices = vec![Vec::new(); regions.len()];
    let mut max_depth = vec![1u8; regions.len()];
    for (i, &j) in ids.iter().enumerate() {
        if owner[j] != 0 && owner[j] != usize::MAX {
            let g = owner[j] - 1;
            vertices[g].push(i);
            if depth[j] < 32 {
                max_depth[g] = max_depth[g].max(depth[j]);
            }
        }
    }
    let rest = SpineSdf::new(src.rest.clone(), 0.04);
    for (g, r) in regions.iter().enumerate() {
        let Some(a) = membership[g] else {
            // Collapse the cut to a cap on deletion. Never stretch the
            // deleted geometry across what remains of the body.
            let mut center = [0.; 3];
            let mut count = 0;
            for &tri in &src.triangles[r.faces()] {
                for index in tri {
                    let i = index as usize;
                    if owner[ids[i]] == 0 {
                        center = add(center, mesh.positions[i]);
                        count += 1
                    }
                }
            }
            if count != 0 {
                center = scale(center, 1. / count as f32);
            }
            for &i in &vertices[g] {
                mesh.positions[i] = center;
            }
            continue;
        };
        let anchor = rest.cage_anchor(r.pivot, [0., 0., 1.]);
        let from = sdf.resolve_anchor(&anchor, SymmetryMode::Single).first().copied()?;
        let to = sdf.resolve_anchor_scaled(&a.anchor, a.symmetry, a.scale).first().copied()?;
        if a.anchor == anchor
            && a.scale == [1.; 3]
            && a.rotation_xyz == [0.; 3]
            && a.design.morph == [0.; 3]
            && !a.design.flipped
            && a.design.pigment.is_none()
        {
            continue;
        }
        let q = pivot_rotation(from.normal, to.normal, a.rotation_xyz);
        let (lo, hi) = vertices[g]
            .iter()
            .map(|&i| mesh.positions[i][2] - from.position[2])
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), z| (l.min(z), h.max(z)));
        for &i in &vertices[g] {
            let rings = (max_depth[g] as f32 * 0.57).max(3.).min(max_depth[g] as f32);
            let w = (depth[ids[i]] as f32 / rings).min(1.);
            let w = w * w * (3. - 2. * w);
            let p = mesh.positions[i];
            let local = a.design.contact(sub(p, from.position), lo, hi);
            let target = add(to.position, quat_rotate(q, mul_elem(local, a.scale)));
            mesh.positions[i] = lerp3(p, target, w);
            if let Some(rgb) = a.design.pigment {
                for (ch, tint) in rgb.into_iter().enumerate() {
                    mesh.colors[i][ch] = lerp(mesh.colors[i][ch], tint as f32 / 255., w);
                }
            }
        }
    }
    // Only after deformation, collect incident faces from *both* sides.
    // Every duplicate on the cut inherits exactly the same shading normal.
    mesh.normals.fill([0.; 3]);
    mesh.indices.clear();
    let mut faces: BTreeMap<Option<u32>, Vec<u32>> = BTreeMap::new();
    for (&tri, &g) in src.triangles.iter().zip(&face_group) {
        let [a, b, c] = tri.map(|i| mesh.positions[i as usize]);
        let normal = cross(sub(b, a), sub(c, a));
        if dot(normal, normal) < 1e-22 {
            continue;
        }
        for i in tri {
            let j = ids[i as usize];
            mesh.normals[j] = add(mesh.normals[j], normal);
        }
        let part = g.checked_sub(1).and_then(|index| membership[index]).map(|a| a.id);
        faces.entry(part).or_default().extend(tri);
        mesh.indices.extend(tri);
    }
    let averaged = mesh.normals.iter().map(|&n| normalize_or(n, [0., 1., 0.])).collect::<Vec<_>>();
    for (i, &j) in ids.iter().enumerate() {
        mesh.normals[i] = averaged[j];
    }
    mesh.recompute_bounds();
    mesher::apply_mask(&mesher::mask_patches(bp, &sdf), &bp.coat, &mut mesh);
    let masks = bp.design.apply_paint(&mut mesh);
    Some(Surface { mesh, masks, faces })
}
