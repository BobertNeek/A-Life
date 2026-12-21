//! Partition a model without voxelizing the input. Connectivity is geometric,
//! so a material change on a vertex is not mistaken for a disconnected part.
use super::{bounds, Labels, Object, MAX_ATTACHMENTS};
use bevy::prelude::Vec3;
use ferracotta_core::{SourceMesh, SurfaceRegion};
use std::collections::{BTreeMap, HashMap};

pub(super) fn points(m: &SourceMesh) -> Vec<usize> {
    let mut seen = HashMap::new();
    m.vertices.iter().enumerate().map(|(i, v)| *seen.entry(v.map(|f| (f + 0.).to_bits())).or_insert(i)).collect()
}

fn root(parent: &mut [usize], mut p: usize) -> usize {
    while parent[p] != p {
        parent[p] = parent[parent[p]];
        p = parent[p];
    }
    p
}

/// One joined Blender object can hold a torso, eyes and horns with no
/// connecting faces. Separate actual islands before fitting the spine.
/// Keep debris with the largest island if the editor budget is exhausted.
pub(super) fn loose(object: Object) -> Vec<Object> {
    let (name, m, (labels, classes)) = &object;
    let mut parents = points(m);
    for &[a, b, c] in &m.triangles {
        let u = root(&mut parents, a as usize);
        let v = root(&mut parents, b as usize);
        let w = root(&mut parents, c as usize);
        parents[v] = u;
        parents[w] = u;
    }
    let mut islands = BTreeMap::<usize, Vec<usize>>::new();
    for (i, tri) in m.triangles.iter().enumerate() {
        islands.entry(root(&mut parents, tri[0] as usize)).or_default().push(i);
    }
    if islands.len() == 1 {
        return vec![object];
    }
    let mut groups = islands.into_values().collect::<Vec<_>>();
    // Rank islands by size, not density. A finely tessellated eye or rivet
    // inside "Body" must not take the trunk's name.
    let area = |faces: &[usize]| {
        let (a, b) = bounds(faces.iter().flat_map(|&f| m.triangles[f]).map(|i| m.vertices[i as usize]));
        let d = (b - a).max(Vec3::ZERO);
        d.x * d.y + d.y * d.z + d.z * d.x
    };
    let mut ranked = groups.drain(..).map(|g| (area(&g), g)).collect::<Vec<_>>();
    ranked.sort_by(|(a, f), (b, g)| b.total_cmp(a).then(g.len().cmp(&f.len())));
    groups = ranked.into_iter().map(|(_, g)| g).collect();
    // A high-detail character can contain thousands of loose flakes.
    // Retain them as part of the trunk, well within the attachment limit.
    // Debris carries no class, so a flake never becomes its own region.
    let mut debris = vec![false; m.triangles.len()];
    while groups.len() > MAX_ATTACHMENTS + 1 {
        let overflow = groups.pop().unwrap();
        for &f in &overflow {
            debris[f] = true;
        }
        groups[0].extend(overflow);
    }
    groups
        .into_iter()
        .enumerate()
        .map(|(index, faces)| {
            let mut out =
                SourceMesh { vertices: vec![], triangles: vec![], colors: vec![], rest: vec![], contacts: vec![] };
            let mut ids = HashMap::new();
            let mut tags = vec![];
            for f in faces {
                if !classes.is_empty() {
                    tags.push(if debris[f] { 0 } else { classes[f] });
                }
                let tri = m.triangles[f].map(|i| {
                    *ids.entry(i).or_insert_with(|| {
                        let next = out.vertices.len() as u32;
                        out.vertices.push(m.vertices[i as usize]);
                        out.colors.push(m.colors[i as usize]);
                        next
                    })
                });
                out.triangles.push(tri);
            }
            let part = if index == 0 { name.clone() } else { format!("Island-{index}") };
            (part, out, (labels.clone(), tags))
        })
        .collect()
}

fn trunk(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n.is_empty()
        || ["torso", "hips", "pelvis", "root", "spine", "chest", "body", "trunk", "belly", "abdomen", "waist"]
            .iter()
            .any(|s| n.starts_with(s))
}

// Keep the anatomical names provided by Blender. If none mark the trunk,
// retain the dominant material/group as the central surface.
fn named(m: &SourceMesh, (names, mut tags): Labels) -> Option<Labels> {
    if tags.is_empty() {
        return None;
    }
    // Our GLB also binds small shoulder and hip collars to the adjacent
    // limb. Those weights are not separate legs or intentionally cut parts.
    let own_rig = names.iter().any(|n| n == "Spine.00") && names.iter().any(|n| n == "Spine.01");
    let mut sizes = vec![0usize; names.len()];
    for tag in &mut tags {
        let name = &names[*tag as usize];
        if trunk(name) || (own_rig && name.ends_with(".joint.0")) {
            *tag = 0;
        }
        sizes[*tag as usize] += 1;
    }
    if sizes[0] < (m.triangles.len() / 30).max(1) {
        let primary = sizes.iter().enumerate().max_by_key(|(_, n)| *n)?.0;
        for tag in &mut tags {
            if *tag as usize == primary {
                *tag = 0;
            }
        }
    }
    tags.iter().any(|&id| id != 0).then_some((names, tags))
}
/// With no groups, estimate broad regions from the same up/front convention
/// as the fitted cage. This is a starting selection, not bone recognition.
fn suggested(m: &SourceMesh) -> Option<Labels> {
    if m.triangles.len() < 24 {
        return None;
    }
    let (a, b) = bounds(m.vertices.iter().copied());
    let extent = (b - a).max(Vec3::splat(0.00001));
    let upright = extent.z <= extent.y * 1.06;
    let labels = ["body", "head", "left-forelimb", "right-forelimb", "left-hindlimb", "right-hindlimb", "tail", "base"];
    let center = (a + b) * 0.5;
    let mut left = false;
    let mut right = false;
    let mut middle = false;
    for &v in &m.vertices {
        let v = (Vec3::from_array(v) - center) / extent;
        if v.y < -0.34 {
            left |= v.x < -0.055;
            right |= v.x > 0.055;
            middle |= v.x.abs() < 0.036;
        }
    }
    let two_feet = left && right && !middle;
    let tags = m
        .triangles
        .iter()
        .map(|&tri| {
            let [u, v, w] = tri.map(|i| Vec3::from_array(m.vertices[i as usize]));
            let p = ((u + v + w) / 3. - a) / extent;
            let side = u32::from(p.x > 0.5);
            let reach = (p.x - 0.5).abs();
            if upright {
                if p.y > 0.755 {
                    1
                } else if p.y < 0.235 {
                    if two_feet {
                        4 + side
                    } else {
                        7
                    }
                } else if reach > 0.34 && p.y > 0.32 {
                    2 + side
                } else {
                    0
                }
            } else if p.y < 0.30 && two_feet {
                if p.z < 0.5 {
                    2 + side
                } else {
                    4 + side
                }
            } else if p.z < 0.215 {
                1
            } else if p.z > 0.815 {
                6
            } else if reach > 0.38 && p.y > 0.37 {
                2 + side
            } else {
                0
            }
        })
        .collect::<Vec<_>>();
    Some((labels.iter().map(|s| s.to_string()).collect(), tags))
}

/// Reorder faces into contiguous ranges. All groups share the original
/// indexed vertex pool. Degenerate selections with no movable interior
/// or excess groups safely stay on the central surface.
pub(super) fn group(m: &mut SourceMesh, labels: Labels, guess: bool, limit: usize) -> Vec<SurfaceRegion> {
    if limit == 0 {
        return vec![];
    }
    let Some((names, tags)) = named(m, labels).or_else(|| if guess { suggested(m) } else { None }) else {
        return vec![];
    };
    partition(m, &names, tags, limit).into_iter().map(|(_, region)| region).collect()
}

pub(super) fn partition(
    m: &mut SourceMesh,
    names: &[String],
    tags: Vec<u32>,
    limit: usize,
) -> Vec<(usize, SurfaceRegion)> {
    let mut groups = BTreeMap::<u32, Vec<[u32; 3]>>::new();
    let ids = points(m);
    let mut owners = vec![u32::MAX; m.vertices.len()];
    for (&tri, tag) in m.triangles.iter().zip(tags) {
        groups.entry(tag).or_default().push(tri);
        for i in tri {
            let owner = &mut owners[ids[i as usize]];
            if *owner == u32::MAX {
                *owner = tag;
            } else if *owner != tag {
                *owner = 0;
            }
        }
    }
    let Some(mut torso) = groups.remove(&0) else { return vec![] };
    let mut parts = groups.into_iter().collect::<Vec<_>>();
    parts.sort_by_key(|(_, tris)| std::cmp::Reverse(tris.len()));
    let mut selected = vec![];
    for (key, faces) in parts {
        let interior = faces.iter().flatten().filter(|&&i| owners[ids[i as usize]] == key);
        let (lo, hi) = bounds(interior.map(|&i| m.vertices[i as usize]));
        if selected.len() >= limit || !lo.is_finite() {
            torso.extend(faces);
            continue;
        }
        // Rotate from the seam (base of the ear or root of a horn).
        let (a, b) =
            bounds(faces.iter().flatten().filter(|&&i| owners[ids[i as usize]] == 0).map(|&i| m.vertices[i as usize]));
        let pivot = if a.is_finite() { (a + b) * 0.5 } else { (lo + hi) * 0.5 };
        // One interior vertex (a low-poly cone apex) is a movable region,
        // as long as it sits away from the seam.
        if (hi - lo).length_squared() < 1e-10 && (lo - pivot).length_squared() < 1e-10 {
            torso.extend(faces);
            continue;
        }
        let slug: String = names[key as usize]
            .to_ascii_lowercase()
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(*c, '-' | '_' | '.'))
            .take(42)
            .collect();
        let slug = if slug.is_empty() { "part".into() } else { slug };
        selected.push((key as usize, slug, faces, pivot.to_array()));
    }
    if selected.is_empty() {
        return vec![];
    }
    let mut out = vec![];
    for (i, (key, label, faces, pivot)) in selected.into_iter().enumerate() {
        out.push((
            key,
            SurfaceRegion {
                part_id: format!("region-{i}-{label}"),
                first: torso.len() as u32,
                count: faces.len() as u32,
                pivot,
            },
        ));
        torso.extend(faces);
    }
    debug_assert_eq!(torso.len(), m.triangles.len());
    m.triangles = torso;
    out
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::{loose, partition, MAX_ATTACHMENTS};
    use ferracotta_core::{bake_body_mesh, bake_regions, edit, topology, BrushKind, Stamp};

    fn strip() -> Object {
        let mut src =
            SourceMesh { vertices: vec![], triangles: vec![], colors: vec![], rest: vec![], contacts: vec![] };
        let mut classes = vec![];
        for j in 0..=10u32 {
            for i in 0..12u32 {
                let (s, c) = (i as f32 * std::f32::consts::TAU / 12.).sin_cos();
                src.vertices.push([c * 0.35, j as f32 * 0.2, s * 0.25]);
                src.colors.push([225, 172, 135]);
                if j != 0 {
                    let a = (j - 1) * 12 + i;
                    let b = (j - 1) * 12 + (i + 1) % 12;
                    src.triangles.extend([[a, a + 12, b], [b, a + 12, b + 12]]);
                    classes.extend([u32::from(j > 6); 2]);
                }
            }
        }
        ("Body".into(), src, (vec!["".into(), "Hood".into()], classes))
    }

    #[test]
    fn group_boundaries_agree_under_paint_morph_drag_and_rebinding() {
        let mut bp = fit("Banded", vec![strip()]).unwrap();
        assert_eq!(bp.attachments.len(), 1);
        assert!(bp.attachments[0].part_id.ends_with("hood"));
        let raw = bp.design.source.as_ref().unwrap();
        let rest = bake_body_mesh(&bp, default());
        assert_eq!(rest.indices.len(), raw.triangles.len() * 3);
        assert!(rest.positions.iter().zip(&raw.vertices).all(|(a, b)| math::distance(*a, *b) < 1e-5));
        let id = bp.attachments[0].id;
        let saved = PartBlueprint::selected("Hood", &bp, &bp.attachments[0]).unwrap();
        assert_eq!(saved.part.design.source.as_ref().unwrap().triangles.len(), 96);
        let edited=edit::apply(&bp,br#"{"version":1,"operations":[
            {"op":"part","target":"region-0-hood","scale":[1.21,0.9,1],"rotation":[0.1,0.1,0.08],"morph":[0.13,0.2,0.01],"pigment":[85,195,53]},
            {"op":"node","index":4,"radius":0.26}
        ]}"#,|_|unreachable!()).unwrap();
        assert_eq!(edited.parts.len(), 1);
        bp = edited.blueprint;
        if let AttachmentAnchor::Cage { offset, .. } = &mut bp.attachments[0].anchor {
            offset[0] += 0.22;
        }
        bp.design.paint.push(Stamp {
            target: None,
            kind: BrushKind::Color,
            angle: 0.,
            center: [0., 0.85, 0.],
            radius: 0.5,
            rgb: [150, 40, 90],
            strength: 0.4,
            bilateral: true,
        });
        let changed = bake_body_mesh(&bp, default());
        assert_ne!(changed.positions, rest.positions);
        let pieces = bake_regions(&bp).unwrap();
        assert_eq!(pieces.len(), 2);
        let body = &pieces[0].mesh;
        let hood = &pieces[1].mesh;
        assert_eq!(pieces[1].id, Some(id));
        let mut count = 0;
        for (i, p) in hood.positions.iter().enumerate() {
            if let Some(j) = body.positions.iter().position(|v| v == p) {
                count += 1;
                assert_eq!(hood.normals[i], body.normals[j]);
                assert_eq!(hood.colors[i], body.colors[j]);
                assert_eq!(hood.joint_indices[i], body.joint_indices[j]);
                assert_eq!(hood.joint_weights[i], body.joint_weights[j]);
            }
        }
        assert_eq!(count, 12);
        let mut broken = bp.clone();
        broken.design.regions[0].count = u32::MAX;
        assert!(broken.validate().is_err());
        assert!(bake_regions(&broken).is_none());
        let mut edited = bp.clone();
        edited.design.regions[0].pivot[0] += 0.1;
        assert_ne!(edited.visual_digest(), bp.visual_digest());
        assert_eq!(decode_card(&encode_card(&bp).unwrap()).unwrap(), bp);
        let copy = topology::duplicate(&mut bp, id, false).unwrap();
        assert!(bp.attachments.iter().find(|a| a.id == copy).unwrap().design.source.is_some());
        topology::delete(&mut bp, id);
        bp.validate().unwrap();
        let cut = bake_regions(&bp).unwrap();
        assert_eq!(cut.len(), 1);
        assert_eq!(cut[0].mesh.indices.len(), (12 * 12 + 12) * 3);
        assert!(ferracotta_core::export_glb(&bp).is_ok());
    }

    #[test]
    fn guesses_keep_every_face_and_loose_islands_can_move_independently() {
        let mut model = strip();
        model.2 = default();
        let bp = fit("Unlabelled", vec![model.clone()]).unwrap();
        assert!(bp.design.regions.len() >= 2);
        let count: usize = bake_regions(&bp).unwrap().iter().map(|p| p.mesh.indices.len() / 3).sum();
        assert_eq!(count, model.1.triangles.len());
        let mut island = model.1.clone();
        for v in &mut island.vertices {
            v[0] = v[0] * 0.3 + 1.2;
        }
        append_mesh(&mut model.1, island).unwrap();
        let bp = fit("Joined", vec![model]).unwrap();
        assert_eq!(bp.attachments.len(), 1);
        assert_eq!(bp.attachments[0].design.source.as_ref().unwrap().triangles.len(), count);
        assert!(bp.design.regions.is_empty());
    }

    fn empty() -> SourceMesh {
        SourceMesh { vertices: vec![], triangles: vec![], colors: vec![], rest: vec![], contacts: vec![] }
    }

    #[test]
    fn dense_eyeball_inside_body_does_not_steal_the_trunk_name() {
        let mut m = empty();
        // A sparse cube body: 8 vertices, 12 triangles.
        for i in 0..8u32 {
            let p = |bit: u32| if i & bit == 0 { -0.5 } else { 0.5 };
            m.vertices.push([p(1), p(2) + 0.5, p(4)]);
        }
        m.triangles.extend([
            [0, 1, 3],
            [0, 3, 2],
            [4, 7, 5],
            [4, 6, 7],
            [0, 5, 1],
            [0, 4, 5],
            [2, 3, 7],
            [2, 7, 6],
            [0, 2, 6],
            [0, 6, 4],
            [1, 5, 7],
            [1, 7, 3],
        ]);
        // A finely tessellated eye: 40 triangles, far smaller.
        let center = m.vertices.len() as u32;
        m.vertices.push([0.1, 0.8, -0.4]);
        for k in 0..40u32 {
            let (s, c) = (k as f32 * std::f32::consts::TAU / 40.).sin_cos();
            m.vertices.push([0.1 + c * 0.04, 0.8 + s * 0.04, -0.42]);
            m.triangles.push([center, center + 1 + k, center + 1 + (k + 1) % 40]);
        }
        m.colors = vec![[200; 3]; m.vertices.len()];
        let out = loose(("Body".into(), m, default()));
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].0, "Body");
        assert_eq!(out[0].1.triangles.len(), 12);
        assert_eq!(out[1].0, "Island-1");
        assert_eq!(out[1].1.triangles.len(), 40);
    }

    #[test]
    fn overflow_debris_joins_the_trunk_without_a_class() {
        let mut m = empty();
        let count = MAX_ATTACHMENTS + 3;
        for k in 0..count {
            let x = k as f32 * 2.;
            // The first island is the largest, so it is the trunk.
            let r = if k == 0 { 1.5 } else { 1. - k as f32 * 0.001 };
            let base = m.vertices.len() as u32;
            m.vertices.extend([[x, 0., 0.], [x + r, 0., 0.], [x, r, 0.]]);
            m.triangles.push([base, base + 1, base + 2]);
        }
        m.colors = vec![[200; 3]; m.vertices.len()];
        let classes = vec![1; count];
        let out = loose(("Body".into(), m, (vec!["".into(), "Hood".into()], classes)));
        assert_eq!(out.len(), MAX_ATTACHMENTS + 1);
        assert_eq!(out[0].0, "Body");
        assert_eq!(out[0].2 .1, vec![1, 0, 0]);
        assert!(out[1..].iter().all(|o| o.2 .1 == vec![1]));
    }

    #[test]
    fn a_single_interior_apex_still_forms_a_region() {
        let mut m = empty();
        for k in 0..6u32 {
            let (s, c) = (k as f32 * std::f32::consts::TAU / 6.).sin_cos();
            m.vertices.push([c * 0.3, 0., s * 0.3]);
        }
        m.vertices.push([0., -1., 0.]);
        m.vertices.push([0., 0.6, 0.]);
        let mut tags = vec![];
        for k in 0..6u32 {
            let next = (k + 1) % 6;
            m.triangles.push([6, next, k]);
            tags.push(0);
            m.triangles.push([7, k, next]);
            tags.push(1);
        }
        m.colors = vec![[200; 3]; m.vertices.len()];
        let names = vec!["".to_string(), "Horn".to_string()];
        let regions = partition(&mut m, &names, tags, MAX_ATTACHMENTS);
        assert_eq!(regions.len(), 1);
        let (key, region) = &regions[0];
        assert_eq!(*key, 1);
        assert_eq!((region.first, region.count), (6, 6));
        assert!(region.pivot[1].abs() < 1e-6, "pivot sits on the seam");
        assert_eq!(m.triangles.len(), 12);
    }

    #[test]
    #[ignore = "requires Blender"]
    fn welded_blend_keeps_intent_and_can_be_reused_without_the_source() {
        let dir = Temp::new().unwrap();
        let sample = dir.0.join("sample.blend");
        run(
            &executable().unwrap(),
            &dir.0,
            r#"
import bpy,sys
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_uv_sphere_add(segments=24,ring_count=18,location=(0,0,1))
o=bpy.context.active_object
o.name="Torso"
group=o.vertex_groups.new(name="Crest")
group.add([v.index for v in o.data.vertices if v.co.z>0.47],1.0,"REPLACE")
o.scale=(0.56,0.45,1.0)
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
"#,
            &[&sample],
        )
        .unwrap();
        let original = fs::read(&sample).unwrap();
        let lib = PartLibrary::new(&dir.0);
        let creature = lib.import_creature(&sample).unwrap();
        assert_eq!(creature.attachments.len(), 1);
        let a = &creature.attachments[0];
        assert!(a.part_id.ends_with("crest"));
        assert!(creature.design.region(a).is_some());
        let selection = PartBlueprint::selected("Top", &creature, a).unwrap();
        let full = lib.import_part(&sample).unwrap();
        assert!(
            full.part.design.source.as_ref().unwrap().vertices.len()
                > selection.part.design.source.as_ref().unwrap().vertices.len()
        );
        let keys = || {
            let mut keys = std::collections::BTreeSet::new();
            lib.visit(|item| {
                keys.insert(item.unwrap().key());
            })
            .unwrap();
            keys
        };
        let before = keys();
        assert!(before.contains(&full.key()) && before.contains(&selection.key()));
        assert!(before.len() >= 3);
        let again = lib.import_creature(&sample).unwrap();
        assert_eq!(again, creature);
        assert_eq!(before, keys());
        assert_eq!(original, fs::read(&sample).unwrap());
        fs::remove_file(&sample).unwrap();
        let retained = lib.open(&selection.key()).unwrap();
        let mut blank = CreatureBlueprint::preset_blank();
        topology::place(
            &mut blank,
            &retained.descriptor("mesh"),
            Some(&retained.part),
            retained.part.anchor.clone(),
            SymmetryMode::Single,
        )
        .unwrap();
        blank.validate().unwrap();
        assert_eq!(blank.attachments.last().unwrap().design.source, selection.part.design.source);
        for folder in ["Parts", "Sculptiary"] {
            let p = dir.0.join(folder);
            let files = fs::read_dir(&p).unwrap().collect::<Result<Vec<_>, _>>().unwrap();
            if folder == "Sculptiary" {
                assert_eq!(files.len(), 1);
                assert_eq!(super::super::files::read(&files[0].path()).unwrap(), creature);
            }
            for file in files {
                fs::remove_file(file.path()).unwrap();
            }
            fs::remove_dir(p).unwrap();
        }
    }
}
