//! Portable glTF 2.0 export. One skin, editable meshes, named bones, and
//! baked vertex pigments. No renderer, Blender installation or GPU required.
use crate::{
    math::*,
    mesher::{bake_attached_limb, bake_fixed_part, bake_jaw},
    *,
};
use serde_json::{json, Value};

const F32: u32 = 5126;
const U16: u32 = 5123;
const U32: u32 = 5125;
const ARRAY_BUFFER: u32 = 34962;
const ELEMENT_ARRAY_BUFFER: u32 = 34963;
const ALIGNED: [f32; 4] = [0., 0., 0., 1.];
type V = [f32; 3];

#[derive(Default)]
struct Buffers {
    data: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}
impl Buffers {
    fn indices(&mut self, indices: &[u32]) -> usize {
        // glTF reserves the largest value of each index format for primitive restart.
        if indices.iter().all(|&i| i < u32::from(u16::MAX)) {
            self.append(indices.len(), "SCALAR", U16, indices.iter().flat_map(|&i| (i as u16).to_le_bytes()))
        } else {
            self.append(indices.len(), "SCALAR", U32, indices.iter().flat_map(|i| i.to_le_bytes()))
        }
    }

    fn append(&mut self, count: usize, ty: &str, format: u32, bytes: impl Iterator<Item = u8>) -> usize {
        let offset = self.data.len();
        self.data.extend(bytes);
        let view = self.views.len();
        self.views.push(json!({"buffer":0,"byteOffset":offset,"byteLength":self.data.len()-offset}));
        while !self.data.len().is_multiple_of(4) {
            self.data.push(0);
        }
        let index = self.accessors.len();
        self.accessors.push(json!({"bufferView":view,"componentType":format,"count":count,"type":ty}));
        index
    }

    fn target(&mut self, accessor: usize, target: u32) {
        let view = self.accessors[accessor]["bufferView"].as_u64().unwrap() as usize;
        self.views[view]["target"] = json!(target);
    }
    fn floats<const N: usize>(&mut self, values: &[[f32; N]], ty: &str) -> usize {
        self.append(values.len(), ty, F32, values.iter().flatten().flat_map(|v| v.to_le_bytes()))
    }
    fn positions(&mut self, v: &[V]) -> usize {
        let i = self.floats(v, "VEC3");
        self.accessors[i]["min"] = json!(v.iter().copied().fold([f32::INFINITY; 3], min3));
        self.accessors[i]["max"] = json!(v.iter().copied().fold([f32::NEG_INFINITY; 3], max3));
        i
    }
}
#[derive(Default)]
struct Scene {
    bin: Buffers,
    bones: Vec<Value>,
    bind: Vec<V>,
    axes: Vec<[f32; 4]>,
    parents: Vec<Option<usize>>,
    pieces: Vec<Value>,
    materials: Vec<Value>,
    surface_mask: std::sync::Arc<Vec<Option<SurfaceTexture>>>,
    // Stop before encoding when the Studio requests editable bind geometry.
    capture: Option<(SourceMesh, rig::Rig)>,
}
fn linear(c: f32) -> f32 {
    let v = c.clamp(0., 1.);
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

impl Scene {
    fn parent_inverse(&self, i: usize) -> [f32; 4] {
        self.parents[i].map_or(ALIGNED, |p| inverse(self.axes[p]))
    }

    fn local_rotation(&self, i: usize, rotation: [f32; 4]) -> [f32; 4] {
        let parent = self.parent_inverse(i);
        if parent == ALIGNED && self.axes[i] == ALIGNED {
            rotation
        } else {
            quat_normalize(quat_mul(parent, quat_mul(rotation, self.axes[i])))
        }
    }

    fn joint(&mut self, name: String, point: V, parent: Option<usize>) -> usize {
        let index = self.bind.len();
        if let Some((_, rig)) = &mut self.capture {
            rig.bones.push(rig::Bone {
                name: name.clone(),
                parent: parent.map(|p| p as u16),
                position: point,
                axes: [0.; 3],
                flex: [0.; 3],
            });
        }
        let local = if let Some(parent) = parent {
            let node = &mut self.bones[parent];
            if !node["children"].is_array() {
                node["children"] = json!([]);
            }
            node["children"].as_array_mut().unwrap().push(json!(index));
            sub(point, self.bind[parent])
        } else {
            point
        };
        self.bones.push(json!({"name":name,"translation":local}));
        self.bind.push(point);
        self.axes.push(ALIGNED);
        self.parents.push(parent);
        index
    }
    fn piece(
        &mut self,
        name: &str,
        mut m: BakedMesh,
        map: &[usize],
        surface: SurfaceTexture,
        gloss: bool,
    ) -> Result<(), String> {
        if m.is_empty() {
            return Err(format!("{name} has no exportable triangles"));
        }
        if m.positions.iter().chain(m.normals.iter()).any(|v| !all_finite(*v)) {
            return Err(format!("Non-finite position in {name}"));
        }
        for n in &mut m.normals {
            *n = normalize_or(*n, [0., 1., 0.]);
        }
        for (joints, weights) in m.joint_indices.iter_mut().zip(&mut m.joint_weights) {
            if map.len() == 1 {
                *joints = [map[0] as u16, 0, 0, 0];
                *weights = [1., 0., 0., 0.];
                continue;
            }
            // A zero weight must never reference a stale joint. Merge duplicate
            // influences to keep glTF consumers and validation tools happy.
            for j in 0..4 {
                if weights[j] <= 0. {
                    joints[j] = 0;
                    continue;
                }
                let bone = *map.get(joints[j] as usize).ok_or_else(|| format!("Missing joint on {name}"))? as u16;
                if let Some(i) = (0..j).find(|&i| weights[i] > 0. && joints[i] == bone) {
                    weights[i] += weights[j];
                    weights[j] = 0.;
                    joints[j] = 0;
                } else {
                    joints[j] = bone;
                }
            }
            let sum = weights.iter().sum::<f32>();
            if sum <= 0. || !sum.is_finite() {
                return Err(format!("Missing weights on {name}"));
            }
            for w in weights {
                *w /= sum;
            }
        }
        if let Some((mesh, rig)) = &mut self.capture {
            if mesh.vertices.len() + m.positions.len() > MAX_SOURCE_VERTICES {
                return Err(format!("Binding the whole model exceeds {MAX_SOURCE_VERTICES} vertices. Bind the torso only or simplify the parts first."));
            }
            let start = mesh.vertices.len() as u32;
            mesh.vertices.extend(m.positions);
            if start > 0 {
                let finishes = std::sync::Arc::make_mut(&mut rig.surfaces);
                finishes.resize(start as usize, None);
                finishes.resize(mesh.vertices.len(), Some(surface));
            }
            mesh.colors.extend(m.colors.iter().map(|c| std::array::from_fn(|i| (c[i] * 255.).round() as u8)));
            mesh.triangles.extend(m.indices.as_chunks::<3>().0.iter().map(|t| t.map(|i| start + i)));
            std::sync::Arc::make_mut(&mut rig.skin).extend(
                m.joint_indices
                    .into_iter()
                    .zip(m.joint_weights)
                    .map(|(joints, weights)| rig::Weights { joints, weights }),
            );
            if !m.emission.is_empty() || !rig.emission.is_empty() {
                let emission = std::sync::Arc::make_mut(&mut rig.emission);
                emission.resize(start as usize, 0.);
                emission.extend(m.emission);
                emission.resize(mesh.vertices.len(), 0.);
            }
            return Ok(());
        }
        for c in &mut m.colors {
            *c = [linear(c[0]), linear(c[1]), linear(c[2]), 1.];
        }
        let b = &mut self.bin;
        let pos = b.positions(&m.positions);
        let norm = b.floats(&m.normals, "VEC3");
        let color = b.floats(&m.colors, "VEC4");
        let js = b.append(
            m.joint_indices.len(),
            "VEC4",
            U16,
            m.joint_indices.iter().flatten().flat_map(|j| j.to_le_bytes()),
        );
        let ws = b.floats(&m.joint_weights, "VEC4");
        for attribute in [pos, norm, color, js, ws] {
            b.target(attribute, ARRAY_BUFFER);
        }
        let rough = |surface| {
            if gloss {
                0.15
            } else {
                match surface {
                    SurfaceTexture::Metal => 0.31,
                    SurfaceTexture::Slime => 0.19,
                    SurfaceTexture::Crystal => 0.23,
                    SurfaceTexture::Chitin => 0.36,
                    SurfaceTexture::Scales => 0.51,
                    SurfaceTexture::Fur | SurfaceTexture::Woolly => 0.94,
                    _ => 0.67,
                }
            }
        };
        // glTF has no vertex emissive channel. Share every vertex accessor
        // and partition just the index stream so a kiln keeps a cold frame,
        // embers, fire and bright cores, even in a generic Blender import.
        let mut groups = std::collections::BTreeMap::<(SurfaceTexture, usize), Vec<u32>>::new();
        let finishes = std::mem::take(&mut self.surface_mask);
        for tri in m.indices.as_chunks::<3>().0 {
            let local = tri.map(|i| finishes.get(i as usize).copied().flatten().unwrap_or(surface));
            let material = if local[1] == local[2] { local[1] } else { local[0] };
            let band = if m.emission.is_empty() {
                0
            } else {
                let heat = tri.iter().map(|&i| m.emission[i as usize]).sum::<f32>() / 3.;
                [0.11, 1.54, 3.06].partition_point(|&k| heat >= k)
            };
            groups.entry((material, band)).or_default().extend_from_slice(tri);
        }
        let mut primitives = Vec::new();
        for ((surface, band), indices) in groups {
            let rough = rough(surface);
            let tris = b.indices(&indices);
            b.target(tris, ELEMENT_ARRAY_BUFFER);
            let index = self.materials.len();
            let heat = [[0., 0., 0.], [0.39, 0.041, 0.004], [1., 0.24, 0.007], [1., 0.67, 0.078]][band];
            let suffix = ["", " embers", " flame", " hot core"][band];
            self.materials.push(json!({"name":format!("{name} • {surface:?}{suffix}"),"doubleSided":true,
                "emissiveFactor":heat, "pbrMetallicRoughness":{"metallicFactor":if surface==SurfaceTexture::Metal{0.94}else{0.0},"roughnessFactor":rough}}));
            primitives.push(json!({"attributes":{"POSITION":pos,"NORMAL":norm,"COLOR_0":color,
                "JOINTS_0":js,"WEIGHTS_0":ws},"indices":tris,"material":index}));
        }
        self.pieces.push(json!({"name":name,"primitives":primitives}));
        Ok(())
    }

    fn encode(mut self, name: &str, clips: Vec<Value>) -> Result<Vec<u8>, String> {
        // glTF stores joint translations in the parent's frame. Build the
        // inverse bind from the same absolute axes used by the native palette.
        for (i, &axes) in self.axes.iter().enumerate() {
            let parent = self.parent_inverse(i);
            if parent != ALIGNED {
                let pivot = self.bind[self.parents[i].unwrap()];
                self.bones[i]["translation"] = json!(quat_rotate(parent, sub(self.bind[i], pivot)));
            }
            if axes != ALIGNED || parent != ALIGNED {
                self.bones[i]["rotation"] = json!(self.local_rotation(i, ALIGNED));
            }
        }
        let mut nodes = self.bones;
        // Ferracotta looks down -Z. Align the whole rig to +Z for glTF and
        // Blender's front view (-Y). Keep skinned meshes at scene level.
        let mut roots = vec![nodes.len()];
        nodes.push(json!({"name":"Ferracotta Orientation","rotation":[0.,1.,0.,0.],"children":[0]}));
        let joint_count = self.bind.len();
        for (i, mesh) in self.pieces.iter().enumerate() {
            roots.push(nodes.len());
            nodes.push(json!({"name":mesh["name"],"mesh":i,"skin":0}));
        }
        let ibm = self
            .bind
            .iter()
            .zip(self.axes)
            .map(|(&pivot, axes)| {
                let inv = inverse(axes);
                let [x, y, z] = quat_rotate(inv, [1., 0., 0.]);
                let [a, b, c] = quat_rotate(inv, [0., 1., 0.]);
                let [u, v, w] = quat_rotate(inv, [0., 0., 1.]);
                let [px, py, pz] = quat_rotate(inv, pivot);
                [x, y, z, 0., a, b, c, 0., u, v, w, 0., -px, -py, -pz, 1.]
            })
            .collect::<Vec<[f32; 16]>>();
        let inv = self.bin.floats(&ibm, "MAT4");
        let mut root = json!({"asset":{"version":"2.0","generator":"Ferracotta"},"scene":0,"scenes":[{"name":name,"nodes":roots}],
            "nodes":nodes,"meshes":self.pieces,"materials":self.materials,
            "skins":[{"name":"Ferracotta Rig","skeleton":0,"joints":(0..joint_count).collect::<Vec<_>>(),"inverseBindMatrices":inv}],
            "buffers":[{"byteLength":self.bin.data.len()}],"bufferViews":self.bin.views,"accessors":self.bin.accessors});
        if !clips.is_empty() {
            root["animations"] = Value::Array(clips);
        }
        let mut header = serde_json::to_vec(&root).map_err(|e| e.to_string())?;
        while !header.len().is_multiple_of(4) {
            header.push(b' ');
        }
        let len =
            u32::try_from(28 + header.len() + self.bin.data.len()).map_err(|_| "The model is too large for a GLB")?;
        let mut out = Vec::with_capacity(len as usize);
        out.extend(b"glTF");
        out.extend(2u32.to_le_bytes());
        out.extend(len.to_le_bytes());
        out.extend((header.len() as u32).to_le_bytes());
        out.extend(b"JSON");
        out.append(&mut header);
        out.extend((self.bin.data.len() as u32).to_le_bytes());
        out.extend(b"BIN\0");
        out.append(&mut self.bin.data);
        Ok(out)
    }
}

fn nearest(sdf: &SpineSdf, p: V) -> usize {
    let sample = sdf.sample(p);
    (usize::from(sample.primary_segment) + usize::from(sample.primary_t >= 0.5)).min(sdf.nodes().len() - 1)
}
fn at(part: &ModularAttachment, normal: V, mirror: bool, offset: V, point: V) -> V {
    let mut euler = part.rotation_xyz;
    if mirror {
        euler[1] *= -1.;
        euler[2] *= -1.;
    }
    let rot = quat_mul(part.frame_quat(normal), quat_from_euler_xyz(euler));
    add(point, quat_rotate(rot, mul_elem(offset, part.scale)))
}
fn mounted(mut m: BakedMesh, bp: &CreatureBlueprint, part: &ModularAttachment, p: V, n: V, mirror: bool) -> BakedMesh {
    part.design.deform(&mut m);
    if mirror {
        m = mirror_baked_mesh_x(&m);
    }
    if part.design.source.is_some() && bp.design.stamp_count() > 0 {
        bp.design.paint_target(&mut m, Some((part.id, mirror)));
    }
    let mut euler = part.rotation_xyz;
    if mirror {
        euler[1] *= -1.;
        euler[2] *= -1.;
    }
    let q = quat_mul(part.frame_quat(n), quat_from_euler_xyz(euler));
    for (pos, normal) in m.positions.iter_mut().zip(&mut m.normals) {
        *pos = add(p, quat_rotate(q, mul_elem(*pos, part.scale)));
        *normal = quat_rotate(q, mul_elem(*normal, part.scale.map(f32::recip)));
    }
    m
}

/// Export the supplied form as a rigged GLB. Colors include brush strokes.
/// Real-time shader fur, scene lighting and externally registered Bevy assets
/// are renderer-specific and are not embedded.
pub fn export_glb(bp: &CreatureBlueprint) -> Result<Vec<u8>, String> {
    let (scene, clips) = assemble(bp, false)?;
    scene.encode(&bp.name, clips)
}

pub(crate) fn capture(bp: &CreatureBlueprint) -> Result<(SourceMesh, rig::Rig), String> {
    let (scene, _) = assemble(bp, true)?;
    scene.capture.ok_or_else(|| "Could not capture this mesh".into())
}

fn assemble(bp: &CreatureBlueprint, capture: bool) -> Result<(Scene, Vec<Value>), String> {
    bp.validate().map_err(|e| e.to_string())?;
    let sdf = SpineSdf::from_blueprint(bp);
    let pose = solve_creature_pose(bp, AnimationActivity::Idle, 0., 0., 0.);
    if sdf.nodes().is_empty() {
        return Err("No spine to export".into());
    }
    let mut scene = Scene::default();
    if capture {
        scene.capture = Some((
            SourceMesh {
                vertices: vec![],
                triangles: vec![],
                colors: vec![],
                rest: sdf.nodes().to_vec(),
                contacts: vec![],
            },
            rig::Rig::default(),
        ));
    }
    let mut authored = vec![];
    let mut rest = vec![];
    let root = if let Some((rig, src)) = bp.design.rig.as_deref().zip(bp.design.source.as_deref()) {
        rest = rig.rest(src, sdf.nodes());
        authored.resize(rest.len(), 0);
        for j in rig.order()? {
            let bone = &rig.bones[j];
            authored[j] = scene.joint(bone.name.clone(), rest[j], bone.parent.map(|p| authored[p as usize]));
            scene.axes[authored[j]] = bone.basis();
        }
        authored[0]
    } else {
        scene.joint("Root".into(), [0.; 3], None)
    };
    let mut spine = Vec::new();
    if authored.is_empty() || !bp.attachments.is_empty() {
        let prefix = if authored.is_empty() { "Spine" } else { "Cage" };
        for (i, n) in sdf.nodes().iter().enumerate() {
            spine.push(scene.joint(
                format!("{prefix}.{i:02}"),
                n.position,
                Some(spine.last().copied().unwrap_or(root)),
            ));
        }
    }
    let mut body_map = spine.clone();
    let mut limb_bones = Vec::new();
    let mut shapes = Vec::new();
    for l in &pose.limbs {
        let part = bp.attachments.iter().find(|a| a.id == l.attachment_id).ok_or("Missing limb")?;
        let chain = part.limb_chain.as_ref().ok_or("Missing chain")?;
        let side = if l.mirrored { "L" } else { "R" };
        let name = format!("{}-{}.{}", part.part_id, part.id, side);
        let scale = part.scale.iter().sum::<f32>() / 3.;
        let coat = part.coat(&bp.coat);
        let (mesh, pivots) = bake_attached_limb(part, chain, &l.joints, l.mirrored, scale, &coat);
        let mut parent = spine[nearest(&sdf, l.joints[0])];
        let mut bones = Vec::new();
        for (i, p) in l.joints.iter().copied().chain(pivots.into_iter().flatten()).enumerate() {
            let label = if i >= l.joints.len() { "grip" } else { "joint" };
            parent = scene.joint(format!("{name}.{label}.{i}"), p, Some(parent));
            bones.push(parent);
        }
        body_map.push(bones[0]);
        if l.role == PartRole::LocomotionLimb {
            if let Some((_, rig)) = &mut scene.capture {
                rig.feet.push(bones[l.joints.len() - 1] as u16);
            }
        }
        shapes.push((name, mesh, coat.surface));
        limb_bones.push(bones);
    }
    if let Some(pieces) = crate::bake_regions(bp) {
        for piece in pieces {
            let a = bp.attachments.iter().find(|a| Some(a.id) == piece.id);
            let name = a.map_or("Body", |a| a.part_id.as_str());
            let finish = a.map_or(bp.coat.surface, |a| a.coat(&bp.coat).surface);
            scene.piece(name, piece.mesh, &spine, finish, false)?;
        }
    } else {
        let mut body = bake_body_mesh(bp, MeshConfig::HIGH_QUALITY);
        if bp.design.source.is_none() {
            sdf.bind_collars(&mut body);
        }
        let map = if authored.is_empty() { &body_map } else { &authored };
        if let Some(rig) = &bp.design.rig {
            scene.surface_mask = rig.surfaces.clone();
        }
        scene.piece("Body", body, map, bp.coat.surface, false)?;
    }
    for ((name, mesh, finish), bones) in shapes.into_iter().zip(&limb_bones) {
        scene.piece(&name, mesh, bones, finish, false)?;
    }
    let mut jaws = Vec::new();
    let mut part_pivots = std::collections::HashMap::<(u32, bool), usize>::new();
    let mut remaining: Vec<&ModularAttachment> =
        bp.attachments.iter().filter(|a| a.limb_chain.is_none() && bp.design.region(a).is_none()).collect();
    // Welded regions are already emitted with the body. Use their pivot
    // as the common origin for all children instead of each child's nearest bone.
    let mut emitted = std::collections::BTreeSet::new();
    for region in bp.attachments.iter().filter(|a| bp.design.region(a).is_some()) {
        if let Some(p) = sdf.resolve_anchor(&region.anchor, region.symmetry).first() {
            let pivot = scene.joint(
                format!("{}-{}.R", region.part_id, region.id),
                p.position,
                Some(spine[nearest(&sdf, p.position)]),
            );
            part_pivots.insert((region.id, false), pivot);
            emitted.insert(region.id);
        }
    }
    let mut ordered = Vec::with_capacity(remaining.len());
    while !remaining.is_empty() {
        let before = remaining.len();
        remaining.retain(|part| {
            let ready = match part.anchor {
                AttachmentAnchor::PartSurface { parent_attachment_id, .. } => emitted.contains(&parent_attachment_id),
                _ => true,
            };
            if ready {
                emitted.insert(part.id);
                ordered.push(*part);
                false
            } else {
                true
            }
        });
        if remaining.len() == before {
            ordered.append(&mut remaining);
        }
    }
    for part in ordered {
        let points: Vec<_> = match part.anchor {
            AttachmentAnchor::LimbJoint { parent_attachment_id, segment_index, .. } => {
                resolve_limb_joint_points(bp, &pose, &part.anchor, part.symmetry)
                    .into_iter()
                    .filter_map(|pt| {
                        let index = pose
                            .limbs
                            .iter()
                            .position(|l| l.attachment_id == parent_attachment_id && l.mirrored == pt.mirrored)
                            // A paired ornament on one tail has two sides but shares the parent chain.
                            .or_else(|| pose.limbs.iter().position(|l| l.attachment_id == parent_attachment_id))?;
                        Some((pt.position, pt.normal, pt.mirrored, limb_bones[index][segment_index as usize]))
                    })
                    .collect()
            }
            AttachmentAnchor::PartSurface { parent_attachment_id, .. } => {
                resolve_attachment_points(bp, &sdf, &pose, part)
                    .into_iter()
                    .map(|pt| {
                        let parent = part_pivots
                            .get(&(parent_attachment_id, pt.mirrored))
                            .or_else(|| part_pivots.get(&(parent_attachment_id, !pt.mirrored)))
                            .copied()
                            .unwrap_or_else(|| spine[nearest(&sdf, pt.position)]);
                        (pt.position, pt.normal, pt.mirrored, parent)
                    })
                    .collect()
            }
            _ => sdf
                .resolve_anchor_scaled(&part.anchor, part.symmetry, part.scale)
                .into_iter()
                .map(|pt| (pt.position, pt.normal, pt.mirrored, spine[nearest(&sdf, pt.position)]))
                .collect(),
        };
        let coat = part.coat(&bp.coat);
        for (p, n, mirror, parent) in points {
            let side = if mirror { "L" } else { "R" };
            let name = format!("{}-{}.{}", part.part_id, part.id, side);
            let pivot = scene.joint(name.clone(), p, Some(parent));
            part_pivots.insert((part.id, mirror), pivot);
            let m = if let Some(src) = &part.design.source {
                part.design.bake_sculpt(src, &coat, &bp.design.style)
            } else {
                bake_fixed_part(&part.part_id, part.role, &coat)
            };
            scene.piece(
                &name,
                mounted(m, bp, part, p, n, mirror),
                &[pivot],
                coat.surface,
                part.role == PartRole::VisionOrgan,
            )?;
            if let Some(jaw) = bake_jaw(&part.part_id, &coat).filter(|_| part.design.source.is_none()) {
                let hinge = at(part, n, mirror, [0., -0.028, 0.012], p);
                let j = scene.joint(format!("{name}.jaw"), hinge, Some(pivot));
                let axis = normalize_or(sub(at(part, n, mirror, [1., 0., 0.], p), p), [1., 0., 0.]);
                jaws.push((j, axis));
                scene.piece(&format!("Jaw-{name}"), mounted(jaw, bp, part, p, n, mirror), &[j], coat.surface, false)?;
            }
        }
    }
    let fit = bp
        .design
        .rig
        .as_ref()
        .zip(bp.design.source.as_ref())
        .map(|(rig, src)| rig.walk_fit(src, sdf.nodes()))
        .unwrap_or_default();
    let rig = Motion { spine: &spine, limbs: &limb_bones, jaws: &jaws, authored: &authored, rest: &rest, fit };
    let mut clips = Vec::new();
    for (name, activity, speed, duration) in [
        ("Walk", AnimationActivity::Moving, 1., std::f32::consts::TAU / 7.2),
        ("Greet", AnimationActivity::Signaling, 0., 2.4),
    ] {
        let period = bp.design.rig.as_ref().and_then(|r| {
            if activity == AnimationActivity::Moving {
                r.walk_duration()
            } else {
                r.greeting().map(|c| c.duration()).or_else(|| r.clips.iter().find(|c| !c.walk).map(|c| c.duration))
            }
        });
        if authored.is_empty() || !bp.attachments.is_empty() || period.is_some() {
            clips.push(rig.sample(&mut scene, bp, name, activity, speed, period.unwrap_or(duration)));
        }
    }
    if bp.design.rig.as_ref().is_some_and(|r| r.bones.iter().any(|b| b.flex != [0.; 3])) {
        clips.push(rig.sample(&mut scene, bp, "Flex", AnimationActivity::Interacting, 0., 1.));
    }
    if let Some(r) = &bp.design.rig {
        for clip in &r.animations {
            clips.push(encode_pose(&mut scene, &authored, clip));
        }
    }
    Ok((scene, clips))
}

// Keep every channel, including explicit rest rotations consumed by the game.
// Identical constant channels can refer to one glTF sampler. On a baked clock,
// two equal endpoints describe a stationary channel for its full duration.
struct Animation<'a> {
    times: &'a [[f32; 1]],
    baked: bool,
    clocks: [Option<usize>; 2],
    constants: std::collections::BTreeMap<Vec<u32>, usize>,
    samplers: Vec<Value>,
    channels: Vec<Value>,
}

impl<'a> Animation<'a> {
    fn new(times: &'a [[f32; 1]], baked: bool) -> Self {
        Self { times, baked, clocks: [None; 2], constants: Default::default(), samplers: vec![], channels: vec![] }
    }

    fn add<const N: usize>(&mut self, bin: &mut Buffers, node: usize, path: &str, keys: &[[f32; N]]) {
        debug_assert_eq!(self.times.len(), keys.len());
        let fixed = keys.iter().all(|key| key == &keys[0]);
        let constant = fixed.then(|| keys[0].map(f32::to_bits).to_vec());
        let sampler = if let Some(&id) = constant.as_ref().and_then(|k| self.constants.get(k)) {
            id
        } else {
            let short = fixed && self.baked && keys.len() > 2;
            let bounds = [self.times[0], self.times[self.times.len() - 1]];
            let input = *self.clocks[usize::from(short)].get_or_insert_with(|| {
                let clock = bin.floats(if short { &bounds } else { self.times }, "SCALAR");
                bin.accessors[clock]["min"] = json!(bounds[0]);
                bin.accessors[clock]["max"] = json!(bounds[1]);
                clock
            });
            let output = bin.floats(if short { &keys[..2] } else { keys }, if N == 3 { "VEC3" } else { "VEC4" });
            let id = self.samplers.len();
            self.samplers.push(json!({"input":input,"output":output,"interpolation":"LINEAR"}));
            if let Some(key) = constant {
                self.constants.insert(key, id);
            }
            id
        };
        self.channels.push(json!({"sampler":sampler,"target":{"node":node,"path":path}}));
    }

    fn finish(self, name: &str) -> Value {
        json!({"name":name,"samplers":self.samplers,"channels":self.channels})
    }
}

// Preserve the exact key times. Split long Euler arcs so glTF shortest-arc
// quaternion interpolation cannot reverse an artist's intended turn.
fn encode_pose(scene: &mut Scene, bones: &[usize], clip: &rig::PoseClip) -> Value {
    let mut times = vec![0.];
    let mut prior = clip.sample(0.);
    for key in &clip.keys {
        if key.time == 0. {
            continue;
        }
        let start = *times.last().unwrap();
        let delta =
            key.angles.iter().flatten().zip(prior.iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0., f32::max);
        let steps = ((delta / 12.).ceil() as usize).max(1);
        for i in 1..steps {
            let t = lerp(start, key.time, i as f32 / steps as f32);
            if t > *times.last().unwrap() && t < key.time {
                times.push(t);
            }
        }
        times.push(key.time);
        prior.clone_from(&key.angles);
    }
    if *times.last().unwrap() < clip.duration() {
        times.push(clip.duration());
    }
    let mut tracks = vec![Vec::<[f32; 4]>::new(); bones.len()];
    for &time in &times {
        for ((track, angle), &id) in tracks.iter_mut().zip(clip.sample(time)).zip(bones) {
            let delta = quat_from_euler_xyz(angle.map(f32::to_radians));
            let mut q = quat_normalize(quat_mul(scene.local_rotation(id, ALIGNED), delta));
            if track.last().is_some_and(|v| v.iter().zip(q).map(|(x, y)| x * y).sum::<f32>() < 0.) {
                q = q.map(|v| -v);
            }
            track.push(q);
        }
    }
    let times = times.into_iter().map(|t| [t]).collect::<Vec<_>>();
    let mut animation = Animation::new(&times, false);
    for (&node, track) in bones.iter().zip(&tracks) {
        animation.add(&mut scene.bin, node, "rotation", track);
    }
    animation.finish(&clip.name)
}

struct Motion<'a> {
    spine: &'a [usize],
    limbs: &'a [Vec<usize>],
    jaws: &'a [(usize, V)],
    authored: &'a [usize],
    rest: &'a [V],
    fit: rig::WalkFit,
}
fn inverse([x, y, z, w]: [f32; 4]) -> [f32; 4] {
    [-x, -y, -z, w]
}
impl Motion<'_> {
    fn sample(
        &self,
        scene: &mut Scene,
        bp: &CreatureBlueprint,
        name: &str,
        activity: AnimationActivity,
        speed: f32,
        duration: f32,
    ) -> Value {
        const STEPS: usize = 36;
        let times = (0..=STEPS).map(|i| [duration * i as f32 / STEPS as f32]).collect::<Vec<_>>();
        let mut positions = vec![Vec::<V>::new(); scene.bind.len()];
        let mut rotations = vec![Vec::<[f32; 4]>::new(); scene.bind.len()];
        for (frame, &[t]) in times.iter().enumerate() {
            // Close the loop exactly even on limbs using independent waves.
            let time = if frame == STEPS { 0. } else { t };
            let pose = solve_creature_pose(bp, activity, time, speed, 0.);
            if let Some(rig) = &bp.design.rig {
                let flex = if activity == AnimationActivity::Interacting { 1. - (time * 2. - 1.).abs() } else { 0. };
                for (p, &id) in rig.locals(self.rest, activity, time, flex, self.fit).iter().zip(self.authored) {
                    if id == 0 && activity != AnimationActivity::Interacting {
                        let rotation = quat_from_euler_xyz(pose.root_rotation_xyz);
                        positions[id].push(add(quat_rotate(rotation, p.translation), [0., pose.root_y_offset, 0.]));
                        rotations[id].push(quat_mul(rotation, p.rotation));
                    } else {
                        positions[id].push(p.translation);
                        rotations[id].push(p.rotation);
                    }
                }
            } else {
                positions[0].push([0., pose.root_y_offset, 0.]);
                rotations[0].push(quat_from_euler_xyz(pose.root_rotation_xyz));
            }
            let mut prev = scene.bind[0];
            for (&index, &p) in self.spine.iter().zip(&pose.spine_positions) {
                positions[index].push(sub(p, prev));
                prev = p;
            }
            for (limb, bones) in pose.limbs.iter().zip(self.limbs) {
                let parent = scene.parents[bones[0]].unwrap();
                let spine_index = self.spine.iter().position(|&b| b == parent).unwrap_or(0);
                let mut prev = pose.spine_positions[spine_index];
                let mut rotation = [0., 0., 0., 1.];
                for (j, &p) in limb.joints.iter().enumerate() {
                    let index = bones[j];
                    let next = if let Some(&tip) = limb.joints.get(j + 1) {
                        quat_from_rotation_arc(sub(scene.bind[bones[j + 1]], scene.bind[index]), sub(tip, p))
                    } else if limb.role == PartRole::LocomotionLimb {
                        [0., 0., 0., 1.]
                    } else {
                        rotation
                    };
                    positions[index].push(quat_rotate(inverse(rotation), sub(p, prev)));
                    rotations[index].push(quat_normalize(quat_mul(inverse(rotation), next)));
                    prev = p;
                    rotation = next;
                }
            }
            for &(index, axis) in self.jaws {
                let a = if activity == AnimationActivity::Signaling {
                    0.15 + 0.095 * (time * 13.).sin()
                } else {
                    0.04 + 0.023 * (time * 7.2).sin()
                };
                let [x, y, z] = scale(axis, a.sin());
                rotations[index].push([x, y, z, a.cos()]);
            }
        }
        if let Some((_, rig)) = &mut scene.capture {
            let mut tracks = Vec::new();
            for (i, (mut offsets, rotations)) in positions.into_iter().zip(rotations).enumerate().skip(1) {
                if offsets.is_empty() && rotations.is_empty() {
                    continue;
                }
                let local = scene.parents[i].map_or(scene.bind[i], |p| sub(scene.bind[i], scene.bind[p]));
                for p in &mut offsets {
                    *p = sub(*p, local);
                }
                tracks.push(rig::Track { bone: i as u16, offsets, rotations });
            }
            rig.clips.push(rig::Clip { walk: activity == AnimationActivity::Moving, duration, tracks });
            return Value::Null;
        }
        let mut animation = Animation::new(&times, true);
        for (i, keys) in positions.iter_mut().enumerate() {
            if !keys.is_empty() {
                let parent = scene.parent_inverse(i);
                if parent != ALIGNED {
                    for p in keys.iter_mut() {
                        *p = quat_rotate(parent, *p);
                    }
                }
                animation.add(&mut scene.bin, i, "translation", keys);
            }
        }
        for (i, keys) in rotations.iter_mut().enumerate() {
            if keys.is_empty() {
                continue;
            }
            for q in keys.iter_mut() {
                *q = scene.local_rotation(i, *q);
            }
            for j in 1..keys.len() {
                let dot: f32 = keys[j - 1].iter().zip(keys[j]).map(|(a, b)| *a * b).sum();
                if dot < 0. {
                    keys[j] = keys[j].map(|v| -v);
                }
            }
            animation.add(&mut scene.bin, i, "rotation", keys);
        }
        animation.finish(name)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_indices_stop_before_the_reserved_value() {
        let mut bin = Buffers::default();
        for (last, format, bytes) in [(65534, U16, 6), (65535, U32, 12), (70000, U32, 12)] {
            let index = bin.indices(&[0, 1, last]);
            assert_eq!(bin.accessors[index]["componentType"], format);
            assert_eq!(bin.views[index]["byteLength"], bytes);
        }
    }

    #[test]
    fn stationary_bends_share_a_sampler_and_retain_their_channel() {
        let times = [[0.], [0.125], [1.]];
        for baked in [false, true] {
            let mut bin = Buffers::default();
            let mut motion = Animation::new(&times, baked);
            for i in 0..3 {
                motion.add(&mut bin, i, "rotation", &[ALIGNED; 3]);
            }
            motion.add(&mut bin, 3, "rotation", &[ALIGNED, [1., 0., 0., 0.], ALIGNED]);
            let clip = motion.finish("Bend");
            assert_eq!(clip["channels"].as_array().unwrap().len(), 4);
            assert_eq!(clip["samplers"].as_array().unwrap().len(), 2);
            for (i, c) in clip["channels"].as_array().unwrap().iter().enumerate() {
                assert_eq!(c["target"]["node"], i);
                assert_eq!(c["sampler"], usize::from(i == 3));
                let s = &clip["samplers"][usize::from(i == 3)];
                for name in ["input", "output"] {
                    let id = s[name].as_u64().unwrap() as usize;
                    assert_eq!(bin.accessors[id]["count"], if baked && i < 3 { 2 } else { 3 });
                }
                assert_eq!(bin.accessors[s["input"].as_u64().unwrap() as usize]["max"], json!([1.]));
            }
        }
    }

    #[test]
    fn kiln_exports_shared_skinned_geometry_with_dark_masonry_and_glowing_fire() {
        let data = export_glb(&CreatureBlueprint::default()).unwrap();
        let len = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
        let doc: Value = serde_json::from_slice(&data[20..20 + len]).unwrap();
        let kiln = doc["meshes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["name"].as_str().unwrap().starts_with("shell-kiln"))
            .unwrap();
        let primitives = kiln["primitives"].as_array().unwrap();
        assert_eq!(primitives.len(), 4);
        for (i, p) in primitives.iter().enumerate() {
            let mat = &doc["materials"][p["material"].as_u64().unwrap() as usize];
            assert_eq!(mat["emissiveFactor"][0].as_f64().unwrap() > 0., i != 0);
            assert_eq!(p["attributes"], primitives[0]["attributes"]);
        }
    }
    #[test]
    fn both_sides_of_a_tail_ornament_are_bound_to_the_single_chain() {
        let mut bp = CreatureBlueprint::preset_biped();
        let tail = bp.attachments.iter().find(|a| a.role == PartRole::Tail).unwrap().id;
        let mut ornament = bp.attachments.iter().find(|a| a.role == PartRole::VisionOrgan).unwrap().clone();
        ornament.id = bp.next_attachment_id();
        ornament.symmetry = SymmetryMode::BilateralX;
        ornament.anchor = AttachmentAnchor::LimbJoint {
            parent_attachment_id: tail,
            segment_index: 1,
            t: 0.4,
            radial_dir: [1., 0., 0.],
            parent_mirrored: false,
        };
        let prefix = format!("{}-{}.", ornament.part_id, ornament.id);
        bp.attachments.push(ornament);
        let data = export_glb(&bp).unwrap();
        let len = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&data[20..20 + len]).unwrap();
        let names: Vec<_> = header["meshes"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|m| m["name"].as_str()?.strip_prefix(&prefix))
            .collect();
        assert_eq!(names, ["R", "L"]);
    }
    #[test]
    fn exporter_includes_real_joint_weights_and_bounded_buffer_views() {
        for bp in [
            CreatureBlueprint::preset_kilnivore(),
            CreatureBlueprint::preset_biped(),
            CreatureBlueprint::preset_quadruped(),
            CreatureBlueprint::preset_serpent(),
            CreatureBlueprint::preset_blank(),
            CreatureBlueprint::preset_glider(),
        ] {
            let data = export_glb(&bp).unwrap();
            assert_eq!(&data[..4], b"glTF");
            let read = |i| u32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as usize;
            assert_eq!(read(8), data.len());
            let header: Value = serde_json::from_slice(&data[20..20 + read(12)]).unwrap();
            let payload = 28 + read(12);
            let joints = header["skins"][0]["joints"].as_array().unwrap().len();
            assert!(joints > 2);
            assert_eq!(header["animations"].as_array().unwrap().len(), 2);
            for v in header["bufferViews"].as_array().unwrap() {
                assert!(
                    v["byteOffset"].as_u64().unwrap() + v["byteLength"].as_u64().unwrap()
                        <= (data.len() - payload) as u64
                );
            }
            for mesh in header["meshes"].as_array().unwrap() {
                let attrib = &mesh["primitives"][0]["attributes"];
                let bytes = |name: &str| {
                    let a = &header["accessors"][attrib[name].as_u64().unwrap() as usize];
                    let v = &header["bufferViews"][a["bufferView"].as_u64().unwrap() as usize];
                    let start = payload + v["byteOffset"].as_u64().unwrap() as usize;
                    &data[start..start + v["byteLength"].as_u64().unwrap() as usize]
                };
                for &j in bytes("JOINTS_0").as_chunks::<2>().0 {
                    assert!((u16::from_le_bytes(j) as usize) < joints);
                }
                for weights in bytes("WEIGHTS_0").as_chunks::<16>().0 {
                    let total: f32 = weights.as_chunks::<4>().0.iter().map(|&w| f32::from_le_bytes(w)).sum();
                    assert!((total - 1.).abs() < 1e-4);
                }
                assert_eq!(bytes("COLOR_0").len(), bytes("WEIGHTS_0").len());
            }
        }
    }
}
