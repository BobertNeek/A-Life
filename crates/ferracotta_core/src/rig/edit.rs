//! Both the mouse tools and .fedit interpreter submit these commands.
use super::*;
use crate::{BodyCore, BodyDesign, CoatAppearance, CoatPattern, CreatureBlueprint, SurfaceTexture};
use serde_json::{json, Value};
use std::sync::Arc;
mod bridge;
mod fuse;
mod mesh;
pub use mesh::{piece_mask, selection as brush_selection};
mod reduce;
mod spatial;
fn unit_scale() -> V {
    [1.; 3]
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mask {
    Bone(String),
    Shell(usize),
    Brush,
    All,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Primitive {
    Box,
    Ball,
    Rod,
    Ring,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Change {
    Bind {
        #[serde(default)]
        body_only: bool,
    },
    New {
        shape: Primitive,
    },
    Shape {
        shape: Primitive,
        bone: String,
        #[serde(default)]
        replace: bool,
        center: V,
        size: f32,
        #[serde(default = "unit_scale")]
        scale: V,
        #[serde(default)]
        rotation: V,
    },
    Reshape {
        vertex: usize,
        #[serde(default)]
        offset: V,
        #[serde(default = "unit_scale")]
        scale: V,
        #[serde(default)]
        rotation: V,
        #[serde(default)]
        fit: bool,
    },
    Fuse {
        detail: u16,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        pieces: Vec<usize>,
        #[serde(default)]
        smooth: f32,
    },
    Add {
        name: String,
        parent: String,
        position: V,
        #[serde(default = "brush")]
        radius: f32,
        #[serde(default)]
        grow: bool,
        #[serde(default)]
        weld: bool,
    },
    Move {
        bone: String,
        position: V,
        #[serde(default = "carry_branch")]
        carry: bool,
    },
    Parent {
        bone: String,
        parent: String,
    },
    Rename {
        bone: String,
        name: String,
    },
    Remove {
        bone: String,
    },
    Orient {
        bone: String,
        degrees: V,
    },
    Flex {
        bone: String,
        degrees: V,
    },
    Sculpt {
        vertex: usize,
        delta: V,
        #[serde(default)]
        radius: f32,
    },
    Smooth {
        vertex: usize,
        strength: f32,
        #[serde(default)]
        radius: f32,
    },
    Weight {
        vertex: usize,
        bone: String,
        value: f32,
        #[serde(default)]
        radius: f32,
    },
    WeightPiece {
        vertex: usize,
        bone: String,
        value: f32,
    },
    Soften {
        vertex: usize,
        passes: u8,
        #[serde(default)]
        radius: Option<f32>,
    },
    Reduce {
        fraction: f32,
    },
    Finish {
        mask: Mask,
        #[serde(default)]
        vertex: Option<usize>,
        #[serde(default)]
        radius: Option<f32>,
        #[serde(default)]
        surface: Option<SurfaceTexture>,
        #[serde(default)]
        rgb: Option<[u8; 3]>,
        #[serde(default = "full")]
        strength: f32,
    },
    Key {
        name: String,
        time: f32,
    },
    Recall {
        name: String,
        time: f32,
    },
    Hold {
        name: String,
        bone: String,
        #[serde(default)]
        branch: bool,
    },
    Eyelids {
        name: Option<String>,
    },
    Walk {
        name: Option<String>,
    },
    Greet {
        name: Option<String>,
    },
    DeleteKey {
        name: String,
        time: f32,
    },
    Split {
        face: usize,
    },
    Extrude {
        face: usize,
        distance: f32,
    },
}
fn full() -> f32 {
    1.
}
fn brush() -> f32 {
    0.18
}

fn carry_branch() -> bool {
    true
}

pub fn guide() -> Value {
    json!({
        "format":{"op":"rig","edit":{"op":"bind"}},
        "space":"Bind coordinates in metres, Y up. All vertex and triangle IDs are zero based. Use the current form's source.vertices and source.triangles. A radius of zero targets one vertex.",
        "max_bones": MAX_BONES,
        "shapes":["box","ball","rod","ring"],
        "edit":{
            "bind":"body_only? false captures the whole form and Walk/Greet. True keeps procedural attachments separate.",
            "new":"shape. Replace this form with one primitive and a Root joint.",
            "shape":"shape, bone, center [x,y,z], size 0.01..2 m, optional scale [x,y,z] 0.05..8 and rotation [x,y,z] in degrees ±180. replace? true starts new clay on the existing skeleton, preserving motion but clearing the old surface and skin.",
            "reshape":"vertex on the connected piece. Optional offset [x,y,z] in metres, scale [x,y,z] 0.05..8 and rotation [x,y,z] in degrees ±180 around its bounds centre. Pivots stay fixed. fit? true drapes a thin piece over the nearest other surface and copies its joint weights.",
            "fuse":"detail 24..192 samples along the longest side, smooth? 0..1. Optional pieces: one vertex ID per connected piece to fuse. Omit for the whole form. Transfers joint weights and paint. Small features may disappear. Reinspect point and face IDs.",
            "reduce":"fraction 0.05..0.95 of triangles to retain. Seams and the outermost points of each joint at rest and full Flex are protected. Reinspect vertex IDs afterwards.",
            "finish":"mask is brush, all, {bone: name} or {shell: vertex}. Optional vertex and radius 0..2 limit paint to a brush. Set surface, rgb [r,g,b] or both. Neither resets the material. Strength 0..1 blends pigment.",
            "key":"name, time (0..60 seconds). Store current Flex angles as a pose key. Repeat with another time or name.",
            "recall":"name, time. Sample a clip into editable Flex angles.",
            "hold":"name, bone, optional branch (default false). Keep the current local bend throughout this clip. Branch includes all descendants. Other joints retain their motion.",
            "eyelids":"name of one saved open-to-closed clip, or null to clear. A single key is the closed pose. With multiple keys, the change from time zero is layered over motion during a blink or sleep.",
            "walk":"name of a saved clip to loop during locomotion, or null to restore the original walk. Match the first and last pose for a continuous stride. Each clip can have one role.",
            "greet":"name of a saved clip to play while signaling, or null to restore the original greeting. A clip can drive one of walking, blinking or greeting.",
            "delete_key":"name, time. Removing the last key removes the clip.",
            "add":"name, parent, position [x,y,z], radius? 0..2 (default 0.18), grow? false, weld? false bridges the growth into the parent mesh when enabled. Transfer local parent influence or grow a tapered segment.",
            "move":"bone, position [x,y,z] in rest space, carry? true moves descendants and weighted clay. False changes just the pivot.",
            "parent":"bone, parent. Keep rest positions.",
            "rename":"bone, name",
            "remove":"bone. Children and weights return to its parent.",
            "orient":"bone, degrees [x,y,z] in ±180. Turn this joint's local axes in the resting mesh. Changes how bends and keys move the clay without moving the pivot.",
            "flex":"bone, degrees [x,y,z] about the joint axes in ±180 at full grip",
            "sculpt":"vertex, delta [x,y,z], radius? 0..2",
            "smooth":"vertex, strength 0..1, radius? 0..2",
            "weight":"vertex, bone, value 0..1, radius? 0..2. Pin this influence, rebalance the others.",
            "weight_piece":"vertex, bone, value 0..1. Set this influence uniformly across one connected piece, including its back. Separate surfaces stay unchanged.",
            "soften":"vertex, passes 1..96, radius? 0..2. Blend joint weights along the clay. Omit radius for the connected piece, use 0 for just this vertex.",
            "split":"face. Split into three triangles at their shared centroid.",
            "extrude":"face, distance ±2 along its normal"
        }
    })
}

/// Apply one undoable edit. Invalid inputs never partly change a working copy.
pub fn apply(form: &mut CreatureBlueprint, change: &Change) -> Result<(), String> {
    apply_stroke(form, change, &[])
}

/// Paint intermediate surface hits followed by the brush's final vertex.
/// This is a batch of ordinary dabs with one copy, validation and undo boundary.
pub fn apply_stroke(form: &mut CreatureBlueprint, change: &Change, via: &[usize]) -> Result<(), String> {
    if !via.is_empty() && !matches!(change, Change::Weight { .. } | Change::Finish { vertex: Some(_), .. }) {
        return Err("A brush path needs a weight or finish brush".into());
    }
    form.validate().map_err(|e| e.to_string())?;
    let mut work = form.clone();
    apply_path(&mut work, change, via)?;
    *form = work;
    Ok(())
}

/// The surrounding transaction owns a validated working copy and discards
/// it on the first error. A keyframed gait may update hundreds of angles.
/// Those two edits check their name and range in place and leave geometry,
/// skin, hierarchy, clips and the other forms unchanged.
pub(crate) fn apply_to_validated(work: &mut CreatureBlueprint, change: &Change) -> Result<(), String> {
    apply_path(work, change, &[])
}

fn apply_path(work: &mut CreatureBlueprint, change: &Change, via: &[usize]) -> Result<(), String> {
    apply_inner(work, change, via)?;
    if matches!(change, Change::Flex { .. } | Change::Orient { .. }) {
        return Ok(());
    }
    if let Err(error) = work.validate() {
        if let Some((r, s)) = work.design.rig.as_deref().zip(work.design.source.as_deref()) {
            r.validate(s)?;
        }
        return Err(error.to_string());
    }
    Ok(())
}

fn apply_inner(bp: &mut CreatureBlueprint, change: &Change, via: &[usize]) -> Result<(), String> {
    use Change::*;
    match *change {
        Bind { body_only } => return bind(bp, body_only),
        New { shape } => return new_shape(bp, shape),
        _ => {}
    }
    let src = bp.design.source.as_mut().ok_or("Bind the form or start a new rig first")?;
    let rig = bp.design.rig.as_mut().ok_or("Bind the form or start a new rig first")?;
    match change {
        Bind { .. } | New { .. } => unreachable!(),
        Reduce { fraction } => reduce::reduce(Arc::make_mut(src), Arc::make_mut(rig), *fraction)?,
        Fuse { detail, smooth, pieces } => {
            fuse::join(Arc::make_mut(src), Arc::make_mut(rig), *detail, *smooth, pieces)?
        }
        Reshape { vertex, offset, scale: stretch, rotation, fit } => {
            let selection = mesh::shell(src, *vertex)?;
            let (lo, hi) =
                fuse::bounds(src.vertices.iter().zip(&selection).filter_map(|(&p, &keep)| keep.then_some(p)));
            let center = scale(add(lo, hi), 0.5);
            let turn = shape_rotation(*stretch, *rotation)?;
            let src = Arc::make_mut(src);
            for (v, &keep) in src.vertices.iter_mut().zip(&selection) {
                if keep {
                    *v = add(add(center, *offset), quat_rotate(turn, mul_elem(sub(*v, center), *stretch)));
                    if !all_finite(*v) {
                        return Err("Choose a finite position for this piece".into());
                    }
                }
            }
            if *fit {
                fuse::fit(src, Arc::make_mut(rig), &selection)?;
            }
        }
        Finish { mask, vertex, radius, surface, rgb, strength } => {
            return mesh::finish(
                Arc::make_mut(src),
                Arc::make_mut(rig),
                mask,
                *vertex,
                *radius,
                *surface,
                *rgb,
                *strength,
                via,
            )
        }
        Key { name, time } | DeleteKey { name, time } => {
            return Arc::make_mut(rig).key(name, *time, matches!(change, DeleteKey { .. }))
        }
        Recall { name, time } => return Arc::make_mut(rig).apply_pose(name, *time),
        Hold { name, bone, branch } => return Arc::make_mut(rig).hold(name, bone, *branch),
        Eyelids { name } | Walk { name } | Greet { name } => {
            if name.as_ref().is_some_and(|name| !rig.animations.iter().any(|c| &c.name == name)) {
                return Err("Select a saved clip first".into());
            }
            for c in &mut Arc::make_mut(rig).animations {
                let selected = name.as_ref() == Some(&c.name);
                // Clear this role on its old clip and any previous role of
                // the selected clip. Leave unrelated assignments untouched.
                let roles = [
                    (&mut c.walk, matches!(change, Walk { .. })),
                    (&mut c.eyelids, matches!(change, Eyelids { .. })),
                    (&mut c.greet, matches!(change, Greet { .. })),
                ];
                for (flag, assigned) in roles {
                    if selected || assigned {
                        *flag = selected && assigned;
                    }
                }
            }
            return Ok(());
        }
        Shape { shape, bone, replace, center, size, scale: stretch, rotation } => {
            let turn = shape_rotation(*stretch, *rotation)?;
            let id = rig.index(bone)? as u16;
            if *replace {
                *src = Arc::new(SourceMesh {
                    rest: src.rest.clone(),
                    vertices: Vec::new(),
                    triangles: Vec::new(),
                    colors: Vec::new(),
                    contacts: Vec::new(),
                });
                let r = Arc::make_mut(rig);
                r.skin = Arc::default();
                r.surfaces = Arc::default();
                r.emission = Arc::default();
            }
            let first = src.vertices.len();
            mesh::primitive(Arc::make_mut(src), Arc::make_mut(rig), *shape, id, *center, *size)?;
            for p in &mut Arc::make_mut(src).vertices[first..] {
                *p = add(*center, quat_rotate(turn, mul_elem(sub(*p, *center), *stretch)));
            }
        }
        Add { name, parent, position, radius, grow, weld } => {
            if *weld && !grow {
                return Err("Weld requires grow".into());
            }
            let r = Arc::make_mut(rig);
            let parent = r.index(parent)? as u16;
            let id = r.bones.len() as u16;
            if r.bones.len() >= MAX_BONES {
                return Err(format!("Use at most {MAX_BONES} bones"));
            }
            if !(0.0..=2.).contains(radius) || !all_finite(*position) {
                return Err("Use a finite pivot and radius from 0 to 2 m".into());
            }
            r.bones.push(Bone {
                name: name.clone(),
                parent: Some(parent),
                position: *position,
                axes: [0.; 3],
                flex: [0.; 3],
            });
            for key in r.animations.iter_mut().flat_map(|c| &mut c.keys) {
                key.angles.push([0.; 3]);
            }
            if *weld {
                bridge::join(Arc::make_mut(src), r, parent, id, *radius)?;
            } else if *grow {
                mesh::branch(Arc::make_mut(src), r, parent, id, *radius)?;
            } else if *radius > 0. {
                mesh::auto_weight(src, r, parent, id, *radius);
            }
        }
        Move { bone, position, carry } => {
            let i = rig.index(bone)?;
            let r = Arc::make_mut(rig);
            if *carry {
                let delta = sub(*position, r.bones[i].position);
                let follows = r.branch_mask(i)?;
                for (node, &selected) in r.bones.iter_mut().zip(&follows) {
                    if selected {
                        node.position = add(node.position, delta);
                    }
                }
                for (point, skin) in Arc::make_mut(src).vertices.iter_mut().zip(r.skin.iter()) {
                    let weight = skin.iter().filter(|(k, _)| follows[*k as usize]).map(|(_, w)| w).sum::<f32>();
                    *point = add(*point, scale(delta, weight));
                }
            }
            r.bones[i].position = *position;
        }
        Parent { bone, parent } => {
            let i = rig.index(bone)?;
            if i == 0 {
                return Err("The root needs to stay at the top of the tree".into());
            }
            let p = rig.index(parent)? as u16;
            let r = Arc::make_mut(rig);
            if r.bones[i].parent != Some(p) {
                r.bones[i].parent = Some(p);
                // The old local animation is relative to a different parent.
                for c in &mut r.clips {
                    c.tracks.retain(|t| t.bone as usize != i);
                }
            }
        }
        Rename { bone, name } => {
            let i = rig.index(bone)?;
            Arc::make_mut(rig).bones[i].name = name.clone();
        }
        Remove { bone } => {
            let i = rig.index(bone)?;
            let r = Arc::make_mut(rig);
            let p = r.bones[i].parent.ok_or("Cannot remove the root")?;
            let remap = |j: u16| {
                let j = if j as usize == i { p } else { j };
                j - u16::from(j as usize > i)
            };
            for v in Arc::make_mut(&mut r.skin) {
                *v = Weights::combine(v.iter().map(|(j, w)| (remap(j), w)));
            }
            r.feet.retain(|&j| j as usize != i);
            for j in &mut r.feet {
                *j = remap(*j);
            }
            for clip in &mut r.clips {
                clip.tracks.retain(|t| t.bone as usize != i && r.bones[t.bone as usize].parent != Some(i as u16));
                for t in &mut clip.tracks {
                    t.bone = remap(t.bone);
                }
            }
            for key in r.animations.iter_mut().flat_map(|c| &mut c.keys) {
                key.angles.remove(i);
            }
            r.bones.remove(i);
            for b in &mut r.bones {
                b.parent = b.parent.map(remap);
            }
        }
        Orient { bone, degrees } | Flex { bone, degrees } => {
            let i = rig.index(bone)?;
            if degrees.iter().any(|d| !(-180.0..=180.).contains(d)) {
                return Err(format!("{bone} is outside the ±180° bend range"));
            }
            let target = &mut Arc::make_mut(rig).bones[i];
            if matches!(change, Orient { .. }) {
                target.axes = *degrees;
            } else {
                target.flex = *degrees;
            }
        }
        Soften { vertex, passes, radius } => {
            return mesh::soften(src, Arc::make_mut(rig), *vertex, *passes, *radius);
        }
        Weight { bone, vertex, value, .. } | WeightPiece { bone, vertex, value } => {
            if !(0.0..=1.).contains(value) {
                return Err("Use influence between 0 and 1".into());
            }
            let i = rig.index(bone)? as u16;
            let fallback = rig.bones[i as usize].parent.unwrap_or(1);
            let r = Arc::make_mut(rig);
            if r.bones.len() == 1 && *value != 1. {
                return Err("Add a child joint before reducing the root influence".into());
            }
            let skin = Arc::make_mut(&mut r.skin);
            if let Weight { radius, .. } = change {
                mesh::paint(&src.vertices, &src.triangles, *vertex, *radius, via, |v, t| {
                    let w = &mut skin[v];
                    w.paint(i, fallback, lerp(w.influence(i), *value, t));
                })?;
            } else {
                for (w, included) in skin.iter_mut().zip(mesh::shell(src, *vertex)?) {
                    if included {
                        w.paint(i, fallback, *value);
                    }
                }
            }
            return Ok(());
        }
        Sculpt { vertex, delta, radius } => {
            if !all_finite(*delta) {
                return Err("Use a finite move".into());
            }
            let s = Arc::make_mut(src);
            for (v, t) in mesh::selection(s, *vertex, *radius)? {
                s.vertices[v] = add(s.vertices[v], scale(*delta, t));
            }
        }
        Smooth { vertex, strength, radius } => {
            mesh::smooth(Arc::make_mut(src), *vertex, *strength, *radius)?;
        }
        Split { face } => mesh::split(Arc::make_mut(src), Arc::make_mut(rig), *face)?,
        Extrude { face, distance } => mesh::extrude(Arc::make_mut(src), Arc::make_mut(rig), *face, *distance)?,
    }
    if matches!(
        change,
        Shape { .. }
            | Reshape { .. }
            | Fuse { .. }
            | Add { grow: true, .. }
            | Move { carry: true, .. }
            | Reduce { .. }
            | Sculpt { .. }
            | Smooth { .. }
            | Split { .. }
            | Extrude { .. }
    ) {
        Arc::make_mut(src).fit_contacts();
    }
    Ok(())
}

fn bind(bp: &mut CreatureBlueprint, body_only: bool) -> Result<(), String> {
    if bp.design.rig.is_some() {
        return Err("This form is already bound".into());
    }
    if body_only && !bp.design.regions.is_empty() {
        return Err("Bind the whole form to keep its welded regions".into());
    }
    let mut input = bp.clone();
    input.variants = None;
    if body_only {
        input.attachments.clear();
    }
    let (mut source, mut rig) = crate::glb::capture(&input)?;
    if !rig.surfaces.is_empty() {
        let surfaces = Arc::make_mut(&mut rig.surfaces);
        for f in surfaces.iter_mut() {
            if *f == Some(input.coat.surface) {
                *f = None;
            }
        }
        if surfaces.iter().all(Option::is_none) {
            surfaces.clear();
        }
    }
    rig.procedural = input.design.source.is_none() && matches!(input.core, BodyCore::SdfSpine { .. });
    if !body_only {
        bp.attachments.clear();
    }
    source.fit_contacts();
    let surface = bp.coat.surface;
    let fur = bp.coat.fur_fluff;
    install(bp, source, rig, surface);
    bp.coat.fur_fluff = fur;
    Ok(())
}

fn shape_rotation(stretch: V, rotation: V) -> Result<Q, String> {
    if !stretch.iter().all(|x| (0.05..=8.).contains(x)) || !rotation.iter().all(|x| (-180.0..=180.).contains(x)) {
        return Err("Shape scale must be 0.05–8 and rotation ±180 degrees on each axis".into());
    }
    Ok(quat_from_euler_xyz(rotation.map(f32::to_radians)))
}

fn new_shape(bp: &mut CreatureBlueprint, shape: Primitive) -> Result<(), String> {
    let mut rig = Rig::default();
    rig.bones.push(Bone { name: "Root".into(), parent: None, position: [0., 0.5, 0.], axes: [0.; 3], flex: [0.; 3] });
    let mut source = SourceMesh {
        vertices: vec![],
        triangles: vec![],
        colors: vec![],
        contacts: vec![],
        rest: vec![
            SpineNode::new([0., 0.16, 0.], 0.4),
            SpineNode::new([0., 0.5, 0.], 0.45),
            SpineNode::new([0., 0.84, 0.], 0.4),
        ],
    };
    mesh::primitive(&mut source, &mut rig, shape, 0, [0., 0.5, 0.], 1.)?;
    source.fit_contacts();
    bp.attachments.clear();
    install(bp, source, rig, SurfaceTexture::Terracotta);
    Ok(())
}

fn install(bp: &mut CreatureBlueprint, source: SourceMesh, rig: Rig, surface: SurfaceTexture) {
    if !rig.procedural {
        bp.core = BodyCore::SdfSpine { nodes: source.rest.clone(), smooth_k: 0.1 };
    }
    bp.design = BodyDesign { source: Some(Arc::new(source)), rig: Some(Arc::new(rig)), ..Default::default() };
    // Source pigments already contain the original coat and brush strokes.
    bp.coat = CoatAppearance {
        primary_rgb: [255; 3],
        secondary_rgb: [255; 3],
        accent_rgb: [255; 3],
        iris_rgb: bp.coat.iris_rgb,
        surface,
        pattern: CoatPattern::Solid,
        marking_density: 0.,
        fur_fluff: 0.,
        belly_patch: 0.,
    };
}
