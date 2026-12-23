//! Both the mouse tools and .fedit interpreter submit these commands.
use super::*;
use crate::{BodyCore, BodyDesign, CoatAppearance, CoatPattern, CreatureBlueprint, SurfaceTexture};
use serde_json::{json, Value};
use std::sync::Arc;
mod mesh;
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Primitive {
    Box,
    Ball,
    Rod,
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
        center: V,
        size: f32,
    },
    Add {
        name: String,
        parent: String,
        position: V,
        #[serde(default = "brush")]
        radius: f32,
        #[serde(default)]
        grow: bool,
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
    Split {
        face: usize,
    },
    Extrude {
        face: usize,
        distance: f32,
    },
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
        "shapes":["box","ball","rod"],
        "edit":{
            "bind":"body_only? false captures the whole form and Walk/Greet. True keeps procedural attachments separate.",
            "new":"shape. Replace this form with one primitive and a Root joint.",
            "shape":"shape, bone, center [x,y,z], size 0.01..2",
            "add":"name, parent, position [x,y,z], radius? 0..2 (default 0.18), grow? false. Transfer local parent influence or grow a tapered segment.",
            "move":"bone, position [x,y,z] in rest space, carry? true moves descendants and weighted clay. False changes just the pivot.",
            "parent":"bone, parent. Keep rest positions.",
            "rename":"bone, name",
            "remove":"bone. Children and weights return to its parent.",
            "flex":"bone, degrees [x,y,z] in ±180 at full grip",
            "sculpt":"vertex, delta [x,y,z], radius? 0..2",
            "smooth":"vertex, strength 0..1, radius? 0..2",
            "weight":"vertex, bone, value 0..1, radius? 0..2. Pin this influence, rebalance the others.",
            "split":"face. Split into three triangles at their shared centroid.",
            "extrude":"face, distance ±2 along its normal"
        }
    })
}

/// Apply one undoable edit. Invalid inputs never partly change a working copy.
pub fn apply(form: &mut CreatureBlueprint, change: &Change) -> Result<(), String> {
    form.validate().map_err(|e| e.to_string())?;
    let mut work = form.clone();
    apply_inner(&mut work, change)?;
    if let Err(error) = work.validate() {
        if let Some((r, s)) = work.design.rig.as_deref().zip(work.design.source.as_deref()) {
            r.validate(s)?;
        }
        return Err(error.to_string());
    }
    *form = work;
    Ok(())
}

fn apply_inner(bp: &mut CreatureBlueprint, change: &Change) -> Result<(), String> {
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
        Shape { shape, bone, center, size } => {
            let id = rig.index(bone)? as u16;
            mesh::primitive(Arc::make_mut(src), Arc::make_mut(rig), *shape, id, *center, *size)?;
        }
        Add { name, parent, position, radius, grow } => {
            let r = Arc::make_mut(rig);
            let parent = r.index(parent)? as u16;
            let id = r.bones.len() as u16;
            if r.bones.len() >= MAX_BONES {
                return Err(format!("Use at most {MAX_BONES} bones"));
            }
            if !(0.0..=2.).contains(radius) || !all_finite(*position) {
                return Err("Use a finite pivot and radius from 0 to 2 m".into());
            }
            r.bones.push(Bone { name: name.clone(), parent: Some(parent), position: *position, flex: [0.; 3] });
            if *grow {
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
                let mut follows = vec![false; r.bones.len()];
                for k in r.order()? {
                    let node = &mut r.bones[k];
                    follows[k] = k == i || node.parent.is_some_and(|p| follows[p as usize]);
                    if follows[k] {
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
            for clip in &mut r.clips {
                clip.tracks.retain(|t| t.bone as usize != i && r.bones[t.bone as usize].parent != Some(i as u16));
                for t in &mut clip.tracks {
                    t.bone = remap(t.bone);
                }
            }
            r.bones.remove(i);
            for b in &mut r.bones {
                b.parent = b.parent.map(remap);
            }
        }
        Flex { bone, degrees } => {
            let i = rig.index(bone)?;
            Arc::make_mut(rig).bones[i].flex = *degrees;
        }
        Weight { bone, vertex, value, radius } => {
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
            for (v, t) in mesh::selection(src, *vertex, *radius)? {
                let w = &mut skin[v];
                w.paint(i, fallback, lerp(w.influence(i), *value, t));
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
            | Add { grow: true, .. }
            | Move { carry: true, .. }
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
    let (mut source, rig) = crate::glb::capture(&input)?;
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

fn new_shape(bp: &mut CreatureBlueprint, shape: Primitive) -> Result<(), String> {
    let mut rig = Rig::default();
    rig.bones.push(Bone { name: "Root".into(), parent: None, position: [0., 0.5, 0.], flex: [0.; 3] });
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
    bp.core = BodyCore::SdfSpine { nodes: source.rest.clone(), smooth_k: 0.1 };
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
