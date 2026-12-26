//! Versioned, transactional JSON edits shared by the desktop and headless
//! interfaces. A program has no filesystem access. Extra part IDs are
//! resolved by the host. The input document is never mutated.
use crate::*;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

const MAX_EDITS: usize = 512;
pub const MAX_PROGRAM_BYTES: usize = 2 * 1024 * 1024;
type V = [f32; 3];
type Rgb = [u8; 3];

#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct EditError {
    /// Zero-based index in the program, or None for document-level errors.
    pub operation: Option<usize>,
    pub message: String,
}

impl EditError {
    fn document(e: impl std::fmt::Display) -> Self {
        Self { operation: None, message: e.to_string() }
    }
}

#[derive(Debug)]
pub struct Edited {
    pub blueprint: CreatureBlueprint,
    pub form: CreatureFormId,
    pub aliases: BTreeMap<String, u32>,
    /// Newly introduced meshes and finished shapes. The caller can persist
    /// these after the entire program validates.
    pub parts: Vec<PartBlueprint>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Program {
    version: u8,
    #[serde(default)]
    expected_digest: Option<String>,
    form: Option<CreatureFormId>,
    #[serde(default)]
    regenerate: bool,
    operations: Vec<Value>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Selector {
    Id(u32),
    Name(String),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Socket {
    segment: u8,
    t: f32,
    direction: V,
    embed: Option<f32>,
    limb: Option<Selector>,
    #[serde(default)]
    mirrored: bool,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Edit {
    Rig {
        edit: crate::rig::Change,
    },
    Rename {
        name: String,
    },
    Node {
        index: usize,
        position: Option<V>,
        radius: Option<f32>,
        stretch: Option<V>,
        roll: Option<f32>,
    },
    InsertNode {
        index: usize,
    },
    RemoveNode {
        index: usize,
    },
    Blend {
        smooth_k: f32,
    },
    Attach {
        part: String,
        at: Socket,
        symmetry: Option<SymmetryMode>,
        #[serde(rename = "as")]
        alias: Option<String>,
    },
    Part {
        target: Selector,
        at: Option<Socket>,
        scale: Option<V>,
        rotation: Option<V>,
        morph: Option<V>,
        pigment: Option<Rgb>,
        surface: Option<SurfaceTexture>,
        symmetry: Option<SymmetryMode>,
        frame: Option<AttachmentFrame>,
        flipped: Option<bool>,
        #[serde(default)]
        clear_finish: bool,
    },
    Joint {
        target: Selector,
        index: usize,
        delta: [f32; 3],
        #[serde(default)]
        mirrored: bool,
    },
    Segment {
        target: Selector,
        index: usize,
        length: Option<f32>,
        start_radius: Option<f32>,
        end_radius: Option<f32>,
    },
    Duplicate {
        target: Selector,
        #[serde(rename = "as")]
        alias: String,
    },
    Unpair {
        target: Selector,
        #[serde(default)]
        mirrored: bool,
        #[serde(rename = "as")]
        alias: String,
    },
    Transplant {
        target: Selector,
        index: usize,
        at: Socket,
    },
    Remove {
        target: Selector,
    },
    Coat {
        primary: Option<Rgb>,
        secondary: Option<Rgb>,
        accent: Option<Rgb>,
        iris: Option<Rgb>,
        surface: Option<SurfaceTexture>,
        pattern: Option<CoatPattern>,
        marking_density: Option<f32>,
        fur_fluff: Option<f32>,
        belly_patch: Option<f32>,
    },
    Paint {
        stamp: Stamp,
    },
    ClearPaint,
}

struct Session<'a, F> {
    bp: &'a mut CreatureBlueprint,
    catalog: PartCatalog,
    resolve: F,
    aliases: BTreeMap<String, u32>,
    changed: BTreeSet<u32>,
}

fn set<T>(dst: &mut T, new: Option<T>) {
    if let Some(v) = new {
        *dst = v
    }
}

impl<F: FnMut(&str) -> Result<PartBlueprint, String>> Session<'_, F> {
    fn id(&self, s: Selector) -> Result<u32, String> {
        let id = match s {
            Selector::Id(id) => id,
            Selector::Name(name) => {
                if let Some(id) = self.aliases.get(&name) {
                    *id
                } else {
                    let mut found = self.bp.attachments.iter().filter(|a| a.part_id == name);
                    let a = found.next().ok_or_else(|| format!("Unknown part or alias '{name}'"))?;
                    if found.next().is_some() {
                        return Err(format!("Several parts match '{name}' • use a numeric ID"));
                    }
                    a.id
                }
            }
        };
        self.bp.attachments.iter().any(|a| a.id == id).then_some(id).ok_or_else(|| format!("Missing attachment {id}"))
    }

    fn label(&mut self, id: u32, alias: Option<String>) -> Result<(), String> {
        if let Some(name) = alias {
            if name.is_empty()
                || name.len() > 64
                || self.aliases.contains_key(&name)
                || self.bp.attachments.iter().any(|a| a.part_id == name)
            {
                return Err(format!("Choose a unique, nonempty alias of at most 64 bytes for '{name}'"));
            }
            self.aliases.insert(name, id);
        }
        self.changed.insert(id);
        Ok(())
    }

    fn socket(&self, s: Socket, default_depth: f32) -> Result<AttachmentAnchor, String> {
        if !(0.0..=1.).contains(&s.t) || !math::is_valid_dir(s.direction, 1e-4) {
            return Err("Use t in [0,1] and a nonzero direction".into());
        }
        if let Some(parent) = s.limb {
            Ok(AttachmentAnchor::LimbJoint {
                parent_attachment_id: self.id(parent)?,
                segment_index: s.segment,
                t: s.t,
                radial_dir: s.direction,
                parent_mirrored: s.mirrored,
            })
        } else {
            Ok(AttachmentAnchor::SdfSurface {
                spine_segment: s.segment,
                t: s.t,
                radial_dir: s.direction,
                embed_depth: s.embed.unwrap_or(default_depth),
            })
        }
    }

    fn run(&mut self, op: Edit) -> Result<(), String> {
        let rig_edit = matches!(op, Edit::Rig { .. });
        match op {
            Edit::Rig { edit } => crate::rig::apply_to_validated(self.bp, &edit)?,
            Edit::Rename { name } => self.bp.name = name,
            Edit::Node { index, position, radius, stretch, roll } => {
                let BodyCore::SdfSpine { nodes, .. } = &mut self.bp.core else {
                    return Err("Body has no spine".into());
                };
                let n = nodes.get_mut(index).ok_or("Unknown vertebra")?;
                set(&mut n.position, position);
                set(&mut n.radius, radius);
                set(&mut n.stretch, stretch);
                set(&mut n.roll_rad, roll);
            }
            Edit::InsertNode { index } | Edit::RemoveNode { index } => {
                let add = matches!(op, Edit::InsertNode { .. });
                let BodyCore::SdfSpine { nodes, .. } = &self.bp.core else { return Err("Body has no spine".into()) };
                if index >= nodes.len() + usize::from(add) {
                    return Err("Unknown vertebra".into());
                }
                let selected = if add { index.saturating_sub(1) } else { index };
                topology::spine(self.bp, Some(selected), add, add && index == 0)?;
            }
            Edit::Blend { smooth_k } => {
                let BodyCore::SdfSpine { smooth_k: k, .. } = &mut self.bp.core else {
                    return Err("Body has no spine".into());
                };
                *k = smooth_k;
            }
            Edit::Attach { part, at, symmetry, alias } => {
                let recipe = if let Some(d) = self.catalog.get(&part) {
                    PartBlueprint::from_descriptor(d).map_err(|e| e.to_string())?
                } else {
                    (self.resolve)(&part)?
                };
                recipe.validate().map_err(|e| e.to_string())?;
                let desc = recipe.descriptor(&recipe.part.part_id);
                let a = self.socket(at, desc.default_embed_depth)?;
                let id =
                    topology::place(self.bp, &desc, Some(&recipe.part), a, symmetry.unwrap_or(desc.default_symmetry))?;
                self.label(id, alias)?;
            }
            Edit::Part {
                target,
                at,
                scale,
                rotation,
                morph,
                pigment,
                surface,
                symmetry,
                frame,
                flipped,
                clear_finish,
            } => {
                let id = self.id(target)?;
                let default_embed = self
                    .bp
                    .attachments
                    .iter()
                    .find(|a| a.id == id)
                    .and_then(|a| match a.anchor {
                        AttachmentAnchor::SdfSurface { embed_depth, .. }
                        | AttachmentAnchor::PartSurface { embed_depth, .. } => Some(embed_depth),
                        _ => None,
                    })
                    .unwrap_or(0.018);
                let anchor_changed = at.is_some();
                let anchor = at.map(|s| self.socket(s, default_embed)).transpose()?;
                let a = self.bp.attachments.iter_mut().find(|a| a.id == id).unwrap();
                set(&mut a.anchor, anchor);
                set(&mut a.scale, scale);
                set(&mut a.rotation_xyz, rotation);
                set(&mut a.symmetry, symmetry);
                set(&mut a.design.frame, frame);
                set(&mut a.design.morph, morph);
                set(&mut a.design.flipped, flipped);
                if clear_finish {
                    a.design.pigment = None;
                    a.design.surface = None;
                }
                if pigment.is_some() {
                    a.design.pigment = pigment;
                }
                if surface.is_some() {
                    a.design.surface = surface;
                }
                if anchor_changed
                    || scale.is_some()
                    || rotation.is_some()
                    || symmetry.is_some()
                    || morph.is_some()
                    || pigment.is_some()
                    || surface.is_some()
                    || flipped.is_some()
                    || frame.is_some()
                    || clear_finish
                {
                    self.changed.insert(id);
                }
            }
            Edit::Joint { target, index, delta, mirrored } => {
                let id = self.id(target)?;
                let pose = crate::solve_creature_pose(self.bp, crate::AnimationActivity::Idle, 0., 0., 0.);
                let limb = pose
                    .limbs
                    .iter()
                    .find(|l| l.attachment_id == id && l.mirrored == mirrored)
                    .ok_or("No limb on that side")?;
                let part = self.bp.attachments.iter_mut().find(|a| a.id == id).ok_or("Missing limb")?;
                let count = limb.joints.len().saturating_sub(1);
                if !(1..=count).contains(&index) {
                    return Err(format!(
                        "Attachment {id} has {count} segments. Expected joint 1 through {count}, got {index}"
                    ));
                }
                *part = part.with_joint_offset(limb, index, delta)?;
                if delta != [0.; 3] {
                    self.changed.insert(id);
                }
            }
            Edit::Segment { target, index, length, start_radius, end_radius } => {
                let id = self.id(target)?;
                let chain = self
                    .bp
                    .attachments
                    .iter_mut()
                    .find(|a| a.id == id)
                    .and_then(|a| a.limb_chain.as_mut())
                    .ok_or_else(|| format!("Attachment {id} has no limb segments"))?;
                let count = chain.segments.len();
                let seg = chain.segments.get_mut(index).ok_or_else(||format!("Attachment {id} has {count} segments. Expected a zero-based segment index below {count}, got {index}"))?;
                set(&mut seg.length, length);
                set(&mut seg.start_radius, start_radius);
                set(&mut seg.end_radius, end_radius);
                if length.is_some() || start_radius.is_some() || end_radius.is_some() {
                    self.changed.insert(id);
                }
            }
            Edit::Duplicate { target, alias } => {
                let src = self.id(target)?;
                let id = topology::duplicate(self.bp, src, true)?;
                self.label(id, Some(alias))?;
            }
            Edit::Unpair { target, mirrored, alias } => {
                let src = self.id(target)?;
                let id = topology::unpair(self.bp, src, mirrored)?;
                self.label(id, Some(alias))?;
            }
            Edit::Transplant { target, index, at } => {
                let id = self.id(target)?;
                let default_embed = self
                    .bp
                    .attachments
                    .iter()
                    .find(|a| a.id == id)
                    .and_then(|a| match a.anchor {
                        AttachmentAnchor::SdfSurface { embed_depth, .. }
                        | AttachmentAnchor::PartSurface { embed_depth, .. } => Some(embed_depth),
                        _ => None,
                    })
                    .unwrap_or(0.018);
                let anchor = self.socket(at, default_embed)?;
                let new = topology::transplant(self.bp, id, index, anchor)?;
                self.changed.insert(new);
            }
            Edit::Remove { target } => {
                let id = self.id(target)?;
                topology::delete(self.bp, id);
            }
            Edit::Coat {
                primary,
                secondary,
                accent,
                iris,
                surface,
                pattern,
                marking_density,
                fur_fluff,
                belly_patch,
            } => {
                let c = &mut self.bp.coat;
                set(&mut c.primary_rgb, primary);
                set(&mut c.secondary_rgb, secondary);
                set(&mut c.accent_rgb, accent);
                set(&mut c.iris_rgb, iris);
                set(&mut c.surface, surface);
                set(&mut c.pattern, pattern);
                set(&mut c.marking_density, marking_density);
                set(&mut c.fur_fluff, fur_fluff);
                set(&mut c.belly_patch, belly_patch);
            }
            Edit::Paint { stamp } => self.bp.design.paint.push(stamp),
            Edit::ClearPaint => self.bp.design.clear_paint(),
        }
        if !rig_edit {
            self.bp.validate().map_err(|e| e.to_string())?;
        }
        self.aliases.retain(|_, id| self.bp.attachments.iter().any(|a| a.id == *id));
        Ok(())
    }
}

/// Apply a complete script. No failed edit can mutate the input, write a
/// partial document, or register a part. The resolver only handles IDs
/// outside the stock catalog and should be read-only.
pub fn apply(
    original: &CreatureBlueprint,
    bytes: &[u8],
    resolve: impl FnMut(&str) -> Result<PartBlueprint, String>,
) -> Result<Edited, EditError> {
    if bytes.len() > MAX_PROGRAM_BYTES {
        return Err(EditError::document("Edit program exceeds 2 MiB"));
    }
    let bytes = bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(bytes);
    let program: Program = serde_json::from_slice(bytes).map_err(EditError::document)?;
    if program.version != 1 || program.operations.len() > MAX_EDITS {
        return Err(EditError::document("Expected version 1 with at most 512 operations"));
    }
    original.validate().map_err(EditError::document)?;
    if let Some(expected) = program.expected_digest {
        if original.digest_hex() != expected {
            return Err(EditError::document("Input changed • inspect the current digest and retry"));
        }
    }
    let mut next = original.clone();
    let form = program.form.unwrap_or(CreatureFormId::AdultFemale);
    let bp = if form == CreatureFormId::AdultFemale {
        &mut next
    } else {
        if program.regenerate {
            return Err(EditError::document("Regeneration requires the adult_female base"));
        }
        if next.variants.is_none() {
            next.auto_generate_variants()
        }
        let forms = next.variants.as_mut().unwrap();
        match form {
            CreatureFormId::Baby => forms.baby.as_mut(),
            CreatureFormId::AdultMale => forms.male.as_mut(),
            CreatureFormId::Pregnant => forms.pregnant.as_mut(),
            CreatureFormId::Elder => forms.elder.as_mut(),
            CreatureFormId::AdultFemale => unreachable!(),
        }
    };
    let mut session = Session {
        bp,
        catalog: PartCatalog::starter_library(),
        resolve,
        aliases: BTreeMap::new(),
        changed: BTreeSet::new(),
    };
    for (index, op) in program.operations.into_iter().enumerate() {
        let result = serde_json::from_value(op).map_err(|e| e.to_string()).and_then(|op| session.run(op));
        if let Err(message) = result {
            return Err(EditError { operation: Some(index), message: format!("operations[{index}] • {message}") });
        }
    }
    let mut parts = vec![];
    for a in &session.bp.attachments {
        if session.changed.contains(&a.id) {
            let name = session.catalog.get(&a.part_id).map_or(&a.part_id, |d| &d.display_name);
            parts.push(PartBlueprint::selected(name, session.bp, a).map_err(EditError::document)?);
        }
    }
    let aliases = session.aliases;
    if program.regenerate {
        next.auto_generate_variants();
    }
    next.validate().map_err(EditError::document)?;
    Ok(Edited { blueprint: next, form, aliases, parts })
}

/// Compact discovery document for a tool user with no prior knowledge of
/// the editor. The executable example is also exercised by the test suite.
pub fn guide() -> Value {
    json!({
        "version":1,"max_operations":MAX_EDITS,"max_bytes":MAX_PROGRAM_BYTES,
        "coordinates":"Metres, +Y up, -Z forward, mirror across X. Zero-based indices. Rotations in radians.",
        "target":"numeric attachment ID, unique part ID, or an earlier 'as' alias",
        "at":{"segment":"spine or limb segment index","t":"0..1","direction":"nonzero [x,y,z]",
            "embed":"optional depth into torso","limb":"optional parent target","mirrored":"optional parent side"},
        "form":CreatureFormId::ALL,"surfaces":SurfaceTexture::ALL,"patterns":CoatPattern::ALL,
        "symmetry":["single","bilateral_x","centerline"],
        "optional_fields":["form","regenerate","expected_digest"],
        "operations":{
            "rig":crate::rig::guide(),
            "rename":"name","node":"index, position?, radius?, stretch?, roll?",
            "insert_node":"index (0 to node count)","remove_node":"index","blend":"smooth_k",
            "attach":"part, at, symmetry?, as?",
            "part":"target, at?, scale?, rotation?, morph? [bend,flare,twist] in -1..1, pigment?, surface?, clear_finish?, symmetry?, frame?, flipped?",
            "joint":"target, index (1 = first bend, segment count = tip), delta [x,y,z] in metres, mirrored?",
            "segment":"target, index, length?, start_radius?, end_radius?",
            "duplicate":"target, as","unpair":"target, mirrored?, as","transplant":"target, index, at","remove":"target",
            "coat":"primary?, secondary?, accent?, iris? (RGB bytes), surface?, pattern?, marking_density?, fur_fluff?, belly_patch?",
            "paint":{"stamp":{"kind":"color | wet | dry | trim | grow | comb","center":"[x,y,z]","radius":"metres","rgb":"RGB bytes","strength":"0..1","bilateral":"boolean","angle":"optional radians"}},
            "clear_paint":"no fields ({ \"op\": \"clear_paint\" })"
        },
        "example":{"version":1,"operations":[
            {"op":"rename","name":"Cinders"},
            {"op":"attach","part":"horn-cinder","as":"crest","symmetry":"centerline",
                "at":{"segment":3,"t":1.0,"direction":[0.,1.,0.]}},
            {"op":"part","target":"crest","scale":[0.52,0.58,0.62],"pigment":[68,36,28]},
            {"op":"coat","iris":[255,139,20]}
        ]}
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn run(bp: &CreatureBlueprint, program: Value) -> Result<Edited, EditError> {
        apply(bp, &serde_json::to_vec(&program).unwrap(), |id| Err(format!("Missing {id}")))
    }
    #[test]
    fn discovery_example_is_repeatable_and_keeps_the_source_intact() {
        let bp = CreatureBlueprint::default();
        let a = run(&bp, guide()["example"].clone()).unwrap();
        let b = run(&bp, guide()["example"].clone()).unwrap();
        assert_eq!(a.blueprint.digest(), b.blueprint.digest());
        assert_eq!(a.parts.len(), 1);
        assert_eq!(a.aliases["crest"], bp.next_attachment_id());
        assert_eq!(a.parts[0].part.design.pigment, Some([68, 36, 28]));
        assert_ne!(a.blueprint, bp);
        assert_eq!(bp, CreatureBlueprint::default());
    }
    #[test]
    fn bad_indices_ambiguous_names_unknown_fields_and_stale_edits_abort() {
        let bp = CreatureBlueprint::default();
        for bad in [
            json!({"op":"node","index":99,"radius":0.3}),
            json!({"op":"part","target":"horn-cinder","scale":[1.,2.,3.]}),
            json!({"op":"part","target":"crest","scle":[2.,2.,2.]}),
            json!({"op":"part","target":1,"scale":[0.,1.,1.]}),
        ] {
            let mut program = guide()["example"].clone();
            program["operations"].as_array_mut().unwrap().push(bad);
            assert_eq!(run(&bp, program).unwrap_err().operation, Some(4));
        }
        assert!(run(&bp, json!({"version":1,"expected_digest":"stale","operations":[]})).is_err());
        assert_eq!(bp, CreatureBlueprint::default());
    }
    #[test]
    fn specific_form_and_limb_edits_are_independent() {
        let bp = CreatureBlueprint::default();
        let edited = run(
            &bp,
            json!({"version":1,"form":"baby","operations":[
                {"op":"duplicate","target":"arm-stubclaw","as":"extra"},
                {"op":"segment","target":"extra","index":0,"length":0.3},
                {"op":"attach","part":"horn-cinder","at":{"limb":"extra","segment":0,"t":0.75,"direction":[1,0,0]}},
                {"op":"insert_node","index":2},{"op":"remove_node","index":2},
                {"op":"coat","belly_patch":0.6}
            ]}),
        )
        .unwrap();
        let forms = edited.blueprint.variants.unwrap();
        assert_eq!(forms.baby.attachments.len(), bp.attachments.len() + 2);
        assert_eq!(forms.elder.attachments.len(), bp.attachments.len());
        assert_eq!(bp.attachments, edited.blueprint.attachments);
        assert_eq!(forms.baby.coat.belly_patch, 0.6);
    }
}
