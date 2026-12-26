//! Family-local references. Files remain self-contained and an edited stage
//! can override geometry or weights independently. No process-global registry.
use super::*;
use std::sync::Arc;

#[derive(Serialize, Deserialize)]
pub(super) struct Document {
    #[serde(default, skip_serializing_if = "crate::BodyDesign::is_empty")]
    design: crate::BodyDesign,
    #[serde(default = "default_schema_version")]
    schema_version: u16,
    name: String,
    core: BodyCore,
    #[serde(default)]
    attachments: Vec<ModularAttachment>,
    #[serde(default)]
    coat: CoatAppearance,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    variants: Option<CreatureVariantSet>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    shared_from_adult: Option<[u8; 4]>,
}
const SOURCE: u8 = 1;
const TRIANGLES: u8 = 2;
const RIG: u8 = 4;
const SKIN: u8 = 8;
const FINISH: u8 = 16;
const MOTION: u8 = 32;
fn stages(v: &mut CreatureVariantSet) -> [&mut CreatureBlueprint; 4] {
    [&mut v.baby, &mut v.male, &mut v.pregnant, &mut v.elder]
}
fn share(base: &crate::BodyDesign, other: &mut crate::BodyDesign) -> u8 {
    let mut flags = 0;
    if let (Some(a), Some(b)) = (&base.source, &mut other.source) {
        if a == b {
            other.source = None;
            flags |= SOURCE;
        } else if a.triangles == b.triangles {
            Arc::make_mut(b).triangles = vec![];
            flags |= TRIANGLES;
        }
    }
    if let (Some(a), Some(b)) = (&base.rig, &mut other.rig) {
        if a == b {
            other.rig = None;
            flags |= RIG;
        } else {
            let b = Arc::make_mut(b);
            if a.skin == b.skin {
                b.skin = Arc::default();
                flags |= SKIN;
            }
            if a.surfaces == b.surfaces && a.emission == b.emission {
                b.surfaces = Arc::default();
                b.emission = Arc::default();
                flags |= FINISH;
            }
            if a.clips == b.clips && a.animations == b.animations {
                b.clips.clear();
                b.animations.clear();
                flags |= MOTION;
            }
        }
    }
    flags
}
impl From<CreatureBlueprint> for Document {
    fn from(bp: CreatureBlueprint) -> Self {
        let CreatureBlueprint { design, schema_version, name, core, attachments, coat, mut variants } = bp;
        let shared_from_adult = variants
            .as_mut()
            .filter(|_| design.rig.is_some())
            .map(|v| stages(v).map(|f| share(&design, &mut f.design)))
            .filter(|f| *f != [0; 4]);
        Self { design, schema_version, name, core, attachments, coat, variants, shared_from_adult }
    }
}
fn expand(base: &crate::BodyDesign, other: &mut crate::BodyDesign, flags: u8) -> Option<()> {
    if flags >= 64
        || flags & SOURCE != 0 && flags & TRIANGLES != 0
        || flags & RIG != 0 && flags & (SKIN | FINISH | MOTION) != 0
    {
        return None;
    }
    if flags & SOURCE != 0 {
        if other.source.is_some() {
            return None;
        }
        other.source = Some(base.source.clone()?);
    }
    if flags & TRIANGLES != 0 {
        let mesh = Arc::make_mut(other.source.as_mut()?);
        if !mesh.triangles.is_empty() {
            return None;
        }
        mesh.triangles.clone_from(&base.source.as_ref()?.triangles);
    }
    if flags & RIG != 0 {
        if other.rig.is_some() {
            return None;
        }
        other.rig = Some(base.rig.clone()?);
    }
    if flags & (SKIN | FINISH | MOTION) != 0 {
        let a = base.rig.as_ref()?;
        let r = Arc::make_mut(other.rig.as_mut()?);
        if flags & SKIN != 0 {
            if !r.skin.is_empty() {
                return None;
            }
            r.skin = a.skin.clone();
        }
        if flags & FINISH != 0 {
            if !r.surfaces.is_empty() || !r.emission.is_empty() {
                return None;
            }
            r.surfaces = a.surfaces.clone();
            r.emission = a.emission.clone();
        }
        if flags & MOTION != 0 {
            if !r.animations.is_empty() || !r.clips.is_empty() {
                return None;
            }
            r.animations.clone_from(&a.animations);
            r.clips.clone_from(&a.clips);
        }
    }
    Some(())
}
impl TryFrom<Document> for CreatureBlueprint {
    type Error = &'static str;
    fn try_from(doc: Document) -> Result<Self, Self::Error> {
        let Document { design, schema_version, name, core, attachments, coat, mut variants, shared_from_adult } = doc;
        if let Some(flags) = shared_from_adult {
            let v = variants.as_mut().ok_or("Missing life stages for shared mesh")?;
            for (f, flag) in stages(v).into_iter().zip(flags) {
                expand(&design, &mut f.design, flag).ok_or("Invalid shared mesh or skin reference")?;
            }
        }
        Ok(Self { design, schema_version, name, core, attachments, coat, variants })
    }
}
