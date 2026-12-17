//! A portable, independently placeable part. The JSON contains geometry
//! or a procedural recipe, never the path to an artist's source file.
use crate::{
    bake_body_mesh, AttachmentAnchor, BlueprintError, CreatureBlueprint, MeshConfig, ModularAttachment, PartDescriptor,
    PartDesign, PartRole, SourceMesh, SurfaceTexture, SymmetryMode,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

const VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartBlueprint {
    pub version: u32,
    pub name: String,
    pub part: ModularAttachment,
}

fn socket(depth: f32) -> AttachmentAnchor {
    AttachmentAnchor::SdfSurface { spine_segment: 0, t: 0.5, radial_dir: [0., 0., -1.], embed_depth: depth }
}

fn label(s: &str) -> String {
    let name: String = s.trim().chars().filter(|c| !c.is_control()).take(64).collect();
    if name.is_empty() {
        "Mesh".into()
    } else {
        name
    }
}

impl PartBlueprint {
    pub fn from_descriptor(d: &PartDescriptor) -> Result<Self, BlueprintError> {
        Self::from_attachment(
            &d.display_name,
            &ModularAttachment {
                id: 1,
                part_id: d.id.clone(),
                role: d.default_role,
                anchor: socket(d.default_embed_depth),
                symmetry: d.default_symmetry,
                scale: d.default_scale,
                rotation_xyz: [0.; 3],
                limb_chain: d.default_limb_chain.clone(),
                design: Default::default(),
            },
        )
    }

    /// Capture either an ordinary attachment or its selection on an imported body.
    pub fn selected(name: &str, bp: &CreatureBlueprint, a: &ModularAttachment) -> Result<Self, BlueprintError> {
        if let Some(region) = bp.design.region(a) {
            let mut part = a.clone();
            part.design.source = Some(Arc::new(bp.design.extract(Some(region))?));
            Self::from_attachment(name, &part)
        } else {
            Self::from_attachment(name, a)
        }
    }

    /// Keep local edits and the procedural chain. Ownership and placement
    /// (including a parent limb that might no longer exist) belong to the scene.
    pub fn from_attachment(name: &str, a: &ModularAttachment) -> Result<Self, BlueprintError> {
        let mut part = a.clone();
        let depth = match a.anchor {
            AttachmentAnchor::SdfSurface { embed_depth, .. } => embed_depth,
            _ => 0.018,
        };
        part.id = 1;
        part.anchor = socket(depth);
        let mut item = Self { version: VERSION, name: label(name), part };
        // An extracted region must be reusable after its original cage is gone.
        if let Some(mesh) = &a.design.source {
            if a.part_id != "mesh" {
                let mut fitted = Self::from_mesh(name, (**mesh).clone())?;
                fitted.part.scale = a.scale;
                fitted.part.rotation_xyz = a.rotation_xyz;
                fitted.part.design.flipped = a.design.flipped;
                fitted.part.design.morph = a.design.morph;
                fitted.part.design.surface = a.design.surface.or(fitted.part.design.surface);
                fitted.part.design.pigment = a.design.pigment.or(fitted.part.design.pigment);
                item = fitted;
            }
        }
        if let Some(tag) = a.design.tag.clone() {
            item.set_tag(tag)?;
        }
        item.validate()?;
        Ok(item)
    }

    /// Classification is retained in a creature card and on the reusable tile.
    pub fn set_tag(&mut self, tag: crate::PartTag) -> Result<(), BlueprintError> {
        tag.validate().map_err(|_| BlueprintError::InvalidSource)?;
        self.name = tag.label.clone();
        self.part.symmetry = if tag.paired { SymmetryMode::BilateralX } else { SymmetryMode::Single };
        if self.part.design.source.is_some() {
            self.part.role = tag.category.role();
        }
        self.part.design.tag = Some(tag);
        Ok(())
    }

    /// Fit Ferracotta model coordinates to a reusable outward-facing socket.
    /// All axes have the same scale. The back of the part sits just inside
    /// the body and its original front (-Z) now points out along local +Z.
    pub fn from_mesh(name: &str, mut mesh: SourceMesh) -> Result<Self, BlueprintError> {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for p in &mesh.vertices {
            for i in 0..3 {
                lo[i] = lo[i].min(p[i]);
                hi[i] = hi[i].max(p[i]);
            }
        }
        let extent = (0..3).map(|i| hi[i] - lo[i]).fold(0f32, f32::max);
        if extent < 1e-8 || !extent.is_finite() {
            return Err(BlueprintError::InvalidSource);
        }
        let center = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, hi[2]];
        for p in &mut mesh.vertices {
            for i in 0..3 {
                let q = (p[i] - center[i]) * (if i == 1 { 0.30 } else { -0.30 } / extent);
                // Suppress changes from translation and differing scene units.
                p[i] = (q * 1_000_000.).round() * 0.000_001 + 0.;
            }
        }
        mesh.rest.clear();
        mesh.fit_contacts();
        let depth = ((hi[2] - lo[2]) * 0.095 / extent).min(0.018);
        let item = Self {
            version: VERSION,
            name: label(name),
            part: ModularAttachment {
                id: 1,
                part_id: "mesh".into(),
                role: PartRole::ArmorOrOrnament,
                anchor: socket(depth),
                design: PartDesign {
                    source: Some(Arc::new(mesh)),
                    pigment: Some([255; 3]),
                    surface: Some(SurfaceTexture::SmoothSkin),
                    ..Default::default()
                },
                symmetry: SymmetryMode::BilateralX,
                scale: [1.; 3],
                rotation_xyz: [0.; 3],
                limb_chain: None,
            },
        };
        item.validate()?;
        Ok(item)
    }

    /// Turn a sculpted and painted body into a rigid accessory, without
    /// including its eyes, limbs or other attachments.
    pub fn from_body(bp: &CreatureBlueprint) -> Result<Self, BlueprintError> {
        bp.validate()?;
        let body = bake_body_mesh(bp, MeshConfig::HIGH_QUALITY);
        let mut part = Self::from_mesh(
            &format!("{} body", bp.name),
            SourceMesh {
                vertices: body.positions,
                triangles: body.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect(),
                colors: body.colors.iter().map(|p| std::array::from_fn(|i| (255. * p[i]).round() as u8)).collect(),
                rest: vec![],
                contacts: vec![],
            },
        )?;
        part.part.design.surface = Some(bp.coat.surface);
        Ok(part)
    }

    fn on_blank_body(&self) -> CreatureBlueprint {
        let mut bp = CreatureBlueprint::preset_blank();
        bp.attachments = vec![self.part.clone()];
        bp
    }

    pub fn validate(&self) -> Result<(), BlueprintError> {
        if self.version != VERSION
            || self.name != label(&self.name)
            || self.part.id != 1
            || !matches!(self.part.anchor, AttachmentAnchor::SdfSurface { spine_segment: 0, .. })
            || self.part.design.source.is_some() != (self.part.part_id == "mesh")
            || (self.part.design.source.is_some() && self.part.limb_chain.is_some())
        {
            return Err(BlueprintError::InvalidSource);
        }
        self.on_blank_body().validate()
    }

    /// Content key excludes the display label and original placement. An
    /// individual mesh only occupies one library entry, even in a mirrored pair.
    pub fn key(&self) -> String {
        let mut bp = self.on_blank_body();
        let part = &mut bp.attachments[0];
        // A library key excludes metadata, including a user supplied label.
        // The file keeps that metadata and the original placement preference.
        part.design.tag = None;
        if part.design.source.is_some() {
            part.role = PartRole::ArmorOrOrnament;
        }
        part.symmetry = SymmetryMode::Single;
        part.anchor = socket(0.);
        bp.digest_hex()
    }

    /// Explicit labels always win. A saved catalog recipe or older part
    /// without a tag is still browsable under its anatomical category.
    pub fn category(&self) -> crate::PartCategory {
        if let Some(tag) = &self.part.design.tag {
            return tag.category;
        }
        let part = &self.part.part_id;
        if part == "mesh" {
            return crate::PartTag::guess(&self.name).category;
        }
        crate::PartTag::guess(part.split('-').next().unwrap_or(part)).category
    }

    pub fn descriptor(&self, key: &str) -> PartDescriptor {
        let part = &self.part;
        PartDescriptor {
            id: key.to_string(),
            display_name: self.name.clone(),
            category: self.category().title().into(),
            default_role: part.role,
            default_symmetry: part.symmetry,
            default_scale: part.scale,
            default_embed_depth: match part.anchor {
                AttachmentAnchor::SdfSurface { embed_depth, .. } => embed_depth,
                _ => 0.,
            },
            default_limb_chain: part.limb_chain.clone(),
            external_asset: None,
            unit_volume: 0.,
            sensory_weight: 0.,
            armor_weight: 0.,
            lift_weight: 0.,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_sculpt_is_reusable_without_its_scene() {
        let bp = CreatureBlueprint::default();
        let item = PartBlueprint::from_body(&bp).unwrap();
        let mesh = item.part.design.source.as_ref().unwrap();
        assert!(mesh.vertices.len() > 500 && !mesh.colors.is_empty());
        assert!(mesh.vertices.iter().all(|v| v[2] >= 0. && v[2] <= 0.301));
        let file = serde_json::to_vec(&item).unwrap();
        let copy: PartBlueprint = serde_json::from_slice(&file).unwrap();
        copy.validate().unwrap();
        assert_eq!(item, copy);
        assert_eq!(item.key(), PartBlueprint::from_attachment("new name", &item.part).unwrap().key());
    }

    #[test]
    fn part_identity_excludes_the_host_socket_and_distinguishes_edits() {
        let mut arm = CreatureBlueprint::default().attachments.remove(3);
        let a = PartBlueprint::from_attachment("arm", &arm).unwrap();
        arm.id += 10;
        arm.anchor = socket(0.05);
        arm.symmetry = SymmetryMode::Single;
        assert_eq!(a.key(), PartBlueprint::from_attachment("other", &arm).unwrap().key());
        arm.limb_chain.as_mut().unwrap().segments[0].length *= 1.5;
        assert_ne!(a.key(), PartBlueprint::from_attachment("arm", &arm).unwrap().key());
    }
}
