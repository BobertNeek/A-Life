//! A portable, independently placeable part. The JSON contains geometry
//! or a procedural recipe, never the path to an artist's source file.
use crate::{
    bake_body_mesh, AttachmentAnchor, BlueprintError, CreatureBlueprint, MeshConfig, ModularAttachment, PartDescriptor,
    PartDesign, PartRole, SourceMesh, SurfaceTexture, SymmetryMode,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

const VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SocketAlignment {
    /// Front-facing feature (muzzle, nose): back sits at `z = 0`, front points `+Z`.
    Front,
    /// Neck/chest wrapping ruff: anchors `z = 0` at the front collar plane so the rear wrap
    /// tucks cleanly into the chest while the sculpted ruff drapes outward along `+Z`.
    FrontDrape,
    /// Top-mounted crown/hair/tuft: bottom sits at `z = 0` growing out along `+Z`, front bangs along `+Y`.
    TopCrown,
    /// Side-mounted `+X` ear (horizontal span, like fennec/kit ears): inner root sits at `z = 0` extending out along `+Z`, front hollow along `+X`, up along `+Y`.
    SideEar,
    /// Upright ear (vertical span from base `-Y` to pointed tip `+Y`): base sits at `z = 0` extending out along `+Z`, front hollow along `+X`.
    UprightEar,
    /// Rear-mounted tail: rump stem sits at `z = 0` extending backward along `+Z`, curve upward along `+Y`.
    RearTail,
}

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
            AttachmentAnchor::SdfSurface { embed_depth, .. } | AttachmentAnchor::PartSurface { embed_depth, .. } => {
                embed_depth
            }
            _ => 0.018,
        };
        part.id = 1;
        part.anchor = socket(depth);
        let mut item = Self { version: VERSION, name: label(name), part };
        // An extracted region must be reusable after its original cage is gone.
        if let Some(mesh) = &a.design.source {
            if a.part_id != "mesh" {
                let mut fitted = Self::from_mesh(name, (**mesh).clone())?;
                if let AttachmentAnchor::SdfSurface { embed_depth, .. } = a.anchor {
                    fitted.part.anchor = socket(embed_depth);
                }
                fitted.part.symmetry = a.symmetry;
                fitted.part.scale = a.scale;
                fitted.part.rotation_xyz = a.rotation_xyz;
                fitted.part.design.frame = a.design.frame;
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

    /// Re-orient a mesh previously normalized by `from_mesh` (character front along `+Z`)
    /// so its true anatomical root sits at `[0, 0, 0]` and protrudes outward along `+Z`
    /// with a strictly right-handed (`det = +1`) basis matching `attachment_frame_quat`.
    pub fn align_from_front_mesh(
        &mut self,
        align: SocketAlignment,
        target_extent: f32,
        embed_depth: f32,
    ) -> Result<(), BlueprintError> {
        let Some(src) = &self.part.design.source else {
            return Err(BlueprintError::InvalidSource);
        };
        let mut mesh = (**src).clone();
        if mesh.vertices.is_empty() || !target_extent.is_finite() || target_extent <= 1e-4 {
            return Err(BlueprintError::InvalidSource);
        }
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for p in &mesh.vertices {
            for i in 0..3 {
                lo[i] = lo[i].min(p[i]);
                hi[i] = hi[i].max(p[i]);
            }
        }
        let span = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        let extent = span[0].max(span[1]).max(span[2]);
        if extent < 1e-8 || !extent.is_finite() {
            return Err(BlueprintError::InvalidSource);
        }
        let mid = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
        let (root_x, root_y, root_z) = match align {
            SocketAlignment::SideEar => {
                // Anchor near the lower-inner ear root where it meets the side of the skull.
                let cutoff = hi[0] - span[0] * 0.22;
                let (mut sum_y, mut sum_z, mut n) = (0.0, 0.0, 0usize);
                for p in &mesh.vertices {
                    if p[0] >= cutoff {
                        sum_y += p[1];
                        sum_z += p[2];
                        n += 1;
                    }
                }
                if n > 0 {
                    (mid[0], sum_y / n as f32, sum_z / n as f32)
                } else {
                    (mid[0], lo[1] + span[1] * 0.35, mid[2])
                }
            }
            SocketAlignment::UprightEar => {
                // Anchor at the centroid of the ear's lower root near min Y.
                let cutoff = lo[1] + span[1] * 0.22;
                let (mut sum_x, mut sum_z, mut n) = (0.0, 0.0, 0usize);
                for p in &mesh.vertices {
                    if p[1] <= cutoff {
                        sum_x += p[0];
                        sum_z += p[2];
                        n += 1;
                    }
                }
                if n > 0 {
                    (sum_x / n as f32, mid[1], sum_z / n as f32)
                } else {
                    (mid[0], mid[1], mid[2])
                }
            }
            SocketAlignment::RearTail => {
                // Anchor at the mean (X, Y) of the tail's narrow stem end near max Z.
                let cutoff = hi[2] - span[2] * 0.14;
                let (mut sum_x, mut sum_y, mut n) = (0.0, 0.0, 0usize);
                for p in &mesh.vertices {
                    if p[2] >= cutoff {
                        sum_x += p[0];
                        sum_y += p[1];
                        n += 1;
                    }
                }
                if n > 0 {
                    (sum_x / n as f32, sum_y / n as f32, mid[2])
                } else {
                    (mid[0], mid[1], mid[2])
                }
            }
            SocketAlignment::FrontDrape => {
                // Anchor at the inner collar plane so the front chest ruff projects cleanly
                // outward while the rear neck wrap tucks inside the body.
                (mid[0], mid[1], lo[2] + span[2] * 0.60)
            }
            _ => (mid[0], mid[1], mid[2]),
        };
        let s = target_extent / extent;
        for p in &mut mesh.vertices {
            let [fx, fy, fz] = *p;
            let q = match align {
                SocketAlignment::Front => [fx - mid[0], fy - mid[1], fz - lo[2]],
                SocketAlignment::FrontDrape => [fx - root_x, fy - root_y, fz - root_z],
                SocketAlignment::TopCrown => [-(fx - mid[0]), fz - mid[2], fy - lo[1]],
                SocketAlignment::SideEar => [fz - root_z, fy - root_y, -(fx - hi[0])],
                SocketAlignment::UprightEar => [fz - root_z, fx - root_x, fy - lo[1]],
                SocketAlignment::RearTail => [-(fx - root_x), fy - root_y, -(fz - hi[2])],
            };
            for i in 0..3 {
                p[i] = (q[i] * s * 1_000_000.).round() * 0.000_001 + 0.;
            }
        }
        mesh.rest.clear();
        mesh.fit_contacts();
        self.part.design.frame = if align == SocketAlignment::TopCrown {
            crate::AttachmentFrame::Dorsal
        } else {
            crate::AttachmentFrame::Standard
        };
        self.part.design.source = Some(Arc::new(mesh));
        self.part.scale = [1.0; 3];
        self.part.rotation_xyz = [0.0; 3];
        self.part.anchor = socket(embed_depth.clamp(0.0, 0.08));
        self.validate()?;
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
                triangles: body.indices.as_chunks::<3>().0.to_vec(),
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
        match part.as_str() {
            "brow-arch" | "lash-fan" => crate::PartCategory::Eyes,
            "gill-external" => crate::PartCategory::Ears,
            "arm-fivefinger" => crate::PartCategory::Hands,
            _ => crate::PartTag::guess(part.split('-').next().unwrap_or(part)).category,
        }
    }

    pub fn descriptor(&self, key: &str) -> PartDescriptor {
        let part = &self.part;
        let is_aquatic_fin = part.part_id.starts_with("fin-")
            || part.design.tag.as_ref().is_some_and(|t| {
                let k = t.kind.to_ascii_lowercase();
                k.contains("fin") || k.contains("flipper")
            });
        let (unit_volume, sensory_weight, armor_weight, lift_weight) = match part.role {
            PartRole::VisionOrgan | PartRole::HearingOrgan | PartRole::ChemicalSensor | PartRole::Mouth => {
                (0.002, 0.75, 0.0, 0.0)
            }
            PartRole::ArmorOrOrnament => (0.004, 0.0, 0.25, 0.0),
            PartRole::WingOrFin => (0.005, 0.0, 0.0, if is_aquatic_fin { 0.0 } else { 0.5 }),
            PartRole::LocomotionLimb | PartRole::ManipulatorLimb | PartRole::Tail => (0.006, 0.0, 0.0, 0.0),
        };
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
            unit_volume,
            sensory_weight,
            armor_weight,
            lift_weight,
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

    #[test]
    fn socket_alignment_is_right_handed_and_roots_upright_ear_and_front_drape() {
        // Positive-volume asymmetric tetrahedron in front-facing mesh space.
        let tet = SourceMesh {
            vertices: vec![[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.4]],
            triangles: vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
            colors: vec![[220, 210, 200]; 4],
            rest: vec![],
            contacts: vec![],
        };
        let signed_vol = |m: &SourceMesh| -> f32 {
            m.triangles
                .iter()
                .map(|&[i, j, k]| {
                    let (a, b, c) = (m.vertices[i as usize], m.vertices[j as usize], m.vertices[k as usize]);
                    crate::math::dot(a, crate::math::cross(b, c)) / 6.0
                })
                .sum()
        };
        let base_sign = signed_vol(&tet).signum();
        assert!(base_sign != 0.0);

        for align in [
            SocketAlignment::Front,
            SocketAlignment::FrontDrape,
            SocketAlignment::TopCrown,
            SocketAlignment::SideEar,
            SocketAlignment::UprightEar,
            SocketAlignment::RearTail,
        ] {
            let mut item = PartBlueprint::from_mesh("tet", tet.clone()).unwrap();
            let before_sign = signed_vol(item.part.design.source.as_ref().unwrap()).signum();
            item.align_from_front_mesh(align, 0.2, 0.02).unwrap();
            let aligned = item.part.design.source.as_ref().unwrap();
            assert_eq!(
                signed_vol(aligned).signum(),
                before_sign,
                "SocketAlignment::{align:?} inverted triangle handedness (det != +1)"
            );
            if align == SocketAlignment::UprightEar {
                let min_z = aligned.vertices.iter().map(|v| v[2]).fold(f32::INFINITY, f32::min);
                let max_z = aligned.vertices.iter().map(|v| v[2]).fold(f32::NEG_INFINITY, f32::max);
                assert!(min_z.abs() < 1e-5, "UprightEar base should sit at z == 0, got {min_z}");
                let cut = min_z + (max_z - min_z) * 0.25;
                let root_pts: Vec<_> = aligned.vertices.iter().filter(|v| v[2] <= cut).collect();
                let cx = root_pts.iter().map(|v| v[0]).sum::<f32>() / root_pts.len() as f32;
                let cy = root_pts.iter().map(|v| v[1]).sum::<f32>() / root_pts.len() as f32;
                assert!(cx.abs() < 1e-4 && cy.abs() < 1e-4, "UprightEar root centroid off-center: ({cx}, {cy})");
            } else if align == SocketAlignment::RearTail {
                let min_z = aligned.vertices.iter().map(|v| v[2]).fold(f32::INFINITY, f32::min);
                let max_z = aligned.vertices.iter().map(|v| v[2]).fold(f32::NEG_INFINITY, f32::max);
                let cut = min_z + (max_z - min_z) * 0.25;
                let stem_pts: Vec<_> = aligned.vertices.iter().filter(|v| v[2] <= cut).collect();
                let cx = stem_pts.iter().map(|v| v[0]).sum::<f32>() / stem_pts.len() as f32;
                let cy = stem_pts.iter().map(|v| v[1]).sum::<f32>() / stem_pts.len() as f32;
                assert!(cx.abs() < 1e-4 && cy.abs() < 1e-4, "RearTail stem centroid off-center: ({cx}, {cy})");
            } else if align == SocketAlignment::SideEar {
                let min_z = aligned.vertices.iter().map(|v| v[2]).fold(f32::INFINITY, f32::min);
                let max_z = aligned.vertices.iter().map(|v| v[2]).fold(f32::NEG_INFINITY, f32::max);
                assert!(min_z.abs() < 1e-5, "SideEar root should sit at z == 0, got {min_z}");
                let cut = min_z + (max_z - min_z) * 0.22;
                let root_pts: Vec<_> = aligned.vertices.iter().filter(|v| v[2] <= cut).collect();
                let cx = root_pts.iter().map(|v| v[0]).sum::<f32>() / root_pts.len() as f32;
                let cy = root_pts.iter().map(|v| v[1]).sum::<f32>() / root_pts.len() as f32;
                assert!(cx.abs() < 1e-4 && cy.abs() < 1e-4, "SideEar root centroid off-center: ({cx}, {cy})");
            } else if align == SocketAlignment::FrontDrape {
                let min_z = aligned.vertices.iter().map(|v| v[2]).fold(f32::INFINITY, f32::min);
                let max_z = aligned.vertices.iter().map(|v| v[2]).fold(f32::NEG_INFINITY, f32::max);
                assert!(min_z < 0.0 && max_z > 0.0, "FrontDrape collar plane should straddle z == 0");
            }
        }
    }

    #[test]
    fn descriptor_provides_role_based_metrics_weights() {
        let mut catalog = crate::PartCatalog::starter_library();
        let eye_att = CreatureBlueprint::preset_biped()
            .attachments
            .into_iter()
            .find(|a| a.role == PartRole::VisionOrgan)
            .unwrap();
        let eye_part = PartBlueprint::from_attachment("Custom Eye", &eye_att).unwrap();
        let eye_desc = eye_part.descriptor("saved-eye");
        assert!(eye_desc.sensory_weight > 0.5 && eye_desc.armor_weight == 0.0 && eye_desc.unit_volume > 0.0);
        catalog.register(eye_desc);

        // Custom aquatic Fin .fpart gets zero airborne lift_weight, whereas a Wing .fpart gets lift.
        let tet = SourceMesh {
            vertices: vec![[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.25, 0.0], [0.0, 0.0, 0.3]],
            triangles: vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
            colors: vec![[220, 210, 200]; 4],
            rest: vec![],
            contacts: vec![],
        };
        let mut fin_part = PartBlueprint::from_mesh("Sail", tet.clone()).unwrap();
        fin_part.part.role = PartRole::WingOrFin;
        fin_part.part.design.tag = Some(crate::PartTag {
            label: "Sail".into(),
            category: crate::PartCategory::Wings,
            kind: "Fin".into(),
            paired: true,
        });
        let fin_desc = fin_part.descriptor("saved-fin");
        assert_eq!(fin_desc.lift_weight, 0.0);
        let mut bp = CreatureBlueprint::preset_blank();
        let mut fin_att = fin_part.part.clone();
        fin_att.part_id = "saved-fin".into();
        bp.attachments.push(fin_att);
        catalog.register(fin_desc);
        assert_eq!(crate::analyze_morphology(&bp, &catalog).glide_score, 0.0);

        let mut wing_part = PartBlueprint::from_mesh("Pinion", tet).unwrap();
        wing_part.part.role = PartRole::WingOrFin;
        assert!(wing_part.descriptor("saved-wing").lift_weight >= 0.5);
    }
}
