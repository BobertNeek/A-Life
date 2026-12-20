//! Tiny depth-buffer renderer for palette tiles and portable card previews.
//! It uses the editable meshes, independent of Bevy's GPU/readback schedule.
use super::*;
use ferracotta_core::{
    bake_body_mesh, bake_procedural_part_mesh, mesher::bake_profiled_limb, mirror_baked_mesh_x, BakedMesh, MeshConfig,
    PartDescriptor, PartRole,
};

#[derive(Default)]
pub(super) struct Preview {
    pub points: Vec<Vec3>,
    colors: Vec<Vec3>,
    pub triangles: Vec<[usize; 3]>,
}

impl Preview {
    pub fn add(&mut self, m: &BakedMesh, tf: Transform, view: Quat) {
        let start = self.points.len();
        for (i, ((&p, &n), &c)) in m.positions.iter().zip(&m.normals).zip(&m.colors).enumerate() {
            self.points.push(view * tf.transform_point(Vec3::from_array(p)));
            let n = (view * tf.rotation * (Vec3::from_array(n) / tf.scale)).normalize_or(Vec3::Z);
            let pigment = Vec3::new(c[0], c[1], c[2]);
            let diffuse = n.dot(Vec3::new(-0.46, 0.72, 0.51)).clamp(-0.5, 1.);
            let specular = n.dot(Vec3::new(-0.29, 0.46, 0.84)).clamp(0., 1.).powi(35);
            let rim = (1. - n.z.abs()).powi(3) * (0.54 + n.y * 0.44);
            let heat = m.emission.get(i).copied().unwrap_or(0.);
            self.colors.push(
                (pigment * (0.78 + 0.41 * diffuse + 0.22 * heat.sqrt())
                    + Vec3::new(0.49, 0.82, 1.) * rim * 0.63
                    + Vec3::splat(0.13 * specular))
                .clamp(Vec3::ZERO, Vec3::ONE),
            );
        }
        self.triangles.extend(m.indices.as_chunks::<3>().0.iter().map(|tri| tri.map(|i| start + i as usize)));
    }

    fn render(mut self, size: usize, backdrop: Option<&StudioTheme>) -> Vec<u8> {
        // Give exported cards clean contours even on a headless host.
        let supersample = backdrop.is_some() && size <= 512;
        let size = if supersample { size * 2 } else { size };
        let lo = self.points.iter().copied().fold(Vec3::INFINITY, Vec3::min);
        let hi = self.points.iter().copied().fold(Vec3::NEG_INFINITY, Vec3::max);
        let center = (lo + hi) * 0.5;
        let scale =
            size as f32 * (if backdrop.is_some() { 0.86 } else { 0.94 }) / (hi - lo).xy().max_element().max(0.0001);
        for p in &mut self.points {
            *p = (*p - center) * Vec3::new(scale, -scale, scale) + Vec3::new(size as f32 * 0.5, size as f32 * 0.5, 0.);
        }
        let mut rgba = vec![0; size * size * 4];
        if let Some(style) = backdrop {
            let dark = theme::v(style.backdrop);
            let halo = theme::v(style.halo);
            let floor = theme::v(style.floor);
            for (i, px) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let uv = Vec2::new((i % size) as f32, (i / size) as f32) / size as f32;
                let light = (1. - uv.distance_squared(Vec2::new(0.51, 0.446)) * 2.68).max(0.).powi(3);
                let ground = ((uv.y - 0.75) * 8.).clamp(0., 1.) * (1. - (uv.x - 0.5).abs() * 1.6);
                let shadow =
                    (1. - ((uv - Vec2::new(0.5, 0.92)) * Vec2::new(2.9, 22.)).length_squared()).max(0.).powi(2);
                let c = dark.lerp(halo, light).lerp(floor, ground * 0.76) * (1. - 0.85 * shadow);
                px.copy_from_slice(&[c.x as u8, c.y as u8, c.z as u8, 255]);
            }
        }
        self.rasterize(size, size, &mut rgba, &mut []);
        if supersample {
            let stride = size * 4;
            for y in 0..size / 2 {
                for x in 0..size / 2 {
                    for k in 0..4 {
                        let at = y * 2 * stride + x * 8 + k;
                        let sum = [0, 4, stride, stride + 4].iter().map(|i| u16::from(rgba[at + i])).sum::<u16>();
                        rgba[y * stride / 2 + x * 4 + k] = ((sum + 2) / 4) as u8;
                    }
                }
            }
            rgba.truncate(size * size);
        }
        rgba
    }

    /// Optionally retain the nearest triangle number for paint and picking.
    pub fn rasterize(&self, width: usize, height: usize, rgba: &mut [u8], faces: &mut [u32]) {
        let mut depth = vec![f32::NEG_INFINITY; width * height];
        for (face, &ids) in self.triangles.iter().enumerate() {
            let [a, b, c] = ids.map(|j| self.points[j]);
            let [u, v] = [(b - a).xy(), (c - a).xy()];
            let det = u.perp_dot(v);
            if det.abs() < 1.0e-6 {
                continue;
            }
            let lo = a.min(b).min(c).floor().max(Vec3::ZERO);
            let hi = a.max(b).max(c).ceil().min(Vec3::new(width as f32, height as f32, f32::MAX));
            let [ca, cb, cc] = ids.map(|j| self.colors[j]);
            for y in lo.y as usize..hi.y as usize {
                for x in lo.x as usize..hi.x as usize {
                    let d = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - a.xy();
                    let l = d.perp_dot(v) / det;
                    let m = u.perp_dot(d) / det;
                    if l < 0. || m < 0. || l + m > 1. {
                        continue;
                    }
                    let z = a.z + (b.z - a.z) * l + (c.z - a.z) * m;
                    let i = y * width + x;
                    if z <= depth[i] {
                        continue;
                    }
                    depth[i] = z;
                    if !faces.is_empty() {
                        faces[i] = face as u32;
                    }
                    let rgb = (ca + (cb - ca) * l + (cc - ca) * m) * 255.;
                    rgba[4 * i..4 * i + 4].copy_from_slice(&[rgb.x as u8, rgb.y as u8, rgb.z as u8, 255]);
                }
            }
        }
    }
}

pub(super) fn part(desc: &PartDescriptor, size: usize) -> Vec<u8> {
    draw_part(desc, None, size)
}

pub(super) fn recipe(item: &ferracotta_core::PartBlueprint, size: usize) -> Vec<u8> {
    draw_part(&item.descriptor(&item.part.part_id), Some(&item.part), size)
}

fn draw_part(desc: &PartDescriptor, custom: Option<&ModularAttachment>, size: usize) -> Vec<u8> {
    let base = COAT_THEMES[0].coat;
    let coat = custom.map_or(base, |part| part.coat(&base));
    let mut preview = Preview::default();
    let (mut m, view) = if let Some(chain) = &desc.default_limb_chain {
        let mut at = Vec3::new(0.16, 0., 0.);
        let mut joints = vec![at.to_array()];
        for (i, seg) in chain.segments.iter().enumerate() {
            let angle = [-0.08_f32, 0.48, -0.32, 0.26][i % 4];
            at += Vec3::new(angle.sin(), -angle.cos(), 0.) * seg.length;
            joints.push(at.to_array());
        }
        let view = if desc.default_role == PartRole::Tail {
            Quat::from_rotation_z(2.38)
        } else {
            Quat::from_euler(EulerRot::XYZ, 0.24, 2.5, 0.24)
        };
        (bake_profiled_limb(&desc.id, &joints, chain, 1., &coat), view)
    } else {
        let view = match desc.default_role {
            PartRole::ArmorOrOrnament if desc.id == "shell-kiln" => Quat::from_rotation_y(-0.2),
            PartRole::HearingOrgan if desc.id == "ear-frill" => {
                Quat::from_rotation_z(1.17) * Quat::from_rotation_y(1.42)
            }
            PartRole::HearingOrgan if desc.id == "ear-floppy" => {
                Quat::from_rotation_z(-0.35) * Quat::from_rotation_y(0.50)
            }
            PartRole::HearingOrgan if desc.id == "ear-round" => {
                Quat::from_rotation_z(-1.84) * Quat::from_rotation_y(-1.27)
            }
            PartRole::HearingOrgan if desc.id == "ear-fennec" => {
                Quat::from_rotation_z(-1.69) * Quat::from_rotation_y(-0.91)
            }
            PartRole::HearingOrgan if desc.id == "ear-imp" => {
                Quat::from_rotation_z(-2.24) * Quat::from_rotation_y(-1.38)
            }
            PartRole::HearingOrgan => Quat::from_rotation_z(-2.10) * Quat::from_rotation_y(-1.38),
            PartRole::VisionOrgan => Quat::from_rotation_y(-0.16),
            PartRole::Mouth | PartRole::ChemicalSensor => Quat::from_euler(EulerRot::XYZ, 0.22, -0.59, 0.),
            _ => Quat::from_euler(EulerRot::XYZ, -0.94, 0.54, 0.09),
        };
        if let Some(mesh) = custom.and_then(|p| p.design.source.as_ref()) {
            (mesh.bake(&[], &coat), Quat::from_euler(EulerRot::XYZ, 0.24, -0.38, 0.))
        } else {
            (bake_procedural_part_mesh(&desc.id, desc.default_role, &coat), view)
        }
    };
    if let Some(a) = custom {
        a.design.deform(&mut m);
    }
    preview.add(&m, Transform::from_scale(Vec3::from_array(desc.default_scale)), view);
    preview.render(size, None)
}

pub(super) fn portrait(bp: &CreatureBlueprint, size: usize, backdrop: Option<&StudioTheme>) -> Vec<u8> {
    portrait_at(bp, size, backdrop, std::f32::consts::PI + 0.51)
}

fn portrait_at(bp: &CreatureBlueprint, size: usize, backdrop: Option<&StudioTheme>, yaw: f32) -> Vec<u8> {
    let mut preview = Preview::default();
    let view = Quat::from_euler(EulerRot::XYZ, 0.11, yaw, 0.);
    let sdf = SpineSdf::from_blueprint(bp);
    let pose = solve_creature_pose(bp, AnimationActivity::Idle, 0., 0., 0.);
    preview.add(&bake_body_mesh(bp, MeshConfig::INTERACTIVE), Transform::IDENTITY, view);
    for a in &bp.attachments {
        if bp.design.region(a).is_some() {
            continue;
        }
        let coat = a.coat(&bp.coat);
        if let Some(chain) = &a.limb_chain {
            for limb in pose.limbs.iter().filter(|l| l.attachment_id == a.id) {
                let mesh = bake_profiled_limb(&a.part_id, &limb.joints, chain, a.scale.iter().sum::<f32>() / 3., &coat);
                preview.add(&mesh, Transform::IDENTITY, view);
            }
            continue;
        }
        let anchors: Vec<_> = if matches!(a.anchor, AttachmentAnchor::LimbJoint { .. }) {
            resolve_limb_joint_points(bp, &pose, &a.anchor, a.symmetry)
                .into_iter()
                .map(|p| (p.position, p.normal, p.mirrored))
                .collect()
        } else {
            sdf.resolve_anchor_scaled(&a.anchor, a.symmetry, a.scale)
                .into_iter()
                .map(|p| (p.position, p.normal, p.mirrored))
                .collect()
        };
        let mut m = match &a.design.source {
            Some(src) => src.bake(&[], &coat),
            None => bake_procedural_part_mesh(&a.part_id, a.role, &coat),
        };
        a.design.deform(&mut m);
        for (p, n, mirror) in anchors {
            let tf = crate::runtime::attachment_transform(p, n, mirror, a.rotation_xyz, a.scale);
            if mirror {
                preview.add(&mirror_baked_mesh_x(&m), tf, view)
            } else {
                preview.add(&m, tf, view)
            }
        }
    }
    preview.render(size, backdrop)
}

/// Render a 2x2 preview sheet on the CPU. The four views are front,
/// three-quarter, profile, and back. This is a plain PNG, not a card.
pub fn view_sheet(bp: &CreatureBlueprint, tile: usize) -> Result<Vec<u8>, String> {
    view_sheet_with_theme(bp, tile, &StudioTheme::default())
}

/// Render the portable sheet with a host's chosen studio background.
pub fn view_sheet_with_theme(bp: &CreatureBlueprint, tile: usize, style: &StudioTheme) -> Result<Vec<u8>, String> {
    use std::f32::consts::{FRAC_PI_2, PI};
    bp.validate().map_err(|e| e.to_string())?;
    if !(64..=1024).contains(&tile) {
        return Err("Use a view size from 64 to 1024".into());
    }
    let side = tile * 2;
    let mut rgba = vec![0u8; 4 * side * side];
    for (i, yaw) in [PI, PI + 0.51, PI + FRAC_PI_2, 0.].into_iter().enumerate() {
        let image = portrait_at(bp, tile, Some(style), yaw);
        for (y, row) in image.chunks_exact(tile * 4).enumerate() {
            let offset = 4 * ((y + tile * (i / 2)) * side + tile * (i % 2));
            rgba[offset..offset + row.len()].copy_from_slice(row);
        }
    }
    let mut png = vec![];
    let mut enc = png::Encoder::new(&mut png, side as u32, side as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut w = enc.write_header().map_err(|e| e.to_string())?;
    w.write_image_data(&rgba).map_err(|e| e.to_string())?;
    w.finish().map_err(|e| e.to_string())?;
    Ok(png)
}

#[test]
fn catalog_and_cards_have_visible_content() {
    let registry = CreaturePartRegistry::starter();
    for d in registry.catalog.iter() {
        let rgba = part(d, 64);
        let pixels = rgba.as_chunks::<4>().0.iter().filter(|p| p[3] != 0).count();
        assert!(pixels > 30, "empty thumbnail for {}", d.id);
    }
    let rgba = portrait(&CreatureBlueprint::preset_biped(), 96, None);
    assert!(rgba.as_chunks::<4>().0.iter().filter(|p| p[3] != 0).count() > 500);
}
