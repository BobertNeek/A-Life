//! Tiny depth-buffer renderer for palette tiles and portable card previews.
//! It uses the editable meshes, independent of Bevy's GPU/readback schedule.
use super::*;
use ferracotta_core::{
    bake_body_mesh, bake_procedural_part_mesh, mesher::bake_limb_with_tip, mirror_baked_mesh_x, BakedMesh, MeshConfig,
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
        self.triangles.extend(m.indices.as_chunks::<3>().0.iter().map(|t| t.map(|i| start + i as usize)));
    }

    /// Gently lift very dark pigments on transparent palette tiles so black/charcoal parts
    /// stay readable against the dark tray without affecting creature card portraits.
    fn lift_palette(&mut self) {
        for c in &mut self.colors {
            let lum = c.dot(Vec3::new(0.299, 0.587, 0.114));
            let boost = ((0.38 - lum) / 0.38).clamp(0.0, 1.0);
            if boost > 0.0 {
                *c = (*c + Vec3::splat(0.14 * boost * boost) + Vec3::new(0.05, 0.08, 0.11) * boost)
                    .clamp(Vec3::ZERO, Vec3::ONE);
            }
        }
    }

    fn render(mut self, size: usize, backdrop: Option<&StudioTheme>) -> Vec<u8> {
        // Give exported cards clean contours even on a headless host.
        let supersample = size <= if backdrop.is_some() { 512 } else { 128 };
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
        let depth = self.rasterize(size, size, &mut rgba, &mut []);
        if backdrop.is_none() {
            shade_tile(&depth, &mut rgba, size);
        }
        if supersample {
            let stride = size * 4;
            for y in 0..size / 2 {
                for x in 0..size / 2 {
                    // Tray textures use straight alpha. Average the colour of
                    // covered samples only, so fine tips don't get dark fringes.
                    let at = y * 2 * stride + x * 8;
                    let offsets = [at, at + 4, at + stride, at + stride + 4];
                    let coverage = offsets.iter().filter(|&&i| rgba[i + 3] != 0).count() as u16;
                    let dst = y * stride / 2 + x * 4;
                    for k in 0..3 {
                        let sum = offsets.iter().map(|i| u16::from(rgba[i + k])).sum::<u16>();
                        rgba[dst + k] = ((sum + coverage / 2) / coverage.max(1)) as u8;
                    }
                    rgba[dst + 3] = ((255 * coverage + 2) / 4) as u8;
                }
            }
            rgba.truncate(size * size);
        }
        rgba
    }

    /// Optionally retain the nearest triangle number for paint and picking.
    pub fn rasterize(&self, width: usize, height: usize, rgba: &mut [u8], faces: &mut [u32]) -> Vec<f32> {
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
        depth
    }
}

// Contact shadows at the scale of the tile separate overlapping toes,
// feathers and folds. An empty neighbour is air, never an occluder.
fn shade_tile(depth: &[f32], rgba: &mut [u8], size: usize) {
    let step = (size / 42).max(1);
    for (i, &z) in depth.iter().enumerate() {
        if !z.is_finite() {
            continue;
        }
        let x = i % size;
        let y = i / size;
        let mut shadow = 0.;
        for r in [step, step * 2] {
            if x < r || y < r || x + r >= size || y + r >= size {
                continue;
            }
            for d in [r, r * size, r * (size - 1), r * (size + 1)] {
                // Compare opposing samples to reject a uniformly tilted surface.
                let a = (depth[i - d] - z) / r as f32;
                let b = (depth[i + d] - z) / r as f32;
                shadow += (a.max(-1.) + b.max(-1.) - 0.18).clamp(0., 1.);
            }
        }
        let key = 1.09 - 0.15 * y as f32 / size as f32 - shadow * 0.049;
        for c in &mut rgba[i * 4..i * 4 + 3] {
            *c = (f32::from(*c) * key).round() as u8;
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
    let (mut m, view) = if custom.is_none() && desc.id == "arm-fivefinger" {
        // Show the individual fingers at tray size. Placement still uses the full arm chain.
        (
            bake_procedural_part_mesh(&desc.id, desc.default_role, &coat),
            Quat::from_euler(EulerRot::XYZ, 0.17, -0.89, 0.08),
        )
    } else if let Some(chain) = &desc.default_limb_chain {
        let mut at = Vec3::new(0.16, 0., 0.);
        let mut joints = vec![at.to_array()];
        for (i, seg) in chain.segments.iter().enumerate() {
            // A three-quarter bend shows the hand in front of the shaft.
            // Keep saved poses intact, including the elbow and wrist angles.
            let angle = [-0.12_f32, 0.65, -0.56, 0.28][i % 4];
            let posed = match desc.default_role {
                PartRole::Tail => {
                    let u = (i as f32 + 0.5) / chain.segments.len() as f32;
                    let turn = if desc.id == "tail-scroll" { 4.2 * u - 1.2 } else { 0.5 * (u * 5.6 - 1.2).sin() };
                    Vec3::new(turn.sin(), -turn.cos(), 0.)
                }
                PartRole::ManipulatorLimb if desc.id == "arm-relaxed" => Vec3::new(0.05, -1., -0.22).normalize(),
                PartRole::ManipulatorLimb if i == 0 => Vec3::new(0.46, -0.83, -0.32).normalize(),
                PartRole::ManipulatorLimb => Vec3::new(-0.12, -0.51, -0.86).normalize(),
                _ => Vec3::new(angle.sin(), -angle.cos(), 0.),
            };
            let direction = custom
                .and_then(|part| part.design.joint_directions.get(i).copied())
                .map(Vec3::from_array)
                .unwrap_or(posed);
            at += direction * seg.length;
            joints.push(at.to_array());
        }
        let view = match desc.default_role {
            PartRole::Tail if desc.id == "tail-scroll" => Quat::from_rotation_z(1.45),
            PartRole::Tail if desc.id == "tail-fin" => Quat::from_euler(EulerRot::XYZ, 0.45, -0.85, 2.2),
            PartRole::Tail if desc.id == "tail-club" => Quat::from_euler(EulerRot::XYZ, 0.25, -0.65, 2.30),
            PartRole::Tail => Quat::from_rotation_z(2.38),
            // A flipper is almost edge-on at the angle that separates the fingers.
            PartRole::ManipulatorLimb if chain.end_effector == EndEffectorKind::Flipper => {
                Quat::from_euler(EulerRot::XYZ, 0.65, 2.7, 0.12)
            }
            PartRole::ManipulatorLimb if desc.id == "arm-relaxed" => Quat::from_euler(EulerRot::XYZ, 0.30, 3.62, 0.33),
            PartRole::ManipulatorLimb => Quat::from_euler(EulerRot::XYZ, -0.32, 3.89, -0.16),
            _ => Quat::from_euler(EulerRot::XYZ, -0.3, 2.37, 0.38),
        };
        let limb = match custom {
            Some(a) => ferracotta_core::mesher::bake_attached_limb(a, chain, &joints, false, 1., &coat).0,
            None => bake_limb_with_tip(&desc.id, &desc.id, &joints, chain, 1., &coat),
        };
        (limb, view)
    } else {
        let view = match desc.default_role {
            _ if matches!(desc.id.as_str(), "foot-flipper" | "foot-talon" | "foot-pad" | "foot-webbed") => {
                Quat::from_euler(EulerRot::XYZ, -0.45, -0.44, -0.6)
            }
            _ if desc.id == "foot-hoof" => {
                Quat::from_euler(EulerRot::XYZ, 0.36, -0.42, 0.) * Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)
            }
            _ if desc.id.starts_with("foot-") => {
                Quat::from_euler(EulerRot::XYZ, 0.74, -0.57, -0.09) * Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)
            }
            _ if matches!(
                desc.id.as_str(),
                "brow-arch" | "lash-fan" | "mouth-lips" | "tooth-incisor" | "tooth-fang"
            ) =>
            {
                Quat::from_euler(EulerRot::XYZ, 0.12, -0.29, 0.)
            }
            _ if desc.id.starts_with("tongue-") => Quat::from_euler(EulerRot::XYZ, 0.54, -0.85, 0.),
            _ if desc.id == "gill-external" => Quat::from_rotation_x(-1.38),
            _ if desc.id == "head-long" => Quat::from_euler(EulerRot::XYZ, 0.31, -1.29, 0.),
            _ if desc.id.starts_with("head-") => Quat::from_euler(EulerRot::XYZ, 0.14, -0.52, 0.),
            PartRole::ArmorOrOrnament
                if matches!(desc.id.as_str(), "shell-plate" | "shell-spiked" | "armor-shoulder") =>
            {
                Quat::from_euler(EulerRot::XYZ, -0.34, -0.54, -0.22)
            }
            PartRole::ArmorOrOrnament if desc.id == "shell-kiln" => Quat::from_rotation_y(-0.2),
            PartRole::ArmorOrOrnament if desc.id == "shell-spiral" => Quat::from_euler(EulerRot::XYZ, 0.45, -0.65, 0.),
            PartRole::ArmorOrOrnament if desc.id == "slime-mantle" => Quat::from_euler(EulerRot::XYZ, 0.58, -0.48, 0.),
            PartRole::ArmorOrOrnament if desc.id == "tuft-forelock" => {
                Quat::from_euler(EulerRot::XYZ, 0.22, std::f32::consts::PI - 0.42, 0.)
                    * Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)
            }
            PartRole::ArmorOrOrnament if desc.id == "horn-straight" => {
                Quat::from_rotation_z(-0.55) * Quat::from_euler(EulerRot::XYZ, 0.22, -1.12, 0.12)
            }
            PartRole::ArmorOrOrnament if desc.id == "horn-antler" => {
                Quat::from_rotation_z(-0.31) * Quat::from_rotation_x(-1.73)
            }
            PartRole::ArmorOrOrnament if desc.id.starts_with("horn-") && desc.id != "horn-crown" => {
                Quat::from_euler(EulerRot::XYZ, 0.22, -1.12, 0.12)
            }
            PartRole::WingOrFin if matches!(desc.id.as_str(), "fin-sunset" | "fin-dorsal") => {
                Quat::from_euler(EulerRot::XYZ, 0.14, -1.28, 0.) * Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)
            }
            PartRole::WingOrFin
                if matches!(desc.id.as_str(), "wing-bat" | "wing-feathered" | "wing-dragonfly" | "wing-butterfly") =>
            {
                Quat::from_euler(EulerRot::XYZ, 0.25, -0.35, 0.15) * Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)
            }
            PartRole::VisionOrgan if desc.id == "eye-stalk" => Quat::from_euler(EulerRot::XYZ, -0.55, -0.56, 0.),
            PartRole::HearingOrgan if desc.id == "ear-brush" => {
                Quat::from_rotation_y(-1.37) * Quat::from_rotation_x(-std::f32::consts::FRAC_PI_3)
            }
            PartRole::HearingOrgan if desc.id == "ear-fan" => Quat::from_rotation_y(-1.37),
            PartRole::HearingOrgan if desc.id == "ear-frill" => {
                Quat::from_rotation_z(1.17) * Quat::from_rotation_y(1.42)
            }
            PartRole::HearingOrgan if desc.id == "ear-floppy" => Quat::from_euler(EulerRot::XYZ, -0.24, -0.52, -0.22),
            PartRole::HearingOrgan => {
                Quat::from_euler(EulerRot::XYZ, -0.22, -1.85, 0.) * Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)
            }
            PartRole::VisionOrgan => Quat::from_rotation_y(-0.16),
            PartRole::Mouth if desc.id == "mouth-underbite" => Quat::from_euler(EulerRot::XYZ, 0.34, -0.45, 0.),
            PartRole::ChemicalSensor if desc.id == "whisker-tuft" => {
                Quat::from_rotation_z(-0.35) * Quat::from_euler(EulerRot::XYZ, 0.22, -0.59, 0.)
            }
            PartRole::Mouth | PartRole::ChemicalSensor => Quat::from_euler(EulerRot::XYZ, 0.22, -0.59, 0.),
            _ => Quat::from_euler(EulerRot::XYZ, -0.94, 0.54, 0.09),
        };
        if let Some(part) = custom.filter(|p| p.design.source.is_some()) {
            let mesh = part.design.source.as_ref().unwrap();
            let src_view = if part.design.frame == ferracotta_core::AttachmentFrame::Dorsal {
                Quat::from_euler(EulerRot::XYZ, 0.22, std::f32::consts::PI - 0.42, 0.)
                    * Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)
            } else if part.role == PartRole::HearingOrgan {
                Quat::from_rotation_z(-2.27) * Quat::from_rotation_y(-1.54)
            } else if part.role == PartRole::WingOrFin {
                Quat::from_euler(EulerRot::XYZ, 0.18, -0.32, 0.15) * Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)
            } else if part.role == PartRole::Tail {
                Quat::from_euler(EulerRot::XYZ, 0.14, -1.20, 0.)
            } else if part.design.tag.as_ref().is_some_and(|t| t.kind == "Ruff") {
                Quat::from_euler(EulerRot::XYZ, -0.04, -0.28, 0.)
            } else {
                Quat::from_euler(EulerRot::XYZ, 0.16, -0.36, 0.)
            };
            (part.design.bake_sculpt(mesh, &coat, &Default::default()), src_view)
        } else {
            (bake_procedural_part_mesh(&desc.id, desc.default_role, &coat), view)
        }
    };
    if let Some(a) = custom {
        a.design.deform(&mut m);
    }
    preview.add(&m, Transform::from_scale(Vec3::from_array(desc.default_scale)), view);
    preview.lift_palette();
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
                let (mesh, _) = ferracotta_core::mesher::bake_attached_limb(
                    a,
                    chain,
                    &limb.joints,
                    limb.mirrored,
                    a.scale.iter().sum::<f32>() / 3.,
                    &coat,
                );
                preview.add(&mesh, Transform::IDENTITY, view);
            }
            continue;
        }
        let anchors: Vec<_> = resolve_attachment_points(bp, &sdf, &pose, a)
            .into_iter()
            .map(|p| (p.position, p.normal, p.mirrored))
            .collect();
        let mut m = match &a.design.source {
            Some(src) => a.design.bake_sculpt(src, &coat, &bp.design.style),
            None => bake_procedural_part_mesh(&a.part_id, a.role, &coat),
        };
        a.design.deform(&mut m);
        for (p, n, mirror) in anchors {
            let tf = crate::runtime::attachment_transform(a, p, n, mirror);
            if a.design.source.is_some() && bp.design.stamp_count() > 0 {
                let mut painted = if mirror { mirror_baked_mesh_x(&m) } else { m.clone() };
                bp.design.paint_target(&mut painted, Some((a.id, mirror)));
                preview.add(&painted, tf, view)
            } else if mirror {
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
