//! Tiny depth-buffer renderer for palette tiles and portable card previews.
//! It uses the editable meshes, independent of Bevy's GPU/readback schedule.
use super::*;
use creature_forge_core::{
    bake_body_mesh, bake_procedural_part_mesh, mesher::bake_profiled_limb, mirror_baked_mesh_x, BakedMesh, MeshConfig,
    PartDescriptor, PartRole,
};

#[derive(Default)]
struct Preview {
    points: Vec<Vec3>,
    colors: Vec<Vec3>,
    triangles: Vec<[usize; 3]>,
}

impl Preview {
    fn add(&mut self, m: &BakedMesh, tf: Transform, view: Quat) {
        let start = self.points.len();
        for ((&p, &n), &c) in m.positions.iter().zip(&m.normals).zip(&m.colors) {
            self.points.push(view * tf.transform_point(Vec3::from_array(p)));
            let n = (view * tf.rotation * (Vec3::from_array(n) / tf.scale)).normalize_or(Vec3::Z);
            let pigment = Vec3::new(c[0], c[1], c[2]);
            let diffuse = n.dot(Vec3::new(-0.46, 0.72, 0.51)).clamp(-0.5, 1.);
            let specular = n.dot(Vec3::new(-0.29, 0.46, 0.84)).clamp(0., 1.).powi(35);
            let rim = (1. - n.z.abs()).powi(3) * (0.54 + n.y * 0.44);
            self.colors.push(
                (pigment * (0.78 + 0.41 * diffuse)
                    + Vec3::new(0.49, 0.82, 1.) * rim * 0.63
                    + Vec3::splat(0.13 * specular))
                .clamp(Vec3::ZERO, Vec3::ONE),
            );
        }
        self.triangles.extend(m.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]].map(|i| start + i as usize)));
    }

    fn render(mut self, size: usize, backdrop: bool) -> Vec<u8> {
        let lo = self.points.iter().copied().fold(Vec3::INFINITY, Vec3::min);
        let hi = self.points.iter().copied().fold(Vec3::NEG_INFINITY, Vec3::max);
        let center = (lo + hi) * 0.5;
        let scale = size as f32 * (if backdrop { 0.86 } else { 0.94 }) / (hi - lo).xy().max_element().max(0.0001);
        for p in &mut self.points {
            *p = (*p - center) * Vec3::new(scale, -scale, scale) + Vec3::new(size as f32 * 0.5, size as f32 * 0.5, 0.);
        }
        let mut rgba = vec![0; size * size * 4];
        if backdrop {
            for (i, px) in rgba.chunks_exact_mut(4).enumerate() {
                let uv = Vec2::new((i % size) as f32, (i / size) as f32) / size as f32;
                let light = (1. - uv.distance(Vec2::new(0.51, 0.45)) * 1.45).clamp(0., 1.).powi(2);
                let c = Vec3::new(5., 15., 34.) + light * Vec3::new(9., 94., 112.);
                px.copy_from_slice(&[c.x as u8, c.y as u8, c.z as u8, 255]);
            }
        }
        let mut depth = vec![f32::NEG_INFINITY; size * size];
        for ids in self.triangles {
            let [a, b, c] = ids.map(|j| self.points[j]);
            let [u, v] = [(b - a).xy(), (c - a).xy()];
            let det = u.perp_dot(v);
            if det.abs() < 1.0e-6 {
                continue;
            }
            let lo = a.min(b).min(c).floor().max(Vec3::ZERO);
            let hi = a.max(b).max(c).ceil().min(Vec3::splat(size as f32));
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
                    let i = y * size + x;
                    if z <= depth[i] {
                        continue;
                    }
                    depth[i] = z;
                    let rgb = (ca + (cb - ca) * l + (cc - ca) * m) * 255.;
                    rgba[4 * i..4 * i + 4].copy_from_slice(&[rgb.x as u8, rgb.y as u8, rgb.z as u8, 255]);
                }
            }
        }
        rgba
    }
}

pub(super) fn part(desc: &PartDescriptor, size: usize) -> Vec<u8> {
    let coat = COAT_THEMES[0].coat;
    let mut preview = Preview::default();
    let (m, view) = if let Some(chain) = &desc.default_limb_chain {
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
            PartRole::HearingOrgan if desc.id == "ear-frill" => {
                Quat::from_rotation_z(1.17) * Quat::from_rotation_y(1.42)
            }
            PartRole::HearingOrgan if desc.id == "ear-floppy" => {
                Quat::from_rotation_z(-0.35) * Quat::from_rotation_y(0.50)
            }
            PartRole::HearingOrgan => Quat::from_rotation_z(-2.10) * Quat::from_rotation_y(-1.38),
            PartRole::VisionOrgan => Quat::from_rotation_y(-0.16),
            PartRole::Mouth | PartRole::ChemicalSensor => Quat::from_euler(EulerRot::XYZ, 0.22, -0.59, 0.),
            _ => Quat::from_euler(EulerRot::XYZ, -0.94, 0.54, 0.09),
        };
        (bake_procedural_part_mesh(&desc.id, desc.default_role, &coat), view)
    };
    preview.add(&m, Transform::IDENTITY, view);
    preview.render(size, false)
}

pub(super) fn portrait(bp: &CreatureBlueprint, size: usize, backdrop: bool) -> Vec<u8> {
    let mut preview = Preview::default();
    let view = Quat::from_euler(EulerRot::XYZ, 0.11, std::f32::consts::PI + 0.56, 0.);
    let sdf = SpineSdf::from_blueprint(bp);
    let pose = solve_creature_pose(bp, AnimationActivity::Idle, 0., 0., 0.);
    preview.add(&bake_body_mesh(bp, MeshConfig::INTERACTIVE), Transform::IDENTITY, view);
    for a in &bp.attachments {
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

#[test]
fn catalog_and_cards_have_visible_content() {
    let registry = CreaturePartRegistry::starter();
    for d in registry.catalog.iter() {
        let rgba = part(d, 64);
        let pixels = rgba.chunks_exact(4).filter(|p| p[3] != 0).count();
        assert!(pixels > 30, "empty thumbnail for {}", d.id);
    }
    let rgba = portrait(&CreatureBlueprint::preset_biped(), 96, false);
    assert!(rgba.chunks_exact(4).filter(|p| p[3] != 0).count() > 500);
}
