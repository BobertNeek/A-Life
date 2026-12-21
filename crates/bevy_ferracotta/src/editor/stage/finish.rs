//! Small, deterministic textures for the stage. Baked into shared images,
//! never evaluated by the creature shader or regenerated while posing.
use super::*;
use theme::{mix, v, Rgb};

fn noise(x: u32, y: u32) -> f32 {
    let n = x.wrapping_mul(0x6a09e667) ^ y.wrapping_mul(0x9e3779b9);
    let n = (n ^ (n >> 16)).wrapping_mul(0x7feb352d);
    (n ^ (n >> 15)) as f32 / u32::MAX as f32 - 0.5
}

fn edge(value: f32, low: f32, high: f32) -> f32 {
    let t = ((value - low) / (high - low)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn masonry(uv: Vec2, grain: f32) -> f32 {
    let y = uv.y * 23.;
    let row = y.floor() as u32;
    let x = uv.x * 19. + (row % 2) as f32 * 0.5;
    let slab = noise(x.floor() as u32, row);
    let joint = (0.5 - (x.fract() - 0.5).abs()) * 3.;
    let bevel = (0.5 - (y.fract() - 0.5).abs()).min(joint) + grain * 0.027;
    let relief = edge(bevel, 0., 0.115);
    let light = edge(y.fract(), 0.25, 1.) * (slab + 0.6);
    let visibility = edge(uv.y, 0.02, 0.34) * (1. - edge(uv.y, 0.55, 0.79)) * edge((uv.x - 0.52).abs(), 0.06, 0.17);
    ((slab * 22. + light * 14.) * relief - (1. - relief) * 18.) * visibility
}

fn image(width: u32, height: u32, shade: impl Fn(Vec2, f32) -> Vec3) -> Image {
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    let size = Vec2::new(width as f32, height as f32);
    for y in 0..height {
        for x in 0..width {
            let uv = (Vec2::new(x as f32, y as f32) + 0.5) / size;
            let c = shade(uv, noise(x, y));
            pixels.extend([c.x as u8, c.y as u8, c.z as u8, 255]);
        }
    }
    ui::image(width, height, pixels)
}

pub(super) fn backdrop(style: &StudioTheme, light: usize) -> Image {
    let (wall, halo, floor) = match light {
        1 => (
            mix(style.backdrop, [92, 56, 46], 0.5),
            mix(style.halo, [218, 162, 94], 0.76),
            mix(style.floor, [148, 91, 64], 0.56),
        ),
        2 => (
            mix(style.backdrop, [7, 23, 31], 0.68),
            mix(style.halo, [30, 111, 118], 0.8),
            mix(style.floor, [24, 67, 85], 0.78),
        ),
        3 => ([59, 59, 59], [157, 157, 157], [84, 84, 84]),
        _ => (style.backdrop, style.halo, style.floor),
    };
    let (wall, halo, floor) = (v(wall), v(halo), v(floor));
    let relief = f32::from(style.brickwork) / 255.;
    let warmth = v(style.rim) / v(style.rim).max_element().max(1.);
    image(896, 384, |uv, grain| {
        let d = ((uv - Vec2::new(0.543, 0.438)) * Vec2::new(2.05, 1.25)).length();
        let glow = (1. - edge(d, 0., 0.73)).powi(2);
        let foot = edge(uv.y, 0.67, 0.83);
        let sky = wall.lerp(halo, glow * 0.79);
        let ground = wall.lerp(floor, (1. - edge((uv.x - 0.54).abs(), 0., 0.45)) * (1.73 - uv.y));
        let relief = if relief > 0. { masonry(uv, grain) * relief } else { 0. };
        sky.lerp(ground, foot) + warmth * relief + Vec3::splat(grain * (3. + 3. * foot))
    })
}

/// Subtle stone grain and a soft pool of occlusion under the subject.
pub(super) fn stone() -> Image {
    image(512, 512, |uv, grain| {
        let r = (uv - Vec2::splat(0.5)).length() * 2.;
        let value = 254. - (1. - edge(r, 0.05, 0.82)) * 103. + grain * 35.;
        Vec3::splat(value)
    })
}

/// A theme color bound to one editor-only material, including Test Drive.
#[derive(Component)]
pub(in crate::editor) struct Seam;

#[derive(Component, Clone, Copy)]
pub(in crate::editor) struct Tint(pub fn(&StudioTheme) -> Rgb);

pub(in crate::editor) fn apply(
    style: Res<StudioTheme>,
    mut cameras: Query<&mut Camera, With<StudioCamera>>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    backgrounds: Query<&Backdrop>,
    surfaces: Query<(&Tint, &MeshMaterial3d<StandardMaterial>, Has<Seam>)>,
) {
    if !style.is_changed() {
        return;
    }
    for mut camera in &mut cameras {
        camera.clear_color = ClearColorConfig::Custom(theme::rgb(style.backdrop));
    }
    for bg in &backgrounds {
        for (i, handle) in bg.0.iter().enumerate() {
            if let Some(mut material) = materials.get_mut(handle) {
                material.base_color_texture = Some(images.add(backdrop(&style, i)));
            }
        }
    }
    for (tint, handle, seam) in &surfaces {
        if let Some(mut mat) = materials.get_mut(&handle.0) {
            mat.base_color = theme::rgb((tint.0)(&style)).with_alpha(mat.base_color.alpha());
            if seam {
                // Color the emissive seam in linear space for bloom.
                mat.emissive = mat.base_color.to_linear() * 1.45;
                mat.base_color = Color::BLACK;
            }
        }
    }
}
