//! Shared periodic wave field: RG surface slope, B bed caustics, A wave height.
use super::*;
use bevy::{
    asset::RenderAssetUsages,
    image::{ImageAddressMode, ImageSampler, ImageSamplerDescriptor},
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};
use foliage::scatter;

const N: usize = 256;

pub(super) fn texture() -> Image {
    let mut field = vec![Vec3::ZERO; N * N];
    let phase: Vec<Vec2> = (0..N).map(|i| Vec2::from_angle(std::f32::consts::TAU * i as f32 / N as f32)).collect();
    for i in 0..48 {
        let seed = i * 37;
        let k =
            (Vec2::from_angle(std::f32::consts::PI * scatter(seed)) * (3.0 + 34.0 * scatter(seed + 1).powi(2))).round();
        let offset = (scatter(seed + 2) * N as f32) as usize;
        let gain = 0.158 / (1.0 + 0.028 * k.length());
        let (slope, amp) = (k.normalize() * gain, gain * 5.0 / k.length());
        for (j, pt) in field.iter_mut().enumerate() {
            let idx = (k.x as isize * (j % N) as isize + k.y as isize * (j / N) as isize + offset as isize)
                .rem_euclid(N as isize) as usize;
            let w = phase[idx];
            *pt += (slope * w.x).extend(amp * w.y);
        }
    }
    let mut flux = vec![0.0; N * N];
    for (j, pt) in field.iter().enumerate() {
        let target = Vec2::new((j % N) as f32, (j / N) as f32) + pt.xy() * 6.5 + N as f32;
        let (base, f) = (target.floor().as_uvec2(), target.fract());
        for (dy, wy) in [1.0 - f.y, f.y].into_iter().enumerate() {
            for (dx, wx) in [1.0 - f.x, f.x].into_iter().enumerate() {
                flux[(base.y as usize + dy) % N * N + (base.x as usize + dx) % N] += wx * wy;
            }
        }
    }
    let mut bytes = Vec::with_capacity(N * N * 4);
    for (v, light) in field.into_iter().zip(flux) {
        bytes.extend([
            (127.5 + 107.0 * v.x) as u8,
            (127.5 + 107.0 * v.y) as u8,
            (light * 55.0) as u8,
            (127.5 + 90.0 * v.z) as u8,
        ]);
    }
    let mut image = Image::new(
        Extent3d { width: N as u32, height: N as u32, depth_or_array_layers: 1 },
        TextureDimension::D2,
        bytes,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        ..ImageSamplerDescriptor::linear()
    });
    materials::filter_terrain_texture_with_anisotropy(&mut image, 2);
    image
}
