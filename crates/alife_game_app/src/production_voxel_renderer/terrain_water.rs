//! Mipmapped image builder for procedural island textures.
use super::*;
use bevy::{
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};

pub(super) fn image_with_mips(size: u32, mut pixels: Vec<[f32; 4]>, normal: bool, repeat: bool) -> Image {
    let mut data = Vec::with_capacity((size * size * 4 * 4 / 3) as usize);
    let mut width = size;
    let mut levels = 0;
    loop {
        for p in &pixels {
            let rgb = if normal {
                Vec3::new(p[0], p[1], p[2]) * 0.5 + Vec3::splat(0.5)
            } else {
                let s = Color::linear_rgb(p[0], p[1], p[2]).to_srgba();
                Vec3::new(s.red, s.green, s.blue)
            };
            data.extend(rgb.to_array().map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8));
            data.push(255);
        }
        levels += 1;
        if width == 1 {
            break;
        }
        let next = width / 2;
        let mut smaller = Vec::with_capacity((next * next) as usize);
        for y in 0..next {
            for x in 0..next {
                let mut average = Vec3::ZERO;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let p = pixels[((y * 2 + dy) * width + x * 2 + dx) as usize];
                        average += Vec3::new(p[0], p[1], p[2]) * 0.25;
                    }
                }
                if normal {
                    average = Vec3::new(average.x * 0.38, average.y * 0.38, average.z).normalize();
                }
                smaller.push([average.x, average.y, average.z, 1.0]);
            }
        }
        pixels = smaller;
        width = next;
    }
    let mut image = Image::new_uninit(
        Extent3d { width: size, height: size, depth_or_array_layers: 1 },
        TextureDimension::D2,
        if normal { TextureFormat::Rgba8Unorm } else { TextureFormat::Rgba8UnormSrgb },
        RenderAssetUsages::RENDER_WORLD,
    );
    image.texture_descriptor.mip_level_count = levels;
    image.data = Some(data);
    let address = if repeat { ImageAddressMode::Repeat } else { ImageAddressMode::ClampToEdge };
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: address,
        address_mode_v: address,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        ..default()
    });
    image
}
