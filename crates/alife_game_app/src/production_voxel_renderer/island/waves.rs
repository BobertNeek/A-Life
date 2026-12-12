//! Shared periodic wave field. RG is the surface slope, B is focused light on
//! the bed and A is wave height. All four water materials share the same mips.
use super::*;
use bevy::{
    asset::RenderAssetUsages,
    image::{ImageAddressMode, ImageSampler, ImageSamplerDescriptor},
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};

const N: usize = 256;

pub(super) fn texture() -> Image {
    use foliage::scatter;
    let mut field = vec![Vec3::ZERO; N * N];
    // Integer wave vectors close exactly at both tile seams. Sample the
    // derivatives analytically, before they are quantized into the texture.
    let phase: Vec<Vec2> = (0..N)
        .map(|i| Vec2::from_angle(std::f32::consts::TAU * i as f32 / N as f32))
        .collect();
    for i in 0..48 {
        let seed = i * 37;
        let angle = std::f32::consts::PI * scatter(seed);
        let k = (Vec2::from_angle(angle) * (3.0 + 34.0 * scatter(seed + 1).powi(2))).round();
        let offset = (scatter(seed + 2) * N as f32) as usize;
        let gain = 0.158 / (1.0 + 0.028 * k.length());
        let slope = k.normalize() * gain;
        let amplitude = gain * 5.0 / k.length();
        for (j, point) in field.iter_mut().enumerate() {
            let index = (k.x as isize * (j % N) as isize
                + k.y as isize * (j / N) as isize
                + offset as isize)
                .rem_euclid(N as isize);
            let wave = phase[index as usize];
            *point += (slope * wave.x).extend(amplitude * wave.y);
        }
    }
    // Refract a parallel bundle onto a shallow bottom. Deposit one unit
    // of light per ray, bilinearly, wrapping rays across the tile boundary.
    let mut flux = vec![0.0; N * N];
    for (j, point) in field.iter().enumerate() {
        let target = Vec2::new((j % N) as f32, (j / N) as f32) + point.xy() * 6.5 + N as f32;
        let base = target.floor().as_uvec2();
        let f = target.fract();
        for (dy, wy) in [1.0 - f.y, f.y].into_iter().enumerate() {
            for (dx, wx) in [1.0 - f.x, f.x].into_iter().enumerate() {
                flux[(base.y as usize + dy) % N * N + (base.x as usize + dx) % N] += wx * wy;
            }
        }
    }
    let mut bytes = Vec::with_capacity(N * N * 4);
    for (v, light) in field.into_iter().zip(flux) {
        bytes.extend([v.x, v.y].map(|s| (127.5 + 107.0 * s) as u8));
        bytes.push((light * 55.0) as u8);
        bytes.push((127.5 + 90.0 * v.z) as u8);
    }
    let mut image = Image::new(
        Extent3d {
            width: N as u32,
            height: N as u32,
            depth_or_array_layers: 1,
        },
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn filtered_water_preserves_flat_mean_and_concentrated_highlights() {
        let image = texture();
        assert_eq!(image.texture_descriptor.mip_level_count, 9);
        let bytes = image.data.unwrap();
        let base = &bytes[..N * N * 4];
        for channel in [0, 1, 3] {
            let average = bytes[bytes.len() - 4 + channel];
            assert!((121..=134).contains(&average));
            assert!(base.chunks_exact(4).any(|v| v[channel] > 182));
            assert!(base.chunks_exact(4).any(|v| v[channel] < 72));
        }
        assert!(base.chunks_exact(4).any(|v| v[2] == 255));
        assert!((37..=59).contains(&bytes[bytes.len() - 2]));
    }
}
