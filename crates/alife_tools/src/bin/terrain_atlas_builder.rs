use std::{env, error::Error, fs, path::PathBuf};

use alife_world::persistence::PortableAssetDigest;
use image::{imageops::FilterType, DynamicImage, ImageFormat, Rgba, RgbaImage};
use serde::Deserialize;

const TERRAIN_GENERATION_SCHEMA: &str = "alife.fvr11.terrain_material_generation.v1";
const OUTPUT_FILES: [&str; 3] = ["terrain_albedo_atlas.png", "terrain_normal_atlas.png", "terrain_orm_atlas.png"];

#[derive(Debug, Deserialize)]
struct TerrainGenerationConfig {
    schema: String,
    tile_size: u32,
    gutter: u32,
    grid_columns: u32,
    grid_rows: u32,
    slots: Vec<TerrainMaterialSlot>,
}

#[derive(Debug, Deserialize)]
struct TerrainMaterialSlot {
    id: String,
    albedo_detail: f32,
    albedo_blur_sigma: f32,
    normal_strength: f32,
    roughness: f32,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.len() != 3 {
        return Err(
            "usage: terrain_atlas_builder <source-sheet.png> <generation-config.json> <output-directory>".into()
        );
    }
    let source = image::open(&args[0])?.into_rgba8();
    let cfg: TerrainGenerationConfig = serde_json::from_str(&fs::read_to_string(&args[1])?)?;
    let out_dir = PathBuf::from(&args[2]);
    let (atlas_w, atlas_h) = validate_config(&cfg, &source)?;
    let (mut albedo, mut normal, mut orm) =
        (RgbaImage::new(atlas_w, atlas_h), RgbaImage::new(atlas_w, atlas_h), RgbaImage::new(atlas_w, atlas_h));
    let edge_blend = 8.min(cfg.tile_size / 4);

    for (index, slot) in cfg.slots.iter().enumerate() {
        let (col, row) = (index as u32 % cfg.grid_columns, index as u32 / cfg.grid_columns);
        let span = |len: u32, i: u32, n: u32| (u64::from(len) * u64::from(i) / u64::from(n)) as u32;
        let (x0, x1) = (span(source.width(), col, cfg.grid_columns), span(source.width(), col + 1, cfg.grid_columns));
        let (y0, y1) = (span(source.height(), row, cfg.grid_rows), span(source.height(), row + 1, cfg.grid_rows));
        let crop = image::imageops::crop_imm(&source, x0, y0, x1 - x0, y1 - y0).to_image();
        let wrapped = make_wrapped_tile(&crop, cfg.tile_size, edge_blend);
        let tile = soften_wrapped_tile(&wrapped, slot.albedo_detail, slot.albedo_blur_sigma, edge_blend);
        extrude_into_atlas(&mut albedo, &tile, col, row, cfg.gutter);
        extrude_into_atlas(&mut normal, &derive_normal_map(&tile, slot.normal_strength), col, row, cfg.gutter);
        extrude_into_atlas(&mut orm, &derive_orm_map(&tile, slot.roughness), col, row, cfg.gutter);
        println!("slot={index:02} id={} column={col} row={row}", slot.id);
    }

    fs::create_dir_all(&out_dir)?;
    for (file_name, atlas) in OUTPUT_FILES.iter().zip([albedo, normal, orm]) {
        let path = out_dir.join(file_name);
        DynamicImage::ImageRgba8(atlas).save_with_format(&path, ImageFormat::Png)?;
        println!(
            "output={} dimensions={atlas_w}x{atlas_h} bytes={} digest={}",
            path.display(),
            fs::metadata(&path)?.len(),
            PortableAssetDigest::for_file(&path)?.0
        );
    }
    Ok(())
}

fn validate_config(cfg: &TerrainGenerationConfig, source: &RgbaImage) -> Result<(u32, u32), Box<dyn Error>> {
    if cfg.schema != TERRAIN_GENERATION_SCHEMA {
        return Err(format!("unsupported terrain generation schema: {}", cfg.schema).into());
    }
    if cfg.tile_size == 0 || cfg.gutter == 0 || cfg.grid_columns == 0 || cfg.grid_rows == 0 {
        return Err("terrain atlas dimensions and gutter must be positive".into());
    }
    let cell = cfg
        .gutter
        .checked_mul(2)
        .and_then(|g| cfg.tile_size.checked_add(g))
        .ok_or("terrain cell dimensions overflow")?;
    let w = cfg.grid_columns.checked_mul(cell).ok_or("terrain atlas width overflow")?;
    let h = cfg.grid_rows.checked_mul(cell).ok_or("terrain atlas height overflow")?;
    let expected = usize::try_from(u64::from(cfg.grid_columns) * u64::from(cfg.grid_rows))?;
    if cfg.slots.len() != expected {
        return Err(format!("terrain config has {} slots; expected {expected}", cfg.slots.len()).into());
    }
    if source.width() < cfg.grid_columns || source.height() < cfg.grid_rows {
        return Err("terrain source sheet is smaller than its configured grid".into());
    }
    for s in &cfg.slots {
        if s.id.trim().is_empty()
            || !(0.0..=1.0).contains(&s.albedo_detail)
            || !(0.0..=4.0).contains(&s.albedo_blur_sigma)
            || !(0.0..=2.0).contains(&s.normal_strength)
            || !(0.0..=1.0).contains(&s.roughness)
        {
            return Err(format!("invalid terrain material slot: {}", s.id).into());
        }
    }
    Ok((w, h))
}

fn make_wrapped_tile(source: &RgbaImage, size: u32, blend: u32) -> RgbaImage {
    let mut tile = image::imageops::resize(source, size, size, FilterType::Lanczos3);
    let blend = blend.min(size / 2);
    for inset in 0..blend {
        let (opp, s) = (size - 1 - inset, 0.5 * (blend - inset) as f32 / blend as f32);
        for y in 0..size {
            let (l, r) = (*tile.get_pixel(inset, y), *tile.get_pixel(opp, y));
            tile.put_pixel(inset, y, mix_rgba(l, r, s));
            tile.put_pixel(opp, y, mix_rgba(r, l, s));
        }
    }
    for inset in 0..blend {
        let (opp, s) = (size - 1 - inset, 0.5 * (blend - inset) as f32 / blend as f32);
        for x in 0..size {
            let (t, b) = (*tile.get_pixel(x, inset), *tile.get_pixel(x, opp));
            tile.put_pixel(x, inset, mix_rgba(t, b, s));
            tile.put_pixel(x, opp, mix_rgba(b, t, s));
        }
    }
    tile
}

fn soften_wrapped_tile(source: &RgbaImage, detail_mix: f32, blur_sigma: f32, edge_blend: u32) -> RgbaImage {
    if blur_sigma <= f32::EPSILON || detail_mix >= 1.0 - f32::EPSILON {
        return source.clone();
    }
    let blurred = image::imageops::blur(source, blur_sigma);
    let softened = RgbaImage::from_fn(source.width(), source.height(), |x, y| {
        mix_rgba(*blurred.get_pixel(x, y), *source.get_pixel(x, y), detail_mix)
    });
    make_wrapped_tile(&softened, source.width(), edge_blend.min(source.width() / 2))
}

fn derive_normal_map(src: &RgbaImage, strength: f32) -> RgbaImage {
    let (w, h) = (src.width(), src.height());
    RgbaImage::from_fn(w, h, |x, y| {
        let nx = -(luminance(src.get_pixel((x + 1) % w, y)) - luminance(src.get_pixel((x + w - 1) % w, y))) * strength;
        let ny = -(luminance(src.get_pixel(x, (y + 1) % h)) - luminance(src.get_pixel(x, (y + h - 1) % h))) * strength;
        let inv = (nx * nx + ny * ny + 1.0_f32).sqrt().recip();
        Rgba([
            unit_channel(nx * inv * 0.5 + 0.5),
            unit_channel(ny * inv * 0.5 + 0.5),
            unit_channel(inv * 0.5 + 0.5),
            255,
        ])
    })
}

fn derive_orm_map(src: &RgbaImage, roughness: f32) -> RgbaImage {
    let (w, h) = (src.width(), src.height());
    RgbaImage::from_fn(w, h, |x, y| {
        let c = luminance(src.get_pixel(x, y));
        let avg = 0.25
            * (luminance(src.get_pixel((x + w - 1) % w, y))
                + luminance(src.get_pixel((x + 1) % w, y))
                + luminance(src.get_pixel(x, (y + h - 1) % h))
                + luminance(src.get_pixel(x, (y + 1) % h)));
        let ao = (0.82 + c * 0.16 - (avg - c).max(0.0) * 0.38).clamp(0.48, 1.0);
        let rough = (roughness + (0.5 - c) * 0.08).clamp(0.04, 1.0);
        Rgba([unit_channel(ao), unit_channel(rough), 0, 255])
    })
}

fn extrude_into_atlas(atlas: &mut RgbaImage, tile: &RgbaImage, col: u32, row: u32, gutter: u32) {
    assert_eq!(tile.width(), tile.height());
    let (size, cell) = (tile.width(), tile.width() + gutter * 2);
    let (ox, oy) = (col * cell, row * cell);
    assert!(ox + cell <= atlas.width() && oy + cell <= atlas.height());
    for cy in 0..cell {
        let sy = (cy as i64 - i64::from(gutter)).clamp(0, i64::from(size - 1)) as u32;
        for cx in 0..cell {
            let sx = (cx as i64 - i64::from(gutter)).clamp(0, i64::from(size - 1)) as u32;
            atlas.put_pixel(ox + cx, oy + cy, *tile.get_pixel(sx, sy));
        }
    }
}

fn mix_rgba(a: Rgba<u8>, b: Rgba<u8>, w: f32) -> Rgba<u8> {
    Rgba(std::array::from_fn(|i| (f32::from(a[i]) * (1.0 - w) + f32::from(b[i]) * w).round().clamp(0.0, 255.0) as u8))
}

fn luminance(p: &Rgba<u8>) -> f32 {
    (f32::from(p[0]) * 0.2126 + f32::from(p[1]) * 0.7152 + f32::from(p[2]) * 0.0722) / 255.0
}
fn unit_channel(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}
