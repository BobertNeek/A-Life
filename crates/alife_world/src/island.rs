//! Island terrain data shared by sampling and movement.
use crate::{LocomotionLimits, TerrainData, WorldTerrain};
use std::sync::OnceLock;

static TERRAIN: OnceLock<WorldTerrain> = OnceLock::new();
static TERRAIN_V2: OnceLock<WorldTerrain> = OnceLock::new();

pub const NURSERY_CENTER: alife_core::Vec3f = alife_core::Vec3f::new(95.0, 10.0, 185.0);
pub(crate) const ISLAND_V2_DIGEST: u64 = 10209319968907438224;

pub(crate) fn cached_island_terrain() -> Option<&'static WorldTerrain> {
    TERRAIN.get()
}

pub(crate) fn island_v2_terrain_ref() -> &'static WorldTerrain {
    TERRAIN_V2.get_or_init(|| decode(include_bytes!("../assets/island-v2.bin")))
}

pub fn island_terrain() -> WorldTerrain {
    TERRAIN.get_or_init(|| decode(include_bytes!("../assets/island-v1.bin"))).clone()
}

pub fn island_v2_terrain() -> WorldTerrain {
    island_v2_terrain_ref().clone()
}

fn decode(bytes: &[u8]) -> WorldTerrain {
    assert_eq!(&bytes[..8], b"HLAND001");
    let u32_at = |i| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as usize;
    let f32_at = |i| f32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
    let width = u32_at(8);
    let depth = u32_at(12);
    let count = u32_at(28);
    assert_eq!(bytes.len(), 32 + width * depth * 4 + count * 24);
    WorldTerrain::new(
        TerrainData {
            width,
            depth,
            origin_x: f32_at(16),
            origin_z: f32_at(20),
            spacing: f32_at(24),
            heights: (0..width * depth).map(|i| f32_at(32 + i * 4)).collect(),
            obstacles: (0..count)
                .map(|i| std::array::from_fn(|j| f32_at(32 + width * depth * 4 + i * 24 + j * 4)))
                .collect(),
            water_level: Some(0.0),
        },
        LocomotionLimits::default(),
    )
    .expect("validated island bake")
}

