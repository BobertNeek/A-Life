//! Shared terrain presentation types.

use std::collections::BTreeMap;

use alife_world::VoxelTileCoord;

use crate::VoxelMaterialKind;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ProductionTerrainSample {
    pub tile: VoxelTileCoord,
    pub material: VoxelMaterialKind,
    pub center_x: f32,
    pub center_z: f32,
    pub height: f32,
}

pub(crate) type ProductionTerrainSampleMap = BTreeMap<VoxelTileCoord, ProductionTerrainSample>;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TerrainAtlasUvRect {
    pub min: [f32; 2],
    pub max: [f32; 2],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TerrainAtlasLayout {
    pub tile_size: u32,
    pub gutter: u32,
    pub columns: u32,
    pub rows: u32,
}

impl TerrainAtlasLayout {
    pub const PRODUCTION: Self = Self { tile_size: 64, gutter: 2, columns: 4, rows: 4 };

    pub fn slot_rect(self, slot: u8) -> TerrainAtlasUvRect {
        assert!(u32::from(slot) < self.columns * self.rows);
        let cell = self.tile_size + self.gutter * 2;
        let (aw, ah) = ((self.columns * cell) as f32, (self.rows * cell) as f32);
        let (x, y) = (
            (u32::from(slot) % self.columns) * cell + self.gutter,
            (u32::from(slot) / self.columns) * cell + self.gutter,
        );
        TerrainAtlasUvRect {
            min: [x as f32 / aw, y as f32 / ah],
            max: [(x + self.tile_size) as f32 / aw, (y + self.tile_size) as f32 / ah],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TerrainSurfaceRole {
    Top,
    Cliff,
    Transition,
    Water,
}
