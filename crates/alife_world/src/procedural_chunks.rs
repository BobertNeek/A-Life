//! Creature-anchored procedural world chunks.

use std::collections::{BTreeMap, BTreeSet};

use alife_core::{
    ContractError, ContractError::ScalarOutOfRange, ContractResult, NormalizedScalar, Vec3f, WorldEntityId,
};

use crate::WorldObjectKind;

pub const PROCEDURAL_WORLD_CHUNKS_SCHEMA: &str = "alife.ca44a.procedural_world_chunks.v1";
pub const PROCEDURAL_WORLD_CHUNKS_SCHEMA_VERSION: u16 = 1;
pub const DEFAULT_CHUNK_TILE_SIZE: i32 = 16;
pub const DEFAULT_ACTIVATION_RADIUS_CHUNKS: i32 = 2;
pub const DEFAULT_MAX_ACTIVE_CHUNKS: usize = 256;
pub const DEFAULT_MAX_ACTIVE_CONTENT_CANDIDATES: usize = 512;
pub const DEFAULT_MAX_CONTENT_CANDIDATES_PER_CHUNK: usize = 48;
pub const DEFAULT_VIRTUAL_HALF_EXTENT_CHUNKS: i32 = 128;
pub const PROCEDURAL_WORLD_CONTENT_SCHEMA: &str = "alife.ca44a.procedural_world_content.v1";
pub const PROCEDURAL_WORLD_CONTENT_SCHEMA_VERSION: u16 = 1;
pub const PROCEDURAL_CONTENT_ID_BASE: u64 = 8_800_000_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct ProceduralChunkCoord {
    pub x: i32,
    pub z: i32,
}
impl ProceduralChunkCoord {
    pub const fn new(x: i32, z: i32) -> Self {
        Self { x, z }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct ProceduralTileCoord {
    pub x: i32,
    pub z: i32,
}
impl ProceduralTileCoord {
    pub const fn new(x: i32, z: i32) -> Self {
        Self { x, z }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ProceduralBiomeKind {
    SafeGrass,
    SoilPath,
    ResourceGrove,
    HazardPressure,
    StoneRough,
    WaterLowland,
    SandBank,
}

impl ProceduralBiomeKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::SafeGrass => "safe-grass",
            Self::SoilPath => "soil-path",
            Self::ResourceGrove => "resource-grove",
            Self::HazardPressure => "hazard-pressure",
            Self::StoneRough => "stone-rough",
            Self::WaterLowland => "water-lowland",
            Self::SandBank => "sand-bank",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum ProceduralTerrainMaterial {
    SafeGrass,
    NeutralSoil,
    ResourceGrove,
    HazardPressure,
    StoneRough,
    Water,
    Sand,
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ProceduralWorldConfig {
    pub schema_version: u16,
    pub seed: u64,
    pub chunk_tile_size: i32,
    pub activation_radius_chunks: i32,
    pub max_active_chunks: usize,
    pub max_active_content_candidates: usize,
    pub virtual_half_extent_chunks: i32,
}

impl Default for ProceduralWorldConfig {
    fn default() -> Self {
        Self {
            schema_version: PROCEDURAL_WORLD_CHUNKS_SCHEMA_VERSION,
            seed: 4_242,
            chunk_tile_size: DEFAULT_CHUNK_TILE_SIZE,
            activation_radius_chunks: DEFAULT_ACTIVATION_RADIUS_CHUNKS,
            max_active_chunks: DEFAULT_MAX_ACTIVE_CHUNKS,
            max_active_content_candidates: DEFAULT_MAX_ACTIVE_CONTENT_CANDIDATES,
            virtual_half_extent_chunks: DEFAULT_VIRTUAL_HALF_EXTENT_CHUNKS,
        }
    }
}

impl ProceduralWorldConfig {
    pub fn validate(self) -> ContractResult<Self> {
        bail_if!(
            self.schema_version != PROCEDURAL_WORLD_CHUNKS_SCHEMA_VERSION
                || !(4..=64).contains(&self.chunk_tile_size)
                || !(0..=10).contains(&self.activation_radius_chunks)
                || !(1..=4096).contains(&self.max_active_chunks)
                || !(1..=8192).contains(&self.max_active_content_candidates)
                || self.virtual_half_extent_chunks < self.activation_radius_chunks
                || self.virtual_half_extent_chunks > 8192,
            ScalarOutOfRange
        );
        Ok(self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum ProceduralWorldContentKind {
    Food,
    Hazard,
    Obstacle,
    DressingProp,
}

impl ProceduralWorldContentKind {
    pub const fn alpha_art_role(self) -> &'static str {
        match self {
            Self::Food => "food",
            Self::Hazard => "hazard",
            Self::Obstacle => "rock-obstacle",
            Self::DressingProp => "prop-dressing",
        }
    }
    pub const fn world_object_kind(self) -> Option<WorldObjectKind> {
        match self {
            Self::Food => Some(WorldObjectKind::Food),
            Self::Hazard => Some(WorldObjectKind::Hazard),
            Self::Obstacle => Some(WorldObjectKind::Obstacle),
            Self::DressingProp => None,
        }
    }
    const fn id_discriminator(self) -> u64 {
        match self {
            Self::Food => 1,
            Self::Hazard => 2,
            Self::Obstacle => 3,
            Self::DressingProp => 4,
        }
    }
    const fn label(self) -> &'static str {
        match self {
            Self::Food => "procedural food",
            Self::Hazard => "procedural hazard",
            Self::Obstacle => "procedural rock",
            Self::DressingProp => "procedural dressing",
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ProceduralWorldContentCandidate {
    pub stable_id: WorldEntityId,
    pub label: String,
    pub kind: ProceduralWorldContentKind,
    pub world_object_kind: Option<WorldObjectKind>,
    pub alpha_art_role: String,
    pub tile: ProceduralTileCoord,
    pub chunk: ProceduralChunkCoord,
    pub material: ProceduralTerrainMaterial,
    pub anchor_stable_id: WorldEntityId,
    pub position: Vec3f,
    pub radius: f32,
    pub nutrition: f32,
    pub hazard_pain: f32,
}

impl ProceduralWorldContentCandidate {
    pub fn validate(&self) -> ContractResult<()> {
        self.stable_id.validate()?;
        self.anchor_stable_id.validate()?;
        self.position.validate()?;
        for v in [self.radius, self.nutrition, self.hazard_pain] {
            NormalizedScalar::new(v)?;
        }
        let valid_payload = match self.kind {
            ProceduralWorldContentKind::Food => self.nutrition > 0.0 && self.hazard_pain == 0.0,
            ProceduralWorldContentKind::Hazard => self.hazard_pain > 0.0 && self.nutrition == 0.0,
            ProceduralWorldContentKind::Obstacle | ProceduralWorldContentKind::DressingProp => {
                self.nutrition == 0.0 && self.hazard_pain == 0.0
            }
        };
        alife_core::reject_if(
            self.alpha_art_role != self.kind.alpha_art_role()
                || self.world_object_kind != self.kind.world_object_kind()
                || !valid_payload,
            ScalarOutOfRange,
        )
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ProceduralWorldContentReport {
    pub schema: String,
    pub schema_version: u16,
    pub seed: u64,
    pub active_chunk_count: usize,
    pub candidate_count: usize,
    pub skipped_due_to_cap: usize,
    pub candidates: Vec<ProceduralWorldContentCandidate>,
}

impl ProceduralWorldContentReport {
    pub fn validate(&self, config: ProceduralWorldConfig) -> ContractResult<()> {
        config.validate()?;
        bail_if!(
            self.schema != PROCEDURAL_WORLD_CONTENT_SCHEMA
                || self.schema_version != PROCEDURAL_WORLD_CONTENT_SCHEMA_VERSION
                || self.seed != config.seed
                || self.candidate_count != self.candidates.len()
                || self.candidate_count > config.max_active_content_candidates,
            ScalarOutOfRange
        );
        let mut seen = BTreeSet::new();
        for c in &self.candidates {
            c.validate()?;
            bail_if!(!seen.insert(c.stable_id.raw()), ContractError::InvalidId);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CreatureWorldAnchor {
    pub stable_id: WorldEntityId,
    pub position: Vec3f,
}

impl CreatureWorldAnchor {
    pub fn new(stable_id: WorldEntityId, position: Vec3f) -> ContractResult<Self> {
        Self { stable_id, position }.validate()
    }
    pub fn validate(self) -> ContractResult<Self> {
        self.stable_id.validate()?;
        self.position.validate()?;
        Ok(self)
    }
    pub fn tile_coord(self) -> ProceduralTileCoord {
        ProceduralTileCoord::new(self.position.x.round() as i32, self.position.z.round() as i32)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ProceduralActiveChunk {
    pub coord: ProceduralChunkCoord,
    pub anchor_stable_id: WorldEntityId,
    pub anchor_tile: ProceduralTileCoord,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ProceduralChunkActivationReport {
    pub schema: String,
    pub schema_version: u16,
    pub seed: u64,
    pub creature_anchor_count: usize,
    pub active_chunks: Vec<ProceduralActiveChunk>,
    pub skipped_due_to_cap: usize,
}

impl ProceduralChunkActivationReport {
    pub fn validate(&self, config: ProceduralWorldConfig) -> ContractResult<()> {
        config.validate()?;
        bail_if!(
            self.schema != PROCEDURAL_WORLD_CHUNKS_SCHEMA
                || self.schema_version != PROCEDURAL_WORLD_CHUNKS_SCHEMA_VERSION
                || self.seed != config.seed
                || self.active_chunks.len() > config.max_active_chunks,
            ScalarOutOfRange
        );
        let mut seen = BTreeSet::new();
        for c in &self.active_chunks {
            c.anchor_stable_id.validate()?;
            bail_if!(!seen.insert(c.coord), ContractError::InvalidId);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ProceduralTerrainSample {
    pub tile: ProceduralTileCoord,
    pub chunk: ProceduralChunkCoord,
    pub biome: ProceduralBiomeKind,
    pub material: ProceduralTerrainMaterial,
    pub resource_bias: f32,
    pub hazard_pressure: f32,
    pub roughness: f32,
    pub traversal_cost: f32,
}

impl ProceduralTerrainSample {
    pub fn validate(self) -> ContractResult<Self> {
        for v in [self.resource_bias, self.hazard_pressure, self.roughness, self.traversal_cost] {
            NormalizedScalar::new(v)?;
        }
        Ok(self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ProceduralMaterialCount {
    pub material: ProceduralTerrainMaterial,
    pub count: usize,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ProceduralChunkSummary {
    pub coord: ProceduralChunkCoord,
    pub dominant_material: ProceduralTerrainMaterial,
    pub material_counts: Vec<ProceduralMaterialCount>,
    pub average_resource_bias: f32,
    pub average_hazard_pressure: f32,
    pub tile_count: usize,
}

impl ProceduralChunkSummary {
    pub fn validate(&self, config: ProceduralWorldConfig) -> ContractResult<()> {
        config.validate()?;
        bail_if!(
            self.tile_count != (config.chunk_tile_size * config.chunk_tile_size) as usize
                || self.material_counts.is_empty(),
            ScalarOutOfRange
        );
        NormalizedScalar::new(self.average_resource_bias)?;
        NormalizedScalar::new(self.average_hazard_pressure)?;
        Ok(())
    }
}

pub(crate) fn chunks_in_view(
    config: ProceduralWorldConfig,
    tile: ProceduralTileCoord,
) -> ContractResult<impl Iterator<Item = ProceduralChunkCoord>> {
    let center = chunk_coord_for_tile(config, tile)?;
    let r = config.activation_radius_chunks;
    Ok((-r..=r)
        .flat_map(move |dz| (-r..=r).map(move |dx| ProceduralChunkCoord::new(center.x + dx, center.z + dz)))
        .filter(move |coord| chunk_in_virtual_extent(config, *coord)))
}

pub fn activate_procedural_chunks_around_creatures(
    config: ProceduralWorldConfig,
    anchors: &[CreatureWorldAnchor],
) -> ContractResult<ProceduralChunkActivationReport> {
    let config = config.validate()?;
    let mut valid_anchors: Vec<_> = anchors.iter().map(|a| a.validate()).collect::<Result<_, _>>()?;
    valid_anchors.sort_by_key(|a| a.stable_id.raw());
    let (mut active_chunks, mut seen, mut skipped_due_to_cap) = (Vec::new(), BTreeSet::new(), 0_usize);
    for anchor in &valid_anchors {
        let anchor_tile = anchor.tile_coord();
        for coord in chunks_in_view(config, anchor_tile)? {
            if !seen.insert(coord) {
                continue;
            }
            if active_chunks.len() >= config.max_active_chunks {
                skipped_due_to_cap = skipped_due_to_cap.saturating_add(1);
                continue;
            }
            active_chunks.push(ProceduralActiveChunk { coord, anchor_stable_id: anchor.stable_id, anchor_tile });
        }
    }
    active_chunks.sort_by_key(|c| (c.coord.x, c.coord.z, c.anchor_stable_id.raw()));
    let report = ProceduralChunkActivationReport {
        schema: PROCEDURAL_WORLD_CHUNKS_SCHEMA.into(),
        schema_version: PROCEDURAL_WORLD_CHUNKS_SCHEMA_VERSION,
        seed: config.seed,
        creature_anchor_count: valid_anchors.len(),
        active_chunks,
        skipped_due_to_cap,
    };
    report.validate(config)?;
    Ok(report)
}

pub fn sample_procedural_terrain_tile(
    config: ProceduralWorldConfig,
    tile: ProceduralTileCoord,
) -> ContractResult<ProceduralTerrainSample> {
    use ProceduralBiomeKind as B;
    use ProceduralTerrainMaterial as M;
    let config = config.validate()?;
    let chunk = chunk_coord_for_tile(config, tile)?;
    bail_if!(!chunk_in_virtual_extent(config, chunk), ContractError::InvalidBounds);
    let chunk_hash = seeded_hash(config.seed, chunk.x, chunk.z);
    let local_hash = seeded_hash(config.seed ^ 0xA11F_EC01_0DDB_A5E5, tile.x, tile.z);
    let path_band = (tile.z - tile.x.div_euclid(4)).abs() <= 1 || (tile.z + tile.x.div_euclid(6)).abs() <= 1;
    let in_disc = |cx: i64, cz: i64, r: i64| {
        let (dx, dz) = (i64::from(tile.x) - cx, i64::from(tile.z) - cz);
        dx * dx + dz * dz <= r * r
    };
    let in_rect = |x0, x1, z0, z1| (x0..=x1).contains(&tile.x) && (z0..=z1).contains(&tile.z);
    let origin_nursery = in_disc(0, 0, 22);
    let water_metric = (tile.z + tile.x.div_euclid(5) + 18).abs();
    let local_water = water_metric <= 2 || in_rect(-34, -18, -27, -16);
    let local_sand = water_metric <= 4 || in_rect(-38, -14, -30, -12);
    let hazard = in_disc(18, 8, 7) || in_rect(18, 30, 3, 16) || in_rect(18, 34, 4, 22);
    let grove = in_disc(8, -7, 8) || in_rect(-3, 7, -13, -5) || in_rect(8, 28, -24, -7);
    let stone = in_disc(-7, 4, 7) || in_rect(-15, -6, 0, 10) || in_rect(-28, -10, 6, 24);
    let biome = if local_water {
        B::WaterLowland
    } else if local_sand {
        B::SandBank
    } else if hazard {
        B::HazardPressure
    } else if grove {
        B::ResourceGrove
    } else if stone {
        B::StoneRough
    } else if origin_nursery {
        B::SafeGrass
    } else {
        match chunk_hash % 100 {
            0..=5 => B::WaterLowland,
            6..=13 => B::SandBank,
            14..=21 => B::HazardPressure,
            22..=36 => B::ResourceGrove,
            37..=48 => B::StoneRough,
            49..=63 => B::SoilPath,
            _ => B::SafeGrass,
        }
    };
    let material = if local_water && local_hash % 100 < 82 {
        M::Water
    } else if local_sand && local_hash % 100 < 72 {
        M::Sand
    } else if hazard {
        M::HazardPressure
    } else if grove {
        M::ResourceGrove
    } else if stone {
        M::StoneRough
    } else if origin_nursery {
        if path_band {
            M::NeutralSoil
        } else {
            M::SafeGrass
        }
    } else if path_band && biome != B::HazardPressure {
        M::NeutralSoil
    } else if let Some(blob) = procedural_blob_material(config, tile) {
        blob
    } else if biome == B::SoilPath || path_band {
        M::NeutralSoil
    } else {
        M::SafeGrass
    };
    let (resource_bias, hazard_pressure, roughness, traversal_cost) = match material {
        M::SafeGrass => (0.24, 0.04, 0.20, 0.18),
        M::NeutralSoil => (0.30, 0.06, 0.28, 0.22),
        M::ResourceGrove => (0.82, 0.05, 0.34, 0.26),
        M::HazardPressure => (0.08, 0.86, 0.60, 0.52),
        M::StoneRough => (0.14, 0.16, 0.78, 0.64),
        M::Water => (0.12, 0.10, 0.24, 0.44),
        M::Sand => (0.22, 0.07, 0.38, 0.30),
    };
    ProceduralTerrainSample { tile, chunk, biome, material, resource_bias, hazard_pressure, roughness, traversal_cost }
        .validate()
}

fn procedural_blob_material(
    config: ProceduralWorldConfig,
    tile: ProceduralTileCoord,
) -> Option<ProceduralTerrainMaterial> {
    use ProceduralTerrainMaterial as M;
    const CELL: i32 = 18;
    let (cell_x, cell_z) = (tile.x.div_euclid(CELL), tile.z.div_euclid(CELL));
    let mut best: Option<(i32, M)> = None;
    for cx in cell_x - 1..=cell_x + 1 {
        for cz in cell_z - 1..=cell_z + 1 {
            let hash = seeded_hash(config.seed ^ 0x71E5_AA55_5EED_CAFE, cx, cz);
            let material = match hash % 100 {
                0..=7 => M::HazardPressure,
                8..=19 => M::ResourceGrove,
                20..=30 => M::StoneRough,
                31..=37 => M::NeutralSoil,
                38..=41 => M::Sand,
                _ => continue,
            };
            let (dx, dz) = (
                tile.x - (cx * CELL + 3 + ((hash >> 8) % 12) as i32),
                tile.z - (cz * CELL + 3 + ((hash >> 16) % 12) as i32),
            );
            let r = 4 + ((hash >> 24) % 5) as i32;
            let dist_sq = dx * dx + dz * dz;
            if dist_sq <= r * r && best.is_none_or(|(d, _)| dist_sq < d) {
                best = Some((dist_sq, material));
            }
        }
    }
    best.map(|(_, m)| m)
}

pub fn procedural_chunk_summary(
    config: ProceduralWorldConfig,
    coord: ProceduralChunkCoord,
) -> ContractResult<ProceduralChunkSummary> {
    let config = config.validate()?;
    bail_if!(!chunk_in_virtual_extent(config, coord), ContractError::InvalidBounds);
    let (base_x, base_z) = (coord.x * config.chunk_tile_size, coord.z * config.chunk_tile_size);
    let (mut counts, mut resource_sum, mut hazard_sum, mut tile_count) =
        (BTreeMap::<ProceduralTerrainMaterial, usize>::new(), 0.0_f32, 0.0_f32, 0_usize);
    for dz in 0..config.chunk_tile_size {
        for dx in 0..config.chunk_tile_size {
            let s = sample_procedural_terrain_tile(config, ProceduralTileCoord::new(base_x + dx, base_z + dz))?;
            *counts.entry(s.material).or_default() += 1;
            resource_sum += s.resource_bias;
            hazard_sum += s.hazard_pressure;
            tile_count += 1;
        }
    }
    let dominant_material =
        counts.iter().max_by_key(|(m, c)| (**c, **m as u8)).map(|(m, _)| *m).ok_or(ScalarOutOfRange)?;
    let summary = ProceduralChunkSummary {
        coord,
        dominant_material,
        material_counts: counts
            .into_iter()
            .map(|(material, count)| ProceduralMaterialCount { material, count })
            .collect(),
        average_resource_bias: resource_sum / tile_count as f32,
        average_hazard_pressure: hazard_sum / tile_count as f32,
        tile_count,
    };
    summary.validate(config)?;
    Ok(summary)
}

pub fn generate_procedural_world_content(
    config: ProceduralWorldConfig,
    activation: &ProceduralChunkActivationReport,
) -> ContractResult<ProceduralWorldContentReport> {
    let config = config.validate()?;
    activation.validate(config)?;
    let (mut candidates, mut skipped_due_to_cap, mut seen_ids) = (Vec::new(), 0_usize, BTreeSet::new());
    let mut active_chunks = activation.active_chunks.clone();
    active_chunks.sort_by_key(|c| {
        let dx = c.coord.x * config.chunk_tile_size + config.chunk_tile_size / 2 - c.anchor_tile.x;
        let dz = c.coord.z * config.chunk_tile_size + config.chunk_tile_size / 2 - c.anchor_tile.z;
        (dx * dx + dz * dz, c.anchor_stable_id.raw(), c.coord.x, c.coord.z)
    });
    for active in &active_chunks {
        let (base_x, base_z, mut chunk_count) =
            (active.coord.x * config.chunk_tile_size, active.coord.z * config.chunk_tile_size, 0_usize);
        for dz in 0..config.chunk_tile_size {
            for dx in 0..config.chunk_tile_size {
                if chunk_count >= DEFAULT_MAX_CONTENT_CANDIDATES_PER_CHUNK {
                    continue;
                }
                let tile = ProceduralTileCoord::new(base_x + dx, base_z + dz);
                let sample = sample_procedural_terrain_tile(config, tile)?;
                let hash = seeded_hash(config.seed ^ 0xC0DE_C0DE_51A7_EED5, tile.x, tile.z);
                let Some(kind) = procedural_content_kind_for_sample(sample, hash) else { continue };
                if candidates.len() >= config.max_active_content_candidates {
                    skipped_due_to_cap = skipped_due_to_cap.saturating_add(1);
                    continue;
                }
                let stable_id = procedural_content_stable_id(config, kind, tile, &mut seen_ids)?;
                let candidate = procedural_world_content_candidate(stable_id, kind, sample, active, hash)?;
                candidate.validate()?;
                candidates.push(candidate);
                chunk_count = chunk_count.saturating_add(1);
            }
        }
    }
    candidates.sort_by_key(|c| c.stable_id.raw());
    let report = ProceduralWorldContentReport {
        schema: PROCEDURAL_WORLD_CONTENT_SCHEMA.into(),
        schema_version: PROCEDURAL_WORLD_CONTENT_SCHEMA_VERSION,
        seed: config.seed,
        active_chunk_count: activation.active_chunks.len(),
        candidate_count: candidates.len(),
        skipped_due_to_cap,
        candidates,
    };
    report.validate(config)?;
    Ok(report)
}

pub fn chunk_coord_for_tile(
    config: ProceduralWorldConfig,
    tile: ProceduralTileCoord,
) -> ContractResult<ProceduralChunkCoord> {
    let config = config.validate()?;
    Ok(ProceduralChunkCoord::new(tile.x.div_euclid(config.chunk_tile_size), tile.z.div_euclid(config.chunk_tile_size)))
}

fn chunk_in_virtual_extent(config: ProceduralWorldConfig, coord: ProceduralChunkCoord) -> bool {
    let ext = config.virtual_half_extent_chunks;
    (-ext..=ext).contains(&coord.x) && (-ext..=ext).contains(&coord.z)
}

fn procedural_content_kind_for_sample(
    sample: ProceduralTerrainSample,
    hash: u32,
) -> Option<ProceduralWorldContentKind> {
    use ProceduralTerrainMaterial as M;
    use ProceduralWorldContentKind as K;
    match sample.material {
        M::ResourceGrove if hash.is_multiple_of(4) => Some(K::Food),
        M::ResourceGrove if hash.is_multiple_of(2) => Some(K::DressingProp),
        M::HazardPressure if hash.is_multiple_of(8) => Some(K::Hazard),
        M::HazardPressure if hash.is_multiple_of(3) => Some(K::DressingProp),
        M::StoneRough if hash.is_multiple_of(5) => Some(K::Obstacle),
        M::StoneRough if hash.is_multiple_of(2) => Some(K::DressingProp),
        M::Water if hash.is_multiple_of(7) => Some(K::DressingProp),
        M::Sand if hash.is_multiple_of(3) => Some(K::DressingProp),
        M::SafeGrass | M::NeutralSoil if hash.is_multiple_of(2) => Some(K::DressingProp),
        _ => None,
    }
}

fn procedural_content_stable_id(
    config: ProceduralWorldConfig,
    kind: ProceduralWorldContentKind,
    tile: ProceduralTileCoord,
    seen_ids: &mut BTreeSet<u64>,
) -> ContractResult<WorldEntityId> {
    let disc = kind.id_discriminator();
    for salt in 0..16_u64 {
        let hash = seeded_hash(config.seed ^ (disc << 48) ^ salt, tile.x, tile.z) as u64;
        let raw = PROCEDURAL_CONTENT_ID_BASE + disc * 1_000_000_000 + (hash % 900_000_000);
        if seen_ids.insert(raw) {
            return WorldEntityId(raw).validate();
        }
    }
    Err(ContractError::InvalidId)
}

fn procedural_world_content_candidate(
    stable_id: WorldEntityId,
    kind: ProceduralWorldContentKind,
    sample: ProceduralTerrainSample,
    active_chunk: &ProceduralActiveChunk,
    hash: u32,
) -> ContractResult<ProceduralWorldContentCandidate> {
    let (ox, oz) = ((((hash % 17) as f32) - 8.0) / 24.0, ((((hash / 17) % 17) as f32) - 8.0) / 24.0);
    let (radius, nutrition, hazard_pain) = match kind {
        ProceduralWorldContentKind::Food => (0.44, 0.70 + ((hash % 19) as f32) / 100.0, 0.0),
        ProceduralWorldContentKind::Hazard => (0.58, 0.0, 0.55 + ((hash % 23) as f32) / 100.0),
        ProceduralWorldContentKind::Obstacle => (0.66, 0.0, 0.0),
        ProceduralWorldContentKind::DressingProp => (0.36, 0.0, 0.0),
    };
    let candidate = ProceduralWorldContentCandidate {
        stable_id,
        label: format!("{} {}", kind.label(), stable_id.raw()),
        kind,
        world_object_kind: kind.world_object_kind(),
        alpha_art_role: kind.alpha_art_role().into(),
        tile: sample.tile,
        chunk: sample.chunk,
        material: sample.material,
        anchor_stable_id: active_chunk.anchor_stable_id,
        position: Vec3f::new(sample.tile.x as f32 + ox, 0.0, sample.tile.z as f32 + oz),
        radius,
        nutrition: nutrition.min(0.95),
        hazard_pain: hazard_pain.min(0.95),
    };
    candidate.validate()?;
    Ok(candidate)
}

fn seeded_hash(seed: u64, x: i32, z: i32) -> u32 {
    let mut v = seed
        ^ ((x as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ ((z as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((v ^ (v >> 31)) & 0xFFFF_FFFF) as u32
}
