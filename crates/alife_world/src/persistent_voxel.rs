//! Renderer-independent persistent voxel world state.

use std::collections::BTreeSet;

use alife_core::{
    ContractError::{InvalidId, ScalarOutOfRange},
    ContractResult, Vec3f, WorldEntityId,
};
use serde::{Deserialize, Serialize};

use crate::{
    persistence::PortableAssetDigest,
    procedural_chunks::{
        activate_procedural_chunks_around_creatures, generate_procedural_world_content, procedural_chunk_summary,
        CreatureWorldAnchor, ProceduralBiomeKind, ProceduralChunkCoord, ProceduralTerrainMaterial, ProceduralTileCoord,
        ProceduralWorldConfig, ProceduralWorldContentKind, DEFAULT_MAX_ACTIVE_CONTENT_CANDIDATES,
        DEFAULT_VIRTUAL_HALF_EXTENT_CHUNKS,
    },
    WorldObject, WorldObjectKind, WorldSaveState,
};

pub const FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA: &str = "alife.fvr02.persistent_voxel_world.v1";
pub const FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA_VERSION: u16 = 1;
pub const FVR02_GENERATOR_RULESET_ID: &str = "alife.fvr02.internal_procedural_voxel.v1";
pub const FVR02_GENERATOR_RULESET_VERSION: u16 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct VoxelChunkCoord {
    pub x: i32,
    pub z: i32,
}

impl VoxelChunkCoord {
    pub const fn new(x: i32, z: i32) -> Self {
        Self { x, z }
    }
    pub fn for_tile(chunk_tile_size: u16, tile: VoxelTileCoord) -> Self {
        let size = i32::from(chunk_tile_size);
        Self { x: tile.x.div_euclid(size), z: tile.z.div_euclid(size) }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct VoxelTileCoord {
    pub x: i32,
    pub z: i32,
}

impl VoxelTileCoord {
    pub const fn new(x: i32, z: i32) -> Self {
        Self { x, z }
    }
}

macro_rules! xz_bijection {
    ($a:ident, $b:ident) => {
        impl From<$a> for $b {
            fn from(v: $a) -> Self {
                Self::new(v.x, v.z)
            }
        }
        impl From<$b> for $a {
            fn from(v: $b) -> Self {
                Self::new(v.x, v.z)
            }
        }
    };
}
xz_bijection!(ProceduralChunkCoord, VoxelChunkCoord);
xz_bijection!(ProceduralTileCoord, VoxelTileCoord);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum VoxelBiomeId {
    SafeGrass,
    SoilPath,
    ResourceGrove,
    HazardPressure,
    StoneRough,
    WaterLowland,
    SandBank,
}

impl From<ProceduralBiomeKind> for VoxelBiomeId {
    fn from(v: ProceduralBiomeKind) -> Self {
        match v {
            ProceduralBiomeKind::SafeGrass => Self::SafeGrass,
            ProceduralBiomeKind::SoilPath => Self::SoilPath,
            ProceduralBiomeKind::ResourceGrove => Self::ResourceGrove,
            ProceduralBiomeKind::HazardPressure => Self::HazardPressure,
            ProceduralBiomeKind::StoneRough => Self::StoneRough,
            ProceduralBiomeKind::WaterLowland => Self::WaterLowland,
            ProceduralBiomeKind::SandBank => Self::SandBank,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum VoxelTerrainMaterialId {
    SafeGrass,
    NeutralSoil,
    ResourceGrove,
    HazardPressure,
    StoneRough,
    Water,
    Sand,
    CultivatedResource,
    HazardCrystal,
}

impl From<ProceduralTerrainMaterial> for VoxelTerrainMaterialId {
    fn from(v: ProceduralTerrainMaterial) -> Self {
        match v {
            ProceduralTerrainMaterial::SafeGrass => Self::SafeGrass,
            ProceduralTerrainMaterial::NeutralSoil => Self::NeutralSoil,
            ProceduralTerrainMaterial::ResourceGrove => Self::ResourceGrove,
            ProceduralTerrainMaterial::HazardPressure => Self::HazardPressure,
            ProceduralTerrainMaterial::StoneRough => Self::StoneRough,
            ProceduralTerrainMaterial::Water => Self::Water,
            ProceduralTerrainMaterial::Sand => Self::Sand,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PersistentVoxelProfileId {
    MinimumSettings30x30,
    MinSpecComfort1080p,
    Balanced1080p,
    HighSpecScaleUp,
    ResearchScale,
}

impl PersistentVoxelProfileId {
    pub const fn budget(self) -> PersistentVoxelProfileBudget {
        let (pop, fps, radius, cap, cand, extent_mul, hot, warm, cold) = match self {
            Self::MinimumSettings30x30 => (30, 30, 2, 128, 512, 1, 4, 12, 14),
            Self::MinSpecComfort1080p => (30, 60, 4, 256, 768, 1, 8, 16, 6),
            Self::Balanced1080p => (50, 60, 5, 384, 1024, 1, 12, 24, 14),
            Self::HighSpecScaleUp => (100, 60, 8, 768, 2048, 2, 24, 64, 412),
            Self::ResearchScale => (250, 30, 10, 1024, 4096, 4, 32, 128, 340),
        };
        PersistentVoxelProfileBudget {
            profile_id: self,
            default_population: pop,
            target_fps: fps,
            chunk_tile_size: 16,
            activation_radius_chunks: radius,
            active_chunk_cap: cap,
            max_content_candidates: cand,
            virtual_half_extent_chunks: DEFAULT_VIRTUAL_HALF_EXTENT_CHUNKS * extent_mul,
            hot_brain_slots: hot,
            warm_brain_slots: warm,
            cold_brain_slots: cold,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersistentVoxelProfileBudget {
    pub profile_id: PersistentVoxelProfileId,
    pub default_population: u16,
    pub target_fps: u16,
    pub chunk_tile_size: u16,
    pub activation_radius_chunks: u16,
    pub active_chunk_cap: u16,
    pub max_content_candidates: u16,
    pub virtual_half_extent_chunks: i32,
    pub hot_brain_slots: u16,
    pub warm_brain_slots: u16,
    pub cold_brain_slots: u16,
}

impl PersistentVoxelProfileBudget {
    fn procedural_config(self, world_seed: u64) -> ProceduralWorldConfig {
        ProceduralWorldConfig {
            schema_version: crate::PROCEDURAL_WORLD_CHUNKS_SCHEMA_VERSION,
            seed: world_seed,
            chunk_tile_size: i32::from(self.chunk_tile_size),
            activation_radius_chunks: i32::from(self.activation_radius_chunks),
            max_active_chunks: usize::from(self.active_chunk_cap),
            max_active_content_candidates: usize::from(self.max_content_candidates)
                .max(DEFAULT_MAX_ACTIVE_CONTENT_CANDIDATES.min(usize::from(self.active_chunk_cap))),
            virtual_half_extent_chunks: self.virtual_half_extent_chunks,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoxelChunkKey {
    pub coord: VoxelChunkCoord,
    pub chunk_seed: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoxelChunkSignature(pub String);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoxelGeneratorDescriptor {
    pub seed: u64,
    pub ruleset_id: String,
    pub ruleset_version: u16,
    pub output_digest: PortableAssetDigest,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoxelTileEdit {
    pub tile: VoxelTileCoord,
    pub material: VoxelTerrainMaterialId,
    pub biome: VoxelBiomeId,
    pub elevation_delta: i16,
    pub resource_bias_override: Option<f32>,
    pub hazard_pressure_override: Option<f32>,
    pub author_stable_id: Option<WorldEntityId>,
    pub reason: String,
}

impl VoxelTileEdit {
    fn validate(&self) -> ContractResult<()> {
        bail_if!(self.reason.is_empty() || self.reason.len() > 96, InvalidId);
        if let Some(id) = self.author_stable_id {
            id.validate()?;
        }
        for value in [self.resource_bias_override, self.hazard_pressure_override].into_iter().flatten() {
            validate_unit(value)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirtyVoxelRegion {
    pub chunk: VoxelChunkCoord,
    pub min_tile: VoxelTileCoord,
    pub max_tile: VoxelTileCoord,
    pub generation: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoxelMaterialCount {
    pub material: VoxelTerrainMaterialId,
    pub count: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterializedVoxelChunkMetadata {
    pub key: VoxelChunkKey,
    pub coord: VoxelChunkCoord,
    pub dominant_material: VoxelTerrainMaterialId,
    pub material_counts: Vec<VoxelMaterialCount>,
    pub average_resource_bias: f32,
    pub average_hazard_pressure: f32,
    pub tile_count: usize,
    pub signature: VoxelChunkSignature,
    pub saved_edit_count: usize,
    pub dirty_generation: u64,
    pub resident_profile: PersistentVoxelProfileId,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreatureVoxelAnchorRef {
    pub stable_id: WorldEntityId,
    pub tile: VoxelTileCoord,
    pub chunk: VoxelChunkCoord,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldObjectVoxelRef {
    pub stable_id: WorldEntityId,
    pub kind: WorldObjectKind,
    pub tile: VoxelTileCoord,
    pub chunk: VoxelChunkCoord,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersistentVoxelWorldSaveState {
    pub schema: String,
    pub schema_version: u16,
    pub world_seed: u64,
    pub generator: VoxelGeneratorDescriptor,
    pub profile_id: PersistentVoxelProfileId,
    pub profile_budget: PersistentVoxelProfileBudget,
    pub selected_backend_mode: String,
    pub visual_profile_reference: String,
    pub minimum_settings_budget_overrides: Vec<String>,
    pub scale_up_budget_overrides: Vec<String>,
    pub asset_manifest_refs: Vec<String>,
    pub creature_anchors: Vec<CreatureVoxelAnchorRef>,
    pub world_resource_refs: Vec<WorldObjectVoxelRef>,
    pub world_hazard_refs: Vec<WorldObjectVoxelRef>,
    pub materialized_chunks: Vec<MaterializedVoxelChunkMetadata>,
    pub materialized_chunk_count: usize,
    pub saved_edits: Vec<VoxelTileEdit>,
    pub dirty_regions: Vec<DirtyVoxelRegion>,
}

impl PersistentVoxelWorldSaveState {
    pub fn validate(&self) -> ContractResult<()> {
        let canonical_budget = self.profile_id.budget();
        bail_if!(
            self.schema != FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA
                || self.schema_version != FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA_VERSION
                || self.world_seed == 0
                || self.profile_budget != canonical_budget
                || self.generator != generator_descriptor(self.world_seed, canonical_budget)
                || self.materialized_chunk_count != self.materialized_chunks.len()
                || self.materialized_chunk_count > usize::from(self.profile_budget.active_chunk_cap)
                || self.selected_backend_mode.is_empty()
                || self.visual_profile_reference.is_empty(),
            ScalarOutOfRange
        );
        self.generator.output_digest.validate_format().map_err(|_| ScalarOutOfRange)?;
        let mut chunks = BTreeSet::new();
        for chunk in &self.materialized_chunks {
            bail_if!(!chunks.insert(chunk.coord) || chunk.coord != chunk.key.coord, InvalidId);
            validate_unit(chunk.average_resource_bias)?;
            validate_unit(chunk.average_hazard_pressure)?;
            bail_if!(chunk.tile_count == 0 || chunk.material_counts.is_empty(), ScalarOutOfRange);
        }
        for edit in &self.saved_edits {
            edit.validate()?;
        }
        for anchor in &self.creature_anchors {
            anchor.stable_id.validate()?;
        }
        for r in self.world_resource_refs.iter().chain(&self.world_hazard_refs) {
            r.stable_id.validate()?;
        }
        Ok(())
    }
    fn sorted_materialized_chunks(&mut self) {
        self.materialized_chunks.sort_by_key(|c| c.coord);
        self.materialized_chunk_count = self.materialized_chunks.len();
    }
}

#[derive(Debug, Clone)]
pub struct PersistentVoxelWorldBackend {
    state: PersistentVoxelWorldSaveState,
}

impl PersistentVoxelWorldBackend {
    pub fn new(world_seed: u64, profile_id: PersistentVoxelProfileId) -> ContractResult<Self> {
        bail_if!(world_seed == 0, InvalidId);
        let profile_budget = profile_id.budget();
        let state = PersistentVoxelWorldSaveState {
            schema: FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA.into(),
            schema_version: FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA_VERSION,
            world_seed,
            generator: generator_descriptor(world_seed, profile_budget),
            profile_id,
            profile_budget,
            selected_backend_mode: "persistent-world-cpu-oracle".into(),
            visual_profile_reference: format!("{profile_id:?}"),
            minimum_settings_budget_overrides: Vec::new(),
            scale_up_budget_overrides: Vec::new(),
            asset_manifest_refs: Vec::new(),
            creature_anchors: Vec::new(),
            world_resource_refs: Vec::new(),
            world_hazard_refs: Vec::new(),
            materialized_chunks: Vec::new(),
            materialized_chunk_count: 0,
            saved_edits: Vec::new(),
            dirty_regions: Vec::new(),
        };
        state.validate()?;
        Ok(Self { state })
    }
    pub fn from_save_state(state: PersistentVoxelWorldSaveState) -> ContractResult<Self> {
        state.validate()?;
        Ok(Self { state })
    }
    pub fn from_world_save(world: &WorldSaveState, profile_id: PersistentVoxelProfileId) -> ContractResult<Self> {
        let mut backend = Self::new(world.seed, profile_id)?;
        let size = backend.state.profile_budget.chunk_tile_size;
        let obj_ref = |o: &WorldObject| -> ContractResult<WorldObjectVoxelRef> {
            let tile = tile_for_position(o.position);
            Ok(WorldObjectVoxelRef {
                stable_id: o.id.validate()?,
                kind: o.kind,
                tile,
                chunk: VoxelChunkCoord::for_tile(size, tile),
            })
        };
        for o in &world.objects {
            match o.kind {
                WorldObjectKind::Agent => {
                    let tile = tile_for_position(o.position);
                    backend.state.creature_anchors.push(CreatureVoxelAnchorRef {
                        stable_id: o.id.validate()?,
                        tile,
                        chunk: VoxelChunkCoord::for_tile(size, tile),
                    });
                }
                WorldObjectKind::Food => backend.state.world_resource_refs.push(obj_ref(o)?),
                WorldObjectKind::Hazard => backend.state.world_hazard_refs.push(obj_ref(o)?),
                _ => {}
            }
        }
        let anchors: Vec<_> = backend
            .state
            .creature_anchors
            .iter()
            .map(|a| CreatureWorldAnchor::new(a.stable_id, Vec3f::new(a.tile.x as f32, 0.0, a.tile.z as f32)))
            .collect::<Result<_, _>>()?;
        let activation = activate_procedural_chunks_around_creatures(backend.view().procedural_config(), &anchors)?;
        let mut coords: Vec<_> = activation.active_chunks.into_iter().map(|c| VoxelChunkCoord::from(c.coord)).collect();
        coords.sort();
        coords.dedup();
        for coord in coords {
            backend.upsert_materialized_chunk(coord, 0)?;
        }
        backend.state.validate()?;
        Ok(backend)
    }
    pub fn to_save_state(&self) -> ContractResult<PersistentVoxelWorldSaveState> {
        let mut state = self.state.clone();
        state.sorted_materialized_chunks();
        state.validate()?;
        Ok(state)
    }
    pub fn view_from_save(
        save: &crate::PortableSaveFile,
    ) -> Result<PersistentVoxelWorldView<'_>, crate::PersistenceError> {
        Ok(PersistentVoxelWorldView { state: save.require_voxel_backend()? })
    }
    fn view(&self) -> PersistentVoxelWorldView<'_> {
        PersistentVoxelWorldView { state: &self.state }
    }
    pub fn virtual_chunk_count(&self) -> u64 {
        self.view().virtual_chunk_count()
    }
    pub fn apply_tile_edit(&mut self, edit: VoxelTileEdit) -> ContractResult<()> {
        self.state.validate()?;
        edit.validate()?;
        let chunk = VoxelChunkCoord::for_tile(self.state.profile_budget.chunk_tile_size, edit.tile);
        procedural_chunk_summary(self.view().procedural_config(), chunk.into())?;
        let next_gen =
            self.state.dirty_regions.iter().map(|r| r.generation).max().unwrap_or(0).checked_add(1).ok_or(InvalidId)?;
        let original = self.state.clone();
        let result = (|| {
            self.state.saved_edits.push(edit.clone());
            self.state.saved_edits.sort_by_key(|e| (e.tile.x, e.tile.z));
            self.state.dirty_regions.push(DirtyVoxelRegion {
                chunk,
                min_tile: edit.tile,
                max_tile: edit.tile,
                generation: next_gen,
            });
            self.upsert_materialized_chunk(chunk, next_gen)?;
            self.state.validate()
        })();
        if result.is_err() {
            self.state = original;
        }
        result
    }
    pub fn chunk_signature(&self, coord: VoxelChunkCoord) -> ContractResult<VoxelChunkSignature> {
        let view = self.view();
        Ok(view.chunk_metadata(coord, view.dirty_generation(coord))?.signature)
    }
    pub fn snapshot_for_anchors(
        &self,
        anchors: &[CreatureWorldAnchor],
    ) -> ContractResult<PersistentVoxelWorldSnapshot> {
        self.snapshot_for_view(anchors, None)
    }
    pub fn snapshot_for_view(
        &self,
        anchors: &[CreatureWorldAnchor],
        empty_focus: Option<VoxelTileCoord>,
    ) -> ContractResult<PersistentVoxelWorldSnapshot> {
        self.view().snapshot_for_view(anchors, empty_focus)
    }
    fn upsert_materialized_chunk(&mut self, coord: VoxelChunkCoord, dirty_generation: u64) -> ContractResult<()> {
        let metadata = self.view().chunk_metadata(coord, dirty_generation)?;
        if let Some(existing) = self.state.materialized_chunks.iter_mut().find(|c| c.coord == coord) {
            *existing = metadata;
        } else {
            self.state.materialized_chunks.push(metadata);
        }
        self.state.sorted_materialized_chunks();
        self.state.materialized_chunks.truncate(usize::from(self.state.profile_budget.active_chunk_cap));
        self.state.materialized_chunk_count = self.state.materialized_chunks.len();
        Ok(())
    }
}

pub struct PersistentVoxelWorldView<'a> {
    state: &'a PersistentVoxelWorldSaveState,
}

impl<'a> PersistentVoxelWorldView<'a> {
    pub fn state(&self) -> &'a PersistentVoxelWorldSaveState {
        self.state
    }
    fn virtual_chunk_count(&self) -> u64 {
        let width = i64::from(self.state.profile_budget.virtual_half_extent_chunks) * 2 + 1;
        (width * width) as u64
    }
    fn procedural_config(&self) -> ProceduralWorldConfig {
        self.state.profile_budget.procedural_config(self.state.world_seed)
    }
    fn dirty_generation(&self, coord: VoxelChunkCoord) -> u64 {
        self.state.dirty_regions.iter().filter(|r| r.chunk == coord).map(|r| r.generation).max().unwrap_or(0)
    }
    pub fn snapshot_for_view(
        &self,
        anchors: &[CreatureWorldAnchor],
        empty_focus: Option<VoxelTileCoord>,
    ) -> ContractResult<PersistentVoxelWorldSnapshot> {
        let cfg = self.procedural_config();
        let activation = activate_procedural_chunks_around_creatures(cfg, anchors)?;
        let mut active_coords: Vec<_> =
            activation.active_chunks.iter().map(|c| VoxelChunkCoord::from(c.coord)).collect();
        if let Some(focus) = empty_focus.filter(|_| anchors.is_empty()) {
            active_coords.extend(
                crate::procedural_chunks::chunks_in_view(cfg, focus.into())?
                    .take(cfg.max_active_chunks)
                    .map(VoxelChunkCoord::from),
            );
        }
        active_coords.sort_unstable();
        let visible_chunks: Vec<_> = active_coords
            .into_iter()
            .map(|c| self.chunk_metadata(c, self.dirty_generation(c)))
            .collect::<Result<_, _>>()?;
        let content = generate_procedural_world_content(cfg, &activation)?;
        let creatures: Vec<_> = anchors
            .iter()
            .map(|a| {
                let tile = VoxelTileCoord::from(a.tile_coord());
                CreatureVoxelAnchorRef {
                    stable_id: a.stable_id,
                    tile,
                    chunk: VoxelChunkCoord::for_tile(self.state.profile_budget.chunk_tile_size, tile),
                }
            })
            .collect();
        let mut resources_and_hazards: Vec<_> = content
            .candidates
            .iter()
            .filter_map(|c| {
                let kind = match c.kind {
                    ProceduralWorldContentKind::Food => VoxelResourceHazardKind::Resource,
                    ProceduralWorldContentKind::Hazard => VoxelResourceHazardKind::Hazard,
                    _ => return None,
                };
                Some(VoxelResourceHazardRef {
                    stable_id: c.stable_id,
                    kind,
                    tile: c.tile.into(),
                    chunk: c.chunk.into(),
                    resource_bias: c.nutrition,
                    hazard_pressure: c.hazard_pain,
                })
            })
            .collect();
        resources_and_hazards.sort_by_key(|e| e.stable_id.raw());
        let mut field_overlays = Vec::new();
        for c in &visible_chunks {
            if c.average_resource_bias > 0.0 {
                field_overlays.push(VoxelFieldOverlay {
                    kind: VoxelFieldOverlayKind::Resource,
                    chunk: c.coord,
                    strength: c.average_resource_bias,
                });
            }
            if c.average_hazard_pressure > 0.0 {
                field_overlays.push(VoxelFieldOverlay {
                    kind: VoxelFieldOverlayKind::Hazard,
                    chunk: c.coord,
                    strength: c.average_hazard_pressure,
                });
            }
        }
        let mut selection_refs =
            Vec::with_capacity(visible_chunks.len() + creatures.len() + resources_and_hazards.len());
        selection_refs.extend(visible_chunks.iter().map(|c| StableVoxelObjectRef {
            kind: StableVoxelRefKind::Chunk,
            stable_id: None,
            chunk: c.coord,
            tile: None,
        }));
        selection_refs.extend(creatures.iter().map(|c| StableVoxelObjectRef {
            kind: StableVoxelRefKind::Creature,
            stable_id: Some(c.stable_id),
            chunk: c.chunk,
            tile: Some(c.tile),
        }));
        selection_refs.extend(resources_and_hazards.iter().map(|e| StableVoxelObjectRef {
            kind: if e.is_resource() { StableVoxelRefKind::Resource } else { StableVoxelRefKind::Hazard },
            stable_id: Some(e.stable_id),
            chunk: e.chunk,
            tile: Some(e.tile),
        }));
        let mut sigs: Vec<_> = visible_chunks.iter().map(|c| c.signature.0.as_str()).collect();
        sigs.sort_unstable();
        let chunk_signature_digest = PortableAssetDigest::for_bytes(sigs.join("|").as_bytes());
        let snapshot = PersistentVoxelWorldSnapshot {
            schema: FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA.into(),
            schema_version: FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA_VERSION,
            world_seed: self.state.world_seed,
            profile_id: self.state.profile_id,
            profile_budget: self.state.profile_budget,
            virtual_chunk_count: self.virtual_chunk_count(),
            visible_chunks,
            creatures,
            field_overlays,
            resources_and_hazards,
            dirty_regions: self.state.dirty_regions.clone(),
            selection_refs,
            chunk_signature_digest,
        };
        snapshot.validate()?;
        Ok(snapshot)
    }
    fn chunk_metadata(
        &self,
        coord: VoxelChunkCoord,
        dirty_generation: u64,
    ) -> ContractResult<MaterializedVoxelChunkMetadata> {
        let summary = procedural_chunk_summary(self.procedural_config(), coord.into())?;
        let edits: Vec<_> = self
            .state
            .saved_edits
            .iter()
            .filter(|e| VoxelChunkCoord::for_tile(self.state.profile_budget.chunk_tile_size, e.tile) == coord)
            .collect();
        let mut counts: Vec<_> = summary
            .material_counts
            .iter()
            .map(|e| VoxelMaterialCount { material: e.material.into(), count: e.count })
            .chain(edits.iter().map(|e| VoxelMaterialCount { material: e.material, count: 1 }))
            .collect();
        counts.sort_by_key(|e| e.material);
        let last = edits.last();
        let dominant_material = last.map_or_else(|| summary.dominant_material.into(), |e| e.material);
        let average_resource_bias =
            last.and_then(|e| e.resource_bias_override).unwrap_or(summary.average_resource_bias);
        let average_hazard_pressure =
            last.and_then(|e| e.hazard_pressure_override).unwrap_or(summary.average_hazard_pressure);
        let key = VoxelChunkKey { coord, chunk_seed: chunk_seed(self.state.world_seed, coord) };
        let signature = VoxelChunkSignature(chunk_signature_text(
            self.state.world_seed,
            coord,
            &key,
            dominant_material,
            average_resource_bias,
            average_hazard_pressure,
            &edits,
        ));
        Ok(MaterializedVoxelChunkMetadata {
            key,
            coord,
            dominant_material,
            material_counts: counts,
            average_resource_bias,
            average_hazard_pressure,
            tile_count: summary.tile_count,
            signature,
            saved_edit_count: edits.len(),
            dirty_generation,
            resident_profile: self.state.profile_id,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersistentVoxelWorldSnapshot {
    pub schema: String,
    pub schema_version: u16,
    pub world_seed: u64,
    pub profile_id: PersistentVoxelProfileId,
    pub profile_budget: PersistentVoxelProfileBudget,
    pub virtual_chunk_count: u64,
    pub visible_chunks: Vec<MaterializedVoxelChunkMetadata>,
    pub creatures: Vec<CreatureVoxelAnchorRef>,
    pub field_overlays: Vec<VoxelFieldOverlay>,
    pub resources_and_hazards: Vec<VoxelResourceHazardRef>,
    pub dirty_regions: Vec<DirtyVoxelRegion>,
    pub selection_refs: Vec<StableVoxelObjectRef>,
    pub chunk_signature_digest: PortableAssetDigest,
}

impl PersistentVoxelWorldSnapshot {
    pub fn validate(&self) -> ContractResult<()> {
        bail_if!(
            self.schema != FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA
                || self.schema_version != FVR02_PERSISTENT_VOXEL_WORLD_SCHEMA_VERSION
                || self.world_seed == 0
                || self.visible_chunks.len() > usize::from(self.profile_budget.active_chunk_cap)
                || self.virtual_chunk_count <= u64::from(self.profile_budget.active_chunk_cap),
            ScalarOutOfRange
        );
        alife_core::reject_if(self.selection_refs.iter().any(|r| !r.is_stable()), InvalidId)
    }
    pub fn lookup_tile(&self, tile: VoxelTileCoord) -> Option<StableVoxelObjectRef> {
        let chunk = VoxelChunkCoord::for_tile(self.profile_budget.chunk_tile_size, tile);
        self.visible_chunks.iter().any(|v| v.coord == chunk).then_some(StableVoxelObjectRef {
            kind: StableVoxelRefKind::Tile,
            stable_id: None,
            chunk,
            tile: Some(tile),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VoxelFieldOverlayKind {
    Resource,
    Hazard,
}

impl VoxelFieldOverlayKind {
    pub const fn is_resource(self) -> bool {
        matches!(self, Self::Resource)
    }
    pub const fn is_hazard(self) -> bool {
        matches!(self, Self::Hazard)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoxelFieldOverlay {
    pub kind: VoxelFieldOverlayKind,
    pub chunk: VoxelChunkCoord,
    pub strength: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VoxelResourceHazardKind {
    Resource,
    Hazard,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoxelResourceHazardRef {
    pub stable_id: WorldEntityId,
    pub kind: VoxelResourceHazardKind,
    pub tile: VoxelTileCoord,
    pub chunk: VoxelChunkCoord,
    pub resource_bias: f32,
    pub hazard_pressure: f32,
}

impl VoxelResourceHazardRef {
    pub const fn is_resource(&self) -> bool {
        matches!(self.kind, VoxelResourceHazardKind::Resource)
    }
    pub const fn is_hazard(&self) -> bool {
        matches!(self.kind, VoxelResourceHazardKind::Hazard)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StableVoxelRefKind {
    Chunk,
    Tile,
    Creature,
    Resource,
    Hazard,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StableVoxelObjectRef {
    pub kind: StableVoxelRefKind,
    pub stable_id: Option<WorldEntityId>,
    pub chunk: VoxelChunkCoord,
    pub tile: Option<VoxelTileCoord>,
}

impl StableVoxelObjectRef {
    pub fn is_stable(&self) -> bool {
        match self.kind {
            StableVoxelRefKind::Chunk => self.stable_id.is_none() && self.tile.is_none(),
            StableVoxelRefKind::Tile => self.stable_id.is_none() && self.tile.is_some(),
            StableVoxelRefKind::Creature | StableVoxelRefKind::Resource | StableVoxelRefKind::Hazard => {
                self.stable_id.is_some_and(|id| id.validate().is_ok()) && self.tile.is_some()
            }
        }
    }
}

pub fn migrated_voxel_backend_for_world(
    world: &WorldSaveState,
    profile_id: PersistentVoxelProfileId,
) -> ContractResult<PersistentVoxelWorldSaveState> {
    PersistentVoxelWorldBackend::from_world_save(world, profile_id)?.to_save_state()
}

fn generator_descriptor(world_seed: u64, budget: PersistentVoxelProfileBudget) -> VoxelGeneratorDescriptor {
    let payload = format!(
        "{world_seed}:{FVR02_GENERATOR_RULESET_ID}:{FVR02_GENERATOR_RULESET_VERSION}:{}:{}:{}",
        budget.chunk_tile_size, budget.activation_radius_chunks, budget.active_chunk_cap
    );
    VoxelGeneratorDescriptor {
        seed: world_seed,
        ruleset_id: FVR02_GENERATOR_RULESET_ID.into(),
        ruleset_version: FVR02_GENERATOR_RULESET_VERSION,
        output_digest: PortableAssetDigest::for_bytes(payload.as_bytes()),
    }
}

fn chunk_seed(world_seed: u64, coord: VoxelChunkCoord) -> u64 {
    let mut v = world_seed
        ^ ((coord.x as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ ((coord.z as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^ (v >> 31)
}

fn chunk_signature_text(
    world_seed: u64,
    coord: VoxelChunkCoord,
    key: &VoxelChunkKey,
    dominant: VoxelTerrainMaterialId,
    resource_bias: f32,
    hazard_pressure: f32,
    edits: &[&VoxelTileEdit],
) -> String {
    let mut edit_text: Vec<_> = edits
        .iter()
        .map(|e| {
            format!(
                "{}:{}:{:?}:{:?}:{}:{:?}:{:?}",
                e.tile.x,
                e.tile.z,
                e.material,
                e.biome,
                e.elevation_delta,
                e.resource_bias_override,
                e.hazard_pressure_override
            )
        })
        .collect();
    edit_text.sort();
    let payload = format!(
        "{world_seed}:{}:{}:{}:{dominant:?}:{resource_bias:.3}:{hazard_pressure:.3}:{}",
        coord.x,
        coord.z,
        key.chunk_seed,
        edit_text.join("|")
    );
    PortableAssetDigest::for_bytes(payload.as_bytes()).0
}

fn tile_for_position(position: Vec3f) -> VoxelTileCoord {
    VoxelTileCoord::new(position.x.round() as i32, position.z.round() as i32)
}

fn validate_unit(value: f32) -> ContractResult<()> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(ScalarOutOfRange)
    }
}
