//! The persistent, interactive subset of the authored island dressing.
mod buildings;
mod village;
pub use village::*;
mod clay;
mod satchel;
pub use satchel::StoredItem;
mod generation_capture;

use super::*;
use crate::island_dressing::{island_dressing, IslandCareKind};
use crate::VoxelTileCoord;
use alife_core::ContractError::InvalidId;
use alife_core::ContractResult;
use serde::{Deserialize, Serialize};

pub const DEFAULT_ISLAND_HATCH_LIMIT: u8 = 24;
pub const MAX_ISLAND_HATCH_LIMIT: u8 = 64;
pub(super) const SCAVENGE_AT_EGGS: usize = 50;

pub const ISLAND_HEARTH_COLOR: [f32; 3] = [0.98, 0.56, 0.16];
pub const ISLAND_HEARTH_MATERIAL: [f32; 3] = [0.75, 0.35, 0.18];
pub const ISLAND_HEARTH_SHAPE: [f32; 3] = [0.80, 0.45, 0.80];
pub const ISLAND_HEARTH_CHEMICAL: [f32; 3] = [0.0, 0.0, 0.0];
pub const ISLAND_HEARTH_TEMPERATURE: f32 = 0.72;

pub const ISLAND_EMBERSTONE_COLOR: [f32; 3] = [0.96, 0.36, 0.08];
pub const ISLAND_EMBERSTONE_MATERIAL: [f32; 3] = [0.85, 0.25, 0.15];
pub const ISLAND_EMBERSTONE_SHAPE: [f32; 3] = [0.78, 0.62, 0.78];
pub const ISLAND_EMBERSTONE_CHEMICAL: [f32; 3] = [-0.75, 0.0, 0.0];
pub const ISLAND_EMBERSTONE_TEMPERATURE: f32 = 0.88;

pub const ISLAND_LANTERN_COLOR: [f32; 3] = [0.98, 0.72, 0.24];
pub const ISLAND_LANTERN_MATERIAL: [f32; 3] = [0.65, 0.45, 0.20];
pub const ISLAND_LANTERN_SHAPE: [f32; 3] = [0.35, 0.55, 0.35];
pub const ISLAND_LANTERN_TEMPERATURE: f32 = 0.65;

pub const ISLAND_NEST_COLOR: [f32; 3] = [0.76, 0.62, 0.36];
pub const ISLAND_NEST_MATERIAL: [f32; 3] = [0.45, 0.70, 0.25];
pub const ISLAND_NEST_SHAPE: [f32; 3] = [0.85, 0.25, 0.85];
pub const ISLAND_NEST_TEMPERATURE: f32 = 0.25;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IslandCare {
    pub kind: IslandCareKind,
    pub yaw: f32,
    pub scale: f32,
    pub water: f32,
    pub pressed: bool,
    pub note: u8,
    pub struck_at: Option<Tick>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IslandMemorialArchive {
    pub name: String,
    pub death_tick: Tick,
    pub life_manifest_digest: alife_core::Blake3Digest,
}

#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct IslandDressingState {
    #[serde(skip)]
    pub editing_ball: Option<WorldEntityId>,
    /// Ground wear on the Shaper grid, in millimetres travelled and last visit tick.
    /// Visual only. No effect on navigation, traction or senses.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub footpaths: BTreeMap<u32, (u16, u64)>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub satchel: BTreeMap<u64, StoredItem>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub village: Option<std::sync::Arc<Village>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub buildings: BTreeMap<crate::sanctuary::Building, Vec3f>,
    pub care: BTreeMap<u64, IslandCare>,
    pub wildlife: Vec<Wildlife>,
    #[serde(default)]
    pub eggs: BTreeMap<u64, IslandEgg>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hatch_limit: Option<u8>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub offspring_mutations_disabled: bool,
    #[serde(default)]
    pub memorials: BTreeSet<u64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub memorial_archives: BTreeMap<u64, IslandMemorialArchive>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub studio_drafts: Vec<std::sync::Arc<ferracotta_core::CreatureBlueprint>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub clay_forms: BTreeMap<u64, std::sync::Arc<ferracotta_core::CreatureBlueprint>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IslandEgg {
    pub genome: alife_core::CreatureGenome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub appearance: Option<crate::CreatureAppearanceGenome>,
    pub habitat: crate::HabitatId,
    pub provision: f32,
    pub hatch_at: Tick,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub form: Option<std::sync::Arc<ferracotta_core::CreatureBlueprint>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum WildlifeKind {
    DewBeetle,
    MeadowHopper,
    TideCrab,
    SunButterfly,
    PondFrog,
    ReedDragonfly,
    CoastalGull,
    ForestSongbird,
    MossTortoise,
    RiverOtter,
    MeadowBunny,
    BristleBoar,
    WildWaspHive,
}

impl WildlifeKind {
    pub const fn asset(self) -> &'static str {
        match self {
            Self::DewBeetle => "dew_beetle",
            Self::MeadowHopper => "meadow_hopper",
            Self::TideCrab => "tide_crab",
            Self::SunButterfly => "sun_butterfly",
            Self::PondFrog => "pond_frog",
            Self::ReedDragonfly => "reed_dragonfly",
            Self::CoastalGull => "coastal_gull",
            Self::ForestSongbird => "forest_songbird",
            Self::MossTortoise => "moss_tortoise",
            Self::RiverOtter => "river_otter",
            Self::MeadowBunny => "meadow_bunny",
            Self::BristleBoar => "bristle_boar",
            Self::WildWaspHive => "wild_wasp_hive",
        }
    }
    const fn prey(self) -> Option<(f32, f32)> {
        match self {
            Self::DewBeetle => Some((0.04, 0.75)),
            Self::MeadowHopper => Some((0.08, 0.80)),
            Self::TideCrab => Some((0.06, 0.90)),
            _ => None,
        }
    }
    pub const fn warning_range(self) -> f32 {
        match self {
            Self::BristleBoar => 6.,
            Self::WildWaspHive => 3.5,
            _ => 0.,
        }
    }
    const fn cap(self) -> usize {
        if matches!(self, Self::BristleBoar | Self::WildWaspHive) {
            1
        } else {
            3
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WildlifeMode {
    #[default]
    Roam,
    Startled,
    Tucked,
    Warning,
    Bump,
    Cooldown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Wildlife {
    pub id: u16,
    pub kind: WildlifeKind,
    pub zone: crate::EcologyZoneId,
    pub home: Vec3f,
    pub position: Vec3f,
    pub yaw: f32,
    pub mode: WildlifeMode,
    pub until: Tick,
    pub prey: Option<WorldEntityId>,
    pub blocker: Option<WorldEntityId>,
    pub victim: Option<OrganismId>,
}

#[test]
fn shaper_strike_respects_distance_hearing_and_time() {
    let level = |tick, range, gain| strike_intensity(Tick::new(tick), Tick::new(8), range, gain);
    assert_eq!(level(8, 0., 0.), 0.);
    assert_eq!(level(7, 0., 1.), 0.);
    assert_eq!(level(8, DEFAULT_HEARING_RADIUS, 1.), 0.);
    assert_eq!(level(8, DEFAULT_HEARING_RADIUS * 0.5, 0.5), 0.25);
    assert!(level(12, 0., 1.) < level(9, 0., 1.));
    assert_eq!(level(13, 0., 1.), 0.);
}

pub(super) fn strike_intensity(now: Tick, struck: Tick, range: f32, hearing: f32) -> f32 {
    let Some(age @ 0..=4) = now.raw().checked_sub(struck.raw()) else { return 0. };
    ((1. - age as f32 * 0.2) * proximity_salience(range, DEFAULT_HEARING_RADIUS) * hearing).clamp(0., 1.)
}

impl HeadlessWorld {
    pub fn island_dressing_state(&self) -> Option<&IslandDressingState> {
        self.island_life.as_ref()?.dressing.as_ref()
    }
    pub fn island_care(&self, id: WorldEntityId) -> Option<IslandCare> {
        self.island_dressing_state()?.care.get(&id.raw()).copied()
    }
    pub(super) fn remove_island_care(&mut self, id: WorldEntityId) {
        if let Some(dressing) = self.island_life.as_mut().and_then(|life| life.dressing.as_mut()) {
            if dressing.editing_ball == Some(id) {
                dressing.editing_ball = None;
            }
            dressing.care.remove(&id.raw());
            dressing.eggs.remove(&id.raw());
            for animal in &mut dressing.wildlife {
                if animal.prey == Some(id) {
                    animal.prey = None;
                    animal.mode = WildlifeMode::Cooldown;
                    animal.until = Tick::new(self.tick.raw() + crate::ISLAND_DAY_TICKS / 4);
                }
                if animal.blocker == Some(id) {
                    animal.blocker = None;
                }
            }
        }
    }
    pub(super) fn dressing_mut(&mut self) -> &mut IslandDressingState {
        self.island_life.as_mut().unwrap().dressing.as_mut().unwrap()
    }
    pub(super) fn spawn_island_care(
        &mut self,
        label: String,
        kind: IslandCareKind,
        position: Vec3f,
        yaw: f32,
        scale: f32,
        note: u8,
    ) -> ContractResult<WorldEntityId> {
        use IslandCareKind::*;
        let (body_kind, radius) = match kind {
            Ball | BellWheel => (WorldObjectKind::Ball, 0.25),
            Egg => (WorldObjectKind::Token, crate::island_dressing::CLAY_BALL_RADIUS),
            Doll | LeafBoat | Memorial => (WorldObjectKind::Token, 0.27),
            Nest => (WorldObjectKind::Token, 0.63),
            Lantern => (WorldObjectKind::Token, 0.32),
            Drum | WindChimes | Swing | SingingStone => (WorldObjectKind::ActivityToy, 0.55),
            DewBowl | Incubator => (WorldObjectKind::Token, 0.60),
        };
        let id = self.editor_spawn_object(WorldEditorSpawnSpec {
            token_id: (body_kind == WorldObjectKind::Token).then_some(1),
            ..WorldEditorSpawnSpec::simple(label, body_kind, position, radius)
        })?;
        if kind == LeafBoat {
            self.objects.get_mut(&id.raw()).unwrap().position = position;
        }
        self.apply_island_care_physical_properties(id, kind)?;
        self.dressing_mut()
            .care
            .insert(id.raw(), IslandCare { kind, yaw, scale, water: 0., pressed: false, note, struck_at: None });
        Ok(id)
    }
    fn set_physical_cue(
        &mut self,
        id: WorldEntityId,
        color: [f32; 3],
        material: [f32; 3],
        shape: [f32; 3],
        chemical: [f32; 3],
        surface_temperature: f32,
    ) -> ContractResult<()> {
        let mut p = self.entity(id).ok_or(InvalidId)?.grounded_physical;
        p.color = color;
        p.material = material;
        p.shape = shape;
        p.chemical = chemical;
        p.surface_temperature = surface_temperature;
        self.set_grounded_physical_properties(id, p)
    }
    fn apply_island_care_physical_properties(&mut self, id: WorldEntityId, kind: IslandCareKind) -> ContractResult<()> {
        match kind {
            IslandCareKind::Lantern => self.set_physical_cue(
                id,
                ISLAND_LANTERN_COLOR,
                ISLAND_LANTERN_MATERIAL,
                ISLAND_LANTERN_SHAPE,
                [0.0; 3],
                ISLAND_LANTERN_TEMPERATURE,
            ),
            IslandCareKind::Nest => self.set_physical_cue(
                id,
                ISLAND_NEST_COLOR,
                ISLAND_NEST_MATERIAL,
                ISLAND_NEST_SHAPE,
                [0.0; 3],
                ISLAND_NEST_TEMPERATURE,
            ),
            IslandCareKind::WindChimes | IslandCareKind::Swing | IslandCareKind::SingingStone => {
                let mut p = self.entity(id).ok_or(InvalidId)?.grounded_physical;
                (p.shape, p.color) = match kind {
                    IslandCareKind::WindChimes => ([1., 0.92, 0.13], [0.60, 0.38, 0.21]),
                    IslandCareKind::Swing => ([1., 0.91, 0.15], [0.60, 0.38, 0.22]),
                    _ => ([1., 0.13, 0.89], [0.39, 0.33, 0.21]),
                };
                p.chemical = [0.; 3];
                p.surface_temperature = 0.;
                self.set_grounded_physical_properties(id, p)
            }
            IslandCareKind::Incubator => {
                let mut p = self.entity(id).ok_or(InvalidId)?.grounded_physical;
                p.chemical = [0.0; 3];
                p.surface_temperature = 0.45;
                self.set_grounded_physical_properties(id, p)
            }
            _ => self.neutralize_island_landmark_sensory(id),
        }
    }
    pub(super) fn neutralize_island_landmark_sensory(&mut self, id: WorldEntityId) -> ContractResult<()> {
        let mut p = self.entity(id).ok_or(InvalidId)?.grounded_physical;
        p.chemical[1] = 0.0;
        p.chemical[2] = 0.0;
        p.surface_temperature = 0.0;
        self.set_grounded_physical_properties(id, p)
    }
    fn apply_emberstone_physical_properties(&mut self, id: WorldEntityId) -> ContractResult<()> {
        self.set_physical_cue(
            id,
            ISLAND_EMBERSTONE_COLOR,
            ISLAND_EMBERSTONE_MATERIAL,
            ISLAND_EMBERSTONE_SHAPE,
            ISLAND_EMBERSTONE_CHEMICAL,
            ISLAND_EMBERSTONE_TEMPERATURE,
        )
    }
    fn apply_hearth_physical_properties(&mut self, id: WorldEntityId) -> ContractResult<()> {
        self.set_physical_cue(
            id,
            ISLAND_HEARTH_COLOR,
            ISLAND_HEARTH_MATERIAL,
            ISLAND_HEARTH_SHAPE,
            ISLAND_HEARTH_CHEMICAL,
            ISLAND_HEARTH_TEMPERATURE,
        )
    }
    pub(super) fn start_island_dressing(&mut self) -> ContractResult<()> {
        self.island_life.as_mut().unwrap().dressing = Some(IslandDressingState::default());
        let mut stones = 0;
        for (index, row) in island_dressing().iter().enumerate() {
            let at = row.at();
            if let Some(kind) = row.care() {
                self.spawn_island_care(row.id.clone(), kind, at, row.yaw, row.scale, stones)?;
                if kind == IslandCareKind::SingingStone {
                    stones += 1;
                }
            } else if row.food().is_some() || row.growing_food().is_some() {
                self.grow_dressed_food(index as u16)?;
            } else if row.kind == "garden_bed_wood" {
                let tile = VoxelTileCoord::new(at.x.floor() as i32, at.z.floor() as i32);
                if let Err(slot) = self.ecology.orchard_beds.binary_search_by_key(&tile, |bed| bed.tile) {
                    let bed = crate::orchard::OrchardBed {
                        tile,
                        cycle_started: self.tick,
                        watered: false,
                        last_fruit: None,
                        offered: false,
                    };
                    self.ecology.orchard_beds.insert(slot, bed);
                }
            } else if let Some((kind, radius, hazard_pain)) = match row.kind.as_str() {
                "bramble_thicket" => Some((WorldObjectKind::Obstacle, 1.35, 0.)),
                "volcanic_emberstone" => Some((WorldObjectKind::Hazard, 0.78, 0.01)),
                "mossy_boulder_a" | "mossy_boulder_b" => Some((WorldObjectKind::Obstacle, 0.92, 0.)),
                "trail_cairn" => Some((WorldObjectKind::Obstacle, 0.42, 0.)),
                "hearth_oak" | "lantern_pear_tree" | "silver_birch" | "autumn_maple" | "highland_pine"
                | "golden_peach_tree" | "sun_fig_tree" | "river_willow" | "coastal_cypress" => {
                    Some((WorldObjectKind::Obstacle, 0.32, 0.))
                }
                _ => None,
            } {
                let label = format!("island-landmark-{}-{}", row.kind, row.id);
                let id = self.editor_spawn_object(WorldEditorSpawnSpec {
                    hazard_pain,
                    ..WorldEditorSpawnSpec::simple(label, kind, at, radius * row.scale)
                })?;
                if row.kind == "volcanic_emberstone" {
                    self.apply_emberstone_physical_properties(id)?;
                } else {
                    self.neutralize_island_landmark_sensory(id)?;
                }
            }
        }
        self.tend_orchard(VoxelTileCoord::new(101, 187))?;
        let [hx, hz] = super::island_life::PAVILION_HEARTH_XZ;
        let hy = self.terrain().unwrap().surface().height(hx, hz).unwrap_or(0.);
        let hearth = self.editor_spawn_object(WorldEditorSpawnSpec::simple(
            "island-landmark-pavilion_hearth",
            WorldObjectKind::Obstacle,
            Vec3f::new(hx, hy, hz),
            0.65,
        ))?;
        self.apply_hearth_physical_properties(hearth)?;
        let [x, z] = crate::sanctuary::EMBERSTONE_XZ;
        let y = self.terrain().unwrap().surface().height(x, z).unwrap_or(0.);
        let spring_ember = self.editor_spawn_object(WorldEditorSpawnSpec {
            hazard_pain: 0.01,
            ..WorldEditorSpawnSpec::simple(
                "island-landmark-volcanic_emberstone-spring",
                WorldObjectKind::Hazard,
                Vec3f::new(x, y, z),
                0.78,
            )
        })?;
        self.apply_emberstone_physical_properties(spring_ember)?;
        self.seed_island_wildlife()?;
        self.dressing_mut().village = Some(self.village_snapshot());
        Ok(())
    }
    pub(super) fn validate_island_dressing(&self) -> bool {
        let Some(state) = self.island_dressing_state() else { return true };
        let buildings_ok = state.buildings.values().all(|p| {
            p.validate().is_ok()
                && self.terrain.as_ref().is_some_and(|t| {
                    if state.village.is_some() {
                        t.surface().height(p.x, p.z).is_some()
                    } else {
                        t.walkable(p.x, p.z)
                    }
                })
        });
        let memorials_ok = state.memorial_archives.iter().all(|(&id, m)| {
            state.memorials.contains(&id)
                && OrganismId(id).validate().is_ok()
                && id < self.next_organism_id
                && self.organism_registry.get(OrganismId(id)).is_none()
                && m.death_tick <= self.tick
                && !m.name.is_empty()
                && m.life_manifest_digest.bytes().iter().any(|&b| b != 0)
        });
        if !buildings_ok
            || !memorials_ok
            || !self.valid_satchel(state)
            || state.clay_forms.values().chain(&state.studio_drafts).any(|bp| bp.validate().is_err())
        {
            return false;
        }
        let mut ids = BTreeSet::new();
        let mut caps = BTreeMap::<_, usize>::new();
        state.care.iter().all(|(&key, care)| {
            care.yaw.is_finite()
                && (0.1..=10.).contains(&care.scale)
                && (0. ..=1.).contains(&care.water)
                && care.struck_at.is_none_or(|tick| tick <= self.tick)
                && self.objects.contains_key(&key)
        }) && state.eggs.iter().all(|(&key, egg)| {
            state.care.get(&key).is_some_and(|care| care.kind == IslandCareKind::Egg)
                && (0. ..=1.).contains(&egg.provision)
                && egg.genome.express().is_ok()
                && egg.form.as_ref().is_none_or(|bp| bp.validate().is_ok())
                && egg.hatch_at.raw() <= self.tick.raw().saturating_add(1200)
        }) && state.wildlife.iter().all(|a| {
            let count = caps.entry((a.zone, a.kind)).or_default();
            *count += 1;
            ids.insert(a.id)
                && *count <= a.kind.cap()
                && self.in_wildlife_zone(a.zone, a.home)
                && self.in_wildlife_zone(a.zone, a.position)
                && a.yaw.is_finite()
                && a.position.validate().is_ok()
                && a.prey.is_none_or(|id| self.autonomous_critter(id).is_some())
                && a.blocker.is_none_or(|id| {
                    self.entity(id)
                        .is_some_and(|o| matches!(o.kind, WorldObjectKind::Obstacle | WorldObjectKind::Hazard))
                })
        })
    }
    fn seed_island_wildlife(&mut self) -> ContractResult<()> {
        use WildlifeKind::*;
        let sites: &[(WildlifeKind, f32, f32)] = &[
            (DewBeetle, 106., 201.),
            (DewBeetle, 78., 194.),
            (DewBeetle, -192., 174.),
            (MeadowHopper, -235., -4.),
            (MeadowHopper, -248., -20.),
            (MeadowHopper, 219., -68.),
            (TideCrab, 86., 300.),
            (TideCrab, 104., 301.),
            (TideCrab, -188., 267.),
            (SunButterfly, 100., 185.),
            (SunButterfly, 116., 82.),
            (SunButterfly, -237., -9.),
            (PondFrog, 12., 121.),
            (PondFrog, 259., 74.),
            (PondFrog, 20., -17.),
            (ReedDragonfly, 10., 126.),
            (ReedDragonfly, 262., 73.),
            (ReedDragonfly, 18., -22.),
            (CoastalGull, 109., 310.),
            (CoastalGull, -188., 278.),
            (ForestSongbird, -200., 173.),
            (ForestSongbird, -219., 159.),
            (MossTortoise, -236.2, -10.),
            (MossTortoise, -191., 176.),
            (RiverOtter, 9., 127.),
            (RiverOtter, 257., 76.),
            (RiverOtter, 8., -30.),
            (MeadowBunny, -239., -6.),
            (MeadowBunny, -247., -11.),
            (BristleBoar, -215., -167.),
            (WildWaspHive, 18., -126.),
            (WildWaspHive, 233., -71.),
        ];
        for (index, &(kind, x, z)) in sites.iter().enumerate() {
            let at = Vec3f::new(x, self.terrain().unwrap().surface().height(x, z).unwrap_or(0.), z);
            let zone = self
                .ecology
                .zones
                .iter()
                .filter(|zone| self.in_wildlife_zone(zone.id, at))
                .min_by(|a, b| distance(a.center, at).total_cmp(&distance(b.center, at)))
                .ok_or(InvalidId)?
                .id;
            let id = index as u16 + 1;
            let prey = if let Some((speed, nutrition)) = kind.prey() {
                let prey = self.editor_spawn_object(WorldEditorSpawnSpec {
                    nutrition,
                    ..WorldEditorSpawnSpec::simple(
                        format!("wildlife-{}-{id}", kind.asset()),
                        WorldObjectKind::Food,
                        at,
                        0.21,
                    )
                })?;
                self.enable_autonomous_critter(prey, self.seed ^ u64::from(id) | 1, speed, 4.)?;
                Some(prey)
            } else {
                None
            };
            let blocker = if matches!(kind, BristleBoar | WildWaspHive) {
                Some(self.spawn_wildlife_hazard(kind, id, at)?)
            } else {
                None
            };
            let until = self.tick;
            self.dressing_mut().wildlife.push(Wildlife {
                id,
                kind,
                zone,
                home: at,
                position: at,
                yaw: 0.,
                mode: WildlifeMode::Roam,
                until,
                prey,
                blocker,
                victim: None,
            });
        }
        Ok(())
    }
    fn in_wildlife_zone(&self, id: crate::EcologyZoneId, at: Vec3f) -> bool {
        (id.raw() == 4 && (-22. ..=45.).contains(&at.x) && (0. ..=228.).contains(&at.z))
            || self.ecology.zones.iter().any(|zone| zone.id == id && zone.contains(at))
    }
    pub(super) fn island_prey_destination(&self, id: WorldEntityId, at: Vec3f) -> bool {
        self.island_dressing_state()
            .and_then(|state| state.wildlife.iter().find(|animal| animal.prey == Some(id)))
            .is_none_or(|animal| distance(at, animal.home) < 14. && self.in_wildlife_zone(animal.zone, at))
    }
    pub(super) fn leaf_boat_height(terrain: &crate::WorldTerrain, x: f32, z: f32) -> Option<f32> {
        let contact = terrain.surface().height(x, z)?;
        Some(crate::island_climate::water_column(terrain, x, z).map_or(contact, |(_, y)| y.max(contact)))
    }
    pub(super) fn advance_island_dressing(&mut self) -> ContractResult<()> {
        if self.island_climate.is_none() {
            return Ok(());
        }
        let Some(state) = self.island_dressing_state() else { return Ok(()) };
        let (wildlife, care, tick) = (state.wildlife.clone(), state.care.clone(), self.tick);
        for (id, previous) in care {
            let id = WorldEntityId(id);
            let Some(object) = self.entity(id) else { continue };
            let (position, mut care) = (object.position, previous);
            match care.kind {
                IslandCareKind::SingingStone
                | IslandCareKind::Drum
                | IslandCareKind::WindChimes
                | IslandCareKind::Swing => {
                    let held = self.player_held_object();
                    care.pressed = held != Some(id)
                        && self.objects.values().any(|o| {
                            !o.consumed
                                && o.carried_by.is_none()
                                && matches!(o.kind, WorldObjectKind::Agent | WorldObjectKind::Ball)
                                && distance(o.position, position) < 0.85
                                && held != Some(o.id)
                                && self.solid_segment_clear(o.position, position)
                        });
                    if care.pressed && !previous.pressed || self.last_chime_strike == Some((tick, id)) {
                        care.struck_at = Some(tick);
                    }
                }
                IslandCareKind::LeafBoat
                    if !object.consumed && object.carried_by.is_none() && self.player_held_object() != Some(id) =>
                {
                    let z = position.z + 0.035;
                    if self.island_water_at(position.x, z) == Some(crate::IslandWater::Fresh) {
                        if let Some(y) = self.terrain().and_then(|t| Self::leaf_boat_height(t, position.x, z)) {
                            self.objects.get_mut(&id.raw()).unwrap().position = Vec3f::new(position.x, y, z);
                        }
                    }
                }
                _ => {}
            }
            if care != previous {
                self.dressing_mut().care.insert(id.raw(), care);
            }
        }
        let mut updates = Vec::with_capacity(wildlife.len());
        for mut animal in wildlife {
            if animal.kind.prey().is_some() {
                self.advance_island_prey(&mut animal)?;
            } else {
                self.advance_wildlife(&mut animal)?;
            }
            updates.push(animal);
        }
        self.dressing_mut().wildlife = updates;
        let now = self.tick.raw();
        if now % 512 == 0 {
            self.dressing_mut().footpaths.retain(|_, mark| IslandDressingState::wear_at(*mark, now) > 0);
        }
        self.advance_village()?;
        self.hatch_island_eggs()?;
        self.place_island_memorials()?;
        Ok(())
    }
    fn advance_island_prey(&mut self, animal: &mut Wildlife) -> ContractResult<()> {
        if animal.mode == WildlifeMode::Roam {
            if animal.prey.is_some_and(|id| self.entity(id).is_none_or(|body| body.consumed)) {
                animal.mode = WildlifeMode::Cooldown;
                animal.until = Tick::new(self.tick.raw() + crate::ISLAND_DAY_TICKS / 4);
            }
            return Ok(());
        }
        if self.tick < animal.until {
            return Ok(());
        }
        if let Some(id) = animal.prey.take() {
            if self.entity(id).is_some() {
                self.editor_remove_object(id)?;
            }
        }
        let (speed, nutrition) = animal.kind.prey().unwrap();
        let id = self.editor_spawn_object(WorldEditorSpawnSpec {
            nutrition,
            ..WorldEditorSpawnSpec::simple(
                format!("wildlife-{}-{}", animal.kind.asset(), animal.id),
                WorldObjectKind::Food,
                animal.home,
                0.21,
            )
        })?;
        self.enable_autonomous_critter(id, (self.seed ^ self.tick.raw() ^ u64::from(animal.id)) | 1, speed, 4.)?;
        animal.prey = Some(id);
        animal.mode = WildlifeMode::Roam;
        Ok(())
    }
    fn spawn_wildlife_hazard(
        &mut self,
        kind: WildlifeKind,
        animal_id: u16,
        position: Vec3f,
    ) -> ContractResult<WorldEntityId> {
        let (radius, color) = match kind {
            WildlifeKind::BristleBoar => (0.70, [0.42, 0.24, 0.16]),
            WildlifeKind::WildWaspHive => (0.55, [0.85, 0.68, 0.14]),
            _ => return Err(InvalidId),
        };
        let label = format!("wildlife-hazard-{}-{animal_id}", kind.asset());
        let id = if let Some(existing) = self.entity_id(&label) {
            existing
        } else {
            self.editor_spawn_object(WorldEditorSpawnSpec {
                hazard_pain: 0.022,
                ..WorldEditorSpawnSpec::simple(label, WorldObjectKind::Hazard, position, radius)
            })?
        };
        if let Some(object) = self.objects.get_mut(&id.raw()) {
            object.position = position;
            object.grounded_physical.color = color;
            object.grounded_physical.chemical = [-0.80, 0.0, 0.0];
            object.grounded_physical.surface_temperature = 0.0;
        }
        Ok(id)
    }
    fn advance_wildlife(&mut self, animal: &mut Wildlife) -> ContractResult<()> {
        use WildlifeKind::*;
        use WildlifeMode::*;
        let hostile = matches!(animal.kind, BristleBoar | WildWaspHive);
        if hostile && animal.blocker.is_none_or(|id| self.entity(id).is_none()) {
            animal.blocker = Some(self.spawn_wildlife_hazard(animal.kind, animal.id, animal.position)?);
        }
        let (tick, t, had_mode) = (self.tick, self.tick.raw() as f32 * 0.05, animal.mode);
        let nearest = self
            .objects
            .values()
            .filter(|body| body.kind == WorldObjectKind::Agent && !body.consumed)
            .map(|body| (distance(animal.position, body.position), body.position, body.organism_id))
            .min_by(|a, b| a.0.total_cmp(&b.0));
        let near = nearest.is_some_and(|(d, _, _)| d < 3.);
        animal.victim = None;
        match animal.kind {
            BristleBoar | WildWaspHive => match animal.mode {
                Warning if tick >= animal.until => {
                    let reach = if animal.kind == WildWaspHive { 1.8 } else { 5.5 };
                    animal.victim = nearest
                        .filter(|(d, pos, _)| *d < reach && self.solid_segment_clear(animal.position, *pos))
                        .and_then(|(_, _, id)| id);
                    animal.mode = if animal.victim.is_some() { Bump } else { Cooldown };
                    animal.until = Tick::new(tick.raw() + 140);
                }
                Bump => animal.mode = Cooldown,
                Cooldown if tick >= animal.until => animal.mode = Roam,
                Roam if nearest.is_some_and(|(d, pos, _)| {
                    d < animal.kind.warning_range() && self.solid_segment_clear(animal.position, pos)
                }) =>
                {
                    animal.mode = Warning;
                    animal.until = Tick::new(tick.raw() + 50);
                }
                _ => {}
            },
            MossTortoise if near && animal.mode == Roam => {
                animal.mode = Tucked;
                animal.until = Tick::new(tick.raw() + 200);
            }
            MossTortoise if animal.mode == Tucked && tick >= animal.until => animal.mode = Roam,
            PondFrog | RiverOtter | MeadowBunny if near && animal.mode == Roam => {
                animal.mode = Startled;
                animal.until = Tick::new(tick.raw() + 44);
            }
            _ if animal.mode == Startled && tick >= animal.until => animal.mode = Roam,
            _ => {}
        }
        if animal.mode == Tucked && had_mode != Tucked {
            let label = format!("tucked-tortoise-{}", animal.id);
            let spec = WorldEditorSpawnSpec::simple(label, WorldObjectKind::Obstacle, animal.position, 0.42);
            animal.blocker = Some(self.editor_spawn_object(spec)?);
        } else if animal.mode != Tucked && had_mode == Tucked {
            if let Some(id) = animal.blocker.take() {
                self.editor_remove_object(id)?;
            }
        }
        if matches!(animal.mode, Tucked | Warning | Bump) {
            if let Some((_, target, _)) = nearest.filter(|_| animal.kind == BristleBoar) {
                animal.yaw = (target.x - animal.position.x).atan2(target.z - animal.position.z);
            }
            if hostile {
                if let Some(hazard) = animal.blocker.and_then(|id| self.objects.get_mut(&id.raw())) {
                    hazard.grounded_physical.velocity = Vec3f::ZERO;
                }
            }
            return Ok(());
        }
        let (range, speed, height) = match animal.kind {
            SunButterfly => (2.8, 0.8, 0.8),
            ReedDragonfly => (3.7, 1.1, 1.3),
            CoastalGull => (20., 0.14, 8.),
            ForestSongbird => (8., 0.39, 5.3),
            MossTortoise => (1.8, 0.10, 0.),
            PondFrog => (0.9, 0.65, 0.),
            RiverOtter => (5.2, 0.53, 0.2),
            MeadowBunny => (4.0, 0.42, 0.),
            BristleBoar => (3.0, 0.13, 0.),
            WildWaspHive => (0., 0., 1.35),
            _ => (0., 0., 0.),
        };
        let phase = t * speed + f32::from(animal.id);
        let x_scale = if animal.kind == RiverOtter { 0.75 } else { range };
        let (x, z) = (animal.home.x + phase.sin() * x_scale, animal.home.z + phase.cos() * range);
        let mut y = self.terrain().unwrap().surface().height(x, z).unwrap_or(animal.home.y) + height;
        if matches!(animal.kind, SunButterfly | ReedDragonfly | ForestSongbird | CoastalGull) {
            y += (t * 4.).sin() * 0.27;
        }
        if animal.kind == MeadowBunny || animal.kind == PondFrog && animal.mode == Startled {
            y += (t * 7.).sin().max(0.) * 0.26;
        }
        if animal.kind == RiverOtter {
            y = animal.home.y + 0.35 - if animal.mode == Startled { 0.75 } else { 0. };
        }
        let next = Vec3f::new(x, y, z);
        if self.in_wildlife_zone(animal.zone, next) {
            let step = subtract(next, animal.position);
            if step.x.abs() + step.z.abs() > 0.0001 {
                animal.yaw = step.x.atan2(step.z);
            }
            animal.position = next;
            if hostile {
                if let Some(hazard) = animal.blocker.and_then(|id| self.objects.get_mut(&id.raw())) {
                    hazard.position = next;
                    hazard.grounded_physical.velocity = step;
                }
            }
        }
        Ok(())
    }

    #[cfg(debug_assertions)]
    pub fn prepare_island_family_capture(&mut self) -> ContractResult<()> {
        bail_if!(
            self.tick != Tick::ZERO
                || !(3..=4).contains(&self.organism_registry.iter().count())
                || self.island_dressing_state().is_none(),
            InvalidId
        );
        let mut state = self.save_state();
        let records = state.organism_records.as_mut().unwrap();
        let reference = alife_core::PassiveBodyUpkeepPolicy::reference_lifespan_ticks(records[2].phenotype());
        let juvenile = records
            .get(3)
            .and_then(|r| {
                r.phenotype()
                    .brain_genome
                    .developmental_schedule
                    .milestones
                    .iter()
                    .find(|m| m.stage == alife_core::DevelopmentStage::Juvenile)
                    .map(|m| m.begins_at.raw())
            })
            .unwrap_or(600);
        let ages = [
            0,
            u64::from(records[1].phenotype().development.maturation_duration_ticks) + 1,
            reference * 4 / 5,
            juvenile,
        ];
        let now = Tick::new(*ages.iter().max().unwrap());
        for (record, age) in records.iter_mut().zip(ages) {
            let phenotype = record.phenotype().clone();
            let biology = alife_core::BiochemistryState::new_with_age(&phenotype, now, Tick::new(age))?;
            *record = WorldOrganismRecord::new(
                record.organism_id(),
                record.world_entity_id(),
                record.genome().clone(),
                phenotype,
                biology,
                Tick::new(now.raw() - age),
            )
            .map_err(map_organism_registry_error)?;
        }
        state.tick = now;
        let phase_offset =
            (9600 + crate::ISLAND_DAY_TICKS - now.raw() % crate::ISLAND_DAY_TICKS) % crate::ISLAND_DAY_TICKS;
        let offset = (phase_offset + crate::ISLAND_DAY_TICKS - 9600) % crate::ISLAND_DAY_TICKS;
        state.island_climate = Some(crate::IslandClimate::at(self.seed, now, offset as u32));
        let mut staged = Self::from_save_state(&state)?;
        let mut family: Vec<_> =
            staged.organism_registry.iter().map(|r| (r.organism_id().raw(), r.world_entity_id())).collect();
        family.sort_unstable_by_key(|(organism, _)| *organism);
        for ((_, entity), [x, z]) in
            family.into_iter().zip([[97.8, 187.3], [99.7, 185.8], [101.7, 186.4], [100.8, 188.2]])
        {
            staged.editor_move_object(entity, Vec3f::new(x, 0., z))?;
        }
        let adult = OrganismId(2);
        let genome = staged.organism_registry.get(adult).unwrap().genome().clone();
        let habitat = staged.habitats.membership(adult).unwrap().habitat_id;
        staged.lay_island_egg(Vec3f::new(100.3, 0., 187.9), habitat, genome, None, 0.0)?;
        *self = staged;
        Ok(())
    }

    #[cfg(debug_assertions)]
    pub fn prepare_island_portrait_capture(&mut self, [x, z]: [f32; 2], yaw: f32) -> ContractResult<()> {
        if self.tick != Tick::ZERO || self.organism_registry.iter().count() != 1 || !yaw.is_finite() {
            return Err(InvalidId);
        }
        let mut snapshot = self.save_state();
        let record = snapshot.organism_records.as_mut().and_then(|rows| rows.first_mut()).ok_or(InvalidId)?;
        let (id, organism) = (record.world_entity_id(), record.organism_id());
        let adult = Tick::new(u64::from(record.phenotype().development.maturation_duration_ticks) + 1);
        let phenotype = record.phenotype().clone();
        let biology = alife_core::BiochemistryState::new_with_age(&phenotype, adult, adult)?;
        *record = WorldOrganismRecord::new(organism, id, record.genome().clone(), phenotype, biology, Tick::ZERO)
            .map_err(map_organism_registry_error)?;
        snapshot.tick = adult;
        if let Some(climate) = snapshot.island_climate {
            let old = u64::from(climate.start_offset);
            let cycles = adult.raw().saturating_sub(old).div_ceil(crate::ISLAND_DAY_TICKS);
            let shifted = old + cycles * crate::ISLAND_DAY_TICKS - adult.raw();
            snapshot.island_climate = Some(crate::IslandClimate::at(self.seed, adult, shifted as u32));
        }
        let mut staged = Self::from_save_state(&snapshot)?;
        staged.editor_move_object(id, Vec3f::new(x, 0., z))?;
        let agent = staged.objects.get_mut(&id.raw()).ok_or(InvalidId)?;
        agent.body_yaw = yaw;
        agent.head_yaw = 0.;
        let shelter = super::island_life::island_shelter_at(agent.position);
        if let Some(vitals) = staged.island_life.as_mut().and_then(|life| life.bodies.get_mut(&organism.raw())) {
            vitals.shelter = shelter;
        }
        *self = staged;
        Ok(())
    }
    pub(super) fn lay_island_egg(
        &mut self,
        position: Vec3f,
        habitat: crate::HabitatId,
        genome: alife_core::CreatureGenome,
        appearance: Option<crate::CreatureAppearanceGenome>,
        provision: f32,
    ) -> ContractResult<WorldEntityId> {
        let label = format!("hearthling-egg-{}", self.next_entity_id);
        let id = self.spawn_island_care(label, IslandCareKind::Egg, position, 0., 1., 0)?;
        let hatch_at = Tick::new(self.tick.raw().saturating_add(1200));
        self.dressing_mut()
            .eggs
            .insert(id.raw(), IslandEgg { genome, appearance, habitat, provision, hatch_at, form: None });
        Ok(id)
    }

    pub fn disable_island_offspring_mutations(&mut self) -> ContractResult<()> {
        let island = self.island_life.as_mut().and_then(|life| life.dressing.as_mut()).ok_or(InvalidId)?;
        island.offspring_mutations_disabled = true;
        Ok(())
    }

    pub fn set_island_hatch_limit(&mut self, limit: u8) {
        if let Some(island) = self.island_life.as_mut().and_then(|life| life.dressing.as_mut()) {
            island.hatch_limit = (limit != DEFAULT_ISLAND_HATCH_LIMIT).then_some(limit.min(MAX_ISLAND_HATCH_LIMIT));
        }
    }
    pub(super) fn egg_is_sheltered(&self, position: Vec3f) -> bool {
        self.island_care_at(position, IslandCareKind::Incubator, 1.2).is_some()
            || self.island_care_at(position, IslandCareKind::Nest, 0.8).is_some()
    }
    pub fn island_hatch_limit(&self) -> Option<u8> {
        Some(
            self.island_dressing_state()?.hatch_limit.unwrap_or(DEFAULT_ISLAND_HATCH_LIMIT).min(MAX_ISLAND_HATCH_LIMIT),
        )
    }

    fn ready_egg_position_at(&self, id: WorldEntityId, egg: &IslandEgg, tick: Tick) -> Option<Vec3f> {
        let body = self.entity(id)?;
        if body.consumed
            || self.island_dressing_state()?.editing_ball == Some(id)
            || self.player_held_object() == Some(id)
            || body.carried_by.is_some()
            || body.position.validate().is_err()
        {
            return None;
        }
        if tick.raw().saturating_add(if self.egg_is_sheltered(body.position) { 200 } else { 0 }) < egg.hatch_at.raw() {
            return None;
        }
        if let Some(terrain) = self.terrain.as_ref() {
            if !terrain.walkable(body.position.x, body.position.z) {
                return None;
            }
            let y = terrain.surface().height(body.position.x, body.position.z)?;
            Some(Vec3f::new(body.position.x, y, body.position.z))
        } else {
            Some(body.position)
        }
    }

    fn ready_egg_position(&self, id: WorldEntityId, egg: &IslandEgg) -> Option<Vec3f> {
        self.ready_egg_position_at(id, egg, self.tick)
    }

    pub(super) fn has_due_island_egg_hatch(
        &self,
        next_tick: Tick,
        body_events: &BTreeMap<u64, BodyEventDelta>,
    ) -> bool {
        if self.island_climate.is_none() {
            return false;
        }
        let Some(island) = self.island_dressing_state() else { return false };
        let cozy_horizon = next_tick.raw().saturating_add(200);
        if !island.eggs.values().any(|egg| egg.hatch_at.raw() <= cozy_horizon) {
            return false;
        }
        let Some(limit) = self.island_hatch_limit().map(usize::from) else { return false };
        let living = self.organism_registry.iter().filter(|r| r.lifecycle().is_alive()).count();
        let mortality_risk = || {
            !body_events.is_empty()
                || self.organism_registry.iter().any(|r| {
                    r.lifecycle().is_alive() && {
                        let b = &r.biochemistry().body;
                        PassiveBodyUpkeepPolicy::body_has_failed(b)
                            || b.health <= 0.1
                            || b.energy <= 0.05
                            || b.temperature_stress >= 0.9
                    }
                })
        };
        if living >= limit && !mortality_risk() {
            return false;
        }
        island.eggs.iter().any(|(&raw, egg)| {
            let id = WorldEntityId(raw);
            self.ready_egg_position_at(id, egg, next_tick).is_some()
                || self.entity(id).is_some_and(|body| {
                    !body.consumed
                        && body.carried_by.is_some()
                        && self.player_held_object() != Some(id)
                        && island.editing_ball != Some(id)
                        && next_tick.raw().saturating_add(if self.egg_is_sheltered(body.position) { 200 } else { 0 })
                            >= egg.hatch_at.raw()
                        && self.terrain.as_ref().is_none_or(|t| t.walkable(body.position.x, body.position.z))
                        && mortality_risk()
                })
        })
    }

    pub fn ready_island_egg_count(&self) -> usize {
        self.island_dressing_state().map_or(0, |island| {
            island.eggs.iter().filter(|(id, egg)| self.ready_egg_position(WorldEntityId(**id), egg).is_some()).count()
        })
    }

    pub(super) fn hatch_island_eggs(&mut self) -> ContractResult<()> {
        let island = self.island_dressing_state().unwrap();
        if island.eggs.is_empty() {
            return Ok(());
        }
        let limit = usize::from(self.island_hatch_limit().unwrap());
        let living = self.organism_registry.iter().filter(|r| r.lifecycle().is_alive()).count();
        let fired = island.eggs.iter().filter(|(_, e)| e.hatch_at == Tick::ZERO);
        let waiting = island.eggs.iter().filter(|(_, e)| e.hatch_at != Tick::ZERO);
        let ready: Vec<_> = fired
            .chain(waiting)
            .filter_map(|(&id, egg)| {
                let id = WorldEntityId(id);
                self.ready_egg_position(id, egg).map(|pos| (id, pos, egg.clone()))
            })
            .take(limit.saturating_sub(living))
            .collect();
        for (id, position, egg) in ready {
            let position = self.station_exit(id, position).unwrap_or(position);
            let child = OrganismId(self.next_organism_id);
            child.validate()?;
            child.raw().checked_add(1).ok_or(InvalidId)?;
            let phenotype = egg.genome.express()?;
            let mut habitats = self.habitats.clone();
            habitats.register_creature(child, egg.habitat, self.tick).map_err(|_| InvalidId)?;
            let entity = self.spawn_social_agent(&format!("organism-{}", child.raw()), child, position, 0.)?;
            let mut record = WorldOrganismRecord::newborn(child, entity, egg.genome, phenotype, self.tick)
                .map_err(map_organism_registry_error)?;
            record.birth_appearance = egg.appearance;
            record.fill_birth_reserves().map_err(map_organism_registry_error)?;
            self.register_organism_record(record)?;
            if let Some(form) = egg.form {
                self.dressing_mut().clay_forms.insert(child.raw(), form);
            }
            self.init_island_organism_vitals(child, position);
            self.replace_habitat_authority(habitats).map_err(|_| InvalidId)?;
            self.editor_remove_object(id)?;
        }
        Ok(())
    }
    fn place_island_memorials(&mut self) -> ContractResult<()> {
        let known = &self.island_dressing_state().unwrap().memorials;
        let fallen: Vec<_> = self
            .organism_registry
            .iter()
            .filter(|r| !r.lifecycle().is_alive() && !known.contains(&r.organism_id().raw()))
            .filter_map(|r| self.entity(r.world_entity_id()).map(|b| (r.organism_id().raw(), b.position)))
            .collect();
        for (id, position) in fallen {
            self.spawn_island_care(format!("memorial-{id}"), IslandCareKind::Memorial, position, 0., 1., 0)?;
            self.dressing_mut().memorials.insert(id);
        }
        Ok(())
    }
    pub(super) fn wildlife_contact(&self, organism: OrganismId) -> f32 {
        self.island_dressing_state()
            .filter(|s| s.wildlife.iter().any(|a| a.victim == Some(organism)))
            .map_or(0., |_| 0.022)
    }
    pub(super) fn island_care_at(&self, at: Vec3f, kind: IslandCareKind, reach: f32) -> Option<WorldEntityId> {
        let allow_carried = kind == IslandCareKind::Lantern;
        self.island_dressing_state()?.care.iter().find_map(|(&id, care)| {
            let id = WorldEntityId(id);
            (care.kind == kind
                && self.player_held_object() != Some(id)
                && self.entity(id).is_some_and(|o| {
                    !o.consumed && (allow_carried || o.carried_by.is_none()) && distance(at, o.position) < reach
                }))
            .then_some(id)
        })
    }
}

impl IslandDressingState {
    pub fn wear_at((wear, last): (u16, u64), now: u64) -> u16 {
        // Full recovery takes 12,000 simulated ticks, independent of frame rate.
        wear.min(3000).saturating_sub((now.saturating_sub(last) / 4).min(3000) as u16)
    }

    pub(super) fn tread(&mut self, from: Vec3f, to: Vec3f, now: u64) {
        let (dx, dz) = (to.x - from.x, to.z - from.z);
        let d = dx.hypot(dz);
        if !(0.001..=1.5).contains(&d) {
            return;
        }
        let n = (d * 4.).ceil() as u32;
        for i in 0..n {
            let u = (i as f32 + 0.5) / n as f32;
            let key = crate::shaping::at(from.x + u * dx, from.z + u * dz);
            let mark = self.footpaths.entry(key).or_default();
            *mark = ((Self::wear_at(*mark, now) + (1000. * d / n as f32).round() as u16).min(3000), now);
        }
    }
}

#[cfg(test)]
#[test]
fn saved_footpaths_recover_and_ignore_teleports() {
    let mut state = IslandDressingState::default();
    let legacy = serde_json::to_vec(&state).unwrap();
    assert!(!String::from_utf8_lossy(&legacy).contains("footpaths"));
    let p = Vec3f::new(0., 0., 0.);
    state.tread(p, Vec3f::new(10., 0., 0.), 5);
    assert!(state.footpaths.is_empty());
    for _ in 0..20 {
        state.tread(p, Vec3f::new(0.2, 0., 0.), 5);
    }
    let copy: IslandDressingState = serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
    let mark = copy.footpaths[&crate::shaping::at(0., 0.)];
    assert_eq!(IslandDressingState::wear_at(mark, 5), 3000);
    assert_eq!(IslandDressingState::wear_at(mark, 12005), 0);
    assert!(serde_json::from_slice::<IslandDressingState>(&legacy).unwrap().footpaths.is_empty());
}
