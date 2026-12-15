//! The persistent, interactive subset of the authored island dressing.
mod generation_capture;

use super::*;
use crate::island_dressing::{island_dressing, IslandCareKind};
use crate::VoxelTileCoord;
use serde::{Deserialize, Serialize};

pub const DEFAULT_ISLAND_HATCH_LIMIT: u8 = 24;
pub const MAX_ISLAND_HATCH_LIMIT: u8 = 64;
pub(super) const SCAVENGE_AT_EGGS: usize = 50;

/// Grounded physical cue profiles for Island radiant warmth landmarks.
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

#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct IslandDressingState {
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
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IslandEgg {
    pub genome: alife_core::CreatureGenome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub appearance: Option<crate::CreatureAppearanceGenome>,
    pub habitat: crate::HabitatId,
    /// Combined energy spent by the parents at conception.
    pub provision: f32,
    pub hatch_at: Tick,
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
        match self {
            Self::BristleBoar | Self::WildWaspHive => 1,
            _ => 3,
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

impl HeadlessWorld {
    pub fn island_dressing_state(&self) -> Option<&IslandDressingState> {
        self.island_life.as_ref()?.dressing.as_ref()
    }

    pub fn island_care(&self, id: WorldEntityId) -> Option<IslandCare> {
        self.island_dressing_state()?.care.get(&id.raw()).copied()
    }

    pub(super) fn remove_island_care(&mut self, id: WorldEntityId) {
        if let Some(dressing) = self
            .island_life
            .as_mut()
            .and_then(|life| life.dressing.as_mut())
        {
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

    fn dressing_mut(&mut self) -> &mut IslandDressingState {
        self.island_life
            .as_mut()
            .unwrap()
            .dressing
            .as_mut()
            .unwrap()
    }

    fn spawn_island_care(
        &mut self,
        label: String,
        kind: IslandCareKind,
        position: Vec3f,
        yaw: f32,
        scale: f32,
        note: u8,
    ) -> Result<WorldEntityId, ScaffoldContractError> {
        use IslandCareKind::*;
        let (body_kind, radius) = match kind {
            Ball | BellWheel => (WorldObjectKind::Ball, 0.25),
            Doll | LeafBoat | Egg | Memorial => (WorldObjectKind::Token, 0.27),
            Nest => (WorldObjectKind::Token, 0.63),
            Lantern => (WorldObjectKind::Token, 0.32),
            Drum | WindChimes | Swing | SingingStone => (WorldObjectKind::ActivityToy, 0.55),
            DewBowl | Incubator => (WorldObjectKind::Token, 0.60),
        };
        let id = self.editor_spawn_object(WorldEditorSpawnSpec {
            label,
            kind: body_kind,
            organism_id: None,
            position,
            radius,
            nutrition: 0.,
            hazard_pain: 0.,
            token_id: (body_kind == WorldObjectKind::Token).then_some(1),
        })?;
        // Floating props are supported by water, which the legacy editor grounds.
        if kind == LeafBoat {
            self.objects.get_mut(&id.raw()).unwrap().position = position;
        }
        self.apply_island_care_physical_properties(id, kind)?;
        self.dressing_mut().care.insert(
            id.raw(),
            IslandCare {
                kind,
                yaw,
                scale,
                water: 0.,
                pressed: false,
                note,
                struck_at: None,
            },
        );
        Ok(id)
    }

    fn apply_island_care_physical_properties(
        &mut self,
        id: WorldEntityId,
        kind: IslandCareKind,
    ) -> Result<(), ScaffoldContractError> {
        let mut physical = self
            .entity(id)
            .ok_or(ScaffoldContractError::InvalidId)?
            .grounded_physical;
        match kind {
            IslandCareKind::Lantern => {
                physical.color = ISLAND_LANTERN_COLOR;
                physical.material = ISLAND_LANTERN_MATERIAL;
                physical.shape = ISLAND_LANTERN_SHAPE;
                physical.chemical = [0.0; 3];
                physical.surface_temperature = ISLAND_LANTERN_TEMPERATURE;
            }
            IslandCareKind::Nest => {
                physical.color = ISLAND_NEST_COLOR;
                physical.material = ISLAND_NEST_MATERIAL;
                physical.shape = ISLAND_NEST_SHAPE;
                physical.chemical = [0.0; 3];
                physical.surface_temperature = ISLAND_NEST_TEMPERATURE;
            }
            IslandCareKind::Incubator => {
                physical.chemical = [0.0; 3];
                physical.surface_temperature = 0.45;
            }
            _ => {
                // Keep neutral decorative care props (including DewBowl) free of
                // Band 2/3 scent collisions and spurious heat/cold.
                physical.chemical[1] = 0.0;
                physical.chemical[2] = 0.0;
                physical.surface_temperature = 0.0;
            }
        }
        self.set_grounded_physical_properties(id, physical)
    }

    pub(super) fn neutralize_island_landmark_sensory(
        &mut self,
        id: WorldEntityId,
    ) -> Result<(), ScaffoldContractError> {
        let mut physical = self
            .entity(id)
            .ok_or(ScaffoldContractError::InvalidId)?
            .grounded_physical;
        physical.chemical[1] = 0.0;
        physical.chemical[2] = 0.0;
        physical.surface_temperature = 0.0;
        self.set_grounded_physical_properties(id, physical)
    }

    fn apply_emberstone_physical_properties(
        &mut self,
        id: WorldEntityId,
    ) -> Result<(), ScaffoldContractError> {
        let mut physical = self
            .entity(id)
            .ok_or(ScaffoldContractError::InvalidId)?
            .grounded_physical;
        physical.color = ISLAND_EMBERSTONE_COLOR;
        physical.material = ISLAND_EMBERSTONE_MATERIAL;
        physical.shape = ISLAND_EMBERSTONE_SHAPE;
        physical.chemical = ISLAND_EMBERSTONE_CHEMICAL;
        physical.surface_temperature = ISLAND_EMBERSTONE_TEMPERATURE;
        self.set_grounded_physical_properties(id, physical)
    }

    fn apply_hearth_physical_properties(
        &mut self,
        id: WorldEntityId,
    ) -> Result<(), ScaffoldContractError> {
        let mut physical = self
            .entity(id)
            .ok_or(ScaffoldContractError::InvalidId)?
            .grounded_physical;
        physical.color = ISLAND_HEARTH_COLOR;
        physical.material = ISLAND_HEARTH_MATERIAL;
        physical.shape = ISLAND_HEARTH_SHAPE;
        physical.chemical = ISLAND_HEARTH_CHEMICAL;
        physical.surface_temperature = ISLAND_HEARTH_TEMPERATURE;
        self.set_grounded_physical_properties(id, physical)
    }

    pub(super) fn start_island_dressing(&mut self) -> Result<(), ScaffoldContractError> {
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
                if self.ecology.orchard_beds.len() < crate::orchard::MAX_ORCHARD_BEDS {
                    if let Err(slot) = self
                        .ecology
                        .orchard_beds
                        .binary_search_by_key(&tile, |bed| bed.tile)
                    {
                        self.ecology.orchard_beds.insert(
                            slot,
                            crate::orchard::OrchardBed {
                                tile,
                                cycle_started: self.tick,
                                watered: false,
                                last_fruit: None,
                                offered: false,
                            },
                        );
                    }
                }
            } else if let Some((kind, radius, hazard_pain)) = match row.kind.as_str() {
                "bramble_thicket" => Some((WorldObjectKind::Obstacle, 1.35, 0.)),
                "volcanic_emberstone" => Some((WorldObjectKind::Hazard, 0.78, 0.01)),
                "mossy_boulder_a" | "mossy_boulder_b" => {
                    Some((WorldObjectKind::Obstacle, 0.92, 0.))
                }
                "trail_cairn" => Some((WorldObjectKind::Obstacle, 0.42, 0.)),
                "hearth_oak" | "lantern_pear_tree" | "silver_birch" | "autumn_maple"
                | "highland_pine" | "golden_peach_tree" | "sun_fig_tree" | "river_willow"
                | "coastal_cypress" => Some((WorldObjectKind::Obstacle, 0.32, 0.)),
                _ => None,
            } {
                let id = self.editor_spawn_object(WorldEditorSpawnSpec {
                    label: format!("island-landmark-{}-{}", row.kind, row.id),
                    kind,
                    organism_id: None,
                    position: at,
                    radius: radius * row.scale,
                    nutrition: 0.,
                    hazard_pain,
                    token_id: None,
                })?;
                if row.kind == "volcanic_emberstone" {
                    self.apply_emberstone_physical_properties(id)?;
                } else {
                    self.neutralize_island_landmark_sensory(id)?;
                }
            }
        }
        // One plot is within reach of the nursery as players learn the Hand.
        self.tend_orchard(VoxelTileCoord::new(101, 187))?;
        // Grounded Sanctuary Pavilion Hearth landmark so creatures can see and
        // feel radiant warmth at the shelter firepit without duplicate rendering.
        let [hx, hz] = super::island_life::PAVILION_HEARTH_XZ;
        let hy = self
            .terrain()
            .unwrap()
            .surface()
            .height(hx, hz)
            .unwrap_or(0.);
        let hearth = self.editor_spawn_object(WorldEditorSpawnSpec {
            label: "island-landmark-pavilion_hearth".into(),
            kind: WorldObjectKind::Obstacle,
            organism_id: None,
            position: Vec3f::new(hx, hy, hz),
            radius: 0.65,
            nutrition: 0.,
            hazard_pain: 0.,
            token_id: None,
        })?;
        self.apply_hearth_physical_properties(hearth)?;
        // Keep the basalt at the Feature #3 thermal bench as well as the natural scatter.
        let [x, z] = crate::sanctuary::EMBERSTONE_XZ;
        let y = self.terrain().unwrap().surface().height(x, z).unwrap_or(0.);
        let spring_ember = self.editor_spawn_object(WorldEditorSpawnSpec {
            label: "island-landmark-volcanic_emberstone-spring".into(),
            kind: WorldObjectKind::Hazard,
            organism_id: None,
            position: Vec3f::new(x, y, z),
            radius: 0.78,
            nutrition: 0.,
            hazard_pain: 0.01,
            token_id: None,
        })?;
        self.apply_emberstone_physical_properties(spring_ember)?;
        self.seed_island_wildlife()
    }

    pub(super) fn validate_island_dressing(&self) -> bool {
        let Some(state) = self.island_dressing_state() else {
            return true;
        };
        let mut ids = BTreeSet::new();
        let mut caps = BTreeMap::<_, usize>::new();
        state.care.iter().all(|(&key, care)| {
            care.yaw.is_finite()
                && (0.1..=10.).contains(&care.scale)
                && (0. ..=1.).contains(&care.water)
                && care.struck_at.is_none_or(|tick| tick <= self.tick)
                && self.objects.contains_key(&key)
        }) && state.eggs.iter().all(|(&key, egg)| {
            state
                .care
                .get(&key)
                .is_some_and(|care| care.kind == IslandCareKind::Egg)
                && (0. ..=1.).contains(&egg.provision)
                && egg.genome.express().is_ok()
                && egg.hatch_at.raw() <= self.tick.raw().saturating_add(1200)
        }) && state.wildlife.iter().all(|animal| {
            let count = caps.entry((animal.zone, animal.kind)).or_default();
            *count += 1;
            ids.insert(animal.id)
                && *count <= animal.kind.cap()
                && self.in_wildlife_zone(animal.zone, animal.home)
                && self.in_wildlife_zone(animal.zone, animal.position)
                && animal.yaw.is_finite()
                && animal.position.validate().is_ok()
                && animal
                    .prey
                    .is_none_or(|id| self.autonomous_critter(id).is_some())
                && animal.blocker.is_none_or(|id| {
                    self.entity(id)
                        .is_some_and(|object| object.kind == WorldObjectKind::Obstacle)
                })
        })
    }

    fn seed_island_wildlife(&mut self) -> Result<(), ScaffoldContractError> {
        use WildlifeKind::*;
        // Home ranges hug paths and shorelines. Their actual heights come from the shared field.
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
            let terrain = self.terrain().unwrap().surface();
            let at = Vec3f::new(x, terrain.height(x, z).unwrap_or(0.), z);
            let zone = self
                .ecology
                .zones
                .iter()
                .filter(|zone| self.in_wildlife_zone(zone.id, at))
                .min_by(|a, b| distance(a.center, at).total_cmp(&distance(b.center, at)))
                .ok_or(ScaffoldContractError::InvalidId)?
                .id;
            let id = index as u16 + 1;
            let prey = if let Some((speed, nutrition)) = kind.prey() {
                let prey = self.editor_spawn_object(WorldEditorSpawnSpec {
                    label: format!("wildlife-{}-{id}", kind.asset()),
                    kind: WorldObjectKind::Food,
                    organism_id: None,
                    position: at,
                    radius: 0.21,
                    nutrition,
                    hazard_pain: 0.,
                    token_id: None,
                })?;
                self.enable_autonomous_critter(prey, self.seed ^ u64::from(id) | 1, speed, 4.)?;
                Some(prey)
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
                blocker: None,
                victim: None,
            });
        }
        Ok(())
    }

    fn in_wildlife_zone(&self, id: crate::EcologyZoneId, at: Vec3f) -> bool {
        // Region four includes the winding river south of its lake radius.
        (id.raw() == 4 && (-22. ..=45.).contains(&at.x) && (0. ..=228.).contains(&at.z))
            || self
                .ecology
                .zones
                .iter()
                .any(|zone| zone.id == id && zone.contains(at))
    }

    pub(super) fn island_prey_destination(&self, id: WorldEntityId, at: Vec3f) -> bool {
        self.island_dressing_state()
            .and_then(|state| state.wildlife.iter().find(|animal| animal.prey == Some(id)))
            .is_none_or(|animal| {
                distance(at, animal.home) < 14. && self.in_wildlife_zone(animal.zone, at)
            })
    }

    pub(super) fn advance_island_dressing(&mut self) -> Result<(), ScaffoldContractError> {
        if self.island_climate.is_none() {
            return Ok(());
        }
        let Some(state) = self.island_dressing_state() else {
            return Ok(());
        };
        let wildlife = state.wildlife.clone();
        let care = state.care.clone();
        let tick = self.tick;
        for (id, previous) in care {
            let id = WorldEntityId(id);
            let Some(position) = self.entity(id).map(|object| object.position) else {
                continue;
            };
            let mut care = previous;
            match care.kind {
                IslandCareKind::SingingStone
                | IslandCareKind::Drum
                | IslandCareKind::WindChimes
                | IslandCareKind::Swing => {
                    care.pressed = self.objects.values().any(|object| {
                        !object.consumed
                            && object.carried_by.is_none()
                            && matches!(object.kind, WorldObjectKind::Agent | WorldObjectKind::Ball)
                            && distance(object.position, position) < 0.85
                    });
                    if care.pressed && !previous.pressed
                        || self.last_chime_strike == Some((tick, id))
                    {
                        care.struck_at = Some(tick);
                    }
                }
                IslandCareKind::LeafBoat if self.player_held_object() != Some(id) => {
                    let z = position.z + 0.035;
                    if self.island_water_at(position.x, z) == Some(crate::IslandWater::Fresh) {
                        self.objects.get_mut(&id.raw()).unwrap().position.z = z;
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
        self.hatch_island_eggs()?;
        self.place_island_memorials()?;
        Ok(())
    }

    fn advance_island_prey(&mut self, animal: &mut Wildlife) -> Result<(), ScaffoldContractError> {
        if animal.mode == WildlifeMode::Roam {
            if animal
                .prey
                .is_some_and(|id| self.entity(id).is_none_or(|body| body.consumed))
            {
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
            label: format!("wildlife-{}-{}", animal.kind.asset(), animal.id),
            kind: WorldObjectKind::Food,
            organism_id: None,
            position: animal.home,
            radius: 0.21,
            nutrition,
            hazard_pain: 0.,
            token_id: None,
        })?;
        self.enable_autonomous_critter(
            id,
            (self.seed ^ self.tick.raw() ^ u64::from(animal.id)) | 1,
            speed,
            4.,
        )?;
        animal.prey = Some(id);
        animal.mode = WildlifeMode::Roam;
        Ok(())
    }

    fn advance_wildlife(&mut self, animal: &mut Wildlife) -> Result<(), ScaffoldContractError> {
        use WildlifeKind::*;
        use WildlifeMode::*;
        let tick = self.tick;
        let t = tick.raw() as f32 * 0.05;
        let had_mode = animal.mode;
        let nearest = self
            .objects
            .values()
            .filter(|body| body.kind == WorldObjectKind::Agent && !body.consumed)
            .map(|body| {
                (
                    distance(animal.position, body.position),
                    body.position,
                    body.organism_id,
                )
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));
        let near = nearest.is_some_and(|(distance, _, _)| distance < 3.);
        animal.victim = None;
        match animal.kind {
            BristleBoar | WildWaspHive => match animal.mode {
                Warning if tick >= animal.until => {
                    let reach = if animal.kind == WildWaspHive {
                        1.8
                    } else {
                        5.5
                    };
                    animal.victim = nearest
                        .filter(|(d, _, _)| *d < reach)
                        .and_then(|(_, _, id)| id);
                    animal.mode = if animal.victim.is_some() {
                        Bump
                    } else {
                        Cooldown
                    };
                    animal.until = Tick::new(tick.raw() + 140);
                }
                Bump => animal.mode = Cooldown,
                Cooldown if tick >= animal.until => animal.mode = Roam,
                Roam if nearest.is_some_and(|(d, _, _)| d < animal.kind.warning_range()) => {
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
            let id = self.editor_spawn_object(WorldEditorSpawnSpec {
                label: format!("tucked-tortoise-{}", animal.id),
                kind: WorldObjectKind::Obstacle,
                organism_id: None,
                position: animal.position,
                radius: 0.42,
                nutrition: 0.,
                hazard_pain: 0.,
                token_id: None,
            })?;
            animal.blocker = Some(id);
        } else if animal.mode != Tucked && had_mode == Tucked {
            if let Some(id) = animal.blocker.take() {
                self.editor_remove_object(id)?;
            }
        }
        if matches!(animal.mode, Tucked | Warning | Bump) {
            if let Some((_, target, _)) = nearest.filter(|_| animal.kind == BristleBoar) {
                animal.yaw = (target.x - animal.position.x).atan2(target.z - animal.position.z);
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
        let (x, z) = if animal.kind == RiverOtter {
            (
                animal.home.x + phase.sin() * 0.75,
                animal.home.z + phase.cos() * range,
            )
        } else {
            (
                animal.home.x + phase.sin() * range,
                animal.home.z + phase.cos() * range,
            )
        };
        let terrain = self.terrain().unwrap().surface();
        let mut y = terrain.height(x, z).unwrap_or(animal.home.y) + height;
        if matches!(
            animal.kind,
            SunButterfly | ReedDragonfly | ForestSongbird | CoastalGull
        ) {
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
        }
        Ok(())
    }

    /// Deterministic native review setup using ordinary saved age and egg records.
    #[cfg(debug_assertions)]
    pub fn prepare_island_family_capture(&mut self) -> Result<(), ScaffoldContractError> {
        if self.tick != Tick::ZERO
            || !(3..=4).contains(&self.organism_registry.iter().count())
            || self.island_dressing_state().is_none()
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        let mut state = self.save_state();
        let records = state.organism_records.as_mut().unwrap();
        let reference =
            alife_core::PassiveBodyUpkeepPolicy::reference_lifespan_ticks(records[2].phenotype());
        let juvenile = records
            .get(3)
            .and_then(|record| {
                record
                    .phenotype()
                    .brain_genome
                    .developmental_schedule
                    .milestones
                    .iter()
                    .find(|milestone| milestone.stage == alife_core::DevelopmentStage::Juvenile)
                    .map(|milestone| milestone.begins_at.raw())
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
            let biology =
                alife_core::BiochemistryState::new_with_age(&phenotype, now, Tick::new(age))?;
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
        let desired = 9600;
        let phase_offset = (desired + crate::ISLAND_DAY_TICKS
            - now.raw() % crate::ISLAND_DAY_TICKS)
            % crate::ISLAND_DAY_TICKS;
        // The clock's standard origin is midday.
        let offset = (phase_offset + crate::ISLAND_DAY_TICKS - 9600) % crate::ISLAND_DAY_TICKS;
        state.island_climate = Some(crate::IslandClimate::at(self.seed, now, offset as u32));
        let mut staged = Self::from_save_state(&state)?;
        let mut family: Vec<_> = staged
            .organism_registry
            .iter()
            .map(|record| (record.organism_id().raw(), record.world_entity_id()))
            .collect();
        family.sort_unstable_by_key(|(organism, _)| *organism);
        for ((_, entity), [x, z]) in
            family
                .into_iter()
                .zip([[97.8, 187.3], [99.7, 185.8], [101.7, 186.4], [100.8, 188.2]])
        {
            staged.editor_move_object(entity, Vec3f::new(x, 0., z))?;
        }
        let adult = OrganismId(2);
        let genome = staged
            .organism_registry
            .get(adult)
            .unwrap()
            .genome()
            .clone();
        let habitat = staged.habitats.membership(adult).unwrap().habitat_id;
        staged.lay_island_egg(Vec3f::new(100.3, 0., 187.9), habitat, genome, None, 0.0)?;
        *self = staged;
        Ok(())
    }

    /// Frame a founder on walkable ground for an opt-in native portrait.
    #[cfg(debug_assertions)]
    pub fn prepare_island_portrait_capture(
        &mut self,
        [x, z]: [f32; 2],
        yaw: f32,
    ) -> Result<(), ScaffoldContractError> {
        if self.tick != Tick::ZERO || self.organism_registry.iter().count() != 1 || !yaw.is_finite()
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        let mut snapshot = self.save_state();
        let record = snapshot
            .organism_records
            .as_mut()
            .and_then(|rows| rows.first_mut())
            .ok_or(ScaffoldContractError::InvalidId)?;
        let id = record.world_entity_id();
        let organism = record.organism_id();
        let adult =
            Tick::new(u64::from(record.phenotype().development.maturation_duration_ticks) + 1);
        let phenotype = record.phenotype().clone();
        let biology = alife_core::BiochemistryState::new_with_age(&phenotype, adult, adult)?;
        *record = WorldOrganismRecord::new(
            organism,
            id,
            record.genome().clone(),
            phenotype,
            biology,
            Tick::ZERO,
        )
        .map_err(map_organism_registry_error)?;
        snapshot.tick = adult;
        if let Some(climate) = snapshot.island_climate {
            let old = u64::from(climate.start_offset);
            let cycles = adult
                .raw()
                .saturating_sub(old)
                .div_ceil(crate::ISLAND_DAY_TICKS);
            let shifted = old + cycles * crate::ISLAND_DAY_TICKS - adult.raw();
            snapshot.island_climate =
                Some(crate::IslandClimate::at(self.seed, adult, shifted as u32));
        }
        let mut staged = Self::from_save_state(&snapshot)?;
        staged.editor_move_object(id, Vec3f::new(x, 0., z))?;
        let agent = staged
            .objects
            .get_mut(&id.raw())
            .ok_or(ScaffoldContractError::InvalidId)?;
        agent.body_yaw = yaw;
        agent.head_yaw = 0.;
        let shelter = super::island_life::island_shelter_at(agent.position);
        if let Some(vitals) = staged
            .island_life
            .as_mut()
            .and_then(|life| life.bodies.get_mut(&organism.raw()))
        {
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
    ) -> Result<(), ScaffoldContractError> {
        let label = format!("hearthling-egg-{}", self.next_entity_id);
        let id = self.spawn_island_care(label, IslandCareKind::Egg, position, 0., 1., 0)?;
        let hatch_at = Tick::new(self.tick.raw().saturating_add(1200));
        self.dressing_mut().eggs.insert(
            id.raw(),
            IslandEgg {
                genome,
                appearance,
                habitat,
                provision,
                hatch_at,
            },
        );
        Ok(())
    }

    /// Keep sexual recombination and suppress new mutations for this Island only.
    pub fn disable_island_offspring_mutations(&mut self) -> Result<(), ScaffoldContractError> {
        let island = self
            .island_life
            .as_mut()
            .and_then(|life| life.dressing.as_mut())
            .ok_or(ScaffoldContractError::InvalidId)?;
        island.offspring_mutations_disabled = true;
        Ok(())
    }

    /// Limits new hatches only. A lower limit never displaces a living creature.
    pub fn set_island_hatch_limit(&mut self, limit: u8) {
        if let Some(island) = self
            .island_life
            .as_mut()
            .and_then(|life| life.dressing.as_mut())
        {
            island.hatch_limit =
                (limit != DEFAULT_ISLAND_HATCH_LIMIT).then_some(limit.min(MAX_ISLAND_HATCH_LIMIT));
        }
    }

    pub(super) fn egg_is_sheltered(&self, position: Vec3f) -> bool {
        self.island_care_at(position, IslandCareKind::Incubator, 1.2)
            .is_some()
            || self
                .island_care_at(position, IslandCareKind::Nest, 0.8)
                .is_some()
    }

    fn hatch_island_eggs(&mut self) -> Result<(), ScaffoldContractError> {
        let island = self.island_dressing_state().unwrap();
        let limit = island
            .hatch_limit
            .unwrap_or(DEFAULT_ISLAND_HATCH_LIMIT)
            .min(MAX_ISLAND_HATCH_LIMIT);
        if island.eggs.is_empty() {
            return Ok(());
        }
        let living = self
            .organism_registry
            .iter()
            .filter(|r| r.lifecycle().is_alive())
            .count();
        let ready: Vec<_> = island
            .eggs
            .iter()
            .filter_map(|(&id, egg)| {
                let id = WorldEntityId(id);
                let body = self.entity(id)?;
                let cozy = self.egg_is_sheltered(body.position);
                (self.player_held_object() != Some(id)
                    && body.carried_by.is_none()
                    && self.tick.raw().saturating_add(if cozy { 200 } else { 0 })
                        >= egg.hatch_at.raw())
                .then(|| (id, body.position, egg.clone()))
            })
            .take(usize::from(limit).saturating_sub(living))
            .collect();
        for (id, position, egg) in ready {
            let child = OrganismId(self.next_organism_id);
            self.next_organism_id = child
                .raw()
                .checked_add(1)
                .ok_or(ScaffoldContractError::InvalidId)?;
            let entity =
                self.spawn_social_agent(&format!("organism-{}", child.raw()), child, position, 0.)?;
            let phenotype = egg.genome.express()?;
            let mut record =
                WorldOrganismRecord::newborn(child, entity, egg.genome, phenotype, self.tick)
                    .map_err(map_organism_registry_error)?;
            record.birth_appearance = egg.appearance;
            record
                .fill_birth_reserves()
                .map_err(map_organism_registry_error)?;
            self.register_organism_record(record)?;
            self.init_island_organism_vitals(child, position);
            let mut habitats = self.habitats.clone();
            habitats
                .register_creature(child, egg.habitat, self.tick)
                .map_err(|_| ScaffoldContractError::InvalidId)?;
            self.replace_habitat_authority(habitats)
                .map_err(|_| ScaffoldContractError::InvalidId)?;
            self.editor_remove_object(id)?;
        }
        Ok(())
    }

    fn place_island_memorials(&mut self) -> Result<(), ScaffoldContractError> {
        let known = &self.island_dressing_state().unwrap().memorials;
        let fallen: Vec<_> = self
            .organism_registry
            .iter()
            .filter(|record| {
                !record.lifecycle().is_alive() && !known.contains(&record.organism_id().raw())
            })
            .filter_map(|record| {
                self.entity(record.world_entity_id())
                    .map(|body| (record.organism_id().raw(), body.position))
            })
            .collect();
        for (id, position) in fallen {
            self.spawn_island_care(
                format!("memorial-{id}"),
                IslandCareKind::Memorial,
                position,
                0.,
                1.,
                0,
            )?;
            self.dressing_mut().memorials.insert(id);
        }
        Ok(())
    }

    pub(super) fn wildlife_contact(&self, organism: OrganismId) -> f32 {
        self.island_dressing_state().map_or(0., |state| {
            if state
                .wildlife
                .iter()
                .any(|animal| animal.victim == Some(organism))
            {
                0.022
            } else {
                0.
            }
        })
    }

    pub(super) fn island_care_at(
        &self,
        at: Vec3f,
        kind: IslandCareKind,
        reach: f32,
    ) -> Option<WorldEntityId> {
        self.island_dressing_state()?
            .care
            .iter()
            .find_map(|(&id, care)| {
                let id = WorldEntityId(id);
                (care.kind == kind
                    && self.player_held_object() != Some(id)
                    && self
                        .entity(id)
                        .is_some_and(|object| distance(at, object.position) < reach))
                .then_some(id)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn restored(world: &HeadlessWorld) -> HeadlessWorld {
        let state = serde_json::to_vec(&world.save_state()).unwrap();
        let decoded = serde_json::from_slice(&state).unwrap();
        HeadlessWorld::from_save_state(&decoded).unwrap()
    }

    #[test]
    fn dressed_island_preserves_care_props_and_every_named_wildlife_species() {
        let mut world = HeadlessWorld::new(21);
        world.enable_island_v2_for_new_game().unwrap();
        assert_eq!(island_dressing().len(), 2539);
        let snapshot = world.island_dressing_state().unwrap();
        assert_eq!(
            snapshot
                .wildlife
                .iter()
                .map(|animal| animal.kind)
                .collect::<BTreeSet<_>>()
                .len(),
            13
        );
        assert_eq!(
            snapshot
                .wildlife
                .iter()
                .filter(|animal| animal.prey.is_some())
                .count(),
            9
        );
        let boar = snapshot
            .wildlife
            .iter()
            .find(|animal| animal.kind == WildlifeKind::BristleBoar)
            .unwrap();
        assert!(world.objects.values().all(|object| {
            object.kind != WorldObjectKind::Obstacle || distance(object.position, boar.home) > 8.
        }));
        let nest = snapshot
            .care
            .iter()
            .find(|(_, care)| care.kind == IslandCareKind::Nest)
            .map(|(&id, _)| WorldEntityId(id))
            .unwrap();
        world.begin_player_hold(nest).unwrap();
        let mut reopen = restored(&world);
        assert_eq!(reopen.player_held_object(), Some(nest));
        for world in [&mut world, &mut reopen] {
            let new_foot = Vec3f::new(97., 0., 192.);
            world.move_player_hold(new_foot).unwrap();
            world.release_player_hold().unwrap();
            for _ in 0..4 {
                world.try_advance_tick().unwrap();
            }
        }
        assert_eq!(world.entity(nest), reopen.entity(nest));
        assert_eq!(
            world.island_dressing_state(),
            reopen.island_dressing_state()
        );
    }

    #[test]
    #[cfg(debug_assertions)]
    fn family_capture_stages_survive_an_ordinary_world_restore() {
        let foundation = alife_core::FoundationWeightAsset::builtin_nano512_v1(
            alife_core::SensorProfile::GroundedObjectSlotsV1,
        )
        .unwrap();
        let mut world = crate::create_canonical_new_game(
            &crate::CanonicalNewGameConfig::phase3(21, 3).unwrap(),
            &foundation,
        )
        .unwrap()
        .world;
        world.enable_island_v2_for_new_game().unwrap();
        world.prepare_island_family_capture().unwrap();
        let world = restored(&world);
        let snapshot = world.presentation_snapshot();
        let stages = snapshot
            .organisms
            .iter()
            .map(|row| row.visible_life_stage(snapshot.tick).unwrap())
            .collect::<Vec<_>>();
        use alife_core::DevelopmentStage::*;
        assert_eq!(stages, [Hatchling, Adult, Elder]);
        assert_eq!(world.island_dressing_state().unwrap().eggs.len(), 1);
    }

    fn island_with_one_egg() -> (HeadlessWorld, WorldEntityId) {
        let foundation = alife_core::FoundationWeightAsset::builtin_nano512_v1(
            alife_core::SensorProfile::GroundedObjectSlotsV1,
        )
        .unwrap();
        let mut world = crate::create_canonical_new_game(
            &crate::CanonicalNewGameConfig::phase3(21, 1).unwrap(),
            &foundation,
        )
        .unwrap()
        .world;
        world.enable_island_v2_for_new_game().unwrap();
        let founder = OrganismId(1);
        let genome = world
            .organism_registry
            .get(founder)
            .unwrap()
            .genome()
            .clone();
        let habitat = world.habitats.membership(founder).unwrap().habitat_id;
        let appearance = world
            .organism_registry
            .get(founder)
            .unwrap()
            .birth_appearance();
        assert!(appearance.is_some());
        world
            .lay_island_egg(Vec3f::new(99., 0., 182.), habitat, genome, appearance, 0.5)
            .unwrap();
        let egg = WorldEntityId(
            *world
                .island_dressing_state()
                .unwrap()
                .eggs
                .keys()
                .next()
                .unwrap(),
        );
        (world, egg)
    }

    fn fill_eggs(world: &mut HeadlessWorld, count: usize) {
        let eggs = &world.island_dressing_state().unwrap().eggs;
        let egg = eggs.values().next().unwrap().clone();
        for _ in eggs.len()..count {
            world
                .lay_island_egg(
                    Vec3f::new(99., 0., 182.),
                    egg.habitat,
                    egg.genome.clone(),
                    egg.appearance,
                    egg.provision,
                )
                .unwrap();
        }
    }

    #[test]
    fn ready_eggs_wait_for_living_slots_and_resume_when_limit_changes() {
        let (mut world, _) = island_with_one_egg();
        let limit = usize::from(DEFAULT_ISLAND_HATCH_LIMIT);
        fill_eggs(&mut world, limit);
        let tick = world.tick();
        for egg in world.dressing_mut().eggs.values_mut() {
            egg.hatch_at = tick;
        }
        world.hatch_island_eggs().unwrap();
        assert_eq!(world.organism_registry.len(), limit);
        world.set_island_hatch_limit(0);
        fill_eggs(&mut world, 2);
        world.hatch_island_eggs().unwrap();
        assert_eq!(world.organism_registry.len(), limit);
        assert_eq!(world.island_dressing_state().unwrap().eggs.len(), 2);
        world.set_island_hatch_limit(DEFAULT_ISLAND_HATCH_LIMIT + 1);
        world.hatch_island_eggs().unwrap();
        assert_eq!(world.organism_registry.len(), limit + 1);
        assert_eq!(world.island_dressing_state().unwrap().eggs.len(), 1);
    }

    #[test]
    fn scavengers_only_eat_exposed_eggs_on_contact() {
        let (mut world, egg) = island_with_one_egg();
        let beetle = world
            .island_dressing_state()
            .unwrap()
            .wildlife
            .iter()
            .find(|animal| animal.kind == WildlifeKind::DewBeetle)
            .unwrap()
            .prey
            .unwrap();
        fill_eggs(&mut world, SCAVENGE_AT_EGGS - 1);
        world
            .editor_move_object(egg, world.entity(beetle).unwrap().position)
            .unwrap();
        world.try_advance_tick().unwrap();
        assert!(world.entity(egg).is_some());
        assert_ne!(
            world.autonomous_critter(beetle).unwrap().last_mode,
            crate::ecology::CritterMode::Scavenge
        );

        fill_eggs(&mut world, SCAVENGE_AT_EGGS);
        let at = world.entity(beetle).unwrap().position;
        world.editor_move_object(egg, at).unwrap();
        for kind in [IslandCareKind::Nest, IslandCareKind::Incubator] {
            let shelter = WorldEntityId(
                *world
                    .island_dressing_state()
                    .unwrap()
                    .care
                    .iter()
                    .find(|(_, care)| care.kind == kind)
                    .unwrap()
                    .0,
            );
            let previous = world.entity(shelter).unwrap().position;
            world.editor_move_object(shelter, at).unwrap();
            world.try_advance_tick().unwrap();
            assert!(world.entity(egg).is_some());
            world.editor_move_object(shelter, previous).unwrap();
        }
        world.begin_player_hold(egg).unwrap();
        world.try_advance_tick().unwrap();
        world.release_player_hold().unwrap();
        let beyond_reach = add(at, Vec3f::new(1., 0., 0.));
        world.editor_move_object(egg, beyond_reach).unwrap();
        world.try_advance_tick().unwrap();
        assert!(world.entity(egg).is_some());
        assert_eq!(
            world.autonomous_critter(beetle).unwrap().last_mode,
            crate::ecology::CritterMode::Scavenge
        );
        for _ in 0..40 {
            world.try_advance_tick().unwrap();
            if world.entity(egg).is_none() {
                break;
            }
        }
        assert!(world.entity(egg).is_none());
        let next = WorldEntityId(
            *world
                .island_dressing_state()
                .unwrap()
                .eggs
                .keys()
                .next()
                .unwrap(),
        );
        world
            .editor_move_object(next, world.entity(beetle).unwrap().position)
            .unwrap();
        world.try_advance_tick().unwrap();
        assert!(world.entity(next).is_some());
        world.set_island_hatch_limit(12);
        let saved = restored(&world);
        assert_eq!(
            saved.island_dressing_state().unwrap().eggs.len(),
            SCAVENGE_AT_EGGS - 1
        );
        assert_eq!(saved.island_dressing_state().unwrap().hatch_limit, Some(12));
        assert_eq!(saved.organism_registry.len(), 1);
    }

    #[test]
    fn island_egg_can_be_reopened_in_hand_and_hatches_on_its_new_support() {
        let (mut world, egg) = island_with_one_egg();
        let appearance = world.island_dressing_state().unwrap().eggs[&egg.raw()].appearance;
        world.begin_player_hold(egg).unwrap();
        let mut world = restored(&world);
        world.move_player_hold(Vec3f::new(104., 0., 184.)).unwrap();
        world.release_player_hold().unwrap();
        world
            .dressing_mut()
            .eggs
            .get_mut(&egg.raw())
            .unwrap()
            .hatch_at = world.tick();
        world.hatch_island_eggs().unwrap();
        assert!(world.entity(egg).is_none());
        let newborn = world.organism_registry.get(OrganismId(2)).unwrap();
        assert_eq!(newborn.birth_appearance(), appearance);
        assert_eq!(newborn.biochemistry().body.energy, 1.0);
        let body = world.entity(newborn.world_entity_id()).unwrap();
        assert_eq!((body.position.x, body.position.z), (104., 184.));
        assert_eq!(newborn.age_at(world.tick()).unwrap(), Tick::ZERO);
        let reopen = restored(&world);
        assert_eq!(
            reopen
                .organism_registry
                .get(OrganismId(2))
                .unwrap()
                .biochemistry()
                .body,
            newborn.biochemistry().body
        );
        assert_eq!(world.entity(body.id), reopen.entity(body.id));
        let row = reopen
            .presentation_snapshot()
            .organisms
            .into_iter()
            .find(|row| row.organism_id == OrganismId(2))
            .unwrap();
        assert_eq!(
            row.visible_life_stage(reopen.tick()),
            Some(alife_core::DevelopmentStage::Hatchling)
        );
        let reference =
            alife_core::PassiveBodyUpkeepPolicy::reference_lifespan_ticks(&row.phenotype);
        let age = |age| Tick::new(row.birth_tick.raw() + age);
        assert_eq!(
            row.visible_life_stage(age(reference / 2)),
            Some(alife_core::DevelopmentStage::Adult)
        );
        assert_eq!(
            row.visible_life_stage(age(reference * 3 / 4)),
            Some(alife_core::DevelopmentStage::Elder)
        );
    }
}
