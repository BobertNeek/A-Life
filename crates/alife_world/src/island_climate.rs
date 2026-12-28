use alife_core::{ScaffoldContractError, Tick, Vec3f};
use serde::{Deserialize, Serialize};

use crate::{EcologyZoneId, TerrainZone, TerrainZoneKind, WorldTerrain, NURSERY_CENTER};

pub const ISLAND_DAY_TICKS: u64 = 19_200;
const NOON_TICK: u64 = ISLAND_DAY_TICKS / 2;
const WEATHER_INTERVAL: u64 = 3_200;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DayPhase {
    Dawn,
    Day,
    Dusk,
    Night,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum IslandWeather {
    Clear,
    Breeze,
    Rain,
    Mist,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IslandClimate {
    pub day: u64,
    pub tick_of_day: u32,
    pub weather: IslandWeather,
    #[serde(default)]
    pub(crate) start_offset: u32,
}

impl IslandClimate {
    pub(crate) fn at(seed: u64, tick: Tick, start_offset: u32) -> Self {
        let elapsed = tick.raw().saturating_add(u64::from(start_offset));
        let offset = elapsed % ISLAND_DAY_TICKS + NOON_TICK;
        let span = elapsed / WEATHER_INTERVAL;
        // An independent rank for every weather window makes save/restore
        // and skipped render frames independent of RNG consumption.
        let mut rank = seed ^ (span + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        rank = (rank ^ (rank >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        rank = (rank ^ (rank >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let weather = match (rank ^ (rank >> 31)) % 100 {
            0..55 => IslandWeather::Clear,
            55..75 => IslandWeather::Breeze,
            75..93 => IslandWeather::Rain,
            _ => IslandWeather::Mist,
        };
        Self {
            day: 1 + elapsed / ISLAND_DAY_TICKS + offset / ISLAND_DAY_TICKS,
            tick_of_day: (offset % ISLAND_DAY_TICKS) as u32,
            weather,
            start_offset,
        }
    }
    pub fn phase(self) -> DayPhase {
        match self.tick_of_day {
            4400..6800 => DayPhase::Dawn,
            6800..13200 => DayPhase::Day,
            13200..15600 => DayPhase::Dusk,
            _ => DayPhase::Night,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum IslandWater {
    Fresh,
    Salt,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZoneMicroclimate {
    pub map_label: String,
    pub warmth_offset_c: f32,
    pub wind_exposure: f32,
    pub humidity: f32,
    pub water: Option<IslandWater>,
}

impl ZoneMicroclimate {
    pub(crate) fn valid(&self) -> bool {
        !self.map_label.is_empty()
            && self.warmth_offset_c.is_finite()
            && (0.0..=1.0).contains(&self.wind_exposure)
            && (0.0..=1.0).contains(&self.humidity)
    }
}

pub const SILVER_RUN_CROSSING: [f32; 2] = [15., 130.];
pub const SILVER_RUN_FORD: [f32; 2] = [25., 220.];

pub(crate) fn zones(terrain: &WorldTerrain) -> Result<Vec<TerrainZone>, ScaffoldContractError> {
    use IslandWater::{Fresh, Salt};
    use TerrainZoneKind::{Grove, Meadow, Nest, Rocky, Wetland};
    // Lake and river form the watershed in numbered region 4.
    let regions = [
        ("Sanctuary Nursery", "Nursery", Nest, NURSERY_CENTER.x, NURSERY_CENTER.z, 42., 2.5, 0.18, 0.58, None),
        ("Sunbeam Orchard Terrace", "Sunbeam Orchard", Meadow, 110., 80., 39., 3., 0.32, 0.50, None),
        ("South Bay", "South Bay", Wetland, 90., 310., 83., 2., 0.55, 0.72, Some(Salt)),
        ("Emerald Lake & Silver-Run River", "Emerald Lake", Wetland, 0., -40., 62., -1., 0.31, 0.84, Some(Fresh)),
        ("SW Tidepool Cove", "Tidepool Cove", Rocky, -180., 275., 44., 1., 0.50, 0.75, Some(Salt)),
        ("Whispering Woods", "Whispering Woods", Grove, -210., 180., 63., -1.5, 0.15, 0.72, None),
        ("Bramble Ravine", "Bramble Ravine", Grove, -140., 90., 45., -2., 0.16, 0.85, None),
        ("Sunlit Meadow", "Sunlit Meadow", Meadow, -240., -10., 60., 2., 0.55, 0.46, None),
        ("East Reed Marsh", "Reed Marsh", Wetland, 260., 75., 40., 0.5, 0.23, 0.90, Some(Fresh)),
        ("Mist Falls Gorge", "Mist Falls", Wetland, 0., -135., 44., -4., 0.35, 0.94, Some(Fresh)),
        ("Amber Fruit Terraces", "Amber Terraces", Grove, 230., -60., 65., 5., 0.48, 0.35, None),
        ("West Pine Highlands", "Pine Highlands", Grove, -210., -170., 72., -5., 0.70, 0.40, None),
        ("Hot Springs Basin", "Hot Springs", Wetland, 110., -200., 47., 7., 0.25, 0.91, Some(Fresh)),
        ("Eagle Crest Summit", "Eagle Crest", Rocky, 20., -290., 58., -9., 0.95, 0.30, None),
    ];
    regions
        .into_iter()
        .enumerate()
        .map(|(i, (name, map, kind, x, z, radius, warmth, wind, humidity, water))| {
            let y = terrain.surface().height(x, z).ok_or(ScaffoldContractError::InvalidId)?;
            let mut zone = TerrainZone::new(
                EcologyZoneId(i as u32 + 1),
                name,
                kind,
                Vec3f::new(x, y, z),
                radius,
                if i < 2 { 0.8 } else { 0.55 },
                0.,
            )?;
            zone.microclimate = Some(ZoneMicroclimate {
                map_label: map.to_string(),
                warmth_offset_c: warmth,
                wind_exposure: wind,
                humidity,
                water,
            });
            Ok(zone)
        })
        .collect()
}

pub(crate) fn horizontal_distance(center: Vec3f, x: f32, z: f32) -> f32 {
    (x - center.x).hypot(z - center.z)
}

/// Water height along the authored freshwater course. Land above the stage
/// is a bank, even when it lies within the watershed's climate footprint.
fn river_stage(x: f32, z: f32) -> Option<f32> {
    const BANKS: &[(f32, f32, f32, f32)] = &[
        (5., -28., 18., 9.),
        (39., 14., 17.2, 14.),
        (40., 32., 16.2, 17.),
        (20., 48., 15.3, 13.),
        (-17., 60., 14.7, 10.),
        (-29., 71., 14., 8.),
        (-21., 83., 13.4, 7.),
        (2., 106., 12., 7.),
        (15., 130., 10.7, 5.),
        (25., 148., 9.65, 7.),
        (43., 162., 8.85, 9.),
        (59., 180., 7.8, 13.),
        (57., 192., 7.0, 10.),
        (45., 205., 6.15, 11.),
        (25., 220., 5.1, 18.),
        (-15., 244., 3.9, 9.),
        (-39., 261., 3.1, 11.),
        (-35., 273., 2.5, 9.),
        (5., 279., 2.2, 8.),
        (27., 290., 1.55, 9.),
        (40., 306., 0.63, 17.),
        (45., 320., 0., 24.),
    ];
    BANKS.windows(2).find_map(|pair| {
        let [(ax, az, ah, aw), (bx, bz, bh, bw)] = [pair[0], pair[1]];
        if !(az..=bz).contains(&z) {
            return None;
        }
        let t = (z - az) / (bz - az);
        ((x - (ax + (bx - ax) * t)).abs() <= aw + (bw - aw) * t).then_some(ah + (bh - ah) * t)
    })
}

pub(crate) fn water_at(terrain: &WorldTerrain, x: f32, z: f32) -> Option<IslandWater> {
    water_column(terrain, x, z).map(|(kind, _)| kind)
}

/// Bed queries still see a river under a bridge. Foot contact also needs its level.
pub(crate) fn water_column(terrain: &WorldTerrain, x: f32, z: f32) -> Option<(IslandWater, f32)> {
    let ground = terrain.surface().bed_height(x, z)?;
    if let Some(sea) = terrain.surface().water_level.filter(|&sea| ground < sea) {
        // A shaped flood can overtop a deck even where the bed is below sea level.
        let level = terrain.surface().water_height_at(x, z).map_or(sea, |flood| sea.max(flood));
        return Some((IslandWater::Salt, level));
    }
    let stage = if terrain.surface().flood().depth.contains_key(&crate::shaping::at(x, z)) {
        terrain.surface().water_height_at(x, z).filter(|y| *y > ground)?
    } else {
        fresh_stage(terrain, x, z)?
    };
    Some((IslandWater::Fresh, stage))
}

pub(crate) fn fresh_stage(terrain: &WorldTerrain, x: f32, z: f32) -> Option<f32> {
    let ground = terrain.surface().bed_height(x, z)?;
    // Three distinct travertine basins on the high bench.
    if (97.0..=192.0).contains(&x) && (-248.0..=-164.0).contains(&z) {
        let basins = [
            (
                80.1,
                &[
                    (140., -237.),
                    (154., -246.),
                    (173., -244.),
                    (189., -235.),
                    (185., -228.),
                    (165., -228.),
                    (154., -220.),
                    (139., -221.),
                ][..],
            ),
            (
                76.3,
                &[
                    (129., -207.),
                    (149., -215.),
                    (173., -215.),
                    (183., -208.),
                    (169., -198.),
                    (156., -199.),
                    (140., -190.),
                    (126., -191.),
                ][..],
            ),
            (
                71.6,
                &[
                    (100., -177.),
                    (113., -181.),
                    (129., -179.),
                    (146., -186.),
                    (156., -183.),
                    (147., -169.),
                    (133., -165.),
                    (105., -166.),
                ][..],
            ),
        ];
        if let Some((stage, _)) =
            basins.into_iter().find(|&(stage, outline)| ground < stage && inside_outline(x, z, outline))
        {
            return Some(stage);
        }
    }
    if let Some(stage) = river_stage(x, z).filter(|v| *v > 0. && ground < *v) {
        return Some(stage);
    }
    if (x / 57.).powi(2) + ((z + 40.) / 61.).powi(2) <= 1. && ground < 18. {
        return Some(18.);
    }
    if (240.0..=302.0).contains(&x) && (54.0..134.0).contains(&z) && ground < (2.15 * (134. - z) / 80.).max(0.) {
        return Some(2.15 * (134. - z) / 80.);
    }
    (x.abs() < 22. && (-244. ..=-102.).contains(&z) && ground > 18. && ground < 23. + (-z - 100.) * 0.39)
        .then_some(23. + (-z - 100.) * 0.39)
}

fn inside_outline(x: f32, z: f32, outline: &[(f32, f32)]) -> bool {
    outline.iter().zip(outline.iter().cycle().skip(1)).fold(false, |inside, (&(ax, az), &(bx, bz))| {
        inside ^ ((az > z) != (bz > z) && x < ax + (bx - ax) * (z - az) / (bz - az))
    })
}
