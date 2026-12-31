//! Shared positions for the physical sanctuary and its rendered landmarks.
use crate::WorldTerrain;
use alife_core::Vec3f;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SanctuaryModel {
    LanternPear,
    HearthOak,
    AutumnMaple,
    SilverBirch,
    HighlandPine,
    SunFig,
    GoldenPeach,
    RiverWillow,
    CoastalCypress,
    MotherTree,
    Pavilion,
    Bridge,
    SteppingStones,
    Shrine,
    Emberstone,
    Cairn,
    BoulderA,
    BoulderB,
    Bramble,
}

impl SanctuaryModel {
    pub const fn asset(self) -> &'static str {
        match self {
            Self::LanternPear => "lantern_pear_tree",
            Self::HearthOak => "hearth_oak",
            Self::AutumnMaple => "autumn_maple",
            Self::SilverBirch => "silver_birch",
            Self::HighlandPine => "highland_pine",
            Self::SunFig => "sun_fig_tree",
            Self::GoldenPeach => "golden_peach_tree",
            Self::RiverWillow => "river_willow",
            Self::CoastalCypress => "coastal_cypress",
            Self::MotherTree => "ancient_mother_tree",
            Self::Pavilion => "hearth_pavilion",
            Self::Bridge => "wooden_bridge",
            Self::SteppingStones => "stepping_stones",
            Self::Shrine => "lineage_shrine",
            Self::Emberstone => "volcanic_emberstone",
            Self::Cairn => "trail_cairn",
            Self::BoulderA => "mossy_boulder_a",
            Self::BoulderB => "mossy_boulder_b",
            Self::Bramble => "bramble_thicket",
        }
    }
    pub const fn is_tree(self) -> bool {
        matches!(
            self,
            Self::LanternPear
                | Self::HearthOak
                | Self::AutumnMaple
                | Self::SilverBirch
                | Self::HighlandPine
                | Self::SunFig
                | Self::GoldenPeach
                | Self::RiverWillow
                | Self::CoastalCypress
                | Self::MotherTree
        )
    }
    pub const fn has_lod(self) -> bool {
        self.is_tree() || matches!(self, Self::Bramble)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SanctuaryPlacement {
    pub model: SanctuaryModel,
    pub position: Vec3f,
    pub yaw: f32,
    pub scale: f32,
}

pub const PAVILION_XZ: [f32; 2] = [95., 185.];
pub const MOTHER_TREE_XZ: [f32; 2] = [-200., 165.];
pub const BRIDGE_XZ: [f32; 2] = [15., 130.];
pub const EMBERSTONE_XZ: [f32; 2] = [181., -197.];
pub const BRAMBLE_XZ: [f32; 2] = [-140., 90.];
pub const RAIN_PUDDLES: [([f32; 2], f32); 6] = [
    ([80., 181.], 1.15),
    ([87., 195.], 1.25),
    ([114., 177.], 0.95),
    ([52., 149.], 1.10),
    ([108., 91.], 1.20),
    ([245., 97.], 1.35),
];

pub(crate) fn rain_puddle(x: f32, z: f32) -> bool {
    RAIN_PUDDLES.iter().any(|(center, radius)| within(Vec3f::new(x, 0., z), *center, *radius))
}

pub fn sanctuary_placements(terrain: &WorldTerrain) -> Vec<SanctuaryPlacement> {
    use SanctuaryModel::*;
    let surface = terrain.surface();
    let mut out = Vec::new();
    let mut place = |model, [x, z]: [f32; 2], yaw, scale, sink| {
        if let Some(y) = surface.bed_height(x, z) {
            out.push(SanctuaryPlacement { model, position: Vec3f::new(x, y - sink, z), yaw, scale });
        }
    };
    for (model, at, yaw, scale, sink) in [
        (Pavilion, PAVILION_XZ, 0., 1., 0.10),
        (Bridge, BRIDGE_XZ, 0., 1., 0.),
        (SteppingStones, [25., 220.], 0., 1., 0.),
        (Shrine, [109., 164.], -0.22, 1., 0.11),
        (MotherTree, MOTHER_TREE_XZ, 0., 1., 0.15),
        (Bramble, BRAMBLE_XZ, 0.24, 1., 0.08),
        (Bramble, [-153., 96.], -0.25, 0.94, 0.10),
        (Emberstone, EMBERSTONE_XZ, 0.45, 1., 0.14),
        (Cairn, [37., 127.], 0.1, 1., 0.1),
        (Cairn, [112., 195.], 0.5, 1., 0.1),
        (Cairn, [151., -192.], 0., 0.92, 0.15),
        (BoulderA, [121., 187.], 0.5, 1.0, 0.24),
        (BoulderB, [60., 157.], 0.8, 0.9, 0.22),
        (BoulderA, [-186., 148.], 0.6, 1.15, 0.26),
        (BoulderB, [175., -195.], 0.9, 1., 0.24),
    ] {
        place(model, at, yaw, scale, sink);
    }
    for (model, grove) in [
        (
            LanternPear,
            &[[82., 167.], [105., 173.], [115., 163.], [119., 146.], [108., 106.], [127., 98.], [134., 84.]][..],
        ),
        (
            HearthOak,
            &[
                [75., 155.],
                [110., 153.],
                [128., 178.],
                [-187., 173.],
                [-173., 163.],
                [-202., 143.],
                [-213., 147.],
                [-159., 132.],
            ][..],
        ),
        (AutumnMaple, &[[-189., 154.], [-218., 173.], [-225., 152.], [-165., 109.], [-146., 115.], [-149., 83.]][..]),
        (SilverBirch, &[[-160., 155.], [-178., 198.], [-97., 104.], [-70., 85.], [125., 188.]][..]),
        (
            HighlandPine,
            &[
                [-182., -104.],
                [-211., -112.],
                [-163., -116.],
                [-154., -142.],
                [-147., -116.],
                [-102., -89.],
                [142., -190.],
                [165., -185.],
            ][..],
        ),
        (SunFig, &[[163., -47.], [174., -53.], [185., -48.], [193., -62.], [212., -39.]][..]),
        (GoldenPeach, &[[202., -25.], [192., -17.], [179., -28.], [172., -33.], [146., -24.]][..]),
        (
            RiverWillow,
            &[[47., 166.], [44., 147.], [27., 116.], [34., 102.], [-31., 113.], [270., 78.], [257., 93.]][..],
        ),
        (CoastalCypress, &[[144., 259.], [126., 269.], [106., 275.], [-126., 260.], [-144., 247.], [-159., 234.]][..]),
    ] {
        for (index, &[x, z]) in grove.iter().enumerate() {
            if surface.height(x, z).is_some_and(|height| height > 1.)
                && crate::island_climate::water_at(terrain, x, z).is_none()
            {
                place(model, [x, z], index as f32 * 2.399_96, 0.86 + (index % 4) as f32 * 0.095, 0.15);
            }
        }
    }
    out
}

pub(crate) fn within(at: Vec3f, center: [f32; 2], radius: f32) -> bool {
    (at.x - center[0]).powi(2) + (at.z - center[1]).powi(2) <= radius * radius
}

/// Movable structures, each identified independently of its current site.
/// The river crossing belongs to the terrain collision surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum Building {
    Pavilion,
    Shrine,
    Kiln,
    Sundial,
    Chimes,
    Swing,
}

impl Building {
    pub const ALL: [Self; 6] = [Self::Pavilion, Self::Shrine, Self::Kiln, Self::Sundial, Self::Chimes, Self::Swing];
    pub fn asset(self) -> &'static str {
        match self {
            Self::Pavilion => "hearth_pavilion",
            Self::Shrine => "lineage_shrine",
            Self::Kiln => "egg_incubator_cradle",
            Self::Sundial => "celestial_sundial_ring",
            Self::Chimes => "wind_chime_arch",
            Self::Swing => "rope_swing",
        }
    }
    pub fn radius(self) -> f32 {
        match self {
            Self::Pavilion => 3.8,
            Self::Shrine => 1.65,
            Self::Kiln => 0.65,
            Self::Sundial => 1.45,
            Self::Chimes | Self::Swing => 1.0,
        }
    }
    pub fn site(self) -> &'static crate::island_dressing::IslandPlacement {
        crate::island_dressing::island_dressing().iter().find(|r| r.kind == self.asset()).expect("island building")
    }
}
