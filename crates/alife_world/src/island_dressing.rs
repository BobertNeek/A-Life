//! Authored island positions shared by world initialization and presentation.
use crate::FoodVariety;
use alife_core::Vec3f;
use serde::Deserialize;
use std::sync::OnceLock;

/// Shared by the body, station clearance, hand grip and the awakening mesh.
pub const CLAY_BALL_RADIUS: f32 = 0.18;

#[derive(Debug, Deserialize)]
pub struct IslandPlacement {
    pub id: String,
    pub kind: String,
    pub asset: String,
    pub position: [f32; 3],
    pub yaw: f32,
    pub scale: f32,
    pub support: String,
    parent_site: Option<String>,
}

impl IslandPlacement {
    pub fn at(&self) -> Vec3f {
        let [x, y, z] = self.position;
        Vec3f::new(x, y, z)
    }
    pub fn food(&self) -> Option<FoodVariety> {
        match self.kind.as_str() {
            "golden_chantrelle" => Some(FoodVariety::GoldenChantrelle),
            "hearth_acorn" => Some(FoodVariety::HearthAcorn),
            "pine_nut_cone" => Some(FoodVariety::PineNut),
            "alpine_star_berry" => Some(FoodVariety::AlpineStarBerry),
            "salve_moss_sprig" => Some(FoodVariety::SalveMoss),
            "venom_puff_shroom" => Some(FoodVariety::VenomPuffShroom),
            _ => None,
        }
    }
    pub fn growing_food(&self) -> Option<FoodVariety> {
        match self.kind.as_str() {
            "sunberry_bush" => Some(FoodVariety::Sunberry),
            "honey_melon_vine" => Some(FoodVariety::HoneyMelon),
            _ => None,
        }
    }
    pub(crate) fn food_drop(&self) -> Option<(FoodVariety, Vec3f)> {
        let mut at = self.at();
        if let Some(food) = self.food() {
            return Some((food, at));
        }
        let food = self.growing_food()?;
        at.x += 0.6 * self.yaw.cos();
        at.z += 0.6 * self.yaw.sin();
        Some((food, at))
    }
    pub fn care(&self) -> Option<IslandCareKind> {
        IslandCareKind::from_asset(&self.kind)
    }
    pub fn garden(&self) -> bool {
        self.kind == "garden_bed_wood" || self.kind.starts_with("crop_")
    }
}

pub fn island_dressing() -> &'static [IslandPlacement] {
    static DRESSING: OnceLock<Vec<IslandPlacement>> = OnceLock::new();
    DRESSING.get_or_init(|| {
        let mut rows: Vec<IslandPlacement> =
            serde_json::from_str(include_str!("../../alife_game_app/assets/landscape/island-v2/props-v2.json"))
                .expect("bundled island dressing manifest");
        let pavilion = rows.iter().find(|row| row.kind == "hearth_pavilion").unwrap().position;
        let [x, z] = crate::sanctuary::PAVILION_XZ;
        let y = crate::island_v2_terrain().surface().bed_height(x, z).unwrap_or(pavilion[1]) - 0.10;
        // The existing world-owned shelter and founder spawn share this anchor.
        for row in &mut rows {
            if row.kind == "hearth_pavilion" || row.parent_site.as_deref() == Some("hearth_pavilion") {
                row.position[0] += x - pavilion[0];
                row.position[1] += y - pavilion[1];
                row.position[2] += z - pavilion[2];
            }
        }
        rows
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum IslandCareKind {
    Ball,
    BellWheel,
    Doll,
    Drum,
    WindChimes,
    Swing,
    LeafBoat,
    SingingStone,
    Nest,
    Lantern,
    DewBowl,
    Incubator,
    Egg,
    Memorial,
}

impl IslandCareKind {
    pub const ALL: [Self; 14] = [
        Self::Ball,
        Self::BellWheel,
        Self::Doll,
        Self::Drum,
        Self::WindChimes,
        Self::Swing,
        Self::LeafBoat,
        Self::SingingStone,
        Self::Nest,
        Self::Lantern,
        Self::DewBowl,
        Self::Incubator,
        Self::Egg,
        Self::Memorial,
    ];
    pub const fn asset(self) -> &'static str {
        match self {
            Self::Ball => "stitched_ball",
            Self::BellWheel => "wooden_bell_wheel",
            Self::Doll => "woven_plush_doll",
            Self::Drum => "toy_drum",
            Self::WindChimes => "wind_chime_arch",
            Self::Swing => "rope_swing",
            Self::LeafBoat => "floating_leaf_boat",
            Self::SingingStone => "singing_stone_plate",
            Self::Nest => "woven_nest_bed",
            Self::Lantern => "camp_lantern",
            Self::DewBowl => "stone_dew_bowl",
            Self::Incubator => "egg_incubator_cradle",
            Self::Egg => "hearthling_egg",
            Self::Memorial => "memorial_blossom_stone",
        }
    }
    fn from_asset(asset: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.asset() == asset)
    }
    pub const fn portable(self) -> bool {
        matches!(
            self,
            Self::Ball | Self::BellWheel | Self::Doll | Self::LeafBoat | Self::Nest | Self::Lantern | Self::Egg
        )
    }
}

impl FoodVariety {
    pub const fn island_asset(self) -> &'static str {
        match self.island_recipe() {
            Self::Root | Self::SweetRoot => "sweet_root",
            Self::Fruit | Self::LanternPear => "lantern_pear",
            Self::Seed | Self::MeadowSeed => "meadow_seed_pod",
            Self::Sunberry => "sunberry_cluster",
            Self::SunFig => "sun_fig",
            Self::GoldenPeach => "golden_peach",
            Self::HoneyMelon => "honey_melon",
            Self::LotusBulb => "lotus_bulb",
            Self::HearthAcorn => "hearth_acorn",
            Self::PineNut => "pine_nut_cone",
            Self::GoldenChantrelle => "golden_chantrelle",
            Self::SalveMoss => "salve_moss_sprig",
            Self::AlpineStarBerry => "alpine_star_berry",
            Self::VenomPuffShroom => "venom_puff_shroom",
            Self::SpoiledFood => "spoiled_fruit",
        }
    }
}
