//! Physical examples within shared categories. These recipes are construction
//! data, never semantic labels or desirability scores supplied to the brain.
use crate::{GroundedPhysicalProperties, HeadlessWorld, WorldEditorSpawnSpec, WorldObject, WorldObjectKind};
use alife_core::{OrganismId, ScaffoldContractError, Vec3f, WorldEntityId};
use serde::{Deserialize, Serialize};

/// Bounded pool of persistent, reusable physical playthings offered by the Hand.
pub const PLAYER_PLAYTHING_LABELS: [&str; 4] =
    ["player-plaything", "player-plaything-2", "player-plaything-3", "player-plaything-4"];
const PLAYER_PLAYTHING_PROTECT_RADIUS: f32 = 2.0;
const BALL_RADIUS: f32 = 0.3;
const TABLE_RADIUS: f32 = 0.5;

pub fn is_player_plaything_label(label: &str) -> bool {
    let normalized = label.trim().to_ascii_lowercase();
    PLAYER_PLAYTHING_LABELS.iter().any(|&slot| slot == normalized)
}

fn vec3_distance(a: Vec3f, b: Vec3f) -> f32 {
    let (dx, dy, dz) = (a.x - b.x, a.y - b.y, a.z - b.z);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn plaything_is_reusable(world: &HeadlessWorld, toy: &WorldObject, recipient: Option<OrganismId>) -> bool {
    let valid_kind =
        toy.kind == WorldObjectKind::Ball || (toy.kind == WorldObjectKind::Token && toy.token_id == Some(1));
    if !valid_kind
        || toy.consumed
        || toy.carried_by.is_some()
        || toy.activity_hold
        || world.player_held_object() == Some(toy.id)
    {
        return false;
    }
    !world.organism_registry().iter().any(|record| {
        record.lifecycle().is_alive()
            && Some(record.organism_id()) != recipient
            && world
                .entity(record.world_entity_id())
                .is_some_and(|other| vec3_distance(other.position, toy.position) <= PLAYER_PLAYTHING_PROTECT_RADIUS)
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FoodVariety {
    Root,
    Fruit,
    Seed,
    LanternPear,
    Sunberry,
    SunFig,
    GoldenPeach,
    HoneyMelon,
    SweetRoot,
    LotusBulb,
    MeadowSeed,
    HearthAcorn,
    PineNut,
    GoldenChantrelle,
    SalveMoss,
    AlpineStarBerry,
    VenomPuffShroom,
    SpoiledFood,
}

pub(crate) struct FoodRecipe {
    pub nutrition: f32,
    pub warmth: f32,
    pub recovery: f32,
    pub discomfort: f32,
    pub fresh_ticks: u64,
    pub bites: u8,
    color: [f32; 3],
    shape: [f32; 3],
    chemical: [f32; 3],
}

impl FoodVariety {
    pub const ISLAND: [Self; 14] = [
        Self::LanternPear,
        Self::Sunberry,
        Self::SunFig,
        Self::GoldenPeach,
        Self::HoneyMelon,
        Self::SweetRoot,
        Self::LotusBulb,
        Self::MeadowSeed,
        Self::HearthAcorn,
        Self::PineNut,
        Self::GoldenChantrelle,
        Self::SalveMoss,
        Self::AlpineStarBerry,
        Self::VenomPuffShroom,
    ];
    pub const fn from_seed(seed: u64) -> Self {
        match seed % 3 {
            0 => Self::Root,
            1 => Self::Fruit,
            _ => Self::Seed,
        }
    }
    pub const fn nutrition(self) -> f32 {
        self.recipe().nutrition
    }
    pub(crate) const fn island_recipe(self) -> Self {
        match self {
            Self::Root => Self::SweetRoot,
            Self::Fruit => Self::LanternPear,
            Self::Seed => Self::MeadowSeed,
            variety => variety,
        }
    }
    pub(crate) const fn recipe(self) -> FoodRecipe {
        let (nutrition, warmth, recovery, discomfort, days, bites, color, shape, chemical) = match self {
            Self::Root => (0.65, 0., 0., 0., 4, 1, [0.95, 0.38, 0.08], [0.45, 0.9, 0.45], [0.8, 0.25, 0.35]),
            Self::Fruit => (0.45, 0., 0., 0., 4, 1, [0.85, 0.12, 0.08], [0.85, 0.8, 0.85], [0.85, 0.65, 0.8]),
            Self::Seed => (0.85, 0., 0., 0., 16, 1, [0.65, 0.5, 0.22], [0.55, 0.35, 0.45], [0.75, 0.1, 0.15]),
            Self::LanternPear => {
                (0.55, 0.045, 0., 0., 4, 1, [0.93, 0.74, 0.19], [0.72, 0.94, 0.70], [0.85, 0.60, 0.74])
            }
            Self::Sunberry => (0.35, 0., 0., 0., 3, 1, [0.78, 0.14, 0.21], [0.85, 0.50, 0.72], [0.73, 0.46, 0.65]),
            Self::SunFig => (0.70, 0., 0., 0., 3, 1, [0.55, 0.30, 0.44], [0.63, 0.90, 0.65], [0.92, 0.48, 0.77]),
            Self::GoldenPeach => {
                (0.60, -0.045, 0., 0., 3, 1, [0.99, 0.54, 0.28], [0.80, 0.67, 0.81], [0.82, 0.74, 0.65])
            }
            Self::HoneyMelon => (0.85, 0., 0., 0., 5, 3, [0.87, 0.66, 0.25], [1., 0.72, 0.85], [0.79, 0.51, 0.63]),
            Self::SweetRoot => (0.65, 0., 0., 0., 8, 1, [0.95, 0.38, 0.08], [0.45, 0.9, 0.45], [0.8, 0.25, 0.35]),
            Self::LotusBulb => (0.50, 0., 0., 0., 5, 1, [0.92, 0.87, 0.68], [0.49, 0.54, 0.93], [0.44, 0.68, 0.31]),
            Self::MeadowSeed => (0.85, 0., 0., 0., 16, 1, [0.65, 0.5, 0.22], [0.55, 0.35, 0.45], [0.75, 0.1, 0.15]),
            Self::HearthAcorn => {
                (0.80, 0.035, 0., 0., 16, 1, [0.66, 0.38, 0.19], [0.56, 0.66, 0.56], [0.73, 0.22, 0.39])
            }
            Self::PineNut => (0.80, 0.035, 0., 0., 16, 1, [0.79, 0.62, 0.37], [0.34, 0.53, 0.43], [0.68, 0.24, 0.28]),
            Self::GoldenChantrelle => {
                (0.50, 0., 0., 0., 4, 1, [0.95, 0.64, 0.16], [0.74, 0.68, 0.64], [0.55, 0.59, 0.50])
            }
            Self::SalveMoss => (0.15, 0., 0.12, 0., 8, 1, [0.46, 0.72, 0.53], [0.92, 0.25, 0.65], [0.39, 0.45, 0.25]),
            Self::AlpineStarBerry => {
                (0.60, 0.16, 0., 0., 6, 1, [0.46, 0.66, 0.92], [0.61, 0.61, 0.61], [0.77, 0.55, 0.72])
            }
            Self::VenomPuffShroom => {
                (0.15, 0., 0., 0.08, 4, 1, [0.54, 0.32, 0.65], [0.48, 0.94, 0.48], [0.22, 0.84, 0.10])
            }
            Self::SpoiledFood => (0.15, 0., 0., 0.06, 1, 1, [0.44, 0.40, 0.31], [0.67, 0.29, 0.67], [0.12, 0.91, 0.07]),
        };
        FoodRecipe {
            nutrition,
            warmth,
            recovery,
            discomfort,
            fresh_ticks: days * crate::ISLAND_DAY_TICKS / 2,
            bites,
            color,
            shape,
            chemical,
        }
    }
    pub fn physical(self, mut physical: GroundedPhysicalProperties) -> GroundedPhysicalProperties {
        let variation = (physical.color[0] - 0.5) * 0.08;
        let FoodRecipe { color, shape, chemical, .. } = self.recipe();
        physical.color = color.map(|v: f32| (v + variation).clamp(0.0, 1.0));
        physical.shape = shape;
        physical.material = [0.35, 0.15, 0.65];
        physical.chemical = chemical;
        physical
    }
}

enum PlaythingOffer<'a> {
    Reuse(&'a WorldObject),
    Spawn(&'static str),
}

impl HeadlessWorld {
    /// A planted harvest and a direct offering use the same existing physical food recipes.
    pub fn spawn_player_food(
        &mut self,
        position: Vec3f,
        variety: FoodVariety,
    ) -> Result<WorldEntityId, ScaffoldContractError> {
        let id = self.spawn_food_variety(position, variety)?;
        self.record_last_player_gift(id);
        Ok(id)
    }

    /// Natural island food sources share the physical recipe without claiming player gift provenance.
    pub(crate) fn spawn_food_variety(
        &mut self,
        position: Vec3f,
        variety: FoodVariety,
    ) -> Result<WorldEntityId, ScaffoldContractError> {
        let variety = if self.island_climate().is_some() { variety.island_recipe() } else { variety };
        let label = (0..=self.object_count())
            .map(|suffix| format!("player-food-t{}-{suffix}", self.tick().raw()))
            .find(|label| self.entity_id(label).is_none())
            .ok_or(ScaffoldContractError::InvalidId)?;
        let id = self.editor_spawn_object(WorldEditorSpawnSpec {
            label,
            kind: WorldObjectKind::Food,
            organism_id: None,
            position,
            nutrition: variety.nutrition(),
            radius: if variety == FoodVariety::HoneyMelon { 0.67 } else { 0.5 },
            hazard_pain: variety.recipe().discomfort,
            token_id: None,
        })?;
        self.set_food_variety(id, variety)?;
        Ok(id)
    }

    /// Saved objects keep the resulting values; loading never reruns recipes.
    pub fn set_food_variety(&mut self, id: WorldEntityId, variety: FoodVariety) -> Result<(), ScaffoldContractError> {
        let object = self.entity(id).ok_or(ScaffoldContractError::InvalidId)?;
        if object.kind != WorldObjectKind::Food || object.consumed || object.carried_by.is_some() {
            return Err(ScaffoldContractError::InvalidActionDecision);
        }
        let physical = variety.physical(object.grounded_physical);
        self.set_grounded_physical_properties(id, physical)?;
        self.set_food_recipe_nutrition(id, variety.nutrition())?;
        self.editor_set_food_repair(id, variety.recipe().recovery)?;
        self.record_island_food(id, variety);
        Ok(())
    }
    pub fn spawn_toy(
        &mut self,
        label: &str,
        position: Vec3f,
        movable: bool,
    ) -> Result<WorldEntityId, ScaffoldContractError> {
        self.editor_spawn_object(WorldEditorSpawnSpec {
            label: label.into(),
            kind: if movable { WorldObjectKind::Ball } else { WorldObjectKind::ActivityToy },
            organism_id: None,
            position,
            nutrition: 0.0,
            hazard_pain: 0.0,
            radius: if movable { BALL_RADIUS } else { TABLE_RADIUS },
            token_id: None,
        })
    }

    fn play_recipient(&self, id: OrganismId) -> Option<&WorldObject> {
        self.organism_registry()
            .get(id)
            .filter(|record| record.lifecycle().is_alive())
            .and_then(|record| self.entity(record.world_entity_id()))
    }

    fn plaything_offer(&self, actor: Option<&WorldObject>) -> Option<PlaythingOffer<'_>> {
        let free = self.ecology().config.max_world_objects.saturating_sub(self.object_count());
        let table = usize::from(self.entity_id("player-activity-toy").is_none());
        if free < table {
            return None;
        }

        // Only loose world objects can be reused. Equal distances keep slot order.
        let live = PLAYER_PLAYTHING_LABELS.map(|label| self.entity_id(label));
        let recipient = actor.and_then(|o| o.organism_id);
        let distance = |toy: &WorldObject| actor.map_or(0.0, |o| vec3_distance(o.position, toy.position));
        let reusable = live
            .into_iter()
            .flatten()
            .filter_map(|id| self.entity(id))
            .filter(|toy| plaything_is_reusable(self, toy, recipient))
            .min_by(|a, b| distance(a).total_cmp(&distance(b)));
        if let Some(toy) = reusable {
            return Some(PlaythingOffer::Reuse(toy));
        }
        if free == table {
            return None;
        }

        // Packing frees world capacity but reserves the label for unpacking.
        // Count identities separately because a slot can occur more than once.
        let mut occupied = live.map(|id| id.is_some());
        let mut count = live.iter().flatten().count();
        if let Some(dressing) = self.island_dressing_state() {
            for item in dressing.satchel.values() {
                if let Some(slot) = PLAYER_PLAYTHING_LABELS.iter().position(|&label| label == item.object.label) {
                    occupied[slot] = true;
                    count += 1;
                }
            }
        }
        if count >= PLAYER_PLAYTHING_LABELS.len() {
            return None;
        }
        let slot = occupied.iter().position(|&taken| !taken)?;
        Some(PlaythingOffer::Spawn(PLAYER_PLAYTHING_LABELS[slot]))
    }

    /// Check pool and world capacity. The offer still needs a safe physical landing.
    pub fn can_offer_player_play(&self, recipient: Option<OrganismId>) -> bool {
        let actor = match recipient {
            Some(id) => {
                let Some(actor) = self.play_recipient(id) else { return false };
                Some(actor)
            }
            None => None,
        };
        self.plaything_offer(actor).is_some()
    }

    /// Offer a bounded, persistent/reusable physical plaything to `organism`
    /// without stealing any toy carried, held, or actively near another living
    /// creature. This supplies physical inspection/contact only; it never sets
    /// intent, chemical reward, or social relationship.
    pub fn offer_player_play(&mut self, organism: OrganismId) -> Result<WorldEntityId, ScaffoldContractError> {
        let actor = self.play_recipient(organism).ok_or(ScaffoldContractError::InvalidId)?;
        let offer = self.plaything_offer(Some(actor)).ok_or(ScaffoldContractError::InvalidActionDecision)?;
        let moving = match offer {
            PlaythingOffer::Reuse(toy) => Some(toy.id),
            PlaythingOffer::Spawn(_) => None,
        };
        let position = self
            .plaything_site(
                actor.position,
                [1.5 * actor.body_yaw.cos(), 1.5 * actor.body_yaw.sin()],
                BALL_RADIUS,
                moving,
            )
            .ok_or(ScaffoldContractError::InvalidActionDecision)?;
        let mut staged = self.clone();
        let toy = match offer {
            PlaythingOffer::Reuse(toy) if toy.kind == WorldObjectKind::Token => {
                // Explicitly replace the old development prop on a new player
                // offer; ordinary save/load leaves identities untouched.
                staged.editor_remove_object(toy.id)?;
                staged.spawn_toy(&toy.label, position, true)?
            }
            PlaythingOffer::Reuse(toy) => {
                staged.editor_move_object(toy.id, position)?;
                toy.id
            }
            PlaythingOffer::Spawn(label) => staged.spawn_toy(label, position, true)?,
        };
        // The activity toy has a persistent fixed location after placement.
        if staged.entity_id("player-activity-toy").is_none() {
            let station_position = staged
                .plaything_site(position, [1.5, 1.5], TABLE_RADIUS, None)
                .ok_or(ScaffoldContractError::InvalidActionDecision)?;
            staged.spawn_toy("player-activity-toy", station_position, false)?;
        }
        staged.record_last_player_gift(toy);
        *self = staged;
        Ok(toy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn island() -> HeadlessWorld {
        let config = crate::CanonicalNewGameConfig::phase3(93027, 1).unwrap();
        let foundation = alife_core::FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut world = crate::create_canonical_new_game(&config, &foundation).unwrap().world;
        world.enable_island_v2_for_new_game().unwrap();
        world
    }

    fn pack(world: &mut HeadlessWorld, id: WorldEntityId) {
        world.begin_player_hold(id).unwrap();
        world.store_held_item(id).unwrap();
        assert!(world.entity(id).is_none());
        assert_eq!(world.last_player_gift(), Some(id));
    }

    #[test]
    fn packed_rattle_keeps_its_slot_across_another_offer_and_unpack() {
        let mut world = island();
        let recipient = OrganismId(1);
        let first = world.offer_player_play(recipient).unwrap();
        let key = world.entity(first).unwrap().tracking_key;
        let station = world.entity_id("player-activity-toy").unwrap();
        let at = world.entity(station).unwrap().position;
        pack(&mut world, first);

        assert!(world.can_offer_player_play(Some(recipient)));
        let second = world.offer_player_play(recipient).unwrap();
        assert_ne!(first, second);
        assert_eq!(world.entity_id(PLAYER_PLAYTHING_LABELS[1]), Some(second));
        assert!(world.entity(first).is_none());
        world.take_stored_item(first, None).unwrap();
        assert_eq!(world.player_held_object(), Some(first));
        assert_eq!(world.entity_id(PLAYER_PLAYTHING_LABELS[0]), Some(first));
        assert_eq!(world.entity(first).unwrap().tracking_key, key);
        assert_eq!(world.last_player_gift(), Some(second));
        assert_eq!(world.offer_player_play(recipient).unwrap(), second);
        assert_eq!(world.release_player_hold().unwrap(), Some(first));
        assert_eq!(world.entity_id("player-activity-toy"), Some(station));
        assert_eq!(world.entity(station).unwrap().position, at);
    }

    #[test]
    fn packed_rattles_fill_the_pool_until_one_is_released() {
        let mut world = island();
        let recipient = OrganismId(1);
        let ids = PLAYER_PLAYTHING_LABELS.map(|label| {
            assert!(world.can_offer_player_play(Some(recipient)));
            let id = world.offer_player_play(recipient).unwrap();
            assert_eq!(world.entity_id(label), Some(id));
            pack(&mut world, id);
            id
        });
        let before = world.canonical_signature_digest().unwrap();
        assert!(!world.can_offer_player_play(Some(recipient)));
        assert!(!world.can_offer_player_play(None));
        assert!(world.offer_player_play(recipient).is_err());
        assert_eq!(world.canonical_signature_digest().unwrap(), before);
        assert_eq!(world.last_player_gift(), ids.last().copied());

        let first = ids[0];
        world.take_stored_item(first, None).unwrap();
        assert!(!world.can_offer_player_play(Some(recipient)));
        assert!(world.offer_player_play(recipient).is_err());
        assert_eq!(world.release_player_hold().unwrap(), Some(first));
        assert!(world.can_offer_player_play(Some(recipient)));
        assert_eq!(world.offer_player_play(recipient).unwrap(), first);
        assert_eq!(world.last_player_gift(), Some(first));
    }

    #[test]
    fn old_duplicate_rattle_slots_count_both_identities_and_allow_retrieval() {
        let mut world = island();
        let recipient = OrganismId(1);
        let first = world.offer_player_play(recipient).unwrap();
        let at = world.entity(first).unwrap().position;
        pack(&mut world, first);
        // Reproduce the old second offer into the packed rattle's slot.
        let duplicate = world.spawn_toy(PLAYER_PLAYTHING_LABELS[0], at, true).unwrap();
        assert_eq!(world.offer_player_play(recipient).unwrap(), duplicate);
        pack(&mut world, duplicate);
        for label in &PLAYER_PLAYTHING_LABELS[1..3] {
            let id = world.offer_player_play(recipient).unwrap();
            assert_eq!(world.entity_id(label), Some(id));
            pack(&mut world, id);
        }
        assert!(!world.can_offer_player_play(Some(recipient)));
        assert!(world.offer_player_play(recipient).is_err());
        let gift = world.last_player_gift();
        for id in [first, duplicate] {
            world.take_stored_item(id, None).unwrap();
            assert_eq!(world.release_player_hold().unwrap(), Some(id));
        }
        assert_eq!(world.entity_id(PLAYER_PLAYTHING_LABELS[0]), Some(first));
        assert!(world.entity(duplicate).is_some());
        assert_eq!(world.last_player_gift(), gift);
    }
}
