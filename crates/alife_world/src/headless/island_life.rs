//! Physical food stock and world-facing comfort on the sanctuary island.
use super::*;
use crate::sanctuary;
use crate::{DayPhase, FoodVariety, IslandWater, IslandWeather, ISLAND_DAY_TICKS};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FoodStage {
    Fresh,
    Aging,
    Spoiled,
    Composted,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn via_json(world: &HeadlessWorld) -> HeadlessWorld {
        let state = world.save_state();
        let restored = serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
        assert_eq!(state, restored);
        let restored = HeadlessWorld::from_save_state(&restored).unwrap();
        assert_eq!(
            world.canonical_signature_digest().unwrap(),
            restored.canonical_signature_digest().unwrap()
        );
        restored
    }

    #[test]
    fn fourteen_foods_and_every_spoilage_stage_restore_and_regrow() {
        // Island Life is hashed as JSON by the exact-world signature.
        let pre_dressing = r#"{"foods":{},"bodies":{}}"#;
        let legacy: IslandLife = serde_json::from_str(pre_dressing).unwrap();
        assert_eq!(serde_json::to_string(&legacy).unwrap(), pre_dressing);
        let mut world = HeadlessWorld::new(715);
        world.enable_island_v2_for_new_game().unwrap();
        let native = world
            .island_life
            .as_ref()
            .unwrap()
            .foods
            .values()
            .filter(|record| record.source.is_some())
            .count();
        assert_eq!(native, FoodVariety::ISLAND.len());
        for variety in FoodVariety::ISLAND {
            assert!(world
                .island_life
                .as_ref()
                .unwrap()
                .foods
                .values()
                .any(|record| record.variety == variety));
        }
        let id = WorldEntityId(
            *world
                .island_life
                .as_ref()
                .unwrap()
                .foods
                .iter()
                .find(|(_, food)| food.variety == FoodVariety::LanternPear)
                .unwrap()
                .0,
        );
        let fresh_ticks = FoodVariety::LanternPear.recipe().fresh_ticks;
        for (tick, stage) in [
            (0, FoodStage::Fresh),
            (fresh_ticks * 3 / 4, FoodStage::Aging),
            (fresh_ticks, FoodStage::Spoiled),
            (fresh_ticks + ISLAND_DAY_TICKS / 2, FoodStage::Composted),
        ] {
            world.tick = Tick::new(tick);
            world.advance_island_climate();
            world.advance_island_food().unwrap();
            assert_eq!(world.island_food(id).unwrap().stage, stage);
            world = via_json(&world);
        }
        world.tick = Tick::new(fresh_ticks + ISLAND_DAY_TICKS);
        world.advance_island_climate();
        world.advance_island_food().unwrap();
        assert!(world.entity(id).is_none());
        assert!(world
            .island_life
            .as_ref()
            .unwrap()
            .foods
            .values()
            .any(|food| food.source == Some(0) && food.stage == FoodStage::Fresh));
        via_json(&world);
    }

    fn nursery() -> HeadlessWorld {
        let foundation = alife_core::FoundationWeightAsset::builtin_nano512_v1(
            alife_core::SensorProfile::GroundedObjectSlotsV1,
        )
        .unwrap();
        let config = crate::CanonicalNewGameConfig::phase3(2026120804, 1).unwrap();
        let mut world = crate::create_canonical_new_game(&config, &foundation)
            .unwrap()
            .world;
        world.enable_island_v2_for_new_game().unwrap();
        world
    }

    #[test]
    fn shelter_rain_freshwater_and_salt_keep_distinct_saved_body_readings() {
        let world = nursery();
        let founder = OrganismId(1);
        let events = BodyEventDelta::zero();
        let at = |world: &HeadlessWorld, [x, z]: [f32; 2]| {
            Vec3f::new(
                x,
                world
                    .terrain
                    .as_ref()
                    .unwrap()
                    .surface()
                    .height(x, z)
                    .unwrap(),
                z,
            )
        };
        let mut world = via_json(&world);
        let pavilion = at(&world, sanctuary::PAVILION_XZ);
        world.island_body_interval(founder, pavilion, events);
        let covered = world.island_vitals(founder).unwrap();
        assert_eq!(covered.shelter, Some(IslandShelter::Pavilion));
        let clearing = at(&world, [101., 188.]);
        world.island_body_interval(founder, clearing, events);
        let exposed = world.island_vitals(founder).unwrap();
        assert!(exposed.wetness > covered.wetness);
        let den = at(&world, sanctuary::MOTHER_TREE_XZ);
        world.island_body_interval(founder, den, events);
        assert_eq!(
            world.island_vitals(founder).unwrap().shelter,
            Some(IslandShelter::TreeDen)
        );
        let chosen = [
            ([0., -40.], IslandWater::Fresh),
            ([0., 449.], IslandWater::Salt),
        ];
        for (xz, kind) in chosen {
            let position = at(&world, xz);
            world.island_body_interval(founder, position, events);
            let before = world.island_vitals(founder).unwrap().hydration;
            world.island_body_interval(founder, position, events);
            let after = world.island_vitals(founder).unwrap();
            assert_eq!(after.drinking, Some(kind));
            assert_eq!(after.salt_recoil, kind == IslandWater::Salt);
            assert_eq!(after.hydration > before, kind == IslandWater::Fresh);
        }
        let again = via_json(&world);
        assert_eq!(again.island_vitals(founder), world.island_vitals(founder));
        let mut legacy = again.save_state();
        legacy.island_life = None;
        let legacy = HeadlessWorld::from_save_state(&legacy).unwrap();
        assert_eq!(
            legacy.presentation_snapshot().organisms[0].island_vitals,
            None
        );
    }

    #[test]
    fn melon_keeps_grip_between_three_real_bites_and_preserves_the_remaining_portion() {
        let mut world = nursery();
        let founder = OrganismId(1);
        let position = world.agent_for(founder).unwrap().position;
        let fruit = world
            .spawn_player_food(position, FoodVariety::HoneyMelon)
            .unwrap();
        let eat = HeadlessWorldCommand::eat(founder, fruit).unwrap();
        assert!(world.apply_command(&eat).unwrap().execution.succeeded);
        assert_eq!(world.island_food(fruit).unwrap().bites_left, 3);
        for left in [2, 1, 0] {
            let result = world.apply_command(&eat).unwrap();
            assert!(result.execution.succeeded);
            assert_eq!(world.island_food(fruit).unwrap().bites_left, left);
            let object = world.entity(fruit).unwrap();
            assert_eq!(object.carried_by, (left > 0).then_some(founder));
            assert_eq!(object.consumed, left == 0);
            world = via_json(&world);
        }
    }

    #[test]
    fn river_crossing_uses_the_deck_and_preserves_the_water_below() {
        let terrain = crate::island_v2_terrain();
        assert_eq!(terrain.binding().digest, crate::island::ISLAND_V2_DIGEST);
        let surface = terrain.surface();
        let [x, z] = sanctuary::BRIDGE_XZ;
        assert!(surface.height(x, z).unwrap() > surface.bed_height(x, z).unwrap() + 0.4);
        let left = Vec3f::new(x - 10.9, surface.height(x - 10.9, z).unwrap(), z);
        let right = Vec3f::new(x + 10.9, surface.height(x + 10.9, z).unwrap(), z);
        assert_eq!(terrain.resolve_move(left, right), Some(right));
        assert_eq!(
            crate::island_climate::water_at(&terrain, x, z),
            Some(IslandWater::Fresh)
        );
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IslandFood {
    pub variety: FoodVariety,
    pub stage: FoodStage,
    pub bites_left: u8,
    born: Tick,
    changed: Tick,
    source: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    placement_source: Option<u16>,
}

impl IslandFood {
    pub fn visible_variety(self) -> FoodVariety {
        if self.stage == FoodStage::Spoiled {
            FoodVariety::SpoiledFood
        } else {
            self.variety
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum IslandShelter {
    Pavilion,
    TreeDen,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IslandVitals {
    pub hydration: f32,
    pub warmth: f32,
    pub mood: f32,
    pub wetness: f32,
    pub shelter: Option<IslandShelter>,
    pub drinking: Option<IslandWater>,
    pub salt_recoil: bool,
    pub salt_tasted_at: Option<Tick>,
    bramble_touch: bool,
    last_position: Vec3f,
    warmth_bonus: f32,
    recovery_until: Tick,
    play: f32,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct IslandLife {
    pub foods: BTreeMap<u64, IslandFood>,
    pub bodies: BTreeMap<u64, IslandVitals>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dressing: Option<super::island_dressing::IslandDressingState>,
}

const SOURCES: [[f32; 2]; 14] = [
    [84., 166.],
    [78., 182.],
    [165., -46.],
    [200., -27.],
    [-100., 69.],
    [-169., 161.],
    [267., 82.],
    [-117., 56.],
    [-184., 173.],
    [-176., -103.],
    [-189., 149.],
    [-146., 99.],
    [24., -266.],
    [-137., 92.],
];

fn within_rectangle(position: Vec3f, [x, z]: [f32; 2], half: [f32; 2]) -> bool {
    (position.x - x).abs() < half[0] && (position.z - z).abs() < half[1]
}

pub fn island_shelter_at(position: Vec3f) -> Option<IslandShelter> {
    if within_rectangle(position, sanctuary::PAVILION_XZ, [3.8, 3.1]) {
        Some(IslandShelter::Pavilion)
    } else if within_rectangle(position, sanctuary::MOTHER_TREE_XZ, [2.5, 2.6]) {
        Some(IslandShelter::TreeDen)
    } else {
        None
    }
}

impl HeadlessWorld {
    pub fn island_food(&self, id: WorldEntityId) -> Option<IslandFood> {
        self.island_life.as_ref()?.foods.get(&id.raw()).copied()
    }

    pub fn island_vitals(&self, organism: OrganismId) -> Option<IslandVitals> {
        self.island_life
            .as_ref()?
            .bodies
            .get(&organism.raw())
            .copied()
    }

    pub(super) fn validate_island_life(&self) -> Result<(), ScaffoldContractError> {
        let Some(life) = &self.island_life else {
            return Ok(());
        };
        let valid_food = life.foods.iter().all(|(&id, food)| {
            food.born.raw() <= food.changed.raw()
                && food.changed.raw() <= self.tick.raw()
                && food.bites_left <= food.visible_variety().recipe().bites
                && food.source.is_none_or(|source| {
                    FoodVariety::ISLAND.get(source as usize) == Some(&food.variety)
                })
                && food.placement_source.is_none_or(|source| {
                    crate::island_dressing::island_dressing()
                        .get(usize::from(source))
                        .is_some_and(|row| {
                            row.food().or_else(|| row.growing_food()) == Some(food.variety)
                        })
                })
                && self.objects.get(&id).is_some_and(|object| {
                    object.kind == WorldObjectKind::Food
                        && (food.stage != FoodStage::Composted || object.consumed)
                        && (food.bites_left > 0 || object.consumed)
                })
        });
        let valid_bodies = life.bodies.iter().all(|(&id, body)| {
            self.organism_registry.get(OrganismId(id)).is_some()
                && [
                    body.hydration,
                    body.warmth,
                    body.mood,
                    body.wetness,
                    body.play,
                ]
                .iter()
                .all(|v| (0. ..=1.).contains(v))
                && (-0.18..=0.24).contains(&body.warmth_bonus)
                && body.last_position.validate().is_ok()
                && body.recovery_until.raw() <= self.tick.raw().saturating_add(400)
                && body
                    .salt_tasted_at
                    .is_none_or(|tick| tick.raw() <= self.tick.raw())
        });
        if self.island_climate.is_some()
            && valid_food
            && valid_bodies
            && self.validate_island_dressing()
        {
            Ok(())
        } else {
            Err(ScaffoldContractError::InvalidId)
        }
    }

    pub(super) fn start_island_life(&mut self) -> Result<(), ScaffoldContractError> {
        let terrain = self
            .terrain
            .clone()
            .ok_or(ScaffoldContractError::InvalidId)?;
        self.island_life = Some(IslandLife::default());
        let starting_food: Vec<_> = self
            .objects
            .values()
            .filter(|object| {
                object.kind == WorldObjectKind::Food
                    && !object.consumed
                    && object.carried_by.is_none()
            })
            .map(|object| object.id)
            .collect();
        for id in starting_food {
            self.set_food_variety(id, FoodVariety::LanternPear)?;
        }
        self.start_island_dressing()?;
        // The den shell leaves a clear opening toward its south-facing entrance.
        let [x, z] = sanctuary::MOTHER_TREE_XZ;
        for (index, [dx, dz]) in [[-2.4, -0.45], [2.4, -0.45], [-1.2, -2.45], [1.2, -2.45]]
            .into_iter()
            .enumerate()
        {
            let [x, z] = [x + dx, z + dz];
            self.editor_spawn_object(WorldEditorSpawnSpec {
                label: format!("island-landmark-den-{index}"),
                kind: WorldObjectKind::Obstacle,
                organism_id: None,
                position: Vec3f::new(x, terrain.surface().height(x, z).unwrap_or(0.), z),
                nutrition: 0.,
                hazard_pain: 0.,
                radius: 1.0,
                token_id: None,
            })?;
        }
        for (index, _) in SOURCES.iter().enumerate() {
            self.grow_food_at_source(index as u8)?;
        }
        let bodies = self
            .organism_registry
            .iter()
            .filter(|record| record.lifecycle().is_alive())
            .filter_map(|record| {
                Some((
                    record.organism_id().raw(),
                    self.entity(record.world_entity_id())?.position,
                ))
            })
            .collect::<Vec<_>>();
        for (id, position) in bodies {
            let vitals = self.initial_island_vitals(position);
            self.island_life.as_mut().unwrap().bodies.insert(id, vitals);
        }
        Ok(())
    }

    pub(crate) fn record_island_food(&mut self, id: WorldEntityId, variety: FoodVariety) {
        if let Some(life) = &mut self.island_life {
            let stage = if variety == FoodVariety::SpoiledFood {
                FoodStage::Spoiled
            } else {
                FoodStage::Fresh
            };
            life.foods.insert(
                id.raw(),
                IslandFood {
                    variety,
                    stage,
                    bites_left: variety.recipe().bites,
                    born: self.tick,
                    changed: self.tick,
                    source: None,
                    placement_source: None,
                },
            );
            if let Some(food) = self.objects.get_mut(&id.raw()) {
                food.hazard_pain = variety.recipe().discomfort;
            }
        }
    }

    fn grow_food_at_source(&mut self, source: u8) -> Result<WorldEntityId, ScaffoldContractError> {
        let [x, z] = SOURCES[source as usize];
        let terrain = self
            .terrain
            .as_ref()
            .ok_or(ScaffoldContractError::InvalidId)?;
        let position = [
            [0., 0.],
            [1.7, 0.6],
            [-1.4, 1.1],
            [0., 2.8],
            [-2.1, -1.8],
            [3.5, 0.],
        ]
        .into_iter()
        .find_map(|[dx, dz]| {
            let [x, z] = [x + dx, z + dz];
            let position = Vec3f::new(x, terrain.surface().height(x, z)?, z);
            (terrain.walkable(x, z)
                && self.objects.values().all(|object| {
                    object.kind != WorldObjectKind::Obstacle
                        || !sanctuary::within(
                            position,
                            [object.position.x, object.position.z],
                            object.radius + 0.4,
                        )
                }))
            .then_some(position)
        })
        .unwrap_or(Vec3f::new(
            x,
            terrain.surface().height(x, z).unwrap_or(0.),
            z,
        ));
        let id = self.spawn_player_food(position, FoodVariety::ISLAND[source as usize])?;
        self.island_life
            .as_mut()
            .unwrap()
            .foods
            .get_mut(&id.raw())
            .unwrap()
            .source = Some(source);
        Ok(id)
    }

    pub(super) fn grow_dressed_food(&mut self, index: u16) -> Result<(), ScaffoldContractError> {
        let row = &crate::island_dressing::island_dressing()[usize::from(index)];
        let food = row
            .food()
            .or_else(|| row.growing_food())
            .ok_or(ScaffoldContractError::InvalidId)?;
        let mut position = row.at();
        if row.growing_food().is_some() {
            position.x += 0.6 * row.yaw.cos();
            position.z += 0.6 * row.yaw.sin();
        }
        let id = self.editor_spawn_object(WorldEditorSpawnSpec {
            label: format!("{}-food", row.id),
            kind: WorldObjectKind::Food,
            organism_id: None,
            position,
            radius: 0.20,
            nutrition: food.nutrition(),
            hazard_pain: 0.,
            token_id: None,
        })?;
        self.set_food_variety(id, food)?;
        self.island_life
            .as_mut()
            .unwrap()
            .foods
            .get_mut(&id.raw())
            .unwrap()
            .placement_source = Some(index);
        Ok(())
    }

    pub(super) fn advance_island_food(&mut self) -> Result<(), ScaffoldContractError> {
        let Some(life) = &self.island_life else {
            return Ok(());
        };
        let current = self.tick;
        let transitions: Vec<_> = life
            .foods
            .iter()
            .filter_map(|(&raw, food)| {
                let id = WorldEntityId(raw);
                let object = self.objects.get(&raw)?;
                let age = current.raw().saturating_sub(food.born.raw());
                let since = current.raw().saturating_sub(food.changed.raw());
                let freshness = food.variety.recipe().fresh_ticks;
                let regrowth = match food.variety {
                    FoodVariety::GoldenChantrelle
                        if self.island_climate?.weather == IslandWeather::Rain =>
                    {
                        1200
                    }
                    FoodVariety::AlpineStarBerry => ISLAND_DAY_TICKS * 3,
                    _ => ISLAND_DAY_TICKS / 2,
                };
                let next = if food.stage == FoodStage::Composted {
                    (since >= regrowth).then_some(None)?
                } else if object.consumed
                    || (food.stage == FoodStage::Spoiled
                        && since >= ISLAND_DAY_TICKS / 2
                        && object.carried_by.is_none()
                        && self.player_held_object() != Some(id))
                {
                    Some(FoodStage::Composted)
                } else if food.stage == FoodStage::Aging && age >= freshness {
                    Some(FoodStage::Spoiled)
                } else if food.stage == FoodStage::Fresh && age >= freshness * 3 / 4 {
                    Some(FoodStage::Aging)
                } else {
                    return None;
                };
                Some((id, next, *food))
            })
            .collect();
        for (id, next, food) in transitions {
            if let Some(stage) = next {
                let entry = self
                    .island_life
                    .as_mut()
                    .unwrap()
                    .foods
                    .get_mut(&id.raw())
                    .unwrap();
                entry.stage = stage;
                entry.changed = current;
                let object = self.objects.get_mut(&id.raw()).unwrap();
                match stage {
                    FoodStage::Aging => {
                        object.grounded_physical.color =
                            object.grounded_physical.color.map(|value| value * 0.82);
                    }
                    FoodStage::Spoiled => {
                        let spoiled = FoodVariety::SpoiledFood;
                        object.grounded_physical = spoiled.physical(object.grounded_physical);
                        object.nutrition = spoiled.nutrition();
                        object.hazard_pain = spoiled.recipe().discomfort;
                        entry.bites_left = 1;
                    }
                    FoodStage::Composted => {
                        object.consumed = true;
                        self.ecology.record_consumed(id, current);
                    }
                    FoodStage::Fresh => unreachable!(),
                }
            } else {
                self.island_life.as_mut().unwrap().foods.remove(&id.raw());
                if let Some(resource) = self.ecology.resource_by_object_mut(id) {
                    resource.consumed_at_tick = None;
                    resource.low_salience_marker = false;
                    resource.last_regrown_tick = Some(current);
                    self.objects.get_mut(&id.raw()).unwrap().consumed = false;
                    self.set_food_variety(id, food.variety)?;
                } else {
                    self.editor_remove_object(id)?;
                }
                if let Some(source) = food.source {
                    self.grow_food_at_source(source)?;
                }
                if let Some(placement) = food.placement_source {
                    self.grow_dressed_food(placement)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn island_bite(
        &mut self,
        organism: OrganismId,
        target: WorldEntityId,
    ) -> Option<(f32, bool)> {
        let life = self.island_life.as_mut()?;
        let food = life.foods.get_mut(&target.raw())?;
        let recipe = food.visible_variety().recipe();
        let fraction = 1.0 / f32::from(recipe.bites);
        food.bites_left = food.bites_left.saturating_sub(1);
        if let Some(body) = life.bodies.get_mut(&organism.raw()) {
            body.hydration = (body.hydration + recipe.hydration * fraction).min(1.);
            body.warmth_bonus = (body.warmth_bonus + recipe.warmth * fraction).clamp(-0.18, 0.24);
            if recipe.recovery > 0. {
                body.recovery_until = Tick::new(self.tick.raw().saturating_add(400));
            }
        }
        Some((fraction, food.bites_left == 0))
    }

    fn initial_island_vitals(&self, position: Vec3f) -> IslandVitals {
        IslandVitals {
            hydration: 0.86,
            warmth: 0.88,
            mood: 0.72,
            wetness: 0.,
            shelter: island_shelter_at(position),
            drinking: None,
            salt_recoil: false,
            salt_tasted_at: None,
            bramble_touch: false,
            last_position: position,
            warmth_bonus: 0.,
            recovery_until: Tick::new(0),
            play: 0.,
        }
    }

    pub(super) fn island_body_interval(
        &mut self,
        organism: OrganismId,
        position: Vec3f,
        mut event: BodyEventDelta,
    ) -> BodyEventDelta {
        let (Some(climate), Some(life), Some(terrain)) = (
            self.island_climate,
            self.island_life.as_ref(),
            &self.terrain,
        ) else {
            return event;
        };
        let mut body = life
            .bodies
            .get(&organism.raw())
            .copied()
            .unwrap_or_else(|| self.initial_island_vitals(position));
        let speed = (body.last_position.x - position.x).hypot(body.last_position.z - position.z);
        body.last_position = position;
        use crate::island_dressing::IslandCareKind;
        event.damage = (event.damage + self.wildlife_contact(organism)).min(1.);
        let cozy_nest = self
            .island_care_at(position, IslandCareKind::Nest, 0.95)
            .is_some();
        let lantern = self
            .island_care_at(position, IslandCareKind::Lantern, 6.)
            .is_some()
            && matches!(climate.phase(), DayPhase::Dusk | DayPhase::Night);
        let bowl = (body.hydration < 0.98 && speed < 0.075)
            .then(|| self.island_care_at(position, IslandCareKind::DewBowl, 1.1))
            .flatten();
        let x = position.x;
        let z = position.z;
        body.shelter = island_shelter_at(position);
        let outside = body.shelter.is_none();
        let rainy = climate.weather == IslandWeather::Rain;
        let zone = self.island_microclimate_at(x, z);
        let phase = match climate.phase() {
            DayPhase::Dawn => -0.04,
            DayPhase::Day => 0.1,
            DayPhase::Dusk => -0.015,
            DayPhase::Night => -0.145,
        };
        let wind =
            if outside && matches!(climate.weather, IslandWeather::Breeze | IslandWeather::Rain) {
                zone.map_or(0.42, |zone| zone.wind_exposure) * 0.12
            } else {
                0.
            };
        let roof_height = terrain.surface().height(x, z).unwrap_or(position.y);
        let grounded = (position.y - roof_height).abs() < 0.52;
        let under_bridge =
            (roof_height - terrain.surface().bed_height(x, z).unwrap_or(roof_height)) > 0.30;
        let water = (grounded && !under_bridge && outside)
            .then(|| self.island_water_at(x, z))
            .flatten();
        let hot_spring = water == Some(IslandWater::Fresh)
            && (96. ..=193.).contains(&x)
            && (-249. ..=-163.).contains(&z);
        let near_hearth = sanctuary::within(
            position,
            [sanctuary::PAVILION_XZ[0], sanctuary::PAVILION_XZ[1] - 2.01],
            5.5,
        );
        let near_ember = self.objects.values().any(|object| {
            object
                .label
                .starts_with("island-landmark-volcanic_emberstone-")
                && distance(position, object.position) < 4.
        }) || sanctuary::within(position, sanctuary::EMBERSTONE_XZ, 4.0);
        let shade = outside
            && self.objects.values().any(|object| {
                object.kind == WorldObjectKind::Obstacle
                    && object.radius <= 0.44
                    && sanctuary::within(position, [object.position.x, object.position.z], 3.1)
            });
        let brambles = grounded
            && self.objects.values().any(|object| {
                object.label.starts_with("island-landmark-bramble_thicket-")
                    && sanctuary::within(
                        position,
                        [object.position.x, object.position.z],
                        object.radius + 0.6,
                    )
            });
        if brambles && !body.bramble_touch {
            event.damage = (event.damage + 0.028).min(1.);
        }
        body.bramble_touch = brambles;
        body.wetness = (body.wetness
            + if water.is_some() || (rainy && outside) {
                0.003
            } else if near_hearth {
                -0.005
            } else {
                -0.0012
            })
        .clamp(0., 1.);
        let air = 0.78 + phase + zone.map_or(0., |zone| zone.warmth_offset_c * 0.025)
            - position.y.max(0.) * 0.00135
            - wind
            - body.wetness * 0.14
            - if shade { 0.045 } else { 0. }
            + if near_hearth { 0.22 } else { 0. }
            + if hot_spring {
                0.28
            } else if water.is_some() {
                -0.08
            } else {
                0.
            }
            + if near_ember { 0.23 } else { 0. }
            + if cozy_nest { 0.09 } else { 0. }
            + if lantern { 0.13 } else { 0. }
            + body.warmth_bonus;
        body.warmth +=
            ((air.clamp(0., 1.18) - 0.98).max(0.) * -1.35 + air.min(0.98) - body.warmth) * 0.018;
        body.warmth = body.warmth.clamp(0., 1.);
        body.warmth_bonus *= 0.996;
        body.drinking = (body.hydration < 0.98 && speed < 0.075)
            .then_some(water)
            .flatten();
        if body.drinking.is_none() && bowl.is_some_and(|id| self.take_bowl_water(id)) {
            body.drinking = Some(IslandWater::Fresh);
        }
        if body.drinking == Some(IslandWater::Salt)
            && body
                .salt_tasted_at
                .is_none_or(|last| self.tick.raw().saturating_sub(last.raw()) >= 90)
        {
            body.salt_tasted_at = Some(self.tick);
        }
        body.salt_recoil = body
            .salt_tasted_at
            .is_some_and(|last| self.tick.raw().saturating_sub(last.raw()) < 12);
        body.hydration =
            (body.hydration - 0.00011 - speed.min(0.4) * 0.0006 - (air - 0.80).max(0.) * 0.00016
                + if body.drinking == Some(IslandWater::Fresh) {
                    0.007
                } else {
                    0.
                })
            .clamp(0., 1.);
        body.play = (body.play * 0.996 + event.play_stimulation * 0.12).clamp(0., 1.);
        let mood = 0.38
            + 0.20 * body.hydration
            + 0.21 * body.warmth
            + 0.22 * body.play
            + 0.16 * event.social_contact
            + 0.14 * event.player_reward
            - 0.28 * event.damage
            - 0.24 * event.social_disapproval_v1;
        body.mood = (body.mood + (mood.clamp(0., 1.) - body.mood) * 0.035).clamp(0., 1.);
        let cold = (0.62 - air).max(0.);
        let heat = (air - 1.03).max(0.);
        if body.hydration < 0.18 {
            event.energy = (event.energy - 0.001).max(-1.);
        }
        event.temperature_stress = (event.temperature_stress + 0.017 * (cold + heat)).min(1.);
        if hot_spring || cozy_nest && speed < 0.03 || self.tick.raw() < body.recovery_until.raw() {
            event.sleep_recovery = (event.sleep_recovery + 0.025).min(1.);
        }
        self.island_life
            .as_mut()
            .unwrap()
            .bodies
            .insert(organism.raw(), body);
        event
    }
}
