//! A stored item has one owner. It cannot be smelled, eaten, fired, moved by
//! construction, or counted as an island occupant until returned to the hand.
use super::*;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredItem {
    pub object: crate::WorldObjectSaveState,
    pub food: Option<IslandFood>,
    pub care: Option<IslandCare>,
    pub egg: Option<IslandEgg>,
    resource: Option<crate::ResourceLifecycle>,
    stored_at: Tick,
}

impl StoredItem {
    pub fn awakening_remaining(&self) -> Option<u64> {
        self.egg.as_ref().map(|egg| egg.hatch_at.raw().saturating_sub(self.stored_at.raw()))
    }

    fn valid(&self, world: &HeadlessWorld, key: u64) -> bool {
        let o = &self.object;
        if o.id.raw() != key
            || key >= world.next_entity_id
            || self.stored_at > world.tick
            || o.validate().is_err()
            || o.consumed
            || o.carried_by.is_some()
            || o.organism_id.is_some()
            || world.objects.contains_key(&key)
            || o.tracking_provenance.world_seed != world.seed
            || o.tracking_provenance.spawn_sequence >= world.next_spawn_sequence
        {
            return false;
        }
        let care = self.care.map(|c| c.kind);
        let matches_kind = match o.kind {
            WorldObjectKind::Food => care.is_none(),
            WorldObjectKind::Ball => matches!(care, None | Some(IslandCareKind::Ball | IslandCareKind::BellWheel)),
            WorldObjectKind::Token => matches!(
                care,
                None | Some(
                    IslandCareKind::Egg
                        | IslandCareKind::Doll
                        | IslandCareKind::Lantern
                        | IslandCareKind::Nest
                        | IslandCareKind::LeafBoat
                )
            ),
            _ => false,
        };
        matches_kind
            && self.care.is_none_or(|c| {
                c.yaw.is_finite()
                    && (0.1..=10.).contains(&c.scale)
                    && (0. ..=1.).contains(&c.water)
                    && c.struck_at.is_none_or(|t| t <= self.stored_at)
            })
            && self.food.is_none_or(|f| {
                o.kind == WorldObjectKind::Food
                    && f.valid_at(self.stored_at)
                    && f.stage != FoodStage::Composted
                    && f.bites_left > 0
            })
            && self.resource.as_ref().is_none_or(|r| {
                o.kind == WorldObjectKind::Food
                    && r.object_id == o.id
                    && r.validate().is_ok()
                    && world.ecology.zones.iter().any(|z| z.id == r.home_zone)
            })
            && (care == Some(IslandCareKind::Egg)) == self.egg.is_some()
            && self.egg.as_ref().is_none_or(|egg| {
                (0. ..=1.).contains(&egg.provision)
                    && egg.genome.express().is_ok()
                    && egg.form.as_ref().is_none_or(|bp| bp.validate().is_ok())
                    && egg.hatch_at.raw() <= self.stored_at.raw().saturating_add(1200)
            })
    }
}

impl IslandDressingState {
    pub(in crate::headless) fn stores_food(&self, id: WorldEntityId) -> bool {
        self.satchel.get(&id.raw()).is_some_and(|item| item.object.kind == WorldObjectKind::Food)
    }
}

impl HeadlessWorld {
    pub(super) fn valid_satchel(&self, state: &IslandDressingState) -> bool {
        if state.satchel.is_empty() {
            return true;
        }
        let mut sequences: BTreeSet<_> = self.objects.values().map(|o| o.tracking_provenance.spawn_sequence).collect();
        state.satchel.iter().all(|(&raw, item)| {
            item.valid(self, raw) && sequences.insert(item.object.tracking_provenance.spawn_sequence)
        })
    }

    pub fn can_store_held_item(&self, id: WorldEntityId) -> bool {
        self.player_held_object() == Some(id)
            && self.island_dressing_state().is_some_and(|s| {
                s.editing_ball != Some(id)
                    && !s.satchel.contains_key(&id.raw())
                    && s.care.get(&id.raw()).is_none_or(|c| c.kind.portable())
            })
            && self.entity(id).is_some_and(|o| {
                matches!(o.kind, WorldObjectKind::Food | WorldObjectKind::Ball | WorldObjectKind::Token)
                    && o.organism_id.is_none()
                    && !o.consumed
                    && o.carried_by.is_none()
            })
            && self.autonomous_critter(id).is_none()
    }

    pub fn store_held_item(&mut self, id: WorldEntityId) -> Result<(), ScaffoldContractError> {
        if !self.can_store_held_item(id) {
            return Err(ScaffoldContractError::InvalidActionDecision);
        }
        // As with village edits, commit only after all physical side records
        // have transferred. A rejected move leaves the same hold in place.
        let mut staged = self.clone();
        staged.release_player_hold()?;
        let food = staged.island_food(id);
        let care = staged.island_care(id);
        let egg = staged.dressing_mut().eggs.remove(&id.raw());
        let resource =
            staged.ecology.resources.iter().position(|r| r.object_id == id).map(|i| staged.ecology.resources.remove(i));
        // Removing a discarded object also clears its bed. Stowing it only
        // changes custody, so retain the real harvest and its offering history.
        let crop = staged.ecology.orchard_beds.iter().copied().enumerate().find(|(_, b)| b.last_fruit == Some(id));
        let object = staged.editor_remove_object(id)?;
        if let Some((index, bed)) = crop {
            staged.ecology.orchard_beds[index] = bed;
        }
        // Lanterns and nest beds may have started as placeable pieces.
        // Once collected, the loose prop no longer reserves that footprint.
        if care.is_some_and(|c| matches!(c.kind, IslandCareKind::Nest | IslandCareKind::Lantern)) {
            if let Some(v) = staged.dressing_mut().village.as_mut() {
                let piece =
                    v.pieces.iter().find_map(|(&n, p)| (village::piece_label(n, p) == object.label).then_some(n));
                if let Some(n) = piece {
                    let v = std::sync::Arc::make_mut(v);
                    v.pieces.remove(&n);
                    v.revision = v.revision.wrapping_add(1);
                }
            }
        }
        let item = StoredItem { object: object.into(), food, egg, care, resource, stored_at: staged.tick };
        staged.dressing_mut().satchel.insert(id.raw(), item);
        staged.validate_island_life()?;
        *self = staged;
        Ok(())
    }

    pub fn take_stored_item(&mut self, id: WorldEntityId, at: Option<Vec3f>) -> Result<(), ScaffoldContractError> {
        if self.player_hold.is_some()
            || self.led_creature().is_some()
            || self.objects.len() >= self.ecology.config.max_world_objects
        {
            return Err(ScaffoldContractError::InvalidActionDecision);
        }
        let Some(item) = self.island_dressing_state().and_then(|s| s.satchel.get(&id.raw())) else {
            return Err(ScaffoldContractError::InvalidId);
        };
        let village = self.village_snapshot();
        // Recheck the last support, since the land can be resculpted while
        // the item is away. Never silently release at an invalid cursor aim.
        let point = at
            .into_iter()
            .chain([item.object.position])
            .filter(|p| p.validate().is_ok())
            .find_map(|origin| self.safe_spot(&village, id, origin, item.object.radius))
            .ok_or(ScaffoldContractError::InvalidBounds)?;
        let mut staged = self.clone();
        let mut entry = staged.dressing_mut().satchel.remove(&id.raw()).ok_or(ScaffoldContractError::InvalidId)?;
        let elapsed = staged.tick.raw() - entry.stored_at.raw();
        let mut object: WorldObject = entry.object.into();
        // A restored garden, new harvest or undo may now own the source label.
        // Preserve the original tracking identity without replacing that owner.
        let detached = staged.labels.contains_key(&object.label)
            || (entry.food.is_some() && staged.produce_slot_taken(&object.label));
        if detached {
            object.label = format!("satchel-item-{}", id.raw());
        }
        if staged.labels.contains_key(&object.label) || staged.objects.contains_key(&id.raw()) {
            return Err(ScaffoldContractError::InvalidId);
        }
        object.position = point;
        object.grounded_physical.velocity = Vec3f::ZERO;
        staged.labels.insert(object.label.clone(), id);
        staged.objects.insert(id.raw(), object);
        if let Some(mut resource) = entry.resource {
            resource.last_regrown_tick = resource.last_regrown_tick.map(|t| Tick::new(t.raw().saturating_add(elapsed)));
            staged.ecology.add_resource(resource)?;
        }
        if let Some(mut food) = entry.food {
            food.resume_after_storage(elapsed, detached);
            staged.island_life.as_mut().unwrap().foods.insert(id.raw(), food);
        }
        if let Some(care) = entry.care {
            staged.dressing_mut().care.insert(id.raw(), care);
        }
        if let Some(mut egg) = entry.egg.take() {
            // Tick zero is an explicit firing instruction and has no timer.
            if egg.hatch_at != Tick::ZERO {
                egg.hatch_at = Tick::new(egg.hatch_at.raw().saturating_add(elapsed));
            }
            staged.dressing_mut().eggs.insert(id.raw(), egg);
        }
        staged.begin_player_hold(id)?;
        staged.rebuild_ecology_metrics();
        staged.validate_island_life()?;
        staged.validate_player_hold()?;
        *self = staged;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alife_core::FoundationWeightAsset;
    use ferracotta_core::CreatureBlueprint;
    use std::sync::Arc;

    fn island() -> HeadlessWorld {
        let config = crate::CanonicalNewGameConfig::phase3(20261222, 2).unwrap();
        let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut w = crate::create_canonical_new_game(&config, &foundation).unwrap().world;
        w.enable_island_v2_for_new_game().unwrap();
        w
    }

    fn reload(w: &HeadlessWorld) -> HeadlessWorld {
        let bytes = serde_json::to_vec(&w.save_state()).unwrap();
        HeadlessWorld::from_save_state(&serde_json::from_slice(&bytes).unwrap()).unwrap()
    }

    #[test]
    fn satchel_preserves_studio_ball_identity_and_remaining_time_across_saves() {
        let mut w = island();
        let studio =
            w.village_snapshot().pieces.iter().find_map(|(&id, p)| (p.kind == "studio").then_some(id)).unwrap();
        let mut design = CreatureBlueprint::preset_biped();
        design.auto_generate_variants();
        design.coat.primary_rgb = [17, 51, 125];
        let design = Arc::new(design);
        let id = w.create_studio_ball(studio, design.clone()).unwrap();
        let due = Tick::new(w.tick.raw() + 4);
        let egg = w.dressing_mut().eggs.get_mut(&id.raw()).unwrap();
        egg.hatch_at = due;
        let genome = egg.genome.clone();
        w.begin_player_hold(id).unwrap();
        w.store_held_item(id).unwrap();
        assert!(w.entity(id).is_none() && w.player_held_object().is_none());
        assert!(!w.reserve_clay_ball(Some(id)));
        assert!(!w.load_station_ball(id, studio));
        let mut w = reload(&w);
        for _ in 0..8 {
            w.try_advance_tick().unwrap();
        }
        assert_eq!(w.dressing_mut().satchel[&id.raw()].awakening_remaining(), Some(4));
        let mut w = reload(&w);
        w.take_stored_item(id, None).unwrap();
        assert_eq!(w.player_held_object(), Some(id));
        assert!(w.dressing_mut().satchel.is_empty());
        let egg = &w.island_dressing_state().unwrap().eggs[&id.raw()];
        assert_eq!(egg.hatch_at.raw(), w.tick.raw() + 4);
        assert_eq!(egg.genome, genome);
        assert_eq!(egg.form.as_ref(), Some(&design));
        let mut w = reload(&w);
        w.release_player_hold().unwrap();
        let child = w.next_organism_id;
        for _ in 0..5 {
            w.try_advance_tick().unwrap();
        }
        w.hatch_island_eggs().unwrap();
        assert_eq!(w.organism_registry.get(OrganismId(child)).unwrap().genome(), &genome);
        assert_eq!(w.dressing_mut().clay_forms.get(&child), Some(&design));
    }

    #[test]
    fn packed_pear_can_be_offered_once_after_reopening_but_never_from_the_bag() {
        use crate::orchard::{OrchardGesture, OrchardReceipt};
        let mut w = island();
        let recipient = w.organism_entity_ids()[0].1;
        let tile = crate::VoxelTileCoord::new(101, 187);
        let idx = w.ecology.orchard_beds.binary_search_by_key(&tile, |b| b.tile).unwrap();
        for _ in 0..500 {
            if w.orchard_gesture(tile) == Some(OrchardGesture::Pick) {
                break;
            }
            w.try_advance_tick().unwrap();
        }
        let OrchardReceipt::Picked(pear) = w.tend_orchard(tile).unwrap() else { panic!("no ripe pear") };
        let at = w.entity(pear).unwrap().position;
        let key = w.entity(pear).unwrap().tracking_key;
        w.begin_player_hold(recipient).unwrap();
        w.move_player_hold(Vec3f::new(tile.x as f32 + 0.5, 0., tile.z as f32 + 0.5)).unwrap();
        w.release_player_hold().unwrap();
        assert_eq!(w.orchard_offering(recipient), Some(pear));
        for offered in [false, true] {
            w.begin_player_hold(pear).unwrap();
            w.store_held_item(pear).unwrap();
            w = reload(&w);
            let bed = w.ecology.orchard_beds[idx];
            assert_eq!(bed.last_fruit, Some(pear));
            assert_eq!(bed.offered, offered);
            assert!(w.orchard_crop_clears_planter(bed, tile));
            assert!(w.entity(pear).is_none());
            assert_eq!(w.orchard_offering(recipient), None);
            w.take_stored_item(pear, Some(at)).unwrap();
            assert_eq!(w.orchard_offering(recipient), None);
            assert_eq!(w.release_player_hold().unwrap(), Some(pear));
            assert_eq!(w.entity(pear).unwrap().tracking_key, key);
            if !offered {
                assert_eq!(w.orchard_offering(recipient), Some(pear));
                assert_eq!(
                    w.offer_orchard_fruit(recipient, crate::VoxelTileCoord::new(tile.x + 1, tile.z)).unwrap(),
                    pear
                );
            }
            assert_eq!(w.orchard_offering(recipient), None);
        }
    }

    #[test]
    fn satchel_stores_food_tools_and_toys_once_and_rejects_creatures() {
        let mut w = island();
        let agent = w.organism_registry.iter().next().unwrap().world_entity_id();
        let at = w.entity(agent).unwrap().position;
        let food = w.spawn_player_food(at, crate::FoodVariety::SunFig).unwrap();
        let toy = w.spawn_island_care("test-doll".into(), IslandCareKind::Doll, at, 0., 1., 0).unwrap();
        let tool = w.spawn_island_care("test-light".into(), IslandCareKind::Lantern, at, 0., 1., 0).unwrap();
        let keys = [food, toy, tool].map(|id| w.entity(id).unwrap().tracking_key);
        for id in [food, toy, tool] {
            w.begin_player_hold(id).unwrap();
            w.store_held_item(id).unwrap();
            assert!(w.store_held_item(id).is_err());
            assert!(w.entity(id).is_none());
        }
        let mut w = reload(&w);
        w.begin_player_hold(agent).unwrap();
        assert!(w.store_held_item(agent).is_err());
        assert!(w.take_stored_item(food, Some(at)).is_err());
        assert_eq!(w.player_held_object(), Some(agent));
        assert_eq!(w.dressing_mut().satchel.len(), 3);
        w.release_player_hold().unwrap();
        for (id, key) in [food, toy, tool].into_iter().zip(keys) {
            w.take_stored_item(id, Some(at)).unwrap();
            assert_eq!(w.player_held_object(), Some(id));
            assert_eq!(w.entity(id).unwrap().tracking_key, key);
            w.release_player_hold().unwrap();
            assert!(w.take_stored_item(id, Some(at)).is_err());
        }
        let w = reload(&w);
        assert_eq!(w.island_food(food).unwrap().variety, crate::FoodVariety::SunFig);
        assert_eq!(w.island_care(toy).unwrap().kind, IslandCareKind::Doll);
        assert_eq!(w.island_care(tool).unwrap().kind, IslandCareKind::Lantern);
    }
}
