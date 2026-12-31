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
        staged.release_player_hold_to(super::super::player_hand::ReleaseTo::Satchel)?;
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
            // New produce can occupy the old tree slot while this fruit is
            // packed. Use the same detached harvest identity as Undo.
            object.label = if entry.food.is_some() && object.is_gathered_produce() {
                format!("harvest-{}", id.raw())
            } else {
                format!("satchel-item-{}", id.raw())
            };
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

