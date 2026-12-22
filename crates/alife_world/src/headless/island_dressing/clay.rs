//! Island artwork is shared across world snapshots. It never enters the
//! organism genome, phenotype, sensory channels or action validation.
use super::*;
use ferracotta_core::{crossover_and_mutate, CreatureBlueprint};
use std::sync::Arc;

fn blend(a: &CreatureBlueprint, b: &CreatureBlueprint, seed: u64) -> CreatureBlueprint {
    let cross = |x, y| crossover_and_mutate(x, y, seed, Default::default());
    let mut child = cross(a, b);
    if a.name == "Kilnkin" && b.name == "Kilnkin" {
        child.name = a.name.clone();
    }
    // Use the same random choices at each age. A sculpt made only on the
    // baby, male or elder mesh can then pass on at that stage too.
    if let (Some(a), Some(b)) = (&a.variants, &b.variants) {
        child.variants = Some(ferracotta_core::CreatureVariantSet {
            baby: Box::new(cross(&a.baby, &b.baby)),
            male: Box::new(cross(&a.male, &b.male)),
            elder: Box::new(cross(&a.elder, &b.elder)),
            pregnant: Box::new(cross(&a.pregnant, &b.pregnant)),
        });
    } else {
        child.auto_generate_variants();
    }
    child
}

impl HeadlessWorld {
    /// Bind the actual displayed founder designs once, before time advances.
    pub fn seed_clay_forms(&mut self, families: &[Arc<CreatureBlueprint>]) {
        let Some(state) = self.island_dressing_state() else { return };
        if families.is_empty() || !state.clay_forms.is_empty() || families.iter().any(|f| f.validate().is_err()) {
            return;
        }
        let forms = self
            .organism_registry
            .iter()
            .map(|o| {
                let index = o.birth_appearance().map_or(0, |a| usize::from(a.species_archetype));
                (o.organism_id().raw(), families[index % families.len()].clone())
            })
            .collect();
        self.dressing_mut().clay_forms = forms;
    }

    pub(in crate::headless) fn inherit_clay_form(&mut self, id: WorldEntityId, mother: OrganismId, father: OrganismId) {
        let forms = &self.island_dressing_state().unwrap().clay_forms;
        let form = match (forms.get(&mother.raw()), forms.get(&father.raw())) {
            (Some(a), Some(b)) => Arc::new(blend(a, b, self.seed ^ id.raw().rotate_left(23))),
            (Some(one), None) | (None, Some(one)) => one.clone(),
            _ => return,
        };
        self.dressing_mut().eggs.get_mut(&id.raw()).unwrap().form = Some(form);
    }

    pub fn ball_at_kiln(&self, id: WorldEntityId) -> bool {
        self.island_dressing_state().is_some_and(|s| s.eggs.contains_key(&id.raw()))
            && self.player_held_object() != Some(id)
            && self.entity(id).is_some_and(|body| {
                body.carried_by.is_none()
                    && self.island_care_at(body.position, IslandCareKind::Incubator, 1.2).is_some()
            })
    }

    /// This short-lived reservation is deliberately absent from saved games.
    pub fn reserve_clay_ball(&mut self, ball: Option<WorldEntityId>) -> bool {
        if self.island_dressing_state().is_none() || ball.is_some_and(|id| !self.ball_at_kiln(id)) {
            return false;
        }
        self.dressing_mut().editing_ball = ball;
        true
    }

    /// Make this reserved ball due on the next authoritative tick. A full
    /// island keeps the original deadline, so a failed firing never queues
    /// an unexpected birth when the limit is raised later.
    pub fn fire_clay_ball(&mut self, id: WorldEntityId) -> Result<bool, ScaffoldContractError> {
        if !self.ball_at_kiln(id) || self.island_dressing_state().and_then(|s| s.editing_ball) != Some(id) {
            return Err(ScaffoldContractError::InvalidId);
        }
        let living = self.organism_registry.iter().filter(|r| r.lifecycle().is_alive()).count();
        if living >= usize::from(self.island_hatch_limit().unwrap()) {
            return Ok(false);
        }
        // Natural deadlines are always positive. Zero gives the fired ball
        // first claim on a free place, including across a save and reload.
        self.dressing_mut().eggs.get_mut(&id.raw()).unwrap().hatch_at = Tick::ZERO;
        Ok(true)
    }

    pub fn accept_clay_form(
        &mut self,
        id: WorldEntityId,
        form: CreatureBlueprint,
    ) -> Result<(), ScaffoldContractError> {
        if !self.ball_at_kiln(id) || form.validate().is_err() {
            return Err(ScaffoldContractError::InvalidId);
        }
        self.dressing_mut().eggs.get_mut(&id.raw()).unwrap().form = Some(Arc::new(form));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{create_canonical_new_game, sanctuary::Building, CanonicalNewGameConfig};
    use alife_core::FoundationWeightAsset;

    fn restore(world: &HeadlessWorld) -> HeadlessWorld {
        let bytes = serde_json::to_vec(&world.save_state()).unwrap();
        HeadlessWorld::from_save_state(&serde_json::from_slice(&bytes).unwrap()).unwrap()
    }

    #[test]
    fn clay_studio_inheritance_survives_hatching_and_another_generation() {
        let config = CanonicalNewGameConfig::phase3(20261209, 4).unwrap();
        let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut w = create_canonical_new_game(&config, &foundation).unwrap().world;
        w.enable_island_v2_for_new_game().unwrap();
        let mut mom = CreatureBlueprint::preset_biped();
        mom.auto_generate_variants();
        let mut dad = CreatureBlueprint::preset_kilnivore();
        dad.auto_generate_variants();
        w.dressing_mut().clay_forms.insert(1, Arc::new(mom.clone()));
        w.dressing_mut().clay_forms.insert(2, Arc::new(dad.clone()));
        let genome = w.organism_registry.get(OrganismId(1)).unwrap().genome().clone();
        let habitat = w.habitats.membership(OrganismId(1)).unwrap().habitat_id;
        let mut at = w.building_position(Building::Kiln);
        at.x += 0.9;
        let ball = w.lay_island_egg(at, habitat, genome.clone(), None, 0.).unwrap();
        w.inherit_clay_form(ball, OrganismId(1), OrganismId(2));
        let generated = blend(&mom, &dad, w.seed ^ ball.raw().rotate_left(23));
        assert_eq!(w.dressing_mut().eggs[&ball.raw()].form.as_deref(), Some(&generated));
        let mut w = restore(&w);
        assert!(w.reserve_clay_ball(Some(ball)));
        w.dressing_mut().eggs.get_mut(&ball.raw()).unwrap().hatch_at = Tick::ZERO;
        assert_eq!(w.ready_island_egg_count(), 0);
        w.hatch_island_eggs().unwrap();
        assert!(w.reserve_clay_ball(None));
        assert_eq!(w.dressing_mut().eggs[&ball.raw()].form.as_deref(), Some(&generated));
        let mut edit = generated;
        edit.coat.primary_rgb = [18, 197, 175];
        edit.variants.as_mut().unwrap().baby.coat.primary_rgb = [51, 86, 197];
        w.accept_clay_form(ball, edit.clone()).unwrap();
        assert_eq!(w.dressing_mut().eggs[&ball.raw()].genome, genome);
        let mut w = restore(&w);
        let child = OrganismId(w.next_organism_id);
        w.hatch_island_eggs().unwrap();
        assert_eq!(w.organism_registry.get(child).unwrap().genome(), &genome);
        let mut w = restore(&w);
        assert_eq!(*w.dressing_mut().clay_forms[&child.raw()], edit);
        let next = w.lay_island_egg(at, habitat, genome, None, 0.).unwrap();
        w.inherit_clay_form(next, child, OrganismId(2));
        let expected = blend(&edit, &dad, w.seed ^ next.raw().rotate_left(23));
        assert_eq!(w.dressing_mut().eggs[&next.raw()].form.as_deref(), Some(&expected));
        assert_eq!(*w.dressing_mut().clay_forms[&1], mom);
        assert!(w.accept_clay_form(ball, edit).is_err());
    }

    #[test]
    fn clay_firing_preserves_limits_and_prioritizes_the_selected_ball() {
        let config = CanonicalNewGameConfig::phase3(20261209, 4).unwrap();
        let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut w = create_canonical_new_game(&config, &foundation).unwrap().world;
        w.enable_island_v2_for_new_game().unwrap();
        let genome = w.organism_registry.get(OrganismId(1)).unwrap().genome().clone();
        let habitat = w.habitats.membership(OrganismId(1)).unwrap().habitat_id;
        let mut at = w.building_position(Building::Kiln);
        at.x += 0.9;
        let first = w.lay_island_egg(at, habitat, genome.clone(), None, 0.).unwrap();
        at.x -= 1.8;
        let selected = w.lay_island_egg(at, habitat, genome, None, 0.).unwrap();
        assert!(w.fire_clay_ball(selected).is_err());
        assert!(w.reserve_clay_ball(Some(selected)));
        assert!(w.fire_clay_ball(first).is_err());
        let deadline = w.dressing_mut().eggs[&selected.raw()].hatch_at;
        w.set_island_hatch_limit(0);
        assert!(!w.fire_clay_ball(selected).unwrap());
        assert_eq!(w.dressing_mut().eggs[&selected.raw()].hatch_at, deadline);
        w.set_island_hatch_limit(5);
        assert!(w.fire_clay_ball(selected).unwrap());
        assert_eq!(w.ready_island_egg_count(), 0);
        w.reserve_clay_ball(None);
        assert_eq!(w.ready_island_egg_count(), 1);
        w.dressing_mut().eggs.get_mut(&first.raw()).unwrap().hatch_at = Tick::new(1);
        let mut w = restore(&w);
        assert_eq!(w.ready_island_egg_count(), 2);
        w.hatch_island_eggs().unwrap();
        assert!(!w.dressing_mut().eggs.contains_key(&selected.raw()));
        assert!(w.dressing_mut().eggs.contains_key(&first.raw()));
    }

    #[test]
    fn clay_buildings_move_independently_and_restore() {
        let mut w = HeadlessWorld::new(715);
        w.enable_island_v2_for_new_game().unwrap();
        for b in Building::ALL {
            let initial = w.building_position(b);
            let others = Building::ALL.map(|other| w.building_position(other));
            assert!(w.move_building(b, f32::NAN, 0.).is_err());
            let mut moved = false;
            'search: for x in (40..170).step_by(4) {
                for z in (90..210).step_by(4) {
                    if w.move_building(b, x as f32, z as f32).is_ok() {
                        moved = true;
                        break 'search;
                    }
                }
            }
            assert!(moved, "{b:?}");
            let final_site = w.building_position(b);
            assert_ne!(initial, final_site);
            w = restore(&w);
            assert_eq!(w.building_position(b), final_site);
            for (other, site) in Building::ALL.into_iter().zip(others) {
                if b != other {
                    assert_eq!(w.building_position(other), site)
                }
            }
            if b == Building::Pavilion {
                assert_eq!(w.initial_island_vitals(final_site).shelter, Some(crate::IslandShelter::Pavilion));
                assert_ne!(w.initial_island_vitals(initial).shelter, Some(crate::IslandShelter::Pavilion));
                let fire = w.objects.values().find(|o| o.label == "island-landmark-pavilion_hearth").unwrap();
                assert_eq!([fire.position.x, fire.position.z], w.hearth_xz());
            }
        }
    }
}
