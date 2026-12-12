//! Opt-in portrait on a fresh, six-creature Island. The two crosses use
//! ordinary conception and coat inheritance. Only ages and poses are staged.
use super::*;
use crate::{CanonicalNewGame, CreatureAppearanceGenome, PortableAssetDigest};
use alife_core::{BiochemistryState, CreatureGenome, PassiveBodyUpkeepPolicy};

impl CanonicalNewGame {
    pub fn prepare_island_generation_capture(&mut self) -> Result<(), ScaffoldContractError> {
        let mut state = self.world.save_state();
        let records = state
            .organism_records
            .as_mut()
            .ok_or(ScaffoldContractError::InvalidId)?;
        if self.world.tick() != Tick::ZERO
            || self.world.island_dressing_state().is_none()
            || records.len() != 6
            || self.creatures.len() != 6
            || self.receipt.founders.len() != 6
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        let mut creatures = self.creatures.clone();
        let mut receipt = self.receipt.clone();
        let now = Tick::new(
            PassiveBodyUpkeepPolicy::reference_lifespan_ticks(records[0].phenotype()) * 4 / 5,
        );
        for slot in 0..6 {
            let record = &records[slot];
            let saved = &creatures[slot];
            if saved.organism_id != record.organism_id()
                || receipt.founders[slot].organism_id != record.organism_id()
                || saved.genome_id != record.genome().id
            {
                return Err(ScaffoldContractError::InvalidId);
            }
            let parents = match slot {
                2 => Some((0, 1)),
                4 | 5 => Some((2, 3)),
                _ => None,
            };
            let genome = if let Some((a, b)) = parents {
                CreatureGenome::reproduce(
                    records[a].genome(),
                    records[b].genome(),
                    record.genome().conception_seed,
                )?
            } else {
                record.genome().clone()
            };
            let phenotype = genome.express()?;
            let age = match slot {
                0 | 1 => now.raw(),
                2 | 3 => PassiveBodyUpkeepPolicy::reference_lifespan_ticks(&phenotype) / 3,
                4 => u64::from(phenotype.development.maturation_duration_ticks) / 3,
                _ => 0,
            };
            let mut biology = BiochemistryState::new_with_age(&phenotype, now, Tick::new(age))?;
            if let Some(vitals) = self.world.island_vitals(record.organism_id()) {
                biology.apply_hydration_stress_sync(
                    &phenotype,
                    alife_core::HydrationStressSync {
                        dehydration: Some(1.0 - vitals.hydration),
                        ..Default::default()
                    },
                )?;
            }
            if let Some((a, b)) = parents {
                let appearance = CreatureAppearanceGenome::offspring_from_parents(
                    creatures[a].appearance,
                    creatures[b].appearance,
                    genome.conception_seed,
                )
                .with_body_phenotype(&phenotype.body);
                creatures[slot].appearance = appearance;
                creatures[slot].genome_id = genome.id;
                let bytes =
                    serde_json::to_vec(&genome).map_err(|_| ScaffoldContractError::InvalidId)?;
                creatures[slot].weights.genetic_fixed_digest =
                    PortableAssetDigest::for_bytes(&bytes).0;
                receipt.founders[slot].genome_id = genome.id;
                receipt.founders[slot].lineage_id = genome.lineage_id;
            }
            creatures[slot].development_tick = biology.development.last_update_tick;
            creatures[slot].mind.tick = now;
            creatures[slot].mind.homeostasis = biology.homeostasis;
            records[slot] = WorldOrganismRecord::new(
                record.organism_id(),
                record.world_entity_id(),
                genome,
                phenotype,
                biology,
                Tick::new(
                    now.raw()
                        .checked_sub(age)
                        .ok_or(ScaffoldContractError::InvalidId)?,
                ),
            )
            .map_err(map_organism_registry_error)?;
            records[slot].birth_appearance = Some(creatures[slot].appearance);
        }
        state.tick = now;
        let offset = (crate::ISLAND_DAY_TICKS - now.raw() % crate::ISLAND_DAY_TICKS)
            % crate::ISLAND_DAY_TICKS;
        state.island_climate = Some(crate::IslandClimate::at(
            self.world.seed(),
            now,
            offset as u32,
        ));
        let mut world = HeadlessWorld::from_save_state(&state)?;
        if let Some(life) = &mut world.island_life {
            life.rebase_starting_food(now);
        }
        for (slot, founder) in receipt.founders.iter().enumerate() {
            let id = founder.world_entity_id;
            world.editor_move_object(id, Vec3f::new(94.75 + 1.5 * slot as f32, 0., 186.4))?;
            let agent = world
                .objects
                .get_mut(&id.raw())
                .ok_or(ScaffoldContractError::InvalidId)?;
            agent.body_yaw = std::f32::consts::FRAC_PI_2;
            agent.head_yaw = 0.;
            agent.grounded_physical.velocity = Vec3f::new(0., 0., 0.);
            let shelter = super::super::island_life::island_shelter_at(agent.position);
            if let Some(vitals) = world
                .island_life
                .as_mut()
                .and_then(|life| life.bodies.get_mut(&founder.organism_id.raw()))
            {
                vitals.shelter = shelter;
            }
        }
        self.world = world;
        self.creatures = creatures;
        self.receipt = receipt;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AppearanceSex::*, AssetManifest, CanonicalNewGameConfig, PortableSaveFile, RuntimeConfig,
    };
    use alife_core::{BrainScaleTier, DevelopmentStage::*, FoundationWeightAsset};

    #[test]
    fn generation_capture_reopens_with_two_crosses_and_saved_ages() {
        let seed = 13560;
        let config = CanonicalNewGameConfig::phase3(seed, 6).unwrap();
        let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut game = crate::create_canonical_new_game(&config, &foundation).unwrap();
        game.world.enable_island_v2_for_new_game().unwrap();
        game.prepare_island_generation_capture().unwrap();
        let save = PortableSaveFile::from_headless_world(
            "generation-review",
            &game.world,
            RuntimeConfig::deterministic_default(seed, BrainScaleTier::Nano512),
            AssetManifest::empty(),
            game.creatures,
        )
        .unwrap();
        let bytes = serde_json::to_vec(&save).unwrap();
        let save: PortableSaveFile = serde_json::from_slice(&bytes).unwrap();
        let restored = save
            .restore_headless_world()
            .unwrap()
            .presentation_snapshot();
        let rows = &restored.organisms;
        let stages: Vec<_> = rows
            .iter()
            .map(|row| row.visible_life_stage(restored.tick).unwrap())
            .collect();
        assert_eq!(stages, [Elder, Elder, Adult, Adult, Juvenile, Hatchling]);
        let sex: Vec<_> = save.creatures.iter().map(|c| c.appearance.sex()).collect();
        assert_eq!(sex, [Female, Male, Female, Male, Female, Male]);
        for (child, a, b) in [(2, 0, 1), (4, 2, 3), (5, 2, 3)] {
            assert_eq!(
                rows[child].genome.parent_genome_ids,
                [rows[a].genome.id, rows[b].genome.id]
            );
            let expected = CreatureAppearanceGenome::offspring_from_parents(
                save.creatures[a].appearance,
                save.creatures[b].appearance,
                rows[child].genome.conception_seed,
            )
            .with_body_phenotype(&rows[child].phenotype.body);
            assert_eq!(save.creatures[child].appearance, expected);
        }
    }
}
