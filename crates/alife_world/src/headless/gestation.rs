//! The child is determined at conception. Its mother carries it until delivery.
use super::*;
use crate::{AppearanceSex, Pregnancy, GESTATION_TICKS};

pub(super) fn parents(
    a: &WorldOrganismRecord,
    b: &WorldOrganismRecord,
) -> Option<(OrganismId, OrganismId)> {
    if !a.lifecycle().is_alive()
        || !b.lifecycle().is_alive()
        || !a.biochemistry().development.puberty_reached
        || !b.biochemistry().development.puberty_reached
        || a.pregnancy().is_some()
        || b.pregnancy().is_some()
    {
        return None;
    }
    match (a.birth_appearance()?.sex(), b.birth_appearance()?.sex()) {
        (AppearanceSex::Female, AppearanceSex::Male) => Some((a.organism_id(), b.organism_id())),
        (AppearanceSex::Male, AppearanceSex::Female) => Some((b.organism_id(), a.organism_id())),
        _ => None,
    }
}

impl HeadlessWorld {
    /// The player may choose the parents in a managed habitat. Pregnancy and
    /// delivery follow the same clock and inheritance rules as wild pairings.
    pub fn begin_managed_pregnancy(
        &mut self,
        receipt: crate::HabitatBreedingReceipt,
    ) -> Result<OrganismId, ScaffoldContractError> {
        let expected = self
            .habitats
            .authorize_breeding(HabitatBreedingRequest {
                habitat_id: receipt.habitat_id,
                first_parent: receipt.first_parent,
                second_parent: receipt.second_parent,
                actor: receipt.actor,
                kind: HabitatBreedingKind::Explicit,
                tick: self.tick,
            })
            .map_err(|_| ScaffoldContractError::InvalidId)?;
        if expected != receipt || receipt.mode != crate::HabitatMode::Managed {
            return Err(ScaffoldContractError::InvalidId);
        }
        let (mother, father) = self
            .breeding_pair(receipt.first_parent, receipt.second_parent)
            .ok_or(ScaffoldContractError::InvalidId)?;
        let mut staged = self.clone();
        staged.conceive(mother, father)?;
        *self = staged;
        Ok(mother)
    }

    pub fn breeding_pair(&self, a: OrganismId, b: OrganismId) -> Option<(OrganismId, OrganismId)> {
        parents(
            self.organism_registry.get(a)?,
            self.organism_registry.get(b)?,
        )
    }

    pub(super) fn conceive(
        &mut self,
        mother: OrganismId,
        father: OrganismId,
    ) -> Result<(), ScaffoldContractError> {
        let due_at = Tick(
            self.tick
                .raw()
                .checked_add(GESTATION_TICKS)
                .ok_or(ScaffoldContractError::InvalidId)?,
        );
        let mut seed = self.seed
            ^ self.tick.raw().rotate_left(17)
            ^ mother.raw().rotate_left(31)
            ^ father.raw().rotate_right(11)
            ^ 0xC0A1_CE71_4A2D_0001;
        seed = (seed ^ (seed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        seed = (seed ^ (seed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        seed = (seed ^ (seed >> 31)).max(1);

        let maternal = self
            .organism_registry
            .get(mother)
            .ok_or(ScaffoldContractError::InvalidId)?;
        let paternal = self
            .organism_registry
            .get(father)
            .ok_or(ScaffoldContractError::InvalidId)?;
        if parents(maternal, paternal) != Some((mother, father)) {
            return Err(ScaffoldContractError::InvalidId);
        }
        let allow_mutation = !self
            .island_dressing_state()
            .is_some_and(|island| island.offspring_mutations_disabled);
        let genome = alife_core::CreatureGenome::reproduce_with_mutation(
            maternal.genome(),
            paternal.genome(),
            seed,
            allow_mutation,
        )?;
        let appearance = crate::CreatureAppearanceGenome::offspring_with_mutation(
            maternal
                .birth_appearance()
                .ok_or(ScaffoldContractError::InvalidId)?,
            paternal
                .birth_appearance()
                .ok_or(ScaffoldContractError::InvalidId)?,
            seed,
            allow_mutation,
        )
        .with_body_phenotype(&genome.express()?.body);

        let mut provision = 0.0;
        for id in [mother, father] {
            let phenotype = self
                .organism_registry
                .get(id)
                .ok_or(ScaffoldContractError::InvalidId)?
                .phenotype()
                .clone();
            provision += self
                .organism_registry
                .with_biology_mut(id, |biology| {
                    biology
                        .pay_egg_cost(&phenotype)
                        .map_err(OrganismRegistryError::InvalidRecord)
                })
                .map_err(map_organism_registry_error)?;
        }
        let mut carrier = self
            .organism_registry
            .get(mother)
            .ok_or(ScaffoldContractError::InvalidId)?
            .clone();
        carrier.set_pregnancy(Some(Pregnancy {
            father,
            conceived_at: self.tick,
            due_at,
            genome: genome.into(),
            appearance,
            provision: provision.min(1.0),
        }))?;
        self.replace_organism_record_exact(carrier)
    }

    pub(super) fn deliver_due_pregnancies(
        &mut self,
        vacancies: usize,
    ) -> Result<(), ScaffoldContractError> {
        let mut due: Vec<_> = self
            .organism_registry
            .iter()
            .filter_map(|mother| {
                let due_at = mother.pregnancy()?.due_at;
                (due_at <= self.tick).then_some((due_at, mother.organism_id()))
            })
            .collect();
        due.sort_unstable_by_key(|(at, id)| (at.raw(), id.raw()));
        let island = self.island_dressing_state().is_some();
        let mut remaining = vacancies;
        for (_, id) in due {
            if !island && remaining == 0 {
                break;
            }
            let mut mother = self
                .organism_registry
                .get(id)
                .ok_or(ScaffoldContractError::InvalidId)?
                .clone();
            let body = self
                .entity(mother.world_entity_id())
                .ok_or(ScaffoldContractError::InvalidId)?;
            let position = body.position;
            // Moving a mother in the hand must not strand a child over water.
            if self.player_held_object() == Some(body.id)
                || self
                    .terrain
                    .as_ref()
                    .is_some_and(|t| !t.walkable(position.x, position.z))
            {
                continue;
            }
            let Some(habitat) = self.habitats.membership(id).map(|m| m.habitat_id) else {
                continue;
            };
            let child = mother
                .pregnancy()
                .ok_or(ScaffoldContractError::InvalidId)?
                .clone();
            mother.set_pregnancy(None)?;
            self.replace_organism_record_exact(mother)?;
            let genome = std::sync::Arc::unwrap_or_clone(child.genome);
            if island {
                self.lay_island_egg(
                    position,
                    habitat,
                    genome,
                    Some(child.appearance),
                    child.provision,
                )?;
            } else {
                // Gardens have live births. Only a delivered child needs a brain.
                remaining -= 1;
                let child_id = OrganismId(self.next_organism_id);
                let entity = self.spawn_social_agent(
                    &format!("organism-{}", child_id.raw()),
                    child_id,
                    position,
                    0.0,
                )?;
                let phenotype = genome.express()?;
                let mut newborn =
                    WorldOrganismRecord::newborn(child_id, entity, genome, phenotype, self.tick)
                        .map_err(map_organism_registry_error)?;
                newborn.birth_appearance = Some(child.appearance);
                newborn
                    .fill_birth_reserves()
                    .map_err(map_organism_registry_error)?;
                self.register_organism_record(newborn)?;
                let mut habitats = self.habitats.clone();
                habitats
                    .register_creature(child_id, habitat, self.tick)
                    .map_err(|_| ScaffoldContractError::InvalidId)?;
                self.replace_habitat_authority(habitats)
                    .map_err(|_| ScaffoldContractError::InvalidId)?;
                self.validate_complete_organism_bindings(true)?;
            }
        }
        Ok(())
    }
}
