//! The mother carries one recombined child from conception to delivery.
use super::*;
use crate::{AppearanceSex, Pregnancy, GESTATION_TICKS};
use alife_core::{CreatureGenome, PrenatalCheck, PrenatalCircuit};

#[cfg(test)]
mod tests;

/// Presence in a world opts future conceptions into prenatal checks. Counts
/// are passive evidence only. No organism state or action reads their values.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuidedEvolutionStats {
    pub motor_checks: u64,
    pub waking_credit_checks: u64,
    pub learning_checks: u64,
    pub sleep_checks: u64,
    pub skipped_circuits: u64,
    pub restored_circuits: u64,
    pub restored_alleles: u64,
    pub inconclusive_checks: u64,
}

/// One opportunity per circuit in separate quarters of pregnancy. Offset
/// simultaneous conceptions without drawing randomness or saving a cursor.
/// No catch-up work at delivery, including a birth delayed by housing limits.
fn scheduled_circuit(child: &Pregnancy, tick: Tick) -> Option<PrenatalCircuit> {
    const INTERVAL: u64 = GESTATION_TICKS / PrenatalCircuit::ALL.len() as u64;
    let age = tick.raw().checked_sub(child.conceived_at.raw())?;
    if age >= GESTATION_TICKS || age % INTERVAL != 1 + child.genome.conception_seed % (INTERVAL - 1) {
        return None;
    }
    PrenatalCircuit::ALL.get((age / INTERVAL) as usize).copied()
}

pub(super) fn parents(a: &WorldOrganismRecord, b: &WorldOrganismRecord) -> Option<(OrganismId, OrganismId)> {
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

impl GuidedEvolutionStats {
    fn inspect(&mut self, child: &Pregnancy, tick: Tick) -> Option<Box<CreatureGenome>> {
        let circuit = scheduled_circuit(child, tick)?;
        let result = circuit.check(&child.genome);
        if matches!(result, Ok(PrenatalCheck::Unchanged)) {
            self.skipped_circuits = self.skipped_circuits.saturating_add(1);
            return None;
        }
        let count = match circuit {
            PrenatalCircuit::Motor => &mut self.motor_checks,
            PrenatalCircuit::WakingCredit => &mut self.waking_credit_checks,
            PrenatalCircuit::Learning => &mut self.learning_checks,
            PrenatalCircuit::Sleep => &mut self.sleep_checks,
        };
        *count = count.saturating_add(1);
        match result {
            Ok(PrenatalCheck::Restored(genome)) => {
                let restored = child.genome.provenance.mutations.len() - genome.provenance.mutations.len();
                self.restored_circuits = self.restored_circuits.saturating_add(1);
                self.restored_alleles = self.restored_alleles.saturating_add(restored as u64);
                Some(genome)
            }
            // A stale journal or failed rebind cannot justify modifying the
            // accepted conception. Ordinary birth validation still applies.
            Err(_) => {
                self.inconclusive_checks = self.inconclusive_checks.saturating_add(1);
                None
            }
            Ok(_) => None,
        }
    }
}

impl HeadlessWorld {
    /// An experimental world rule. Loading a running world never enrolls an
    /// existing pregnancy or changes an individual's inherited settings.
    pub fn enable_guided_evolution_for_new_game(&mut self) -> Result<(), ScaffoldContractError> {
        if self.tick != Tick::ZERO {
            return Err(ScaffoldContractError::NonMonotonicTick);
        }
        self.guided_evolution_v1.get_or_insert_default();
        Ok(())
    }

    pub fn guided_evolution_stats(&self) -> Option<GuidedEvolutionStats> {
        self.guided_evolution_v1
    }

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
        let (mother, father) =
            self.breeding_pair(receipt.first_parent, receipt.second_parent).ok_or(ScaffoldContractError::InvalidId)?;
        let mut staged = self.clone();
        staged.conceive(mother, father)?;
        *self = staged;
        Ok(mother)
    }
    pub fn breeding_pair(&self, a: OrganismId, b: OrganismId) -> Option<(OrganismId, OrganismId)> {
        parents(self.organism_registry.get(a)?, self.organism_registry.get(b)?)
    }
    pub(super) fn conceive(&mut self, mother: OrganismId, father: OrganismId) -> Result<(), ScaffoldContractError> {
        let due_at = Tick(self.tick.raw().checked_add(GESTATION_TICKS).ok_or(ScaffoldContractError::InvalidId)?);
        let mut seed = self.seed
            ^ self.tick.raw().rotate_left(17)
            ^ mother.raw().rotate_left(31)
            ^ father.raw().rotate_right(11)
            ^ 0xC0A1_CE71_4A2D_0001;
        seed = (seed ^ (seed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        seed = (seed ^ (seed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        seed = (seed ^ (seed >> 31)).max(1);
        let maternal = self.organism_registry.get(mother).ok_or(ScaffoldContractError::InvalidId)?;
        let paternal = self.organism_registry.get(father).ok_or(ScaffoldContractError::InvalidId)?;
        if parents(maternal, paternal) != Some((mother, father)) {
            return Err(ScaffoldContractError::InvalidId);
        }
        let allow_mutation = !self.island_dressing_state().is_some_and(|island| island.offspring_mutations_disabled);
        let genome = alife_core::CreatureGenome::reproduce_with_mutation(
            maternal.genome(),
            paternal.genome(),
            seed,
            allow_mutation,
        )?;
        let appearance = crate::CreatureAppearanceGenome::offspring_with_mutation(
            maternal.birth_appearance().ok_or(ScaffoldContractError::InvalidId)?,
            paternal.birth_appearance().ok_or(ScaffoldContractError::InvalidId)?,
            seed,
            allow_mutation,
        )
        .with_body_phenotype(&genome.express()?.body);
        let mut provision = 0.0;
        for id in [mother, father] {
            let phenotype = self.organism_registry.get(id).ok_or(ScaffoldContractError::InvalidId)?.phenotype().clone();
            provision += self
                .organism_registry
                .with_biology_mut(id, |biology| {
                    biology.pay_egg_cost(&phenotype).map_err(OrganismRegistryError::InvalidRecord)
                })
                .map_err(map_organism_registry_error)?;
        }
        let mut carrier = self.organism_registry.get(mother).ok_or(ScaffoldContractError::InvalidId)?.clone();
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
    pub(super) fn deliver_due_pregnancies(&mut self, vacancies: usize) -> Result<(), ScaffoldContractError> {
        let mut repairs = Vec::new();
        let mut due: Vec<_> = self
            .organism_registry
            .iter()
            .filter_map(|mother| {
                let child = mother.pregnancy()?;
                if let Some(genome) = self.guided_evolution_v1.as_mut().and_then(|s| s.inspect(child, self.tick)) {
                    let mut pregnancy = child.clone();
                    pregnancy.genome = genome.into();
                    repairs.push((mother.clone(), pregnancy));
                }
                (child.due_at <= self.tick).then_some((child.due_at, mother.organism_id()))
            })
            .collect();
        for (mut carrier, pregnancy) in repairs {
            carrier.set_pregnancy(Some(pregnancy))?;
            self.replace_organism_record_exact(carrier)?;
        }
        due.sort_unstable_by_key(|(at, id)| (at.raw(), id.raw()));
        let island = self.island_dressing_state().is_some();
        let mut remaining = vacancies;
        for (_, id) in due {
            if !island && remaining == 0 {
                break;
            }
            let mut mother = self.organism_registry.get(id).ok_or(ScaffoldContractError::InvalidId)?.clone();
            let body = self.entity(mother.world_entity_id()).ok_or(ScaffoldContractError::InvalidId)?;
            let position = body.position;
            // Moving a mother in the hand must not strand a child over water.
            if self.player_held_object() == Some(body.id)
                || self.terrain.as_ref().is_some_and(|t| !t.walkable(position.x, position.z))
            {
                continue;
            }
            let Some(habitat) = self.habitats.membership(id).map(|m| m.habitat_id) else {
                continue;
            };
            let child = mother.pregnancy().ok_or(ScaffoldContractError::InvalidId)?.clone();
            mother.set_pregnancy(None)?;
            self.replace_organism_record_exact(mother)?;
            let genome = std::sync::Arc::unwrap_or_clone(child.genome);
            if island {
                let ball = self.lay_island_egg(position, habitat, genome, Some(child.appearance), child.provision)?;
                self.inherit_clay_form(ball, id, child.father);
                if self.organism_registry.get(child.father).is_none()
                    && !self
                        .organism_registry
                        .iter()
                        .any(|other| other.pregnancy().is_some_and(|p| p.father == child.father))
                {
                    if let Some(dressing) = self.island_life.as_mut().and_then(|life| life.dressing.as_mut()) {
                        dressing.clay_forms.remove(&child.father.raw());
                    }
                }
            } else {
                // Gardens have live births. Only a delivered child needs a brain.
                remaining -= 1;
                let child_id = OrganismId(self.next_organism_id);
                let entity =
                    self.spawn_social_agent(&format!("organism-{}", child_id.raw()), child_id, position, 0.0)?;
                let phenotype = genome.express()?;
                let mut newborn = WorldOrganismRecord::newborn(child_id, entity, genome, phenotype, self.tick)
                    .map_err(map_organism_registry_error)?;
                newborn.birth_appearance = Some(child.appearance);
                newborn.fill_birth_reserves().map_err(map_organism_registry_error)?;
                self.register_organism_record(newborn)?;
                let mut habitats = self.habitats.clone();
                habitats
                    .register_creature(child_id, habitat, self.tick)
                    .map_err(|_| ScaffoldContractError::InvalidId)?;
                self.replace_habitat_authority(habitats).map_err(|_| ScaffoldContractError::InvalidId)?;
                self.validate_complete_organism_bindings(true)?;
            }
        }
        Ok(())
    }
}
