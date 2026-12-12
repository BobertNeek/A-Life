use super::*;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThermalShelterSpec {
    source: String,
    shelter: String,
}

#[derive(Clone, Copy)]
pub(super) struct ThermalShelter {
    source: WorldEntityId,
    shelter: WorldEntityId,
}

impl ThermalShelter {
    pub(super) fn resolve(
        spec: &ThermalShelterSpec,
        resolver: &RoomTargetResolver,
    ) -> Result<Self> {
        Ok(Self {
            source: resolver.resolve(&spec.source)?,
            shelter: resolver.resolve(&spec.shelter)?,
        })
    }

    pub(super) fn apply(self, room: &mut WorkbenchRoom) -> Result<f32> {
        if !room.alive() {
            return Ok(0.0);
        }
        let world = &mut room.world;
        let contacts = world
            .sensory_report(room.actor, world.tick())
            .map_err(Error::request)?
            .contact_entities;
        if !contacts.contains(&self.shelter) || contacts.contains(&self.source) {
            return Ok(0.0);
        }
        let (Some(source), Some(shelter), Some(record)) = (
            world.entity(self.source),
            world.entity(self.shelter),
            world.organism_registry().get(room.actor),
        ) else {
            return Ok(0.0);
        };
        let stress = record.biochemistry().homeostasis.drives.temperature_stress;
        let source_temp = source.grounded_physical.surface_temperature;
        let shelter_temp = shelter.grounded_physical.surface_temperature;
        // A cooler shelter helps after heat exposure; cold needs a warmer surface.
        let contrast = ((source_temp - shelter_temp) * source_temp.signum()).clamp(0.0, 1.0);
        let relief = stress.min(0.05 * contrast / alife_core::WORLD_TICKS_PER_SECOND as f32);
        if relief <= 0.0 || source_temp.abs() <= 0.25 {
            return Ok(0.0);
        }
        let new_stress = stress - relief;
        world
            .apply_organism_chemical_overrides(
                room.actor,
                &alife_core::ChemicalOverrides {
                    temperature_stress: Some(new_stress),
                    ..Default::default()
                },
            )
            .map_err(Error::request)?;
        Ok(stress - new_stress)
    }
}
