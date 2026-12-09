//! Authoring change for grown food. The eater still receives the consequence
//! from the ordinary ingest action and its normal biochemistry transaction.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoodConsequence {
    pub object: WorldEntityId,
    pub nutrition: f32,
    pub ingestion_pain: f32,
}

impl HeadlessWorld {
    /// Set the amount of repair substrate in an edible object. The dose is
    /// released only by ordinary same-target ingestion.
    pub fn editor_set_food_repair(
        &mut self,
        object: WorldEntityId,
        dose: f32,
    ) -> Result<(), ScaffoldContractError> {
        validate_food_repair(WorldObjectKind::Food, dose)?;
        let food = self
            .objects
            .get_mut(&object.raw())
            .filter(|o| o.kind == WorldObjectKind::Food)
            .ok_or(ScaffoldContractError::InvalidId)?;
        food.ingested_repair_v1 = dose;
        Ok(())
    }

    /// Change the edible contents of existing props without replacing their
    /// handles or appearance. Regrowth retains the changed contents. A batch
    /// with an invalid item leaves the entire world untouched.
    pub fn editor_set_food_consequences(
        &mut self,
        changes: &[FoodConsequence],
    ) -> Result<(), ScaffoldContractError> {
        if changes.is_empty() || changes.len() > 16 {
            return Err(ScaffoldContractError::ScalarOutOfRange);
        }
        let mut seen = BTreeSet::new();
        for change in changes {
            change.object.validate()?;
            if !seen.insert(change.object.raw())
                || self
                    .entity(change.object)
                    .is_none_or(|o| o.kind != WorldObjectKind::Food)
                || !(0.0..=1.0).contains(&change.nutrition)
                || !(0.0..=1.0).contains(&change.ingestion_pain)
            {
                return Err(ScaffoldContractError::InvalidId);
            }
        }
        for change in changes {
            let object = self
                .objects
                .get_mut(&change.object.raw())
                .expect("validated food");
            object.nutrition = change.nutrition;
            object.hazard_pain = change.ingestion_pain;
            if let Some(resource) = self.ecology.resource_by_object_mut(change.object) {
                resource.base_nutrition = change.nutrition;
            }
        }
        self.rebuild_ecology_metrics();
        Ok(())
    }
}

pub(crate) fn validate_food_repair(
    kind: WorldObjectKind,
    dose: f32,
) -> Result<(), ScaffoldContractError> {
    if !(0.0..=0.25).contains(&dose) || (dose > 0.0 && kind != WorldObjectKind::Food) {
        return Err(ScaffoldContractError::ScalarOutOfRange);
    }
    Ok(())
}
