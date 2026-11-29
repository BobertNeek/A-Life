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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_reversal_preserves_perceived_identity_and_changes_real_ingestion() {
        let actor = OrganismId(1);
        let mut world = HeadlessScenarioBuilder::new(123)
            .agent("creature", actor, Vec3f::ZERO)
            .food("root", Vec3f::new(0.45, 0.0, 0.0), 0.4)
            .food("fruit", Vec3f::new(2.0, 0.0, 0.2), 0.4)
            .build()
            .unwrap();
        let root = world.entity_id("root").unwrap();
        let fruit = world.entity_id("fruit").unwrap();
        let before = world.entity(root).unwrap().clone();
        let changed = FoodConsequence {
            object: root,
            nutrition: 0.,
            ingestion_pain: 0.13,
        };
        assert!(world
            .editor_set_food_consequences(&[
                changed,
                FoodConsequence {
                    object: WorldEntityId(u64::MAX),
                    ..changed
                }
            ])
            .is_err());
        assert_eq!(world.entity(root).unwrap(), &before);
        world
            .editor_set_food_consequences(&[
                changed,
                FoodConsequence {
                    object: fruit,
                    nutrition: 0.45,
                    ingestion_pain: 0.0,
                },
            ])
            .unwrap();
        let after = world.entity(root).unwrap();
        assert_eq!(after.tracking_key, before.tracking_key);
        assert_eq!(after.grounded_physical, before.grounded_physical);
        assert_eq!(after.position, before.position);
        let bytes = serde_json::to_vec(&world.save_state()).unwrap();
        let mut reopened =
            HeadlessWorld::from_save_state(&serde_json::from_slice(&bytes).unwrap()).unwrap();
        let eat = HeadlessWorldCommand::eat(actor, root).unwrap();
        for life in [&mut world, &mut reopened] {
            life.apply_command(&eat).unwrap();
            let meal = life.apply_command(&eat).unwrap();
            assert_eq!(meal.body_event.nutrition, 0.);
            assert!(meal.body_event.damage > 0.0);
            assert!(life.entity(root).unwrap().consumed);
        }
    }
}
