//! Covered physical surfaces. Inspecting the panel in reach exposes its
//! material to subsequent ordinary perception, for any nearby organism.
use super::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InspectionReveal {
    pub actor: OrganismId,
    pub tick: Tick,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InspectionPanel {
    pub schema_version: u16,
    pub covered_material: [f32; 3],
    pub inner_material: [f32; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reveal: Option<InspectionReveal>,
}

impl InspectionPanel {
    pub(crate) fn validate(
        &self,
        kind: WorldObjectKind,
        visible_material: [f32; 3],
    ) -> Result<(), ScaffoldContractError> {
        if self.schema_version != 1
            || kind != WorldObjectKind::ActivityToy
            || self
                .covered_material
                .into_iter()
                .chain(self.inner_material)
                .any(|v| !(0.0..=1.0).contains(&v))
            || visible_material
                != self
                    .reveal
                    .map_or(self.covered_material, |_| self.inner_material)
        {
            return Err(ScaffoldContractError::InvalidId);
        }
        if let Some(reveal) = self.reveal {
            reveal.actor.validate()?;
        }
        Ok(())
    }
}

impl HeadlessWorld {
    pub fn editor_cover_inspection_panel(
        &mut self,
        id: WorldEntityId,
        inner_material: [f32; 3],
    ) -> Result<(), ScaffoldContractError> {
        let object = self
            .objects
            .get_mut(&id.raw())
            .filter(|o| o.inspection_panel.is_none() && !o.consumed)
            .ok_or(ScaffoldContractError::InvalidId)?;
        let panel = InspectionPanel {
            schema_version: 1,
            covered_material: object.grounded_physical.material,
            inner_material,
            reveal: None,
        };
        panel.validate(object.kind, object.grounded_physical.material)?;
        object.inspection_panel = Some(panel);
        Ok(())
    }

    pub(super) fn reveal_inspection_panel(&mut self, id: WorldEntityId, actor: OrganismId) {
        let Some(object) = self.objects.get_mut(&id.raw()) else {
            return;
        };
        let Some(panel) = object
            .inspection_panel
            .as_mut()
            .filter(|p| p.reveal.is_none())
        else {
            return;
        };
        object.grounded_physical.material = panel.inner_material;
        panel.reveal = Some(InspectionReveal {
            actor,
            tick: self.tick,
        });
    }
}
