use super::*;
use crate::sanctuary::Building;

impl HeadlessWorld {
    pub fn building_position(&self, building: Building) -> Vec3f {
        self.island_dressing_state()
            .and_then(|s| s.buildings.get(&building))
            .copied()
            .unwrap_or_else(|| building.site().at())
    }
    pub fn pavilion_xz(&self) -> [f32; 2] {
        self.island_dressing_state()
            .and_then(|s| s.buildings.get(&Building::Pavilion))
            .map_or(crate::sanctuary::PAVILION_XZ, |p| [p.x, p.z])
    }
    pub(in crate::headless) fn hearth_xz(&self) -> [f32; 2] {
        let [x, z] = self.pavilion_xz();
        [x, z - 2.01]
    }

    pub fn move_building(&mut self, building: Building, x: f32, z: f32) -> Result<(), ScaffoldContractError> {
        let deny = ScaffoldContractError::InvalidActionDecision;
        let state = self.island_dressing_state().ok_or(ScaffoldContractError::InvalidId)?;
        let terrain = self.terrain().ok_or(ScaffoldContractError::InvalidId)?;
        if !x.is_finite() || !z.is_finite() || self.player_held_object().is_some() || state.editing_ball.is_some() {
            return Err(deny);
        }
        let h = terrain.surface().height(x, z).ok_or(ScaffoldContractError::InvalidId)?;
        let r = building.radius();
        let mut at = Vec3f::new(x, h, z);
        for dx in [-r, 0., r] {
            for dz in [-r, 0., r] {
                if !terrain.walkable(x + dx, z + dz)
                    || self.island_water_at(x + dx, z + dz).is_some()
                    || terrain.surface().height(x + dx, z + dz).is_none_or(|y| (y - h).abs() > 0.48)
                {
                    return Err(deny);
                }
            }
        }
        let overlaps = |p: Vec3f, b: f32| (p.x - x).powi(2) + (p.z - z).powi(2) < (r + b).powi(2);
        if Building::ALL
            .into_iter()
            .any(|other| other != building && overlaps(self.building_position(other), other.radius()))
        {
            return Err(deny);
        }
        let label =
            if building == Building::Pavilion { "island-landmark-pavilion_hearth" } else { &building.site().id };
        let physical = self.objects.values().find(|o| o.label == label).map(|o| o.id);
        if self.objects.values().any(|o| {
            Some(o.id) != physical
                && !o.consumed
                && (matches!(o.kind, WorldObjectKind::Obstacle | WorldObjectKind::Hazard | WorldObjectKind::Agent)
                    || state.eggs.contains_key(&o.id.raw()))
                && overlaps(o.position, o.radius)
        }) {
            return Err(deny);
        }
        if building == Building::Pavilion || building.site().care().is_some() {
            let id = physical.ok_or(ScaffoldContractError::InvalidId)?;
            let dz = if building == Building::Pavilion { -2.01 } else { 0. };
            self.editor_move_object(id, Vec3f::new(x, h, z + dz))?;
        }
        if building == Building::Pavilion {
            at.y -= 0.1
        }
        self.dressing_mut().buildings.insert(building, at);
        if building == Building::Pavilion {
            for body in self.island_life.as_mut().unwrap().bodies.values_mut() {
                body.shelter = super::super::island_life::shelter_at(body.last_position, [x, z]);
            }
        }
        Ok(())
    }
}
