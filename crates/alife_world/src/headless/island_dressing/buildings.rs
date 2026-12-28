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
        if let Some(hearth) = self
            .island_dressing_state()
            .and_then(|s| s.village.as_deref())
            .and_then(|v| v.pieces.values().find(|p| p.kind == "hearth_pavilion").map(Piece::hearth))
        {
            return hearth;
        }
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
        let village_target = if let Some(v) = state.village.as_deref() {
            let (&id, piece) = v
                .pieces
                .iter()
                .find(|(id, p)| p.kind == building.asset() && !v.forming.contains_key(id))
                .ok_or(ScaffoldContractError::InvalidId)?;
            let mut moved = piece.clone();
            moved.x = x;
            moved.z = z;
            moved.yaw = 0.;
            if self.overlaps_orchard(&moved)
                || v.pieces.iter().any(|(&other_id, other)| other_id != id && !other.plant() && moved.overlaps(other))
            {
                return Err(deny);
            }
            Some((id, moved))
        } else {
            let site = building.site();
            let moved = Piece { kind: site.kind.clone(), x, z, yaw: 0., scale: site.scale, born: 0 };
            if self.overlaps_orchard(&moved)
                || Building::ALL
                    .into_iter()
                    .any(|other| other != building && overlaps(self.building_position(other), other.radius()))
            {
                return Err(deny);
            }
            None
        };
        let label = if let Some((id, ref moved)) = village_target {
            super::village::piece_label(id, moved)
        } else if building == Building::Pavilion {
            "island-landmark-pavilion_hearth".to_owned()
        } else {
            building.site().id.clone()
        };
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
        if let Some(id) = physical {
            let [px, pz] = if building == Building::Pavilion { [x, z - 2.01] } else { [x, z] };
            self.place_stationary(id, Vec3f::new(px, h, pz))?;
            if let Some(c) = self.dressing_mut().care.get_mut(&id.raw()) {
                c.yaw = 0.;
            }
        } else if building == Building::Pavilion || building.site().care().is_some() {
            return Err(ScaffoldContractError::InvalidId);
        }
        if building == Building::Pavilion {
            at.y -= 0.1
        }
        self.dressing_mut().buildings.insert(building, at);
        if let Some((id, moved)) = village_target {
            if let Some(v) = self.dressing_mut().village.as_mut() {
                let v = std::sync::Arc::make_mut(v);
                v.pieces.insert(id, moved);
                v.revision = v.revision.wrapping_add(1);
            }
        }
        if building == Building::Pavilion {
            let shelters: Vec<_> = self
                .island_life
                .as_ref()
                .unwrap()
                .bodies
                .iter()
                .map(|(&id, b)| (id, self.village_shelter(b.last_position)))
                .collect();
            for (id, shelter) in shelters {
                self.island_life.as_mut().unwrap().bodies.get_mut(&id).unwrap().shelter = shelter;
            }
        }
        Ok(())
    }
}
