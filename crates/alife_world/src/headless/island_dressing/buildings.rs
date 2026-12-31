use super::*;
use crate::sanctuary::Building;
use alife_core::ContractError::InvalidId;

pub(super) const OFFER_RADIUS: f32 = 0.5;

impl Piece {
    fn pavilion_blocks_offer(&self, start: Vec3f, end: Vec3f, body: f32, radius: f32) -> bool {
        let (s, c) = self.yaw.sin_cos();
        let local = |at: Vec3f| {
            let (x, z) = (at.x - self.x, at.z - self.z);
            Vec3f::new(x * c - z * s, 0., x * s + z * c)
        };
        let (a, b, k) = (local(start), local(end), self.scale);
        let (w, h) = (0.2745 * k, 1.2875 * k);
        for side in [-1., 1.] {
            let (ax, az) = (a.x - side * 3.12 * k, a.z + 0.4475 * k);
            let (bx, bz) = (b.x - side * 3.12 * k, b.z + 0.4475 * k);
            if (bx.abs() - w).max(0.).hypot((bz.abs() - h).max(0.)) < radius {
                return true;
            }
            let (dx, dz) = (bx - ax, bz - az);
            let outward = |x: f32, z: f32| (x - x.clamp(-w, w)) * dx + (z - z.clamp(-h, h)) * dz;
            let leaving = if ax.abs() <= w && az.abs() <= h {
                (w - ax.abs() <= h - az.abs() && ax * dx >= 0.) || (h - az.abs() <= w - ax.abs() && az * dz >= 0.)
            } else {
                outward(ax, az) >= 0.
            };
            if !leaving
                && outward(bx, bz) > 0.
                && (ax * dz - az * dx).abs() <= w * dz.abs() + h * dx.abs() + body * dx.hypot(dz)
            {
                return true;
            }
            for row in [-1., 1.] {
                let center = Vec3f::new(side * 3.45 * k, 0., row * 2.84 * k);
                if (b.x - center.x).hypot(b.z - center.z) < 0.62 * k + radius
                    || motion_sphere_entry(a, b, center, 0.62 * k + body).is_some()
                {
                    return true;
                }
            }
        }
        false
    }
}

impl HeadlessWorld {
    pub fn food_offer_clears_fixtures(&self, start: Vec3f, end: Vec3f) -> bool {
        self.offer_clears_fixtures(start, end, OFFER_RADIUS)
    }

    pub(in crate::headless) fn offer_clears_fixtures(&self, start: Vec3f, end: Vec3f, radius: f32) -> bool {
        if self.island_dressing_state().is_none() {
            return true;
        }
        let village = self.village_snapshot();
        !village.pieces.iter().any(|(id, p)| match p.kind.as_str() {
            "hearth_pavilion" => {
                !village.forming.contains_key(id)
                    && p.pavilion_blocks_offer(start, end, self.locomotion_body_radius(), radius)
            }
            "wooden_bridge" | "stepping_stones" => false,
            _ => !p.plant() && p.distance(end.x, end.z) < radius,
        })
    }

    pub(in crate::headless) fn masonry_hit(
        &self,
        start: Vec3f,
        end: Vec3f,
        radius: f32,
        hit: impl Fn(Vec3f, Vec3f) -> Option<f64>,
    ) -> Option<(f64, WorldEntityId)> {
        self.masonry_hit_cached(start, end, radius, None, hit)
    }

    pub(in crate::headless) fn masonry_hit_cached(
        &self,
        start: Vec3f,
        end: Vec3f,
        radius: f32,
        cache: Option<&HeadlessMotorCache>,
        hit: impl Fn(Vec3f, Vec3f) -> Option<f64>,
    ) -> Option<(f64, WorldEntityId)> {
        fn kilns(s: &IslandDressingState) -> impl Iterator<Item = (u64, f32)> + '_ {
            s.care.iter().filter_map(|(&id, c)| (c.kind == IslandCareKind::Incubator).then_some((id, c.scale)))
        }
        fn hearths(v: &Village) -> impl Iterator<Item = (u64, &Piece)> {
            v.pieces
                .iter()
                .filter_map(|(&id, p)| (p.kind == "hearth_pavilion" && !v.forming.contains_key(&id)).then_some((id, p)))
        }
        let state = self.island_dressing_state()?;
        let Some(cache) = cache else {
            return self.masonry_hit_from(start, end, radius, hit, kilns(state), hearths(&self.village_snapshot()));
        };
        let fixtures = cache.masonry.get_or_init(|| MotorMasonry {
            kilns: kilns(state).collect(),
            hearths: hearths(&self.village_snapshot()).map(|(id, p)| (id, p.clone())).collect(),
        });
        self.masonry_hit_from(
            start,
            end,
            radius,
            hit,
            fixtures.kilns.iter().copied(),
            fixtures.hearths.iter().map(|(id, p)| (*id, p)),
        )
    }

    fn masonry_hit_from<'a>(
        &self,
        start: Vec3f,
        end: Vec3f,
        radius: f32,
        hit: impl Fn(Vec3f, Vec3f) -> Option<f64>,
        kilns: impl Iterator<Item = (u64, f32)>,
        hearths: impl Iterator<Item = (u64, &'a Piece)>,
    ) -> Option<(f64, WorldEntityId)> {
        let kilns = kilns.filter_map(|(id, scale)| {
            let o = self.entity(WorldEntityId(id))?;
            if o.consumed || o.carried_by.is_some() || self.player_held_object() == Some(o.id) {
                return None;
            }
            let r = 0.74 * scale + radius;
            let local = |at: Vec3f| Vec3f::new((at.x - o.position.x) / r, 0., (at.z - o.position.z) / r);
            hit(local(start), local(end)).map(|t| (t, o.id))
        });
        let hearths = hearths.filter_map(|(id, p)| {
            let (s, c) = p.yaw.sin_cos();
            let local = |at: Vec3f| {
                let (x, z) = (at.x - p.x, at.z - p.z);
                Vec3f::new(
                    (x * c - z * s) / (1.50 * p.scale + radius),
                    0.,
                    (x * s + z * c + 2.36 * p.scale) / (1.05 * p.scale + radius),
                )
            };
            let entry = hit(local(start), local(end))?;
            let o = self.entity(self.entity_id(&super::village::piece_label(id, p))?)?;
            (!o.consumed).then_some((entry, o.id))
        });
        kilns.chain(hearths).min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.raw().cmp(&b.1.raw())))
    }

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

    pub fn move_building(&mut self, building: Building, x: f32, z: f32) -> alife_core::ContractResult<()> {
        let deny = ContractError::InvalidActionDecision;
        let state = self.island_dressing_state().ok_or(InvalidId)?;
        let terrain = self.terrain().ok_or(InvalidId)?;
        if !x.is_finite() || !z.is_finite() || self.player_held_object().is_some() || state.editing_ball.is_some() {
            return Err(deny);
        }
        let h = terrain.surface().height(x, z).ok_or(InvalidId)?;
        let (r, mut at) = (building.radius(), Vec3f::new(x, h, z));
        for dx in [-r, 0., r] {
            for dz in [-r, 0., r] {
                bail_if!(
                    !terrain.walkable(x + dx, z + dz)
                        || self.island_water_at(x + dx, z + dz).is_some()
                        || terrain.surface().height(x + dx, z + dz).is_none_or(|y| (y - h).abs() > 0.48),
                    deny
                );
            }
        }
        let overlaps = |p: Vec3f, b: f32| (p.x - x).powi(2) + (p.z - z).powi(2) < (r + b).powi(2);
        let village_target = if let Some(v) = state.village.as_deref() {
            let (&id, piece) = v
                .pieces
                .iter()
                .find(|(id, p)| p.kind == building.asset() && !v.forming.contains_key(id))
                .ok_or(InvalidId)?;
            let moved = Piece { x, z, yaw: 0., ..piece.clone() };
            bail_if!(
                self.overlaps_orchard(&moved)
                    || v.pieces.iter().any(|(&oid, o)| oid != id && !o.plant() && moved.overlaps(o)),
                deny
            );
            Some((id, moved))
        } else {
            let site = building.site();
            let moved = Piece { kind: site.kind.clone(), x, z, yaw: 0., scale: site.scale, born: 0 };
            bail_if!(
                self.overlaps_orchard(&moved)
                    || Building::ALL
                        .into_iter()
                        .any(|o| o != building && overlaps(self.building_position(o), o.radius())),
                deny
            );
            None
        };
        let label = match &village_target {
            Some((id, moved)) => super::village::piece_label(*id, moved),
            None if building == Building::Pavilion => "island-landmark-pavilion_hearth".to_owned(),
            None => building.site().id.clone(),
        };
        let physical = self.objects.values().find(|o| o.label == label).map(|o| o.id);
        bail_if!(
            self.objects.values().any(|o| {
                Some(o.id) != physical
                    && !o.consumed
                    && (matches!(o.kind, WorldObjectKind::Obstacle | WorldObjectKind::Hazard | WorldObjectKind::Agent)
                        || state.eggs.contains_key(&o.id.raw()))
                    && overlaps(o.position, o.radius)
            }),
            deny
        );
        if let Some(id) = physical {
            let [px, pz] = if building == Building::Pavilion { [x, z - 2.01] } else { [x, z] };
            self.place_stationary(id, Vec3f::new(px, h, pz))?;
            if let Some(c) = self.dressing_mut().care.get_mut(&id.raw()) {
                c.yaw = 0.;
            }
        } else if building == Building::Pavilion || building.site().care().is_some() {
            return Err(InvalidId);
        }
        if building == Building::Pavilion {
            at.y -= 0.1;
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
