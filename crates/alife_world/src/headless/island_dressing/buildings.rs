use super::*;
use crate::sanctuary::Building;

// The basket's pear, root and seed and the orchard's pear all spawn with this radius.
pub(super) const OFFER_RADIUS: f32 = 0.5;

impl Piece {
    fn pavilion_blocks_offer(&self, start: Vec3f, end: Vec3f, body: f32, radius: f32) -> bool {
        let (s, c) = self.yaw.sin_cos();
        let local = |at: Vec3f| {
            let (x, z) = (at.x - self.x, at.z - self.z);
            Vec3f::new(x * c - z * s, 0., x * s + z * c)
        };
        let (a, b) = (local(start), local(end));
        let k = self.scale;
        for side in [-1., 1.] {
            // hearth_pavilion.glb Frame_Timber below 1 m: |x|=2.8455..3.3945,
            // z=-1.735..0.840. Check the gift disk and the walk to it separately.
            let x = side * 3.12 * k;
            let z = -0.4475 * k;
            let (w, h) = (0.2745 * k, 1.2875 * k);
            let (ax, az) = (a.x - x, a.z - z);
            let (bx, bz) = (b.x - x, b.z - z);
            if (bx.abs() - w).max(0.).hypot((bz.abs() - h).max(0.)) < radius {
                return true;
            }
            // Allow escape from an old overlap. Inside the bench, leave by
            // a nearest face. Outside, use the normal to the nearest edge or corner.
            let (dx, dz) = (bx - ax, bz - az);
            let outward = |x: f32, z: f32| (x - x.clamp(-w, w)) * dx + (z - z.clamp(-h, h)) * dz;
            let leaving = if ax.abs() <= w && az.abs() <= h {
                (w - ax.abs() <= h - az.abs() && ax * dx >= 0.) || (h - az.abs() <= w - ax.abs() && az * dz >= 0.)
            } else {
                outward(ax, az) >= 0.
            };
            // Only an interior minimum needs the line test. Project the bench
            // and the walking radius onto the normal (-dz, dx).
            if !leaving
                && outward(bx, bz) > 0.
                && (ax * dz - az * dx).abs() <= w * dz.abs() + h * dx.abs() + body * dx.hypot(dz)
            {
                return true;
            }
            // The four low RiverShingle/Granite plinths extend up to 0.619 m from their posts.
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
    /// Room for a creature-directed basket or harvested pear. Explicit ground
    /// aims and ordinary movement keep their own rules.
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

    /// Feet follow the terrain. Test only the masonry in XZ, leaving the open
    /// pavilion floor, the hearth's heat source and the Kiln's clay socket intact.
    /// Transform to a unit circle so movement retains the ordinary swept entry
    /// and overlap escape rules, while air carries can test just the landing.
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
        fn kilns(state: &IslandDressingState) -> impl Iterator<Item = (u64, f32)> + '_ {
            state
                .care
                .iter()
                .filter_map(|(&id, care)| (care.kind == IslandCareKind::Incubator).then_some((id, care.scale)))
        }
        fn hearths(village: &Village) -> impl Iterator<Item = (u64, &Piece)> {
            village.pieces.iter().filter_map(|(&id, p)| {
                (p.kind == "hearth_pavilion" && !village.forming.contains_key(&id)).then_some((id, p))
            })
        }

        let state = self.island_dressing_state()?;
        let Some(cache) = cache else {
            return self.masonry_hit_from(start, end, radius, hit, kilns(state), hearths(&self.village_snapshot()));
        };
        // A batch without a sweep never walks the village. In particular,
        // reconstruct a legacy village without a saved layout at most once.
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
        // The finished Kiln is rendered from the live care token. Its stone
        // base reaches 0.659 m and the door jambs reach 0.737 m at unit scale.
        let kilns = kilns.filter_map(|(id, scale)| {
            let o = self.entity(WorldEntityId(id))?;
            if o.consumed || o.carried_by.is_some() || self.player_held_object() == Some(o.id) {
                return None;
            }
            let r = 0.74 * scale + radius;
            let local = |at: Vec3f| Vec3f::new((at.x - o.position.x) / r, 0., (at.z - o.position.z) / r);
            hit(local(start), local(end)).map(|t| (t, o.id))
        });
        // The hearth stones span x=-1.38..1.32, z=-1.24..0.52 about the
        // coals. Fit the low masonry, excluding the roof, in pavilion space.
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

#[cfg(test)]
mod tests {
    use super::*;

    fn island() -> HeadlessWorld {
        let mut world = HeadlessWorld::new(26);
        world.enable_island_v2_for_new_game().unwrap();
        world
    }

    fn sweep(batch: &HeadlessMotorBatch<'_>, start: Vec3f, end: Vec3f, radius: f32) -> Option<WorldEntityId> {
        assert_eq!(
            batch.first_motion_blocker_with_radius_cached(start, end, radius, Some(&batch.cache)),
            batch.first_motion_blocker_with_radius(start, end, radius)
        );
        assert!(batch.cache.masonry.get().is_some());
        let hit = |a, b| motion_sphere_entry(a, b, Vec3f::ZERO, 1.);
        let cached = batch.masonry_hit_cached(start, end, radius, Some(&batch.cache), hit);
        let direct = batch.masonry_hit(start, end, radius, hit);
        let bits = |(t, id): (f64, WorldEntityId)| (t.to_bits(), id);
        assert_eq!(cached.map(bits), direct.map(bits));
        cached.map(|(_, id)| id)
    }

    #[test]
    fn motor_masonry_rebuilds_after_shaping_and_handles_legacy_layout() {
        let mut world = island();
        let fire = world.entity_id("island-landmark-pavilion_hearth").unwrap();
        let v = world.village_snapshot();
        let (&id, pavilion) = v.pieces.iter().find(|(_, p)| p.kind == "hearth_pavilion").unwrap();
        let check = |world: &mut HeadlessWorld, expected: Option<WorldEntityId>| {
            let batch = world.begin_registered_motor_batch().unwrap();
            assert!(batch.cache.masonry.get().is_none());
            let a = Vec3f::new(93.36, 0., 182.99);
            let b = Vec3f::new(94.139, 0., 182.99);
            assert_eq!(sweep(&batch, a, b, batch.locomotion_body_radius()), expected);
            let fixtures = batch.cache.masonry.get().unwrap();
            assert_eq!(fixtures.hearths.len(), expected.is_some() as usize);
            assert_eq!(fixtures.kilns.len(), 1);
            for radius in [0., 0.25, 0.5] {
                let _ = sweep(&batch, b, a, radius);
            }
        };
        check(&mut world, Some(fire));
        let mut legacy = world.clone();
        legacy.dressing_mut().village = None;
        check(&mut legacy, Some(fire));

        world
            .shape_island(Shape::Grow {
                kind: "hearth_oak".into(),
                center: [110.5, 83.5],
                radius: 6.,
                density: 1.,
                erase: false,
            })
            .unwrap();
        assert!(world.village_snapshot().pieces.values().any(Piece::tree));
        world.shape_island(Shape::Remove(id)).unwrap();
        check(&mut world, None);
        world.shape_island(Shape::Place(pavilion.clone(), None)).unwrap();
        let replacement = world.village_snapshot().latest();
        check(&mut world, None);
        world.advance_shaping(3., Some(replacement), None).unwrap();
        let new_fire = world.entity_id(&format!("village-{replacement}")).unwrap();
        check(&mut world, Some(new_fire));
    }

    #[test]
    fn motor_masonry_rereads_live_objects_and_breaks_ties_by_id() {
        let mut world = island();
        let kiln = world.entity_id(&Building::Kiln.site().id).unwrap();
        let fire = world.entity_id("island-landmark-pavilion_hearth").unwrap();
        let center = world.entity(kiln).unwrap().position;
        let coals = world.entity(fire).unwrap().position;
        let batch = world.begin_registered_motor_batch().unwrap();
        let at = |x: f32| Vec3f::new(center.x + x, center.y, center.z);
        assert_eq!(sweep(&batch, at(-1.2), at(1.2), 0.1), Some(kiln));
        assert_eq!(sweep(&batch, at(0.1), at(1.2), 0.1), None);

        // Inject even normally nonportable states to exercise each live filter
        // without changing the production rules for picking up a kiln.
        batch.world.objects.get_mut(&kiln.raw()).unwrap().carried_by = Some(OrganismId(1));
        assert_eq!(sweep(&batch, center, center, 0.), None);
        batch.world.objects.get_mut(&kiln.raw()).unwrap().carried_by = None;
        batch.world.player_hold = Some(player_hand::PlayerHold { object_id: kiln, last_ground: center });
        assert_eq!(sweep(&batch, center, center, 0.), None);
        batch.world.player_hold = None;
        batch.world.objects.get_mut(&kiln.raw()).unwrap().position = coals;
        assert_eq!(sweep(&batch, center, center, 0.), None);
        let first = if kiln.raw() < fire.raw() { kiln } else { fire };
        assert_eq!(sweep(&batch, coals, coals, 0.), Some(first));
        assert_eq!(batch.first_motion_blocker_with_radius_cached(coals, coals, 0., Some(&batch.cache)), Some(first));
        batch.world.objects.get_mut(&kiln.raw()).unwrap().consumed = true;
        assert_eq!(sweep(&batch, coals, coals, 0.), Some(fire));
        batch.world.objects.get_mut(&fire.raw()).unwrap().consumed = true;
        assert_eq!(sweep(&batch, coals, coals, 0.), None);
    }
}
