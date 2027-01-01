//! Island artwork is shared across world snapshots and excluded from organism semantics.
use super::*;
use crate::island_dressing::CLAY_BALL_RADIUS;
use alife_core::ContractError::InvalidId;
use alife_core::ContractResult;
use ferracotta_core::{genetics::crossover_family, CreatureBlueprint};
use std::sync::Arc;

const STUDIO_BALL_REACH: f32 = 0.45;

impl Piece {
    pub const WHEEL_RADIUS: f32 = 0.72;
    pub fn accepts_studio_ball(&self, x: f32, z: f32) -> bool {
        let [cx, cz] = self.studio_wheel();
        self.kind == "studio"
            && (self.distance(x, z) <= STUDIO_BALL_REACH || (x - cx).hypot(z - cz) <= Self::WHEEL_RADIUS)
    }
}

fn blend(a: &CreatureBlueprint, b: &CreatureBlueprint, seed: u64) -> CreatureBlueprint {
    let mut child = crossover_family(a, b, seed, Default::default());
    if a.name == "Kilnkin" && b.name == "Kilnkin" {
        child.name = a.name.clone();
    }
    child
}
fn mix_studio_seed(mut seed: u64) -> u64 {
    seed = (seed ^ (seed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    seed = (seed ^ (seed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (seed ^ (seed >> 31)).max(1)
}
fn bind_studio_foundation(
    mut genome: alife_core::CreatureGenome,
    template: &alife_core::CreatureGenome,
) -> ContractResult<alife_core::CreatureGenome> {
    if let Some(asset) = &template.n2048_foundation_candidate {
        genome = genome.with_n2048_foundation_candidate(asset.clone())?;
        genome.n2048_sensor_layout_seed = template.n2048_sensor_layout_seed;
        crate::new_game::inherit_brain_loci(&mut genome, template);
        genome = genome.bind_newborn_foundation()?;
    }
    Ok(genome)
}

impl HeadlessWorld {
    pub fn seed_clay_forms(&mut self, families: &[Arc<CreatureBlueprint>]) {
        let Some(state) = self.island_dressing_state() else { return };
        if families.is_empty() || !state.clay_forms.is_empty() || families.iter().any(|f| f.validate().is_err()) {
            return;
        }
        let forms = self
            .organism_registry
            .iter()
            .map(|o| {
                let index = o.birth_appearance().map_or(0, |a| usize::from(a.species_archetype));
                (o.organism_id().raw(), families[index % families.len()].clone())
            })
            .collect();
        self.dressing_mut().clay_forms = forms;
    }

    pub(in crate::headless) fn inherit_clay_form(&mut self, id: WorldEntityId, mother: OrganismId, father: OrganismId) {
        let forms = &self.island_dressing_state().unwrap().clay_forms;
        let form = match (forms.get(&mother.raw()), forms.get(&father.raw())) {
            (Some(a), Some(b)) => Arc::new(blend(a, b, self.seed ^ id.raw().rotate_left(23))),
            (Some(one), None) | (None, Some(one)) => one.clone(),
            _ => return,
        };
        self.dressing_mut().eggs.get_mut(&id.raw()).unwrap().form = Some(form);
    }

    fn eligible_clay_ball(&self, id: WorldEntityId) -> Option<&WorldObject> {
        let state = self.island_dressing_state()?;
        if !state.eggs.contains_key(&id.raw()) || self.player_held_object() == Some(id) {
            return None;
        }
        self.entity(id).filter(|body| !body.consumed && body.carried_by.is_none())
    }

    pub fn ball_at_kiln(&self, id: WorldEntityId) -> bool {
        self.eligible_clay_ball(id)
            .is_some_and(|body| self.island_care_at(body.position, IslandCareKind::Incubator, 1.2).is_some())
    }

    pub fn ball_at_studio(&self, id: WorldEntityId) -> bool {
        let Some(body) = self.eligible_clay_ball(id) else { return false };
        let v = self.village_snapshot();
        v.pieces.iter().any(|(piece_id, p)| {
            p.kind == "studio"
                && !v.forming.contains_key(piece_id)
                && p.accepts_studio_ball(body.position.x, body.position.z)
        })
    }

    fn ball_at_clay_station(&self, id: WorldEntityId) -> bool {
        self.ball_at_kiln(id) || self.ball_at_studio(id)
    }

    fn station_ball_spot(
        &self,
        v: &Village,
        piece: &Piece,
        station_xz: [f32; 2],
        ball_id: Option<WorldEntityId>,
        ball_radius: f32,
        kiln_id: Option<WorldEntityId>,
    ) -> Option<Vec3f> {
        let terrain = self.terrain()?;
        let surface = terrain.surface();
        let valid_site = |x: f32, z: f32| -> Option<Vec3f> {
            if !x.is_finite()
                || !z.is_finite()
                || x.abs() >= 449.
                || z.abs() >= 449.
                || !terrain.walkable(x, z)
                || surface.bed_height(x, z).is_none_or(|h| h <= 0.)
                || crate::island_climate::water_at(terrain, x, z).is_some()
                || surface.obstacle_at(x, z, 0.2)
            {
                return None;
            }
            let pos = Vec3f::new(x, surface.height(x, z)?, z);
            let blocked = self.objects.values().any(|o| {
                Some(o.id) != ball_id
                    && Some(o.id) != kiln_id
                    && !o.consumed
                    && matches!(o.kind, WorldObjectKind::Obstacle | WorldObjectKind::Hazard)
                    && (o.position.x - x).hypot(o.position.z - z) < o.radius + ball_radius
            });
            if blocked {
                return None;
            }
            if let Some(id) = kiln_id {
                if distance(pos, self.entity(id)?.position) >= 1.15 {
                    return None;
                }
            } else if !piece.accepts_studio_ball(x, z)
                || v.pieces.values().any(|p| !p.plant() && p.distance(x, z) < ball_radius)
                || self.island_care_at(pos, IslandCareKind::Incubator, 1.2).is_some()
            {
                return None;
            }
            Some(pos)
        };
        let clear_of_loose = |x: f32, z: f32| {
            !self.objects.values().any(|o| {
                Some(o.id) != ball_id
                    && Some(o.id) != kiln_id
                    && !o.consumed
                    && o.carried_by.is_none()
                    && Some(o.id) != self.player_held_object()
                    && (o.position.x - x).hypot(o.position.z - z) < o.radius + ball_radius
            })
        };
        if kiln_id.is_none() {
            let [x, z] = piece.studio_wheel();
            if let Some(pos) = valid_site(x, z).filter(|_| clear_of_loose(x, z)) {
                return Some(pos);
            }
            let ([w, d], (sin, cos)) = (piece.extent(), piece.yaw.sin_cos());
            let (gap, spacing) = ((STUDIO_BALL_REACH + ball_radius) * 0.5, 2. * ball_radius + 0.08);
            for (half, edge, side) in
                [(w, d + gap, false), (w, -d - gap, false), (d, w + gap, true), (d, -w - gap, true)]
            {
                let offsets = (1..=(half / spacing) as usize).flat_map(|i| {
                    let delta = i as f32 * spacing;
                    [-delta, delta]
                });
                for along in std::iter::once(0.).chain(offsets) {
                    let (u, v) = if side { (edge, along) } else { (along, edge) };
                    let (x, z) = (piece.x + u * cos + v * sin, piece.z - u * sin + v * cos);
                    if let Some(pos) = valid_site(x, z).filter(|_| clear_of_loose(x, z)) {
                        return Some(pos);
                    }
                }
            }
            return None;
        }
        let avoids_flush_studio = |x: f32, z: f32| {
            !v.pieces
                .iter()
                .any(|(pid, p)| p.kind == "studio" && !v.forming.contains_key(pid) && p.accepts_studio_ball(x, z))
        };
        let try_kiln_spot =
            |x, z| valid_site(x, z).filter(|p| avoids_flush_studio(p.x, p.z) && clear_of_loose(p.x, p.z));
        if let Some(pos) = try_kiln_spot(station_xz[0], station_xz[1]) {
            return Some(pos);
        }
        for radius in [0.62, 0.98] {
            for step in 0..8 {
                let angle = piece.yaw + step as f32 * std::f32::consts::FRAC_PI_4;
                if let Some(pos) =
                    try_kiln_spot(station_xz[0] + radius * angle.cos(), station_xz[1] + radius * angle.sin())
                {
                    return Some(pos);
                }
            }
        }
        None
    }

    pub fn dock_held_clay(&mut self, id: WorldEntityId, piece: u64) -> bool {
        if self.player_held_object() != Some(id)
            || !self
                .island_dressing_state()
                .and_then(|s| s.eggs.get(&id.raw()))
                .is_some_and(|e| e.hatch_at != Tick::ZERO)
        {
            return false;
        }
        let held = self.player_hold.take();
        if self.load_station_ball(id, piece) {
            return true;
        }
        self.player_hold = held;
        false
    }

    pub fn load_station_ball(&mut self, id: WorldEntityId, piece_id: u64) -> bool {
        let Some(state) = self.island_dressing_state() else { return false };
        let Some(ball_radius) = self.eligible_clay_ball(id).map(|b| b.radius) else { return false };
        if state.editing_ball.is_some_and(|active| active != id) || self.terrain().is_none() {
            return false;
        }
        let v = self.village_snapshot();
        let Some(piece) = v.pieces.get(&piece_id).filter(|_| !v.forming.contains_key(&piece_id)) else { return false };
        let is_kiln = match piece.kind.as_str() {
            "egg_incubator_cradle" => true,
            "studio" => false,
            _ => return false,
        };
        let (station_xz, kiln_id) = if is_kiln {
            let Some(kiln_id) = self.entity_id(&super::village::piece_label(piece_id, piece)) else { return false };
            if self.player_held_object() == Some(kiln_id)
                || self.island_care(kiln_id).is_none_or(|c| c.kind != IslandCareKind::Incubator)
            {
                return false;
            }
            let Some(pos) = self.entity(kiln_id).map(|o| o.position) else { return false };
            ([pos.x, pos.z], Some(kiln_id))
        } else {
            ([piece.x, piece.z], None)
        };
        let Some(dest) = self.station_ball_spot(&v, piece, station_xz, Some(id), ball_radius, kiln_id) else {
            return false;
        };
        let previous = self.entity(id).map(|o| (o.position, o.grounded_physical.velocity));
        if self.editor_move_object(id, dest).is_err() {
            return false;
        }
        if let Some(body) = self.objects.get_mut(&id.raw()) {
            body.grounded_physical.velocity = Vec3f::ZERO;
        }
        let at_station = if is_kiln { self.ball_at_kiln(id) } else { self.ball_at_studio(id) };
        if !at_station {
            if let Some((pos, vel)) = previous {
                let _ = self.editor_move_object(id, pos);
                if let Some(body) = self.objects.get_mut(&id.raw()) {
                    body.grounded_physical.velocity = vel;
                }
            }
            return false;
        }
        self.dressing_mut().editing_ball = Some(id);
        true
    }

    fn studio_founder_genome(
        &self,
        state: &IslandDressingState,
        piece_id: u64,
    ) -> ContractResult<(alife_core::CreatureGenome, crate::CreatureAppearanceGenome)> {
        let template = self
            .organism_registry
            .iter()
            .find(|r| r.lifecycle().is_alive())
            .or_else(|| self.organism_registry.iter().next())
            .map(WorldOrganismRecord::genome)
            .or_else(|| state.eggs.values().next().map(|egg| &egg.genome))
            .or_else(|| state.satchel.values().find_map(|i| i.egg.as_ref().map(|egg| &egg.genome)))
            .ok_or(ContractError::IncompatibleGeneticClass)?;
        let all_genomes = self
            .organism_registry
            .iter()
            .map(WorldOrganismRecord::genome)
            .chain(state.eggs.values().map(|e| &e.genome))
            .chain(state.satchel.values().filter_map(|i| i.egg.as_ref().map(|e| &e.genome)));
        let (mut existing_genomes, mut existing_lineages) = (BTreeSet::new(), BTreeSet::new());
        for g in all_genomes {
            existing_genomes.insert(g.id.raw());
            existing_lineages.insert(g.lineage_id.raw());
        }
        let base_seed = self.seed
            ^ self.tick.raw().rotate_left(17)
            ^ self.next_entity_id.rotate_left(31)
            ^ piece_id.rotate_right(11)
            ^ 0x57D1_0BA1_1000_0001;
        for attempt in 0..16_u64 {
            let founder_seed = mix_studio_seed(base_seed.wrapping_add(attempt.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let genome = bind_studio_foundation(
                crate::new_game::fresh_founder_genome(founder_seed, template.foundation)?,
                template,
            )?;
            if existing_genomes.contains(&genome.id.raw()) || existing_lineages.contains(&genome.lineage_id.raw()) {
                continue;
            }
            let phenotype = genome.express()?;
            let species = (founder_seed % u64::from(crate::CREATURE_APPEARANCE_SPECIES_COUNT)) as u8;
            let appearance = crate::CreatureAppearanceGenome::founder_for_species(species, founder_seed)
                .with_body_phenotype(&phenotype.body);
            appearance.validate()?;
            return Ok((genome, appearance));
        }
        Err(InvalidId)
    }

    pub fn create_studio_ball(&mut self, piece_id: u64, form: Arc<CreatureBlueprint>) -> ContractResult<WorldEntityId> {
        let state = self.island_dressing_state().ok_or(InvalidId)?;
        bail_if!(self.island_climate.is_none() || self.terrain().is_none() || form.validate().is_err(), InvalidId);
        bail_if!(self.objects.len() >= self.ecology.config.max_world_objects, ContractError::InvalidBounds);
        let v = self.village_snapshot();
        let piece = v
            .pieces
            .get(&piece_id)
            .filter(|p| !v.forming.contains_key(&piece_id) && p.kind == "studio")
            .ok_or(InvalidId)?;
        let habitat = crate::HabitatId::DEFAULT_WILD;
        bail_if!(self.habitats.habitat(habitat).is_none(), InvalidId);
        let dest = self
            .station_ball_spot(&v, piece, [piece.x, piece.z], None, CLAY_BALL_RADIUS, None)
            .ok_or(ContractError::InvalidBounds)?;
        let (genome, appearance) = self.studio_founder_genome(state, piece_id)?;
        let mut staged = self.clone();
        let id = staged.lay_island_egg(dest, habitat, genome, Some(appearance), 0.0)?;
        staged.dressing_mut().eggs.get_mut(&id.raw()).ok_or(InvalidId)?.form = Some(form);
        bail_if!(
            !staged.ball_at_studio(id) || staged.ball_at_kiln(id) || !staged.validate_island_dressing(),
            InvalidId
        );
        *self = staged;
        Ok(id)
    }

    pub fn set_studio_drafts(&mut self, forms: Vec<Arc<CreatureBlueprint>>) {
        self.dressing_mut().studio_drafts = forms;
    }

    pub fn reserve_clay_ball(&mut self, ball: Option<WorldEntityId>) -> bool {
        if self.island_dressing_state().is_none() || ball.is_some_and(|id| !self.ball_at_clay_station(id)) {
            return false;
        }
        self.dressing_mut().editing_ball = ball;
        true
    }

    pub fn fire_clay_ball(&mut self, id: WorldEntityId) -> ContractResult<bool> {
        bail_if!(
            !self.ball_at_kiln(id) || self.island_dressing_state().and_then(|s| s.editing_ball) != Some(id),
            InvalidId
        );
        let living = self.organism_registry.iter().filter(|r| r.lifecycle().is_alive()).count();
        let pending = self
            .island_dressing_state()
            .unwrap()
            .eggs
            .iter()
            .filter(|(raw, egg)| {
                egg.hatch_at == Tick::ZERO && self.ready_egg_position(WorldEntityId(**raw), egg).is_some()
            })
            .count();
        if living + pending >= usize::from(self.island_hatch_limit().unwrap()) {
            return Ok(false);
        }
        self.dressing_mut().eggs.get_mut(&id.raw()).unwrap().hatch_at = Tick::ZERO;
        Ok(true)
    }

    pub fn accept_clay_form(&mut self, id: WorldEntityId, form: CreatureBlueprint) -> ContractResult<()> {
        bail_if!(!self.ball_at_clay_station(id) || form.validate().is_err(), InvalidId);
        self.dressing_mut().eggs.get_mut(&id.raw()).unwrap().form = Some(Arc::new(form));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sanctuary::Building;
    fn piece_id(w: &HeadlessWorld, kind: &str) -> u64 {
        w.village_snapshot().pieces.iter().find_map(|(&id, p)| (p.kind == kind).then_some(id)).unwrap()
    }

    #[test]
    fn clay_studio_inheritance_survives_hatching_and_another_generation() {
        let mut w = test_island_v2_world(20261209, 4);
        let (mut mom, mut dad) = (CreatureBlueprint::preset_biped(), CreatureBlueprint::preset_kilnivore());
        mom.auto_generate_variants();
        dad.auto_generate_variants();
        let drafts = vec![Arc::new(dad.clone()), Arc::new(mom.clone())];
        w.set_studio_drafts(drafts.clone());
        let mut reopened = test_json_reload(&w);
        assert_eq!(reopened.dressing_mut().studio_drafts, drafts);
        reopened.set_studio_drafts(Vec::new());
        assert!(test_json_reload(&reopened).dressing_mut().studio_drafts.is_empty());
        w.dressing_mut().clay_forms.insert(1, Arc::new(mom.clone()));
        w.dressing_mut().clay_forms.insert(2, Arc::new(dad.clone()));
        let genome = w.organism_registry.get(OrganismId(1)).unwrap().genome().clone();
        let habitat = w.habitats.membership(OrganismId(1)).unwrap().habitat_id;
        let mut at = w.building_position(Building::Kiln);
        at.x += 0.9;
        let ball = w.lay_island_egg(at, habitat, genome.clone(), None, 0.).unwrap();
        w.inherit_clay_form(ball, OrganismId(1), OrganismId(2));
        let generated = blend(&mom, &dad, w.seed ^ ball.raw().rotate_left(23));
        assert_eq!(w.dressing_mut().eggs[&ball.raw()].form.as_deref(), Some(&generated));
        let mut w = test_json_reload(&w);
        assert!(w.reserve_clay_ball(Some(ball)));
        w.dressing_mut().eggs.get_mut(&ball.raw()).unwrap().hatch_at = Tick::ZERO;
        assert_eq!(w.ready_island_egg_count(), 0);
        w.hatch_island_eggs().unwrap();
        assert!(w.reserve_clay_ball(None));
        assert_eq!(w.dressing_mut().eggs[&ball.raw()].form.as_deref(), Some(&generated));
        let mut edit = generated;
        edit.coat.primary_rgb = [18, 197, 175];
        edit.variants.as_mut().unwrap().baby.coat.primary_rgb = [51, 86, 197];
        w.accept_clay_form(ball, edit.clone()).unwrap();
        assert_eq!(w.dressing_mut().eggs[&ball.raw()].genome, genome);
        let mut w = test_json_reload(&w);
        let child = OrganismId(w.next_organism_id);
        w.hatch_island_eggs().unwrap();
        assert_eq!(w.organism_registry.get(child).unwrap().genome(), &genome);
        let mut w = test_json_reload(&w);
        assert_eq!(*w.dressing_mut().clay_forms[&child.raw()], edit);
        let next = w.lay_island_egg(at, habitat, genome, None, 0.).unwrap();
        w.inherit_clay_form(next, child, OrganismId(2));
        let expected = blend(&edit, &dad, w.seed ^ next.raw().rotate_left(23));
        assert_eq!(w.dressing_mut().eggs[&next.raw()].form.as_deref(), Some(&expected));
        assert_eq!(*w.dressing_mut().clay_forms[&1], mom);
        assert!(w.accept_clay_form(ball, edit).is_err());
    }

    #[test]
    fn clay_firing_preserves_limits_and_prioritizes_the_selected_ball() {
        let mut w = test_island_v2_world(20261209, 4);
        let genome = w.organism_registry.get(OrganismId(1)).unwrap().genome().clone();
        let habitat = w.habitats.membership(OrganismId(1)).unwrap().habitat_id;
        let mut at = w.building_position(Building::Kiln);
        at.x += 0.9;
        let first = w.lay_island_egg(at, habitat, genome.clone(), None, 0.).unwrap();
        at.x -= 1.8;
        let selected = w.lay_island_egg(at, habitat, genome, None, 0.).unwrap();
        assert!(
            w.fire_clay_ball(selected).is_err()
                && w.reserve_clay_ball(Some(selected))
                && w.fire_clay_ball(first).is_err()
        );
        let deadline = w.dressing_mut().eggs[&selected.raw()].hatch_at;
        w.set_island_hatch_limit(0);
        assert!(!w.fire_clay_ball(selected).unwrap());
        assert_eq!(w.dressing_mut().eggs[&selected.raw()].hatch_at, deadline);
        w.set_island_hatch_limit(5);
        assert!(w.fire_clay_ball(selected).unwrap() && w.ready_island_egg_count() == 0);
        w.reserve_clay_ball(None);
        assert_eq!(w.ready_island_egg_count(), 1);
        w.dressing_mut().eggs.get_mut(&first.raw()).unwrap().hatch_at = Tick::new(1);
        let mut w = test_json_reload(&w);
        assert_eq!(w.ready_island_egg_count(), 2);
        w.hatch_island_eggs().unwrap();
        assert!(
            !w.dressing_mut().eggs.contains_key(&selected.raw()) && w.dressing_mut().eggs.contains_key(&first.raw())
        );
    }

    #[test]
    fn clay_buildings_move_independently_and_restore() {
        let mut w = HeadlessWorld::new(715);
        w.enable_island_v2_for_new_game().unwrap();
        for b in Building::ALL {
            let (initial, others) = (w.building_position(b), Building::ALL.map(|o| w.building_position(o)));
            assert!(w.move_building(b, f32::NAN, 0.).is_err());
            let moved = (40..170)
                .step_by(4)
                .flat_map(|x| (90..210).step_by(4).map(move |z| (x as f32, z as f32)))
                .any(|(x, z)| w.move_building(b, x, z).is_ok());
            assert!(moved, "{b:?}");
            let final_site = w.building_position(b);
            assert_ne!(initial, final_site);
            w = test_json_reload(&w);
            assert_eq!(w.building_position(b), final_site);
            for (other, site) in Building::ALL.into_iter().zip(others).filter(|(o, _)| *o != b) {
                assert_eq!(w.building_position(other), site);
            }
            if b == Building::Pavilion {
                assert_eq!(w.initial_island_vitals(final_site).shelter, Some(crate::IslandShelter::Pavilion));
                assert_ne!(w.initial_island_vitals(initial).shelter, Some(crate::IslandShelter::Pavilion));
                let fire = w.objects.values().find(|o| o.label == "island-landmark-pavilion_hearth").unwrap();
                assert_eq!([fire.position.x, fire.position.z], w.hearth_xz());
            }
        }
    }

    #[test]
    fn create_studio_ball_supports_editing_save_restore_firing_hatch_and_inheritance() {
        let mut w = test_island_v2_world(20261214, 2);
        let mut founder_bp = CreatureBlueprint::preset_biped();
        founder_bp.auto_generate_variants();
        w.dressing_mut().clay_forms.insert(1, Arc::new(founder_bp.clone()));
        let (studio_id, kiln_id) = (piece_id(&w, "studio"), piece_id(&w, "egg_incubator_cradle"));
        let mut bp = CreatureBlueprint::preset_kilnivore();
        bp.name = "StudioOriginal".into();
        bp.auto_generate_variants();
        bp.coat.primary_rgb = [26, 170, 150];
        bp.variants.as_mut().unwrap().baby.coat.primary_rgb = [72, 118, 198];
        assert!(bp.validate().is_ok());
        let initial_bp = Arc::new(bp);
        let ball = w.create_studio_ball(studio_id, initial_bp.clone()).unwrap();
        let (expected_genome, expected_appearance) = {
            let e = &w.island_dressing_state().unwrap().eggs[&ball.raw()];
            (e.genome.clone(), e.appearance)
        };
        assert!(w.reserve_clay_ball(Some(ball)));
        let mut edited = (*initial_bp).clone();
        edited.coat.primary_rgb = [194, 82, 54];
        edited.variants.as_mut().unwrap().baby.coat.primary_rgb = [220, 134, 72];
        w.accept_clay_form(ball, edited.clone()).unwrap();
        assert!(w.fire_clay_ball(ball).is_err() && w.reserve_clay_ball(None));

        let mut w = test_json_reload(&w);
        assert!(
            w.ball_at_studio(ball)
                && !w.ball_at_kiln(ball)
                && w.island_dressing_state().unwrap().editing_ball.is_none()
        );
        let restored_egg = &w.island_dressing_state().unwrap().eggs[&ball.raw()];
        assert_eq!(
            (restored_egg.form.as_deref(), &restored_egg.genome, restored_egg.appearance),
            (Some(&edited), &expected_genome, expected_appearance)
        );
        assert!(w.load_station_ball(ball, kiln_id) && w.ball_at_kiln(ball) && !w.ball_at_studio(ball));
        assert!(w.load_station_ball(ball, studio_id) && w.ball_at_studio(ball));
        assert_eq!(w.island_dressing_state().unwrap().editing_ball, Some(ball));
        assert!(w.load_station_ball(ball, kiln_id) && w.ball_at_kiln(ball));
        assert_eq!(w.island_dressing_state().unwrap().editing_ball, Some(ball));
        let deadline = w.island_dressing_state().unwrap().eggs[&ball.raw()].hatch_at;
        w.set_island_hatch_limit(2);
        assert!(!w.fire_clay_ball(ball).unwrap());
        assert_eq!(w.island_dressing_state().unwrap().eggs[&ball.raw()].hatch_at, deadline);
        w.set_island_hatch_limit(5);
        assert!(
            w.fire_clay_ball(ball).unwrap()
                && w.island_dressing_state().unwrap().eggs[&ball.raw()].hatch_at == Tick::ZERO
                && w.reserve_clay_ball(None)
        );

        let mut w = test_json_reload(&w);
        let child = OrganismId(w.next_organism_id);
        w.hatch_island_eggs().unwrap();
        w.validate_organism_bindings().unwrap();
        assert!(!w.island_dressing_state().unwrap().eggs.contains_key(&ball.raw()));
        let child_record = w.organism_registry.get(child).unwrap();
        let baby = w.entity(child_record.world_entity_id()).unwrap().position;
        assert!(
            child_record.lifecycle().is_alive()
                && child_record.genome() == &expected_genome
                && child_record.genome().parent_genome_ids.is_empty()
        );
        assert!(
            w.village_snapshot().pieces[&kiln_id].distance(baby.x, baby.z) >= 0.38
                && w.terrain().unwrap().walkable(baby.x, baby.z)
                && w.island_water_at(baby.x, baby.z).is_none()
        );
        assert_eq!(
            (child_record.birth_appearance(), w.habitats.membership(child).unwrap().habitat_id),
            (expected_appearance, crate::HabitatId::DEFAULT_WILD)
        );
        assert_eq!(w.island_dressing_state().unwrap().clay_forms.get(&child.raw()).map(Arc::as_ref), Some(&edited));

        let mut w = test_json_reload(&w);
        assert_eq!(w.island_dressing_state().unwrap().clay_forms.get(&child.raw()).map(Arc::as_ref), Some(&edited));
        let next_genome = alife_core::CreatureGenome::reproduce(
            w.organism_registry.get(child).unwrap().genome(),
            w.organism_registry.get(OrganismId(1)).unwrap().genome(),
            0x57D1_0002,
        )
        .unwrap();
        let at = w.building_position(Building::Kiln);
        let next_ball = w
            .lay_island_egg(Vec3f::new(at.x + 0.9, at.y, at.z), crate::HabitatId::DEFAULT_WILD, next_genome, None, 0.)
            .unwrap();
        w.inherit_clay_form(next_ball, child, OrganismId(1));
        let expected_blend = blend(&edited, &founder_bp, w.seed ^ next_ball.raw().rotate_left(23));
        assert_eq!(w.island_dressing_state().unwrap().eggs[&next_ball.raw()].form.as_deref(), Some(&expected_blend));
    }
}
