//! Island artwork is shared across world snapshots. It never enters the
//! organism genome, phenotype, sensory channels or action validation.
use super::*;
use ferracotta_core::{genetics::crossover_family, CreatureBlueprint};
use std::sync::Arc;

fn blend(a: &CreatureBlueprint, b: &CreatureBlueprint, seed: u64) -> CreatureBlueprint {
    let mut child = crossover_family(a, b, seed, Default::default());
    if a.name == "Kilnkin" && b.name == "Kilnkin" {
        child.name = a.name.clone();
    }
    child
}

const STUDIO_BALL_REACH: f32 = 0.45;
use crate::island_dressing::CLAY_BALL_RADIUS;

fn mix_studio_seed(mut seed: u64) -> u64 {
    seed = (seed ^ (seed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    seed = (seed ^ (seed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (seed ^ (seed >> 31)).max(1)
}

fn bind_studio_foundation(
    mut genome: alife_core::CreatureGenome,
    template: &alife_core::CreatureGenome,
) -> Result<alife_core::CreatureGenome, ScaffoldContractError> {
    if let Some(candidate) = &template.nano512_action_credit_candidate_v2 {
        genome = genome.with_nano512_action_credit_candidate(candidate.clone())?;
    } else if let Some(candidate) = &template.nano512_readout_candidate {
        genome = genome.with_nano512_readout_candidate(&candidate.asset()?)?;
    } else if let Some(asset) = &template.n2048_foundation_candidate {
        genome = genome.with_n2048_foundation_candidate(asset.clone())?;
        genome.n2048_sensor_layout_seed = template.n2048_sensor_layout_seed;
        crate::new_game::inherit_brain_loci(&mut genome, template);
        genome = genome.bind_newborn_foundation()?;
    }
    Ok(genome)
}

impl HeadlessWorld {
    /// Bind the actual displayed founder designs once, before time advances.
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
        let Some(body) = self.eligible_clay_ball(id) else {
            return false;
        };
        let v = self.village_snapshot();
        v.pieces.iter().any(|(piece_id, p)| {
            p.kind == "studio"
                && !v.forming.contains_key(piece_id)
                && p.distance(body.position.x, body.position.z) <= STUDIO_BALL_REACH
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
        let is_kiln = kiln_id.is_some();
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
            let y = surface.height(x, z)?;
            let pos = Vec3f::new(x, y, z);
            if self.objects.values().any(|o| {
                Some(o.id) != ball_id
                    && Some(o.id) != kiln_id
                    && !o.consumed
                    && matches!(o.kind, WorldObjectKind::Obstacle | WorldObjectKind::Hazard)
                    && (o.position.x - x).hypot(o.position.z - z) < o.radius + ball_radius
            }) {
                return None;
            }
            if let Some(id) = kiln_id {
                let kiln_pos = self.entity(id)?.position;
                if distance(pos, kiln_pos) >= 1.15 {
                    return None;
                }
            } else {
                if piece.distance(x, z) > STUDIO_BALL_REACH
                    || v.pieces.values().any(|p| !p.plant() && p.distance(x, z) < ball_radius)
                    || self.island_care_at(pos, IslandCareKind::Incubator, 1.2).is_some()
                {
                    return None;
                }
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
        if !is_kiln {
            // The Studio has solid walls and a roof. Start outside its front
            // door, then work along the four faces in the building's frame.
            let [w, d] = piece.extent();
            let (sin, cos) = piece.yaw.sin_cos();
            let gap = (STUDIO_BALL_REACH + ball_radius) * 0.5;
            let spacing = 2. * ball_radius + 0.08;
            for (half, edge, side) in
                [(w, d + gap, false), (w, -d - gap, false), (d, w + gap, true), (d, -w - gap, true)]
            {
                let steps = (half / spacing) as usize;
                let offsets = (1..=steps).flat_map(|i| {
                    let delta = i as f32 * spacing;
                    [-delta, delta]
                });
                for along in std::iter::once(0.).chain(offsets) {
                    let (u, v) = if side { (edge, along) } else { (along, edge) };
                    let x = piece.x + u * cos + v * sin;
                    let z = piece.z - u * sin + v * cos;
                    if let Some(pos) = valid_site(x, z).filter(|_| clear_of_loose(x, z)) {
                        return Some(pos);
                    }
                }
            }
            return None;
        }
        let avoids_flush_studio = |x: f32, z: f32| {
            !v.pieces.iter().any(|(pid, p)| {
                p.kind == "studio" && !v.forming.contains_key(pid) && p.distance(x, z) <= STUDIO_BALL_REACH
            })
        };
        if let Some(pos) = valid_site(station_xz[0], station_xz[1]) {
            if avoids_flush_studio(pos.x, pos.z) && clear_of_loose(pos.x, pos.z) {
                return Some(pos);
            }
        }
        for radius in [0.62, 0.98] {
            for step in 0..8 {
                let angle = piece.yaw + step as f32 * std::f32::consts::FRAC_PI_4;
                let (x, z) = (station_xz[0] + radius * angle.cos(), station_xz[1] + radius * angle.sin());
                if let Some(pos) = valid_site(x, z) {
                    if !avoids_flush_studio(x, z) {
                        continue;
                    }
                    if clear_of_loose(x, z) {
                        return Some(pos);
                    }
                }
            }
        }
        // A crowded station must never stack balls or move one into the adjacent building.
        None
    }

    /// Hand the exact carried ball directly to a station. Keep the grip and
    /// last valid ground if no seat exists, even when aiming through a roof.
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

    /// Validate a completed Studio or Kiln piece, safely move an eligible unheld
    /// clay ball to that station, and reserve it for editing or firing.
    pub fn load_station_ball(&mut self, id: WorldEntityId, piece_id: u64) -> bool {
        let Some(state) = self.island_dressing_state() else {
            return false;
        };
        if state.editing_ball.is_some_and(|active| active != id) {
            return false;
        }
        let Some(ball_radius) = self.eligible_clay_ball(id).map(|body| body.radius) else {
            return false;
        };
        if self.terrain().is_none() {
            return false;
        }
        let v = self.village_snapshot();
        let Some(piece) = v.pieces.get(&piece_id) else {
            return false;
        };
        if v.forming.contains_key(&piece_id) {
            return false;
        }
        let is_kiln = match piece.kind.as_str() {
            "egg_incubator_cradle" => true,
            "studio" => false,
            _ => return false,
        };
        let (station_xz, kiln_id) = if is_kiln {
            let label = super::village::piece_label(piece_id, piece);
            let Some(kiln_id) = self.entity_id(&label) else {
                return false;
            };
            if self.player_held_object() == Some(kiln_id)
                || self.island_care(kiln_id).is_none_or(|care| care.kind != IslandCareKind::Incubator)
            {
                return false;
            }
            let Some(pos) = self.entity(kiln_id).map(|o| o.position) else {
                return false;
            };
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
    ) -> Result<(alife_core::CreatureGenome, crate::CreatureAppearanceGenome), ScaffoldContractError> {
        let template = self
            .organism_registry
            .iter()
            .find(|r| r.lifecycle().is_alive())
            .or_else(|| self.organism_registry.iter().next())
            .map(WorldOrganismRecord::genome)
            .or_else(|| state.eggs.values().next().map(|egg| &egg.genome))
            .or_else(|| state.satchel.values().find_map(|i| i.egg.as_ref().map(|egg| &egg.genome)))
            .ok_or(ScaffoldContractError::IncompatibleGeneticClass)?;
        let existing_genomes: BTreeSet<u64> = self
            .organism_registry
            .iter()
            .map(|r| r.genome().id.raw())
            .chain(state.eggs.values().map(|egg| egg.genome.id.raw()))
            .chain(state.satchel.values().filter_map(|i| i.egg.as_ref().map(|e| e.genome.id.raw())))
            .collect();
        let existing_lineages: BTreeSet<u64> = self
            .organism_registry
            .iter()
            .map(|r| r.genome().lineage_id.raw())
            .chain(state.eggs.values().map(|egg| egg.genome.lineage_id.raw()))
            .chain(state.satchel.values().filter_map(|i| i.egg.as_ref().map(|e| e.genome.lineage_id.raw())))
            .collect();
        let base_seed = self.seed
            ^ self.tick.raw().rotate_left(17)
            ^ self.next_entity_id.rotate_left(31)
            ^ piece_id.rotate_right(11)
            ^ 0x57D1_0BA1_1000_0001;
        for attempt in 0..16_u64 {
            let founder_seed = mix_studio_seed(base_seed.wrapping_add(attempt.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let founder = crate::new_game::fresh_founder_genome(founder_seed, template.foundation)?;
            let genome = bind_studio_foundation(founder, template)?;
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
        Err(ScaffoldContractError::InvalidId)
    }

    /// Create a fresh independent clay ball with a validated Ferracotta blueprint
    /// on safe dry ground at a completed Studio. Uses a new founder genome
    /// from the island's current brain family and leaves existing
    /// residents, clay balls and reservations untouched.
    pub fn create_studio_ball(
        &mut self,
        piece_id: u64,
        form: Arc<CreatureBlueprint>,
    ) -> Result<WorldEntityId, ScaffoldContractError> {
        if self.island_climate.is_none() || self.terrain().is_none() || form.validate().is_err() {
            return Err(ScaffoldContractError::InvalidId);
        }
        let Some(state) = self.island_dressing_state() else {
            return Err(ScaffoldContractError::InvalidId);
        };
        if self.objects.len() >= self.ecology.config.max_world_objects {
            return Err(ScaffoldContractError::InvalidBounds);
        }
        let v = self.village_snapshot();
        let Some(piece) = v.pieces.get(&piece_id) else {
            return Err(ScaffoldContractError::InvalidId);
        };
        if v.forming.contains_key(&piece_id) || piece.kind != "studio" {
            return Err(ScaffoldContractError::InvalidId);
        }
        let habitat = crate::HabitatId::DEFAULT_WILD;
        if self.habitats.habitat(habitat).is_none() {
            return Err(ScaffoldContractError::InvalidId);
        }
        let Some(dest) = self.station_ball_spot(&v, piece, [piece.x, piece.z], None, CLAY_BALL_RADIUS, None) else {
            return Err(ScaffoldContractError::InvalidBounds);
        };
        let (genome, appearance) = self.studio_founder_genome(state, piece_id)?;
        let mut staged = self.clone();
        let id = staged.lay_island_egg(dest, habitat, genome, Some(appearance), 0.0)?;
        staged.dressing_mut().eggs.get_mut(&id.raw()).ok_or(ScaffoldContractError::InvalidId)?.form = Some(form);
        if !staged.ball_at_studio(id) || staged.ball_at_kiln(id) || !staged.validate_island_dressing() {
            return Err(ScaffoldContractError::InvalidId);
        }
        *self = staged;
        Ok(id)
    }

    pub fn set_studio_drafts(&mut self, forms: Vec<Arc<CreatureBlueprint>>) {
        self.dressing_mut().studio_drafts = forms;
    }

    /// This short-lived reservation is deliberately absent from saved games.
    pub fn reserve_clay_ball(&mut self, ball: Option<WorldEntityId>) -> bool {
        if self.island_dressing_state().is_none() || ball.is_some_and(|id| !self.ball_at_clay_station(id)) {
            return false;
        }
        self.dressing_mut().editing_ball = ball;
        true
    }

    /// Make this reserved ball due on the next authoritative tick. A full
    /// island keeps the original deadline, so a failed firing never queues
    /// an unexpected birth when the limit is raised later.
    pub fn fire_clay_ball(&mut self, id: WorldEntityId) -> Result<bool, ScaffoldContractError> {
        if !self.ball_at_kiln(id) || self.island_dressing_state().and_then(|s| s.editing_ball) != Some(id) {
            return Err(ScaffoldContractError::InvalidId);
        }
        let living = self.organism_registry.iter().filter(|r| r.lifecycle().is_alive()).count();
        // Releasing a fired ball frees the editor, not its hatch slot. Count
        // other ready firings even when this ball sorts ahead of them. A held
        // or obstructed ball cannot be admitted on the upcoming tick.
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
        // Natural deadlines are always positive. Zero gives the fired ball
        // first claim on a free place, including across a save and reload.
        self.dressing_mut().eggs.get_mut(&id.raw()).unwrap().hatch_at = Tick::ZERO;
        Ok(true)
    }

    pub fn accept_clay_form(
        &mut self,
        id: WorldEntityId,
        form: CreatureBlueprint,
    ) -> Result<(), ScaffoldContractError> {
        if !self.ball_at_clay_station(id) || form.validate().is_err() {
            return Err(ScaffoldContractError::InvalidId);
        }
        self.dressing_mut().eggs.get_mut(&id.raw()).unwrap().form = Some(Arc::new(form));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{create_canonical_new_game, sanctuary::Building, CanonicalNewGameConfig};
    use alife_core::FoundationWeightAsset;

    fn restore(world: &HeadlessWorld) -> HeadlessWorld {
        let bytes = serde_json::to_vec(&world.save_state()).unwrap();
        HeadlessWorld::from_save_state(&serde_json::from_slice(&bytes).unwrap()).unwrap()
    }

    #[test]
    fn clay_studio_inheritance_survives_hatching_and_another_generation() {
        let config = CanonicalNewGameConfig::phase3(20261209, 4).unwrap();
        let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut w = create_canonical_new_game(&config, &foundation).unwrap().world;
        w.enable_island_v2_for_new_game().unwrap();
        let mut mom = CreatureBlueprint::preset_biped();
        mom.auto_generate_variants();
        let mut dad = CreatureBlueprint::preset_kilnivore();
        dad.auto_generate_variants();
        let drafts = vec![Arc::new(dad.clone()), Arc::new(mom.clone())];
        w.set_studio_drafts(drafts.clone());
        let mut reopened = restore(&w);
        assert_eq!(reopened.dressing_mut().studio_drafts, drafts);
        reopened.set_studio_drafts(Vec::new());
        assert!(restore(&reopened).dressing_mut().studio_drafts.is_empty());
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
        let mut w = restore(&w);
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
        let mut w = restore(&w);
        let child = OrganismId(w.next_organism_id);
        w.hatch_island_eggs().unwrap();
        assert_eq!(w.organism_registry.get(child).unwrap().genome(), &genome);
        let mut w = restore(&w);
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
        let config = CanonicalNewGameConfig::phase3(20261209, 4).unwrap();
        let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut w = create_canonical_new_game(&config, &foundation).unwrap().world;
        w.enable_island_v2_for_new_game().unwrap();
        let genome = w.organism_registry.get(OrganismId(1)).unwrap().genome().clone();
        let habitat = w.habitats.membership(OrganismId(1)).unwrap().habitat_id;
        let mut at = w.building_position(Building::Kiln);
        at.x += 0.9;
        let first = w.lay_island_egg(at, habitat, genome.clone(), None, 0.).unwrap();
        at.x -= 1.8;
        let selected = w.lay_island_egg(at, habitat, genome, None, 0.).unwrap();
        assert!(w.fire_clay_ball(selected).is_err());
        assert!(w.reserve_clay_ball(Some(selected)));
        assert!(w.fire_clay_ball(first).is_err());
        let deadline = w.dressing_mut().eggs[&selected.raw()].hatch_at;
        w.set_island_hatch_limit(0);
        assert!(!w.fire_clay_ball(selected).unwrap());
        assert_eq!(w.dressing_mut().eggs[&selected.raw()].hatch_at, deadline);
        w.set_island_hatch_limit(5);
        assert!(w.fire_clay_ball(selected).unwrap());
        assert_eq!(w.ready_island_egg_count(), 0);
        w.reserve_clay_ball(None);
        assert_eq!(w.ready_island_egg_count(), 1);
        w.dressing_mut().eggs.get_mut(&first.raw()).unwrap().hatch_at = Tick::new(1);
        let mut w = restore(&w);
        assert_eq!(w.ready_island_egg_count(), 2);
        w.hatch_island_eggs().unwrap();
        assert!(!w.dressing_mut().eggs.contains_key(&selected.raw()));
        assert!(w.dressing_mut().eggs.contains_key(&first.raw()));
    }

    #[test]
    fn second_kiln_fire_at_hatch_limit_keeps_deadline_when_prior_fire_pending() {
        let config = CanonicalNewGameConfig::phase3(20261228, 4).unwrap();
        let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut w = create_canonical_new_game(&config, &foundation).unwrap().world;
        w.enable_island_v2_for_new_game().unwrap();
        w.set_island_hatch_limit(5);
        let studio = studio_id_of(&w);
        let kiln = kiln_id_of(&w);
        let form = custom_studio_blueprint("Two balls", [80, 120, 40], [60, 80, 40]);
        // The second request has the lower ID and would steal the last slot.
        let second = w.create_studio_ball(studio, form.clone()).unwrap();
        let first = w.create_studio_ball(studio, form).unwrap();
        let deadline = w.island_dressing_state().unwrap().eggs[&second.raw()].hatch_at;
        assert!(deadline > Tick::ZERO);
        assert!(w.load_station_ball(first, kiln));
        assert!(w.fire_clay_ball(first).unwrap());
        assert!(w.reserve_clay_ball(None));
        assert!(w.load_station_ball(second, kiln));
        assert!(!w.fire_clay_ball(second).unwrap());
        assert_eq!(w.island_dressing_state().unwrap().eggs[&second.raw()].hatch_at, deadline);
        assert!(w.reserve_clay_ball(None));
        w.advance_tick();
        assert!(w.entity(first).is_none());
        w.set_island_hatch_limit(6);
        w.advance_tick();
        assert_eq!(w.island_dressing_state().unwrap().eggs[&second.raw()].hatch_at, deadline);
    }

    #[test]
    fn clay_buildings_move_independently_and_restore() {
        let mut w = HeadlessWorld::new(715);
        w.enable_island_v2_for_new_game().unwrap();
        for b in Building::ALL {
            let initial = w.building_position(b);
            let others = Building::ALL.map(|other| w.building_position(other));
            assert!(w.move_building(b, f32::NAN, 0.).is_err());
            let mut moved = false;
            'search: for x in (40..170).step_by(4) {
                for z in (90..210).step_by(4) {
                    if w.move_building(b, x as f32, z as f32).is_ok() {
                        moved = true;
                        break 'search;
                    }
                }
            }
            assert!(moved, "{b:?}");
            let final_site = w.building_position(b);
            assert_ne!(initial, final_site);
            w = restore(&w);
            assert_eq!(w.building_position(b), final_site);
            for (other, site) in Building::ALL.into_iter().zip(others) {
                if b != other {
                    assert_eq!(w.building_position(other), site)
                }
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
    fn load_station_ball_and_studio_vs_kiln_editing_and_firing() {
        let config = CanonicalNewGameConfig::phase3(20261209, 4).unwrap();
        let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut w = create_canonical_new_game(&config, &foundation).unwrap().world;
        w.enable_island_v2_for_new_game().unwrap();

        let v = w.village_snapshot();
        let studio_id = v.pieces.iter().find_map(|(&id, p)| (p.kind == "studio").then_some(id)).unwrap();
        let kiln_id = v.pieces.iter().find_map(|(&id, p)| (p.kind == "egg_incubator_cradle").then_some(id)).unwrap();
        let pavilion_id = v.pieces.iter().find_map(|(&id, p)| (p.kind == "hearth_pavilion").then_some(id)).unwrap();

        // Place a forming studio and forming kiln to verify forming stations are rejected.
        let mut forming_sites = Vec::new();
        for x in (68..130).step_by(6) {
            for z in (164..202).step_by(6) {
                let candidate = Piece { kind: "studio".into(), x: x as f32, z: z as f32, yaw: 0., scale: 1., born: 0 };
                if w.preview_piece(&candidate, None).is_ok() {
                    forming_sites.push((x as f32, z as f32));
                    if forming_sites.len() == 2 {
                        break;
                    }
                }
            }
            if forming_sites.len() == 2 {
                break;
            }
        }
        let (sx, sz) = forming_sites[0];
        let (kx, kz) = forming_sites[1];
        w.shape_island(Shape::Place(Piece { kind: "studio".into(), x: sx, z: sz, yaw: 0., scale: 1., born: 0 }, None))
            .unwrap();
        let forming_studio_id = w.village_snapshot().latest();
        w.shape_island(Shape::Place(
            Piece { kind: "egg_incubator_cradle".into(), x: kx, z: kz, yaw: 0., scale: 1., born: 0 },
            None,
        ))
        .unwrap();
        let forming_kiln_id = w.village_snapshot().latest();

        let org = OrganismId(1);
        let genome = w.organism_registry.get(org).unwrap().genome().clone();
        let habitat = w.habitats.membership(org).unwrap().habitat_id;
        let away = Vec3f::new(108., 0., 188.);
        let ball = w.lay_island_egg(away, habitat, genome.clone(), None, 0.).unwrap();
        let ball2 = w.lay_island_egg(Vec3f::new(109., 0., 188.), habitat, genome, None, 0.).unwrap();
        let start_pos = w.entity(ball).unwrap().position;
        let non_ball = w.objects.values().find(|o| o.organism_id == Some(org)).unwrap().id;

        assert!(!w.ball_at_kiln(ball));
        assert!(!w.ball_at_studio(ball));
        assert!(!w.reserve_clay_ball(Some(ball)));

        // Reject missing/invalid ball, non-egg entity, missing/wrong/forming station.
        assert!(!w.load_station_ball(WorldEntityId(999_999), studio_id));
        assert!(!w.load_station_ball(non_ball, studio_id));
        assert!(!w.load_station_ball(ball, 999_999));
        assert!(!w.load_station_ball(ball, pavilion_id));
        assert!(!w.load_station_ball(ball, forming_studio_id));
        assert!(!w.load_station_ball(ball, forming_kiln_id));
        assert_eq!(w.entity(ball).unwrap().position, start_pos);
        assert_eq!(w.island_dressing_state().unwrap().editing_ball, None);

        // Reject player-held ball.
        w.begin_player_hold(ball).unwrap();
        assert!(!w.load_station_ball(ball, studio_id));
        assert!(!w.load_station_ball(ball, kiln_id));
        assert_eq!(w.island_dressing_state().unwrap().editing_ball, None);
        w.release_player_hold().unwrap();

        // Reject creature-carried ball.
        w.objects.get_mut(&ball.raw()).unwrap().carried_by = Some(org);
        assert!(!w.load_station_ball(ball, studio_id));
        assert!(!w.load_station_ball(ball, kiln_id));
        assert_eq!(w.island_dressing_state().unwrap().editing_ball, None);
        w.objects.get_mut(&ball.raw()).unwrap().carried_by = None;

        // A missed hand-off keeps the same ball. A roof click hands it over directly.
        assert_eq!(w.entity(ball).unwrap().radius, 0.18);
        w.begin_player_hold(ball).unwrap();
        assert!(!w.dock_held_clay(ball2, studio_id));
        assert!(!w.dock_held_clay(ball, forming_studio_id));
        assert_eq!(w.player_held_object(), Some(ball));
        assert!(w.dock_held_clay(ball, studio_id));
        assert_eq!(w.player_held_object(), None);
        assert_eq!(w.island_dressing_state().unwrap().editing_ball, Some(ball));
        assert_eq!(w.entity(ball).unwrap().grounded_physical.velocity, Vec3f::ZERO);
        assert!(w.ball_at_studio(ball));
        assert!(!w.ball_at_kiln(ball));

        // Another ball cannot overwrite an active reservation.
        assert!(!w.load_station_ball(ball2, kiln_id));
        assert_eq!(w.island_dressing_state().unwrap().editing_ball, Some(ball));

        let mut edit = CreatureBlueprint::preset_biped();
        edit.auto_generate_variants();
        edit.coat.primary_rgb = [24, 180, 162];
        w.accept_clay_form(ball, edit.clone()).unwrap();
        assert!(w.fire_clay_ball(ball).is_err());

        // Release and re-reserve directly at Studio, then reload save.
        assert!(w.reserve_clay_ball(None));
        assert!(w.reserve_clay_ball(Some(ball)));
        assert!(w.fire_clay_ball(ball).is_err());
        let mut w = restore(&w);
        assert_eq!(w.island_dressing_state().unwrap().editing_ball, None);
        assert_eq!(w.island_dressing_state().unwrap().eggs[&ball.raw()].form.as_deref(), Some(&edit));

        // Load onto completed Kiln: moves, reserves, enforces cap, fires, and hatches with Studio form.
        assert!(w.load_station_ball(ball, kiln_id));
        assert!(w.ball_at_kiln(ball));
        assert!(!w.ball_at_studio(ball));
        let deadline = w.island_dressing_state().unwrap().eggs[&ball.raw()].hatch_at;
        w.set_island_hatch_limit(0);
        assert!(!w.fire_clay_ball(ball).unwrap());
        assert_eq!(w.island_dressing_state().unwrap().eggs[&ball.raw()].hatch_at, deadline);
        w.set_island_hatch_limit(5);
        assert!(w.fire_clay_ball(ball).unwrap());
        assert_eq!(w.island_dressing_state().unwrap().eggs[&ball.raw()].hatch_at, Tick::ZERO);
        assert!(w.reserve_clay_ball(None));
        let child = OrganismId(w.next_organism_id);
        w.hatch_island_eggs().unwrap();
        assert_eq!(w.island_dressing_state().unwrap().clay_forms.get(&child.raw()).map(Arc::as_ref), Some(&edit));
    }

    #[test]
    fn flush_studio_and_kiln_keep_editing_firing_and_multi_ball_loading_distinct() {
        let config = CanonicalNewGameConfig::phase3(20261209, 4).unwrap();
        let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut w = create_canonical_new_game(&config, &foundation).unwrap().world;
        w.enable_island_v2_for_new_game().unwrap();

        let mut pair = None;
        'search: for x in 65..130 {
            for z in 162..205 {
                let kiln = Piece {
                    kind: "egg_incubator_cradle".into(),
                    x: x as f32,
                    z: z as f32,
                    yaw: 0.,
                    scale: 1.,
                    born: 0,
                };
                let studio =
                    Piece { kind: "studio".into(), x: x as f32 + 2.8, z: z as f32, yaw: 0., scale: 1., born: 0 };
                if w.preview_piece(&kiln, None).is_ok() && w.preview_piece(&studio, None).is_ok() {
                    pair = Some((kiln, studio));
                    break 'search;
                }
            }
        }
        let (kiln_piece, studio_piece) = pair.expect("flush site");
        w.shape_island(Shape::Place(kiln_piece, None)).unwrap();
        let kiln_id = w.village_snapshot().latest();
        w.advance_shaping(3.0, Some(kiln_id), None).unwrap();
        w.shape_island(Shape::Place(studio_piece, None)).unwrap();
        let studio_id = w.village_snapshot().latest();
        w.advance_shaping(3.0, Some(studio_id), None).unwrap();

        let org = OrganismId(1);
        let genome = w.organism_registry.get(org).unwrap().genome().clone();
        let habitat = w.habitats.membership(org).unwrap().habitat_id;
        let ball_a = w.lay_island_egg(Vec3f::new(108., 0., 188.), habitat, genome.clone(), None, 0.).unwrap();
        let ball_b = w.lay_island_egg(Vec3f::new(109., 0., 188.), habitat, genome, None, 0.).unwrap();

        // Load two balls onto the flush Studio: neither becomes fireable, and they do not overlap.
        assert!(w.load_station_ball(ball_a, studio_id));
        assert!(w.ball_at_studio(ball_a));
        assert!(!w.ball_at_kiln(ball_a));
        assert!(w.fire_clay_ball(ball_a).is_err());
        assert!(w.reserve_clay_ball(None));

        assert!(w.load_station_ball(ball_b, studio_id));
        assert!(w.ball_at_studio(ball_b));
        assert!(!w.ball_at_kiln(ball_b));
        let pos_a = w.entity(ball_a).unwrap().position;
        let pos_b = w.entity(ball_b).unwrap().position;
        assert!((pos_a.x - pos_b.x).hypot(pos_a.z - pos_b.z) >= 2. * CLAY_BALL_RADIUS);
        assert!(w.reserve_clay_ball(None));

        // Load both balls onto the flush Kiln: both are fireable, neither overlaps nor drifts into the Studio.
        assert!(w.load_station_ball(ball_a, kiln_id));
        assert!(w.ball_at_kiln(ball_a));
        assert!(!w.ball_at_studio(ball_a));
        assert!(w.fire_clay_ball(ball_a).unwrap());
        assert!(w.reserve_clay_ball(None));

        assert!(w.load_station_ball(ball_b, kiln_id));
        assert!(w.ball_at_kiln(ball_b));
        assert!(!w.ball_at_studio(ball_b));
        let kpos_a = w.entity(ball_a).unwrap().position;
        let kpos_b = w.entity(ball_b).unwrap().position;
        assert!((kpos_a.x - kpos_b.x).hypot(kpos_a.z - kpos_b.z) >= 2. * CLAY_BALL_RADIUS);
        assert!(w.fire_clay_ball(ball_b).unwrap());
    }

    fn custom_studio_blueprint(name: &str, primary: [u8; 3], baby: [u8; 3]) -> Arc<CreatureBlueprint> {
        let mut bp = CreatureBlueprint::preset_kilnivore();
        bp.name = name.into();
        bp.auto_generate_variants();
        bp.coat.primary_rgb = primary;
        bp.variants.as_mut().unwrap().baby.coat.primary_rgb = baby;
        assert!(bp.validate().is_ok());
        Arc::new(bp)
    }

    fn studio_id_of(w: &HeadlessWorld) -> u64 {
        w.village_snapshot().pieces.iter().find_map(|(&id, p)| (p.kind == "studio").then_some(id)).unwrap()
    }

    fn kiln_id_of(w: &HeadlessWorld) -> u64 {
        w.village_snapshot()
            .pieces
            .iter()
            .find_map(|(&id, p)| (p.kind == "egg_incubator_cradle").then_some(id))
            .unwrap()
    }

    #[test]
    fn studio_ball_spots_clear_the_walls_and_stay_within_editing_reach() {
        let mut world = HeadlessWorld::new(20261226);
        world.enable_island_v2_for_new_game().unwrap();
        let id = studio_id_of(&world);
        let mut village = (*world.village_snapshot()).clone();
        for yaw in [0., std::f32::consts::FRAC_PI_3, std::f32::consts::PI] {
            village.pieces.get_mut(&id).unwrap().yaw = yaw;
            let studio = &village.pieces[&id];
            let spot = world
                .station_ball_spot(&village, studio, [studio.x, studio.z], None, CLAY_BALL_RADIUS, None)
                .expect("a clear Studio doorstep");
            let edge = studio.distance(spot.x, spot.z);
            assert!(
                (CLAY_BALL_RADIUS..=STUDIO_BALL_REACH).contains(&edge),
                "yaw {yaw} wall clearance {edge} at {spot:?}"
            );
        }
    }

    #[test]
    fn create_studio_ball_uses_fresh_founder_genome_for_island_brain_family() {
        let nano_cfg = CanonicalNewGameConfig::phase3(20261211, 2).unwrap();
        let nano_foundation = FoundationWeightAsset::builtin_nano512_v1(nano_cfg.sensor_profile).unwrap();
        let mut nano_world = create_canonical_new_game(&nano_cfg, &nano_foundation).unwrap().world;
        nano_world.enable_island_v2_for_new_game().unwrap();

        let mut n2048_cfg = CanonicalNewGameConfig::phase3(20261212, 2).unwrap();
        n2048_cfg.brain_class = alife_core::BrainScaleTier::Standard2048;
        let n2048_foundation = FoundationWeightAsset::builtin_n2048_v1(n2048_cfg.sensor_profile).unwrap();
        let mut n2048_builtin_world =
            crate::create_canonical_new_game_builtin_n2048(&n2048_cfg, &n2048_foundation).unwrap().world;
        n2048_builtin_world.enable_island_v2_for_new_game().unwrap();

        // The built-in blob is selected by the built-in ABI. An external
        // candidate must be compiled against the actual resident coordinates,
        // exactly as in the live policy transition fixture.
        use alife_core::{BrainCapacityClass, DevelopmentState, NormalizedScalar, PhenotypeCompiler};
        let draft = crate::create_canonical_new_game_with_n2048_candidate(&n2048_cfg, &n2048_foundation).unwrap();
        let brain = draft.world.organism_registry.iter().next().unwrap().phenotype().brain_genome.clone();
        let dev = DevelopmentState::new(brain.id, Tick::ZERO, NormalizedScalar::new(1.).unwrap());
        let expressed = PhenotypeCompiler::compile_testing_procedural_baseline(
            &brain,
            &BrainCapacityClass::n2048(),
            &dev,
            n2048_cfg.sensor_profile,
        )
        .unwrap();
        let candidate = FoundationWeightAsset::from_phenotype_for_genetic_birth(&expressed).unwrap();
        let (_, inputs) = PhenotypeCompiler::compile_n2048_foundation_candidate(brain, dev, candidate).unwrap();
        let mut n2048_cand_world =
            crate::create_canonical_new_game_with_n2048_checkpoint(&n2048_cfg, &inputs).unwrap().world;
        n2048_cand_world.enable_island_v2_for_new_game().unwrap();

        for (label, mut w) in
            [("nano512", nano_world), ("n2048-builtin", n2048_builtin_world), ("n2048-candidate", n2048_cand_world)]
        {
            let studio_id = studio_id_of(&w);
            let before_residents: Vec<_> = w
                .organism_registry
                .iter()
                .map(|r| {
                    (
                        r.organism_id(),
                        r.genome().id,
                        r.genome().lineage_id,
                        r.biochemistry().body.energy,
                        r.biochemistry().body.health,
                        r.pregnancy().cloned(),
                    )
                })
                .collect();
            let resident_genome = w.organism_registry.get(OrganismId(1)).unwrap().genome().clone();
            let bp = custom_studio_blueprint("StudioClay", [31, 174, 152], [68, 112, 204]);

            let ball = w.create_studio_ball(studio_id, bp.clone()).expect(label);
            assert!(w.ball_at_studio(ball), "{label}");
            assert!(!w.ball_at_kiln(ball), "{label}");
            assert_eq!(w.island_dressing_state().unwrap().editing_ball, None, "{label}");

            let body = w.entity(ball).unwrap();
            assert_eq!(body.radius, CLAY_BALL_RADIUS, "{label}");
            assert_eq!(body.grounded_physical.velocity, Vec3f::ZERO, "{label}");
            let terrain = w.terrain().unwrap();
            assert!(terrain.walkable(body.position.x, body.position.z), "{label}");
            assert!(terrain.surface().bed_height(body.position.x, body.position.z).is_some_and(|h| h > 0.), "{label}");
            assert!(crate::island_climate::water_at(terrain, body.position.x, body.position.z).is_none(), "{label}");

            let egg = &w.island_dressing_state().unwrap().eggs[&ball.raw()];
            assert_eq!(egg.form.as_ref(), Some(&bp), "{label}");
            assert_eq!(egg.provision, 0.0, "{label}");
            assert_eq!(egg.habitat, crate::HabitatId::DEFAULT_WILD, "{label}");
            assert!(egg.appearance.is_some_and(|a| a.validate().is_ok()), "{label}");
            assert!(egg.hatch_at.raw() > w.tick.raw(), "{label}");
            assert!(egg.genome.parent_genome_ids.is_empty(), "{label}");
            assert!(!egg.genome.provenance.ordinary_birth, "{label}");
            assert_eq!(egg.genome.foundation, resident_genome.foundation, "{label}");
            assert!(egg.genome.compatible_n2048_foundation_assets(&resident_genome), "{label}");
            if let Some(asset) = &egg.genome.n2048_foundation_candidate {
                let brain = egg.genome.express().unwrap().brain_genome;
                let dev = DevelopmentState::new(brain.id, Tick::ZERO, NormalizedScalar::new(1.).unwrap());
                PhenotypeCompiler::compile_n2048_foundation_candidate(brain, dev, asset.clone()).unwrap();
            }
            assert!(
                alife_core::CreatureGenome::reproduce(&resident_genome, &egg.genome, 0x57D1_0001).is_ok(),
                "{label}"
            );

            // Existing residents are untouched: no energy subtraction, no fake family relationship.
            for (org, gid, lid, energy, health, preg) in before_residents {
                assert_ne!(egg.genome.id, gid, "{label}");
                assert_ne!(egg.genome.lineage_id, lid, "{label}");
                let r = w.organism_registry.get(org).unwrap();
                assert_eq!(r.biochemistry().body.energy, energy, "{label}");
                assert_eq!(r.biochemistry().body.health, health, "{label}");
                assert_eq!(r.pregnancy(), preg.as_ref(), "{label}");
            }

            // Creating a second ball at the same Studio leaves the first ball untouched and unstacked.
            let bp2 = custom_studio_blueprint("StudioClayTwo", [210, 96, 48], [188, 144, 62]);
            let ball2 = w.create_studio_ball(studio_id, bp2.clone()).expect(label);
            assert_ne!(ball, ball2, "{label}");
            let pos1 = w.entity(ball).unwrap().position;
            let pos2 = w.entity(ball2).unwrap().position;
            assert!((pos1.x - pos2.x).hypot(pos1.z - pos2.z) >= 2. * CLAY_BALL_RADIUS, "{label}");
            assert_eq!(w.island_dressing_state().unwrap().eggs[&ball.raw()].form.as_ref(), Some(&bp), "{label}");
            assert_eq!(w.island_dressing_state().unwrap().eggs[&ball2.raw()].form.as_ref(), Some(&bp2), "{label}");
            assert_ne!(
                w.island_dressing_state().unwrap().eggs[&ball.raw()].genome.id,
                w.island_dressing_state().unwrap().eggs[&ball2.raw()].genome.id,
                "{label}"
            );
        }
    }

    #[test]
    fn create_studio_ball_blocked_cases_leave_world_unchanged() {
        let config = CanonicalNewGameConfig::phase3(20261213, 2).unwrap();
        let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let valid_bp = custom_studio_blueprint("ValidClay", [42, 160, 140], [88, 120, 190]);

        // Non-island world is rejected without mutation.
        let mut plain = create_canonical_new_game(&config, &foundation).unwrap().world;
        let plain_sig = plain.canonical_signature_digest().unwrap();
        assert!(plain.create_studio_ball(1, valid_bp.clone()).is_err());
        assert_eq!(plain.canonical_signature_digest().unwrap(), plain_sig);

        // Empty island with no residents or eggs cannot infer a brain family.
        let mut empty_island = HeadlessWorld::new(715);
        empty_island.enable_island_v2_for_new_game().unwrap();
        let empty_studio = studio_id_of(&empty_island);
        let empty_sig = empty_island.canonical_signature_digest().unwrap();
        assert!(empty_island.create_studio_ball(empty_studio, valid_bp.clone()).is_err());
        assert_eq!(empty_island.canonical_signature_digest().unwrap(), empty_sig);

        // Island world with residents: test invalid blueprint, missing/wrong/forming piece, object limit, crowded Studio.
        let mut w = create_canonical_new_game(&config, &foundation).unwrap().world;
        w.enable_island_v2_for_new_game().unwrap();
        let studio_id = studio_id_of(&w);
        let kiln_id = kiln_id_of(&w);
        let pavilion_id = w
            .village_snapshot()
            .pieces
            .iter()
            .find_map(|(&id, p)| (p.kind == "hearth_pavilion").then_some(id))
            .unwrap();

        // Place a forming Studio.
        let mut forming_site = None;
        'find_forming: for x in (68..130).step_by(6) {
            for z in (164..202).step_by(6) {
                let candidate = Piece { kind: "studio".into(), x: x as f32, z: z as f32, yaw: 0., scale: 1., born: 0 };
                if w.preview_piece(&candidate, None).is_ok() {
                    forming_site = Some(candidate);
                    break 'find_forming;
                }
            }
        }
        w.shape_island(Shape::Place(forming_site.expect("forming studio site"), None)).unwrap();
        let forming_studio_id = w.village_snapshot().latest();

        let mut bad_name = (*valid_bp).clone();
        bad_name.name = "   ".into();
        let mut bad_coat = (*valid_bp).clone();
        bad_coat.coat.marking_density = f32::NAN;

        let snapshot = |w: &HeadlessWorld| {
            (
                w.next_entity_id,
                w.objects.len(),
                w.island_dressing_state().unwrap().eggs.len(),
                w.island_dressing_state().unwrap().care.len(),
                w.island_dressing_state().unwrap().editing_ball,
                w.canonical_signature_digest().unwrap(),
            )
        };
        let baseline = snapshot(&w);
        assert!(w.create_studio_ball(studio_id, Arc::new(bad_name)).is_err());
        assert!(w.create_studio_ball(studio_id, Arc::new(bad_coat)).is_err());
        assert!(w.create_studio_ball(999_999, valid_bp.clone()).is_err());
        assert!(w.create_studio_ball(kiln_id, valid_bp.clone()).is_err());
        assert!(w.create_studio_ball(pavilion_id, valid_bp.clone()).is_err());
        assert!(w.create_studio_ball(forming_studio_id, valid_bp.clone()).is_err());
        assert_eq!(snapshot(&w), baseline);

        // World object limit reached -> blocked with no partial mutation.
        let saved_cap = w.ecology.config.max_world_objects;
        w.ecology.config.max_world_objects = w.objects.len();
        let at_cap = snapshot(&w);
        assert!(w.create_studio_ball(studio_id, valid_bp.clone()).is_err());
        assert_eq!(snapshot(&w), at_cap);
        w.ecology.config.max_world_objects = saved_cap;

        // Fill all valid spots at the Studio until crowded -> next creation is rejected cleanly.
        let mut created = Vec::new();
        for _ in 0..32 {
            match w.create_studio_ball(studio_id, valid_bp.clone()) {
                Ok(id) => {
                    assert!(w.ball_at_studio(id));
                    assert!(!w.ball_at_kiln(id));
                    created.push(id);
                }
                Err(_) => break,
            }
        }
        assert!(!created.is_empty());
        assert!(created.len() <= 25);
        let crowded = snapshot(&w);
        assert!(w.create_studio_ball(studio_id, valid_bp).is_err());
        assert_eq!(snapshot(&w), crowded);
    }

    #[test]
    fn create_studio_ball_supports_editing_save_restore_firing_hatch_and_inheritance() {
        let config = CanonicalNewGameConfig::phase3(20261214, 2).unwrap();
        let foundation = FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut w = create_canonical_new_game(&config, &foundation).unwrap().world;
        w.enable_island_v2_for_new_game().unwrap();

        let mut founder_bp = CreatureBlueprint::preset_biped();
        founder_bp.auto_generate_variants();
        w.dressing_mut().clay_forms.insert(1, Arc::new(founder_bp.clone()));

        let studio_id = studio_id_of(&w);
        let kiln_id = kiln_id_of(&w);
        let initial_bp = custom_studio_blueprint("StudioOriginal", [26, 170, 150], [72, 118, 198]);

        let ball = w.create_studio_ball(studio_id, initial_bp.clone()).unwrap();
        let expected_genome = w.island_dressing_state().unwrap().eggs[&ball.raw()].genome.clone();
        let expected_appearance = w.island_dressing_state().unwrap().eggs[&ball.raw()].appearance;

        // Reserve and edit at the Studio; firing at Studio is rejected.
        assert!(w.reserve_clay_ball(Some(ball)));
        let mut edited = (*initial_bp).clone();
        edited.coat.primary_rgb = [194, 82, 54];
        edited.variants.as_mut().unwrap().baby.coat.primary_rgb = [220, 134, 72];
        w.accept_clay_form(ball, edited.clone()).unwrap();
        assert!(w.fire_clay_ball(ball).is_err());
        assert!(w.reserve_clay_ball(None));

        // Save and restore before firing preserves ball, form, genome, and appearance.
        let mut w = restore(&w);
        assert!(w.ball_at_studio(ball));
        assert!(!w.ball_at_kiln(ball));
        assert_eq!(w.island_dressing_state().unwrap().editing_ball, None);
        let restored_egg = &w.island_dressing_state().unwrap().eggs[&ball.raw()];
        assert_eq!(restored_egg.form.as_deref(), Some(&edited));
        assert_eq!(restored_egg.genome, expected_genome);
        assert_eq!(restored_egg.appearance, expected_appearance);

        // Load onto Kiln, enforce hatch limit, fire, save/restore, and hatch.
        assert!(w.load_station_ball(ball, kiln_id));
        assert!(w.ball_at_kiln(ball));
        assert!(!w.ball_at_studio(ball));
        let deadline = w.island_dressing_state().unwrap().eggs[&ball.raw()].hatch_at;
        w.set_island_hatch_limit(2);
        assert!(!w.fire_clay_ball(ball).unwrap());
        assert_eq!(w.island_dressing_state().unwrap().eggs[&ball.raw()].hatch_at, deadline);

        w.set_island_hatch_limit(5);
        assert!(w.fire_clay_ball(ball).unwrap());
        assert_eq!(w.island_dressing_state().unwrap().eggs[&ball.raw()].hatch_at, Tick::ZERO);
        assert!(w.reserve_clay_ball(None));

        let mut w = restore(&w);
        let child = OrganismId(w.next_organism_id);
        w.hatch_island_eggs().unwrap();
        w.validate_organism_bindings().unwrap();
        assert!(!w.island_dressing_state().unwrap().eggs.contains_key(&ball.raw()));

        let child_record = w.organism_registry.get(child).unwrap();
        assert!(child_record.lifecycle().is_alive());
        assert_eq!(child_record.genome(), &expected_genome);
        let baby = w.entity(child_record.world_entity_id()).unwrap().position;
        let village = w.village_snapshot();
        let kiln = &village.pieces[&kiln_id];
        assert!(kiln.distance(baby.x, baby.z) >= 0.38);
        assert!(w.terrain().unwrap().walkable(baby.x, baby.z));
        assert!(w.island_water_at(baby.x, baby.z).is_none());
        assert!(child_record.genome().parent_genome_ids.is_empty());
        assert_eq!(child_record.birth_appearance(), expected_appearance);
        assert_eq!(w.habitats.membership(child).unwrap().habitat_id, crate::HabitatId::DEFAULT_WILD);
        assert_eq!(w.island_dressing_state().unwrap().clay_forms.get(&child.raw()).map(Arc::as_ref), Some(&edited));

        // Save/restore after hatch preserves hatched creature's Studio form and allows next-gen inheritance.
        let mut w = restore(&w);
        assert_eq!(w.island_dressing_state().unwrap().clay_forms.get(&child.raw()).map(Arc::as_ref), Some(&edited));
        let mate = OrganismId(1);
        let next_genome = alife_core::CreatureGenome::reproduce(
            w.organism_registry.get(child).unwrap().genome(),
            w.organism_registry.get(mate).unwrap().genome(),
            0x57D1_0002,
        )
        .unwrap();
        let at = w.building_position(Building::Kiln);
        let next_ball = w
            .lay_island_egg(Vec3f::new(at.x + 0.9, at.y, at.z), crate::HabitatId::DEFAULT_WILD, next_genome, None, 0.)
            .unwrap();
        w.inherit_clay_form(next_ball, child, mate);
        let expected_blend = blend(&edited, &founder_bp, w.seed ^ next_ball.raw().rotate_left(23));
        assert_eq!(w.island_dressing_state().unwrap().eggs[&next_ball.raw()].form.as_deref(), Some(&expected_blend));
    }
}
