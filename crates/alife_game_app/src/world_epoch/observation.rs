//! Observe only committed gameplay ticks. A birth is identified by its egg genome,
//! never by a decline in egg count (scavenging and hatching can coincide).
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

use alife_archive::{LineageLibrary, LineageLibraryConfig};
use alife_core::{KinScentLoci, OrganismId, PassiveBodyUpkeepPolicy, PhysicalContactKind, SleepPhase};
use alife_world::{
    ActionPhase, AppearanceSex, FoodStage, FoodVariety, HeadlessActionIds, HeadlessWorld, WorldObjectKind,
    WorldOrganismRecord, KIN_SOOTHE_THRESHOLD, RIVAL_DISLIKE_THRESHOLD,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::{check, Result};
use crate::{GpuLiveBrainRuntime, LiveBrainTickSummary};

pub(super) fn edible(world: &HeadlessWorld) -> usize {
    world
        .object_snapshot_map()
        .values()
        .filter(|o| {
            o.kind == WorldObjectKind::Food
                && !o.consumed
                && o.hazard_pain <= 0.0
                && o.nutrition > 0.0
                && world.island_food(o.id).is_none_or(|f| {
                    !matches!(f.stage, FoodStage::Spoiled | FoodStage::Composted)
                        && !matches!(f.variety, FoodVariety::SpoiledFood | FoodVariety::VenomPuffShroom)
                })
        })
        .count()
}

#[derive(Default, Serialize, Deserialize)]
struct Feeding {
    bites: u64,
    attempts_failed: u64,
    positive_energy_transitions: u64,
    hunger_relief_transitions: u64,
    first: Option<u64>,
    last: Option<u64>,
    longest_gap_between_bites: u64,
    last_sleep: Option<u64>,
    post_sleep_meals: u64,
    distinct_targets: BTreeSet<u64>,
}

impl Feeding {
    fn consume(&mut self, tick: u64, target: Option<u64>) {
        self.bites += 1;
        self.first.get_or_insert(tick);
        if let Some(previous) = self.last.replace(tick) {
            self.longest_gap_between_bites = self.longest_gap_between_bites.max(tick - previous);
            self.post_sleep_meals += u64::from(self.last_sleep.is_some_and(|s| previous < s && s < tick));
        }
        if let Some(target) = target {
            self.distinct_targets.insert(target);
        }
    }

    fn repeated(&self) -> bool {
        self.first.zip(self.last).is_some_and(|(first, last)| last >= first + 120)
    }
}

#[derive(Default, Serialize, Deserialize)]
struct Peer {
    genetic_similarity: f32,
    encounters: u32,
    peak_familiarity: f32,
    last_familiarity: f32,
    last_effective_affinity: f32,
    last_encounter: u64,
    first_exit_from_rival_band: Option<u64>,
    first_entry_into_soothing_band: Option<u64>,
}

#[derive(Default, Serialize, Deserialize)]
struct SleepDetail {
    from_tick: u64,
    physical_ticks: u64,
    physical_bouts: u64,
    last_physical_sleep: Option<u64>,
    scheduler_ticks: u64,
}

impl SleepDetail {
    fn observe(&mut self, tick: u64, body_sleeping: bool, scheduled: bool) {
        if body_sleeping {
            self.physical_bouts += u64::from(self.last_physical_sleep != tick.checked_sub(1) || tick == 0);
            self.last_physical_sleep = Some(tick);
            self.physical_ticks += 1;
        }
        self.scheduler_ticks += u64::from(scheduled);
    }
}

// Read these counters from the scheduler itself. A creature can complete
// a cycle and die between two population snapshots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct ObservedCycles {
    completed: u32,
    last_consolidated_cycle_id: u64,
}

impl From<alife_core::SleepState> for ObservedCycles {
    fn from(state: alife_core::SleepState) -> Self {
        Self { completed: state.cycles_completed, last_consolidated_cycle_id: state.last_consolidated_cycle_id }
    }
}

#[derive(Default, Serialize, Deserialize)]
struct Experience {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    native_cycles: Option<ObservedCycles>,
    sealed: u64,
    learning_receipts: u64,
    nonzero_learning_receipts: u64,
    max_abs_weight_delta: f32,
    memory_updates: u64,
    topology_updates: u64,
    last_consolidated_tick: Option<u64>,
    lifetime_memories: u32,
    fast_memories: u32,
    sleep_ticks: u64,
    sleep_bouts: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sleep_detail: Option<SleepDetail>,
    heard_tokens: u64,
    utterances: u64,
    peers: BTreeMap<u64, Peer>,
}

#[derive(Serialize, Deserialize)]
struct Life {
    id: u64,
    genome_id: u64,
    lineage_id: u64,
    parents: Vec<u64>,
    generation: u32,
    founder_ids: BTreeSet<u64>,
    egg: Option<u64>,
    birth_tick: u64,
    birth_manifest: String,
    sex: AppearanceSex,
    genome_mutations: usize,
    appearance_mutations: u16,
    chemistry: Value,
    scent: [f32; alife_core::KIN_SCENT_CHANNELS],
    reference_lifespan_ticks: u64,
    age_ticks: u64,
    last_seen_alive: u64,
    last_energy: f32,
    last_health: f32,
    peak_hunger: f32,
    peak_fear: f32,
    peak_cortisol: f32,
    puberty: Option<u64>,
    adulthood: Option<u64>,
    premature_drive_ticks: u64,
    retired_drive_ticks: u64,
    death_tick: Option<u64>,
    life_manifest: Option<String>,
    feeding: Feeding,
    experience: Experience,
}

impl Life {
    fn check_sleep(
        &self,
        state: alife_core::SleepState,
        body_sleeping: bool,
        scheduled: bool,
        cycle_id: u64,
        bound_start: Option<u64>,
    ) -> Result<()> {
        let x = &self.experience;
        let tick = self.last_seen_alive;
        let pristine = tick == 0
            && !body_sleeping
            && !scheduled
            && cycle_id == 0
            && state == alife_core::SleepState::awake_at(alife_core::Tick::ZERO)
            && x.sleep_ticks == 0
            && x.sleep_bouts == 0
            && self.feeding.last_sleep.is_none();
        // An older publication may lack either counter set. When present,
        // each must still agree with the resident at the sealed boundary.
        let optional = bound_start.is_none() || pristine;
        match x.native_cycles {
            Some(cycles) => check(cycles == state.into(), "sleep counter mismatch")?,
            None => check(optional, "missing native sleep counters")?,
        }
        let Some(detail) = &x.sleep_detail else {
            return check(optional, "missing resident sleep detail");
        };
        // A legacy continuation can start separate counts after birth. Only
        // the observed interval is known, and physical and scheduled ticks overlap.
        check(
            (self.birth_tick..=tick).contains(&detail.from_tick)
                && bound_start.is_none_or(|start| {
                    detail.from_tick == self.birth_tick
                        || (self.birth_tick <= start && detail.from_tick <= start.saturating_add(1))
                }),
            "invalid sleep observation interval",
        )?;
        let span = (tick - detail.from_tick).saturating_add(1);
        let prior = detail.from_tick - self.birth_tick;
        let minimum = detail.physical_ticks.max(detail.scheduler_ticks);
        let maximum = prior.saturating_add(span.min(detail.physical_ticks.saturating_add(detail.scheduler_ticks)));
        check(
            detail.physical_bouts <= detail.physical_ticks
                && (detail.physical_ticks > 0) == detail.last_physical_sleep.is_some()
                && detail.last_physical_sleep.is_none_or(|last| {
                    (detail.from_tick..=tick).contains(&last)
                        && detail.physical_ticks <= (last - detail.from_tick).saturating_add(1)
                })
                && (detail.last_physical_sleep == Some(tick)) == body_sleeping
                && detail.scheduler_ticks <= span
                && (cycle_id != 0 || detail.scheduler_ticks == 0)
                && (if scheduled { detail.scheduler_ticks > 0 } else { detail.scheduler_ticks < span })
                && (self.feeding.last_sleep == Some(tick)) == (body_sleeping || scheduled)
                && (minimum..=maximum).contains(&x.sleep_ticks),
            "resident sleep detail mismatch",
        )
    }

    fn observe(&mut self, world: &HeadlessWorld, record: &WorldOrganismRecord) {
        let bio = record.biochemistry();
        let tick = world.tick().raw();
        let drives = &bio.homeostasis.drives;
        self.last_seen_alive = tick;
        self.age_ticks = bio.development.age_ticks.raw();
        self.last_energy = bio.body.energy;
        self.last_health = bio.body.health;
        self.peak_hunger = self.peak_hunger.max(drives.hunger);
        self.peak_fear = self.peak_fear.max(drives.fear);
        self.peak_cortisol = self.peak_cortisol.max(bio.homeostasis.hormones.cortisol);
        if bio.development.puberty_reached {
            self.puberty.get_or_insert(tick);
        } else if drives.reproductive_drive != 0.0 {
            self.premature_drive_ticks += 1;
        }
        self.retired_drive_ticks += u64::from(drives.extension[1] != 0.0);
        if self.age_ticks >= u64::from(record.phenotype().development.maturation_duration_ticks) {
            self.adulthood.get_or_insert(tick);
        }
        let scheduled = record.sleep_phase() != SleepPhase::Awake;
        let detail = self
            .experience
            .sleep_detail
            .get_or_insert_with(|| SleepDetail { from_tick: tick, ..SleepDetail::default() });
        detail.observe(tick, bio.body.sleeping, scheduled);
        if scheduled || bio.body.sleeping {
            self.experience.sleep_bouts += u64::from(self.feeding.last_sleep != tick.checked_sub(1));
            self.experience.sleep_ticks += 1;
            self.feeding.last_sleep = Some(tick);
        }
        let observer = record.organism_id();
        for peer in world.organism_registry().iter() {
            let other = peer.organism_id();
            let Some(state) = world.peer_scent_familiarity(observer, other) else { continue };
            let Some(scent) = peer.phenotype().kin_scent else { continue };
            let Some(affinity) = world.effective_peer_scent_affinity(observer, other, world.tick()) else { continue };
            let row = self.experience.peers.entry(other.raw()).or_insert_with(|| Peer {
                genetic_similarity: KinScentLoci::similarity(self.scent, scent),
                ..Peer::default()
            });
            row.encounters = state.encounters;
            row.last_encounter = state.last_interaction_tick.raw();
            row.last_familiarity = state.at_tick(world.tick()).familiarity;
            row.last_effective_affinity = affinity;
            row.peak_familiarity = row.peak_familiarity.max(row.last_familiarity);
            if row.genetic_similarity < RIVAL_DISLIKE_THRESHOLD && affinity >= RIVAL_DISLIKE_THRESHOLD {
                row.first_exit_from_rival_band.get_or_insert(tick);
            }
            if row.genetic_similarity < KIN_SOOTHE_THRESHOLD && affinity >= KIN_SOOTHE_THRESHOLD {
                row.first_entry_into_soothing_band.get_or_insert(tick);
            }
        }
    }

    fn observe_action(
        &mut self,
        patches: &[alife_core::ExperiencePatch],
        row: &LiveBrainTickSummary,
        tick: u64,
    ) -> Result<()> {
        self.experience.sealed += u64::from(row.patch_sealed);
        self.experience.memory_updates += u64::from(row.memory_updates);
        self.experience.topology_updates += u64::from(row.topology_updates);
        let Some(motor) = &row.motor_execution else { return Ok(()) };
        for channel in &motor.channel_receipts {
            if channel.command.primitive != HeadlessActionIds::EAT {
                continue;
            }
            if channel.phase == ActionPhase::Attempt {
                self.feeding.attempts_failed += 1;
            }
            if channel.phase != ActionPhase::Completed || channel.physical.contact != PhysicalContactKind::Consumed {
                continue;
            }
            let patch = patches
                .iter()
                .find(|p| {
                    p.header().organism_id == row.organism_id
                        && Some(p.header().sequence_id.raw()) == row.patch_sequence_id
                })
                .ok_or("consumed bite without its sealed experience")?;
            self.feeding.consume(tick, channel.physical.target_entity.map(|id| id.raw()));
            if let Some(change) = &patch.outcome().measured_physiology {
                self.feeding.positive_energy_transitions +=
                    u64::from(change.after.body.energy > change.before.body.energy);
                self.feeding.hunger_relief_transitions +=
                    u64::from(change.after.homeostasis.drives.hunger < change.before.homeostasis.drives.hunger);
            }
        }
        Ok(())
    }

    // An inventory for inspection. No ranking, fitness calculation or promotion.
    fn candidate(&self, tick: u64) -> bool {
        self.death_tick.is_none()
            && self.last_seen_alive == tick
            && self.adulthood.is_some()
            && self.puberty.is_some()
            && self.last_health > 0.0
            && self.last_energy > 0.0
            && self.feeding.repeated()
            && self.feeding.post_sleep_meals > 0
            && self.feeding.positive_energy_transitions + self.feeding.hunger_relief_transitions > 0
            && self.feeding.last.is_some_and(|t| t >= tick - tick / 4)
            && self.experience.nonzero_learning_receipts > 0
            && self.premature_drive_ticks == 0
            && self.retired_drive_ticks == 0
    }
}

#[derive(Default, Serialize, Deserialize)]
pub(super) struct Observations {
    pub seed: u64,
    pub tick: u64,
    lives: BTreeMap<u64, Life>,
    eggs: BTreeMap<u64, u64>, // genome -> egg entity
    eggs_laid: u64,
    unhatched_losses: u64,
    conceptions: u64,
    at_capacity_ticks: u64,
    waiting_at_capacity_ticks: u64,
    gpu_authority_receipts: u64,
    post_seal_failures: u64,
}

impl Observations {
    pub fn new(seed: u64) -> Self {
        Self { seed, ..Self::default() }
    }

    pub fn living_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.lives.values().filter(|life| life.death_tick.is_none()).map(|life| life.id)
    }

    // A restore backfills one admission per resident. Each later retirement
    // leaves both its admission and final manifest in this segment's archive.
    pub fn archive_manifests(&self, start: u64) -> Result<u64> {
        let mut count = 0;
        for life in self.lives.values() {
            count += match life.death_tick {
                None => 1,
                Some(tick) if tick < life.birth_tick || tick > self.tick => {
                    return Err("invalid retirement tick".into())
                }
                Some(tick) if tick > start => 2,
                Some(_) => 0,
            };
        }
        Ok(count)
    }

    pub fn is_candidate(&self, id: OrganismId) -> bool {
        self.lives.get(&id.raw()).is_some_and(|l| l.candidate(self.tick))
    }

    // Earlier receipts combined physical sleep with non-awake scheduler phases.
    // Cycle IDs never decrease and every native sleep phase has a positive ID.
    // Only a zero seal therefore permits an exact historical split.
    pub fn recover_sleep_detail(&mut self, world: &HeadlessWorld) {
        for record in world.organism_registry().iter() {
            if record.sleep_cycle_id() != 0 || record.sleep_phase() != SleepPhase::Awake {
                continue;
            }
            if let Some(life) = self.lives.get_mut(&record.organism_id().raw()) {
                let x = &mut life.experience;
                x.sleep_detail.get_or_insert(SleepDetail {
                    from_tick: life.birth_tick,
                    physical_ticks: x.sleep_ticks,
                    physical_bouts: x.sleep_bouts,
                    last_physical_sleep: life.feeding.last_sleep,
                    scheduler_ticks: 0,
                });
            }
        }
    }

    pub fn match_sleep(
        &self,
        record: &WorldOrganismRecord,
        state: alife_core::SleepState,
        bound_start: Option<u64>,
    ) -> Result<()> {
        let life = self.lives.get(&record.organism_id().raw()).ok_or("unobserved resident")?;
        life.check_sleep(
            state,
            record.biochemistry().body.sleeping,
            record.sleep_phase() != SleepPhase::Awake,
            record.sleep_cycle_id(),
            bound_start,
        )
    }

    pub fn match_world(&self, world: &HeadlessWorld) -> Result<()> {
        let island = world.island_dressing_state().ok_or("missing Island ecology")?;
        check(
            self.tick == world.tick().raw()
                && self.seed == world.seed()
                && world.organism_registry().len() == self.living_ids().count()
                && self.eggs.len() == island.eggs.len()
                && island.eggs.iter().all(|(id, egg)| self.eggs.get(&egg.genome.id.raw()) == Some(id)),
            "observation boundary or eggs differ from world",
        )?;
        for record in world.organism_registry().iter() {
            let life = self.lives.get(&record.organism_id().raw()).ok_or("unobserved resident")?;
            let bio = record.biochemistry();
            check(
                life.genome_id == record.genome().id.raw()
                    && life.birth_tick == record.birth_tick().raw()
                    && life.death_tick.is_none()
                    && life.last_seen_alive == self.tick
                    && life.last_energy == bio.body.energy
                    && life.last_health == bio.body.health
                    && life.age_ticks == bio.development.age_ticks.raw()
                    && Some(life.scent) == record.phenotype().kin_scent,
                "observation and resident state differ",
            )?;
        }
        Ok(())
    }

    /// Reopen the actual library after dropping the GPU session. A continuation
    /// attaches a fresh library for that segment, including backfilled residents.
    pub fn verify_archive(&self, root: &Path, start_tick: u64, readmissions: &BTreeMap<u64, String>) -> Result<Value> {
        let library = LineageLibrary::open(LineageLibraryConfig::profile_default(root))?;
        let mut admissions = BTreeMap::new();
        let mut deaths = 0;
        for digest in library.latest_manifest_digests()? {
            let manifest = library.load_manifest(digest)?;
            let id = manifest.genetic.organism_id.raw();
            let life = self.lives.get(&id).ok_or("unknown organism in lineage archive")?;
            library.load_brain_genome(&manifest)?;
            let birth = if let Some(previous) = manifest.previous_manifest_digest {
                let stats = library.load_life_statistics(&manifest)?;
                check(
                    stats.death_tick().map(|t| t.raw()) == life.death_tick
                        && life.life_manifest.as_ref() == Some(&digest.to_string()),
                    "retirement evidence mismatch",
                )?;
                let original = library.load_manifest(previous)?;
                check(
                    original.life.is_none() && manifest.genetic == original.genetic,
                    "death manifest changed genetics",
                )?;
                deaths += 1;
                previous
            } else {
                check(life.death_tick.is_none(), "missing final life manifest")?;
                digest
            };
            // GPU restore archives the original biological birth tick. Only
            // the local manifest identity may change at the segment boundary.
            let admission = birth.to_string();
            check(
                manifest.genetic.birth_tick.raw() == life.birth_tick
                    && life.death_tick.is_none_or(|tick| tick > start_tick)
                    && &admission == readmissions.get(&id).unwrap_or(&life.birth_manifest)
                    && admissions.insert(id, admission).is_none(),
                "archive admission mismatch",
            )?;
        }
        let expected = self.lives.values().filter(|l| l.death_tick.is_none_or(|t| t > start_tick)).count();
        check(
            expected == admissions.len() && library.manifest_count()? == self.archive_manifests(start_tick)?,
            "incomplete lineage manifest set",
        )?;
        Ok(json!({"admissions": admissions, "verified_deaths": deaths, "start_tick": start_tick}))
    }

    fn birth(&mut self, record: &WorldOrganismRecord, runtime: &GpuLiveBrainRuntime) -> Result<()> {
        let id = record.organism_id().raw();
        let genome = record.genome();
        let phenotype = record.phenotype();
        let appearance = record.birth_appearance().ok_or("missing birth appearance")?;
        let founder = self.tick == 0;
        let mut parents = vec![];
        let mut founder_ids = BTreeSet::new();
        let mut generation = 1;
        let egg = if founder {
            founder_ids.insert(id);
            None
        } else {
            check(genome.parent_genome_ids.len() == 2, "hatchling without two parents")?;
            for parent in &genome.parent_genome_ids {
                let parent = self
                    .lives
                    .values()
                    .find(|life| life.genome_id == parent.raw())
                    .ok_or("hatchling parent missing in observation history")?;
                generation = generation.max(parent.generation + 1);
                parents.push(parent.id);
                founder_ids.extend(&parent.founder_ids);
            }
            Some(self.eggs.remove(&genome.id.raw()).ok_or("birth has no matching egg genome")?)
        };
        let chemistry = &phenotype.chemistry;
        let life = Life {
            id,
            generation,
            parents,
            founder_ids,
            egg,
            genome_id: genome.id.raw(),
            lineage_id: genome.lineage_id.0,
            birth_tick: record.birth_tick().raw(),
            birth_manifest: runtime.archive_birth_manifest(record.organism_id()).ok_or("unarchived birth")?.to_string(),
            sex: appearance.sex(),
            genome_mutations: genome.provenance.mutations.len(),
            appearance_mutations: appearance.mutation_count,
            chemistry: json!({
                "genome_blake3": blake3::hash(&serde_json::to_vec(&genome.chemistry)?).to_hex().to_string(),
                "stress_baseline": chemistry.stress_baseline, "reward_sensitivity": chemistry.reward_sensitivity,
                "bonding_sensitivity": chemistry.bonding_sensitivity, "hunger_threshold": chemistry.hunger_threshold,
                "hormone_production": chemistry.hormone_production,
                "social_attention": phenotype.predisposition.social_attention, "novelty_bias": phenotype.predisposition.novelty_bias,
                "kin_scent_loci": genome.kin_scent,
            }),
            scent: phenotype.kin_scent.ok_or("missing inherited kin scent")?,
            reference_lifespan_ticks: PassiveBodyUpkeepPolicy::reference_lifespan_ticks(phenotype),
            age_ticks: 0,
            last_seen_alive: self.tick,
            last_energy: 0.,
            last_health: 0.,
            peak_hunger: 0.,
            peak_fear: 0.,
            peak_cortisol: 0.,
            puberty: None,
            adulthood: None,
            premature_drive_ticks: 0,
            retired_drive_ticks: 0,
            death_tick: None,
            life_manifest: None,
            feeding: Feeding::default(),
            experience: Experience::default(),
        };
        check(!self.lives.values().any(|existing| existing.genome_id == life.genome_id), "duplicate genome id")?;
        self.lives.insert(id, life);
        Ok(())
    }

    pub fn observe(&mut self, runtime: &GpuLiveBrainRuntime, rows: &[LiveBrainTickSummary]) -> Result<()> {
        let world = runtime.world();
        self.tick = world.tick().raw();
        let island = world.island_dressing_state().ok_or("missing Island ecology")?;
        for life in self.lives.values_mut().filter(|l| l.death_tick.is_none()) {
            let id = OrganismId(life.id);
            if world.organism_registry().get(id).is_none() {
                let receipt = runtime.archive_retirement_receipt(id).ok_or("resident lost without retirement")?;
                check(receipt.death_tick == world.tick(), "retirement tick mismatch")?;
                life.death_tick = Some(receipt.death_tick.raw());
                life.life_manifest = Some(receipt.committed_manifest_digest.to_string());
            }
        }
        for row in rows {
            let life = self.lives.get_mut(&row.organism_id.raw()).ok_or("unknown actor")?;
            check(life.death_tick.is_none(), "retired actor in live tick summary")?;
            life.observe_action(runtime.last_sealed_patches(), row, self.tick)?;
        }
        for terminal in &runtime.epoch_final_ticks {
            let row = &terminal.summary;
            let life = self.lives.get_mut(&row.organism_id.raw()).ok_or("unknown retiring actor")?;
            check(life.death_tick == Some(self.tick), "stale final action")?;
            check(!row.patch_sealed || terminal.patch.is_some(), "missing final sealed patch")?;
            life.observe_action(terminal.patch.as_slice(), row, self.tick)?;
            life.experience.native_cycles = Some(terminal.sleep.into());
            life.experience.heard_tokens = terminal.heard_tokens;
            life.experience.utterances = terminal.utterances;
        }
        let sealed = rows.iter().filter(|row| row.patch_sealed).count()
            + runtime.epoch_final_ticks.iter().filter(|entry| entry.summary.patch_sealed).count();
        check(sealed == runtime.last_gpu_authority_receipts().len(), "unaccounted GPU action")?;
        for receipt in runtime.last_learning_receipts() {
            let life = self.lives.get_mut(&receipt.handle.organism_id().raw()).ok_or("unknown learning recipient")?;
            life.experience.learning_receipts += 1;
            life.experience.nonzero_learning_receipts += u64::from(receipt.max_abs_delta > 0.);
            life.experience.max_abs_weight_delta = life.experience.max_abs_weight_delta.max(receipt.max_abs_delta);
        }
        for snapshot in runtime.live_cognitive_presentation_snapshots(rows) {
            let x = &mut self.lives.get_mut(&snapshot.organism_id.raw()).ok_or("unknown learner")?.experience;
            x.fast_memories = snapshot.fast_memory_count.unwrap_or_default();
            x.lifetime_memories = snapshot.lifetime_memory_count.unwrap_or_default();
            x.last_consolidated_tick = snapshot.last_consolidated_tick.or(x.last_consolidated_tick);
        }
        self.gpu_authority_receipts += runtime.last_gpu_authority_receipts().len() as u64;
        self.post_seal_failures += runtime.last_post_seal_learning_failures().len() as u64;
        for record in world.organism_registry().iter() {
            let id = record.organism_id().raw();
            if !self.lives.contains_key(&id) {
                self.birth(record, runtime)?;
            }
            let life = self.lives.get_mut(&id).ok_or("unknown resident")?;
            check(record.lifecycle().is_alive() && life.death_tick.is_none(), "dead resident in live population")?;
            let stats = runtime.passive_life_statistics(record.organism_id()).ok_or("missing passive statistics")?;
            life.experience.native_cycles = Some(runtime.evidence_sleep_state(record.organism_id())?.into());
            life.experience.heard_tokens = stats.heard_token_exposures();
            life.experience.utterances = stats.narration_utterances();
            life.observe(world, record);
            if record.pregnancy().is_some_and(|p| p.conceived_at == world.tick()) {
                self.conceptions += 1;
            }
        }
        // Birth processing has removed hatched eggs. Only remaining disappearances are losses.
        let before = self.eggs.len();
        self.eggs.retain(|_, id| island.eggs.contains_key(id));
        self.unhatched_losses += (before - self.eggs.len()) as u64;
        for (&id, egg) in &island.eggs {
            match self.eggs.insert(egg.genome.id.raw(), id) {
                None => self.eggs_laid += 1,
                Some(old) => check(old == id, "ambiguous egg genome")?,
            }
        }
        if world.island_hatch_limit().is_some_and(|limit| world.organism_registry().len() >= usize::from(limit)) {
            self.at_capacity_ticks += 1;
            self.waiting_at_capacity_ticks += u64::from(world.ready_island_egg_count() > 0);
        }
        Ok(())
    }

    pub fn extinct(&self) -> bool {
        self.eggs.is_empty() && self.living_ids().next().is_none()
    }

    pub fn summary(&self, world: &HeadlessWorld) -> Value {
        let lives = || self.lives.values();
        let living = || lives().filter(|life| life.death_tick.is_none());
        let total = |select: fn(&Life) -> u64| lives().map(select).sum::<u64>();
        json!({
            "seed": self.seed, "tick": self.tick, "alive": living().count(), "extinct": self.extinct(),
            "deaths": lives().count()-living().count(), "living_founders": living().filter(|l| l.generation == 1).count(),
            "generation": lives().map(|l| l.generation).max(), "living_generation": living().map(|l| l.generation).max(),
            "hatches": lives().filter(|l| l.egg.is_some()).count(), "eggs_laid": self.eggs_laid,
            "conceptions": self.conceptions, "eggs": self.eggs.len(), "unhatched_losses": self.unhatched_losses,
            "ready_eggs": world.ready_island_egg_count(), "at_capacity_ticks": self.at_capacity_ticks,
            "waiting_at_capacity_ticks": self.waiting_at_capacity_ticks, "edible": edible(world),
            "offspring_genome_mutations": total(|l| if l.egg.is_some() { l.genome_mutations as u64 } else { 0 }),
            "bites": total(|l| l.feeding.bites), "living_repeat_eaters": living().filter(|l| l.feeding.repeated()).count(),
            "bites_with_energy_gain": total(|l| l.feeding.positive_energy_transitions),
            "bites_with_hunger_relief": total(|l| l.feeding.hunger_relief_transitions),
            "living_post_sleep_eaters": living().filter(|l| l.feeding.post_sleep_meals > 0).count(),
            "living_adults": living().filter(|l| l.adulthood.is_some()).count(),
            "living_mixed_ancestry": living().filter(|l| l.founder_ids.iter().any(|&id| id <= 2) && l.founder_ids.iter().any(|&id| id > 2)).count(),
            "sleep_ticks": total(|l| l.experience.sleep_ticks),
            "heard_tokens": total(|l| l.experience.heard_tokens), "utterances": total(|l| l.experience.utterances),
            "rival_encounters": total(|l| l.experience.peers.values().filter(|p| p.genetic_similarity < RIVAL_DISLIKE_THRESHOLD).map(|p| u64::from(p.encounters)).sum()),
            "rival_exits": total(|l| l.experience.peers.values().filter(|p| p.first_exit_from_rival_band.is_some()).count() as u64),
            "learning_receipts": total(|l| l.experience.learning_receipts),
            "nonzero_learning_receipts": total(|l| l.experience.nonzero_learning_receipts),
            "gpu_authority_receipts": self.gpu_authority_receipts, "post_seal_failures": self.post_seal_failures,
            "premature_drive_ticks": total(|l| l.premature_drive_ticks), "retired_drive_ticks": total(|l| l.retired_drive_ticks),
            "candidates": living().filter(|l| l.candidate(self.tick)).map(|l| l.id).collect::<Vec<_>>(),
        })
    }
}

#[cfg(test)]
mod evidence_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_observations_do_not_imply_zero_native_cycles() {
        let mut saved = serde_json::to_value(Experience::default()).unwrap();
        assert!(saved.get("native_cycles").is_none());
        let old: Experience = serde_json::from_value(saved.clone()).unwrap();
        assert_eq!(old.native_cycles, None);
        saved["native_cycles"] = json!({"completed": 1, "last_consolidated_cycle_id": 1});
        let updated: Experience = serde_json::from_value(saved.clone()).unwrap();
        assert_eq!(updated.native_cycles.unwrap().completed, 1);
        assert_eq!(serde_json::to_value(updated).unwrap(), saved);
    }

    #[test]
    #[ignore = "Requires a hardware GPU and retires two actors in a disposable World Epoch"]
    fn retiring_actors_keep_their_last_sealed_tick_and_leave_the_live_roster() {
        use super::super::{advance, create, drain, Protocol};

        let dir = alife_storage::TemporaryDirectory::new().unwrap();
        let (mut runtime, mut observations) = create(21419, &dir.path().join("work")).unwrap();
        advance(&mut runtime, &mut observations, Protocol::Ordinary).unwrap();
        let mut registry = runtime.world().organism_registry().clone();
        let before = observations.gpu_authority_receipts;
        // Fault fixture only. Terminal wear is injected while the two actors
        // are still alive so that they act and retire on the very same tick.
        for raw in [1, 4] {
            let id = OrganismId(raw);
            registry
                .with_biology_mut(id, |bio| {
                    // Health is derived from organ integrity. Keep the record valid until the world retires it.
                    bio.body.set_health(0.0)?;
                    Ok(())
                })
                .unwrap();
            runtime.world_mut().replace_organism_record_exact(registry.get(id).unwrap().clone()).unwrap();
        }
        advance(&mut runtime, &mut observations, Protocol::Ordinary).unwrap();
        assert_eq!(observations.gpu_authority_receipts, before + 4);
        assert_eq!(observations.living_ids().collect::<Vec<_>>(), [2, 3]);
        assert_eq!(runtime.epoch_final_ticks.len(), 2);
        for raw in [1, 4] {
            let id = OrganismId(raw);
            let life = &observations.lives[&raw];
            assert_eq!(life.death_tick, Some(2));
            assert_eq!(life.last_seen_alive, 1);
            assert_eq!(life.experience.sealed, 2);
            assert_eq!(life.experience.learning_receipts, 2);
            assert!(life.life_manifest.is_some() && life.experience.native_cycles.is_some());
            assert!(runtime.archive_retirement_receipt(id).is_some());
            assert!(runtime.last_sealed_patches().iter().all(|p| p.header().organism_id != id));
            assert!(!observations.is_candidate(id));
        }
        let saved = serde_json::to_vec(&observations).unwrap();
        let mut observations: Observations = serde_json::from_slice(&saved).unwrap();
        advance(&mut runtime, &mut observations, Protocol::Ordinary).unwrap();
        assert!(runtime.epoch_final_ticks.is_empty());
        assert_eq!(observations.lives[&1].experience.sealed, 2);
        let sealed: u64 = observations.lives.values().map(|l| l.experience.sealed).sum();
        assert_eq!(observations.gpu_authority_receipts, sealed);
        let id = OrganismId(2);
        let mut state = runtime.evidence_sleep_state(id).unwrap();
        let record = runtime.world().organism_registry().get(id).unwrap();
        observations.match_sleep(record, state, Some(0)).unwrap();
        state.cycles_completed += 1;
        assert!(observations.match_sleep(record, state, Some(0)).is_err());
        drain(&mut runtime).unwrap();
    }

    #[test]
    fn body_sleep_and_native_sleep_are_independent_and_can_overlap() {
        let mut detail = SleepDetail::default();
        detail.observe(0, false, false);
        detail.observe(1, true, false);
        detail.observe(2, true, true);
        detail.observe(3, false, true);
        let mut restored: SleepDetail = serde_json::from_slice(&serde_json::to_vec(&detail).unwrap()).unwrap();
        restored.observe(4, true, false);
        assert_eq!(restored.physical_ticks, 3);
        assert_eq!(restored.physical_bouts, 2);
        assert_eq!(restored.last_physical_sleep, Some(4));
        assert_eq!(restored.scheduler_ticks, 2);
    }

    #[test]
    fn counts_one_post_sleep_bite_per_intervening_sleep() {
        let mut f = Feeding::default();
        f.consume(10, Some(2));
        f.last_sleep = Some(10);
        f.consume(11, Some(2));
        f.last_sleep = Some(25);
        f.consume(129, Some(3));
        assert!(!f.repeated());
        f.consume(130, Some(3));
        assert!(f.repeated());
        assert_eq!(f.post_sleep_meals, 1);
        assert_eq!(f.distinct_targets.len(), 2);
    }
}
