//! Shaper experiments. Only ordinary construction and the player hand touch the world.
//! All analysis, including the interpretation of "useful", is offline.
use super::{GpuLiveBrainRuntime as Runtime, GpuLiveTickOutcome};
use crate::{
    create_canonical_new_game_runtime_with_founder, CanonicalNewGameLaunchRequest, GpuDurableSaveManifest,
    LiveBrainCausalStage, LiveBrainTickSummary, NewGameFounderSelection,
};
use alife_core::{BrainScaleTier, ConsolidationState, OrganismId, SensorProfile, SleepPhase, Vec3f, WorldEntityId};
use alife_gpu_backend::{GpuClosedLoopBackend, GpuRuntimeProfile};
use alife_world::{AssetManifest, HeadlessWorld, Piece, Shape, WorldObject};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

const SUBJECT: OrganismId = OrganismId(1);
const PEER: OrganismId = OrganismId(2);
const NEST: &str = "woven_nest_bed";
const STONE: &str = "singing_stone_plate";
const HEARTH: &str = "hearth_pavilion";

#[derive(Deserialize)]
struct Spec {
    seed: u64,
    arm: String,
    exposure: String,
    focus: usize,
    side: i8,
    lesson: usize,
    release: usize,
    probe: usize,
    sleep_limit: usize,
    #[serde(default)]
    ridge: bool,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Sites {
    nest: u64,
    toy: u64,
    fire: Option<u64>,
}
fn actor(world: &HeadlessWorld, id: OrganismId) -> &WorldObject {
    world.entity(world.organism_registry().get(id).unwrap().world_entity_id()).unwrap()
}
fn object(world: &HeadlessWorld, key: u64) -> WorldEntityId {
    world.entity_id(&format!("village-{key}")).unwrap()
}
fn piece(kind: &str, at: Vec3f, yaw: f32) -> Piece {
    Piece { kind: kind.into(), x: at.x, z: at.z, yaw, scale: 1., born: 0 }
}
fn offset(at: Vec3f, angle: f32, r: f32) -> Vec3f {
    Vec3f::new(at.x + r * angle.cos(), at.y, at.z + r * angle.sin())
}
fn place(world: &mut HeadlessWorld, p: Piece, key: Option<u64>) -> Result<u64, &'static str> {
    world.shape_island(Shape::Place(p, key))?;
    let id = key.unwrap_or_else(|| world.village_snapshot().latest());
    if key.is_none() {
        // Ordinary held construction. Finish the edit with simulation time paused.
        world.advance_shaping(3., Some(id), None).map_err(|_| "formation")?;
    }
    assert_eq!(world.village_snapshot().progress(id), 1.);
    Ok(id)
}
// An actual, open slope inside Eagle Crest. The nursery is already comfortable
// at noon. No drive edits, special weather, or action-dependent placement.
const RIDGE: [f32; 2] = [42.1875, -270.0];
fn set_down(rt: &mut Runtime, id: OrganismId, x: f32, z: f32) {
    let terrain = rt.world.terrain().unwrap();
    assert!(terrain.walkable(x, z));
    let pos = Vec3f::new(x, terrain.surface().height(x, z).unwrap(), z);
    let tick = rt.world.tick();
    let old = rt.world.clone();
    let mut expected = actor(&old, id).clone();
    expected.position = pos;
    expected.grounded_physical.velocity = Vec3f::ZERO;
    rt.begin_player_hold(expected.id).unwrap();
    rt.move_player_hold(pos).unwrap();
    assert_eq!(rt.release_player_hold().unwrap(), Some(expected.id));
    rt.world.validate_organism_bindings().unwrap();
    assert_eq!(rt.world.tick(), tick);
    assert!(rt.world.player_held_object().is_none() && rt.world.led_creature().is_none());
    assert_eq!(rt.world.object_count(), old.object_count());
    for obj in old.object_snapshot_map().values() {
        assert_eq!(rt.world.entity(obj.id), Some(if obj.id == expected.id { &expected } else { obj }));
    }
    let biology =
        |w: &HeadlessWorld| serde_json::to_value(w.organism_registry().get(id).unwrap().biochemistry()).unwrap();
    assert_eq!(biology(&old), biology(&rt.world));
}
fn install(world: &mut HeadlessWorld, pair: [Vec3f; 2], warm: Option<usize>) -> Result<Sites, &'static str> {
    let nest = place(world, piece(NEST, pair[0], 0.), None)?;
    let toy = place(world, piece(STONE, pair[1], 0.), None)?;
    let sites = Sites { nest, toy, fire: None };
    match warm {
        None => Ok(sites),
        Some(focus) => transform(world, sites, if focus == 0 { "hearth" } else { "warm_toy" }),
    }
}

// Stage only Shaper edits. Never accept a Shaper relocation of a resident as locomotion.
fn stage(
    world: &mut HeadlessWorld,
    edit: impl FnOnce(&mut HeadlessWorld) -> Result<Sites, &'static str>,
) -> Result<Sites, &'static str> {
    let mut staged = world.clone();
    let sites = edit(&mut staged)?;
    for record in world.organism_registry().iter() {
        let id = record.world_entity_id();
        let a = world.entity(id).unwrap().position;
        let b = staged.entity(id).unwrap().position;
        if (a.x, a.z) != (b.x, b.z) {
            return Err("occupied by resident");
        }
    }
    *world = staged;
    Ok(sites)
}
fn transform(w: &mut HeadlessWorld, s: Sites, mode: &str) -> Result<Sites, &'static str> {
    let n = w.entity(object(w, s.nest)).unwrap();
    let t = w.entity(object(w, s.toy)).unwrap();
    if n.carried_by.is_some() || t.carried_by.is_some() {
        return Err("carried");
    }
    let (a, b) = (n.position, t.position);
    let angle = (a.z - b.z).atan2(a.x - b.x);
    let mut next = s;
    match mode {
        "extinguished" => {
            w.shape_island(Shape::Remove(s.fire.ok_or("missing hearth")?))?;
            next.fire = None;
        }
        "reversed" => {
            // Park the same stone away from both sites during the paused exchange.
            place(w, piece(STONE, offset(b, angle, -2.2), 0.), Some(s.toy))?;
            place(w, piece(NEST, b, 0.), Some(s.nest))?;
            place(w, piece(STONE, a, 0.), Some(s.toy))?;
        }
        "moved" => {
            place(w, piece(NEST, offset(a, angle, 1.8), 0.), Some(s.nest))?;
        }
        "layout" => {
            let center = Vec3f::new((a.x + b.x) * 0.5, a.y, (a.z + b.z) * 0.5);
            let turn = angle + std::f32::consts::FRAC_PI_2;
            place(w, piece(NEST, offset(center, turn, 3.4), turn), Some(s.nest))?;
            place(w, piece(STONE, offset(center, turn, -3.2), turn), Some(s.toy))?;
        }
        "appearance" => {
            w.shape_island(Shape::Remove(s.toy))?;
            next.toy = place(w, piece("wind_chime_arch", b, std::f32::consts::FRAC_PI_2), None)?;
        }
        "warm_toy" | "hearth" => {
            // P.hearth() lies 2.01 m inward. Aim the edge of the real heat field between the sites.
            let (base, dir) = if mode == "warm_toy" { (b, angle + std::f32::consts::PI) } else { (a, angle) };
            let p = piece(HEARTH, offset(base, dir, 6.5), std::f32::consts::FRAC_PI_2 - dir);
            next.fire = Some(place(w, p, s.fire)?);
        }
        _ => unreachable!(),
    }
    Ok(next)
}

fn biology(rt: &Runtime, id: OrganismId) -> Value {
    let rec = rt.world.organism_registry().get(id).unwrap();
    let bio = rec.biochemistry();
    let o = actor(&rt.world, id);
    json!({"entity":o.id.raw(),"pos":o.position.to_array(),"yaw":o.body_yaw,"gaze":o.head_yaw,
        "alive":rec.lifecycle().is_alive(),"body":bio.body,"drives":bio.homeostasis.drives,
        "vitals":rt.world.island_vitals(id),"sleep":rt.sleep_state_for_test(id).unwrap()})
}

fn scene(rt: &Runtime, sites: Option<Sites>, social: bool) -> Value {
    let w = &rt.world;
    let prop = |key: u64| {
        let id = object(w, key);
        let o = w.entity(id).unwrap();
        json!({"id":id.raw(),"key":key,"pos":o.position.to_array(),"carried":o.carried_by.is_some(),
            "consumed":o.consumed,"care":w.island_care(id).unwrap(),"physical":o.grounded_physical})
    };
    json!({"learner":biology(rt,SUBJECT),"peer":social.then(||biology(rt,PEER)),
        "nest":sites.map(|s|prop(s.nest)),"toy":sites.map(|s|prop(s.toy)),"climate":w.island_climate(),
        "fire":sites.and_then(|s|s.fire).map(|key|w.entity(object(w,key)).unwrap().position.to_array())})
}

fn observation(rt: &Runtime, row: &LiveBrainTickSummary) -> Value {
    if !row.patch_sealed {
        return Value::Null;
    }
    let id = row.organism_id;
    assert!(row.causal_stages.contains(&LiveBrainCausalStage::GpuBrainTick));
    assert_eq!(row.learning_updates, 1);
    let patch = rt.latest_sealed_patch_for(id).unwrap();
    assert_eq!(Some(patch.header().sequence_id.raw()), row.patch_sequence_id);
    assert_eq!(patch.header().world_tick, row.world_tick_before);
    assert_eq!(patch.outcome().outcome_tick, row.world_tick_after);
    let handle = rt.evidence_handle(id).unwrap();
    let proof = rt.last_learning_receipts().iter().find(|r| r.handle == handle).unwrap();
    assert_eq!(proof.sequence_id, patch.header().sequence_id);
    assert_eq!(proof.hardware_receipt_generation, rt.backend.hardware_receipt().generation);
    assert_eq!(proof.output_fast_generation, proof.input_fast_generation + 1);
    let frame = patch.pre_action().perception();
    let sensory = patch.pre_action().sensory();
    let recall = rt.last_memory_recall_receipts().iter().find(|r| r.organism_id_raw == id.raw());
    let hits: Vec<_> = recall
        .into_iter()
        .flat_map(|r| &r.candidates)
        .map(|c| [c.candidate_index, c.target_matches, c.family_matches])
        .collect();
    let joint = patch.outcome().joint.as_ref().unwrap();
    let actions: Vec<_> = joint.channel_outcomes.iter().map(|ch| {
        let ex = ch.execution_evidence.unwrap();
        json!({"action":ex.primitive.raw(),"target":ex.command_target.map(|v|v.raw()),"ok":ex.succeeded,
          "physical":ch.physical,"play":ex.body_inputs.play_stimulation,"food":ex.body_inputs.nutrition,"damage":ex.body_inputs.damage})
    }).collect();
    let offers: Vec<_> = frame
        .candidates()
        .iter()
        .map(|c| json!([c.candidate_index, c.action_id.raw(), c.target.entity.map(|v| v.raw()), c.observation]))
        .collect();
    json!({"seq":row.patch_sequence_id,"frame":frame.frame_digest(),"offers":offers,"slots":frame.grounded_object_slots(),
        "channels":sensory.channels,"social":sensory.social_context,"heard":sensory.language_context.heard_tokens,
        "choice":patch.decision().selected_action,"actions":actions,"physiology":patch.outcome().measured_physiology,
        "value":patch.outcome().experienced_valence().raw(),"recall":hits,"bank":recall.map(|r|r.input_generation),
        "context":frame.context(),"memory":rt.last_memory_update_receipts().iter().find(|m|m.organism_id_raw==id.raw()),
        "learning":[proof.input_fast_generation,proof.output_fast_generation,proof.fast_weights_changed,proof.max_abs_delta]})
}

struct Trial {
    spec: Spec,
    stop: PathBuf,
    log: File,
    sites: Option<Sites>,
}
impl Trial {
    fn check(&self) {
        assert!(!self.stop.try_exists().unwrap(), "STOP-LAB");
    }
    fn emit(&mut self, data: Value) {
        serde_json::to_writer(&mut self.log, &data).unwrap();
        writeln!(self.log).unwrap();
    }
    fn step(&mut self, rt: &mut Runtime, phase: &str) {
        let social = self.spec.arm == "social";
        let before = scene(rt, self.sites, social);
        let tick = rt.world.tick();
        let lead = rt.world.led_creature().map(|v| v.raw());
        let deadline = Instant::now() + Duration::from_secs(1800);
        loop {
            self.check();
            assert!(Instant::now() < deadline, "live tick timeout");
            #[cfg(not(feature = "foundation-training"))]
            let outcome = {
                let (outcome, capture) = rt.capture_environment_choices(|r| r.tick_outcome());
                let outcome = outcome.unwrap();
                assert!(capture.capacity_failure.is_none());
                if let GpuLiveTickOutcome::Progressed(rows) = &outcome {
                    assert_eq!(capture.rows.len(), rows.iter().filter(|r| r.patch_sealed).count());
                    for row in rows.iter().filter(|r| r.patch_sealed) {
                        let evidence = &capture.rows[&row.organism_id.raw()]["environment"];
                        assert_eq!(evidence["tick"], tick.raw());
                        let patch = rt.latest_sealed_patch_for(row.organism_id).unwrap();
                        assert_eq!(evidence["frame"], json!(patch.pre_action().perception().frame_digest()));
                        let witness = json!({"phase":phase,"seq":row.patch_sequence_id,"selector":evidence});
                        eprintln!("QUALIA_ENV_CONTEXT {witness}");
                    }
                } else {
                    assert!(capture.rows.is_empty());
                }
                outcome
            };
            #[cfg(feature = "foundation-training")]
            let outcome = rt.tick_outcome().unwrap();
            match outcome {
                GpuLiveTickOutcome::NoProgress(why) => {
                    assert!(!rt.exact_checkpoint_failed_for_test(), "{why:?}");
                    std::thread::sleep(Duration::from_millis(20));
                }
                GpuLiveTickOutcome::Progressed(rows) => {
                    assert_eq!(rt.world.tick().raw(), tick.raw() + 1);
                    assert!(rt.last_post_seal_learning_failures().is_empty());
                    assert!(
                        rt.last_memory_preparation_errors().is_empty()
                            && rt.last_memory_observation_errors().is_empty()
                    );
                    assert_eq!(rows.iter().filter(|r| r.patch_sealed).count(), rt.last_learning_receipts().len());
                    assert_eq!(rt.last_gpu_authority_receipts().len(), rt.last_learning_receipts().len());
                    for receipt in rt.last_gpu_authority_receipts() {
                        receipt.validate().unwrap();
                    }
                    let read = |id| {
                        rows.iter().find(|r| r.organism_id == id).map(|row| {
                            assert_eq!(row.world_tick_before, tick);
                            assert!(rt.retained_learning_recovery(id).is_none());
                            observation(rt, row)
                        })
                    };
                    self.emit(json!({"phase":phase,"tick":tick.raw(),"lead":lead,"before":before,
                        "after":scene(rt,self.sites,social),"decision":read(SUBJECT),"demonstrator":read(PEER)}));
                    return;
                }
            }
        }
    }
    fn block(&mut self, rt: &mut Runtime, phase: &str, n: usize, guide: Option<(OrganismId, Vec3f)>) {
        assert!(rt.world.led_creature().is_none());
        if let Some((id, to)) = guide {
            let body = actor(&rt.world, id).id;
            assert!(rt.world.lead_by_hand(body, to));
        }
        for _ in 0..n {
            self.step(rt, phase);
        }
        rt.world.stop_leading();
    }

    fn sleep(&mut self, rt: &mut Runtime) -> bool {
        let initial = rt.sleep_state_for_test(SUBJECT).unwrap();
        let mut committed = None;
        if initial.phase == SleepPhase::Awake {
            let request = rt.request_recovery_sleep(SUBJECT).unwrap();
            self.emit(json!({"request":request}));
        }
        for _ in 0..self.spec.sleep_limit {
            self.step(rt, "sleep");
            let state = rt.sleep_state_for_test(SUBJECT).unwrap();
            if let ConsolidationState::Committed { cycle_id, .. } = state.consolidation {
                committed = Some(cycle_id);
            }
            if matches!(state.consolidation, ConsolidationState::Completed { .. }) {
                // Do not let disk latency add extra physical ticks between paired probes.
                let deadline = Instant::now() + Duration::from_secs(1800);
                while !rt.durable_completed_sleep_permitted_ids_for_test().contains(&SUBJECT) {
                    self.check();
                    assert!(Instant::now() < deadline, "{}", rt.persistence_shutdown_diagnostics());
                    rt.poll_sleep_journal_publication().unwrap();
                    rt.poll_exact_population_checkpoint().unwrap();
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
            if state.phase == SleepPhase::Awake && state.cycles_completed > initial.cycles_completed {
                self.emit(json!({"woke":true,"committed":committed==Some(state.last_consolidated_cycle_id)}));
                return true;
            }
        }
        self.emit(json!({"woke":false,"committed":false}));
        false
    }

    fn acquire(&mut self, rt: &mut Runtime, root: &Path) {
        let s = &self.spec;
        let start = actor(&rt.world, SUBJECT);
        let origin = start.position;
        let yaw = start.body_yaw;
        let side = f32::from(s.side);
        let (bearing, range) = if s.ridge { (0.47, 2.8) } else { (0.65, 1.85) };
        let pair = [offset(origin, yaw + side * bearing, range), offset(origin, yaw - side * bearing, range)];
        let warm = s.ridge.then_some(s.focus);
        if s.ridge {
            assert_eq!(yaw, 0.);
            assert!(s.focus < 2);
            assert_eq!([origin.x, origin.z], RIDGE);
        }
        // Remove the existing nursery heat source and any nearby authored competition
        // for these sites using the same operations as the Shaper. Leave food intact.
        let village = rt.world.village_snapshot();
        let mut removed = Vec::new();
        for (&id, p) in &village.pieces {
            if !s.ridge && !p.plant() && (p.x - origin.x).hypot(p.z - origin.z) < 7.0 {
                rt.world.shape_island(Shape::Remove(id)).unwrap();
                removed.push((id, p));
            }
        }
        let guide = match s.arm.as_str() {
            "guided" => Some(SUBJECT),
            "social" => Some(PEER),
            "independent" => None,
            _ => unreachable!(),
        };
        let back = if guide == Some(PEER) { offset(origin, yaw + std::f32::consts::PI, 10.) } else { origin };
        self.emit(json!({"pair":pair,"removed":removed,"return":back}));
        if self.spec.exposure == "early" {
            match stage(&mut rt.world, |w| install(w, pair, warm)) {
                Ok(v) => self.sites = Some(v),
                Err(reason) => {
                    self.emit(json!({"blocked":reason}));
                    return;
                }
            }
        }
        if self.spec.ridge && guide.is_some() {
            // Identical visits to both markers in every heat condition, with
            // direction of the tour counterbalanced independently of the heat.
            let first = usize::from(self.spec.seed == 53047);
            for slot in [first, 1 - first] {
                self.block(rt, "lesson", self.spec.lesson / 2, guide.map(|id| (id, pair[slot])));
            }
        } else {
            self.block(rt, "lesson", self.spec.lesson, guide.map(|id| (id, pair[self.spec.focus])));
        }
        if guide == Some(SUBJECT) {
            let (turn, behind) = if self.spec.ridge { (66, 1.3) } else { (24, 0.9) };
            self.block(rt, "withdraw", self.spec.release - turn, Some((SUBJECT, offset(origin, yaw, -behind))));
            self.block(rt, "withdraw", turn, Some((SUBJECT, origin)));
        } else {
            self.block(rt, "withdraw", self.spec.release, guide.map(|id| (id, back)));
        }
        if self.spec.exposure == "first" {
            match stage(&mut rt.world, |w| install(w, pair, warm)) {
                Ok(v) => self.sites = Some(v),
                Err(reason) => {
                    self.emit(json!({"blocked":reason}));
                    return;
                }
            }
        }
        self.block(rt, "immediate", self.spec.probe, None);
        self.emit(json!({"before_sleep":fingerprint(rt)}));
        if !self.sleep(rt) {
            self.emit(json!({"blocked":"sleep timeout"}));
            return;
        }
        if self.spec.exposure == "delayed" {
            match stage(&mut rt.world, |w| install(w, pair, warm)) {
                Ok(v) => self.sites = Some(v),
                Err(reason) => {
                    self.emit(json!({"blocked":reason}));
                    return;
                }
            }
        }
        rt.finish_checkpoint_publication(Duration::from_secs(1800)).unwrap();
        let save = rt.capture_portable_checkpoint().unwrap();
        assert_eq!(save.world.tick, rt.world.tick());
        save.validate_with_asset_root(root).unwrap();
        let published = GpuDurableSaveManifest::publish_snapshot(&root.join("awake.json"), root, &save).unwrap();
        assert_eq!(published.save, save);
        for c in &save.creatures {
            assert_eq!(c.brain_class, BrainScaleTier::Standard2048);
            let brain = c.gpu_brain.as_ref().unwrap();
            assert_eq!(brain.sensor_profile.profile().unwrap(), SensorProfile::GroundedTerrainVisionV1);
            assert!(brain.pending_experience_transaction.is_none() && brain.pending_eligibility.is_none());
        }
        fs::write(root.join("sites.json"), serde_json::to_vec(&self.sites.unwrap()).unwrap()).unwrap();
        let saved = fingerprint(rt);
        fs::write(root.join("boundary.json"), serde_json::to_vec(&saved).unwrap()).unwrap();
        self.emit(json!({"saved":saved}));
        self.block(rt, "live", self.spec.probe, None);
    }
}

// Check both arm positions, the honest hand release, the real heater
// footprint and the available terrain sweeps before using any GPU time.
#[test]
fn ridge_uses_walkable_placements_and_real_separate_heat_fields() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let request = CanonicalNewGameLaunchRequest {
        world_seed: 21419,
        population: 2,
        disable_age_death: false,
        save_path: scratch.path().join("live.json"),
        asset_root: scratch.path().into(),
        config: crate::new_game_lifecycle::gpu_new_game_config(21419),
        assets: AssetManifest::empty(),
    };
    let mut prior = crate::new_game_lifecycle::stage_phase3_new_game_with_founder(
        request,
        NewGameFounderSelection::CertifiedStandard2048,
    )
    .unwrap()
    .world;
    for (id, x) in [(SUBJECT, RIDGE[0]), (PEER, RIDGE[0] - 1.1)] {
        let obj = actor(&prior, id).id;
        let at = Vec3f::new(x, prior.terrain().unwrap().surface().height(x, RIDGE[1]).unwrap(), RIDGE[1]);
        prior.begin_player_hold(obj).unwrap();
        prior.move_player_hold(at).unwrap();
        assert_eq!(prior.release_player_hold().unwrap(), Some(obj));
        assert_eq!(actor(&prior, id).position, at);
    }
    let origin = actor(&prior, SUBJECT).position;
    assert_eq!(actor(&prior, SUBJECT).body_yaw, 0.);
    for side in [-1., 1.] {
        let pair = [offset(origin, 0.47 * side, 2.8), offset(origin, -0.47 * side, 2.8)];
        for focus in 0..2 {
            let mut w = prior.clone();
            let sites = stage(&mut w, |w| install(w, pair, Some(focus))).unwrap();
            let assert_heat = |w: &HeadlessWorld, s: Sites, hot: usize| {
                let pos = |id| w.entity(object(w, id)).unwrap().position;
                let fire = pos(s.fire.unwrap());
                let dist = |p: Vec3f| (p.x - fire.x).hypot(p.z - fire.z).hypot(p.y - fire.y);
                assert!(dist(origin) > 5.5);
                for (i, key) in [s.nest, s.toy].into_iter().enumerate() {
                    let p = pos(key);
                    assert_eq!(dist(p) < 5.5, i == hot);
                    assert!(w.terrain().unwrap().resolve_move(origin, p).is_some());
                }
            };
            assert_heat(&w, sites, focus);
            let mut swapped = w.clone();
            let markers = stage(&mut swapped, |next| transform(next, sites, "reversed")).unwrap();
            assert_heat(&swapped, markers, 1 - focus);
            let mut inverted = w.clone();
            let heating =
                stage(&mut inverted, |next| transform(next, sites, if focus == 0 { "warm_toy" } else { "hearth" }))
                    .unwrap();
            assert_heat(&inverted, heating, 1 - focus);
            let cold = stage(&mut w, |next| transform(next, sites, "extinguished")).unwrap();
            assert!(cold.fire.is_none());
            assert!(w.entity_id(&format!("village-{}", sites.fire.unwrap())).is_none());
        }
    }
}

fn fingerprint(rt: &mut Runtime) -> Value {
    fn digest(weights: &[f32]) -> String {
        let mut h = blake3::Hasher::new();
        for v in weights {
            assert!(v.is_finite());
            h.update(&v.to_le_bytes());
        }
        h.finalize().to_hex().to_string()
    }
    let handle = rt.evidence_handle(SUBJECT).unwrap();
    let neural = rt.backend.snapshot_brain(handle, rt.world.tick()).unwrap().canonical_digest();
    let topology = rt.backend.checkpoint_live_topology(handle).unwrap().canonical_digest;
    let rec = rt.world.organism_registry().get(SUBJECT).unwrap();
    let genome = blake3::hash(&serde_json::to_vec(rec.genome()).unwrap()).to_hex().to_string();
    let replay = rt.learning_state_for_test(SUBJECT).unwrap().replay_journal_event_count;
    let mut result = json!({"tick":rt.world.tick().raw(),"genome":genome,"body":biology(rt,SUBJECT),
        "phenotype":rt.residents[&SUBJECT.raw()].phenotype.phenotype_hash(),
        "neural":neural,"topology":topology,"world":rt.world.canonical_signature_digest().unwrap(),
        "memory":rt.memory_compaction_checkpoint(SUBJECT),
        "replay":replay});
    result["fast"] = json!(digest(&rt.active_fast_weights_for_test(SUBJECT).unwrap()));
    result["lifetime"] = json!(digest(&rt.active_lifetime_weights_for_test(SUBJECT).unwrap()));
    result
}

#[test]
#[ignore = "physical GPU experiment via scripts/run_environment_learning.py"]
fn run_environment_learning() {
    let path = |key| PathBuf::from(std::env::var_os(key).unwrap());
    let out = path("QUALIA_ENV_OUT");
    let root = path("QUALIA_ENV_LIFE");
    let mode = std::env::var("QUALIA_ENV_MODE").unwrap();
    let spec: Spec = serde_json::from_slice(&fs::read(out.join("spec.json")).unwrap()).unwrap();
    let mut trial = Trial {
        spec,
        stop: path("QUALIA_ENV_STOP"),
        sites: None,
        log: File::create_new(out.join(format!("{mode}.jsonl"))).unwrap(),
    };
    trial.check();
    assert_eq!(crate::CERTIFIED_N2048_CANDIDATE_ID, "standard-n2048-r86");
    let seed = trial.spec.seed;
    let mut rt = if mode == "learn" {
        let request = CanonicalNewGameLaunchRequest {
            world_seed: seed,
            population: if trial.spec.arm == "social" { 2 } else { 1 },
            disable_age_death: false,
            save_path: root.join("live.json"),
            asset_root: root.clone(),
            config: crate::new_game_lifecycle::gpu_new_game_config(seed),
            assets: AssetManifest::empty(),
        };
        create_canonical_new_game_runtime_with_founder(request, NewGameFounderSelection::CertifiedStandard2048)
            .unwrap()
            .runtime
    } else {
        let (manifest, loaded) = GpuDurableSaveManifest::open_loaded(root.join("awake.json"), &root).unwrap();
        loaded.save.validate_with_asset_root(&root).unwrap();
        assert_eq!(loaded.save.deterministic_seed, seed);
        let gpu = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1()).unwrap();
        Runtime::restore_loaded_save(gpu, manifest, loaded, seed, BrainScaleTier::Standard2048).unwrap()
    };
    assert!(rt.schedule_sleep && rt.authority_telemetry().authoritative);
    if trial.spec.ridge && mode == "learn" {
        assert_eq!(rt.world.tick().raw(), 0);
        set_down(&mut rt, SUBJECT, RIDGE[0], RIDGE[1]);
        if trial.spec.arm == "social" {
            set_down(&mut rt, PEER, RIDGE[0] - 1.1, RIDGE[1]);
        }
    }
    let start = fingerprint(&mut rt);
    trial.emit(json!({"start":start,"pid":std::process::id(),"hardware":rt.backend.hardware_receipt(),
        "founder":crate::CERTIFIED_N2048_CANDIDATE_ID,"source":crate::CERTIFIED_N2048_SOURCE_CHECKPOINT_SHA256}));
    if mode == "learn" {
        trial.acquire(&mut rt, &root);
    } else {
        assert_eq!(
            serde_json::to_vec(&start).unwrap(),
            fs::read(root.join("boundary.json")).unwrap(),
            "restore divergence"
        );
        let mut sites: Sites = serde_json::from_slice(&fs::read(root.join("sites.json")).unwrap()).unwrap();
        if mode == "hearth" {
            match stage(&mut rt.world, |w| transform(w, sites, "warm_toy")) {
                Ok(s) => {
                    sites = s;
                    trial.sites = Some(s);
                    trial.block(&mut rt, "warm_toy", trial.spec.probe, None);
                }
                Err(reason) => {
                    trial.emit(json!({"blocked":reason,"end":rt.world.tick().raw()}));
                    return;
                }
            }
        }
        let operation = match mode.as_str() {
            "heat_swap" if trial.spec.ridge => {
                if trial.spec.focus == 0 {
                    "warm_toy"
                } else {
                    "hearth"
                }
            }
            "extinguished" if !trial.spec.ridge => panic!("unknown study"),
            other => other,
        };
        let edited =
            if mode == "retained" { Ok(sites) } else { stage(&mut rt.world, |w| transform(w, sites, operation)) };
        match edited {
            Ok(s) => {
                trial.sites = Some(s);
                trial.emit(json!({"pieces":rt.world.village_snapshot().pieces.iter().filter(|(id,p)|**id==s.nest||**id==s.toy||p.kind==HEARTH).collect::<Vec<_>>()}));
                trial.block(&mut rt, &mode, trial.spec.probe, None);
            }
            Err(reason) => trial.emit(json!({"blocked":reason})),
        }
    }
    trial.emit(json!({"end":rt.world.tick().raw()}));
}
