//! Ordinary single-life stages for biological sleep and independent checkpoint continuations.
use super::saved_life_retention::StageObserver;
use super::{Result, SavedLifeRetentionRequest};
use crate::gpu_live_runtime::{FoundationTrainingStep, GpuLiveBrainRuntime};
use crate::hot_weight_workbench::{
    flat_fixture,
    scenario::{MovePropSpec, ScenarioSpawnPropSpec, ScheduledUtteranceSpec},
};
use alife_core::{CandidateObservationRef, LanguageTokenId, OrganismId, Vec3f, WorldEntityId};
use alife_world::{
    EcologyZoneId, FoodConsequence, HeadlessWorld, TerrainZone, TerrainZoneKind,
    WorldEditorSpawnSpec, WorldObjectKind,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs::File,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Stage {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    controlled_gpu_time_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    actor_relative_scene: bool,
    #[serde(default)]
    spawn_props: Vec<ScenarioSpawnPropSpec>,
    #[serde(default)]
    move_props: Vec<MovePropSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    relative_moves: Vec<RelativeMove>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    retire_props: Vec<String>,
    observe_labels: Vec<String>,
    #[serde(default)]
    utterances: Vec<ScheduledUtteranceSpec>,
    #[serde(default)]
    critter: Option<Critter>,
    #[serde(default)]
    rolling_ball: Option<(String, [f32; 2])>,
    #[serde(default)]
    timed_moves: Vec<(u16, MovePropSpec)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    timed_remove_hazards: Vec<(u16, String)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    food_reversals: Vec<FoodReversal>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    food_repair: Vec<FoodRepair>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    regrowing_food: Vec<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    observe_cognition: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    observe_recall_sources: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    inspection_panels: Vec<CoveredPanel>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    observe_predictions: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    disable_candidate_forecasts: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    enable_candidate_lookahead: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pressure_links: Vec<PressureLink>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    observe_sleep_structure: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    disable_sleep_structural_edits: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    sleep_reserve_recruitment: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    local_semantic_prior: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    recorded_semantic_prior: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    real_time_cadence: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RelativeMove {
    label: String,
    forward: f32,
    left: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CoveredPanel {
    label: String,
    inner_material: [f32; 3],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PressureLink {
    pub(super) plate: String,
    pub(super) gate: String,
    pub(super) opens_at: Vec3f,
    pub(super) minimum_load_radius: f32,
    pub(super) delay_ticks: u16,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FoodReversal {
    offset: u16,
    changes: Vec<FoodContent>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FoodContent {
    label: String,
    nutrition: f32,
    ingestion_pain: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FoodRepair {
    label: String,
    dose: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Critter {
    label: String,
    seed: u64,
    speed_per_tick: f32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    retention: SavedLifeRetentionRequest,
    stage: Stage,
}

struct Recorder {
    stage: Stage,
    path: PathBuf,
    actor: Option<OrganismId>,
    scene_anchor: Option<(Vec3f, f32)>,
    labels: Vec<(String, WorldEntityId)>,
    start: u64,
    before: Option<Value>,
    output: Option<BufWriter<File>>,
    digest: Sha256,
    intervals: u64,
    last_observed_sleep_cycle: Option<u64>,
}

fn resolve(world: &HeadlessWorld, label: &str) -> Result<WorldEntityId> {
    let objects = world.object_snapshots();
    let mut found = objects.iter().filter(|o| o.label == label);
    let entity = found.next().ok_or("stage object is missing")?;
    if found.next().is_some() || entity.kind == WorldObjectKind::Agent {
        return Err("stage object must be a unique ordinary prop".into());
    }
    Ok(entity.id)
}

fn frame(
    world: &HeadlessWorld,
    actor: OrganismId,
    paid: bool,
    labels: &[(String, WorldEntityId)],
) -> Result<Value> {
    let mut value = flat_fixture::observe(world, actor, paid, labels).map_err(|e| e.to_string())?;
    if let Some(r) = world.organism_registry().get(actor) {
        value["fear"] = json!(r.biochemistry().homeostasis.drives.fear);
        value["sleep_pressure"] = json!(r.biochemistry().homeostasis.hormones.sleep_pressure);
    }
    Ok(value)
}

impl StageObserver for Recorder {
    fn controlled_gpu_time_ns(&self) -> Option<u64> {
        self.stage.controlled_gpu_time_ns
    }

    fn semantic_prior_backend(&self) -> Option<&'static str> {
        if self.stage.recorded_semantic_prior {
            Some("recorded")
        } else {
            self.stage.local_semantic_prior.then_some("local")
        }
    }

    fn real_time_cadence(&self) -> bool {
        self.stage.real_time_cadence
    }

    fn observe_recall_sources(&self) -> bool {
        self.stage.observe_recall_sources
    }

    fn sleep_structural_edits_enabled(&self) -> bool {
        !self.stage.disable_sleep_structural_edits
    }

    fn sleep_reserve_recruitment(&self) -> bool {
        self.stage.sleep_reserve_recruitment
    }

    fn candidate_forecasts_enabled(&self) -> bool {
        !self.stage.disable_candidate_forecasts
    }

    fn candidate_lookahead_enabled(&self) -> bool {
        self.stage.enable_candidate_lookahead
    }

    fn open(&mut self, world: &mut HeadlessWorld, actor: OrganismId) -> Result<Value> {
        self.start = world.tick().raw();
        if self.stage.utterances.iter().any(|cue| cue.address_peer) {
            return Err("a peer cue requires a resident social peer fixture".into());
        }
        self.actor = Some(actor);
        if self.stage.actor_relative_scene {
            let body = world
                .organism_registry()
                .get(actor)
                .and_then(|r| world.entity(r.world_entity_id()))
                .ok_or("relative stage lacks an opening body pose")?;
            self.scene_anchor = Some((body.position, body.body_yaw));
        }
        self.output = Some(BufWriter::new(File::create_new(&self.path)?));
        if self.stage.spawn_props.len() > 8
            || self.stage.move_props.len() > 8
            || self.stage.relative_moves.len() > 4
            || self.stage.retire_props.len() > 8
            || self.stage.observe_labels.len() > 8
            || self.stage.utterances.len() > 8
            || self.stage.timed_moves.len() > 16
            || self.stage.timed_remove_hazards.len() > 4
            || self.stage.inspection_panels.len() > 4
            || self.stage.pressure_links.len() > 4
            || self.stage.food_reversals.len() > 16
            || self.stage.food_repair.len() > 4
            || self.stage.regrowing_food.len() > 4
        {
            return Err("stage exceeds fixture bounds".into());
        }
        let mut removed = Vec::new();
        for label in &self.stage.retire_props {
            let id = resolve(world, label)?;
            if world.player_held_object() == Some(id) {
                return Err("cannot retire a prop in the player hand".into());
            }
            let object = world.editor_remove_object(id)?;
            removed.push(json!({"id":id,"label":label,"retired_carrier":object.carried_by}));
        }
        for p in &self.stage.move_props {
            let id = resolve(world, &p.label)?;
            if world
                .entity(id)
                .is_none_or(|o| o.carried_by.is_some() || o.consumed)
            {
                return Err("stage may move only loose present props".into());
            }
            world.editor_move_object(id, self.scene_position(p.position)?)?;
        }
        for p in &self.stage.spawn_props {
            let kind = WorldObjectKind::from(p.kind);
            if kind == WorldObjectKind::Agent
                || p.label.is_empty()
                || world.object_snapshots().iter().any(|o| o.label == p.label)
            {
                return Err("stage needs unique non-agent props".into());
            }
            let id = world.editor_spawn_object(WorldEditorSpawnSpec {
                label: p.label.clone(),
                kind,
                organism_id: None,
                position: self.scene_position(p.position)?,
                radius: p.radius,
                nutrition: p.nutrition,
                hazard_pain: p.hazard_pain,
                token_id: p.token_id,
            })?;
            p.apply_surface_properties(world, id)?;
        }
        let mut ids = BTreeSet::new();
        for label in &self.stage.observe_labels {
            let id = resolve(world, label)?;
            if !ids.insert(id.raw()) {
                return Err("duplicate stage observation".into());
            }
            self.labels.push((label.clone(), id));
        }
        let relative_moves = self.move_relative_props(world, actor)?;
        if let Some(c) = &self.stage.critter {
            let id = resolve(world, &c.label)?;
            world.enable_autonomous_critter(id, c.seed, c.speed_per_tick, 4.0)?;
        }
        if let Some((label, offset)) = &self.stage.rolling_ball {
            let id = resolve(world, label)?;
            world.roll_player_toy(id, *offset)?;
        }
        if !self.stage.regrowing_food.is_empty() {
            self.open_regrowing_food(world)?;
        }
        let mut repair_labels = BTreeSet::new();
        for payload in &self.stage.food_repair {
            if !repair_labels.insert(&payload.label)
                || !self.stage.observe_labels.contains(&payload.label)
            {
                return Err("food repair needs a unique observed label".into());
            }
            world.editor_set_food_repair(resolve(world, &payload.label)?, payload.dose)?;
        }
        for panel in &self.stage.inspection_panels {
            if !self.stage.observe_labels.contains(&panel.label) {
                return Err("covered panel requires an observed label".into());
            }
            world.editor_cover_inspection_panel(
                resolve(world, &panel.label)?,
                panel.inner_material,
            )?;
        }
        for link in &self.stage.pressure_links {
            if !self.stage.observe_labels.contains(&link.plate)
                || !self.stage.observe_labels.contains(&link.gate)
            {
                return Err("pressure link requires observed plate and gate".into());
            }
            world.editor_link_pressure_gate_after(
                resolve(world, &link.plate)?,
                resolve(world, &link.gate)?,
                self.scene_position(link.opens_at)?,
                link.minimum_load_radius,
                link.delay_ticks,
            )?;
        }
        let mut opening = json!({"recipe":self.stage,"owner":actor,"opening_tick":self.start,"entities":self.labels});
        if let Some((origin, yaw)) = self.scene_anchor {
            opening["scene_anchor"] = json!({"origin":origin,"yaw":yaw});
        }
        if !relative_moves.is_empty() {
            opening["relative_moves"] = json!(relative_moves);
        }
        if !removed.is_empty() {
            opening["retired_props"] = json!(removed);
        }
        Ok(opening)
    }

    fn before(&mut self, world: &mut HeadlessWorld) -> Result<()> {
        if self.before.is_some() {
            return Ok(());
        } // A GPU poll may leave biological time unchanged.
        let actor = self.actor.ok_or("stage was not opened")?;
        let tick = world.tick().raw();
        let mut changed_food = Vec::new();
        for reversal in &self.stage.food_reversals {
            if tick - self.start == u64::from(reversal.offset) {
                let changes = reversal
                    .changes
                    .iter()
                    .map(|food| {
                        if !self.stage.observe_labels.contains(&food.label) {
                            return Err("food reversal requires an observed object".into());
                        }
                        Ok(FoodConsequence {
                            object: resolve(world, &food.label)?,
                            nutrition: food.nutrition,
                            ingestion_pain: food.ingestion_pain,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                changed_food.extend(changes);
            }
        }
        if !changed_food.is_empty() {
            world.editor_set_food_consequences(&changed_food)?;
        }
        for (offset, p) in &self.stage.timed_moves {
            if tick - self.start == u64::from(*offset) {
                let id = resolve(world, &p.label)?;
                if world
                    .entity(id)
                    .is_none_or(|o| o.carried_by.is_some() || o.consumed)
                {
                    return Err("scheduled move needs a loose prop".into());
                }
                world.editor_move_object(id, self.scene_position(p.position)?)?;
            }
        }
        let mut retired_hazards = Vec::new();
        for (offset, label) in &self.stage.timed_remove_hazards {
            if tick - self.start == u64::from(*offset) {
                let id = resolve(world, label)?;
                if world
                    .entity(id)
                    .is_none_or(|o| o.kind != WorldObjectKind::Hazard)
                    || world.player_held_object() == Some(id)
                {
                    return Err("scheduled hazard removal requires an unreserved hazard".into());
                }
                let retired = world.editor_remove_object(id)?;
                retired_hazards.push(json!({"id":id,"retired_carrier":retired.carried_by}));
            }
        }
        for cue in &self.stage.utterances {
            if tick - self.start == u64::from(cue.offset_ticks) {
                if !(1..=6).contains(&cue.words.len()) {
                    return Err("invalid utterance size".into());
                }
                let mut tokens = Vec::new();
                for word in &cue.words {
                    let (_, raw) = alife_core::BASIC_VOCABULARY_V1
                        .iter()
                        .find(|(name, _)| *name == word)
                        .ok_or("unknown ordinary vocabulary word")?;
                    tokens.push(LanguageTokenId::new(*raw)?);
                }
                world.emit_player_tokens(
                    cue.addressee_organism.then_some(actor),
                    self.scene_position(cue.source_position)?,
                    tokens,
                )?;
            }
        }
        let mut frame = frame(world, actor, false, &self.labels)?;
        if self.stage.observe_cognition {
            frame["body_hazard_contact"] = json!(world.hazard_contact_at_body(actor)?);
            frame["object_properties"] = json!(self.labels.iter().filter_map(|(label, id)| {
                let o = world.entity(*id)?;
                Some(json!({"slot":label,"id":id,"kind":o.kind,"radius":o.radius,
                    "hazard_pain":o.hazard_pain,"temperature":o.grounded_physical.surface_temperature,
                    "material":o.grounded_physical.material,"color":o.grounded_physical.color,
                    "token":o.token_id,"tracking_key":o.tracking_key}))
            }).collect::<Vec<_>>());
        }
        if self.stage.observe_cognition || !self.stage.regrowing_food.is_empty() {
            let food = self
                .labels
                .iter()
                .filter(|(label, id)| {
                    self.stage.regrowing_food.contains(label)
                        || world
                            .entity(*id)
                            .is_some_and(|o| o.kind == WorldObjectKind::Food)
                })
                .map(|(label, id)| {
                    let o = world
                        .entity(*id)
                        .ok_or("regrowing food lost its identity")?;
                    Ok(
                        json!({"slot": label, "id": id, "tracking_key": o.tracking_key,
                        "appearance": o.grounded_physical, "nutrition": o.nutrition,
                        "ingestion_pain": o.hazard_pain, "repair":o.ingested_repair_v1, "token": o.token_id}),
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            frame["food_contents"] = json!(food);
        }
        if !changed_food.is_empty() {
            frame["food_reversal"] = json!(changed_food);
        }
        if !retired_hazards.is_empty() {
            frame["retired_hazards"] = json!(retired_hazards);
        }
        frame["player_utterances"] = json!(
            world
                .audible_utterances()
                .iter()
                .filter(|u| u.source_kind == alife_core::UtteranceSourceKind::Player)
                .collect::<Vec<_>>()
        );
        self.before = Some(frame);
        Ok(())
    }

    fn after(
        &mut self,
        runtime: &GpuLiveBrainRuntime,
        step: Option<&FoundationTrainingStep>,
    ) -> Result<()> {
        let world = runtime.world();
        let before = self
            .before
            .take()
            .ok_or("stage lacks pre-action observation")?;
        let actor = self.actor.ok_or("stage lacks owner")?;
        let mut after = frame(world, actor, step.is_some(), &self.labels)?;
        if self.stage.observe_cognition && after["alive"] == true {
            after["body_hazard_contact"] = json!(world.hazard_contact_at_body(actor)?);
        }
        let mut channels = Vec::new();
        if let Some(joint) = step.and_then(|s| s.patch.outcome().joint.as_ref()) {
            for c in &joint.channel_outcomes {
                if let Some(e) = c.execution_evidence {
                    let mut channel = json!({"channel":c.channel,"action":e.primitive,"target":e.command_target,
                        "succeeded":e.succeeded,"energy":c.physical.energy_cost,"contact":c.physical.contact,
                        "nutrition":e.body_inputs.nutrition});
                    if self.stage.observe_cognition || !self.stage.regrowing_food.is_empty() {
                        channel["damage"] = json!(e.body_inputs.damage);
                    }
                    if !self.stage.food_repair.is_empty() || e.body_inputs.ingested_repair_v1 != 0.0
                    {
                        channel["repair"] = json!(e.body_inputs.ingested_repair_v1);
                    }
                    channels.push(channel);
                }
            }
        }
        let heard = step.map(|s| &s.frame.sensory().language_context.heard_tokens);
        let mut line = json!({"before":before,"after":after,"heard":heard,"channels":channels,"paid":step.is_some(),
            "candidate_order":step.map(|s|s.frame.candidates().iter().map(|c|(c.action_id.raw(),c.target.entity)).collect::<Vec<_>>()),
            "utterances":world.audible_utterances(),"owner":actor});
        if let Some(step) = step.filter(|_| self.stage.observe_cognition) {
            let header = step.patch.header();
            let outcome = step.patch.outcome();
            let learning = runtime
                .last_learning_receipts()
                .iter()
                .find(|r| r.handle == step.before.handle && r.sequence_id == header.sequence_id);
            let topology = runtime
                .last_topology_observations()
                .iter()
                .filter_map(|observation| observation.receipt())
                .find(|r| {
                    r.organism_id_raw == actor.raw() && r.sealed_sequence_id == header.sequence_id
                });
            let grounded_targets = step
                .frame
                .candidates()
                .iter()
                .filter_map(|c| {
                    let entity = c.target.entity?;
                    if !self.labels.iter().any(|(_, id)| *id == entity) {
                        return None;
                    }
                    let CandidateObservationRef::ObjectSlot(index) = c.observation else {
                        return None;
                    };
                    let slot = step.frame.grounded_object_slots().get(usize::from(index))?;
                    Some(json!({"candidate_index":c.candidate_index,"entity":entity,"slot":slot}))
                })
                .collect::<Vec<_>>();
            line["cognition"] = json!({
                "patch": header,
                "frame_digest": step.frame.frame_digest(),
                "outcome_tick": outcome.outcome_tick,
                "patch_digest": step.patch.causal_digest()?,
                "selected_bundle": step.patch.selected_bundle(),
                "memory_key": step.patch.decision().episodic_key(),
                "prediction_target": step.patch.prediction_target(),
                "prediction_error": outcome.prediction_error,
                "fresh_pain": outcome.pain_delta,
                "grounded_targets": grounded_targets,
                "work": step.work,
                "learning": learning.map(|r| json!({
                    "dispatch_generation": r.dispatch_generation,
                    "hardware_receipt_generation": r.hardware_receipt_generation,
                    "fast_weights_changed": r.fast_weights_changed,
                    "max_abs_delta": r.max_abs_delta,
                })),
                "topology": topology,
            });
            if self.stage.observe_recall_sources {
                let update = runtime.last_memory_update_receipts().iter().find(|r| {
                    r.organism_id_raw == actor.raw() && r.sealed_sequence_id == header.sequence_id
                });
                line["cognition"]["memory_sources"] = json!(step.memory_sources);
                line["cognition"]["memory_update"] = json!(update);
            }
            if self.stage.observe_predictions {
                let context = runtime.sealed_cognitive_context(actor, header.sequence_id);
                let projection = context.and_then(|c| c.cognitive_projection.as_ref());
                let uploads = step.memory_upload.cognitive_records().iter().map(|row| {
                    json!({"candidate_index": row.candidate_index, "schema_version": row.schema_version,
                        "forecast_available": row.forecast_available, "values": row.values})
                }).collect::<Vec<_>>();
                line["cognition"]["prediction_projection"] = json!(projection);
                line["cognition"]["gpu_prediction_upload"] = json!(uploads);
            }
        }
        if self.stage.observe_predictions {
            let panels = self
                .labels
                .iter()
                .filter_map(|(label, id)| {
                    let object = world.entity(*id)?;
                    let reveal = object.inspection_panel?.reveal;
                    Some(
                        json!({"label":label,"id":id,"material":object.grounded_physical.material,
                    "reveal":reveal}),
                    )
                })
                .collect::<Vec<_>>();
            line["inspection_panels"] = json!(panels);
            line["pressure_gates"] = json!(world.pressure_gates().collect::<Vec<_>>());
        }
        if self.stage.observe_sleep_structure {
            if let Some(mut structure) = runtime.observe_sleep_structure(actor) {
                let cycle = structure["state"]["last_consolidated_cycle_id"]
                    .as_u64()
                    .ok_or("missing native sleep cycle")?;
                if self.last_observed_sleep_cycle != Some(cycle) {
                    structure["readback"] = runtime.readback_sleep_topology(actor)?;
                    self.last_observed_sleep_cycle = Some(cycle);
                }
                line["sleep_structure"] = structure;
            }
        }
        if self.stage.observe_recall_sources {
            line["memory_compactions"] = json!(
                runtime
                    .last_memory_compaction_receipts()
                    .iter()
                    .filter(|r| r.identity.organism_id_raw == actor.raw())
                    .collect::<Vec<_>>()
            );
        }
        let mut bytes = serde_json::to_vec(&line)?;
        bytes.push(b'\n');
        self.output
            .as_mut()
            .ok_or("stage output closed")?
            .write_all(&bytes)?;
        self.digest.update(&bytes);
        self.intervals += 1;
        Ok(())
    }
    fn finish(&mut self) -> Result<Value> {
        let mut output = self.output.take().ok_or("stage output closed")?;
        output.flush()?;
        output.get_ref().sync_all()?;
        Ok(
            json!({"file":"intervals.jsonl","sha256":format!("{:x}",self.digest.clone().finalize()),
            "intervals":self.intervals}),
        )
    }
}

impl Recorder {
    fn scene_position(&self, position: Vec3f) -> Result<Vec3f> {
        let Some((origin, yaw)) = self.scene_anchor else {
            return Ok(position);
        };
        if !(position.x.hypot(position.z).hypot(position.y) <= 32.0) {
            return Err("relative scene position outside fixture bounds".into());
        }
        let (sin, cos) = yaw.sin_cos();
        Ok(Vec3f::new(
            origin.x + position.x * cos - position.z * sin,
            origin.y + position.y,
            origin.z + position.x * sin + position.z * cos,
        ))
    }

    fn move_relative_props(
        &self,
        world: &mut HeadlessWorld,
        actor: OrganismId,
    ) -> Result<Vec<Value>> {
        if self.stage.relative_moves.is_empty() {
            return Ok(Vec::new());
        }
        let body = world
            .organism_registry()
            .get(actor)
            .and_then(|r| world.entity(r.world_entity_id()))
            .ok_or("stage lacks a body pose")?;
        let origin = body.position;
        let (sin, cos) = body.body_yaw.sin_cos();
        let mut moves = Vec::new();
        for p in &self.stage.relative_moves {
            if !(p.forward.hypot(p.left) <= 32.0) {
                return Err("relative move outside fixture bounds".into());
            }
            let id = self
                .labels
                .iter()
                .find(|(label, _)| label == &p.label)
                .map(|(_, id)| *id)
                .ok_or("relative move needs an observed prop")?;
            let loose = world
                .entity(id)
                .is_some_and(|o| o.carried_by.is_none() && !o.consumed)
                && world.player_held_object() != Some(id);
            if loose {
                world.editor_move_object(
                    id,
                    Vec3f::new(
                        origin.x + p.forward * cos - p.left * sin,
                        origin.y,
                        origin.z + p.forward * sin + p.left * cos,
                    ),
                )?;
            }
            moves.push(json!({"object":id,"label":p.label,"moved":loose}));
        }
        Ok(moves)
    }

    fn open_regrowing_food(&self, world: &mut HeadlessWorld) -> Result<()> {
        let mut seen = BTreeSet::new();
        let food = self
            .stage
            .regrowing_food
            .iter()
            .map(|label| {
                if !seen.insert(label) || !self.stage.observe_labels.contains(label) {
                    return Err("regrowing food needs a unique observed label".into());
                }
                let id = resolve(world, label)?;
                world
                    .entity(id)
                    .filter(|o| {
                        o.kind == WorldObjectKind::Food && !o.consumed && o.carried_by.is_none()
                    })
                    .map(|o| (id, o.position))
                    .ok_or_else(|| "regrowing food must start present and loose".into())
            })
            .collect::<Result<Vec<_>>>()?;
        let zone = TerrainZone::new(
            EcologyZoneId(u32::MAX),
            "Qualia trial food",
            TerrainZoneKind::Meadow,
            food[0].1,
            3.0,
            0.0,
            0.0,
        )?;
        world.add_terrain_zone(zone.clone())?;
        for (id, _) in food {
            world.track_resource_lifecycle(id, zone.id, 16, 4096)?;
        }
        Ok(())
    }
}

pub fn run_qualia_stage(source: &Path, output: &Path, bytes: &[u8]) -> Result<Value> {
    run_qualia_stage_inner(None, source, output, bytes)
}

pub fn run_qualia_stage_with_backend(
    backend: alife_gpu_backend::GpuClosedLoopBackend,
    source: &Path,
    output: &Path,
    bytes: &[u8],
) -> Result<Value> {
    run_qualia_stage_inner(Some(backend), source, output, bytes)
}

fn run_qualia_stage_inner(
    backend: Option<alife_gpu_backend::GpuClosedLoopBackend>,
    source: &Path,
    output: &Path,
    bytes: &[u8],
) -> Result<Value> {
    let request: Request = serde_json::from_slice(bytes)?;
    if (request.stage.observe_recall_sources || request.stage.observe_predictions)
        && !request.stage.observe_cognition
    {
        return Err("advanced evidence requires the sealed cognition observer".into());
    }
    if request.stage.local_semantic_prior && request.stage.recorded_semantic_prior {
        return Err("a stage must select one semantic prior backend".into());
    }
    if (request.stage.disable_sleep_structural_edits || request.stage.sleep_reserve_recruitment)
        && !request.stage.observe_sleep_structure {
        return Err("structural comparison requires native sleep evidence".into());
    }
    if (request.stage.disable_candidate_forecasts || request.stage.enable_candidate_lookahead)
        && !request.stage.observe_predictions
    {
        return Err("forecast comparison requires native projection evidence".into());
    }
    if request.retention.direct_weights.is_some() || request.retention.max_decisions == 0 {
        return Err("a v3 stage requires committed input weights and a positive horizon".into());
    }
    let mut recorder = Recorder {
        stage: request.stage,
        path: output.join("intervals.jsonl"),
        actor: None,
        scene_anchor: None,
        labels: Vec::new(),
        start: 0,
        before: None,
        output: None,
        digest: Sha256::new(),
        intervals: 0,
        last_observed_sleep_cycle: None,
    };
    super::saved_life_retention::evaluate_with_observer_and_backend(
        source,
        output,
        request.retention,
        Some(&mut recorder),
        backend,
    )
}
