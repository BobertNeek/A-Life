//! Ordinary single-life stages for biological sleep and independent checkpoint continuations.
use super::saved_life_retention::{evaluate_with_observer, StageObserver};
use super::{Result, SavedLifeRetentionRequest};
use crate::gpu_live_runtime::{FoundationTrainingStep, GpuLiveBrainRuntime};
use crate::hot_weight_workbench::{
    flat_fixture,
    scenario::{MovePropSpec, ScenarioSpawnPropSpec, ScheduledUtteranceSpec},
};
use alife_core::{LanguageTokenId, OrganismId, WorldEntityId};
use alife_world::{HeadlessWorld, WorldEditorSpawnSpec, WorldObjectKind};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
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
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    record_cognition: bool,
    #[serde(default)]
    spawn_props: Vec<ScenarioSpawnPropSpec>,
    #[serde(default)]
    move_props: Vec<MovePropSpec>,
    observe_labels: Vec<String>,
    #[serde(default)]
    utterances: Vec<ScheduledUtteranceSpec>,
    #[serde(default)]
    critter: Option<Critter>,
    #[serde(default)]
    rolling_ball: Option<(String, [f32; 2])>,
    #[serde(default)]
    timed_moves: Vec<(u16, MovePropSpec)>,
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
    labels: Vec<(String, WorldEntityId)>,
    start: u64,
    before: Option<Value>,
    output: Option<BufWriter<File>>,
    digest: Sha256,
    intervals: u64,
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
    fn open(&mut self, world: &mut HeadlessWorld, actor: OrganismId) -> Result<Value> {
        self.start = world.tick().raw();
        if self.stage.utterances.iter().any(|cue| cue.address_peer) {
            return Err("a peer cue requires a resident social peer fixture".into());
        }
        self.actor = Some(actor);
        self.output = Some(BufWriter::new(File::create_new(&self.path)?));
        if self.stage.spawn_props.len() > 4
            || self.stage.move_props.len() > 8
            || self.stage.observe_labels.len() > 4
            || self.stage.utterances.len() > 8
            || self.stage.timed_moves.len() > 16
        {
            return Err("stage exceeds fixture bounds".into());
        }
        for p in &self.stage.move_props {
            let id = resolve(world, &p.label)?;
            if world
                .entity(id)
                .is_none_or(|o| o.carried_by.is_some() || o.consumed)
            {
                return Err("stage may move only loose present props".into());
            }
            world.editor_move_object(id, p.position)?;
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
                position: p.position,
                radius: p.radius,
                nutrition: p.nutrition,
                hazard_pain: p.hazard_pain,
                token_id: p.token_id,
            })?;
            p.apply_temperature(world, id)?;
        }
        let mut ids = BTreeSet::new();
        if let Some(c) = &self.stage.critter {
            let id = resolve(world, &c.label)?;
            world.enable_autonomous_critter(id, c.seed, c.speed_per_tick, 4.0)?;
        }
        if let Some((label, offset)) = &self.stage.rolling_ball {
            let id = resolve(world, label)?;
            world.roll_player_toy(id, *offset)?;
        }
        for label in &self.stage.observe_labels {
            let id = resolve(world, label)?;
            if !ids.insert(id.raw()) {
                return Err("duplicate stage observation".into());
            }
            self.labels.push((label.clone(), id));
        }
        Ok(
            json!({"recipe":self.stage,"owner":actor,"opening_tick":self.start,"entities":self.labels}),
        )
    }

    fn before(&mut self, world: &mut HeadlessWorld) -> Result<()> {
        if self.before.is_some() {
            return Ok(());
        } // A GPU poll may leave biological time unchanged.
        let actor = self.actor.ok_or("stage was not opened")?;
        let tick = world.tick().raw();
        for (offset, p) in &self.stage.timed_moves {
            if tick - self.start == u64::from(*offset) {
                let id = resolve(world, &p.label)?;
                if world
                    .entity(id)
                    .is_none_or(|o| o.carried_by.is_some() || o.consumed)
                {
                    return Err("scheduled move needs a loose prop".into());
                }
                world.editor_move_object(id, p.position)?;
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
                    cue.source_position,
                    tokens,
                )?;
            }
        }
        let mut frame = frame(world, actor, false, &self.labels)?;
        frame["player_utterances"] = json!(world
            .audible_utterances()
            .iter()
            .filter(|u| u.source_kind == alife_core::UtteranceSourceKind::Player)
            .collect::<Vec<_>>());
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
        let after = frame(world, actor, step.is_some(), &self.labels)?;
        let mut channels = Vec::new();
        if let Some(joint) = step.and_then(|s| s.patch.outcome().joint.as_ref()) {
            for c in &joint.channel_outcomes {
                if let Some(e) = c.execution_evidence {
                    channels.push(json!({"channel":c.channel,"action":e.primitive,"target":e.command_target,
                        "succeeded":e.succeeded,"energy":c.physical.energy_cost,"contact":c.physical.contact,
                        "nutrition":e.body_inputs.nutrition}));
                }
            }
        }
        let heard = step.map(|s| &s.frame.sensory().language_context.heard_tokens);
        let mut line = json!({"before":before,"after":after,"heard":heard,"channels":channels,"paid":step.is_some(),
            "candidate_order":step.map(|s|s.frame.candidates().iter().map(|c|(c.action_id.raw(),c.target.entity)).collect::<Vec<_>>()),
            "utterances":world.audible_utterances(),"owner":actor});
        if let Some(step) = step.filter(|_| self.stage.record_cognition) {
            let header = step.patch.header();
            let upload = &step.memory_upload;
            let recall = runtime
                .last_memory_recall_receipts()
                .iter()
                .rev()
                .find(|receipt| {
                    receipt.organism_id_raw == actor.raw()
                        && receipt.base_frame_digest == upload.base_frame_digest()
                        && receipt.context_digest == upload.context_digest()
                });
            let updates = runtime
                .last_memory_update_receipts()
                .iter()
                .rev()
                .take_while(|receipt| receipt.sealed_sequence_id == header.sequence_id)
                .filter(|receipt| receipt.organism_id_raw == actor.raw())
                .collect::<Vec<_>>();
            let target = step.patch.prediction_target();
            let prediction =
                target.and_then(|t| runtime.stage_prediction_update(actor, t.target_digest));
            line["cognition"] = json!({
                "header":header,
                "causal_digest":step.patch.causal_digest()?,
                "memory_recall":recall,
                "memory_updates":updates,
                "candidate_forecasts":upload.cognitive_records().iter().filter(|record| record.forecast_available != 0)
                    .map(|record| json!([record.candidate_index, record.schema_version, record.values]))
                    .collect::<Vec<_>>(),
                "selected_prediction_target":target,
                "selected_prediction_error":prediction.map(|update|
                    json!([update.mean_absolute_error, update.mean_squared_error])),
                "cognitive_work":step.patch.cognitive_work(),
            });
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

pub fn run_qualia_stage(source: &Path, output: &Path, bytes: &[u8]) -> Result<Value> {
    let request: Request = serde_json::from_slice(bytes)?;
    if request.retention.direct_weights.is_some() || request.retention.max_decisions == 0 {
        return Err("a v3 stage requires committed input weights and a positive horizon".into());
    }
    let mut recorder = Recorder {
        stage: request.stage,
        path: output.join("intervals.jsonl"),
        actor: None,
        labels: Vec::new(),
        start: 0,
        before: None,
        output: None,
        digest: Sha256::new(),
        intervals: 0,
    };
    evaluate_with_observer(source, output, request.retention, Some(&mut recorder))
}
