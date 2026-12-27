//! Keep the same two life IDs on the world clock, including silent ticks.
//! A read-only draft is a potential cue. Only a committed patch counts as hearing.
use super::{check, placement::distance, Result, Runtime, SPEAKER};
use alife_core::{
    speech_prompt_flags_for_frame, ActionId, ActionKind, BodySnapshot, ExperiencePatch, HeardToken, MotorChannel,
    OrganismId, PhysicalActionOutcome, SensorProfile, SleepPhase, UtteranceSourceKind, Vec3f, WorldEntityId,
};
use alife_world::{AudibleUtterance, HeadlessWorld, DEFAULT_SPEECH_HEARING_RADIUS};
use serde::Serialize;
use serde_json::{json, Value};

mod tests;

#[derive(Serialize)]
struct Decision {
    outcome_tick: u64,
    kind: ActionKind,
    action_id: ActionId,
    target: Option<WorldEntityId>,
    target_position: Option<Vec3f>,
    success: bool,
    physical: PhysicalActionOutcome,
    vocal_payload_flags: Option<u32>,
    vocal_succeeded: Option<bool>,
    hearing_prompt_flags: u32,
}

impl Decision {
    fn read(patch: &ExperiencePatch) -> Self {
        let frame = patch.pre_action().perception();
        let action = &patch.decision().selected_action;
        let outcome = patch.outcome();
        Self {
            outcome_tick: outcome.outcome_tick.raw(),
            kind: action.kind,
            action_id: action.action_id,
            target: action.target_entity,
            target_position: action.target_position,
            success: outcome.success,
            physical: outcome.physical,
            vocal_payload_flags: patch
                .selected_bundle()
                .and_then(|b| b.channels.iter().find(|c| c.channel == MotorChannel::Vocal))
                .and_then(|c| c.payload.values.get(2))
                .copied(),
            vocal_succeeded: outcome
                .joint
                .as_ref()
                .and_then(|j| j.channel_outcomes.iter().find(|c| c.channel == MotorChannel::Vocal))
                .and_then(|c| c.execution_evidence)
                .map(|e| e.succeeded),
            hearing_prompt_flags: speech_prompt_flags_for_frame(patch.header().organism_id, frame),
        }
    }
}

#[derive(Serialize)]
struct Actor {
    #[serde(skip)]
    body: BodySnapshot,
    position: Vec3f,
    phase: SleepPhase,
    body_sleeping: bool,
    phase_after: Option<SleepPhase>,
    draft: Option<Vec<HeardToken>>,
    sealed_hearing: Option<Vec<HeardToken>>,
    decision: Option<Decision>,
    emitted: Option<AudibleUtterance>,
}

#[derive(Serialize)]
pub(super) struct Frame {
    tick: u64,
    separation_m: Option<f32>,
    speaker: Option<Actor>,
    listener: Option<Actor>,
}

impl Frame {
    pub fn before(world: &HeadlessWorld, listener: OrganismId, initial: bool) -> Result<Self> {
        let tick = world.tick();
        let index = (initial || !world.audible_utterances().is_empty())
            .then(|| world.build_perception_batch_index())
            .transpose()?;
        let sample = |id| -> Result<Option<Actor>> {
            let Some(r) = world.organism_registry().get(id) else { return Ok(None) };
            let body = world.entity(r.world_entity_id()).ok_or("missing peer body")?.grounded_observer_body(true);
            let phase = r.sleep_phase();
            // Never commit this preview. The runtime builds and commits its own fresh index and draft.
            let draft = if let Some(index) = index.as_ref().filter(|_| phase == SleepPhase::Awake) {
                let d = world
                    .perception_frame_draft_readonly(
                        id,
                        tick,
                        SensorProfile::GroundedTerrainVisionV1,
                        r.biochemistry().homeostasis,
                        index,
                        None,
                    )?
                    .draft;
                check(d.body() == body, "stale world draft body")?;
                Some(d.sensory().language_context.heard_tokens.iter().flatten().copied().collect())
            } else {
                None
            };
            Ok(Some(Actor {
                body,
                position: body.pose.translation,
                phase,
                body_sleeping: r.biochemistry().body.sleeping,
                phase_after: None,
                draft,
                sealed_hearing: None,
                decision: None,
                emitted: None,
            }))
        };
        let speaker = sample(SPEAKER)?;
        let listener = sample(listener)?;
        let separation_m = speaker.as_ref().zip(listener.as_ref()).map(|(a, b)| distance(a.position, b.position));
        Ok(Self { tick: tick.raw(), separation_m, speaker, listener })
    }

    pub fn after(&mut self, runtime: &Runtime, listener: OrganismId) -> Result<()> {
        let voices = runtime.active_utterances();
        for (id, actor) in [(SPEAKER, &mut self.speaker), (listener, &mut self.listener)] {
            let Some(actor) = actor else { continue };
            actor.phase_after = runtime.world().organism_registry().get(id).map(|r| r.sleep_phase());
            actor.emitted = voices
                .iter()
                .find(|v| {
                    v.source_kind == UtteranceSourceKind::Creature
                        && v.speaker_id == Some(id)
                        && v.emitted_tick.raw() == self.tick
                })
                .cloned();
            let retiring =
                runtime.epoch_final_ticks.iter().filter(|r| r.summary.patch_sealed).filter_map(|r| r.patch.as_ref());
            for patch in runtime.last_sealed_patches().iter().chain(retiring).filter(|p| {
                p.header().organism_id == id
                    && p.header().world_tick.raw() == self.tick
                    && p.outcome().outcome_tick == runtime.world().tick()
            }) {
                let frame = patch.pre_action().perception();
                check(
                    actor.sealed_hearing.is_none()
                        && frame.sensor_profile() == SensorProfile::GroundedTerrainVisionV1
                        && frame.body() == actor.body,
                    "duplicate patch or disagreement with pre-tick body",
                )?;
                actor.sealed_hearing =
                    Some(frame.sensory().language_context.heard_tokens.iter().flatten().copied().collect());
                actor.decision = Some(Decision::read(patch));
            }
        }
        Ok(())
    }

    // A missing seal is censored. Preserve both sides of an actual discrepancy
    // in the report, even when that discrepancy fails the test.
    pub fn cue_mismatch_tick(&self) -> Option<u64> {
        [&self.speaker, &self.listener]
            .into_iter()
            .flatten()
            .any(|a| a.sealed_hearing.as_deref().is_some_and(|heard| heard != a.draft.as_deref().unwrap_or_default()))
            .then_some(self.tick)
    }
}

fn slots(words: &[HeardToken], voice: &AudibleUtterance) -> usize {
    words
        .iter()
        .filter(|w| {
            w.source_kind == UtteranceSourceKind::Creature
                && w.utterance_id == voice.utterance_id
                && w.speaker_id == voice.speaker_id
                && w.addressee == voice.addressee
                && voice.tokens.get(usize::from(w.sequence_position)).is_some_and(|t| u32::from(t.raw()) == w.token_id)
        })
        .count()
}

// Calls live through the next tick. Join by identity, never by text or by call
// ordinal. A call in the hearing decision can itself be heard one tick later.
pub(super) fn exchanges(frames: &[Frame]) -> Vec<Value> {
    let mut rows = Vec::new();
    for (i, frame) in frames.iter().enumerate() {
        let next = frames.get(i + 1);
        for (source, receiver, back) in [
            (
                &frame.speaker,
                next.and_then(|f| f.listener.as_ref()),
                frames.get(i + 2).and_then(|f| f.speaker.as_ref()),
            ),
            (
                &frame.listener,
                next.and_then(|f| f.speaker.as_ref()),
                frames.get(i + 2).and_then(|f| f.listener.as_ref()),
            ),
        ] {
            let Some(voice) = source.as_ref().and_then(|a| a.emitted.as_ref()) else { continue };
            let range = receiver.map(|a| distance(voice.source_position, a.position));
            let preview = receiver.and_then(|a| a.draft.as_ref()).map(|d| slots(d, voice));
            let heard = receiver.and_then(|a| a.sealed_hearing.as_ref()).map(|words| slots(words, voice));
            let reply = receiver.and_then(|a| a.emitted.as_ref()).filter(|_| heard.is_some_and(|n| n > 0));
            let heard_back = reply.zip(back.and_then(|a| a.sealed_hearing.as_ref())).map(|(v, words)| slots(words, v));
            let status = match receiver {
                None if next.is_none() => "window_end",
                None => "retired",
                Some(_) if heard.is_some() => "sealed",
                Some(a) if a.phase_after.is_none() => "retired_without_seal",
                Some(a)
                    if a.phase != SleepPhase::Awake || a.phase_after != Some(SleepPhase::Awake) || a.body_sleeping =>
                {
                    "sleep_without_seal"
                }
                Some(_) => "no_seal",
            };
            rows.push(json!({
                "utterance_id": voice.utterance_id, "from": voice.speaker_id, "emitted_tick": frame.tick,
                "observed_receiver": if voice.speaker_id == Some(SPEAKER) { "listener" } else { "speaker" },
                "listener_tick": next.map(|f| f.tick), "listener_status": status, "source_distance_m": range,
                "in_range": range.map(|m| m < DEFAULT_SPEECH_HEARING_RADIUS),
                "draft_tokens": preview, "sealed_tokens": heard,
                "listener_decision": receiver.and_then(|a| a.decision.as_ref()),
                "call_on_hearing_tick": reply.map(|v| v.utterance_id), "sealed_tokens_back": heard_back,
            }));
        }
    }
    rows
}
