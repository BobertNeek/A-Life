//! Read only the ordinary committed patches, public world bus and lifetime counters.
//! A missing ancillary command can mean *either* no selection or silent decode.
//! Neither losing logits nor the world's detailed rejection reason are sealed.
use super::{check, GpuLiveBrainRuntime as Runtime, Result};
use alife_core::{
    ActionKind, ExperiencePatch, LanguageCodebookV1, MotorChannel, SensorCapability, Tick, UtteranceSourceKind,
    CREATURE_ENGLISH_VOCABULARY_V2, VOCAL_CHANNEL_FLAG_ANCILLARY_V1, VOCAL_CHANNEL_FLAG_PEER_PROMPTED_V1,
    VOCAL_CHANNEL_FLAG_PROMPTED_V1, VOCAL_CHANNEL_PAYLOAD_MAGIC_V1,
};
use alife_world::{
    AudibleUtterance, SpatialSpeechBus, DEFAULT_SPEECH_HEARING_RADIUS, SPONTANEOUS_SPEECH_COOLDOWN_TICKS,
};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default, Serialize)]
struct Life {
    motor_layout: u16,
    motor_heads: u8,
    hearing_enabled: bool,
    resident_ticks: u64,
    sealed: u64,
    vocal_candidate_frames: u64,
    vocal_global_wins: u64,
    no_vocal_command: u64,
    empty_payloads: u64,
    decoded_payloads: u64,
    decoded_tokens: u64,
    ancillary_payloads: u64,
    player_prompt_flag: u64,
    peer_prompt_flag: u64,
    rejected: u64,
    rejected_in_observed_spontaneous_cooldown: u64,
    rejected_token_counts: BTreeMap<u32, u64>,
    execution_unavailable: u64,
    executed: u64,
    executed_with_player_prompt: u64,
    executed_with_peer_prompt: u64,
    executed_unprompted: u64,
    emitted: u64,
    player_tokens_heard: u64,
    peer_tokens_heard: u64,
    teacher_tokens_heard: u64,
    passive_utterances: u64,
    passive_heard_tokens: u64,
    #[serde(skip)]
    start: (u64, u64),
    #[serde(skip)]
    last_emission: Option<u64>,
    #[serde(skip)]
    pre_tick_body: (u64, f32, f32),
}

impl Life {
    fn counters(&mut self, said: u64, heard: u64) -> Result<()> {
        self.passive_utterances = said.checked_sub(self.start.0).ok_or("regressed speech counter")?;
        self.passive_heard_tokens = heard.checked_sub(self.start.1).ok_or("regressed hearing counter")?;
        Ok(())
    }

    fn matches(&self) -> bool {
        self.executed == self.emitted
            && self.emitted == self.passive_utterances
            && self.player_tokens_heard + self.peer_tokens_heard + self.teacher_tokens_heard
                == self.passive_heard_tokens
            && self.no_vocal_command + self.empty_payloads + self.decoded_payloads == self.sealed
            && self.rejected + self.executed + self.execution_unavailable == self.empty_payloads + self.decoded_payloads
    }

    fn motor(&mut self, patch: &ExperiencePatch, emitted: Option<&mut Call>) -> Result<bool> {
        self.sealed += 1;
        let frame = patch.pre_action().perception();
        let winner = &patch.decision().selected_action;
        let offered = frame.candidates().iter().any(|c| c.kind == ActionKind::Vocalize);
        self.vocal_candidate_frames += u64::from(offered);
        self.vocal_global_wins += u64::from(winner.kind == ActionKind::Vocalize);
        let bundle = patch.selected_bundle().ok_or("missing ordinary motor bundle")?;
        let Some(cmd) = bundle.channels.iter().find(|c| c.channel == MotorChannel::Vocal) else {
            self.no_vocal_command += 1;
            return Ok(emitted.is_none() && winner.kind != ActionKind::Vocalize);
        };
        let values = cmd.payload.values.as_slice();
        let mut player = false;
        let mut peer = false;
        if values.is_empty() {
            self.empty_payloads += 1;
        } else {
            check(values.len() > 4 && values[0] == VOCAL_CHANNEL_PAYLOAD_MAGIC_V1, "invalid sealed vocal payload")?;
            self.decoded_payloads += 1;
            self.decoded_tokens += (values.len() - 4) as u64;
            self.ancillary_payloads += u64::from(values[2] & VOCAL_CHANNEL_FLAG_ANCILLARY_V1 != 0);
            player = values[2] & VOCAL_CHANNEL_FLAG_PROMPTED_V1 != 0;
            peer = values[2] & VOCAL_CHANNEL_FLAG_PEER_PROMPTED_V1 != 0;
            self.player_prompt_flag += u64::from(player);
            self.peer_prompt_flag += u64::from(peer);
        }
        let spontaneous = !values.is_empty() && !player && !peer;
        let execution = patch
            .outcome()
            .joint
            .as_ref()
            .and_then(|joint| joint.channel_outcomes.iter().find(|c| c.channel == MotorChannel::Vocal))
            .and_then(|c| c.execution_evidence)
            .map(|e| e.succeeded);
        match execution {
            Some(true) => {
                self.executed += 1;
                self.executed_with_player_prompt += u64::from(player);
                self.executed_with_peer_prompt += u64::from(peer);
                self.executed_unprompted += u64::from(spontaneous);
            }
            Some(false) => {
                self.rejected += 1;
                for &token in values.iter().skip(4) {
                    *self.rejected_token_counts.entry(token).or_default() += 1;
                }
                let tick = patch.header().world_tick.raw();
                if spontaneous && self.last_emission.is_some_and(|last| tick - last < SPONTANEOUS_SPEECH_COOLDOWN_TICKS)
                {
                    self.rejected_in_observed_spontaneous_cooldown += 1;
                }
            }
            None => self.execution_unavailable += 1,
        }
        let Some(call) = emitted else { return Ok(execution != Some(true)) };
        let neural = patch.decision().neural_evidence()?;
        let (age_ticks, health, energy) = self.pre_tick_body;
        call.context = Some(json!({
            "pre_tick": {"age_ticks": age_ticks, "health": health, "energy": energy},
            "drives": patch.pre_action().homeostasis().drives,
            "winner": winner, "winner_candidate": neural.candidate_index, "winner_raw_logit": neural.logit,
            "commands": bundle.channels, "vocal_execution": execution,
        }));
        self.last_emission = Some(call.voice.emitted_tick.raw());
        Ok(execution == Some(true)
            && !values.is_empty()
            && call.voice.speech_act.map(|act| u32::from(act.raw())) == Some(values[1])
            && call.voice.tokens.iter().map(|token| u32::from(token.raw())).eq(values[4..].iter().copied()))
    }
}

#[derive(Serialize)]
struct Call {
    voice: AudibleUtterance,
    carry_in: bool,
    symbols: Vec<String>,
    canonical_roots: Vec<Option<&'static str>>,
    context: Option<Value>,
    nearest_peer_id: Option<u64>,
    nearest_peer_m: Option<f32>,
    peers_in_range_m: BTreeMap<u64, f32>,
    in_range_with_sealed_frame: BTreeSet<u64>,
    heard_token_count_by_listener: BTreeMap<u64, u64>,
    sampled_listener_ticks: u64,
}

impl Call {
    fn new(runtime: &Runtime, voice: AudibleUtterance, carry_in: bool) -> Result<Self> {
        let mut nearest: Option<(u64, f32)> = None;
        let mut in_range = BTreeMap::new();
        for peer in runtime.world().organism_registry().iter() {
            if Some(peer.organism_id()) == voice.speaker_id {
                continue;
            }
            let p = runtime.world().entity(peer.world_entity_id()).ok_or("missing peer")?.position;
            let s = voice.source_position;
            let distance = ((p.x - s.x).powi(2) + (p.y - s.y).powi(2) + (p.z - s.z).powi(2)).sqrt();
            if nearest.is_none_or(|(_, d)| distance < d) {
                nearest = Some((peer.organism_id().raw(), distance));
            }
            if distance < DEFAULT_SPEECH_HEARING_RADIUS {
                in_range.insert(peer.organism_id().raw(), distance);
            }
        }
        let book = LanguageCodebookV1::canonical();
        Ok(Self {
            symbols: voice.tokens.iter().map(|t| book.pronounceable_symbol(*t)).collect(),
            canonical_roots: voice
                .tokens
                .iter()
                .map(|t| {
                    CREATURE_ENGLISH_VOCABULARY_V2.iter().find_map(|&(word, code)| (code == t.raw()).then_some(word))
                })
                .collect(),
            voice,
            carry_in,
            context: None,
            nearest_peer_id: nearest.map(|(id, _)| id),
            nearest_peer_m: nearest.map(|(_, distance)| distance),
            peers_in_range_m: in_range,
            in_range_with_sealed_frame: BTreeSet::new(),
            heard_token_count_by_listener: BTreeMap::new(),
            sampled_listener_ticks: 0,
        })
    }
}

pub(super) struct Input {
    tick: Tick,
    bus: SpatialSpeechBus,
    ids: Vec<u64>,
    carry_in: bool,
}

#[derive(Default)]
pub(super) struct Trace {
    lives: BTreeMap<u64, Life>,
    calls: BTreeMap<u64, Call>,
    delivery_mismatches: u64,
    delivery_unverified: u64,
    motor_mismatches: u64,
}

impl Trace {
    pub(super) fn new(runtime: &Runtime) -> Result<Self> {
        let mut this = Self::default();
        // Restrict deltas to this sample. Old milestones can have incomplete
        // lifetime totals for retired actors without losing live counters.
        for record in runtime.world().organism_registry().iter() {
            let id = record.organism_id();
            let stats = runtime.passive_life_statistics(id).ok_or("missing initial counters")?;
            this.lives.entry(id.raw()).or_default().start =
                (stats.narration_utterances(), stats.heard_token_exposures());
        }
        for voice in runtime.active_utterances() {
            this.calls.insert(voice.utterance_id.raw(), Call::new(runtime, voice, true)?);
        }
        Ok(this)
    }

    pub(super) fn before(&mut self, runtime: &Runtime) -> Result<Input> {
        for record in runtime.world().organism_registry().iter() {
            let life = self.lives.entry(record.organism_id().raw()).or_default();
            life.resident_ticks += 1;
            let arch = record.phenotype().brain_genome.cognitive_architecture();
            life.motor_layout = arch.motor_layout_schema_version();
            life.motor_heads = arch.motor_head_count();
            life.hearing_enabled = record.embodiment().sensor_gain(SensorCapability::Hearing) > 0.0;
            let bio = record.biochemistry();
            life.pre_tick_body = (bio.development.age_ticks.raw(), bio.body.health, bio.body.energy);
        }
        let tick = runtime.world().tick();
        let voices = runtime.active_utterances();
        let mut ids = Vec::new();
        let mut carry_in = false;
        for voice in &voices {
            let uid = voice.utterance_id.raw();
            // The directed player control arrives between new() and before().
            if let std::collections::btree_map::Entry::Vacant(entry) = self.calls.entry(uid) {
                entry.insert(Call::new(runtime, voice.clone(), false)?);
            }
            let call = self.calls.get_mut(&uid).unwrap();
            carry_in |= call.carry_in;
            call.sampled_listener_ticks += 1;
            ids.push(uid);
        }
        Ok(Input { tick, ids, carry_in, bus: SpatialSpeechBus::restore(voices, tick)? })
    }

    fn hearing(&mut self, input: &Input, patch: &ExperiencePatch) -> Result<()> {
        let id = patch.header().organism_id;
        let life = self.lives.get_mut(&id.raw()).ok_or("unknown listener")?;
        let frame = patch.pre_action().perception();
        let slots = &frame.sensory().language_context.heard_tokens;
        for uid in &input.ids {
            let call = self.calls.get_mut(uid).unwrap();
            if call.peers_in_range_m.contains_key(&id.raw()) {
                call.in_range_with_sealed_frame.insert(id.raw());
            }
        }
        if input.carry_in {
            // A pre-save listener may already have received a still-active call.
            // The delivery history is private. Still count the actual sealed slots.
            self.delivery_unverified += 1;
        } else {
            let expected = if life.hearing_enabled && !input.ids.is_empty() {
                input.bus.heard_tokens_filtered(id, frame.body().pose.translation, input.tick, |uid| {
                    self.calls[&uid.raw()].heard_token_count_by_listener.contains_key(&id.raw())
                })?
            } else {
                Vec::new()
            };
            // Confidence is gain-scaled by the body after spatial delivery.
            let identity = |word: &alife_core::HeardToken| {
                (
                    word.utterance_id,
                    word.source_kind,
                    word.speaker_id,
                    word.addressee,
                    word.sequence_position,
                    word.token_id,
                )
            };
            if !expected.iter().map(identity).eq(slots.iter().flatten().map(identity)) {
                self.delivery_mismatches += 1;
            }
        }
        for token in slots.iter().flatten() {
            match token.source_kind {
                UtteranceSourceKind::Player => life.player_tokens_heard += 1,
                UtteranceSourceKind::Creature => life.peer_tokens_heard += 1,
                UtteranceSourceKind::Teacher => life.teacher_tokens_heard += 1,
            }
            let call = self.calls.get_mut(&token.utterance_id.raw()).ok_or("untracked heard utterance")?;
            *call.heard_token_count_by_listener.entry(id.raw()).or_default() += 1;
        }
        Ok(())
    }

    pub(super) fn after(&mut self, runtime: &Runtime, input: Input) -> Result<()> {
        let mut emitted = BTreeMap::new();
        for voice in runtime.active_utterances() {
            if voice.source_kind != UtteranceSourceKind::Creature || voice.emitted_tick != input.tick {
                continue;
            }
            let speaker = voice.speaker_id.ok_or("missing speaker")?.raw();
            let uid = voice.utterance_id.raw();
            check(emitted.insert(speaker, uid).is_none(), "duplicate vocal channel")?;
            check(self.calls.insert(uid, Call::new(runtime, voice, false)?).is_none(), "reused utterance ID")?;
            self.lives.get_mut(&speaker).ok_or("unknown speaker")?.emitted += 1;
        }
        let retired =
            runtime.epoch_final_ticks.iter().filter(|t| t.summary.patch_sealed).filter_map(|t| t.patch.as_ref());
        let mut sealed = 0;
        for patch in runtime
            .last_sealed_patches()
            .iter()
            .chain(retired)
            .filter(|p| p.header().world_tick == input.tick && p.outcome().outcome_tick == runtime.world().tick())
        {
            sealed += 1;
            self.hearing(&input, patch)?;
            let actor = patch.header().organism_id.raw();
            let call = emitted.remove(&actor).and_then(|uid| self.calls.get_mut(&uid));
            if !self.lives.get_mut(&actor).unwrap().motor(patch, call)? {
                self.motor_mismatches += 1;
            }
        }
        check(sealed == runtime.last_gpu_authority_receipts().len(), "missing or stale sealed speech sample")?;
        self.motor_mismatches += emitted.len() as u64;
        for record in runtime.world().organism_registry().iter() {
            let id = record.organism_id();
            let stats = runtime.passive_life_statistics(id).ok_or("missing counters")?;
            self.lives
                .entry(id.raw())
                .or_default()
                .counters(stats.narration_utterances(), stats.heard_token_exposures())?;
        }
        for t in &runtime.epoch_final_ticks {
            self.lives
                .get_mut(&t.summary.organism_id.raw())
                .ok_or("unknown retiring actor")?
                .counters(t.utterances, t.heard_tokens)?;
        }
        Ok(())
    }

    pub(super) fn report(self, receipts: u64) -> Value {
        let sum = |field: fn(&Life) -> u64| self.lives.values().map(field).sum::<u64>();
        let opportunities = sum(|l| l.vocal_candidate_frames);
        let wins = sum(|l| l.vocal_global_wins);
        let sampled = self.calls.values().filter(|c| {
            c.voice.source_kind == UtteranceSourceKind::Creature && !c.carry_in && c.sampled_listener_ticks > 0
        });
        let consistent = self.delivery_mismatches == 0
            && self.motor_mismatches == 0
            && sum(|l| l.sealed) == receipts
            && self.lives.values().all(Life::matches);
        json!({
            "consistent": consistent, "resident_ticks": sum(|l| l.resident_ticks), "sealed": sum(|l| l.sealed),
            "vocal_candidate_frames": opportunities, "vocal_global_wins": wins,
            "unavailable": {
                "losing_vocal_ranks": opportunities.saturating_sub(wins), "vocal_margins": opportunities,
                "decode_without_vocal_command": sum(|l| l.no_vocal_command),
                "rejection_reason": sum(|l| l.rejected), "execution": sum(|l| l.execution_unavailable),
                "pre_save_delivery_history_frames": self.delivery_unverified,
            },
            "empty_payloads": sum(|l| l.empty_payloads), "decoded_payloads": sum(|l| l.decoded_payloads),
            "decoded_tokens": sum(|l| l.decoded_tokens), "ancillary_payloads": sum(|l| l.ancillary_payloads),
            "rejected": sum(|l| l.rejected), "rejected_in_observed_spontaneous_cooldown": sum(|l| l.rejected_in_observed_spontaneous_cooldown),
            "executed": sum(|l| l.executed), "emitted": sum(|l| l.emitted),
            "executed_unprompted": sum(|l| l.executed_unprompted),
            "executed_with_player_prompt": sum(|l| l.executed_with_player_prompt),
            "executed_with_peer_prompt": sum(|l| l.executed_with_peer_prompt),
            "creature_calls_with_listener_tick": sampled.clone().count(),
            "sampled_calls_with_peer_in_range": sampled.clone().filter(|c| !c.peers_in_range_m.is_empty()).count(),
            "sampled_calls_heard": sampled.filter(|c| !c.heard_token_count_by_listener.is_empty()).count(),
            "passive_utterances": sum(|l| l.passive_utterances), "passive_heard_tokens": sum(|l| l.passive_heard_tokens),
            "player_tokens_heard": sum(|l| l.player_tokens_heard), "peer_tokens_heard": sum(|l| l.peer_tokens_heard),
            "teacher_tokens_heard": sum(|l| l.teacher_tokens_heard), "hearing_radius_m": DEFAULT_SPEECH_HEARING_RADIUS,
            "delivery_mismatches": self.delivery_mismatches, "motor_mismatches": self.motor_mismatches,
            "by_life": self.lives, "calls": self.calls,
        })
    }
}
