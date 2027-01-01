//! Presentation receipts travel with the runtime while the desktop worker owns it.
//! Several ticks can finish (and speech can expire) before the next Bevy Update.
use super::{point, Cue, Sound, MAX_CUES};
use crate::bevy_shell::LiveBrainPresentationFrame;
use alife_core::{DevelopmentStage, Tick, UtteranceSourceKind, WorldEntityId};
use alife_world::{island_dressing::IslandCareKind, AudibleUtterance, HeadlessWorld};
use std::collections::BTreeMap;

#[derive(Default)]
pub(crate) struct CommittedSounds {
    voices: BTreeMap<u64, Tick>,
    strikes: BTreeMap<u64, Tick>,
    pub(super) pending: Vec<Cue>,
    pub(crate) speech: Vec<AudibleUtterance>,
}

impl CommittedSounds {
    /// Remember the loaded bus without playing anything from a previous session.
    pub(crate) fn seeded(world: &HeadlessWorld) -> Self {
        let mut sounds = Self::default();
        sounds.observe(world, None);
        sounds
    }

    pub(crate) fn observe(&mut self, world: &HeadlessWorld, frame: Option<&LiveBrainPresentationFrame>) {
        let tick = world.tick();
        self.voices.retain(|_, expires| tick <= *expires);
        for voice in world.audible_utterances() {
            let Some(id) = voice.speaker_id else { continue };
            if voice.source_kind != UtteranceSourceKind::Creature
                || self.voices.insert(voice.utterance_id.raw(), voice.expires_after_tick).is_some()
            {
                continue;
            }
            let Some(frame) = frame else { continue };
            if self.speech.len() < crate::speech_presentation::MAX_TRACKED_SEEN_UTTERANCES {
                self.speech.push(voice.clone());
            }
            if self.pending.len() >= MAX_CUES {
                continue;
            }
            let child_pitch = world
                .organism_registry()
                .get(id)
                .and_then(|org| frame.organism(org.world_entity_id()))
                .and_then(|org| org.visible_life_stage(tick))
                .map_or(1.0, |stage| match stage {
                    DevelopmentStage::Hatchling => 1.42,
                    DevelopmentStage::Juvenile => 1.23,
                    DevelopmentStage::Adolescent => 1.11,
                    DevelopmentStage::Elder => 0.94,
                    _ => 1.0,
                });
            let token_pitch = voice.tokens.first().map_or(1.0, |w| 1.0 + (w.raw() % 5) as f32 * 0.04);
            self.pending.push(Cue {
                sound: Sound::Voice,
                place: Some(point(voice.source_position)),
                pitch: child_pitch * token_pitch * voice_register(id.raw()),
            });
        }

        let recent = |at: Tick| tick.raw().checked_sub(at.raw()).is_some_and(|age| age <= 4);
        self.strikes.retain(|_, at| recent(*at));
        let mut strike = |id: WorldEntityId, at: Tick, sound: Sound, pitch: f32| {
            if recent(at)
                && self.strikes.insert(id.raw(), at) != Some(at)
                && frame.is_some()
                && self.pending.len() < MAX_CUES
            {
                if let Some(obj) = world.entity(id) {
                    self.pending.push(Cue { sound, place: Some(point(obj.position)), pitch });
                }
            }
        };
        if let Some(state) = world.island_dressing_state() {
            for (&id, care) in &state.care {
                let Some(at) = care.struck_at else { continue };
                let sound = match care.kind {
                    IslandCareKind::Ball => Sound::Ball,
                    IslandCareKind::BellWheel => Sound::Bell,
                    IslandCareKind::Drum => Sound::Drum,
                    IslandCareKind::WindChimes => Sound::Chime,
                    _ => Sound::Stone,
                };
                let note = [261.63, 293.66, 329.63, 392.0, 440.0][usize::from(care.note) % 5];
                strike(WorldEntityId(id), at, sound, if sound == Sound::Drum { 1.0 } else { note / 261.63 });
            }
        }
        // The original rattle table has no dressing entry. A dressed instrument
        // can publish both receipts for a collision. Its authored note wins.
        if let Some((at, id)) = world.last_chime_strike() {
            if world.island_care(id).is_none() {
                strike(id, at, Sound::Chime, 1.0);
            }
        }
    }
}

// Stable across reload and growth, independent of utterance.
fn voice_register(id: u64) -> f32 {
    let seed = id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    0.915 + 0.17 * ((seed >> 48) as f32 / 65535.)
}
