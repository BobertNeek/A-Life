//! Headless speech presentation, addressing, narration frequency, and trusted binding helpers.
//! Owned by the game UI layer; decoupled from the world hearing bus's short tick lifetime.
#![cfg_attr(not(all(feature = "bevy-app", feature = "gpu-runtime")), allow(dead_code))]

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use alife_core::{
    creature_english_vocabulary_bindings, LanguageCodebookV1, LanguageGroundingLedger, LanguageTokenId,
    NovelLanguageToken, OrganismId, ScaffoldContractError, SpeechActKind, SpeechTranslationInput,
    SpeechTranslationReceipt, SpeechTranslationRequest, SurfaceTokenBinding, Tick, UtteranceId, UtteranceSourceKind,
    Validate, CREATURE_ENGLISH_VOCABULARY_V2, SPEECH_TRANSLATION_MAX_BINDINGS,
};
use alife_world::{AudibleUtterance, HeadlessWorld, WorldObjectKind};

use crate::player_settings::SpeechFrequencySetting;

/// Consistent human-readable display duration for spatial speech bubbles and subtitles.
pub(crate) const BUBBLE_DISPLAY_DURATION_SECS: f32 = 4.0;
/// Per-speaker ambient chatter cooldown when the user explicitly selects `Sparse`.
pub(crate) const SPARSE_AMBIENT_COOLDOWN_SECS: f32 = 12.0;
/// Window after player speech during which creature replies bypass ambient throttling.
pub(crate) const RECENT_PLAYER_SPEECH_WINDOW_SECS: f32 = 15.0;
/// Maximum seen utterance IDs remembered to prevent stale replay while paused or ticking.
pub(crate) const MAX_TRACKED_SEEN_UTTERANCES: usize = 256;
/// Maximum persisted novel bindings per save (`129..=192` LearnedAliasDialect band).
pub(crate) const MAX_PERSISTED_BINDINGS_PER_SAVE: usize = 64;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum NarrationDisplayFrequency {
    Off,
    Sparse,
    #[default]
    Normal,
    Frequent,
}

impl NarrationDisplayFrequency {
    pub(crate) const fn next(self) -> Self {
        match self {
            Self::Off => Self::Sparse,
            Self::Sparse => Self::Normal,
            Self::Normal => Self::Frequent,
            Self::Frequent => Self::Off,
        }
    }

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Sparse => "sparse",
            Self::Normal => "normal",
            Self::Frequent => "frequent",
        }
    }

    pub(crate) const fn from_setting(s: SpeechFrequencySetting) -> Self {
        match s {
            SpeechFrequencySetting::Off => Self::Off,
            SpeechFrequencySetting::Sparse => Self::Sparse,
            SpeechFrequencySetting::Normal => Self::Normal,
            SpeechFrequencySetting::Frequent => Self::Frequent,
        }
    }

    pub(crate) const fn to_setting(self) -> SpeechFrequencySetting {
        match self {
            Self::Off => SpeechFrequencySetting::Off,
            Self::Sparse => SpeechFrequencySetting::Sparse,
            Self::Normal => SpeechFrequencySetting::Normal,
            Self::Frequent => SpeechFrequencySetting::Frequent,
        }
    }
}

pub(crate) const fn is_novel_alias_token(token: LanguageTokenId) -> bool {
    let raw = token.raw();
    raw >= 129 && raw <= 192
}

pub(crate) fn canonical_vocabulary_bindings() -> Vec<SurfaceTokenBinding> {
    creature_english_vocabulary_bindings()
}

pub(crate) fn validate_persisted_novel_bindings(bindings: &[SurfaceTokenBinding]) -> Result<(), &'static str> {
    if bindings.len() > MAX_PERSISTED_BINDINGS_PER_SAVE {
        return Err("too many persisted novel speech bindings");
    }
    let mut surfaces = BTreeSet::new();
    let mut tokens = BTreeSet::new();
    for binding in bindings {
        binding.validate_contract().map_err(|_| "invalid persisted speech binding")?;
        if !is_novel_alias_token(binding.token) {
            return Err("persisted speech binding must stay in the learned alias token band (129..=192)");
        }
        if CREATURE_ENGLISH_VOCABULARY_V2.iter().any(|&(word, _)| word == binding.surface.as_str()) {
            return Err("persisted novel speech binding collides with canonical vocabulary");
        }
        if !surfaces.insert(binding.surface.as_str()) {
            return Err("duplicate surface in persisted speech bindings");
        }
        if !tokens.insert(binding.token.raw()) {
            return Err("duplicate token ID in persisted speech bindings");
        }
    }
    Ok(())
}

pub(crate) fn trusted_bindings_for_save(
    save_id: &str,
    saved_by_save: &BTreeMap<String, Vec<SurfaceTokenBinding>>,
) -> Vec<SurfaceTokenBinding> {
    let mut out = canonical_vocabulary_bindings();
    let Some(saved) = saved_by_save.get(save_id) else {
        return out;
    };
    let mut surfaces: BTreeSet<String> = out.iter().map(|b| b.surface.clone()).collect();
    let mut tokens: BTreeSet<u16> = out.iter().map(|b| b.token.raw()).collect();
    for binding in saved {
        if out.len() >= SPEECH_TRANSLATION_MAX_BINDINGS {
            break;
        }
        if binding.validate_contract().is_err() || !is_novel_alias_token(binding.token) {
            continue;
        }
        if surfaces.contains(&binding.surface) || tokens.contains(&binding.token.raw()) {
            continue;
        }
        surfaces.insert(binding.surface.clone());
        tokens.insert(binding.token.raw());
        out.push(binding.clone());
    }
    out
}

pub(crate) fn extract_persisted_novel_bindings(bindings: &[SurfaceTokenBinding]) -> Vec<SurfaceTokenBinding> {
    let mut out = Vec::new();
    let mut surfaces = BTreeSet::new();
    let mut tokens = BTreeSet::new();
    for binding in bindings {
        if out.len() >= MAX_PERSISTED_BINDINGS_PER_SAVE {
            break;
        }
        if binding.validate_contract().is_err() || !is_novel_alias_token(binding.token) {
            continue;
        }
        if CREATURE_ENGLISH_VOCABULARY_V2.iter().any(|&(word, _)| word == binding.surface.as_str()) {
            continue;
        }
        if surfaces.insert(binding.surface.as_str()) && tokens.insert(binding.token.raw()) {
            out.push(binding.clone());
        }
    }
    out
}

/// Stage the entire phrase against the current dictionary. A worker may have
/// translated it before another utterance or a new grounding claimed a slot.
fn stage_novel_tokens(
    bindings: &[SurfaceTokenBinding],
    novel_tokens: &[NovelLanguageToken],
    reserved_learned_mask: u64,
) -> Result<Vec<SurfaceTokenBinding>, ScaffoldContractError> {
    let mut pending = Vec::with_capacity(novel_tokens.len());
    for novel in novel_tokens {
        let candidate = SurfaceTokenBinding::try_new(&novel.surface, novel.token)?;
        if bindings.len() + pending.len() >= SPEECH_TRANSLATION_MAX_BINDINGS
            || !is_novel_alias_token(novel.token)
            || reserved_learned_mask & (1_u64 << (novel.token.raw() - 129)) != 0
            || bindings.iter().chain(&pending).any(|b| b.token == candidate.token || b.surface == candidate.surface)
        {
            return Err(ScaffoldContractError::InvalidPerceptionFrame);
        }
        pending.push(candidate);
    }
    validate_persisted_novel_bindings(&pending).map_err(|_| ScaffoldContractError::InvalidPerceptionFrame)?;
    Ok(pending)
}

/// No world emission on a stale translation, no dictionary change on a failed emission.
pub(crate) fn emit_bound_player_speech(
    bindings: &mut Vec<SurfaceTokenBinding>,
    receipt: &mut SpeechTranslationReceipt,
    addressee: Option<OrganismId>,
    reserved_learned_mask: u64,
    emit: impl FnOnce(Vec<LanguageTokenId>) -> Result<AudibleUtterance, crate::GameAppShellError>,
) -> Result<AudibleUtterance, crate::GameAppShellError> {
    receipt.validate_contract()?;
    let pending = stage_novel_tokens(bindings, &receipt.novel_tokens, reserved_learned_mask)?;
    if receipt.addressee != addressee
        || receipt.literal_tokens.iter().any(|token| !bindings.iter().chain(&pending).any(|b| b.token == *token))
    {
        return Err(ScaffoldContractError::InvalidPerceptionFrame.into());
    }
    let audible = emit(receipt.literal_tokens.clone())?;
    receipt.utterance_id = audible.utterance_id;
    bindings.extend(pending);
    Ok(audible)
}

/// Canonical words are surface conventions. A save's spelling for a learned
/// code can only gloss a speaker's own earlier, sealed exposure to that code.
pub(crate) fn creature_speech_request(
    utterance: &AudibleUtterance,
    bindings: &[SurfaceTokenBinding],
    ledger: Option<&LanguageGroundingLedger>,
) -> Result<SpeechTranslationRequest, ScaffoldContractError> {
    let speaker = utterance.speaker_id.ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
    if utterance.source_kind != UtteranceSourceKind::Creature {
        return Err(ScaffoldContractError::InvalidPerceptionFrame);
    }
    let known = bindings
        .iter()
        .filter(|b| utterance.tokens.contains(&b.token))
        .filter(|b| {
            !is_novel_alias_token(b.token)
                || ledger.is_some_and(|ledger| {
                    ledger.utterance_receipts_v2().iter().any(|r| {
                        r.organism_id == speaker
                            && r.token == b.token
                            && r.utterance_id != utterance.utterance_id
                            && r.outcome_tick <= utterance.emitted_tick
                    })
                })
        })
        .cloned()
        .collect();
    SpeechTranslationRequest::try_new(
        utterance.utterance_id,
        utterance.addressee,
        SpeechTranslationInput::CreatureTokens { tokens: utterance.tokens.clone() },
        known,
    )
}

/// Validates a creature translation receipt before it can be rendered in UI bubbles or subtitles,
/// preventing untrusted SLM text injection or token forgery.
pub(crate) fn validate_creature_receipt(
    receipt: &SpeechTranslationReceipt,
    expected_id: UtteranceId,
    expected_tokens: &[LanguageTokenId],
    trusted_bindings: &[SurfaceTokenBinding],
) -> Result<(), &'static str> {
    receipt.validate_contract().map_err(|_| "creature speech receipt failed contract validation")?;
    if receipt.utterance_id != expected_id {
        return Err("creature speech receipt utterance ID mismatch");
    }
    if receipt.literal_tokens != expected_tokens {
        return Err("creature speech receipt altered original creature tokens");
    }
    if receipt.literal_text.chars().any(char::is_control) || receipt.rendered_text.chars().any(char::is_control) {
        return Err("creature speech receipt contained control characters");
    }
    if !receipt.novel_tokens.is_empty() {
        return Err("creature speech cannot allocate word bindings");
    }
    let cb = LanguageCodebookV1::canonical();
    let mut any_unbound = false;
    let mut symbols = receipt.literal_text.split(' ');
    let marked = receipt.rendered_text.strip_prefix("[uncertain] ");
    let mut words = marked.unwrap_or(&receipt.rendered_text).split(' ');
    for &token in expected_tokens {
        let literal = cb.pronounceable_symbol(token);
        let binding = trusted_bindings.iter().find(|b| b.token == token);
        any_unbound |= binding.is_none();
        let expected = binding.map_or(literal.as_str(), |b| b.surface.as_str());
        if symbols.next() != Some(literal.as_str()) || words.next() != Some(expected) {
            return Err("creature speech receipt injected ungrounded text");
        }
    }
    if symbols.next().is_some() || words.next().is_some() {
        return Err("creature speech receipt word count did not match creature tokens");
    }
    if any_unbound != receipt.uncertain || any_unbound != marked.is_some() {
        return Err("creature speech receipt misrepresented uncertainty");
    }
    Ok(())
}

/// Resolves an explicit addressed creature prefix (e.g. `"Luna, eat berry"` or `"creature 3: come"`)
/// and strips the addressing prefix when meaningful message content follows, while preserving
/// bare-name calls (e.g. `"Luna"` or `"Luna!"`) and enforcing ambiguity rejection.
pub(crate) fn resolve_addressed_player_speech(
    text: &str,
    world: &HeadlessWorld,
) -> Result<(Option<OrganismId>, String), &'static str> {
    let trimmed = text.trim();
    let mut matches: BTreeMap<u64, usize> = BTreeMap::new();
    for obj in world.object_snapshot_map().values().filter(|o| o.kind == WorldObjectKind::Agent && !o.consumed) {
        let Some(org) = obj.organism_id else { continue };
        if world
            .organism_registry()
            .get(org)
            .is_some_and(|r| !r.lifecycle().is_alive() || r.world_entity_id() != obj.id)
        {
            continue;
        }
        let candidates = [obj.label.as_str(), &format!("creature {}", org.raw())];
        let mut best_end: Option<usize> = None;
        for label in candidates {
            if let Some(end_byte) = match_case_insensitive_address_prefix(trimmed, label) {
                best_end = Some(best_end.map_or(end_byte, |prev| prev.max(end_byte)));
            }
        }
        if let Some(end_byte) = best_end {
            matches.entry(org.raw()).and_modify(|e| *e = (*e).max(end_byte)).or_insert(end_byte);
        }
    }
    match matches.len() {
        0 => Ok((None, trimmed.to_string())),
        1 => {
            let (raw_org, end_byte) = matches.into_iter().next().expect("single matched addressee");
            let rest = &trimmed[end_byte..];
            let stripped =
                rest.trim_start_matches(|c: char| c.is_whitespace() || matches!(c, ',' | ':' | ';' | '!' | '?'));
            let spoken = if stripped.chars().any(char::is_alphanumeric) { stripped } else { trimmed };
            Ok((Some(OrganismId(raw_org)), spoken.to_string()))
        }
        _ => Err(
            "Speech failed: that name matches more than one individual. Use a unique name or select one and omit the name.",
        ),
    }
}

#[cfg(test)]
pub(crate) fn named_addressee(text: &str, world: &HeadlessWorld) -> Result<Option<OrganismId>, &'static str> {
    resolve_addressed_player_speech(text, world).map(|(id, _)| id)
}

fn match_case_insensitive_address_prefix(trimmed: &str, label: &str) -> Option<usize> {
    let label_lower: Vec<char> = label.trim().to_lowercase().chars().collect();
    if label_lower.is_empty() {
        return None;
    }
    let mut matched = 0usize;
    let mut end_byte = None;
    for (byte_idx, ch) in trimmed.char_indices() {
        let lower_chars: Vec<char> = ch.to_lowercase().collect();
        if matched + lower_chars.len() > label_lower.len() {
            return None;
        }
        for lc in lower_chars {
            if label_lower[matched] != lc {
                return None;
            }
            matched += 1;
        }
        if matched == label_lower.len() {
            end_byte = Some(byte_idx + ch.len_utf8());
            break;
        }
    }
    let end = end_byte?;
    let rest = &trimmed[end..];
    let valid_boundary = rest.is_empty()
        || rest.chars().next().is_some_and(|c| {
            c.is_whitespace()
                || matches!(c, ',' | ':' | ';')
                || (matches!(c, '!' | '?')
                    && rest[c.len_utf8()..].chars().next().is_none_or(|n| n.is_whitespace() || matches!(n, '!' | '?')))
        });
    valid_boundary.then_some(end)
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ActiveCreatureBubble {
    pub(crate) utterance_id: UtteranceId,
    pub(crate) speaker_id: OrganismId,
    pub(crate) emitted_tick: Tick,
    pub(crate) tokens: Vec<LanguageTokenId>,
    pub(crate) shown_at_secs: f32,
    pub(crate) expires_at_secs: f32,
    pub(crate) receipt: Option<SpeechTranslationReceipt>,
}

impl ActiveCreatureBubble {
    /// Freeze the speaker's validated words at emission. Never retranslate a
    /// bubble with the save dictionary as the player adds more names.
    pub(crate) fn spoken_text(&self) -> String {
        if let Some(receipt) =
            self.receipt.as_ref().filter(|r| r.utterance_id == self.utterance_id && r.literal_tokens == self.tokens)
        {
            return receipt.rendered_text.strip_prefix("[uncertain] ").unwrap_or(&receipt.rendered_text).to_owned();
        }
        let codebook = LanguageCodebookV1::canonical();
        self.tokens.iter().map(|&t| codebook.pronounceable_symbol(t)).collect::<Vec<_>>().join(" ")
    }
}

/// UI-owned creature speech presentation cache decoupled from the world bus's short hearing lifetime.
#[derive(Debug, Clone, Default)]
pub(crate) struct CreatureSpeechPresentationBuffer {
    seen_order: VecDeque<UtteranceId>,
    seen_set: BTreeSet<UtteranceId>,
    latest_speaker_utterance: BTreeMap<u64, UtteranceId>,
    last_ambient_shown_at: BTreeMap<u64, f32>,
    last_player_speech_at: Option<f32>,
    active_bubbles: Vec<ActiveCreatureBubble>,
    active_subtitle_utterance: Option<UtteranceId>,
}

impl CreatureSpeechPresentationBuffer {
    pub(crate) fn note_player_speech(&mut self, now_secs: f32) {
        self.last_player_speech_at = Some(now_secs);
    }

    pub(crate) fn active_bubbles(&self) -> &[ActiveCreatureBubble] {
        &self.active_bubbles
    }

    pub(crate) fn is_seen(&self, id: UtteranceId) -> bool {
        self.seen_set.contains(&id)
    }

    pub(crate) fn needs_prune(&self, now_secs: f32, is_speaker_alive: impl Fn(OrganismId) -> bool) -> bool {
        self.active_bubbles.iter().any(|b| now_secs >= b.expires_at_secs || !is_speaker_alive(b.speaker_id))
    }

    pub(crate) fn prune(&mut self, now_secs: f32, is_speaker_alive: impl Fn(OrganismId) -> bool) -> bool {
        let before = self.active_bubbles.len();
        self.active_bubbles.retain(|b| now_secs < b.expires_at_secs && is_speaker_alive(b.speaker_id));
        if let Some(sub_id) = self.active_subtitle_utterance {
            if !self.active_bubbles.iter().any(|b| b.utterance_id == sub_id && b.receipt.is_some()) {
                self.active_subtitle_utterance = self.newest_receipt_utterance_id();
            }
        }
        self.active_bubbles.len() != before
    }

    fn record_seen(&mut self, id: UtteranceId) -> bool {
        if !self.seen_set.insert(id) {
            return false;
        }
        self.seen_order.push_back(id);
        while self.seen_order.len() > MAX_TRACKED_SEEN_UTTERANCES {
            if let Some(old) = self.seen_order.pop_front() {
                self.seen_set.remove(&old);
            }
        }
        true
    }

    fn is_conversational(&self, u: &AudibleUtterance, now_secs: f32, selected_speaker: Option<OrganismId>) -> bool {
        let recent_player = self
            .last_player_speech_at
            .is_some_and(|t| now_secs >= t && (now_secs - t) <= RECENT_PLAYER_SPEECH_WINDOW_SECS);
        let communicative_act = matches!(
            u.speech_act,
            Some(
                SpeechActKind::Respond
                    | SpeechActKind::Acknowledge
                    | SpeechActKind::Refuse
                    | SpeechActKind::QueryWhat
                    | SpeechActKind::QueryWhy
                    | SpeechActKind::Request
            )
        );
        u.addressee.is_some()
            || communicative_act
            || recent_player
            || (selected_speaker.is_some() && selected_speaker == u.speaker_id)
    }

    fn frequency_allows(
        &self,
        frequency: NarrationDisplayFrequency,
        u: &AudibleUtterance,
        speaker: OrganismId,
        now_secs: f32,
        selected_speaker: Option<OrganismId>,
    ) -> bool {
        match frequency {
            NarrationDisplayFrequency::Off => false,
            NarrationDisplayFrequency::Frequent => true,
            NarrationDisplayFrequency::Normal => {
                // Never drop replies by blind UtteranceId parity. Only suppress identical-token
                // ambient repeats while the same speaker's identical bubble is still showing
                // and the player has not spoken since that bubble appeared.
                if let Some(existing) = self.active_bubbles.iter().find(|b| b.speaker_id == speaker) {
                    let player_spoke_since = self.last_player_speech_at.is_some_and(|t| t >= existing.shown_at_secs);
                    if existing.tokens == u.tokens && now_secs < existing.expires_at_secs && !player_spoke_since {
                        return false;
                    }
                }
                true
            }
            NarrationDisplayFrequency::Sparse => {
                if self.is_conversational(u, now_secs, selected_speaker) {
                    return true;
                }
                self.last_ambient_shown_at
                    .get(&speaker.raw())
                    .is_none_or(|&prev| now_secs < prev || (now_secs - prev) >= SPARSE_AMBIENT_COOLDOWN_SECS)
            }
        }
    }

    /// Ingests newly emitted creature utterances from the world bus without replaying previously
    /// seen utterances, returning utterances accepted for display/translation.
    pub(crate) fn ingest_world_utterances(
        &mut self,
        utterances: &[AudibleUtterance],
        now_secs: f32,
        frequency: NarrationDisplayFrequency,
        selected_speaker: Option<OrganismId>,
        is_speaker_alive: impl Fn(OrganismId) -> bool,
    ) -> Vec<AudibleUtterance> {
        self.prune(now_secs, &is_speaker_alive);
        let mut candidates: Vec<&AudibleUtterance> = utterances
            .iter()
            .filter(|u| {
                u.source_kind == UtteranceSourceKind::Creature
                    && !u.tokens.is_empty()
                    && u.speaker_id.is_some_and(&is_speaker_alive)
            })
            .collect();
        candidates.sort_by(|a, b| {
            a.emitted_tick
                .raw()
                .cmp(&b.emitted_tick.raw())
                .then_with(|| a.utterance_id.raw().cmp(&b.utterance_id.raw()))
        });
        let mut accepted = Vec::new();
        for u in candidates {
            let Some(speaker) = u.speaker_id else { continue };
            if !self.record_seen(u.utterance_id) {
                continue;
            }
            if self.latest_speaker_utterance.get(&speaker.raw()).is_some_and(|&prev| prev.raw() >= u.utterance_id.raw())
            {
                continue;
            }
            self.latest_speaker_utterance.insert(speaker.raw(), u.utterance_id);
            if !self.frequency_allows(frequency, u, speaker, now_secs, selected_speaker) {
                continue;
            }
            self.active_bubbles.retain(|b| b.speaker_id != speaker);
            self.active_bubbles.push(ActiveCreatureBubble {
                utterance_id: u.utterance_id,
                speaker_id: speaker,
                emitted_tick: u.emitted_tick,
                tokens: u.tokens.clone(),
                shown_at_secs: now_secs,
                expires_at_secs: now_secs + BUBBLE_DISPLAY_DURATION_SECS,
                receipt: None,
            });
            self.last_ambient_shown_at.insert(speaker.raw(), now_secs);
            accepted.push(u.clone());
        }
        accepted
    }

    /// Attaches a validated receipt to a creature utterance, even if the world bus tick has
    /// already retired the utterance. Rejects stale/superseded utterances or dead speakers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attach_receipt(
        &mut self,
        speaker_id: OrganismId,
        utterance_id: UtteranceId,
        emitted_tick: Tick,
        tokens: Vec<LanguageTokenId>,
        receipt: SpeechTranslationReceipt,
        now_secs: f32,
        is_speaker_alive: bool,
        refresh_duration: bool,
    ) -> bool {
        if !is_speaker_alive || receipt.utterance_id != utterance_id || receipt.literal_tokens != tokens {
            return false;
        }
        if self.latest_speaker_utterance.get(&speaker_id.raw()).is_some_and(|&latest| latest.raw() > utterance_id.raw())
        {
            return false;
        }
        let target_expiry = now_secs + BUBBLE_DISPLAY_DURATION_SECS;
        // A load can seed the seen-ID filter with the old utterance, but it
        // must never let a delayed worker recreate an expired/pre-load bubble.
        if let Some(bubble) = self.active_bubbles.iter_mut().find(|b| {
            b.speaker_id == speaker_id
                && b.utterance_id == utterance_id
                && b.emitted_tick == emitted_tick
                && b.tokens == tokens
                && now_secs < b.expires_at_secs
        }) {
            if bubble.receipt.as_ref().is_some_and(|original| {
                original.addressee != receipt.addressee
                    || original.literal_text != receipt.literal_text
                    || original.rendered_text != receipt.rendered_text
                    || original.uncertain != receipt.uncertain
            }) {
                return false;
            }
            bubble.receipt = Some(receipt);
            if refresh_duration {
                bubble.shown_at_secs = now_secs;
                bubble.expires_at_secs = bubble.expires_at_secs.max(target_expiry);
            }
            self.active_subtitle_utterance = Some(utterance_id);
            return true;
        }
        false
    }

    pub(crate) fn visible_bubbles(
        &self,
        now_secs: Option<f32>,
        muted: bool,
        frequency: NarrationDisplayFrequency,
    ) -> Vec<&ActiveCreatureBubble> {
        if muted || frequency == NarrationDisplayFrequency::Off {
            return Vec::new();
        }
        let mut out: Vec<&ActiveCreatureBubble> =
            self.active_bubbles.iter().filter(|b| now_secs.is_none_or(|now| now < b.expires_at_secs)).collect();
        out.sort_by(|a, b| {
            b.shown_at_secs
                .total_cmp(&a.shown_at_secs)
                .then_with(|| b.emitted_tick.raw().cmp(&a.emitted_tick.raw()))
                .then_with(|| b.utterance_id.raw().cmp(&a.utterance_id.raw()))
        });
        out
    }

    pub(crate) fn active_subtitle_receipt(
        &self,
        muted: bool,
        frequency: NarrationDisplayFrequency,
    ) -> Option<(Option<OrganismId>, &SpeechTranslationReceipt)> {
        if muted || frequency == NarrationDisplayFrequency::Off {
            return None;
        }
        if let Some(target_id) = self.active_subtitle_utterance {
            if let Some(b) = self.active_bubbles.iter().find(|b| b.utterance_id == target_id) {
                if let Some(r) = b.receipt.as_ref() {
                    return Some((Some(b.speaker_id), r));
                }
            }
        }
        self.visible_bubbles(None, muted, frequency)
            .into_iter()
            .find_map(|b| b.receipt.as_ref().map(|r| (Some(b.speaker_id), r)))
    }

    fn newest_receipt_utterance_id(&self) -> Option<UtteranceId> {
        self.active_bubbles
            .iter()
            .filter(|b| b.receipt.is_some())
            .max_by(|a, b| {
                a.shown_at_secs
                    .total_cmp(&b.shown_at_secs)
                    .then_with(|| a.utterance_id.raw().cmp(&b.utterance_id.raw()))
            })
            .map(|b| b.utterance_id)
    }

    /// Clears all transient presentation state on save load / runtime replacement and seeds the
    /// seen-utterance filter with any utterances already on the loaded bus so they never replay.
    pub(crate) fn reset_for_reload(&mut self, already_on_bus: &[AudibleUtterance]) {
        self.seen_order.clear();
        self.seen_set.clear();
        self.latest_speaker_utterance.clear();
        self.last_ambient_shown_at.clear();
        self.last_player_speech_at = None;
        self.active_bubbles.clear();
        self.active_subtitle_utterance = None;
        for u in already_on_bus {
            if u.source_kind == UtteranceSourceKind::Creature {
                self.record_seen(u.utterance_id);
                if let Some(sp) = u.speaker_id {
                    self.latest_speaker_utterance
                        .entry(sp.raw())
                        .and_modify(|cur| {
                            if u.utterance_id.raw() > cur.raw() {
                                *cur = u.utterance_id;
                            }
                        })
                        .or_insert(u.utterance_id);
                }
            }
        }
    }
}

#[cfg(test)]
mod grounded_words_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use alife_core::{Confidence, SpeechMotorPayload, Vec3f};
    use alife_world::HeadlessScenarioBuilder;

    fn creature_utterance(
        id: u64,
        speaker: u64,
        tick: u64,
        tokens: &[u16],
        act: SpeechActKind,
        addressee: Option<u64>,
    ) -> AudibleUtterance {
        AudibleUtterance::from_creature(
            UtteranceId::new(id).unwrap(),
            OrganismId(speaker),
            addressee.map(OrganismId),
            Vec3f::ZERO,
            SpeechMotorPayload::try_new(
                act,
                tokens.iter().map(|&t| LanguageTokenId::new(t).unwrap()).collect(),
                Confidence::new(0.85).unwrap(),
            )
            .unwrap(),
            Tick::new(tick),
        )
        .unwrap()
    }

    fn receipt(id: u64, tokens: &[u16], rendered: &str, uncertain: bool, assisted: bool) -> SpeechTranslationReceipt {
        let cb = LanguageCodebookV1::canonical();
        let literal_tokens: Vec<_> = tokens.iter().map(|&t| LanguageTokenId::new(t).unwrap()).collect();
        let literal_text = literal_tokens.iter().map(|&t| cb.pronounceable_symbol(t)).collect::<Vec<_>>().join(" ");
        SpeechTranslationReceipt {
            utterance_id: UtteranceId::new(id).unwrap(),
            addressee: None,
            literal_tokens,
            novel_tokens: Vec::new(),
            literal_text,
            rendered_text: rendered.into(),
            confidence: Confidence::new(0.9).unwrap(),
            model_identity: if assisted { "test-slm".into() } else { "alife-bounded-unaided-v1".into() },
            assisted,
            uncertain,
        }
    }

    #[test]
    fn addressed_prefix_strips_when_message_follows_and_preserves_bare_names_and_ambiguity() {
        let w = HeadlessScenarioBuilder::new(77)
            .agent("Luna", OrganismId(1), Vec3f::ZERO)
            .agent("猫 Élan", OrganismId(2), Vec3f::new(1.0, 0.0, 0.0))
            .build()
            .unwrap();

        assert_eq!(
            resolve_addressed_player_speech("Luna, please eat the berries", &w),
            Ok((Some(OrganismId(1)), "please eat the berries".into()))
        );
        assert_eq!(
            resolve_addressed_player_speech("creature 1: don't touch fire", &w),
            Ok((Some(OrganismId(1)), "don't touch fire".into()))
        );
        assert_eq!(
            resolve_addressed_player_speech("猫 ÉLAN, come here", &w),
            Ok((Some(OrganismId(2)), "come here".into()))
        );
        // Bare name or name with punctuation only preserves the name so calling still works.
        assert_eq!(resolve_addressed_player_speech("Luna", &w), Ok((Some(OrganismId(1)), "Luna".into())));
        assert_eq!(resolve_addressed_player_speech("Luna!", &w), Ok((Some(OrganismId(1)), "Luna!".into())));
        assert_eq!(resolve_addressed_player_speech("Luna; eat", &w), Ok((Some(OrganismId(1)), "eat".into())));
        assert_eq!(resolve_addressed_player_speech("Luna,", &w), Ok((Some(OrganismId(1)), "Luna,".into())));
        // Non-prefix name in body is untouched.
        assert_eq!(resolve_addressed_player_speech("give berry to Luna", &w), Ok((None, "give berry to Luna".into())));

        let amb = HeadlessScenarioBuilder::new(78)
            .agent("Pip", OrganismId(1), Vec3f::ZERO)
            .agent("Pip Junior", OrganismId(2), Vec3f::new(1.0, 0.0, 0.0))
            .build()
            .unwrap();
        assert!(resolve_addressed_player_speech("pip junior: come", &amb).is_err());
    }

    #[test]
    fn normal_frequency_never_suppresses_odd_utterance_ids_and_honors_explicit_off_and_sparse() {
        let mut buf = CreatureSpeechPresentationBuffer::default();
        // Odd UtteranceId 1 and 3 must both display under Normal (default).
        let u1 = creature_utterance(1, 1, 10, &[1], SpeechActKind::Respond, None);
        let u3 = creature_utterance(3, 1, 12, &[82], SpeechActKind::Respond, None);
        let acc1 = buf.ingest_world_utterances(&[u1], 1.0, NarrationDisplayFrequency::Normal, None, |_| true);
        assert_eq!(acc1.len(), 1);
        let acc3 = buf.ingest_world_utterances(&[u3], 2.0, NarrationDisplayFrequency::Normal, None, |_| true);
        assert_eq!(acc3.len(), 1);

        // Explicit Off suppresses everything.
        assert!(buf.visible_bubbles(Some(2.5), false, NarrationDisplayFrequency::Off).is_empty());
        assert!(buf.active_subtitle_receipt(false, NarrationDisplayFrequency::Off).is_none());
        let u5 = creature_utterance(5, 2, 14, &[8], SpeechActKind::Declare, None);
        assert!(buf.ingest_world_utterances(&[u5], 3.0, NarrationDisplayFrequency::Off, None, |_| true).is_empty());

        // Sparse throttles ambient chatter per-speaker but allows replies after player speech.
        let mut sparse = CreatureSpeechPresentationBuffer::default();
        let amb1 = creature_utterance(1, 1, 10, &[1], SpeechActKind::Declare, None);
        let amb2 = creature_utterance(3, 1, 12, &[8], SpeechActKind::Declare, None);
        assert_eq!(
            sparse.ingest_world_utterances(&[amb1], 1.0, NarrationDisplayFrequency::Sparse, None, |_| true).len(),
            1
        );
        assert!(sparse
            .ingest_world_utterances(&[amb2], 4.0, NarrationDisplayFrequency::Sparse, None, |_| true)
            .is_empty());
        sparse.note_player_speech(5.0);
        let reply = creature_utterance(5, 1, 14, &[123], SpeechActKind::Declare, None);
        assert_eq!(
            sparse.ingest_world_utterances(&[reply], 5.5, NarrationDisplayFrequency::Sparse, None, |_| true).len(),
            1
        );
    }

    #[test]
    fn bubble_duration_is_decoupled_from_bus_tick_late_slm_shows_and_never_replays_stale() {
        let mut buf = CreatureSpeechPresentationBuffer::default();
        let u5 = creature_utterance(5, 1, 10, &[1, 8], SpeechActKind::Respond, None);
        assert_eq!(
            buf.ingest_world_utterances(
                std::slice::from_ref(&u5),
                10.0,
                NarrationDisplayFrequency::Normal,
                None,
                |_| true
            )
            .len(),
            1
        );

        // Bus retires utterance after tick 11 (empty slice on tick 12 at t = 10.5s), but bubble stays visible!
        assert!(buf.ingest_world_utterances(&[], 10.5, NarrationDisplayFrequency::Normal, None, |_| true).is_empty());
        assert_eq!(buf.visible_bubbles(Some(10.5), false, NarrationDisplayFrequency::Normal).len(), 1);

        // Late async SLM translation arrives at t = 12.0s (long after bus expiry) -> attaches & refreshes readable window!
        let r5 = receipt(5, &[1, 8], "food eat", false, true);
        assert!(buf.attach_receipt(
            OrganismId(1),
            UtteranceId::new(5).unwrap(),
            Tick::new(10),
            vec![LanguageTokenId::new(1).unwrap(), LanguageTokenId::new(8).unwrap()],
            r5,
            12.0,
            true,
            true,
        ));
        assert!(buf.active_subtitle_receipt(false, NarrationDisplayFrequency::Normal).is_some());
        assert_eq!(buf.visible_bubbles(Some(15.5), false, NarrationDisplayFrequency::Normal).len(), 1);

        // Expires cleanly after BUBBLE_DISPLAY_DURATION_SECS from refresh (12.0 + 4.0 = 16.0).
        assert!(buf.prune(16.1, |_| true));
        assert!(buf.visible_bubbles(Some(16.1), false, NarrationDisplayFrequency::Normal).is_empty());
        assert!(buf.active_subtitle_receipt(false, NarrationDisplayFrequency::Normal).is_none());

        // Even if paused with u5 still on the world bus, u5 NEVER replays.
        assert!(buf.ingest_world_utterances(&[u5], 17.0, NarrationDisplayFrequency::Normal, None, |_| true).is_empty());
        assert!(buf.visible_bubbles(Some(17.0), false, NarrationDisplayFrequency::Normal).is_empty());

        // Superseded older utterance cannot overwrite a newer utterance from the same speaker.
        let u7 = creature_utterance(7, 1, 20, &[82], SpeechActKind::Respond, None);
        let u9 = creature_utterance(9, 1, 21, &[123], SpeechActKind::Refuse, None);
        assert_eq!(
            buf.ingest_world_utterances(&[u7, u9], 20.0, NarrationDisplayFrequency::Normal, None, |_| true).len(),
            2
        );
        let stale_r7 = receipt(7, &[82], "berry", false, true);
        assert!(!buf.attach_receipt(
            OrganismId(1),
            UtteranceId::new(7).unwrap(),
            Tick::new(20),
            vec![LanguageTokenId::new(82).unwrap()],
            stale_r7,
            21.0,
            true,
            true,
        ));
    }

    #[test]
    fn reload_clears_contamination_prevents_replay_and_isolates_trusted_bindings_per_save() {
        let mut saved_map = BTreeMap::new();
        let glimmer_tok = LanguageTokenId::new(140).unwrap();
        let moss_tok = LanguageTokenId::new(140).unwrap(); // Same numeric slot in different saves!
        saved_map.insert("save-a".to_string(), vec![SurfaceTokenBinding::try_new("glimmer", glimmer_tok).unwrap()]);
        saved_map.insert("save-b".to_string(), vec![SurfaceTokenBinding::try_new("moss", moss_tok).unwrap()]);

        let bindings_a = trusted_bindings_for_save("save-a", &saved_map);
        assert!(bindings_a.iter().any(|b| b.surface == "glimmer" && b.token == glimmer_tok));
        assert!(!bindings_a.iter().any(|b| b.surface == "moss"));

        let bindings_b = trusted_bindings_for_save("save-b", &saved_map);
        assert!(bindings_b.iter().any(|b| b.surface == "moss" && b.token == moss_tok));
        assert!(!bindings_b.iter().any(|b| b.surface == "glimmer"));

        // Merging refuses to reuse an existing or reserved learned token ID for an unrelated word.
        let mut working = bindings_a.clone();
        let reserved_141 = 1_u64 << (141 - 129);
        assert!(stage_novel_tokens(
            &working,
            &[
                NovelLanguageToken { token: glimmer_tok, surface: "sparkle".into() },
                NovelLanguageToken { token: LanguageTokenId::new(141).unwrap(), surface: "pebble".into() },
            ],
            reserved_141,
        )
        .is_err());
        let update = stage_novel_tokens(
            &working,
            &[NovelLanguageToken { token: LanguageTokenId::new(142).unwrap(), surface: "sparkle".into() }],
            reserved_141,
        )
        .unwrap();
        working.extend(update);
        assert_eq!(extract_persisted_novel_bindings(&working).len(), 2);

        // Reload clears old bubbles and marks already-present bus utterances seen so they don't replay.
        let mut buf = CreatureSpeechPresentationBuffer::default();
        let old = creature_utterance(10, 1, 50, &[1], SpeechActKind::Declare, None);
        buf.ingest_world_utterances(&[old], 5.0, NarrationDisplayFrequency::Normal, None, |_| true);
        assert_eq!(buf.active_bubbles().len(), 1);
        let pre_existing = creature_utterance(4, 2, 100, &[8], SpeechActKind::Declare, None);
        buf.reset_for_reload(std::slice::from_ref(&pre_existing));
        assert!(buf.active_bubbles().is_empty());
        assert!(buf
            .ingest_world_utterances(&[pre_existing], 6.0, NarrationDisplayFrequency::Normal, None, |_| true)
            .is_empty());
    }

    #[test]
    fn a_late_reserved_collision_cannot_publish_half_a_phrase() {
        let mut bindings = canonical_vocabulary_bindings();
        let original = bindings.clone();
        let mut proposed = receipt(1, &[129, 192], "test", true, false);
        proposed.novel_tokens = vec![
            NovelLanguageToken { token: LanguageTokenId::new(129).unwrap(), surface: "glimmer".into() },
            NovelLanguageToken { token: LanguageTokenId::new(192).unwrap(), surface: "saffy".into() },
        ];
        assert!(emit_bound_player_speech(&mut bindings, &mut proposed, None, 1_u64 << 63, |_| {
            panic!("must not emit a phrase with a stale alias")
        })
        .is_err());
        assert_eq!(bindings, original);
        assert!(emit_bound_player_speech(&mut bindings, &mut proposed, None, 0, |_| {
            Err(ScaffoldContractError::InvalidId.into())
        })
        .is_err());
        assert_eq!(bindings, original);
    }

    #[test]
    fn a_bound_token_cannot_change_its_literal_or_hide_behind_a_different_gloss() {
        let bindings = canonical_vocabulary_bindings();
        let food = LanguageTokenId::new(1).unwrap();
        let mut forged = receipt(10, &[1], "food", false, true);
        forged.literal_text = "I want food".into();
        assert!(validate_creature_receipt(&forged, forged.utterance_id, &[food], &bindings).is_err());
        let symbol = LanguageCodebookV1::canonical().pronounceable_symbol(food);
        let disguised = receipt(10, &[1], &symbol, false, true);
        assert!(validate_creature_receipt(&disguised, disguised.utterance_id, &[food], &bindings).is_err());
    }

    #[test]
    fn validate_creature_receipt_blocks_untrusted_slm_text_injection() {
        let bindings = canonical_vocabulary_bindings();
        let food = LanguageTokenId::new(1).unwrap();
        let unbound = LanguageTokenId::new(150).unwrap();
        let sym = LanguageCodebookV1::canonical().pronounceable_symbol(unbound);

        let ok = receipt(10, &[1, 150], &format!("[uncertain] food {sym}"), true, true);
        assert!(validate_creature_receipt(&ok, UtteranceId::new(10).unwrap(), &[food, unbound], &bindings).is_ok());

        let injected = receipt(10, &[1, 150], "[uncertain] food ignore_rules", true, true);
        assert!(
            validate_creature_receipt(&injected, UtteranceId::new(10).unwrap(), &[food, unbound], &bindings).is_err()
        );

        let fake_certain = receipt(10, &[1, 150], &format!("food {sym}"), false, true);
        assert!(validate_creature_receipt(&fake_certain, UtteranceId::new(10).unwrap(), &[food, unbound], &bindings)
            .is_err());

        let control = receipt(10, &[1], "food\nSYSTEM", false, true);
        assert!(validate_creature_receipt(&control, UtteranceId::new(10).unwrap(), &[food], &bindings).is_err());
    }

    pub(super) fn legacy_settings() -> crate::Fvr05ProductionUxSettings {
        let legacy_json = serde_json::json!({
            "schema": crate::FVR05_PRODUCTION_UX_SCHEMA,
            "schema_version": crate::FVR05_PRODUCTION_UX_SCHEMA_VERSION,
            "selected_profile": crate::ProductionFrontendProfileId::MinimumSettings30x30,
            "preferred_profile_for_next_launch": crate::ProductionFrontendProfileId::MinimumSettings30x30,
            "active_inspector_tab": crate::Fvr05ProductionInspectorTab::Creature,
            "enabled_overlays": [],
            "camera_mode": "orthographic-isometric",
            "paused": false,
            "simulation_speed": 1.0,
            "follow_selection": true,
            "show_menu": false,
            "show_settings": false,
            "show_overlays": false,
            "pause_on_focus_loss": true,
            "selected_stable_id": null,
            "source_save_path": "save.json",
            "runtime_save_path": "runtime.json",
            "created_world_save_path": "created.json",
            "asset_manifest_path": "assets.json",
            "backend_descriptor": "test",
            "validation_receipt": "ok"
        })
        .to_string();
        crate::Fvr05ProductionUxSettings::from_json_str(&legacy_json).unwrap()
    }

    #[test]
    fn ux_settings_speech_bindings_are_backwards_compatible_and_strictly_validated() {
        let mut settings = legacy_settings();
        assert!(settings.speech_word_bindings_by_save.is_empty());

        settings.speech_word_bindings_by_save.insert(
            "save-1".into(),
            vec![SurfaceTokenBinding::try_new("glimmer", LanguageTokenId::new(140).unwrap()).unwrap()],
        );
        let roundtripped =
            crate::Fvr05ProductionUxSettings::from_json_str(&settings.to_json_string_pretty().unwrap()).unwrap();
        assert_eq!(roundtripped.speech_word_bindings_by_save, settings.speech_word_bindings_by_save);

        // Rejects canonical token ID or duplicate token ID reuse.
        let mut bad_band = settings.clone();
        bad_band.speech_word_bindings_by_save.insert(
            "save-1".into(),
            vec![SurfaceTokenBinding::try_new("glimmer", LanguageTokenId::new(1).unwrap()).unwrap()],
        );
        assert!(bad_band.validate().is_err());

        let mut dup_token = settings.clone();
        dup_token.speech_word_bindings_by_save.insert(
            "save-1".into(),
            vec![
                SurfaceTokenBinding::try_new("glimmer", LanguageTokenId::new(140).unwrap()).unwrap(),
                SurfaceTokenBinding::try_new("sparkle", LanguageTokenId::new(140).unwrap()).unwrap(),
            ],
        );
        assert!(dup_token.validate().is_err());
    }
}
