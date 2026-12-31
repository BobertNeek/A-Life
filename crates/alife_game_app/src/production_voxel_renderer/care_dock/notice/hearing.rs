//! A ring is an emission. Only sealed pre-action hearing can identify a listener.
use super::*;
use alife_core::{HeardToken, UtteranceSourceKind};

type Emission = (u64, Vec3f);
type Listener = (WorldEntityId, OrganismId);

#[derive(Default)]
pub(super) struct Hearing {
    seen: Option<Emission>,
    checked: Option<u64>,
    caption: Option<Speech>,
}

enum Speech {
    Waiting { through: u64 },
    Spoken,
    Heard(Audience),
}

impl Hearing {
    pub(super) fn button_label(&self) -> &'static str {
        match &self.caption {
            Some(Speech::Heard(group)) if group.next > 0 => "Next listener",
            _ => "Find listener",
        }
    }

    // Remember the emission even when another caption takes its place.
    pub(super) fn dismiss(&mut self) {
        self.caption = None;
    }
}

impl State {
    pub(in crate::production_voxel_renderer) fn confirmed_listener(
        &self,
        frame: &LiveBrainPresentationFrame,
        spoken: Option<Emission>,
    ) -> Option<Control> {
        let hearing = &self.notice.hearing;
        let Speech::Heard(group) = hearing.caption.as_ref()? else { return None };
        let who = group.current()?;
        if self.notice.seconds <= 0.
            || self.picker_open()
            || self.garden_armed
            || spoken != hearing.seen
            || frame.authoritative_world_tick.raw() < hearing.checked?
        {
            return None;
        }
        living(frame, who)?;
        Some(Control::FindListener(who.0, who.1, spoken?.0))
    }

    // Only called after the camera handler selects the exact assembly root.
    pub(in crate::production_voxel_renderer) fn visited_listener(&mut self, frame: &LiveBrainPresentationFrame) {
        let feedback = &mut self.notice;
        let Some(Speech::Heard(group)) = &mut feedback.hearing.caption else { return };
        let Some(name) = group.current().and_then(|who| living(frame, who)) else { return };
        // Skip missing bodies only while preparing a fresh button. Never redirect a press.
        group.next += 1;
        while let Some(who) = group.current() {
            if let Some(next) = living(frame, who) {
                feedback.text = format!("Found {name}. Next is {next}.").into();
                feedback.seconds = 4.5;
                return;
            }
            group.next += 1;
        }
        feedback.hearing.caption = Some(Speech::Spoken);
        feedback.text = format!("Found {name}.").into();
        feedback.seconds = 3.;
    }

    pub(in crate::production_voxel_renderer) fn active_listener(&self, world: &World) -> Option<Control> {
        let control = self.confirmed_listener(
            &world.get_resource::<LiveBrainPresentationFrameResource>()?.current,
            world.get_resource::<ProductionConversationLineageUiState>()?.last_player_emission,
        )?;
        let ux = world.get_resource::<Fvr05ProductionUxStateResource>()?;
        if ux.show_help
            || ux.pending_food_move.is_some()
            || !ordinary_world_input(world)
            || world
                .get_resource::<god_hand::HandInteraction>()
                .is_some_and(|h| h.held.is_some() || h.leading.is_some())
            || world.get_resource::<settings_runtime::PlayerSettingsState>().is_some_and(|s| {
                let l = s.live_preview();
                !l.interface.show_care_dock || !l.gameplay.contextual_hints
            })
        {
            return None;
        }
        Some(control)
    }
}

fn matches_player(token: &HeardToken, (id, source): Emission, listener: OrganismId) -> bool {
    token.utterance_id.raw() == id
        && token.source_kind == UtteranceSourceKind::Player
        && token.source_position == source
        && token.speaker_id.is_none()
        && token.source_entity.is_none()
        && token.teacher_channel.is_none()
        && token.addressee.is_none_or(|to| to == listener)
        && token.confidence.raw() > 0.
}

fn living(frame: &LiveBrainPresentationFrame, (id, organism): Listener) -> Option<&str> {
    let row = frame.organism(id)?;
    status_hud::valid_row(id, organism, row).then_some(row.object.label.as_str())
}

#[derive(Debug, PartialEq, Eq)]
struct Audience {
    listeners: Vec<Listener>,
    next: usize,
}

impl Audience {
    fn confirmed(receipts: impl Iterator<Item = Listener>, selected: Option<WorldEntityId>) -> Option<Self> {
        // A sealed patch can be in both views of the same tick. Count bodies
        // once, and never add the selected body without its own receipt.
        let mut heard: Vec<_> = receipts.collect();
        heard.sort_unstable_by_key(|(id, _)| (Some(*id) != selected, id.raw()));
        heard.dedup();
        (!heard.is_empty()).then_some(Self { listeners: heard, next: 0 })
    }

    fn current(&self) -> Option<Listener> {
        self.listeners.get(self.next).copied()
    }

    fn caption(&self, name: &str) -> String {
        match self.listeners.len() - 1 {
            0 => format!("{name} heard you."),
            1 => format!("{name} and one other heard you."),
            n => format!("{name} and {n} others heard you."),
        }
    }
}

fn listeners(
    runtime: &crate::GpuLiveBrainRuntime,
    frame: &LiveBrainPresentationFrame,
    emission: Emission,
    from: u64,
    through: u64,
    selected: Option<WorldEntityId>,
) -> Option<Audience> {
    // The worker can publish several ticks at once. Inspect only a recent tail
    // even in diagnostic runs that retain the entire history.
    let recent = runtime.sealed_patches().iter().rev().take(512).take_while(|p| p.header().world_tick.raw() >= from);
    let receipts = runtime.last_sealed_patches().iter().take(128).chain(recent).filter_map(|patch| {
        let before = patch.header().world_tick.raw();
        let after = patch.outcome().outcome_tick;
        if !(from..=through).contains(&before) || after.raw() <= before || after > frame.authoritative_world_tick {
            return None;
        }
        let organism = patch.header().organism_id;
        let tokens = &patch.pre_action().sensory().language_context.heard_tokens;
        if !tokens.iter().flatten().any(|token| matches_player(token, emission, organism)) {
            return None;
        }
        let body = runtime.world().organism_registry().get(organism).filter(|body| body.lifecycle().is_alive())?;
        let who = (body.world_entity_id(), organism);
        living(frame, who).map(|_| who)
    });
    Audience::confirmed(receipts, selected)
}

// A position can justify a tip about where to speak, never a claim that anyone heard.
fn beyond_ring(frame: &LiveBrainPresentationFrame, source: Vec3f) -> bool {
    let source = Vec3::from_array(source.to_array());
    let mut saw_body = false;
    for row in frame.organisms() {
        if !status_hud::valid_row(row.world_entity_id, row.organism_id, row) {
            continue;
        }
        let Some(body) = frame.object(row.world_entity_id) else { return false };
        if body.consumed || body.organism_id != Some(row.organism_id) || body.position != row.object.position {
            return false;
        }
        let distance = source.distance(Vec3::from_array(body.position.to_array()));
        if !distance.is_finite() || distance < alife_world::DEFAULT_SPEECH_HEARING_RADIUS {
            return false;
        }
        saw_body = true;
    }
    saw_body
}

impl Feedback {
    fn speech(
        &mut self,
        frame: &LiveBrainPresentationFrame,
        spoken: Option<Emission>,
        sample: Option<impl FnOnce(Emission, u64, u64) -> Option<Audience>>,
    ) {
        let tick = frame.authoritative_world_tick.raw();
        let previous = self.hearing.checked.replace(tick).unwrap_or(tick);
        let Some(emission) = spoken.filter(|_| tick >= previous) else {
            if self.hearing.caption.take().is_some() {
                self.seconds = 0.;
            }
            self.hearing.seen = spoken;
            return;
        };
        if self.hearing.seen != spoken {
            let (hint, paused) = if beyond_ring(frame, emission.1) {
                ("Words spoken. Try a spot closer to a creature.", "Words spoken. Try a closer spot, then resume.")
            } else {
                ("Words spoken. The ring shows how far sound travels.", "Words spoken. Resume to see who hears you.")
            };
            self.show(hint);
            self.when_paused = Some(paused.into());
            self.hearing.seen = spoken;
            self.hearing.caption =
                Some(Speech::Waiting { through: tick.saturating_add(alife_world::DEFAULT_UTTERANCE_LIFETIME_TICKS) });
        }
        match &self.hearing.caption {
            Some(Speech::Spoken | Speech::Heard(_)) if self.seconds <= 0. => self.hearing.dismiss(),
            Some(Speech::Heard(group)) if group.current().and_then(|who| living(frame, who)).is_none() => {
                self.hearing.dismiss();
                self.seconds = 0.;
            }
            Some(Speech::Waiting { through }) if tick > previous => {
                let through = *through;
                // Allow a short catch-up batch, never search back through a long absence.
                let from = previous.max(tick.saturating_sub(12));
                if from <= through {
                    // Leave this interval open while the worker owns the runtime.
                    let Some(sample) = sample else {
                        self.hearing.checked = Some(previous);
                        return;
                    };
                    let heard = sample(emission, from, through.min(tick - 1));
                    if let Some((group, name)) =
                        heard.and_then(|group| living(frame, group.current()?).map(|name| (group, name)))
                    {
                        self.show(group.caption(name));
                        self.hearing.caption = Some(Speech::Heard(group));
                        return;
                    }
                }
                if tick > through {
                    // Missed samples cannot establish that nobody heard.
                    self.hearing.caption = Some(Speech::Spoken);
                    self.when_paused = None;
                }
            }
            _ => {}
        }
    }
}

pub(super) fn sync(world: &mut World) {
    let spoken = world.get_resource::<ProductionConversationLineageUiState>().and_then(|s| s.last_player_emission);
    let hearing = &world.resource::<State>().notice.hearing;
    if hearing.seen == spoken && hearing.caption.is_none() {
        let tick = world
            .get_resource::<LiveBrainPresentationFrameResource>()
            .map(|f| f.current.authoritative_world_tick.raw());
        if hearing.checked != tick {
            world.resource_mut::<State>().notice.hearing.checked = tick;
        }
        return;
    }
    world.resource_scope(|world, mut dock: Mut<State>| {
        let Some(frame) = world.get_resource::<LiveBrainPresentationFrameResource>() else {
            if dock.notice.hearing.caption.take().is_some() {
                dock.notice.seconds = 0.;
            }
            dock.notice.hearing = Hearing { seen: spoken, ..Default::default() };
            return;
        };
        let frame = &frame.current;
        let selected = world
            .get_resource::<Fvr03ProductionVoxelSelectionResource>()
            .and_then(|s| s.selected)
            .filter(|s| s.kind == StableVoxelRefKind::Creature)
            .and_then(|s| s.stable_id);
        let sample = world
            .get_non_send::<ProductionGpuBrainRuntimeResource>()
            .filter(|owner| owner.runtime.world().tick() == frame.authoritative_world_tick)
            .map(|owner| {
                move |emission, from, through| listeners(&owner.runtime, frame, emission, from, through, selected)
            });
        dock.notice.speech(frame, spoken, sample);
    });
}

