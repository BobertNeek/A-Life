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

#[derive(Clone, Copy)]
enum Speech {
    Waiting { through: u64 },
    Spoken,
    Heard(Listener),
}

impl Hearing {
    // Remember the emission even when another caption takes its place.
    pub(super) fn dismiss(&mut self) {
        self.caption = None;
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

fn listener(
    runtime: &crate::GpuLiveBrainRuntime,
    frame: &LiveBrainPresentationFrame,
    emission: Emission,
    from: u64,
    through: u64,
) -> Option<Listener> {
    // The worker can publish several ticks at once. Inspect only a recent tail
    // even in diagnostic runs that retain the entire history.
    let recent = runtime.sealed_patches().iter().rev().take(512).take_while(|p| p.header().world_tick.raw() >= from);
    runtime.last_sealed_patches().iter().take(128).chain(recent).find_map(|patch| {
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
    })
}

impl Feedback {
    fn speech(
        &mut self,
        frame: &LiveBrainPresentationFrame,
        spoken: Option<Emission>,
        sample: Option<impl FnOnce(Emission, u64, u64) -> Option<Listener>>,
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
            self.show("Words spoken. The ring shows how far sound travels.");
            self.when_paused = Some("Words spoken. Resume to listen for a reply.");
            self.hearing.seen = spoken;
            self.hearing.caption =
                Some(Speech::Waiting { through: tick.saturating_add(alife_world::DEFAULT_UTTERANCE_LIFETIME_TICKS) });
        }
        match self.hearing.caption {
            Some(Speech::Spoken | Speech::Heard(_)) if self.seconds <= 0. => self.hearing.dismiss(),
            Some(Speech::Heard(who)) if tick > previous && living(frame, who).is_none() => {
                self.hearing.dismiss();
                self.seconds = 0.;
            }
            Some(Speech::Waiting { through }) if tick > previous => {
                // Allow a short catch-up batch, never search back through a long absence.
                let from = previous.max(tick.saturating_sub(12));
                if from <= through {
                    // Leave this interval open while the worker owns the runtime.
                    let Some(sample) = sample else {
                        self.hearing.checked = Some(previous);
                        return;
                    };
                    let heard = sample(emission, from, through.min(tick - 1));
                    if let Some((who, name)) = heard.and_then(|who| living(frame, who).map(|name| (who, name))) {
                        self.show(format!("{name} heard you."));
                        self.hearing.caption = Some(Speech::Heard(who));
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
        let sample = world
            .get_non_send::<ProductionGpuBrainRuntimeResource>()
            .filter(|owner| owner.runtime.world().tick() == frame.authoritative_world_tick)
            .map(|owner| move |emission, from, through| listener(&owner.runtime, frame, emission, from, through));
        dock.notice.speech(frame, spoken, sample);
    });
}

#[cfg(test)]
mod tests {
    use super::super::super::tests::authoritative_world;
    use super::*;

    #[test]
    fn only_positive_player_hearing_at_the_emitted_source_matches() {
        let mut scene = authoritative_world();
        let id = OrganismId(1);
        let event = scene
            .emit_player_tokens(Some(id), Vec3f::ZERO, vec![alife_core::LanguageTokenId::new(8).unwrap()])
            .unwrap();
        let emission = (event.utterance_id.raw(), event.source_position);
        let token =
            scene.sensory_report(id, scene.tick()).unwrap().core_snapshot.language_context.heard_tokens[0].unwrap();
        assert!(matches_player(&token, emission, id));
        assert!(!matches_player(&token, emission, OrganismId(2)));
        assert!(!matches_player(&token, (emission.0 + 1, emission.1), id));
        assert!(!matches_player(&token, (emission.0, Vec3f::new(1., 0., 0.)), id));
        for source_kind in [UtteranceSourceKind::Creature, UtteranceSourceKind::Teacher] {
            assert!(!matches_player(&HeardToken { source_kind, ..token }, emission, id));
        }
        assert!(!matches_player(
            &HeardToken { confidence: alife_core::Confidence::new(0.).unwrap(), ..token },
            emission,
            id
        ));
    }

    fn no_scan(_: Emission, _: u64, _: u64) -> Option<Listener> {
        panic!("unexpected hearing scan")
    }

    #[test]
    fn pause_and_worker_gaps_preserve_one_chance_to_confirm_without_replaying() {
        let scene = authoritative_world();
        let who = (scene.entity_id("agent").unwrap(), OrganismId(1));
        let mut frame = LiveBrainPresentationFrame::from_authoritative_world(vec![], &scene).unwrap();
        assert!(living(&frame, (who.0, OrganismId(2))).is_none());
        let mut feedback = Feedback::default();
        let spoken = Some((7, Vec3f::ZERO));
        feedback.speech(&frame, spoken, Some(no_scan));
        assert!(feedback.when_paused.unwrap().contains("Resume"));
        feedback.seconds = 0.;
        feedback.speech(&frame, spoken, Some(no_scan));
        frame.authoritative_world_tick = Tick::new(6);
        feedback.speech(&frame, spoken, None::<fn(Emission, u64, u64) -> Option<Listener>>);
        feedback.speech(
            &frame,
            spoken,
            Some(|event, from, through| {
                assert_eq!(Some(event), spoken);
                assert_eq!((from, through), (0, 1));
                Some(who)
            }),
        );
        assert_eq!(&*feedback.text, "agent heard you.");
        assert!(feedback.seconds > 0. && feedback.when_paused.is_none());
        frame.authoritative_world_tick = Tick::new(7);
        feedback.speech(&frame, spoken, Some(no_scan));
        feedback.speech(&frame, None, Some(no_scan));
        assert_eq!(feedback.seconds, 0.);
    }

    #[test]
    fn paused_caption_obeys_hud_visibility_and_reset() {
        let size = Vec2::new(1280., 720.);
        let mut app = super::super::super::tests::layout_app(size);
        let w = app.world_mut();
        w.insert_resource(
            LiveBrainPresentationFrameResource::from_authoritative_world(&authoritative_world()).unwrap(),
        );
        w.init_resource::<ProductionConversationLineageUiState>();
        w.resource_mut::<ProductionConversationLineageUiState>().last_player_emission = Some((7, Vec3f::ZERO));
        w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = true;
        let caption = |w: &mut World, hidden| {
            super::super::sync(w, size, hidden);
            w.query_filtered::<&Text, With<Caption>>().single(w).unwrap().0.clone()
        };
        assert!(caption(w, false).contains("Resume"));
        assert!(caption(w, true).is_empty());
        w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = false;
        assert!(caption(w, false).starts_with("Words spoken."));
        w.resource_mut::<ProductionConversationLineageUiState>().last_player_emission = None;
        assert!(caption(w, false).is_empty());
    }

    #[test]
    fn missed_samples_stay_neutral_and_newer_actions_win() {
        let scene = authoritative_world();
        let mut frame = LiveBrainPresentationFrame::from_authoritative_world(vec![], &scene).unwrap();
        let mut feedback = Feedback::default();
        let first = Some((7, Vec3f::ZERO));
        feedback.speech(&frame, first, Some(no_scan));
        frame.authoritative_world_tick = Tick::new(5);
        feedback.speech(&frame, first, Some(|_, _, _| None));
        assert!(feedback.text.starts_with("Words spoken."));
        frame.authoritative_world_tick = Tick::new(6);
        feedback.speech(&frame, first, Some(no_scan));
        let second = Some((8, Vec3f::ZERO));
        feedback.speech(&frame, second, Some(no_scan));
        feedback.show("Newer result");
        frame.authoritative_world_tick = Tick::new(7);
        feedback.speech(&frame, second, Some(no_scan));
        frame.authoritative_world_tick = Tick::ZERO;
        feedback.speech(&frame, second, Some(no_scan));
        assert_eq!(&*feedback.text, "Newer result");
        assert!(feedback.seconds > 0.);
    }
}
