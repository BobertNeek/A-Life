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

impl State {
    pub(in crate::production_voxel_renderer) fn confirmed_listener(
        &self,
        frame: &LiveBrainPresentationFrame,
        spoken: Option<Emission>,
    ) -> Option<Control> {
        let hearing = &self.notice.hearing;
        let Speech::Heard(who) = hearing.caption? else { return None };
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
            self.when_paused = Some("Words spoken. Resume to listen for a reply.".into());
            self.hearing.seen = spoken;
            self.hearing.caption =
                Some(Speech::Waiting { through: tick.saturating_add(alife_world::DEFAULT_UTTERANCE_LIFETIME_TICKS) });
        }
        match self.hearing.caption {
            Some(Speech::Spoken | Speech::Heard(_)) if self.seconds <= 0. => self.hearing.dismiss(),
            Some(Speech::Heard(who)) if living(frame, who).is_none() => {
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
        assert!(feedback.when_paused.as_deref().unwrap().contains("Resume"));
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

    fn listener_app() -> (App, Listener) {
        let mut app = super::super::super::tests::layout_app(Vec2::new(640., 360.));
        let scene = authoritative_world();
        let who = (scene.entity_id("agent").unwrap(), OrganismId(1));
        let w = app.world_mut();
        w.init_resource::<status_hud::HudInput>();
        w.init_resource::<Messages<ActionRequest>>();
        w.init_resource::<ButtonInput<MouseButton>>();
        w.init_resource::<ButtonInput<KeyCode>>();
        w.init_resource::<ProductionConversationLineageUiState>();
        w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&scene).unwrap());
        w.insert_resource(Fvr04ProductionCreatureFollowResource { enabled: false, target_stable_id: None });
        (app, who)
    }

    fn confirm(w: &mut World, who: Listener, utterance: u64) -> Entity {
        let size = Vec2::new(640., 360.);
        let spoken = Some((utterance, Vec3f::ZERO));
        w.resource_mut::<ProductionConversationLineageUiState>().last_player_emission = spoken;
        super::super::sync(w, size, false);
        assert!(w.query::<&FindButton>().iter(w).next().is_none());
        // Stub only the sealed-patch lookup. Let the normal caption transition create the target.
        w.resource_scope(|w, mut dock: Mut<State>| {
            let mut frame = w.resource_mut::<LiveBrainPresentationFrameResource>();
            frame.current.authoritative_world_tick = Tick::new(utterance);
            dock.notice.speech(&frame.current, spoken, Some(|_, _, _| Some(who)));
        });
        super::super::sync(w, size, false);
        let button = w.query_filtered::<Entity, With<FindButton>>().single(w).unwrap();
        assert_eq!(w.get::<AccessibilityNode>(button).unwrap().label(), Some("Find listener"));
        w.entity_mut(button).insert(InheritedVisibility::VISIBLE);
        button
    }

    #[test]
    fn listener_press_visits_only_the_confirmed_body_and_keeps_the_press() {
        use bevy::ecs::system::RunSystemOnce;
        let (mut app, (id, organism)) = listener_app();
        let w = app.world_mut();
        let other = WorldEntityId(99);
        let tile = VoxelTileCoord::new(1, 2);
        let original = StableVoxelObjectRef {
            kind: StableVoxelRefKind::Creature,
            stable_id: Some(other),
            tile: Some(tile),
            chunk: VoxelChunkCoord::for_tile(16, tile),
        };
        w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = Some(original);
        w.spawn((
            ProductionCreatureAssemblyRoot { stable_id: other, organism_id: OrganismId(2), display_only: true },
            Fvr03ProductionVoxelCreatureMarker { stable_id: other, tile },
        ));
        let root = w
            .spawn((
                ProductionCreatureAssemblyRoot { stable_id: id, organism_id: OrganismId(2), display_only: true },
                Fvr03ProductionVoxelCreatureMarker { stable_id: id, tile },
            ))
            .id();
        let button = confirm(w, (id, organism), 1);
        let selected = |w: &World| w.resource::<Fvr03ProductionVoxelSelectionResource>().selected;
        w.run_system_once(handle_fvr04_camera_follow_input).unwrap();
        assert_eq!(selected(w), Some(original));
        w.entity_mut(button).insert(UiPointer::Pressed);
        w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
        status_hud::collect_input(w);
        collect_input(w);
        assert!(w.run_system_once(status_hud::navigation_input_allowed).unwrap());
        assert!(!w.run_system_once(world_input_allowed).unwrap());
        w.run_system_once(handle_fvr04_camera_follow_input).unwrap();
        assert_eq!(selected(w), Some(original));
        assert!(!w.resource::<Fvr04ProductionCreatureFollowResource>().enabled);
        w.get_mut::<ProductionCreatureAssemblyRoot>(root).unwrap().organism_id = organism;
        w.resource_mut::<ProductionConversationLineageUiState>().last_player_emission = None;
        w.run_system_once(handle_fvr04_camera_follow_input).unwrap();
        assert_eq!(selected(w), Some(original));
        w.resource_mut::<ProductionConversationLineageUiState>().last_player_emission = Some((1, Vec3f::ZERO));
        w.run_system_once(handle_fvr04_camera_follow_input).unwrap();
        assert_eq!(selected(w).unwrap().stable_id, Some(id));
        let follow = w.resource::<Fvr04ProductionCreatureFollowResource>();
        assert!(follow.enabled && follow.target_stable_id == Some(id));
        w.resource_mut::<State>().garden_note("Newer result");
        super::super::sync(w, Vec2::new(640., 360.), false);
        assert!(w.get::<FindButton>(button).is_none());
        w.resource_mut::<ButtonInput<MouseButton>>().clear();
        status_hud::collect_input(w);
        collect_input(w);
        assert!(!w.run_system_once(world_input_allowed).unwrap());
        w.resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Left);
        status_hud::collect_input(w);
        collect_input(w);
        assert!(w.run_system_once(world_input_allowed).unwrap());
    }

    #[test]
    fn listener_accesskit_click_requires_the_current_visible_notice_and_free_hand() {
        let (mut app, who) = listener_app();
        let w = app.world_mut();
        let click = |w: &mut World, button: Entity| {
            w.write_message(ActionRequest(accesskit::ActionRequest {
                action: AccessibleAction::Click,
                target_tree: accesskit::TreeId::ROOT,
                target_node: accesskit::NodeId(button.to_bits()),
                data: None,
            }));
            status_hud::collect_input(w);
            w.resource::<status_hud::HudInput>().action
        };
        let old = confirm(w, who, 1);
        assert_eq!(click(w, old), Some(Control::FindListener(who.0, who.1, 1)));
        w.resource_mut::<ProductionConversationLineageUiState>().last_player_emission = Some((2, Vec3f::ZERO));
        assert_eq!(click(w, old), None);
        let current = confirm(w, who, 2);
        assert_ne!(old, current);
        assert_eq!(click(w, old), None);
        w.init_resource::<god_hand::HandInteraction>();
        w.resource_mut::<god_hand::HandInteraction>().pin(WorldEntityId(41));
        assert_eq!(click(w, current), None);
        w.resource_mut::<god_hand::HandInteraction>().stored();
        w.resource_mut::<Fvr05ProductionUxStateResource>().show_help = true;
        assert_eq!(click(w, current), None);
        w.resource_mut::<Fvr05ProductionUxStateResource>().show_help = false;
        assert_eq!(click(w, current), Some(Control::FindListener(who.0, who.1, 2)));
        w.resource_mut::<State>().notice.seconds = 0.;
        assert_eq!(click(w, current), None);
        let last = confirm(w, who, 3);
        super::super::sync(w, Vec2::new(640., 360.), true);
        assert!(w.get::<FindButton>(last).is_none());
        assert_eq!(click(w, last), None);
        let gone = confirm(w, who, 4);
        w.resource_mut::<LiveBrainPresentationFrameResource>().current =
            LiveBrainPresentationFrame::try_new(vec![], Tick::new(4), vec![]).unwrap();
        assert_eq!(click(w, gone), None);
        super::super::sync(w, Vec2::new(640., 360.), false);
        assert!(w.get::<FindButton>(gone).is_none());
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
