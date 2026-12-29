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

    #[test]
    fn multiple_hearers_name_the_selected_listener_once_regardless_of_patch_order() {
        let a = (WorldEntityId(4), OrganismId(1));
        let b = (WorldEntityId(7), OrganismId(2));
        let c = (WorldEntityId(9), OrganismId(3));
        let preferred = Some(b.0);
        for receipts in [[a, c, b, c, a], [b, c, a, b, b]] {
            let group = Audience::confirmed(receipts.into_iter(), preferred).unwrap();
            assert_eq!(group.listeners, [b, a, c]);
            assert_eq!(group.caption("Oak"), "Oak and 2 others heard you.");
        }
        // The selected creature didn't hear this time. A different verified
        // listener remains available to visit, with no invented credit.
        let other = Audience::confirmed([c, a, c].into_iter(), preferred).unwrap();
        assert_eq!(other.current(), Some(a));
        assert_eq!(other.caption("Pip"), "Pip and one other heard you.");
        assert_eq!(Audience::confirmed([a, a].into_iter(), None).unwrap().caption("Pip"), "Pip heard you.");
        assert_eq!(Audience::confirmed([].into_iter(), preferred), None);
    }

    fn no_scan(_: Emission, _: u64, _: u64) -> Option<Audience> {
        panic!("unexpected hearing scan")
    }

    #[test]
    fn speech_outside_the_ring_suggests_a_closer_spot_without_claiming_a_listener() {
        let scene = authoritative_world();
        let mut frame = LiveBrainPresentationFrame::from_authoritative_world(vec![], &scene).unwrap();
        let who = (scene.entity_id("agent").unwrap(), OrganismId(1));
        let origin = frame.object(who.0).unwrap().position;
        let edge = alife_world::DEFAULT_SPEECH_HEARING_RADIUS;
        let mut feedback = Feedback::default();
        for (id, offset, far) in [(1, 0., false), (2, edge - 0.1, false), (3, edge, true), (4, edge + 1., true)] {
            // A body without a registered organism must not suppress the hint.
            let pos = Vec3f::new(origin.x + offset, origin.y, origin.z);
            feedback.speech(&frame, Some((id, pos)), Some(no_scan));
            assert_eq!(feedback.text.contains("closer"), far);
            assert_eq!(feedback.when_paused.as_deref().unwrap().contains("closer"), far);
            assert!(matches!(feedback.hearing.caption, Some(Speech::Waiting { .. })));
        }
        // A later confirmed receipt wins even if the bodies were far away in the first presentation.
        frame.authoritative_world_tick = Tick::new(1);
        feedback.speech(&frame, feedback.hearing.seen, Some(|_, _, _| Audience::confirmed([who].into_iter(), None)));
        assert_eq!(&*feedback.text, "agent heard you.");
        assert!(feedback.when_paused.is_none());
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
        feedback.speech(&frame, spoken, None::<fn(Emission, u64, u64) -> Option<Audience>>);
        feedback.speech(
            &frame,
            spoken,
            Some(|event, from, through| {
                assert_eq!(Some(event), spoken);
                assert_eq!((from, through), (0, 1));
                Audience::confirmed([who].into_iter(), None)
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
        confirm_group(w, &[who], utterance)
    }

    fn confirm_group(w: &mut World, listeners: &[Listener], utterance: u64) -> Entity {
        let size = Vec2::new(640., 360.);
        let spoken = Some((utterance, Vec3f::ZERO));
        w.resource_mut::<ProductionConversationLineageUiState>().last_player_emission = spoken;
        super::super::sync(w, size, false);
        assert!(w.query::<&FindButton>().iter(w).next().is_none());
        // Stub only the sealed-patch lookup. Let the normal caption transition create the target.
        w.resource_scope(|w, mut dock: Mut<State>| {
            let mut frame = w.resource_mut::<LiveBrainPresentationFrameResource>();
            frame.current.authoritative_world_tick = Tick::new(utterance);
            dock.notice.speech(
                &frame.current,
                spoken,
                Some(|_, _, _| Audience::confirmed(listeners.iter().copied(), None)),
            );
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
        super::super::sync(w, Vec2::new(640., 360.), false);
        assert_eq!(&*w.resource::<State>().notice.text, "Found agent.");
        assert!(w.query::<&FindButton>().iter(w).next().is_none());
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

    fn click(w: &mut World, button: Entity) -> Option<Control> {
        w.write_message(ActionRequest(accesskit::ActionRequest {
            action: AccessibleAction::Click,
            target_tree: accesskit::TreeId::ROOT,
            target_node: accesskit::NodeId(button.to_bits()),
            data: None,
        }));
        status_hud::collect_input(w);
        w.resource::<status_hud::HudInput>().action
    }

    fn two_listeners(w: &mut World, a: Listener) -> Listener {
        use alife_core::{BrainCapacityClass, CreatureGenome, FoundationGeneticIdentity};
        let mut scene = authoritative_world();
        let b = (scene.entity_id("unregistered").unwrap(), OrganismId(2));
        let genome = CreatureGenome::early_mammal_founder(
            21,
            FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
        )
        .unwrap();
        let phenotype = genome.express().unwrap();
        let chemistry = alife_core::BiochemistryState::new_with_age(&phenotype, Tick::ZERO, Tick::ZERO).unwrap();
        scene
            .register_organism_record(
                alife_world::WorldOrganismRecord::new(b.1, b.0, genome, phenotype, chemistry, Tick::ZERO).unwrap(),
            )
            .unwrap();
        scene.rename_agent(a.0, "Oak").unwrap();
        scene.rename_agent(b.0, "Pip").unwrap();
        w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&scene).unwrap());
        for (id, organism) in [a, b] {
            w.spawn((
                ProductionCreatureAssemblyRoot { stable_id: id, organism_id: organism, display_only: true },
                Fvr03ProductionVoxelCreatureMarker { stable_id: id, tile: VoxelTileCoord::new(1, 2) },
            ));
        }
        b
    }

    #[test]
    fn listener_visits_distinct_bodies_only_on_fresh_clicks() {
        use bevy::ecs::system::RunSystemOnce;
        let (mut app, a) = listener_app();
        let w = app.world_mut();
        let b = two_listeners(w, a);
        let size = Vec2::new(640., 360.);
        let selected = |w: &World| w.resource::<Fvr03ProductionVoxelSelectionResource>().selected.unwrap().stable_id;
        let first = confirm_group(w, &[a, b, a], 1);
        assert_eq!(&*w.resource::<State>().notice.text, "Oak and one other heard you.");
        w.entity_mut(first).insert(UiPointer::Pressed);
        w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
        status_hud::collect_input(w);
        collect_input(w);
        w.run_system_once(handle_fvr04_camera_follow_input).unwrap();
        assert_eq!(selected(w), Some(a.0));
        super::super::sync(w, size, false);
        let next = w.query_filtered::<Entity, With<FindButton>>().single(w).unwrap();
        assert_ne!(first, next);
        assert_eq!(w.get::<AccessibilityNode>(next).unwrap().label(), Some("Next listener"));
        assert_eq!(w.get::<Text>(w.get::<Children>(next).unwrap()[0]).unwrap().0, "Next listener");
        let caption = w.query_filtered::<&AccessibilityNode, With<Caption>>().single(w).unwrap();
        assert_eq!(caption.label(), Some("Found Oak. Next is Pip."));
        // Neither the queued action nor a held press on the replacement can advance again.
        w.run_system_once(handle_fvr04_camera_follow_input).unwrap();
        w.entity_mut(next).insert((InheritedVisibility::VISIBLE, UiPointer::Pressed));
        w.resource_mut::<ButtonInput<MouseButton>>().clear();
        assert_eq!(click(w, first), None);
        collect_input(w);
        assert!(!w.run_system_once(world_input_allowed).unwrap());
        w.run_system_once(handle_fvr04_camera_follow_input).unwrap();
        assert_eq!(selected(w), Some(a.0));
        w.resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Left);
        status_hud::collect_input(w);
        collect_input(w);
        // Losing the second row between capture and activation must not revisit the first.
        assert_eq!(click(w, next), Some(Control::FindListener(b.0, b.1, 1)));
        w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = None;
        w.resource_mut::<Fvr04ProductionCreatureFollowResource>().enabled = false;
        let mut missing = LiveBrainPresentationFrame::from_authoritative_world(vec![], &authoritative_world()).unwrap();
        missing.authoritative_world_tick = Tick::new(1);
        let original = std::mem::replace(&mut w.resource_mut::<LiveBrainPresentationFrameResource>().current, missing);
        w.run_system_once(handle_fvr04_camera_follow_input).unwrap();
        assert!(w.resource::<Fvr03ProductionVoxelSelectionResource>().selected.is_none());
        assert!(!w.resource::<Fvr04ProductionCreatureFollowResource>().enabled);
        assert_eq!(click(w, next), None);
        w.resource_mut::<LiveBrainPresentationFrameResource>().current = original;
        assert_eq!(click(w, next), Some(Control::FindListener(b.0, b.1, 1)));
        w.run_system_once(handle_fvr04_camera_follow_input).unwrap();
        assert_eq!(selected(w), Some(b.0));
        assert_eq!(w.resource::<Fvr04ProductionCreatureFollowResource>().target_stable_id, Some(b.0));
        super::super::sync(w, size, false);
        assert_eq!(&*w.resource::<State>().notice.text, "Found Pip.");
        assert!(w.query::<&FindButton>().iter(w).next().is_none());
        assert_eq!(click(w, next), None);
    }

    #[test]
    fn listener_accesskit_click_requires_the_current_visible_notice_and_free_hand() {
        let (mut app, who) = listener_app();
        let w = app.world_mut();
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
