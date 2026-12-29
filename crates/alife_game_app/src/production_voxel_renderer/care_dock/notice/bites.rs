//! The worker publishes only its newest frame. Backfill short gaps from committed
//! world outcomes while this gift still owns the same uninterrupted watch.
use super::*;

type Consumer = (WorldEntityId, OrganismId);

#[derive(Default)]
pub(super) struct Watch {
    checked: Option<(WorldEntityId, u64)>,
    caption: Option<Consumer>,
}

impl Watch {
    #[cfg(any(feature = "gpu-runtime", test))]
    pub(super) fn starting_at(gift: WorldEntityId, tick: u64) -> Self {
        Self { checked: Some((gift, tick)), caption: None }
    }
}

fn living(frame: &LiveBrainPresentationFrame, (id, organism): Consumer) -> Option<&WorldOrganismPresentationRow> {
    frame.organism(id).filter(|row| status_hud::valid_row(id, organism, row))
}

#[cfg(feature = "gpu-runtime")]
fn skipped_bite(
    gift: WorldEntityId,
    from: u64,
    now: u64,
    before: u64,
    after: u64,
    joint: &alife_core::JointPhysicalOutcome,
) -> bool {
    // The header is pre-action. Exclude both the already observed outcome
    // at 'from' and the current tick, which has its own frame receipts.
    if before < from || after >= now || before.checked_add(1) != Some(after) {
        return false;
    }
    // HeadlessWorld::finish_action maps success to Completed for Eat. The
    // joint channel and the frame receipt are built from that same execution.
    joint.channel_outcomes.iter().any(|channel| {
        channel.channel == alife_core::MotorChannel::Manipulation
            && channel.physical.contact == alife_core::PhysicalContactKind::Consumed
            && channel.physical.target_entity == Some(gift)
            && channel.execution_evidence.is_some_and(|e| {
                e.succeeded && e.primitive == alife_world::HeadlessActionIds::EAT && e.command_target == Some(gift)
            })
    })
}

#[cfg(feature = "gpu-runtime")]
fn retained(runtime: &crate::GpuLiveBrainRuntime, gift: WorldEntityId, from: u64, now: u64) -> Option<Consumer> {
    // The replay tail is chronological. Also check each resident's latest
    // seal, which can outlive replay retention (e.g. a sleeping resident).
    let recent = runtime.sealed_patches().iter().rev().take(512).take_while(|p| p.header().world_tick.raw() >= from);
    recent
        .chain(runtime.last_sealed_patches().iter().take(128))
        .filter_map(|patch| {
            let header = patch.header();
            let outcome = patch.outcome();
            let before = header.world_tick.raw();
            let after = outcome.outcome_tick.raw();
            if header.phase != alife_core::ExperiencePatchPhase::Sealed
                || header.organism_id != outcome.organism_id
                || header.sequence_id != outcome.sequence_id
                || !skipped_bite(gift, from, now, before, after, outcome.joint.as_ref()?)
            {
                return None;
            }
            let body =
                runtime.world().organism_registry().get(header.organism_id).filter(|b| b.lifecycle().is_alive())?;
            Some((after, (body.world_entity_id(), header.organism_id)))
        })
        .max_by_key(|(tick, _)| *tick)
        .map(|(_, who)| who)
}

impl Feedback {
    fn observe_bites(
        &mut self,
        frame: &LiveBrainPresentationFrame,
        gift: WorldEntityId,
        blocked: bool,
        sample: Option<impl FnOnce(WorldEntityId, u64, u64) -> Option<Consumer>>,
    ) {
        let tick = frame.authoritative_world_tick.raw();
        let previous = self.bites.checked.replace((gift, tick));
        let same_gift = previous.is_some_and(|(id, last)| id == gift && last <= tick);
        let food =
            gift.is_valid() && frame.object(gift).is_none_or(|o| o.id == gift && o.kind == WorldObjectKind::Food);
        let watching = same_gift && !blocked && food;
        if self.bites.caption.is_some_and(|who| !watching || living(frame, who).is_none()) {
            self.bites.caption = None;
            self.seconds = 0.;
        }
        if !watching {
            return;
        }
        let Some((_, last)) = previous.filter(|(_, last)| *last < tick) else { return };
        let eater = if let Some(row) = bite(frame, gift) {
            row
        } else {
            if tick - last == 1 {
                return;
            }
            // As for hearing, bound the lookback even after a long stall.
            let from = last.max(tick.saturating_sub(12));
            let Some(sample) = sample else {
                // Retry when ownership returns, even on the same published tick.
                self.bites.checked = previous;
                return;
            };
            let Some(row) = sample(gift, from, tick).and_then(|who| living(frame, who)) else { return };
            row
        };
        self.show(format!("{} took a bite of your food.", eater.object.label));
        self.bites = Watch { checked: Some((gift, tick)), caption: Some((eater.world_entity_id, eater.organism_id)) };
    }
}

pub(super) fn sync(world: &mut World, blocked: bool) {
    let dock = world.resource::<State>();
    if dock.last_gift.is_none() && dock.notice.bites.checked.is_none() {
        return;
    }
    world.resource_scope(|world, mut dock: Mut<State>| {
        let (Some(gift), Some(frames)) = (dock.last_gift, world.get_resource::<LiveBrainPresentationFrameResource>())
        else {
            if dock.notice.bites.caption.is_some() {
                dock.notice.seconds = 0.;
            }
            dock.notice.bites = Watch::default();
            return;
        };
        let frame = &frames.current;
        #[cfg(feature = "gpu-runtime")]
        let sample = world
            .get_non_send::<ProductionGpuBrainRuntimeResource>()
            .filter(|owner| owner.runtime.world().tick() == frame.authoritative_world_tick)
            .map(|owner| move |gift, from, now| retained(&owner.runtime, gift, from, now));
        #[cfg(not(feature = "gpu-runtime"))]
        let sample = Some(|_, _, _| None);
        dock.notice.observe_bites(frame, gift, blocked, sample);
    });
}

#[cfg(test)]
mod tests {
    use super::super::super::tests::authoritative_world;
    use super::*;

    fn no_scan(_: WorldEntityId, _: u64, _: u64) -> Option<Consumer> {
        panic!("unexpected bite history scan")
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn skipped_eat_requires_the_worlds_completed_channel_and_both_targets() {
        use alife_core::{channel_command_for_action, ExperienceSequenceId, MotorChannel, MotorCommandBundle};
        use alife_world::{ActionPhase, HeadlessActionIds, HeadlessWorldCommand};
        let mut scene = authoritative_world();
        let gift = scene.entity_id("food").unwrap();
        let actor = scene.entity_id("agent").unwrap();
        let organism = OrganismId(1);
        scene.editor_move_object(gift, Vec3f::new(0.75, 0., 0.)).unwrap();
        let eat = HeadlessWorldCommand::eat(organism, gift).unwrap();
        let channel = channel_command_for_action(MotorChannel::Manipulation, &eat).unwrap();
        let bundle = MotorCommandBundle::new(organism, ExperienceSequenceId(1), scene.tick(), vec![channel]).unwrap();
        let receipt = scene.apply_registered_motor_bundle(&bundle, actor).unwrap();
        assert_eq!(receipt.channel_receipts[0].phase, ActionPhase::Completed);
        let after = receipt.outcome_tick.raw();
        let joint = receipt.joint;
        let matches = |joint: &alife_core::JointPhysicalOutcome| skipped_bite(gift, 0, 4, 0, after, joint);
        assert!(matches(&joint));
        assert!(!skipped_bite(gift, 1, 4, 0, 1, &joint));
        assert!(!skipped_bite(gift, 0, 4, 3, 4, &joint));
        assert!(!skipped_bite(gift, 0, 4, 1, 3, &joint));
        assert!(!skipped_bite(actor, 0, 4, 0, 1, &joint));
        // Keep the aggregate Consumed outcome intact. Only this channel can prove the bite.
        let mut changed = joint.clone();
        let original = joint.channel_outcomes[0];
        changed.channel_outcomes[0].physical.target_entity = Some(actor);
        assert!(!matches(&changed));
        changed.channel_outcomes[0] = original;
        changed.channel_outcomes[0].physical.contact = alife_core::PhysicalContactKind::Touch;
        assert!(!matches(&changed));
        changed.channel_outcomes[0] = original;
        changed.channel_outcomes[0].channel = MotorChannel::Locomotion;
        assert!(!matches(&changed));
        changed.channel_outcomes[0] = original;
        let e = original.execution_evidence.unwrap();
        for evidence in [
            None,
            Some(alife_core::ExecutedChannelEvidenceV1 { succeeded: false, ..e }),
            Some(alife_core::ExecutedChannelEvidenceV1 { command_target: Some(actor), ..e }),
            Some(alife_core::ExecutedChannelEvidenceV1 { primitive: HeadlessActionIds::PLAY, ..e }),
        ] {
            changed.channel_outcomes[0].execution_evidence = evidence;
            assert!(!matches(&changed));
        }
    }

    #[test]
    fn catch_up_waits_for_ownership_and_announces_once_per_unseen_interval() {
        let scene = authoritative_world();
        let gift = scene.entity_id("food").unwrap();
        let who = (scene.entity_id("agent").unwrap(), OrganismId(1));
        let mut frame = LiveBrainPresentationFrame::from_authoritative_world(vec![], &scene).unwrap();
        let mut f = Feedback::default();
        f.care(Action::Food, Evidence::Placed(gift));
        f.observe_bites(&frame, gift, false, Some(no_scan));
        frame.authoritative_world_tick = Tick::new(4);
        f.observe_bites(&frame, gift, false, None::<fn(WorldEntityId, u64, u64) -> Option<Consumer>>);
        assert!(f.text.starts_with("Food placed."));
        f.observe_bites(
            &frame,
            gift,
            false,
            Some(|id, from, now| {
                assert_eq!((id, from, now), (gift, 0, 4));
                Some(who)
            }),
        );
        assert_eq!(&*f.text, "agent took a bite of your food.");
        assert!(f.when_paused.is_none());
        f.seconds = 1.;
        f.observe_bites(&frame, gift, false, Some(no_scan));
        frame.authoritative_world_tick = Tick::new(5);
        f.observe_bites(&frame, gift, false, Some(no_scan));
        assert_eq!(f.seconds, 1.);
        frame.authoritative_world_tick = Tick::new(50);
        f.observe_bites(
            &frame,
            gift,
            false,
            Some(|_, from, now| {
                assert_eq!((from, now), (38, 50));
                None
            }),
        );
        f.observe_bites(&frame, gift, true, Some(no_scan));
        f.observe_bites(&frame, gift, false, Some(no_scan));
        assert_eq!(f.seconds, 0.);
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn fieldglass_watches_from_inspection_not_from_the_last_render() {
        let scene = authoritative_world();
        let gift = scene.entity_id("food").unwrap();
        let who = (scene.entity_id("agent").unwrap(), OrganismId(1));
        let mut frame = LiveBrainPresentationFrame::from_authoritative_world(vec![], &scene).unwrap();
        let mut dock = State::default();
        dock.garden_note("Food · Fresh · 1 bite left");
        dock.watch_food(gift, 9);
        // One or more ticks may elapse before the next HUD update.
        frame.authoritative_world_tick = Tick::new(11);
        dock.notice.observe_bites(
            &frame,
            gift,
            false,
            Some(|id, from, now| {
                assert_eq!((id, from, now), (gift, 9, 11));
                Some(who)
            }),
        );
        assert_eq!(&*dock.notice.text, "agent took a bite of your food.");
        dock.garden_note("Food eaten. This was its last spot.");
        dock.notice.observe_bites(&frame, gift, false, Some(no_scan));
        assert!(dock.notice.bites.caption.is_none());
        assert_eq!(&*dock.notice.text, "Food eaten. This was its last spot.");
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn reoffering_a_picked_pear_cannot_replay_an_earlier_bite() {
        let scene = authoritative_world();
        let gift = scene.entity_id("food").unwrap();
        let who = (scene.entity_id("agent").unwrap(), OrganismId(1));
        let mut frame = LiveBrainPresentationFrame::from_authoritative_world(vec![], &scene).unwrap();
        let mut dock = State { last_gift: Some(gift), ..default() };
        dock.garden_note("Pear picked.");
        dock.notice.observe_bites(&frame, gift, false, Some(no_scan));
        frame.authoritative_world_tick = Tick::new(3);
        dock.pear_offered(gift, frame.authoritative_world_tick.raw());
        dock.notice.observe_bites(&frame, gift, false, Some(no_scan));
        assert!(dock.notice.text.starts_with("Pear placed"));
        // The live worker can advance more than once before the next HUD
        // update. Start at the physical offer, even without a same-tick frame.
        dock.pear_offered(gift, frame.authoritative_world_tick.raw());
        frame.authoritative_world_tick = Tick::new(5);
        dock.notice.observe_bites(
            &frame,
            gift,
            false,
            Some(|id, from, now| {
                assert_eq!((id, from, now), (gift, 3, 5));
                Some(who)
            }),
        );
        assert!(dock.notice.offer.is_none());
        assert_eq!(&*dock.notice.text, "agent took a bite of your food.");
        let absent = LiveBrainPresentationFrame::try_new(vec![], Tick::new(6), vec![]).unwrap();
        dock.notice.observe_bites(&absent, gift, false, Some(no_scan));
        assert_eq!(dock.notice.seconds, 0.);
    }

    #[test]
    fn newer_feedback_replacement_and_rewind_retire_the_gap() {
        let scene = authoritative_world();
        let gift = scene.entity_id("food").unwrap();
        let actor = scene.entity_id("agent").unwrap();
        let mut frame = LiveBrainPresentationFrame::from_authoritative_world(vec![], &scene).unwrap();
        let mut f = Feedback::default();
        f.observe_bites(&frame, gift, false, Some(no_scan));
        frame.authoritative_world_tick = Tick::new(4);
        f.care(Action::Praise, Evidence::Queued);
        f.observe_bites(&frame, gift, false, Some(no_scan));
        assert_eq!(&*f.text, "Praise offered.");
        assert_eq!(f.confirming, Some(Action::Praise));
        frame.authoritative_world_tick = Tick::new(8);
        f.observe_bites(&frame, gift, false, Some(|_, _, _| Some((actor, OrganismId(2)))));
        assert_eq!(&*f.text, "Praise offered.");
        frame.authoritative_world_tick = Tick::new(10);
        f.observe_bites(&frame, WorldEntityId(500), false, Some(no_scan));
        frame.authoritative_world_tick = Tick::new(12);
        f.observe_bites(&frame, gift, false, Some(no_scan));
        frame.authoritative_world_tick = Tick::new(14);
        f.observe_bites(&frame, gift, true, Some(no_scan));
        f.observe_bites(&frame, gift, false, Some(no_scan));
        frame.authoritative_world_tick = Tick::ZERO;
        f.observe_bites(&frame, gift, false, Some(no_scan));
        assert_eq!(&*f.text, "Praise offered.");
    }
}
