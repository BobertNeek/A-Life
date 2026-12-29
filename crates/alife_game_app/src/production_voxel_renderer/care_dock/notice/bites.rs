//! The worker publishes only its newest frame. Backfill short gaps from committed
//! world outcomes while this gift still owns the same uninterrupted watch.
use super::*;

type Consumer = (WorldEntityId, OrganismId);

#[derive(Default)]
pub(super) struct Watch {
    checked: Option<(WorldEntityId, u64)>,
    caption: Option<Consumer>,
    portion: Portion,
}

#[derive(Default, PartialEq, Eq)]
enum Portion {
    #[default]
    Unknown,
    OneLeft(alife_world::PhysicalTrackingKey),
    Finished(alife_world::PhysicalTrackingKey),
}

impl Watch {
    #[cfg(any(feature = "gpu-runtime", test))]
    pub(super) fn starting_at(gift: WorldEntityId, tick: u64) -> Self {
        Self { checked: Some((gift, tick)), ..Self::default() }
    }

    #[cfg(feature = "gpu-runtime")]
    pub(super) fn watching(gift: WorldEntityId, world: &alife_world::HeadlessWorld) -> Self {
        let mut watch = Self::starting_at(gift, world.tick().raw());
        if let Some(item) = world.entity(gift).filter(|o| o.kind == WorldObjectKind::Food && !o.consumed) {
            if world.island_food(gift).is_some_and(|food| food.bites_left == 1) {
                watch.portion = Portion::OneLeft(item.tracking_key);
            }
        }
        watch
    }
}

#[cfg(feature = "gpu-runtime")]
impl State {
    pub(in crate::production_voxel_renderer) fn fieldglass_note(
        &mut self,
        world: &alife_world::HeadlessWorld,
        gift: WorldEntityId,
        fallback: String,
    ) {
        let watch = &self.notice.bites;
        let name = watch.caption.and_then(|(id, organism)| {
            let (seen, tick) = watch.checked?;
            let food = world.entity(gift)?;
            if watch.portion != Portion::Finished(food.tracking_key)
                || seen != gift
                || tick > world.tick().raw()
                || self.last_gift != Some(gift)
                || food.kind != WorldObjectKind::Food
                || !food.consumed
                || food.carried_by.is_some()
                || world.island_food(gift)?.bites_left != 0
            {
                return None;
            }
            let record = world.organism_registry().get(organism)?;
            let body = world.entity(id)?;
            (record.world_entity_id() == id
                && record.lifecycle().is_alive()
                && body.kind == WorldObjectKind::Agent
                && body.organism_id == Some(organism)
                && !body.consumed
                && !body.label.trim().is_empty())
            .then_some(body.label.as_str())
        });
        if let Some(name) = name {
            // Looking again at this same finished gift is still the same watch.
            let watch = std::mem::take(&mut self.notice.bites);
            self.garden_note(format!("Food eaten. {name} took the last bite here."));
            self.notice.bites = watch;
        } else {
            self.garden_note(fallback);
            if let Some(item) = world.entity(gift).filter(|o| o.kind == WorldObjectKind::Food && !o.consumed) {
                self.watch_food(gift, world);
                if world.island_food(gift).is_some() {
                    self.notice.inspection = Some((gift, item.tracking_key));
                }
            }
        }
    }

    fn refresh_inspection(
        &mut self,
        frame: &LiveBrainPresentationFrame,
        live: Option<&alife_world::HeadlessWorld>,
        paused: bool,
    ) {
        let Some((gift, key)) = self.notice.inspection else { return };
        let text = live.and_then(|world| {
            let item = world.entity(gift)?;
            if self.notice.seconds <= 0.
                || self.last_gift != Some(gift)
                || item.kind != WorldObjectKind::Food
                || item.tracking_key != key
                || frame.object(gift)? != item
            {
                return None;
            }
            field_signs::glass::food_caption(world, gift, paused)
        });
        // Never call show here. It would restart the timer and lose evidence
        // of a bite that occurred between the two published frames.
        if let Some(text) = text {
            if self.notice.text.as_ref() != text {
                self.notice.text = text.into();
            }
        } else {
            self.notice.inspection = None;
            self.notice.seconds = 0.;
        }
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
        let food = frame.object(gift).filter(|o| gift.is_valid() && o.id == gift && o.kind == WorldObjectKind::Food);
        let gone = food.filter(|o| o.consumed && o.carried_by.is_none()).map(|o| o.tracking_key);
        let watching = same_gift && !blocked && food.is_some();
        if !watching
            || matches!(self.bites.portion, Portion::Finished(key) if Some(key) != gone)
            || self.bites.caption.is_some_and(|who| living(frame, who).is_none())
        {
            self.bites.portion = Portion::Unknown;
            if self.bites.caption.take().is_some() {
                self.seconds = 0.;
            }
        }
        if !watching {
            return;
        }
        let Some((_, last)) = previous.filter(|(_, last)| *last < tick) else { return };
        let (eater, finished) = if let Some(bite) = bite(frame, gift) {
            bite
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
            // The retained channel has no grip transfers. A witnessed single
            // remaining portion makes its exact Eat unambiguous even across a gap.
            (row, gone.is_some_and(|key| self.bites.portion == Portion::OneLeft(key)))
        };
        let portion = if let Some(key) = gone.filter(|_| finished) {
            self.show(format!("{} took the last bite of your food.", eater.object.label));
            Portion::Finished(key)
        } else {
            self.show(format!("{} took a bite of your food.", eater.object.label));
            Portion::Unknown
        };
        self.bites =
            Watch { checked: Some((gift, tick)), caption: Some((eater.world_entity_id, eater.organism_id)), portion };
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
            #[cfg(feature = "gpu-runtime")]
            if dock.notice.inspection.take().is_some() {
                dock.notice.seconds = 0.;
            }
            if dock.notice.bites.caption.is_some() {
                dock.notice.seconds = 0.;
            }
            dock.notice.bites = Watch::default();
            return;
        };
        let frame = &frames.current;
        #[cfg(feature = "gpu-runtime")]
        let owner = world
            .get_non_send::<ProductionGpuBrainRuntimeResource>()
            .filter(|owner| owner.runtime.world().tick() == frame.authoritative_world_tick);
        #[cfg(feature = "gpu-runtime")]
        let sample = owner.map(|owner| move |gift, from, now| retained(&owner.runtime, gift, from, now));
        #[cfg(not(feature = "gpu-runtime"))]
        let sample = Some(|_, _, _| None);
        dock.notice.observe_bites(frame, gift, blocked, sample);
        #[cfg(feature = "gpu-runtime")]
        if dock.notice.inspection.is_some() {
            let paused = world.resource::<Fvr05ProductionUxStateResource>().settings.paused;
            dock.refresh_inspection(frame, owner.filter(|_| !blocked).map(|r| r.runtime.world()), paused);
        }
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
    fn find_food_tracks_the_actual_carrier_and_portions_without_claiming_a_bite() {
        use alife_core::{ActionCommand, ActionKind, ActionTarget, Confidence, DurationTicks, Intensity};
        use alife_world::{
            create_canonical_new_game, CanonicalNewGameConfig, FoodVariety, HeadlessActionIds, HeadlessWorldCommand,
        };
        let config = CanonicalNewGameConfig::phase3(2026120804, 1).unwrap();
        let foundation = alife_core::FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut scene = create_canonical_new_game(&config, &foundation).unwrap().world;
        scene.enable_island_v2_for_new_game().unwrap();
        let resident = OrganismId(1);
        let actor = scene.organism_registry().get(resident).unwrap().world_entity_id();
        let body = scene.entity(actor).unwrap();
        let name = body.label.clone();
        let gift = scene.spawn_player_food(body.position, FoodVariety::HoneyMelon).unwrap();
        let mut dock = State::default();
        let mut follow = Fvr04ProductionCreatureFollowResource { enabled: true, target_stable_id: Some(actor) };
        field_signs::glass::look(&scene, None, &mut dock, &mut follow);
        assert_eq!(dock.hand_focus.take().unwrap().gift, Some(gift));
        dock.notice.seconds = 2.;
        let refresh = |dock: &mut State, scene: &alife_world::HeadlessWorld, paused| {
            let frame = LiveBrainPresentationFrame::from_authoritative_world(vec![], scene).unwrap();
            dock.refresh_inspection(&frame, Some(scene), paused);
        };
        refresh(&mut dock, &scene, true);
        assert!(dock.notice.text.starts_with("Honey melon · Fresh · 3 bites left · Resume to watch"));
        assert!(dock.notice.text.contains("satchel"));
        refresh(&mut dock, &scene, false);
        assert!(!dock.notice.text.contains("Resume"));
        let grab = ActionCommand::structured(
            resident,
            HeadlessActionIds::GRAB,
            ActionKind::Hold,
            ActionTarget::new(Some(gift), None),
            Intensity::new(1.).unwrap(),
            DurationTicks::new(1),
            Confidence::new(0.9).unwrap(),
            0,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(scene.apply_command(&grab).unwrap().execution.succeeded);
        refresh(&mut dock, &scene, false);
        assert_eq!(&*dock.notice.text, format!("{name} has the honey melon · Fresh · 3 bites left"));
        let eat = HeadlessWorldCommand::eat(resident, gift).unwrap();
        for detail in ["2 bites left", "1 bite left", "Food eaten. This was its last spot."] {
            assert!(scene.apply_command(&eat).unwrap().execution.succeeded);
            refresh(&mut dock, &scene, false);
            assert!(dock.notice.text.ends_with(detail));
            assert!(!dock.notice.text.contains("took"));
            assert_eq!(dock.notice.seconds, 2.);
            assert!(dock.hand_focus.is_none());
        }
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn find_food_retires_on_interruption_and_never_overwrites_a_new_action() {
        use alife_world::{FoodVariety, HeadlessWorld};
        let mut scene = HeadlessWorld::new(715);
        scene.enable_island_v2_for_new_game().unwrap();
        let gift = scene.spawn_player_food(Vec3f::new(97.5, 0., 186.5), FoodVariety::LanternPear).unwrap();
        let mut dock = State::default();
        let mut follow = Fvr04ProductionCreatureFollowResource { enabled: false, target_stable_id: None };
        field_signs::glass::look(&scene, None, &mut dock, &mut follow);
        let frame = LiveBrainPresentationFrame::from_authoritative_world(vec![], &scene).unwrap();
        dock.refresh_inspection(&frame, Some(&scene), false);
        assert!(dock.notice.text.contains("satchel"));
        dock.refresh_inspection(&frame, None, false);
        assert_eq!(dock.notice.seconds, 0.);
        dock.refresh_inspection(&frame, Some(&scene), false);
        assert_eq!(dock.notice.seconds, 0.);

        field_signs::glass::look(&scene, None, &mut dock, &mut follow);
        dock.notice.seconds = 0.;
        dock.refresh_inspection(&frame, Some(&scene), true);
        assert!(dock.notice.inspection.is_none());
        assert_eq!(dock.notice.seconds, 0.);
        field_signs::glass::look(&scene, None, &mut dock, &mut follow);
        let mut other = scene.entity(gift).unwrap().clone();
        other.tracking_key.0[0] ^= 1;
        let replaced = LiveBrainPresentationFrame::try_new(vec![], scene.tick(), vec![other]).unwrap();
        dock.refresh_inspection(&replaced, Some(&scene), false);
        assert_eq!(dock.notice.seconds, 0.);

        field_signs::glass::look(&scene, None, &mut dock, &mut follow);
        dock.record(Action::Praise, Evidence::Queued);
        dock.refresh_inspection(&frame, Some(&scene), false);
        assert_eq!(&*dock.notice.text, "Praise offered.");
        field_signs::glass::look(&scene, None, &mut dock, &mut follow);
        scene.set_food_variety(gift, FoodVariety::SpoiledFood).unwrap();
        let frame = LiveBrainPresentationFrame::from_authoritative_world(vec![], &scene).unwrap();
        dock.refresh_inspection(&frame, Some(&scene), false);
        assert_eq!(&*dock.notice.text, "The food has spoiled.");
        scene.begin_player_hold(gift).unwrap();
        dock.refresh_inspection(&frame, Some(&scene), false);
        assert_eq!(dock.notice.seconds, 0.);
        scene.store_held_item(gift).unwrap();
        field_signs::glass::look(&scene, None, &mut dock, &mut follow);
        assert_eq!(&*dock.notice.text, "Your gift is in the satchel.");
        assert!(dock.notice.inspection.is_none());
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn fieldglass_watches_from_inspection_not_from_the_last_render() {
        let mut scene = authoritative_world();
        for _ in 0..9 {
            scene.try_advance_tick().unwrap();
        }
        let gift = scene.entity_id("food").unwrap();
        let who = (scene.entity_id("agent").unwrap(), OrganismId(1));
        let mut frame = LiveBrainPresentationFrame::from_authoritative_world(vec![], &scene).unwrap();
        let mut dock = State::default();
        dock.garden_note("Food · Fresh · 1 bite left");
        dock.watch_food(gift, &scene);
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
        let mut scene = authoritative_world();
        let gift = scene.entity_id("food").unwrap();
        let who = (scene.entity_id("agent").unwrap(), OrganismId(1));
        let mut frame = LiveBrainPresentationFrame::from_authoritative_world(vec![], &scene).unwrap();
        let mut dock = State { last_gift: Some(gift), ..default() };
        dock.garden_note("Pear picked.");
        dock.notice.observe_bites(&frame, gift, false, Some(no_scan));
        for _ in 0..3 {
            scene.try_advance_tick().unwrap();
        }
        frame.authoritative_world_tick = scene.tick();
        dock.pear_offered(gift, &scene);
        dock.notice.observe_bites(&frame, gift, false, Some(no_scan));
        assert!(dock.notice.text.starts_with("Pear placed"));
        // The live worker can advance more than once before the next HUD
        // update. Start at the physical offer, even without a same-tick frame.
        dock.pear_offered(gift, &scene);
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

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn skipped_bites_only_identify_the_finisher_of_a_known_last_portion() {
        use alife_world::{create_canonical_new_game, CanonicalNewGameConfig, FoodVariety, HeadlessWorldCommand};
        let config = CanonicalNewGameConfig::phase3(2026120804, 1).unwrap();
        let foundation = alife_core::FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut scene = create_canonical_new_game(&config, &foundation).unwrap().world;
        scene.enable_island_v2_for_new_game().unwrap();
        let resident = OrganismId(1);
        let actor = scene.organism_registry().get(resident).unwrap().world_entity_id();
        let who = (actor, resident);
        let mut follow = Fvr04ProductionCreatureFollowResource { enabled: false, target_stable_id: None };
        for (variety, portions) in [(FoodVariety::LanternPear, 1), (FoodVariety::HoneyMelon, 3)] {
            let at = scene.entity(actor).unwrap().position;
            let gift = scene.spawn_player_food(at, variety).unwrap();
            let mut dock = State::default();
            field_signs::glass::look(&scene, None, &mut dock, &mut follow);
            scene.try_advance_tick().unwrap();
            let waiting = LiveBrainPresentationFrame::from_authoritative_world(vec![], &scene).unwrap();
            dock.notice.observe_bites(&waiting, gift, false, Some(no_scan));
            dock.refresh_inspection(&waiting, Some(&scene), false);
            assert!(dock.notice.inspection.is_some());
            assert!(dock.notice.bites.caption.is_none());
            assert_eq!(scene.island_food(gift).unwrap().bites_left, portions);

            let eat = HeadlessWorldCommand::eat(resident, gift).unwrap();
            for _ in 0..portions {
                assert!(scene.apply_command(&eat).unwrap().execution.succeeded);
                scene.try_advance_tick().unwrap();
            }
            scene.try_advance_tick().unwrap();
            let frame = LiveBrainPresentationFrame::from_authoritative_world(vec![], &scene).unwrap();
            // Only one exact bite survived. On a melon it could have been the first.
            dock.notice.observe_bites(&frame, gift, false, Some(|_, _, _| Some(who)));
            dock.refresh_inspection(&frame, Some(&scene), false);
            assert!(dock.notice.inspection.is_none());
            assert!(dock.notice.text.contains("took"));
            field_signs::glass::look(&scene, None, &mut dock, &mut follow);
            if portions == 1 {
                assert_eq!(
                    &*dock.notice.text,
                    format!("Food eaten. {} took the last bite here.", scene.entity(actor).unwrap().label)
                );
            } else {
                assert_eq!(&*dock.notice.text, "Food eaten. This was its last spot.");
            }
            dock.reset();
            field_signs::glass::look(&scene, None, &mut dock, &mut follow);
            assert_eq!(&*dock.notice.text, "Food eaten. This was its last spot.");
        }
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
