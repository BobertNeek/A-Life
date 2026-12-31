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

