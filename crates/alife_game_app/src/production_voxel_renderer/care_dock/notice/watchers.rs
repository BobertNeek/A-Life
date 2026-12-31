//! Event watchers backing care notices: bites, sleeping misses, orchard harvests, speech hearing, and hand leading.
use super::*;
use alife_core::{HeardToken, UtteranceSourceKind};
use alife_world::HeadlessWorld;

type Actor = (WorldEntityId, OrganismId);

fn living_row(frame: &LiveBrainPresentationFrame, (id, organism): Actor) -> Option<&WorldOrganismPresentationRow> {
    frame.organism(id).filter(|row| status_hud::valid_row(id, organism, row))
}

pub(super) fn agent_matches_live(row: &WorldOrganismPresentationRow, live: Option<&HeadlessWorld>) -> bool {
    let (id, organism) = (row.world_entity_id, row.organism_id);
    status_hud::valid_row(id, organism, row)
        && row.object.carried_by.is_none()
        && live.is_none_or(|w| {
            w.entity(id).is_some_and(|o| {
                o.id == id
                    && o.kind == WorldObjectKind::Agent
                    && o.organism_id == Some(organism)
                    && !o.consumed
                    && o.carried_by.is_none()
            }) && w.organism_registry().get(organism).is_some_and(|r| {
                r.world_entity_id() == id
                    && r.lifecycle().is_alive()
                    && r.biochemistry().body.sleeping == row.body.sleeping
            })
        })
}

fn hints_env_ready(world: &World, check_debug: bool) -> bool {
    let Some(ux) = world.get_resource::<PlayState>() else { return false };
    !ux.show_help
        && (!check_debug || !ux.debug_mode)
        && ux.pending_food_move.is_none()
        && ordinary_world_input(world)
        && !world.get_resource::<god_hand::HandInteraction>().is_some_and(|h| h.held.is_some() || h.leading.is_some())
        && !world.get_resource::<settings_runtime::PlayerSettingsState>().is_some_and(|s| {
            let l = s.live_preview();
            !l.interface.show_care_dock || !l.gameplay.contextual_hints
        })
}

fn recent_sealed_patches(
    runtime: &crate::GpuLiveBrainRuntime,
    from: u64,
) -> impl Iterator<Item = &alife_core::ExperiencePatch> {
    let recent =
        runtime.sealed_patches().iter().rev().take(512).take_while(move |p| p.header().world_tick.raw() >= from);
    recent.chain(runtime.last_sealed_patches().iter().take(128))
}

// ---------------------------------------------------------------------------
// Bites watcher
// ---------------------------------------------------------------------------

#[derive(Default)]
pub(super) struct BiteWatch {
    checked: Option<(WorldEntityId, u64)>,
    caption: Option<Actor>,
    portion: Portion,
}

#[derive(Default, PartialEq, Eq)]
enum Portion {
    #[default]
    Unknown,
    OneLeft(alife_world::PhysicalTrackingKey),
    Finished(alife_world::PhysicalTrackingKey),
}

impl BiteWatch {
    pub(super) fn starting_at(gift: WorldEntityId, tick: u64) -> Self {
        Self { checked: Some((gift, tick)), ..Self::default() }
    }

    pub(super) fn watching(gift: WorldEntityId, world: &HeadlessWorld) -> Self {
        let mut watch = Self::starting_at(gift, world.tick().raw());
        if let Some(item) = world.entity(gift).filter(|o| o.kind == WorldObjectKind::Food && !o.consumed) {
            if world.island_food(gift).is_some_and(|f| f.bites_left == 1) {
                watch.portion = Portion::OneLeft(item.tracking_key);
            }
        }
        watch
    }
}

fn frame_bite(
    frame: &LiveBrainPresentationFrame,
    gift: WorldEntityId,
) -> Option<(&WorldOrganismPresentationRow, bool)> {
    frame
        .tick_summaries
        .iter()
        .filter_map(|s| {
            if !s.patch_sealed
                || s.world_tick_after != frame.authoritative_world_tick
                || s.world_tick_before.raw().checked_add(1) != Some(s.world_tick_after.raw())
            {
                return None;
            }
            let receipt = s.motor_execution.as_ref()?.channel_receipts.iter().find(|r| {
                r.command.channel == alife_core::MotorChannel::Manipulation
                    && r.command.primitive == alife_world::HeadlessActionIds::EAT
                    && r.phase == alife_world::ActionPhase::Completed
                    && r.physical.contact == alife_core::PhysicalContactKind::Consumed
                    && r.command.target.and_then(|t| t.entity) == Some(gift)
                    && r.physical.target_entity == Some(gift)
            })?;
            let eater = frame.organisms().find(|row| status_hud::valid_row(row.world_entity_id, s.organism_id, row))?;
            let finished = receipt.grip_transfers.iter().any(|t| {
                t.kind == alife_world::GripTransferKind::Consumed
                    && t.object == gift
                    && t.previous_owner == Some(s.organism_id)
                    && t.new_owner.is_none()
            });
            Some((eater, finished))
        })
        .max_by_key(|(_, finished)| *finished)
}

fn retained_bite(runtime: &crate::GpuLiveBrainRuntime, gift: WorldEntityId, from: u64, now: u64) -> Option<Actor> {
    recent_sealed_patches(runtime, from)
        .filter_map(|patch| {
            let (header, outcome) = (patch.header(), patch.outcome());
            let (before, after) = (header.world_tick.raw(), outcome.outcome_tick.raw());
            if header.phase != alife_core::ExperiencePatchPhase::Sealed
                || header.organism_id != outcome.organism_id
                || header.sequence_id != outcome.sequence_id
                || before < from
                || after >= now
                || before.checked_add(1) != Some(after)
            {
                return None;
            }
            let matched = outcome.joint.as_ref()?.channel_outcomes.iter().any(|ch| {
                ch.channel == alife_core::MotorChannel::Manipulation
                    && ch.physical.contact == alife_core::PhysicalContactKind::Consumed
                    && ch.physical.target_entity == Some(gift)
                    && ch.execution_evidence.is_some_and(|e| {
                        e.succeeded
                            && e.primitive == alife_world::HeadlessActionIds::EAT
                            && e.command_target == Some(gift)
                    })
            });
            if !matched {
                return None;
            }
            let body =
                runtime.world().organism_registry().get(header.organism_id).filter(|b| b.lifecycle().is_alive())?;
            Some((after, (body.world_entity_id(), header.organism_id)))
        })
        .max_by_key(|(tick, _)| *tick)
        .map(|(_, who)| who)
}

impl State {
    pub(in crate::production_voxel_renderer) fn fieldglass_note(
        &mut self,
        world: &HeadlessWorld,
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
}

pub(super) fn sync_bites(world: &mut World, blocked: bool) {
    let dock = world.resource::<State>();
    if dock.last_gift.is_none() && dock.notice.bites.checked.is_none() {
        return;
    }
    world.resource_scope(|world, mut dock: Mut<State>| {
        let (Some(gift), Some(frames)) = (dock.last_gift, world.get_resource::<PresentationFrames>()) else {
            if dock.notice.inspection.take().is_some() {
                dock.notice.seconds = 0.;
            }
            if dock.notice.bites.caption.is_some() {
                dock.notice.seconds = 0.;
            }
            dock.notice.bites = BiteWatch::default();
            return;
        };
        let frame = &frames.current;
        let owner =
            world.get_non_send::<BrainRuntime>().filter(|o| o.runtime.world().tick() == frame.authoritative_world_tick);
        let tick = frame.authoritative_world_tick.raw();
        let fb = &mut dock.notice;
        let previous = fb.bites.checked.replace((gift, tick));
        let same_gift = previous.is_some_and(|(id, last)| id == gift && last <= tick);
        let food = frame.object(gift).filter(|o| gift.is_valid() && o.id == gift && o.kind == WorldObjectKind::Food);
        let gone = food.filter(|o| o.consumed && o.carried_by.is_none()).map(|o| o.tracking_key);
        let watching = same_gift && !blocked && food.is_some();
        if !watching
            || matches!(fb.bites.portion, Portion::Finished(k) if Some(k) != gone)
            || fb.bites.caption.is_some_and(|w| living_row(frame, w).is_none())
        {
            fb.bites.portion = Portion::Unknown;
            if fb.bites.caption.take().is_some() {
                fb.seconds = 0.;
            }
        }
        if watching {
            if let Some((_, last)) = previous.filter(|(_, last)| *last < tick) {
                let hit = if let Some(b) = frame_bite(frame, gift) {
                    Some(b)
                } else if tick - last == 1 {
                    None
                } else {
                    {
                        if let Some(o) = owner {
                            let from = last.max(tick.saturating_sub(12));
                            retained_bite(&o.runtime, gift, from, tick)
                                .and_then(|who| living_row(frame, who))
                                .map(|row| (row, gone.is_some_and(|k| fb.bites.portion == Portion::OneLeft(k))))
                        } else {
                            fb.bites.checked = previous;
                            None
                        }
                    }
                };
                if let Some((eater, finished)) = hit {
                    let portion = if let Some(key) = gone.filter(|_| finished) {
                        fb.show(format!("{} took the last bite of your food.", eater.object.label));
                        Portion::Finished(key)
                    } else {
                        fb.show(format!("{} took a bite of your food.", eater.object.label));
                        Portion::Unknown
                    };
                    fb.bites = BiteWatch {
                        checked: Some((gift, tick)),
                        caption: Some((eater.world_entity_id, eater.organism_id)),
                        portion,
                    };
                }
            }
        }
        if let Some((igift, key)) = dock.notice.inspection {
            let paused = world.resource::<PlayState>().settings.paused;
            let text = owner.filter(|_| !blocked).and_then(|r| {
                let w = r.runtime.world();
                let item = w.entity(igift)?;
                if dock.notice.seconds <= 0.
                    || dock.last_gift != Some(igift)
                    || item.kind != WorldObjectKind::Food
                    || item.tracking_key != key
                    || frame.object(igift)? != item
                {
                    return None;
                }
                field_signs::glass::food_caption(w, igift, paused)
            });
            if let Some(text) = text {
                if dock.notice.text.as_ref() != text {
                    dock.notice.text = text.into();
                }
            } else {
                dock.notice.inspection = None;
                dock.notice.seconds = 0.;
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Awake miss watcher (gpu-runtime)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub(super) struct AwakeMiss {
    pub(super) action: Action,
    pub(super) request: AwaitingCare,
    pub(super) offered: Option<Control>,
}

impl AwakeMiss {
    fn current<'a>(self, world: &'a World, live: Option<&HeadlessWorld>) -> Option<&'a LiveBrainPresentationFrame> {
        let dock = world.resource::<State>();
        if dock.notice.seconds <= 0.
            || dock.evidence[self.action.index()] != Evidence::Asleep
            || dock.selected != world.resource::<VoxelSelection>().selected
            || dock.picker_open()
            || dock.garden_armed
            || dock.tools_suspended
            || !hints_env_ready(world, true)
            || live.is_some_and(|w| w.player_held_object().is_some() || w.led_creature().is_some())
        {
            return None;
        }
        let frame = &world.get_resource::<PresentationFrames>()?.current;
        let row = frame.organism(self.request.id)?;
        (frame.authoritative_world_tick.raw() >= self.request.sent_tick
            && row.organism_id == self.request.organism
            && row.body.sleeping
            && agent_matches_live(row, live))
        .then_some(frame)
    }
}

impl State {
    pub(in crate::production_voxel_renderer) fn awake_ready(
        world: &World,
        live: &HeadlessWorld,
        control: Control,
    ) -> bool {
        let Control::FindAwake(id, organism, _) = control else { return false };
        let Some(miss) = world.resource::<State>().notice.asleep else { return false };
        miss.offered == Some(control)
            && id != miss.request.id
            && miss
                .current(world, Some(live))
                .and_then(|f| f.organism(id))
                .is_some_and(|r| r.organism_id == organism && !r.body.sleeping && agent_matches_live(r, Some(live)))
            && !world.get_resource::<ButtonInput<KeyCode>>().is_some_and(|k| k.get_just_pressed().next().is_some())
            && !world.get_resource::<settings_runtime::GamepadWorldInput>().is_some_and(|g| !g.just_pressed.is_empty())
    }
}

pub(super) fn sync_awake(world: &mut World, hidden: bool, paused: bool) -> Option<Control> {
    let miss = world.resource::<State>().notice.asleep?;
    let mut roots = world.query::<(&CreatureAssemblyRoot, &VoxelCreatureMarker)>();
    let live = world.get_non_send::<BrainRuntime>().map(|r| r.runtime.world());
    let Some(frame) = miss.current(world, live).filter(|_| !hidden) else {
        let mut dock = world.resource_mut::<State>();
        dock.notice.asleep = None;
        dock.notice.seconds = 0.;
        return None;
    };
    let attempt = world.resource::<State>().notice.attempt;
    let choice = roots
        .iter(world)
        .filter_map(|(root, marker)| {
            let id = root.stable_id;
            let row = frame.organism(id)?;
            if id == miss.request.id
                || marker.stable_id != id
                || row.organism_id != root.organism_id
                || row.body.sleeping
                || !agent_matches_live(row, live)
            {
                return None;
            }
            Some((Control::FindAwake(id, row.organism_id, attempt), row))
        })
        .min_by_key(|(c, r)| (Some(*c) != miss.offered, r.world_entity_id.raw()));
    let (text, offered) = if let Some((control, row)) = choice {
        let body = live.and_then(|w| w.entity(row.world_entity_id)).unwrap_or(&row.object);
        (format!("That creature was asleep. {} is awake.", body.label), Some(control))
    } else {
        let asleep = frame.organisms().all(|r| !r.lifecycle.is_alive() || r.body.sleeping)
            && live.is_none_or(|w| {
                w.organism_registry().iter().all(|r| !r.lifecycle().is_alive() || r.biochemistry().body.sleeping)
            });
        let text = match (asleep, paused) {
            (true, true) => "Everyone is asleep. Resume time to let them wake.",
            (true, false) => "Everyone is asleep. Wait for one to wake.",
            _ => "That creature was asleep.",
        };
        (text.to_owned(), None)
    };
    let mut dock = world.resource_mut::<State>();
    dock.notice.asleep = Some(AwakeMiss { offered, ..miss });
    if dock.notice.text.as_ref() != text {
        dock.notice.text = text.into();
    }
    offered
}

// ---------------------------------------------------------------------------
// Orchard harvest watcher (gpu-runtime)
// ---------------------------------------------------------------------------

const HARVEST_DRAG: &str = "Pear picked. Click near a creature or click the satchel to store it.";

#[derive(Clone, Copy)]
pub(super) struct HarvestWatch {
    bed: VoxelTileCoord,
    pear: WorldEntityId,
    at: Vec3f,
    recipient: Option<Actor>,
    offering: bool,
}

impl HarvestWatch {
    fn eligible(self, live: &HeadlessWorld) -> bool {
        let Some((id, organism)) = self.recipient else { return false };
        live.entity(id).is_some_and(|o| o.organism_id == Some(organism))
            && live.entity(self.pear).is_some_and(|o| o.position == self.at)
            && live.orchard_offering(id) == Some(self.pear)
            && harvest_tile(live, id).is_some()
    }
    fn selected(self, selected: Option<StableVoxelObjectRef>) -> bool {
        selected.is_some_and(|s| s.kind == StableVoxelRefKind::Creature && s.stable_id == self.recipient.map(|r| r.0))
    }
    fn visible(self, world: &World) -> bool {
        let dock = world.resource::<State>();
        dock.notice.seconds > 0.
            && dock.last_gift == Some(self.pear)
            && !dock.picker_open()
            && !dock.garden_armed
            && !dock.tools_suspended
            && hints_env_ready(world, false)
            && world.get_resource::<PresentationFrames>().and_then(|f| f.current.object(self.pear)).is_some_and(|p| {
                p.kind == WorldObjectKind::Food && !p.consumed && p.carried_by.is_none() && p.position == self.at
            })
    }
    fn target(self, world: &World) -> Option<Control> {
        let (id, organism) = self.recipient?;
        let frame = &world.get_resource::<PresentationFrames>()?.current;
        living_row(frame, (id, organism)).map(|_| Control::FindRecipient(self.pear, id, organism))
    }
}

impl State {
    pub(in crate::production_voxel_renderer) fn pear_picked(
        &mut self,
        live: &HeadlessWorld,
        bed: VoxelTileCoord,
        pear: WorldEntityId,
    ) {
        self.last_gift = Some(pear);
        self.notice.show(HARVEST_DRAG);
        let Some(at) = live.entity(pear).map(|p| p.position) else { return };
        let recipient = live
            .organism_registry()
            .iter()
            .filter_map(|r| {
                let id = r.world_entity_id();
                if live.orchard_offering(id) != Some(pear) || harvest_tile(live, id).is_none() {
                    return None;
                }
                let p = live.entity(id)?.position;
                let dz = if live.terrain().is_some() { p.z - at.z } else { p.y - at.y };
                Some(((p.x - at.x).hypot(dz), id, r.organism_id()))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.raw().cmp(&b.1.raw())))
            .map(|(_, id, org)| (id, org));
        if recipient.is_some() {
            self.notice.text = "Pear picked. Find a nearby creature or right-click the pear.".into();
        }
        self.notice.harvest = Some(HarvestWatch { bed, pear, at, recipient, offering: false });
        self.notice.seconds = 8.;
    }

    pub(in crate::production_voxel_renderer) fn recipient_ready(
        world: &World,
        live: &HeadlessWorld,
        control: Control,
    ) -> bool {
        let Some(h) = world.resource::<State>().notice.harvest else { return false };
        !h.offering
            && orchard::soil_tile(world.resource::<VoxelSelection>().selected) == Some(h.bed)
            && h.visible(world)
            && h.target(world) == Some(control)
            && live.player_held_object().is_none()
            && h.eligible(live)
            && !world.get_resource::<ButtonInput<KeyCode>>().is_some_and(|k| k.get_just_pressed().next().is_some())
    }

    pub(in crate::production_voxel_renderer) fn stale_pear_offer(
        &self,
        live: &HeadlessWorld,
        selected: Option<StableVoxelObjectRef>,
    ) -> bool {
        self.notice
            .harvest
            .is_some_and(|h| h.offering && self.notice.seconds > 0. && (!h.selected(selected) || !h.eligible(live)))
    }
}

pub(super) fn sync_harvest(world: &mut World, hidden: bool) -> Option<Control> {
    let h = world.resource::<State>().notice.harvest?;
    let live = world.get_non_send::<BrainRuntime>().map(|r| r.runtime.world());
    let selected = world.resource::<VoxelSelection>().selected;
    let active = !hidden && h.visible(world) && !live.is_some_and(|w| w.player_held_object().is_some());
    let target = h
        .target(world)
        .filter(|_| active && live.is_none_or(|w| h.eligible(w)))
        .filter(|&c| status_hud::recipient_tile(world, c).is_some());
    if active && !h.offering && orchard::soil_tile(selected) == Some(h.bed) {
        if target.is_none() && h.recipient.is_some() {
            let mut dock = world.resource_mut::<State>();
            dock.notice.text = HARVEST_DRAG.into();
            dock.notice.harvest = Some(HarvestWatch { recipient: None, ..h });
        }
        return target;
    }
    let mut dock = world.resource_mut::<State>();
    if target.is_some() && h.selected(selected) {
        if !h.offering {
            dock.notice.show("Click the pear beside the satchel to offer it to this creature.");
            dock.notice.harvest = Some(HarvestWatch { offering: true, ..h });
        }
    } else {
        dock.notice.harvest = None;
        dock.notice.seconds = 0.;
    }
    None
}

// ---------------------------------------------------------------------------
// Speech hearing watcher (gpu-runtime)
// ---------------------------------------------------------------------------

type Emission = (u64, Vec3f);

#[derive(Default)]
pub(super) struct HearingWatch {
    seen: Option<Emission>,
    checked: Option<u64>,
    caption: Option<Speech>,
}

enum Speech {
    Waiting { through: u64 },
    Spoken,
    Heard { listeners: Vec<Actor>, next: usize },
}

impl HearingWatch {
    pub(super) fn button_label(&self) -> &'static str {
        if matches!(self.caption, Some(Speech::Heard { next, .. }) if next > 0) {
            "Next listener"
        } else {
            "Find listener"
        }
    }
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
        let h = &self.notice.hearing;
        let Some(Speech::Heard { listeners, next }) = h.caption.as_ref() else { return None };
        let who = *listeners.get(*next)?;
        if self.notice.seconds <= 0.
            || self.picker_open()
            || self.garden_armed
            || spoken != h.seen
            || frame.authoritative_world_tick.raw() < h.checked?
        {
            return None;
        }
        living_row(frame, who)?;
        Some(Control::FindListener(who.0, who.1, spoken?.0))
    }

    pub(in crate::production_voxel_renderer) fn visited_listener(&mut self, frame: &LiveBrainPresentationFrame) {
        let fb = &mut self.notice;
        let Some(Speech::Heard { listeners, next }) = &mut fb.hearing.caption else { return };
        let Some(name) = listeners.get(*next).and_then(|&w| living_row(frame, w)).map(|r| r.object.label.as_str())
        else {
            return;
        };
        *next += 1;
        while let Some(&who) = listeners.get(*next) {
            if let Some(next_name) = living_row(frame, who).map(|r| r.object.label.as_str()) {
                fb.text = format!("Found {name}. Next is {next_name}.").into();
                fb.seconds = 4.5;
                return;
            }
            *next += 1;
        }
        fb.hearing.caption = Some(Speech::Spoken);
        fb.text = format!("Found {name}.").into();
        fb.seconds = 3.;
    }

    pub(in crate::production_voxel_renderer) fn active_listener(&self, world: &World) -> Option<Control> {
        let control = self.confirmed_listener(
            &world.get_resource::<PresentationFrames>()?.current,
            world.get_resource::<ConversationLineageUi>()?.last_player_emission,
        )?;
        hints_env_ready(world, false).then_some(control)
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

fn beyond_ring(frame: &LiveBrainPresentationFrame, source: Vec3f) -> bool {
    let source = Vec3::from_array(source.to_array());
    let mut saw_body = false;
    for row in frame.organisms().filter(|r| status_hud::valid_row(r.world_entity_id, r.organism_id, r)) {
        let Some(body) = frame.object(row.world_entity_id) else { return false };
        if body.consumed || body.organism_id != Some(row.organism_id) || body.position != row.object.position {
            return false;
        }
        let d = source.distance(Vec3::from_array(body.position.to_array()));
        if !d.is_finite() || d < alife_world::DEFAULT_SPEECH_HEARING_RADIUS {
            return false;
        }
        saw_body = true;
    }
    saw_body
}

pub(super) fn sync_hearing(world: &mut World) {
    let spoken = world.get_resource::<ConversationLineageUi>().and_then(|s| s.last_player_emission);
    let h = &world.resource::<State>().notice.hearing;
    if h.seen == spoken && h.caption.is_none() {
        let tick = world.get_resource::<PresentationFrames>().map(|f| f.current.authoritative_world_tick.raw());
        if h.checked != tick {
            world.resource_mut::<State>().notice.hearing.checked = tick;
        }
        return;
    }
    world.resource_scope(|world, mut dock: Mut<State>| {
        let Some(frame) = world.get_resource::<PresentationFrames>() else {
            if dock.notice.hearing.caption.take().is_some() {
                dock.notice.seconds = 0.;
            }
            dock.notice.hearing = HearingWatch { seen: spoken, ..Default::default() };
            return;
        };
        let frame = &frame.current;
        let tick = frame.authoritative_world_tick.raw();
        let fb = &mut dock.notice;
        let previous = fb.hearing.checked.replace(tick).unwrap_or(tick);
        let Some(emission) = spoken.filter(|_| tick >= previous) else {
            if fb.hearing.caption.take().is_some() {
                fb.seconds = 0.;
            }
            fb.hearing.seen = spoken;
            return;
        };
        if fb.hearing.seen != spoken {
            let (hint, paused) = if beyond_ring(frame, emission.1) {
                ("Words spoken. Try a spot closer to a creature.", "Words spoken. Try a closer spot, then resume.")
            } else {
                ("Words spoken. The ring shows how far sound travels.", "Words spoken. Resume to see who hears you.")
            };
            fb.show(hint);
            fb.when_paused = Some(paused.into());
            fb.hearing.seen = spoken;
            fb.hearing.caption =
                Some(Speech::Waiting { through: tick.saturating_add(alife_world::DEFAULT_UTTERANCE_LIFETIME_TICKS) });
        }
        match &fb.hearing.caption {
            Some(Speech::Spoken | Speech::Heard { .. }) if fb.seconds <= 0. => fb.hearing.dismiss(),
            Some(Speech::Heard { listeners, next })
                if listeners.get(*next).and_then(|&w| living_row(frame, w)).is_none() =>
            {
                fb.hearing.dismiss();
                fb.seconds = 0.;
            }
            Some(Speech::Waiting { through }) if tick > previous => {
                let through = *through;
                let from = previous.max(tick.saturating_sub(12));
                if from <= through {
                    let Some(owner) = world
                        .get_non_send::<BrainRuntime>()
                        .filter(|o| o.runtime.world().tick() == frame.authoritative_world_tick)
                    else {
                        fb.hearing.checked = Some(previous);
                        return;
                    };
                    let selected = world
                        .get_resource::<VoxelSelection>()
                        .and_then(|s| s.selected)
                        .filter(|s| s.kind == StableVoxelRefKind::Creature)
                        .and_then(|s| s.stable_id);
                    let mut heard: Vec<_> = recent_sealed_patches(&owner.runtime, from)
                        .filter_map(|patch| {
                            let (before, after) = (patch.header().world_tick.raw(), patch.outcome().outcome_tick);
                            if !(from..=through.min(tick - 1)).contains(&before)
                                || after.raw() <= before
                                || after > frame.authoritative_world_tick
                            {
                                return None;
                            }
                            let org = patch.header().organism_id;
                            if !patch
                                .pre_action()
                                .sensory()
                                .language_context
                                .heard_tokens
                                .iter()
                                .flatten()
                                .any(|t| matches_player(t, emission, org))
                            {
                                return None;
                            }
                            let body = owner
                                .runtime
                                .world()
                                .organism_registry()
                                .get(org)
                                .filter(|b| b.lifecycle().is_alive())?;
                            let who = (body.world_entity_id(), org);
                            living_row(frame, who).map(|_| who)
                        })
                        .collect();
                    heard.sort_unstable_by_key(|(id, _)| (Some(*id) != selected, id.raw()));
                    heard.dedup();
                    if let Some(name) =
                        heard.first().and_then(|&w| living_row(frame, w)).map(|r| r.object.label.as_str())
                    {
                        let caption = match heard.len() - 1 {
                            0 => format!("{name} heard you."),
                            1 => format!("{name} and one other heard you."),
                            n => format!("{name} and {n} others heard you."),
                        };
                        fb.show(caption);
                        fb.hearing.caption = Some(Speech::Heard { listeners: heard, next: 0 });
                        return;
                    }
                }
                if tick > through {
                    fb.hearing.caption = Some(Speech::Spoken);
                    fb.when_paused = None;
                }
            }
            _ => {}
        }
    });
}

// ---------------------------------------------------------------------------
// Lead destination marker & stall watcher (gpu-runtime)
// ---------------------------------------------------------------------------

#[derive(Component)]
struct LeadTarget;

const LEAD_RADIUS: f32 = 15.;

pub(super) fn spawn_lead(world: &mut World) {
    let ring = world
        .spawn((
            LeadTarget,
            Name::new("Lead destination"),
            Node {
                position_type: PositionType::Absolute,
                left: px(0.),
                top: px(0.),
                width: px(2. * LEAD_RADIUS),
                height: px(2. * LEAD_RADIUS),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..skin::border(3., LEAD_RADIUS)
            },
            BorderColor::all(skin::INK),
            BoxShadow::new(skin::PANEL, px(0), px(0), px(2), px(1)),
            GlobalZIndex(24),
            Visibility::Hidden,
            skin::decoration(),
        ))
        .id();
    world.spawn((
        Node { width: px(9.), height: px(9.), ..skin::border(2., 5.) },
        BorderColor::all(skin::PANEL),
        BackgroundColor(skin::AMBER),
        ChildOf(ring),
        skin::decoration(),
    ));
}

#[derive(Clone, Copy, PartialEq)]
struct LeadAim {
    window: Entity,
    viewport: Rect,
    cursor: Vec2,
    center: Vec2,
    goal: Vec2,
}

#[derive(Clone, Copy)]
pub(super) struct LeadSample {
    id: WorldEntityId,
    organism: OrganismId,
    key: alife_world::PhysicalTrackingKey,
    tick: u64,
    feet: Vec3f,
    yaw: f32,
    aim: LeadAim,
    blocked: bool,
}

impl LeadSample {
    fn unchanged(&self, body: &alife_world::WorldObject, tick: u64, aim: LeadAim) -> bool {
        self.id == body.id
            && Some(self.organism) == body.organism_id
            && self.key == body.tracking_key
            && body.kind == WorldObjectKind::Agent
            && !body.consumed
            && body.carried_by.is_none()
            && self.aim == aim
            && tick >= self.tick
            && self.feet == body.position
            && self.yaw == body.body_yaw
    }
}

pub(super) fn sync_lead(world: &mut World, hidden: bool, paused: bool) -> (bool, bool) {
    let held = if hidden {
        None
    } else {
        (|| -> Option<(WorldEntityId, Option<LeadAim>)> {
            let id = world.get_resource::<god_hand::HandInteraction>()?.leading?;
            let buttons = world.get_resource::<ButtonInput<MouseButton>>()?;
            if !buttons.pressed(MouseButton::Right)
                || buttons.pressed(MouseButton::Left)
                || buttons.just_released(MouseButton::Right)
                || world.resource::<State>().captured
                || !ordinary_world_input(world)
            {
                return None;
            }
            let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<VoxelCamera>>();
            let (window, win) = world.query_filtered::<(Entity, &Window), With<PrimaryWindow>>().single(world).ok()?;
            let camera = cameras.single(world).ok();
            let viewport = camera_navigation::game_viewport(win, camera.map(|(c, _)| c));
            let cursor = camera_navigation::viewport_cursor(win, viewport)?;
            let aim = camera.and_then(|(c, pose)| {
                let ground = world.resource::<god_hand::HandInteraction>().lead_ground(Some(cursor))?;
                let center = c.world_to_viewport(pose, ground).ok()?;
                let scale = world.get_resource::<bevy::ui::UiScale>().map_or(1., |s| s.0);
                viewport.contains(center).then_some(LeadAim {
                    window,
                    viewport,
                    cursor,
                    center: center / scale,
                    goal: ground.xz(),
                })
            });
            Some((id, aim))
        })()
    };
    let (next, sleeping) = held.filter(|_| !paused).map_or((None, false), |(id, aim)| {
        let live = world.get_non_send::<BrainRuntime>().map(|r| r.runtime.world());
        let last = world.resource::<State>().notice.lead.filter(|_| {
            !world.get_resource::<ButtonInput<MouseButton>>().is_some_and(|b| b.just_pressed(MouseButton::Right))
        });
        if let Some(s) = live {
            if s.led_creature() != Some(id) {
                return (None, false);
            }
        } else if !world.get_resource::<BrainAuthority>().is_some_and(|a| a.telemetry.authoritative) {
            return (None, false);
        }
        let frame = world.get_resource::<PresentationFrames>().map(|f| &f.current);
        let next = aim.and_then(|aim| {
            if let Some(scene) = live {
                let body = scene.entity(scene.led_creature()?)?;
                let organism = body.organism_id?;
                let feet = body.position;
                if (aim.goal - Vec2::new(feet.x, feet.z)).length() <= 0.2 {
                    return None;
                }
                let tick = scene.tick().raw();
                let blocked = last.is_some_and(|s| {
                    s.unchanged(body, tick, aim)
                        && (tick == s.tick || scene.lead_step_blocked(Vec3f::new(aim.goal.x, feet.y, aim.goal.y)))
                });
                return Some(LeadSample {
                    id: body.id,
                    organism,
                    key: body.tracking_key,
                    tick,
                    feet,
                    yaw: body.body_yaw,
                    aim,
                    blocked,
                });
            }
            let frame = frame?;
            let body = frame.object(id)?;
            if frame.organism(id).is_some_and(|r| !status_hud::valid_row(id, r.organism_id, r)) {
                return None;
            }
            last.filter(|s| s.unchanged(body, frame.authoritative_world_tick.raw(), aim))
        });
        let sleeping = frame.is_some_and(|f| {
            let Some(row) = f.organism(id) else { return false };
            row.body.sleeping
                && f.object(id) == Some(&row.object)
                && agent_matches_live(row, live)
                && live.is_none_or(|s| {
                    s.tick() == f.authoritative_world_tick
                        && s.entity(id).is_some_and(|b| b.tracking_key == row.object.tracking_key)
                })
        });
        (next, sleeping)
    });
    world.resource_mut::<State>().notice.lead = next;
    let stalled = next.is_some_and(|s| s.blocked);
    let center = held.and_then(|(_, aim)| aim.map(|a| a.center));
    for (mut t, mut vis, mut border) in world
        .query_filtered::<(&mut UiTransform, &mut Visibility, &mut BorderColor), With<LeadTarget>>()
        .iter_mut(world)
    {
        if let Some(c) = center {
            let p = c - Vec2::splat(LEAD_RADIUS);
            t.set_if_neq(UiTransform::from_translation(bevy::ui::Val2::px(p.x, p.y)));
            border.set_if_neq(BorderColor::all(if stalled { skin::CORAL } else { skin::INK }));
            vis.set_if_neq(Visibility::Inherited);
        } else {
            vis.set_if_neq(Visibility::Hidden);
        }
    }
    (stalled, sleeping)
}
