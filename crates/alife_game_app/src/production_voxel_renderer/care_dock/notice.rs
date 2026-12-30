//! Short care captions. A request, a placement and a response are different events.
use super::*;
#[cfg(feature = "gpu-runtime")]
use status_hud::Control;

#[cfg(feature = "gpu-runtime")]
mod awake;
mod bites;
#[cfg(feature = "gpu-runtime")]
mod harvest;
#[cfg(feature = "gpu-runtime")]
mod hearing;
#[cfg(feature = "gpu-runtime")]
mod lead;

#[derive(Component)]
struct Banner {
    interaction: bool,
}
#[derive(Component)]
pub(super) struct Caption;

#[derive(Default, PartialEq, Eq)]
enum Intro {
    #[default]
    New,
    Find,
    #[cfg(feature = "production-voxel-frontend")]
    Newborn(WorldEntityId, OrganismId, Welcome),
    Done,
}

#[cfg(feature = "production-voxel-frontend")]
#[derive(PartialEq, Eq)]
enum Welcome {
    Arrived,
    Found,
    Named,
}

// A cursor can target a different resident from the one on the portrait.
// Remember the animal and the tick of the actual request. A previous receipt
// on that animal must never count as a new response, especially while paused.
#[derive(Clone, Copy)]
pub(super) struct AwaitingCare {
    id: WorldEntityId,
    organism: OrganismId,
    sent_tick: u64,
}

// Orchard offers have their own receipt and must not update the basket button.
#[cfg(feature = "gpu-runtime")]
#[derive(Clone, Copy)]
enum FoodSource {
    Basket,
    Pear,
}

#[cfg(feature = "gpu-runtime")]
#[derive(Clone, Copy)]
struct SleepingOffer {
    source: FoodSource,
    recipient: AwaitingCare,
    food: alife_world::PhysicalTrackingKey,
    body: alife_world::PhysicalTrackingKey,
}

#[cfg(feature = "gpu-runtime")]
impl SleepingOffer {
    fn new(
        source: FoodSource,
        gift: WorldEntityId,
        id: WorldEntityId,
        selected: Option<StableVoxelObjectRef>,
        frame: &LiveBrainPresentationFrame,
    ) -> Option<Self> {
        let food = frame.object(gift).filter(|o| o.kind == WorldObjectKind::Food)?;
        let row = frame.organism(id)?;
        let organism = row.organism_id;
        let sent_tick = frame.authoritative_world_tick.raw();
        (selected.is_some_and(|s| s.kind == StableVoxelRefKind::Creature && s.stable_id == Some(id))
            && status_hud::valid_row(id, organism, row)
            && row.body.sleeping)
            .then_some(Self {
                source,
                recipient: AwaitingCare { id, organism, sent_tick },
                food: food.tracking_key,
                body: row.object.tracking_key,
            })
    }

    fn current(self, world: &World) -> bool {
        let dock = world.resource::<State>();
        let AwaitingCare { id, organism, sent_tick } = self.recipient;
        let selected = world.resource::<Fvr03ProductionVoxelSelectionResource>().selected;
        let Some(gift) = dock.active_offer(world) else { return false };
        let frame = &world.resource::<LiveBrainPresentationFrameResource>().current;
        let Some(row) = frame.organism(id) else { return false };
        selected.is_some_and(|s| s.kind == StableVoxelRefKind::Creature && s.stable_id == Some(id))
            && (matches!(self.source, FoodSource::Pear)
                || dock.evidence[Action::Food.index()] == Evidence::Placed(gift))
            && frame.authoritative_world_tick.raw() >= sent_tick
            && frame.object(gift).is_some_and(|o| {
                o.kind == WorldObjectKind::Food && o.tracking_key == self.food && o.carried_by.is_none()
            })
            && status_hud::valid_row(id, organism, row)
            && row.body.sleeping
            && row.object.tracking_key == self.body
            && row.object.carried_by.is_none()
            && frame.object(id) == Some(&row.object)
            && world.get_non_send::<ProductionGpuBrainRuntimeResource>().is_none_or(|r| {
                let live = r.runtime.world();
                live.tick() == frame.authoritative_world_tick
                    && live.entity(gift) == frame.object(gift)
                    && live.entity(id) == Some(&row.object)
                    && live.organism_registry().get(organism).is_some_and(|body| {
                        body.world_entity_id() == id && body.lifecycle().is_alive() && body.biochemistry().body.sleeping
                    })
            })
    }
}

impl State {
    #[cfg(feature = "production-voxel-frontend")]
    pub(in super::super) fn welcome_newborn(&mut self, id: WorldEntityId, child: OrganismId) {
        self.notice.show("Your newborn has arrived. Click the portrait to find it or the name to rename it.");
        self.notice.intro = Intro::Newborn(id, child, Welcome::Arrived);
        self.notice.seconds = 14.;
    }

    #[cfg(feature = "production-voxel-frontend")]
    pub(crate) fn newborn_named(&mut self, id: WorldEntityId, child: OrganismId, name: &str) {
        let feedback = &mut self.notice;
        // Only advance the current welcome. A newer notice or expiry ends it.
        if feedback.seconds <= 0.
            || !matches!(feedback.intro, Intro::Newborn(body, organism, _) if (body, organism) == (id, child))
        {
            return;
        }
        let result = format!("You named your newborn {name}.");
        let pet = "the left mouse button and rub side to side to pet.";
        feedback.show(format!("{result} Hold {pet}"));
        feedback.when_paused = Some(format!("{result} Resume, then hold {pet}").into());
        feedback.intro = Intro::Newborn(id, child, Welcome::Named);
        feedback.seconds = 8.;
    }

    #[cfg(feature = "gpu-runtime")]
    pub(in super::super) fn bed_notice(&mut self, tile: VoxelTileCoord, cue: orchard::BedCue) {
        // The garden publishes the current action beside the icon each frame.
        self.notice.show("");
        self.notice.bed = Some((tile, cue));
    }

    #[cfg(feature = "gpu-runtime")]
    pub(in super::super) fn watch_food(&mut self, id: WorldEntityId, world: &alife_world::HeadlessWorld) {
        // Looking through the fieldglass may resolve a saved harvest before
        // the Hand has offered anything this session. Start observing now.
        self.last_gift = Some(id);
        self.notice.bites = bites::Watch::watching(id, world);
    }

    #[cfg(feature = "gpu-runtime")]
    pub(in super::super) fn produce_set_down(
        &mut self,
        world: &alife_world::HeadlessWorld,
        id: WorldEntityId,
        key: alife_world::PhysicalTrackingKey,
        from: Vec2,
    ) {
        use alife_world::{FoodStage, FoodVariety};
        let Some(item) = world.entity(id) else { return };
        if !item.is_gathered_produce()
            || item.tracking_key != key
            || item.consumed
            || item.carried_by.is_some()
            || item.hazard_pain != 0.
            || world.player_held_object().is_some()
            || Vec2::new(item.position.x, item.position.z) == from
        {
            return;
        }
        let Some(food) = world.island_food(id) else { return };
        if !matches!(food.stage, FoodStage::Fresh | FoodStage::Aging)
            || food.bites_left == 0
            || matches!(food.variety, FoodVariety::VenomPuffShroom | FoodVariety::SpoiledFood)
        {
            return;
        }
        let name = food_name(food.variety);
        self.notice.show(format!("{name} set down. Watch for a bite."));
        self.notice.when_paused = Some(format!("{name} set down. Resume to watch.").into());
        let label = if food.variety == FoodVariety::HearthAcorn { "Find acorn" } else { "Find food" };
        self.notice.offer = Some((id, label));
        self.notice.crop_key = Some(key);
        self.watch_food(id, world);
    }

    #[cfg(feature = "gpu-runtime")]
    pub(in super::super) fn pear_offered_to(
        &mut self,
        pear: WorldEntityId,
        recipient: WorldEntityId,
        world: &alife_world::HeadlessWorld,
        frame: &LiveBrainPresentationFrame,
    ) {
        self.pear_offered(pear, world);
        if frame.authoritative_world_tick == world.tick() {
            self.notice.sleeping_offer = SleepingOffer::new(FoodSource::Pear, pear, recipient, self.selected, frame);
        }
    }

    #[cfg(feature = "gpu-runtime")]
    pub(in super::super) fn pear_offered(&mut self, id: WorldEntityId, world: &alife_world::HeadlessWorld) {
        self.notice.show("Pear placed nearby. Watch for a bite.");
        self.notice.when_paused = Some("Pear placed nearby. Resume to see if anyone eats.".into());
        self.notice.offer = Some((id, "Find pear"));
        self.watch_food(id, world);
    }

    #[cfg(feature = "gpu-runtime")]
    pub(in super::super) fn active_offer(&self, world: &World) -> Option<WorldEntityId> {
        let (id, _) = self.notice.offer?;
        if self.notice.seconds <= 0. || self.last_gift != Some(id) || self.drawer.open || self.feed_open {
            return None;
        }
        let item = world.get_resource::<LiveBrainPresentationFrameResource>()?.current.object(id)?;
        // The worker can own the runtime between input edges. Keep using
        // the published object, and check the live one as well when present.
        if let Some(key) = self.notice.crop_key {
            if item.kind != WorldObjectKind::Food
                || item.tracking_key != key
                || item.hazard_pain != 0.
                || world.get_non_send::<ProductionGpuBrainRuntimeResource>().is_some_and(|r| {
                    let live = r.runtime.world();
                    live.entity(id) != Some(item) || live.player_held_object() == Some(id)
                })
            {
                return None;
            }
        }
        (id.is_valid()
            && item.id == id
            && matches!(item.kind, WorldObjectKind::Food | WorldObjectKind::Ball | WorldObjectKind::ActivityToy)
            && !item.consumed)
            .then_some(id)
    }

    #[cfg(any(feature = "gpu-runtime", test))]
    pub(in super::super) fn record_targeted(
        &mut self,
        action: Action,
        evidence: Evidence,
        target: Option<StableVoxelObjectRef>,
        frame: &LiveBrainPresentationFrame,
    ) {
        self.record(action, evidence);
        if let (Action::Food, Evidence::Placed(gift)) = (action, evidence) {
            let sent_tick = frame.authoritative_world_tick.raw();
            self.notice.bites = bites::Watch::starting_at(gift, sent_tick);
            #[cfg(feature = "gpu-runtime")]
            if let Some(id) = target.filter(|t| t.kind == StableVoxelRefKind::Creature).and_then(|t| t.stable_id) {
                self.notice.sleeping_offer = SleepingOffer::new(FoodSource::Basket, gift, id, self.selected, frame);
            }
        }
        if !matches!(evidence, Evidence::Queued | Evidence::Asleep) {
            return;
        }
        let Some(id) = target.and_then(|t| t.stable_id) else { return };
        let Some(organism) = frame.object(id).and_then(|o| o.organism_id) else { return };
        let request = AwaitingCare { id, organism, sent_tick: frame.authoritative_world_tick.raw() };
        if evidence == Evidence::Queued {
            self.awaiting_care[action.index()] = Some(request);
        }
        #[cfg(feature = "gpu-runtime")]
        if evidence == Evidence::Asleep
            && matches!(action, Action::Pet | Action::Praise)
            && target.is_some_and(|t| t.kind == StableVoxelRefKind::Creature)
        {
            // Repeated attempts while paused can have the same tick and body.
            self.notice.attempt = self.notice.attempt.wrapping_add(1);
            self.notice.asleep = Some(awake::Miss { action, request, offered: None });
        }
    }

    fn confirm_care(&mut self, frame: &LiveBrainPresentationFrame) {
        use alife_world::{PlayerCareKind, PresentationEvidence};
        let tick = frame.authoritative_world_tick.raw();
        for action in ACTIONS {
            let index = action.index();
            let Some(request) = self.awaiting_care[index] else { continue };
            if tick == request.sent_tick {
                continue;
            }
            self.awaiting_care[index] = None;
            self.evidence[index] = Evidence::None;
            let Some(row) = frame.organism(request.id) else { continue };
            if !status_hud::valid_row(request.id, request.organism, row) {
                continue;
            }
            let PresentationEvidence::Observed { value: receipt, .. } = &row.last_player_care else { continue };
            let (kind, response) = match action {
                Action::Pet => (PlayerCareKind::Pet, "felt your touch"),
                Action::Praise => (PlayerCareKind::Praise, "heard your praise"),
                Action::Scold => (PlayerCareKind::Scold, "heard you scold"),
                Action::Slap => (PlayerCareKind::Slap, "felt the slap"),
                _ => continue,
            };
            if receipt.applied_tick.raw() <= request.sent_tick
                || receipt.applied_tick.raw() > tick
                || !receipt.kinds.contains(kind)
            {
                continue;
            }
            self.evidence[index] = Evidence::Received;
            if self.notice.confirming == Some(action) {
                let next = if action == Action::Pet && !self.notice.suggested_food {
                    self.notice.suggested_food = true;
                    " Use the apple to offer food."
                } else {
                    ""
                };
                self.notice.show(format!("{} {response}.{next}", row.object.label));
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Feedback {
    confirming: Option<Action>,
    #[cfg(feature = "gpu-runtime")]
    offer: Option<(WorldEntityId, &'static str)>,
    #[cfg(feature = "gpu-runtime")]
    crop_key: Option<alife_world::PhysicalTrackingKey>,
    #[cfg(feature = "gpu-runtime")]
    sleeping_offer: Option<SleepingOffer>,
    #[cfg(feature = "gpu-runtime")]
    inspection: Option<(WorldEntityId, alife_world::PhysicalTrackingKey)>,
    #[cfg(feature = "gpu-runtime")]
    bed: Option<(VoxelTileCoord, orchard::BedCue)>,
    suggested_food: bool,
    text: std::sync::Arc<str>,
    when_paused: Option<std::sync::Arc<str>>,
    bites: bites::Watch,
    seconds: f32,
    covered: bool,
    intro: Intro,
    #[cfg(feature = "gpu-runtime")]
    asleep: Option<awake::Miss>,
    #[cfg(feature = "gpu-runtime")]
    attempt: u64,
    #[cfg(feature = "gpu-runtime")]
    harvest: Option<harvest::Harvest>,
    #[cfg(feature = "gpu-runtime")]
    hearing: hearing::Hearing,
    #[cfg(feature = "gpu-runtime")]
    lead: Option<lead::Sample>,
}

impl Feedback {
    pub(super) fn show(&mut self, text: impl Into<std::sync::Arc<str>>) {
        self.confirming = None;
        // A newer result owns the banner. Never backfill a bite across it.
        self.bites = bites::Watch::default();
        #[cfg(feature = "gpu-runtime")]
        {
            self.offer = None;
            self.crop_key = None;
            self.sleeping_offer = None;
            self.inspection = None;
            self.bed = None;
            self.asleep = None;
            self.harvest = None;
            self.hearing.dismiss();
        }
        self.text = text.into();
        self.when_paused = None;
        self.seconds = 4.5;
        self.intro = Intro::Done;
    }

    pub(super) fn found(&mut self) {
        if self.seconds <= 0. {
            return;
        }
        match self.intro {
            Intro::Find => self.show("Hold the left button and rub side to side for a second to pet."),
            #[cfg(feature = "production-voxel-frontend")]
            Intro::Newborn(id, child, Welcome::Arrived) => {
                self.show("Click your newborn’s name on the card to rename it.");
                self.intro = Intro::Newborn(id, child, Welcome::Found);
            }
            _ => return,
        }
        self.seconds = 8.;
    }

    pub(super) fn care(&mut self, action: Action, result: Evidence) {
        let msg = match (action, result) {
            (Action::Speech, Evidence::None) => return, // Opening the composer isn't speaking.
            (_, Evidence::Received) => return,          // Confirmed only by the matching body receipt.
            (_, Evidence::Unavailable) => "This action is unavailable right now.",
            (_, Evidence::Asleep) => "The creature was asleep. Try another or wait for it to wake.",
            (Action::Praise | Action::Scold, Evidence::Unnoticed) => "The creature didn’t hear you.",
            (_, Evidence::Unnoticed) => "The creature didn’t feel that touch.",
            (Action::Food, Evidence::Rejected) => "Couldn’t place food. Try a clear patch of ground.",
            (_, Evidence::NoToyAvailable) => "No toy available. Check the satchel or select a loose ball to roll.",
            (_, Evidence::ToyNotPlaced) => "Couldn’t place the toy. Try again when there’s clear ground nearby.",
            (_, Evidence::RollRejected) => "Couldn’t roll that ball. Free your hand and select a loose ball.",
            (_, Evidence::Rejected) => "Couldn’t reach a creature. Select one and try again.",
            (_, Evidence::None) => "Out of reach. Move the hand closer and try again.",
            (Action::Food, Evidence::Placed(_)) => "Food placed. Watch for a bite.",
            (_, Evidence::Placed(_)) => "Ball placed. Shift + right-drag to aim, then release to roll.",
            (_, Evidence::Rolled(_)) => "Ball nudged.",
            (Action::Pet, Evidence::Queued) => "Pet offered.",
            (Action::Praise, Evidence::Queued) => "Praise offered.",
            (Action::Scold, Evidence::Queued) => "Scolding offered.",
            (Action::Slap, Evidence::Queued) => "Slap queued.",
            (_, Evidence::Queued) => "Touch offered.",
        };
        self.show(msg);
        #[cfg(feature = "gpu-runtime")]
        if let Evidence::Placed(id) = result {
            self.offer = Some((id, if action == Action::Food { "Find food" } else { "Find ball" }));
        }
        self.confirming = (result == Evidence::Queued).then_some(action);
        self.when_paused = match (action, result) {
            (Action::Food, Evidence::Placed(_)) => Some("Food placed. Resume to see if anyone eats.".into()),
            (Action::Toy, Evidence::Placed(_)) => {
                Some("Ball placed. Shift + right-drag to aim. Resume to roll.".into())
            }
            (Action::Toy, Evidence::Rolled(_)) => Some("Ball nudged. Resume to see it roll.".into()),
            (_, Evidence::Queued) => Some("Care queued. Resume time to let the creature respond.".into()),
            _ => None,
        };
    }
}

// Name the animal only when a sealed, completed bite identifies this very gift.
// A food mesh disappearing, a grasp or a choice of Eat alone is not a bite.
fn bite(frame: &LiveBrainPresentationFrame, gift: WorldEntityId) -> Option<(&WorldOrganismPresentationRow, bool)> {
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
            // Every bite reports Consumed contact. Only the last releases this food as consumed.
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

pub(super) fn spawn(world: &mut World) {
    #[cfg(feature = "gpu-runtime")]
    lead::spawn(world);
    let banner = world
        .spawn((
            Banner { interaction: false },
            Node {
                position_type: PositionType::Absolute,
                display: Display::None,
                justify_content: JustifyContent::Center,
                ..default()
            },
            GlobalZIndex(58),
            FocusPolicy::Pass,
            bevy::picking::Pickable::IGNORE,
        ))
        .id();
    let mut label = skin::label(Role::Status, "");
    label.set_live(accesskit::Live::Polite);
    label.set_hidden();
    world.spawn((
        Caption,
        Text::default(),
        TextColor(skin::IVORY),
        TextFont::from_font_size(15.),
        TextLayout::justify(Justify::Center),
        label,
        Node { max_width: percent(100.), padding: UiRect::axes(px(15.), px(7.)), ..skin::border(1., 12.) },
        BackgroundColor(skin::PANEL),
        BorderColor::all(skin::BRONZE),
        FocusPolicy::Pass,
        bevy::picking::Pickable::IGNORE,
        ChildOf(banner),
    ));
}

#[cfg(feature = "gpu-runtime")]
#[derive(Component)]
struct FindButton(&'static str);

// Never reuse an AccessKit target across gifts, utterances or care attempts.
#[cfg(feature = "gpu-runtime")]
fn sync_find_button(world: &mut World, find: Option<(Control, &'static str)>) {
    if let Ok((entity, control, label)) = world.query::<(Entity, &Control, &FindButton)>().single(world) {
        if Some((*control, label.0)) == find {
            return;
        }
        world.despawn(entity);
    }
    let Some((control, label)) = find else { return };
    let width = match control {
        Control::FindListener(..) | Control::FindRecipient(..) | Control::FindAwake(..) => 144.,
        _ => 112.,
    };
    let Ok(banner) = world.query_filtered::<Entity, With<Banner>>().single(world) else { return };
    let button = world
        .spawn((
            FindButton(label),
            control,
            UiPointer::None,
            FocusPolicy::Block,
            skin::label(Role::Button, label),
            Node {
                align_self: AlignSelf::Center,
                margin: UiRect { left: px(6.), ..default() },
                ..skin::button(width, 38.)
            },
            BackgroundColor(skin::WELL),
            BorderColor::all(skin::SEAM),
            ChildOf(banner),
        ))
        .id();
    world.spawn((skin::text(label, 15.), ChildOf(button)));
}

// A timed message can wait for the player to finish reading Bio. Instructions
// for a held button cannot. Temporarily make space for the latter without
// toggling the player's Bio preference or losing the selected creature.
pub(in crate::production_voxel_renderer) fn fit_notice(
    world: &mut World,
    size: Vec2,
    card: Option<Rect>,
    bio: &mut Option<Rect>,
) -> Option<Rect> {
    let Ok((banner, info, mut node, mut vis)) =
        world.query::<(Entity, &Banner, &mut Node, &mut Visibility)>().single_mut(world)
    else {
        return None;
    };
    let (Val::Px(edge), Val::Px(top)) = (node.left, node.top) else { return None };
    let active = node.display != Display::None;
    let area = Rect::new(edge, top, size.x - edge, top + 120.);
    let overlaps = |r: &Rect| !r.intersect(area).is_empty();
    let mut left = card.filter(overlaps).map_or(edge, |r| r.max.x + 8.);
    let mut covered = false;
    if let Some(drawer) = bio.filter(overlaps) {
        let beside = left.max(drawer.max.x + 8.);
        if active && area.max.x - beside < 240. {
            if info.interaction {
                *bio = None;
            } else {
                covered = true;
            }
        } else {
            left = beside;
        }
    }
    // Even a narrow window with the drawer closed needs usable Find buttons.
    let column = left > edge && area.max.x - left < 460.;
    let direction = if column { FlexDirection::Column } else { FlexDirection::Row };
    let offset = px(left - edge);
    if node.padding.left != offset || node.flex_direction != direction {
        node.padding.left = offset;
        node.flex_direction = direction;
        node.row_gap = px(if column { 4. } else { 0. });
        node.align_items = AlignItems::Center;
    }
    vis.set_if_neq(if covered { Visibility::Hidden } else { Visibility::Inherited });
    if let Some(mut dock) = world.get_resource_mut::<State>() {
        if dock.notice.covered != covered {
            dock.notice.covered = covered;
        }
    }
    if !active {
        return None;
    }
    // Caption and any Find button share the same visibility and click gate.
    let children = world.get::<Children>(banner)?;
    let labels = [children.first().copied(), children.get(1).copied()];
    for child in labels.into_iter().flatten() {
        let Some(mut label) = world.get_mut::<AccessibilityNode>(child) else { continue };
        if label.is_hidden() != covered {
            if covered {
                label.set_hidden()
            } else {
                label.clear_hidden()
            }
        }
    }
    (!covered).then_some(Rect::new(left, top, area.max.x, area.max.y))
}

pub(super) fn sync(world: &mut World, size: Vec2, hidden: bool) {
    if world.resource::<State>().awaiting_care.iter().any(Option::is_some) {
        world.resource_scope(|world, mut dock: Mut<State>| {
            if let Some(frame) = world.get_resource::<LiveBrainPresentationFrameResource>() {
                dock.confirm_care(&frame.current);
            }
        });
    }
    #[cfg(feature = "gpu-runtime")]
    hearing::sync(world);
    #[cfg(feature = "gpu-runtime")]
    if world.resource::<State>().notice.sleeping_offer.is_some_and(|offer| !offer.current(world)) {
        world.resource_mut::<State>().notice.sleeping_offer = None;
    }
    #[cfg(feature = "production-voxel-frontend")]
    let station_notice = world.query_filtered::<Entity, With<shaper::notice::Notice>>().iter(world).next().is_some();
    // Check even behind the name editor or another overlay. Coming back to
    // the same portrait later must not revive an abandoned welcome.
    #[cfg(feature = "production-voxel-frontend")]
    if let Intro::Newborn(id, child, _) = world.resource::<State>().notice.intro {
        let selected = world.resource::<Fvr03ProductionVoxelSelectionResource>().selected;
        let current = selected.is_some_and(|s| s.kind == StableVoxelRefKind::Creature && s.stable_id == Some(id))
            && world
                .get_resource::<LiveBrainPresentationFrameResource>()
                .and_then(|f| f.current.organism(id))
                .is_some_and(|row| status_hud::valid_row(id, child, row));
        if !current || station_notice || world.resource::<State>().notice.seconds <= 0. {
            let mut dock = world.resource_mut::<State>();
            dock.notice.intro = Intro::Done;
            dock.notice.seconds = 0.;
        }
    }
    // Finding a station tells the player to open it. Retire that hint on
    // entry so it can't reappear behind a Studio result or a newborn.
    if station_open(world) {
        let mut dock = world.resource_mut::<State>();
        dock.notice.intro = Intro::Done;
        dock.notice.seconds = 0.;
        dock.notice.confirming = None;
        #[cfg(feature = "gpu-runtime")]
        dock.notice.hearing.dismiss();
    }
    #[cfg(feature = "production-voxel-frontend")]
    let hidden = hidden || station_notice;
    let ux = world.resource::<Fvr05ProductionUxStateResource>();
    let paused = ux.settings.paused;
    let hidden = hidden
        || ux.show_help
        || world.resource::<State>().drawer.open
        || world.get_resource::<menu::MenuState>().is_some_and(menu::captures_input_state);
    #[cfg(feature = "gpu-runtime")]
    let speech = world.get_resource::<ProductionConversationLineageUiState>();
    #[cfg(feature = "gpu-runtime")]
    let hidden = hidden || speech.is_some_and(|s| s.blocks_world_shortcuts());
    // The ground mark is part of the pointer. Contextual hints control the caption.
    #[cfg(feature = "gpu-runtime")]
    let (stalled, sleeping) = lead::sync(world, hidden, paused);
    #[cfg(not(feature = "gpu-runtime"))]
    let (stalled, sleeping) = (false, false);
    #[cfg(feature = "gpu-runtime")]
    let recipient = harvest::sync(world, hidden);
    #[cfg(feature = "gpu-runtime")]
    let awake = awake::sync(world, hidden, paused);
    let settings = world.get_resource::<settings_runtime::PlayerSettingsState>();
    let live = settings.map(|s| s.live_preview());
    let hidden = hidden || live.is_some_and(|s| !s.gameplay.contextual_hints);
    #[cfg(feature = "gpu-runtime")]
    let ux = world.resource::<Fvr05ProductionUxStateResource>();
    let dock = world.resource::<State>();
    let shown;
    let mut message = "";
    let mut food_move = None;
    let mut interaction = false;
    let resume_lead;
    let inset = live.map_or(0., |l| (100 - l.display.safe_area_percent.clamp(85, 100)) as f32 * 0.005);
    if hidden {
        bites::sync(world, true);
    } else {
        let hand = world.get_resource::<god_hand::HandInteraction>();
        let active = if hand.is_some_and(|h| h.leading.is_some()) {
            Some(if paused {
                use crate::player_settings::GameAction::PlayPause;
                let key = settings.map_or_else(
                    || PlayPause.default_slot().primary.map_or("Unbound", crate::player_settings::BindableKey::label),
                    |s| s.first_key_label(PlayPause),
                );
                if key == "Unbound" {
                    "Paused. Resume to lead. Release the right button to let go."
                } else {
                    resume_lead = format!("Paused. Press {key} to lead. Release the right button to let go.");
                    resume_lead.as_str()
                }
            } else if stalled {
                "Path blocked. Try leading around it."
            } else if sleeping {
                if size.x * (1. - 2. * inset) < 600. {
                    "Guiding a sleeping creature. Release the right button."
                } else {
                    "You're guiding a sleeping creature. Release the right button to let go."
                }
            } else {
                "Release the right button to let go."
            })
        } else if dock.garden_armed {
            Some("Click open soil where the green ring appears. Esc cancels.")
        } else if dock.feed_open {
            Some("Click a food to place it in the teal ring. Or use Left/Right, then Enter. Esc cancels.")
        } else {
            None
        };
        #[cfg(feature = "gpu-runtime")]
        let active = active.or_else(|| {
            let hand = hand?;
            if hand.placement_valid == Some(false) || ux.last_error.is_some() {
                return hand.carry_hint();
            }
            dock.drawer.taken.filter(|(id, _)| hand.held == Some(*id)).map(|(_, tip)| tip).or_else(|| hand.carry_hint())
        });
        if ux.pending_food_move.is_some() {
            use crate::player_settings::GameAction::MoveFood;
            let key = settings.map_or_else(
                || MoveFood.default_slot().primary.map_or("Unbound", crate::player_settings::BindableKey::label),
                |s| s.first_key_label(MoveFood),
            );
            food_move = Some(format!("Click the ground, then press {key} to move food. Esc cancels."));
        }
        let card = live.is_none_or(|s| s.interface.show_creature_panel)
            && world
                .resource::<Fvr03ProductionVoxelSelectionResource>()
                .selected
                .is_some_and(|s| s.kind == StableVoxelRefKind::Creature);
        let toolbar = live.is_none_or(|s| s.interface.show_status_bar && s.interface.show_corner_buttons);
        let first = world
            .get_resource::<LiveBrainPresentationFrameResource>()
            .is_some_and(|f| f.current.authoritative_world_tick.raw() <= 240 && f.current.organisms().next().is_some());
        let dt = world.get_resource::<Time<Real>>().map_or(0., |t| t.delta_secs().min(0.25));
        #[cfg(feature = "gpu-runtime")]
        if dock.notice.offer.is_some() && dock.active_offer(world).is_none() {
            let mut dock = world.resource_mut::<State>();
            dock.notice.offer = None;
            dock.notice.seconds = 0.;
        }
        bites::sync(world, active.is_some() || food_move.is_some());
        let mut dock = world.resource_mut::<State>();
        let feedback = &mut dock.notice;
        if let Some(tip) = active.or(food_move.as_deref()) {
            interaction = true;
            feedback.intro = Intro::Done;
            feedback.confirming = None;
            #[cfg(feature = "gpu-runtime")]
            feedback.hearing.dismiss();
            feedback.seconds = 0.;
            message = tip;
        } else {
            if feedback.intro == Intro::New && first {
                let tip = match (card, toolbar) {
                    (true, true) => "Click the portrait to find your creature. Open ? for the field guide.",
                    (true, false) => "Click the portrait to find your creature. Use the apple to offer food.",
                    _ => "Click a creature to select it. Use the apple to offer food.",
                };
                feedback.show(tip);
                if card {
                    feedback.intro = Intro::Find;
                }
                feedback.seconds = 14.;
            }
            if feedback.seconds > 0. {
                if !feedback.covered {
                    feedback.seconds -= dt;
                }
                shown = feedback.when_paused.as_ref().filter(|_| paused).unwrap_or(&feedback.text).clone();
                message = &shown;
                #[cfg(feature = "gpu-runtime")]
                if let Some(offer) = feedback.sleeping_offer {
                    message = match (offer.source, paused) {
                        (FoodSource::Basket, true) => "Food placed. Your creature is asleep. Resume time.",
                        (FoodSource::Basket, false) => "Food placed. Wait for your creature to wake.",
                        (FoodSource::Pear, true) => "Pear placed nearby. Your creature is asleep. Resume time.",
                        (FoodSource::Pear, false) => "Pear placed nearby. Wait for your creature to wake.",
                    };
                }
                #[cfg(feature = "production-voxel-frontend")]
                if !card && matches!(feedback.intro, Intro::Newborn(_, _, Welcome::Arrived | Welcome::Found)) {
                    message = "Your newborn has arrived.";
                }
            }
        }
    }
    #[cfg(feature = "gpu-runtime")]
    {
        if message.is_empty() && !hidden {
            let dock = world.resource::<State>();
            if let Some((tile, cue)) = dock.notice.bed.filter(|_| dock.notice.seconds > 0.) {
                if orchard::soil_tile(world.resource::<Fvr03ProductionVoxelSelectionResource>().selected) == Some(tile)
                {
                    message = orchard::bed_prompt(world, tile, cue).unwrap_or("");
                } else {
                    world.resource_mut::<State>().notice.bed = None;
                }
            } else if !dock.captured {
                message = orchard::bed_hint(world).unwrap_or("");
            }
        }
        let dock = world.resource::<State>();
        let find = if message.is_empty() || dock.notice.seconds <= 0. {
            None
        } else if let Some(control) = recipient.filter(|_| dock.notice.harvest.is_some()) {
            Some((control, "Find creature"))
        } else if let Some(control) = awake.filter(|_| dock.notice.asleep.is_some()) {
            Some((control, "Find awake"))
        } else if let Some((id, label)) = dock.notice.offer {
            Some((Control::FindOffer(id), label))
        } else {
            dock.active_listener(world).map(|control| (control, dock.notice.hearing.button_label()))
        };
        sync_find_button(world, find);
    }
    // A roll has no care target. Compose it only after resolving the original caption and Find button.
    #[cfg(feature = "gpu-runtime")]
    let roll = toy_play::roll_caption(world, paused, hidden, message);
    #[cfg(feature = "gpu-runtime")]
    let message = roll.as_deref().unwrap_or(message);
    let display = if message.is_empty() { Display::None } else { Display::Flex };
    for (mut banner, mut node) in world.query::<(&mut Banner, &mut Node)>().iter_mut(world) {
        if banner.interaction != interaction {
            banner.interaction = interaction;
        }
        set_display_if_changed(&mut node, display);
        let edge = px(12. + inset * size.x);
        let top = px(68. + inset * size.y);
        if (node.left, node.right, node.top) != (edge, edge, top) {
            node.left = edge;
            node.right = edge;
            node.top = top;
        }
    }
    for (mut value, mut label) in
        world.query_filtered::<(&mut Text, &mut AccessibilityNode), With<Caption>>().iter_mut(world)
    {
        if value.0 != message {
            set_text_if_changed(&mut value, message);
            label.set_label(message);
            if message.is_empty() {
                label.set_hidden();
            } else {
                label.clear_hidden();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caption(w: &mut World) -> String {
        let (text, label) = w.query_filtered::<(&Text, &AccessibilityNode), With<Caption>>().single(w).unwrap();
        assert_eq!(label.is_hidden(), text.0.is_empty());
        text.0.clone()
    }

    #[test]
    fn basket_caption_names_the_landing_ring_until_a_card_commits() {
        for size in [Vec2::new(640., 360.), Vec2::new(1920., 1080.)] {
            let mut app = super::super::tests::layout_app(size);
            let w = app.world_mut();
            w.init_resource::<ButtonInput<MouseButton>>();
            w.insert_resource(creature_grounding::SelectedTerrain(alife_world::island_v2_terrain()));
            w.resource_mut::<State>().feed_open = true;
            for (choice, mut pointer) in w.query::<(&FeedChoice, &mut UiPointer)>().iter_mut(w) {
                if choice.0 == 1 {
                    *pointer = UiPointer::Hovered;
                }
            }
            collect_input(w);
            sync(w, size, false);
            assert_eq!(w.resource::<State>().feed_focus, 1);
            let hint = caption(w);
            assert!(hint.contains("teal ring") && hint.contains("Enter") && hint.contains("Esc"), "{hint}");

            // Press Seed directly after hovering Root. No ground click follows.
            for (choice, mut pointer) in w.query::<(&FeedChoice, &mut UiPointer)>().iter_mut(w) {
                *pointer = if choice.0 == 2 { UiPointer::Pressed } else { UiPointer::None };
            }
            w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
            collect_input(w);
            let mut dock = w.resource_mut::<State>();
            assert!(!dock.feed_open && dock.captured);
            assert_eq!(dock.take_pending(), Some(Action::Food));
            assert_eq!(dock.take_feed_choice(), Some((BASKET[2].1, None)));
            sync(w, size, false);
            assert_eq!(caption(w), "");
        }
    }

    #[test]
    fn stationary_lead_explains_pause_and_keeps_release_discoverable() {
        let size = Vec2::new(1280., 720.);
        let mut app = super::super::tests::layout_app(size);
        let w = app.world_mut();
        w.init_resource::<god_hand::HandInteraction>();
        w.resource_mut::<god_hand::HandInteraction>().leading = Some(WorldEntityId(3));
        w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = true;
        sync(w, size, false);
        let hint = caption(w);
        assert!(hint.contains("Paused") && hint.contains("Space") && hint.contains("let go"), "{hint}");
        w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = false;
        sync(w, size, false);
        assert_eq!(caption(w), "Release the right button to let go.");
        w.resource_mut::<god_hand::HandInteraction>().leading = None;
        sync(w, size, false);
        assert_eq!(caption(w), "");
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn a_bed_caption_yields_to_new_feedback_and_to_a_different_selection() {
        let size = Vec2::new(640., 360.);
        let mut app = super::super::tests::layout_app(size);
        let w = app.world_mut();
        let tile = VoxelTileCoord::new(4, 4);
        w.resource_mut::<State>().bed_notice(tile, orchard::BedCue::Visit);
        sync(w, size, false);
        assert!(w.resource::<State>().notice.bed.is_none());
        w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = Some(orchard::selected_soil(tile));
        w.resource_mut::<State>().bed_notice(tile, orchard::BedCue::Visit);
        w.resource_mut::<State>().garden_note("No space beside this bed.");
        sync(w, size, false);
        assert!(w.resource::<State>().notice.bed.is_none());
        assert_eq!(caption(w), "No space beside this bed.");
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn sleep_hint_follows_the_guided_body_and_yields_to_pause_and_release() {
        use alife_core::BodyEventDelta;
        let mut scene = super::super::tests::authoritative_world();
        let id = scene.entity_id("agent").unwrap();
        let awake = LiveBrainPresentationFrameResource::from_authoritative_world(&scene).unwrap();
        let events = BTreeMap::from([(1, BodyEventDelta { sleep_recovery: 1., ..BodyEventDelta::zero() })]);
        scene.try_advance_tick_with_body_events(&events).unwrap();
        assert!(scene.lead_by_hand(id, Vec3f::new(1., 0., 0.)));
        let size = Vec2::new(1280., 720.);
        let mut app = super::super::tests::layout_app(size);
        let w = app.world_mut();
        let mut telemetry = crate::GpuBrainAuthorityTelemetry::pending("N2048");
        telemetry.authoritative = true;
        w.insert_resource(ProductionGpuBrainAuthorityResource { telemetry });
        w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&scene).unwrap());
        w.init_resource::<god_hand::HandInteraction>();
        w.resource_mut::<god_hand::HandInteraction>().leading = Some(id);
        w.init_resource::<ButtonInput<MouseButton>>();
        w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Right);
        let mut windows = w.query_filtered::<&mut Window, With<PrimaryWindow>>();
        let mut window = windows.single_mut(w).unwrap();
        window.focused = true;
        window.set_cursor_position(Some(size * 0.5));
        for width in [540., 1920.] {
            sync(w, Vec2::new(width, 720.), false);
            let hint = caption(w);
            assert!(hint.is_ascii() && hint.contains("sleeping creature") && hint.contains("Release the right button"));
            assert_eq!(hint.contains("to let go"), width == 1920.);
        }
        w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = true;
        sync(w, size, false);
        assert!(caption(w).contains("Paused") && !caption(w).contains("sleeping"));
        w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = false;
        w.resource_mut::<god_hand::HandInteraction>().leading = scene.entity_id("unregistered");
        sync(w, size, false);
        assert_eq!(caption(w), "Release the right button to let go.");
        w.resource_mut::<god_hand::HandInteraction>().leading = Some(id);
        windows.single_mut(w).unwrap().focused = false;
        sync(w, size, false);
        assert!(!caption(w).contains("sleeping"));
        windows.single_mut(w).unwrap().focused = true;
        windows.single_mut(w).unwrap().set_cursor_position(None);
        sync(w, size, false);
        assert!(!caption(w).contains("sleeping"));
        windows.single_mut(w).unwrap().set_cursor_position(Some(size * 0.5));
        w.resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Right);
        sync(w, size, false);
        assert!(!caption(w).contains("sleeping"));
        w.insert_resource(awake);
        w.resource_mut::<ButtonInput<MouseButton>>().reset_all();
        w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Right);
        sync(w, size, false);
        assert_eq!(caption(w), "Release the right button to let go.");
    }

    #[test]
    fn rolling_guidance_distinguishes_aiming_from_carrying_and_waiting_for_time() {
        let mut feedback = Feedback::default();
        let ball = WorldEntityId(8);
        feedback.care(Action::Toy, Evidence::Placed(ball));
        assert!(feedback.text.contains("Shift + right-drag") && feedback.text.contains("release"));
        assert!(feedback.when_paused.as_deref().unwrap().contains("Resume to roll"));
        feedback.care(Action::Toy, Evidence::Rolled(ball));
        assert!(feedback.when_paused.as_deref().unwrap().contains("Resume to see it roll"));
        feedback.care(Action::Food, Evidence::Placed(WorldEntityId(9)));
        assert!(!feedback.text.contains("roll") && !feedback.when_paused.as_deref().unwrap().contains("roll"));
    }

    #[test]
    fn finding_a_creature_advances_the_first_hint_but_never_overwrites_a_result() {
        let mut feedback = Feedback { intro: Intro::Find, seconds: 8., ..Default::default() };
        feedback.found();
        assert!(feedback.text.contains("rub side to side"));
        feedback.care(Action::Pet, Evidence::Asleep);
        feedback.found();
        assert!(feedback.text.contains("asleep") && feedback.text.contains("Try another"));
        feedback.intro = Intro::Find;
        feedback.seconds = 0.;
        feedback.found();
        assert_eq!(feedback.seconds, 0.);
    }

    #[cfg(feature = "production-voxel-frontend")]
    #[test]
    fn newborn_can_be_named_before_find_and_guidance_tracks_pause_and_selection() {
        let size = Vec2::new(1280., 720.);
        let mut app = super::super::tests::layout_app(size);
        let w = app.world_mut();
        let mut scene = super::super::tests::authoritative_world();
        let id = scene.entity_id("agent").unwrap();
        let child = OrganismId(1);
        let selected = Some(StableVoxelObjectRef {
            kind: StableVoxelRefKind::Creature,
            stable_id: Some(id),
            chunk: VoxelChunkCoord { x: 0, z: 0 },
            tile: Some(VoxelTileCoord::new(4, 7)),
        });
        w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&scene).unwrap());
        w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = selected;
        w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = true;
        w.resource_mut::<State>().welcome_newborn(id, child);
        sync(w, size, false);
        assert!(caption(w).contains("portrait"));
        // The committed label can change without a new presentation tick.
        scene.rename_agent(id, "  Ember  ").unwrap();
        w.resource_mut::<State>().newborn_named(id, child, &scene.entity(id).unwrap().label);
        sync(w, size, false);
        let cue = caption(w);
        assert!(cue.contains("Ember.") && cue.contains("Resume") && !cue.contains("rename"));
        w.resource_mut::<State>().found_creature();
        w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = false;
        sync(w, size, false);
        let cue = caption(w);
        assert!(cue.contains("Ember.") && cue.contains("rub side to side") && !cue.contains("Resume"));
        w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = None;
        sync(w, size, true);
        w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = selected;
        sync(w, size, false);
        assert_eq!(caption(w), "");
    }

    #[cfg(feature = "production-voxel-frontend")]
    #[test]
    fn newborn_followup_requires_the_same_body_and_an_uninterrupted_notice() {
        let mut dock = State::default();
        let (body, child) = (WorldEntityId(7), OrganismId(3));
        dock.welcome_newborn(body, child);
        dock.found_creature();
        let found = dock.notice.text.clone();
        assert!(found.contains("rename") && !found.contains("find"));
        dock.newborn_named(body, OrganismId(4), "Other");
        dock.newborn_named(WorldEntityId(8), child, "Other");
        assert_eq!(dock.notice.text, found);
        dock.notice.seconds = 0.;
        dock.newborn_named(body, child, "Late");
        assert_eq!(dock.notice.seconds, 0.);
        dock.welcome_newborn(body, child);
        dock.record(Action::Pet, Evidence::Asleep);
        dock.found_creature();
        dock.newborn_named(body, child, "Late");
        assert!(dock.notice.text.contains("asleep"));
    }

    #[test]
    fn pending_gestures_wait_for_the_right_body_and_new_tick_without_overwriting_newer_feedback() {
        let mut scene = super::super::tests::authoritative_world();
        let id = scene.entity_id("agent").unwrap();
        let target = StableVoxelObjectRef {
            kind: StableVoxelRefKind::Creature,
            stable_id: Some(id),
            chunk: VoxelChunkCoord { x: 0, z: 0 },
            tile: Some(VoxelTileCoord::new(4, 7)),
        };
        let begin = LiveBrainPresentationFrame::from_authoritative_world(vec![], &scene).unwrap();
        let mut dock = State::default();
        dock.observe_selection(Some(target));
        dock.record_targeted(Action::Pet, Evidence::Queued, Some(target), &begin);
        dock.observe_selection(Some(StableVoxelObjectRef { tile: Some(VoxelTileCoord::new(5, 7)), ..target }));
        dock.confirm_care(&begin);
        assert_eq!(dock.evidence[Action::Pet.index()], Evidence::Queued);
        scene.queue_player_care(OrganismId(1), Vec3f::ZERO, false).unwrap();
        scene.try_advance_tick().unwrap();
        let felt = LiveBrainPresentationFrame::from_authoritative_world(vec![], &scene).unwrap();
        dock.confirm_care(&felt);
        assert_eq!(dock.evidence[Action::Pet.index()], Evidence::Received);
        assert_eq!(&*dock.notice.text, "agent felt your touch. Use the apple to offer food.");
        dock.record_targeted(Action::Pet, Evidence::Queued, Some(target), &felt);
        dock.confirm_care(&felt);
        assert_eq!(dock.evidence[Action::Pet.index()], Evidence::Queued);
        scene.try_advance_tick().unwrap();
        let later = LiveBrainPresentationFrame::from_authoritative_world(vec![], &scene).unwrap();
        dock.confirm_care(&later);
        assert_eq!(dock.evidence[Action::Pet.index()], Evidence::None, "replayed an old receipt");
        dock.record_targeted(Action::Praise, Evidence::Queued, Some(target), &begin);
        dock.confirm_care(&felt);
        assert_eq!(dock.evidence[Action::Praise.index()], Evidence::None, "a pet is not praise");
        dock.record_targeted(Action::Pet, Evidence::Queued, Some(target), &begin);
        dock.awaiting_care[Action::Pet.index()].as_mut().unwrap().organism = OrganismId(2);
        dock.confirm_care(&felt);
        assert_eq!(dock.evidence[Action::Pet.index()], Evidence::None, "wrong organism");
        dock.record_targeted(Action::Pet, Evidence::Queued, Some(target), &begin);
        dock.record(Action::Food, Evidence::Rejected);
        dock.confirm_care(&felt);
        assert!(dock.notice.text.contains("clear patch"));
        assert_eq!(dock.evidence[Action::Pet.index()], Evidence::Received);

        dock.record_targeted(Action::Slap, Evidence::Queued, Some(target), &later);
        assert_eq!(&*dock.notice.text, "Slap queued.");
        dock.confirm_care(&later);
        assert_eq!(dock.evidence[Action::Slap.index()], Evidence::Queued);
        scene.queue_player_interaction_v1(OrganismId(1), Vec3f::ZERO, alife_world::PlayerInteractionV1::Slap).unwrap();
        scene.try_advance_tick().unwrap();
        let slapped = LiveBrainPresentationFrame::from_authoritative_world(vec![], &scene).unwrap();
        dock.confirm_care(&slapped);
        assert_eq!(dock.evidence[Action::Slap.index()], Evidence::Received);
        assert_eq!(&*dock.notice.text, "agent felt the slap.");
    }

    fn bite_summary(
        organism_id: OrganismId,
        before: Tick,
        tick: Tick,
        receipt: alife_world::HeadlessMotorChannelReceipt,
    ) -> LiveBrainTickSummary {
        LiveBrainTickSummary {
            schema: crate::G03_LIVE_BRAIN_LOOP_SCHEMA,
            schema_version: crate::G03_LIVE_BRAIN_LOOP_SCHEMA_VERSION,
            organism_id,
            tick_before: before,
            tick_after: tick,
            world_tick_before: before,
            world_tick_after: tick,
            status: alife_core::BrainTickStatus::Normal,
            selected_action_kind: None,
            selected_action_id: None,
            target_entity: None,
            patch_sealed: true,
            patch_sequence_id: Some(1),
            patch_success: Some(true),
            physical_contact: None,
            action_failure: None,
            motor_execution: Some(crate::LiveMotorExecutionTrace {
                requested_channels: vec![],
                channel_receipts: vec![receipt],
            }),
            sealed_patch_count: 1,
            packed_record_count: 1,
            memory_updates: 0,
            topology_updates: 0,
            learning_updates: 0,
            invalid_or_rejected_action_count: 0,
            last_diagnostic: None,
            causal_stages: Vec::new(),
        }
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn food_guidance_tracks_the_targeted_sleeper_only_while_the_offer_owns_the_caption() {
        use alife_core::BodyEventDelta;
        let size = Vec2::new(640., 360.);
        let mut app = super::super::tests::layout_app(size);
        let w = app.world_mut();
        let mut scene = super::super::tests::authoritative_world();
        let gift = scene.entity_id("food").unwrap();
        let target = Some(StableVoxelObjectRef {
            kind: StableVoxelRefKind::Creature,
            stable_id: scene.entity_id("agent"),
            chunk: VoxelChunkCoord { x: 0, z: 0 },
            tile: Some(VoxelTileCoord::new(4, 7)),
        });
        let events = BTreeMap::from([(1, BodyEventDelta { sleep_recovery: 1., ..BodyEventDelta::zero() })]);
        scene.try_advance_tick_with_body_events(&events).unwrap();
        let place = |w: &mut World, aim| {
            let frame = LiveBrainPresentationFrameResource::from_authoritative_world(&scene).unwrap();
            w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = target;
            let mut dock = w.resource_mut::<State>();
            dock.observe_selection(target);
            dock.record_targeted(Action::Food, Evidence::Placed(gift), aim, &frame.current);
            w.insert_resource(frame);
            super::super::sync(w);
        };
        w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = true;
        place(w, Some(orchard::selected_soil(VoxelTileCoord::new(4, 7))));
        assert_eq!(caption(w), "Food placed. Resume to see if anyone eats.");
        place(w, target);
        assert_eq!(caption(w), "Food placed. Your creature is asleep. Resume time.");
        assert_eq!(w.query::<&FindButton>().single(w).unwrap().0, "Find food");
        let (_, tip) = w.query::<(&CareTooltip, &Text)>().iter(w).find(|(t, _)| t.0 == Action::Food).unwrap();
        assert_eq!(tip.0, "Food placed");
        w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = false;
        sync(w, size, false);
        assert_eq!(caption(w), "Food placed. Wait for your creature to wake.");

        let mut awake = super::super::tests::authoritative_world();
        awake.try_advance_tick().unwrap();
        w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&awake).unwrap());
        sync(w, size, false);
        assert_eq!(caption(w), "Food placed. Watch for a bite.");
        place(w, target);
        w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = None;
        super::super::sync(w);
        w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = target;
        super::super::sync(w);
        assert_eq!(caption(w), "Food placed. Watch for a bite.");
        place(w, target);
        w.resource_mut::<State>().record(Action::Praise, Evidence::Queued);
        sync(w, size, false);
        assert_eq!(caption(w), "Praise offered.");
        place(w, target);
        w.resource_mut::<State>().pear_offered(gift, &scene);
        sync(w, size, false);
        assert_eq!(caption(w), "Pear placed nearby. Watch for a bite.");
        assert_eq!(w.query::<&FindButton>().single(w).unwrap().0, "Find pear");
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn pear_guidance_follows_only_the_selected_sleeping_recipient() {
        use alife_core::BodyEventDelta;
        use alife_world::orchard::OrchardReceipt::Picked;
        let size = Vec2::new(640., 360.);
        let mut app = super::super::tests::layout_app(size);
        let w = app.world_mut();
        let mut scene = super::super::tests::authoritative_world();
        let bed = VoxelTileCoord::new(4, 4);
        scene.tend_orchard(bed).unwrap();
        for _ in 0..440 {
            scene.try_advance_tick().unwrap();
        }
        let Picked(fruit) = scene.tend_orchard(bed).unwrap() else { panic!("expected ripe pear") };
        let events = BTreeMap::from([(1, BodyEventDelta { sleep_recovery: 1., ..BodyEventDelta::zero() })]);
        scene.try_advance_tick_with_body_events(&events).unwrap();
        let recipient = StableVoxelObjectRef {
            kind: StableVoxelRefKind::Creature,
            stable_id: scene.entity_id("agent"),
            chunk: VoxelChunkCoord { x: 0, z: 0 },
            tile: None,
        };
        let target = Some(recipient);
        let orchard::Plan::Offer(id) = orchard::plan(&scene, target) else { panic!("expected an offer") };
        let tile = super::super::harvest_tile(&scene, id).unwrap();
        let pear = scene.offer_orchard_fruit(id, tile).unwrap();
        assert_eq!(pear, fruit);
        let frame = LiveBrainPresentationFrameResource::from_authoritative_world(&scene).unwrap();
        w.insert_resource(frame.clone());
        let other = Some(StableVoxelObjectRef { stable_id: scene.entity_id("unregistered"), ..recipient });
        let select = |w: &mut World, selected| {
            w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = selected;
            w.resource_mut::<State>().observe_selection(selected);
        };
        let offer = |w: &mut World, recipient| {
            w.resource_mut::<State>().pear_offered_to(pear, recipient, &scene, &frame.current);
            sync(w, size, false);
        };
        select(w, target);
        w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = true;
        offer(w, scene.entity_id("unregistered").unwrap());
        assert_eq!(caption(w), "Pear placed nearby. Resume to see if anyone eats.");
        offer(w, id);
        assert_eq!(caption(w), "Pear placed nearby. Your creature is asleep. Resume time.");
        let (button, control) = w.query::<(&FindButton, &Control)>().single(w).unwrap();
        assert_eq!(button.0, "Find pear");
        assert_eq!(*control, Control::FindOffer(pear));
        assert_eq!(w.resource::<State>().last_gift, Some(pear));
        w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = false;
        sync(w, size, false);
        assert_eq!(caption(w), "Pear placed nearby. Wait for your creature to wake.");
        select(w, other);
        sync(w, size, false);
        assert_eq!(caption(w), "Pear placed nearby. Watch for a bite.");
        select(w, target);
        sync(w, size, false);
        assert_eq!(caption(w), "Pear placed nearby. Watch for a bite.");
        offer(w, id);
        w.resource_mut::<State>().record(Action::Praise, Evidence::Queued);
        sync(w, size, false);
        assert_eq!(caption(w), "Praise offered.");
        offer(w, id);
        assert_eq!(caption(w), "Pear placed nearby. Wait for your creature to wake.");
        scene.try_advance_tick().unwrap();
        let awake = LiveBrainPresentationFrameResource::from_authoritative_world(&scene).unwrap();
        assert!(!awake.current.organism(id).unwrap().body.sleeping);
        w.insert_resource(awake);
        sync(w, size, false);
        assert_eq!(caption(w), "Pear placed nearby. Watch for a bite.");
        scene.try_advance_tick_with_body_events(&events).unwrap();
        w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&scene).unwrap());
        sync(w, size, false);
        assert_eq!(caption(w), "Pear placed nearby. Watch for a bite.");
    }

    #[test]
    fn only_a_matching_sealed_bite_can_name_the_eater_once() {
        use alife_core::{
            ActionTarget, ChannelCommand, Confidence, DurationTicks, Intensity, MotorChannel, NormalizedScalar,
            PhysicalActionOutcome, PhysicalContactKind,
        };
        use alife_world::{ActionPhase, HeadlessActionIds, HeadlessMotorChannelReceipt, MotorIntensityAdjustment};
        let mut scene = super::super::tests::authoritative_world();
        let gift = scene.entity_id("food").unwrap();
        let before = scene.tick();
        let placed = LiveBrainPresentationFrameResource::from_authoritative_world(&scene).unwrap();
        let tick = scene.try_advance_tick().unwrap();
        let command = ChannelCommand::new(
            MotorChannel::Manipulation,
            HeadlessActionIds::EAT,
            Some(ActionTarget::new(Some(gift), None)),
            Vec3f::ZERO,
            Intensity::new(1.).unwrap(),
            DurationTicks::new(1),
            0.,
            Confidence::new(1.).unwrap(),
            0,
        )
        .unwrap();
        let receipt = HeadlessMotorChannelReceipt {
            adjustment: MotorIntensityAdjustment::unscaled(command.intensity),
            command,
            phase: ActionPhase::Completed,
            grip_transfers: Vec::new(),
            play_stimulation: 0.,
            investigation: 0.,
            observation: None,
            eat_failure: None,
            physical: PhysicalActionOutcome {
                contact: PhysicalContactKind::Consumed,
                target_entity: Some(gift),
                displacement: Vec3f::ZERO,
                collision_normal: None,
                energy_cost: NormalizedScalar::new(0.04).unwrap(),
            },
        };
        let summary = bite_summary(OrganismId(1), before, tick, receipt);
        let mut frame = LiveBrainPresentationFrame::from_authoritative_world(vec![summary], &scene).unwrap();
        let (eater, finished) = bite(&frame, gift).unwrap();
        assert_eq!(eater.organism_id, OrganismId(1));
        assert!(!finished);
        assert!(bite(&frame, WorldEntityId(500)).is_none());
        frame.tick_summaries[0].patch_sealed = false;
        assert!(bite(&frame, gift).is_none());
        frame.tick_summaries[0].patch_sealed = true;
        frame.tick_summaries[0].world_tick_after = before;
        assert!(bite(&frame, gift).is_none());
        frame.tick_summaries[0].world_tick_after = tick;
        frame.tick_summaries[0].motor_execution.as_mut().unwrap().channel_receipts[0].phase = ActionPhase::Attempt;
        assert!(bite(&frame, gift).is_none());
        let r = &mut frame.tick_summaries[0].motor_execution.as_mut().unwrap().channel_receipts[0];
        r.phase = ActionPhase::Completed;
        r.physical.target_entity = None;
        assert!(bite(&frame, gift).is_none());
        frame.tick_summaries[0].motor_execution.as_mut().unwrap().channel_receipts[0].physical.target_entity =
            Some(gift);
        let size = Vec2::new(1280., 720.);
        let mut app = super::super::tests::layout_app(size);
        let w = app.world_mut();
        w.resource_mut::<State>().record_targeted(Action::Food, Evidence::Placed(gift), None, &placed.current);
        w.insert_resource(placed);
        sync(w, size, false);
        assert!(caption(w).starts_with("Food placed."));
        w.insert_resource(LiveBrainPresentationFrameResource::from_current_frame(frame));
        sync(w, size, false);
        assert_eq!(caption(w), "agent took a bite of your food.");
        w.resource_mut::<State>().record(Action::Praise, Evidence::Queued);
        sync(w, size, false);
        assert_eq!(caption(w), "Praise offered.");
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn fieldglass_remembers_the_actual_last_bite_after_the_offer_expires() {
        use alife_core::{channel_command_for_action, ExperienceSequenceId, MotorChannel, MotorCommandBundle};
        use alife_world::{
            create_canonical_new_game, CanonicalNewGameConfig, FoodStage, FoodVariety, HeadlessWorldCommand,
        };

        let config = CanonicalNewGameConfig::phase3(2026120804, 2).unwrap();
        let foundation = alife_core::FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut scene = create_canonical_new_game(&config, &foundation).unwrap().world;
        scene.enable_island_v2_for_new_game().unwrap();
        let other = scene.organism_registry().get(OrganismId(1)).unwrap().world_entity_id();
        let eater = OrganismId(2);
        let actor = scene.organism_registry().get(eater).unwrap().world_entity_id();
        let name = scene.entity(actor).unwrap().label.clone();
        let at = scene.entity(actor).unwrap().position;
        let gift = scene.spawn_player_food(at, FoodVariety::LanternPear).unwrap();
        let selected = Some(StableVoxelObjectRef {
            kind: StableVoxelRefKind::Creature,
            stable_id: Some(other),
            chunk: VoxelChunkCoord { x: 0, z: 0 },
            tile: None,
        });
        let mut follow = Fvr04ProductionCreatureFollowResource { enabled: true, target_stable_id: Some(other) };
        let size = Vec2::new(1280., 720.);
        let mut app = super::super::tests::layout_app(size);
        let w = app.world_mut();
        w.resource_mut::<State>().pear_offered(gift, &scene);
        let before = scene.tick();
        let eat = HeadlessWorldCommand::eat(eater, gift).unwrap();
        let channel = channel_command_for_action(MotorChannel::Manipulation, &eat).unwrap();
        let bundle = MotorCommandBundle::new(eater, ExperienceSequenceId(1), before, vec![channel]).unwrap();
        let outcome = scene.apply_registered_motor_bundle(&bundle, actor).unwrap();
        assert_eq!(scene.try_advance_tick().unwrap(), outcome.outcome_tick);
        let food = scene.island_food(gift).unwrap();
        assert_eq!((food.stage, food.bites_left), (FoodStage::Composted, 0));
        let summary = bite_summary(eater, before, outcome.outcome_tick, outcome.channel_receipts[0].clone());
        let frame = LiveBrainPresentationFrame::from_authoritative_world(vec![summary], &scene).unwrap();
        assert!(bite(&frame, gift).unwrap().1);
        let mut mismatched = frame.clone();
        let receipt = &mut mismatched.tick_summaries[0].motor_execution.as_mut().unwrap().channel_receipts[0];
        receipt.grip_transfers.last_mut().unwrap().previous_owner = Some(OrganismId(1));
        assert!(!bite(&mismatched, gift).unwrap().1);
        w.insert_resource(LiveBrainPresentationFrameResource::from_current_frame(frame));
        sync(w, size, false);
        assert_eq!(caption(w), format!("{name} took the last bite of your food."));

        for _ in 0..40 {
            scene.try_advance_tick().unwrap();
        }
        w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&scene).unwrap());
        w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = true;
        w.resource_mut::<State>().notice.seconds = 0.;
        sync(w, size, false);
        assert!(caption(w).is_empty());
        for _ in 0..2 {
            field_signs::glass::look(&scene, selected, &mut w.resource_mut::<State>(), &mut follow);
            sync(w, size, false);
            assert_eq!(caption(w), format!("Food eaten. {name} took the last bite here."));
        }
        sync(w, size, true);
        field_signs::glass::look(&scene, selected, &mut w.resource_mut::<State>(), &mut follow);
        sync(w, size, false);
        assert_eq!(caption(w), "Food eaten. This was its last spot.");
    }

    #[cfg(feature = "production-voxel-frontend")]
    #[test]
    fn station_results_have_the_banner_to_themselves() {
        let size = Vec2::new(1280., 720.);
        let mut app = super::super::tests::layout_app(size);
        let w = app.world_mut();
        w.resource_mut::<State>().garden_note("Click the Studio to open it.");
        sync(w, size, false);
        assert!(caption(w).contains("Studio"));
        shaper::notice::show(&mut w.commands(), "Clay ball created. Choose Load ball at the Kiln.");
        w.flush();
        sync(w, size, false);
        assert_eq!(caption(w), "");
        assert!(w.query::<&Text>().iter(w).any(|t| t.0.contains("Load ball")));
    }

    #[cfg(feature = "gpu-runtime")]
    fn grown_acorn() -> (alife_world::HeadlessWorld, WorldEntityId, u64) {
        use alife_world::{create_canonical_new_game, CanonicalNewGameConfig, Piece, Shape};

        // Use the same clear oak site and seed as the world's pickup and undo tests.
        let config = CanonicalNewGameConfig::phase3(20261209, 4).unwrap();
        let weights = alife_core::FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut scene = create_canonical_new_game(&config, &weights).unwrap().world;
        scene.enable_island_v2_for_new_game().unwrap();
        let site = (60..140)
            .flat_map(|x| (160..210).map(move |z| [x as f32, z as f32]))
            .find(|&[x, z]| {
                let p = Piece { kind: "hearth_pavilion".into(), x, z, yaw: 0.4, scale: 1., born: 0 };
                scene.preview_piece(&p, None).is_ok() && scene.terrain().unwrap().walkable(x, z)
            })
            .unwrap();
        scene
            .shape_island(Shape::Grow {
                kind: "hearth_oak".into(),
                center: site,
                radius: 0.6,
                density: 1.,
                erase: false,
            })
            .unwrap();
        let tree = scene.village_snapshot().latest();
        scene.advance_shaping(1.6, None, Some((site, 1.))).unwrap();
        let acorn = scene.entity_id(&format!("village-fruit-{tree}")).unwrap();
        (scene, acorn, tree)
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn a_rolled_acorn_can_be_found_after_a_separate_take_and_set_down() {
        use alife_world::FoodVariety;
        let (mut scene, acorn, _) = grown_acorn();
        let mut dock = State::default();
        let original = scene.entity(acorn).unwrap();
        let key = original.tracking_key;
        let at = original.position;
        scene.roll_player_toy(acorn, [1., 0.]).unwrap();
        scene.try_advance_tick().unwrap();
        assert!(scene.entity(acorn).unwrap().label.starts_with("village-rolled-"));
        scene.begin_player_hold(acorn).unwrap();
        scene.store_held_item(acorn).unwrap();
        dock.produce_set_down(&scene, acorn, key, Vec2::ZERO);
        assert!(dock.last_gift.is_none());
        let actor = scene.organism_registry().get(OrganismId(1)).unwrap().world_entity_id();
        scene.take_stored_item(acorn, Some(scene.entity(actor).unwrap().position)).unwrap();
        let held = scene.entity(acorn).unwrap().position;
        let from = Vec2::new(held.x, held.z);
        scene.move_player_hold(at).unwrap();
        dock.produce_set_down(&scene, acorn, key, from);
        assert!(dock.last_gift.is_none());
        assert_eq!(scene.release_player_hold().unwrap(), Some(acorn));
        dock.produce_set_down(&scene, acorn, key, from);
        assert_eq!(dock.notice.offer, Some((acorn, "Find acorn")));
        for variety in [FoodVariety::SpoiledFood, FoodVariety::VenomPuffShroom] {
            scene.set_food_variety(acorn, variety).unwrap();
            let mut dock = State::default();
            dock.produce_set_down(&scene, acorn, key, from);
            assert!(dock.last_gift.is_none());
        }
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn moved_shaper_acorn_waits_for_find_and_only_a_sealed_bite_names_the_eater() {
        use alife_core::{channel_command_for_action, ExperienceSequenceId, MotorChannel, MotorCommandBundle};
        use alife_world::{FoodVariety, HeadlessWorldCommand};
        use status_hud::HudInput;

        let (mut scene, acorn, tree) = grown_acorn();
        let original = scene.entity(acorn).unwrap();
        let from = Vec2::new(original.position.x, original.position.z);
        let key = original.tracking_key;
        let eater = OrganismId(1);
        let actor = scene.organism_registry().get(eater).unwrap().world_entity_id();
        let at = scene.entity(actor).unwrap().position;
        let other = scene.organism_registry().get(OrganismId(2)).unwrap().world_entity_id();
        let meal = scene.spawn_player_food(scene.entity(other).unwrap().position, FoodVariety::LanternPear).unwrap();
        let size = Vec2::new(1280., 720.);
        let mut app = super::super::tests::layout_app(size);
        let w = app.world_mut();
        w.init_resource::<HudInput>();
        w.init_resource::<Messages<ActionRequest>>();
        w.init_resource::<ButtonInput<MouseButton>>();
        w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = true;
        let mut dock = w.resource_mut::<State>();
        dock.pear_offered(meal, &scene);
        dock.produce_set_down(&scene, meal, scene.entity(meal).unwrap().tracking_key, from);
        assert_eq!(dock.notice.offer, Some((meal, "Find pear")));
        scene.begin_player_hold(acorn).unwrap();
        scene.move_player_hold(at).unwrap();
        assert_eq!(scene.release_player_hold().unwrap(), Some(acorn));
        assert_eq!(scene.entity_id(&format!("village-picked-{tree}")), Some(acorn));
        dock.produce_set_down(&scene, acorn, key, Vec2::new(at.x, at.z));
        dock.produce_set_down(&scene, acorn, scene.entity(meal).unwrap().tracking_key, from);
        assert_eq!(dock.last_gift, Some(meal));
        dock.produce_set_down(&scene, acorn, key, from);
        assert_eq!(scene.last_player_gift(), Some(meal));
        assert_eq!(dock.last_gift, Some(acorn));
        assert!(dock.hand_focus.is_none() && dock.framing.is_none());
        assert_eq!(dock.evidence[Action::Food.index()], Evidence::None);
        w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&scene).unwrap());
        sync(w, size, false);
        assert_eq!(caption(w), "Hearth acorn set down. Resume to watch.");
        let (button, control, label) = w.query::<(Entity, &Control, &FindButton)>().single(w).unwrap();
        assert_eq!((*control, label.0), (Control::FindOffer(acorn), "Find acorn"));
        w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = false;
        sync(w, size, false);
        assert_eq!(caption(w), "Hearth acorn set down. Watch for a bite.");
        w.entity_mut(button).insert(InheritedVisibility::VISIBLE);
        w.write_message(ActionRequest(accesskit::ActionRequest {
            action: AccessibleAction::Click,
            target_tree: accesskit::TreeId::ROOT,
            target_node: accesskit::NodeId(button.to_bits()),
            data: None,
        }));
        status_hud::collect_input(w);
        assert_eq!(w.resource::<HudInput>().action, Some(Control::FindGift));
        let mut follow = Fvr04ProductionCreatureFollowResource { enabled: true, target_stable_id: Some(other) };
        field_signs::glass::look(&scene, None, &mut w.resource_mut::<State>(), &mut follow);
        assert_eq!(w.resource::<State>().hand_focus.unwrap().gift, Some(acorn));

        let before = scene.tick();
        let eat = HeadlessWorldCommand::eat(eater, acorn).unwrap();
        let channel = channel_command_for_action(MotorChannel::Manipulation, &eat).unwrap();
        let bundle = MotorCommandBundle::new(eater, ExperienceSequenceId(1), before, vec![channel]).unwrap();
        let outcome = scene.apply_registered_motor_bundle(&bundle, actor).unwrap();
        assert_eq!(scene.try_advance_tick().unwrap(), outcome.outcome_tick);
        let summary = bite_summary(eater, before, outcome.outcome_tick, outcome.channel_receipts[0].clone());
        let frame = LiveBrainPresentationFrame::from_authoritative_world(vec![summary], &scene).unwrap();
        w.insert_resource(LiveBrainPresentationFrameResource::from_current_frame(frame));
        sync(w, size, false);
        assert_eq!(caption(w), format!("{} took the last bite of your food.", scene.entity(actor).unwrap().label));
        assert!(w.get::<FindButton>(button).is_none());
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn paused_offer_waits_for_one_captured_click_and_finds_the_same_pear() {
        use status_hud::{Control, HudInput};
        let size = Vec2::new(1280., 720.);
        let mut app = super::super::tests::layout_app(size);
        use bevy::{
            input::{
                mouse::{mouse_button_input_system, MouseButtonInput},
                touch::TouchInput,
                ButtonState,
            },
            picking::{DefaultPickingPlugins, PickingSystems},
            ui::{picking_backend::UiPickingPlugin, UiGlobalTransform, UiStack},
            window::{CursorMoved, PrimaryWindow, WindowEvent},
        };
        app.init_resource::<UiStack>()
            .add_message::<WindowEvent>()
            .add_message::<TouchInput>()
            .add_message::<MouseButtonInput>()
            .add_plugins((DefaultPickingPlugins, UiPickingPlugin))
            .add_systems(PreUpdate, (mouse_button_input_system, ui_kit::update_pointer.after(PickingSystems::Last)));
        let scene = super::super::tests::authoritative_world();
        let pear = scene.entity_id("food").unwrap();
        let selected = Some(StableVoxelObjectRef {
            kind: StableVoxelRefKind::Creature,
            stable_id: scene.entity_id("agent"),
            chunk: VoxelChunkCoord { x: 0, z: 0 },
            tile: Some(VoxelTileCoord::new(0, 0)),
        });
        let w = app.world_mut();
        w.init_resource::<HudInput>();
        w.init_resource::<ButtonInput<MouseButton>>();
        w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&scene).unwrap());
        w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = selected;
        w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = true;
        w.resource_mut::<State>().pear_offered(pear, &scene);
        sync(w, size, false);
        assert!(caption(w).contains("Resume"));
        assert!(w.resource::<State>().hand_focus.is_none());
        app.update();
        let w = app.world_mut();
        let (button, node, label) =
            w.query_filtered::<(Entity, &ComputedNode, &AccessibilityNode), With<FindButton>>().single(w).unwrap();
        assert_eq!(label.label(), Some("Find pear"));
        assert!(!label.is_hidden() && node.size().x >= 100. && node.size().y >= 30.);
        // This layout fixture has no renderer. Supply the banner's paint order and
        // drive both picking and ButtonInput with an actual move and press.
        let banner = w.get::<ChildOf>(button).unwrap().parent();
        let label = w.get::<Children>(button).unwrap()[0];
        let text = w.query_filtered::<Entity, With<Caption>>().single(w).unwrap();
        let uinodes = vec![banner, text, button, label];
        for &node in &uinodes {
            w.entity_mut(node).insert(InheritedVisibility::VISIBLE);
        }
        w.insert_resource(UiStack { partition: std::iter::once(0..uinodes.len()).collect(), uinodes });
        let window = w.query_filtered::<Entity, With<PrimaryWindow>>().single(w).unwrap();
        let position = w.get::<UiGlobalTransform>(button).unwrap().affine().transform_point2(Vec2::ZERO);
        let press = MouseButtonInput { window, state: ButtonState::Pressed, button: MouseButton::Left };
        w.write_message(WindowEvent::CursorMoved(CursorMoved { window, position, delta: Some(position) }));
        w.write_message(WindowEvent::MouseButtonInput(press));
        w.write_message(press);
        app.update();
        let w = app.world_mut();
        assert_eq!(w.get::<UiPointer>(button), Some(&UiPointer::Pressed));
        status_hud::collect_input(w);
        collect_input(w);
        assert!(w.resource::<State>().captured);
        assert_eq!(w.resource::<HudInput>().action, Some(Control::FindGift));

        let mut follow =
            Fvr04ProductionCreatureFollowResource { enabled: true, target_stable_id: scene.entity_id("agent") };
        w.resource_mut::<State>().put_away();
        field_signs::glass::look(&scene, selected, &mut w.resource_mut::<State>(), &mut follow);
        let focus = w.resource::<State>().hand_focus.unwrap();
        assert_eq!((focus.gift, focus.guard), (Some(pear), selected));
        assert!(w.resource::<Fvr05ProductionUxStateResource>().settings.paused);
        sync(w, size, false);
        assert!(w.get::<FindButton>(button).is_none());
        assert!(!caption(w).contains("eaten"));
        // PostUpdate pan_camera interrupts a trip on any unclaimed press.
        // Even after the button disappears, its press must not hit the ground.
        use bevy::ecs::system::RunSystemOnce;
        assert!(w.resource::<ButtonInput<MouseButton>>().just_pressed(MouseButton::Left));
        assert!(!w.run_system_once(world_input_allowed).unwrap());

        app.update();
        let w = app.world_mut();
        status_hud::collect_input(w);
        collect_input(w);
        assert!(w.resource::<State>().captured && w.resource::<HudInput>().action.is_none());

        let release = MouseButtonInput { state: ButtonState::Released, ..press };
        w.write_message(WindowEvent::MouseButtonInput(release));
        w.write_message(release);
        app.update();
        let w = app.world_mut();
        status_hud::collect_input(w);
        collect_input(w);
        assert!(w.run_system_once(world_input_allowed).unwrap());
        assert_eq!(w.resource::<State>().hand_focus.unwrap().gift, Some(pear));
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn offer_click_requires_current_feedback_live_food_and_free_hud() {
        use status_hud::{Control, HudInput};
        let size = Vec2::new(1280., 720.);
        let mut app = super::super::tests::layout_app(size);
        let w = app.world_mut();
        w.init_resource::<HudInput>();
        w.init_resource::<Messages<ActionRequest>>();
        w.init_resource::<ButtonInput<MouseButton>>();
        let scene = super::super::tests::authoritative_world();
        let pear = scene.entity_id("food").unwrap();
        w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&scene).unwrap());
        w.resource_mut::<State>().pear_offered(pear, &scene);
        sync(w, size, false);
        let button = w.query_filtered::<Entity, With<FindButton>>().single(w).unwrap();
        w.entity_mut(button).insert(InheritedVisibility::VISIBLE);
        let click = |w: &mut World| {
            w.write_message(ActionRequest(accesskit::ActionRequest {
                action: AccessibleAction::Click,
                target_tree: accesskit::TreeId::ROOT,
                target_node: accesskit::NodeId(button.to_bits()),
                data: None,
            }));
            status_hud::collect_input(w);
            w.resource::<HudInput>().action
        };
        w.init_resource::<ProductionConversationLineageUiState>();
        w.resource_mut::<ProductionConversationLineageUiState>().open_player_speech_input();
        assert_eq!(click(w), None);
        w.remove_resource::<ProductionConversationLineageUiState>();
        w.resource_mut::<Fvr05ProductionUxStateResource>().show_help = true;
        assert_eq!(click(w), None);
        w.resource_mut::<Fvr05ProductionUxStateResource>().show_help = false;
        assert_eq!(click(w), Some(Control::FindGift));
        w.resource_mut::<State>().notice.seconds = 0.;
        assert_eq!(click(w), None);
        w.resource_mut::<State>().pear_offered(pear, &scene);
        w.resource_mut::<State>().last_gift = None;
        assert_eq!(click(w), None);
        w.resource_mut::<State>().pear_offered(pear, &scene);
        w.resource_mut::<State>().garden_note("Couldn’t offer the fruit.");
        assert_eq!(click(w), None);
        sync(w, size, false);
        assert!(w.get::<FindButton>(button).is_none());
        w.resource_mut::<State>().pear_offered(pear, &scene);
        sync(w, size, false);
        let replacement = w.query_filtered::<Entity, With<FindButton>>().single(w).unwrap();
        w.entity_mut(replacement).insert(InheritedVisibility::VISIBLE);
        assert_eq!(click(w), None, "a delayed click must not activate a replacement button");
        let mut gone = scene.entity(pear).unwrap().clone();
        gone.consumed = true;
        w.resource_mut::<LiveBrainPresentationFrameResource>().current =
            LiveBrainPresentationFrame::try_new(vec![], scene.tick(), vec![gone]).unwrap();
        sync(w, size, false);
        assert_eq!(caption(w), "");
        assert_eq!(w.query_filtered::<Entity, With<FindButton>>().iter(w).count(), 0);
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn satchel_advice_yields_to_obstruction_and_ends_with_the_hold() {
        let size = Vec2::new(640., 360.);
        let mut app = super::super::tests::layout_app(size);
        let w = app.world_mut();
        let id = WorldEntityId(41);
        w.init_resource::<god_hand::HandInteraction>();
        w.resource_mut::<god_hand::HandInteraction>().pin(id);
        w.resource_mut::<State>().drawer.taken = Some((id, "Take hint"));
        sync(w, size, false);
        assert_eq!(caption(w), "Take hint");
        let mut settings = settings_runtime::tests::test_state(&std::env::temp_dir());
        settings.draft.gameplay.contextual_hints = false;
        settings.applied.gameplay.contextual_hints = false;
        w.insert_resource(settings);
        sync(w, size, false);
        assert_eq!(caption(w), "");
        w.remove_resource::<settings_runtime::PlayerSettingsState>();
        w.resource_mut::<god_hand::HandInteraction>().placement_valid = Some(false);
        sync(w, size, false);
        assert!(caption(w).starts_with("No room"));
        w.resource_mut::<god_hand::HandInteraction>().stored();
        satchel::sync(w, size, false);
        w.resource_mut::<State>().record(Action::Praise, Evidence::Queued);
        sync(w, size, false);
        assert_eq!(caption(w), "Praise offered.");
        w.resource_mut::<god_hand::HandInteraction>().pin(id);
        sync(w, size, false);
        assert_eq!(caption(w), "Click clear ground to set down.");
        assert!(w.resource::<State>().last_gift.is_none());
    }

    #[test]
    fn captions_are_optional_and_distinguish_placement_from_an_animal_response() {
        let size = Vec2::new(1280., 720.);
        let mut app = super::super::tests::layout_app(size);
        let w = app.world_mut();
        let scene = super::super::tests::authoritative_world();
        w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&scene).unwrap());
        sync(w, size, false);
        assert!(caption(w).contains("Click"));
        let food = scene.entity_id("food").unwrap();
        w.resource_mut::<State>().record(Action::Food, Evidence::Placed(food));
        sync(w, size, false);
        assert!(caption(w).starts_with("Food placed."));
        #[cfg(feature = "gpu-runtime")]
        assert_eq!(w.query::<&FindButton>().single(w).unwrap().0, "Find food");
        w.resource_mut::<State>().record(Action::Food, Evidence::Rejected);
        sync(w, size, false);
        assert!(caption(w).contains("clear patch"));
        w.resource_mut::<Fvr05ProductionUxStateResource>().show_help = true;
        sync(w, size, false);
        assert_eq!(caption(w), "");
        w.resource_mut::<Fvr05ProductionUxStateResource>().show_help = false;
        w.resource_mut::<State>().record(Action::Praise, Evidence::None);
        sync(w, size, false);
        assert!(caption(w).contains("reach"));
        w.resource_mut::<State>().record(Action::Praise, Evidence::Asleep);
        sync(w, size, false);
        assert!(caption(w).contains("asleep") && !caption(w).contains("reach"));
        w.resource_mut::<State>().record(Action::Praise, Evidence::Unnoticed);
        sync(w, size, false);
        assert!(caption(w).contains("hear"));
        w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = true;
        w.resource_mut::<State>().record(Action::Praise, Evidence::Queued);
        sync(w, size, false);
        assert!(caption(w).contains("Resume"));
        let mut settings = settings_runtime::tests::test_state(&std::env::temp_dir());
        settings.draft.gameplay.contextual_hints = false;
        settings.applied.gameplay.contextual_hints = false;
        w.insert_resource(settings);
        sync(w, size, false);
        assert_eq!(caption(w), "");
    }
}
