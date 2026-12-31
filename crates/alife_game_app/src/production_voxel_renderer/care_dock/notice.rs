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
        TextColor(skin::INK),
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

}
