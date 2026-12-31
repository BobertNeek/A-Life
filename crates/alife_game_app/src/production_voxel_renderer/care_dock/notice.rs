//! Short care captions. A request, a placement and a response are different events.
use super::*;
use status_hud::Control;

mod watchers;
use watchers::BiteWatch;
use watchers::{AwakeMiss, HarvestWatch, HearingWatch, LeadSample};

#[derive(Component)]
struct Banner {
    interaction: bool,
}
#[derive(Component)]
struct Caption;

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

#[derive(Clone, Copy)]
pub(super) struct AwaitingCare {
    id: WorldEntityId,
    organism: OrganismId,
    sent_tick: u64,
}

#[derive(Clone, Copy)]
enum FoodSource {
    Basket,
    Pear,
}

#[derive(Clone, Copy)]
struct SleepingOffer {
    source: FoodSource,
    recipient: AwaitingCare,
    food: alife_world::PhysicalTrackingKey,
    body: alife_world::PhysicalTrackingKey,
}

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
        (selected.is_some_and(|s| s.kind == StableVoxelRefKind::Creature && s.stable_id == Some(id))
            && status_hud::valid_row(id, organism, row)
            && row.body.sleeping)
            .then_some(Self {
                source,
                recipient: AwaitingCare { id, organism, sent_tick: frame.authoritative_world_tick.raw() },
                food: food.tracking_key,
                body: row.object.tracking_key,
            })
    }

    fn current(self, world: &World) -> bool {
        let dock = world.resource::<State>();
        let AwaitingCare { id, organism, sent_tick } = self.recipient;
        let selected = world.resource::<VoxelSelection>().selected;
        let Some(gift) = dock.active_offer(world) else { return false };
        let frame = &world.resource::<PresentationFrames>().current;
        let Some(row) = frame.organism(id) else { return false };
        let live = world.get_non_send::<BrainRuntime>().map(|r| r.runtime.world());
        selected.is_some_and(|s| s.kind == StableVoxelRefKind::Creature && s.stable_id == Some(id))
            && (matches!(self.source, FoodSource::Pear)
                || dock.evidence[Action::Food.index()] == Evidence::Placed(gift))
            && frame.authoritative_world_tick.raw() >= sent_tick
            && frame.object(gift).is_some_and(|o| {
                o.kind == WorldObjectKind::Food && o.tracking_key == self.food && o.carried_by.is_none()
            })
            && row.organism_id == organism
            && row.body.sleeping
            && row.object.tracking_key == self.body
            && frame.object(id) == Some(&row.object)
            && watchers::agent_matches_live(row, live)
            && live.is_none_or(|w| {
                w.tick() == frame.authoritative_world_tick
                    && w.entity(gift) == frame.object(gift)
                    && w.entity(id) == Some(&row.object)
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
        let fb = &mut self.notice;
        if fb.seconds <= 0. || !matches!(fb.intro, Intro::Newborn(b, o, _) if (b, o) == (id, child)) {
            return;
        }
        let result = format!("You named your newborn {name}.");
        let pet = "the left mouse button and rub side to side to pet.";
        fb.show(format!("{result} Hold {pet}"));
        fb.when_paused = Some(format!("{result} Resume, then hold {pet}").into());
        fb.intro = Intro::Newborn(id, child, Welcome::Named);
        fb.seconds = 8.;
    }

    pub(in super::super) fn bed_notice(&mut self, tile: VoxelTileCoord, cue: orchard::BedCue) {
        self.notice.show("");
        self.notice.bed = Some((tile, cue));
    }

    pub(in super::super) fn watch_food(&mut self, id: WorldEntityId, world: &alife_world::HeadlessWorld) {
        self.last_gift = Some(id);
        self.notice.bites = BiteWatch::watching(id, world);
    }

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
        self.notice.offer =
            Some((id, if food.variety == FoodVariety::HearthAcorn { "Find acorn" } else { "Find food" }));
        self.notice.crop_key = Some(key);
        self.watch_food(id, world);
    }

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

    pub(in super::super) fn pear_offered(&mut self, id: WorldEntityId, world: &alife_world::HeadlessWorld) {
        self.notice.show("Pear placed nearby. Watch for a bite.");
        self.notice.when_paused = Some("Pear placed nearby. Resume to see if anyone eats.".into());
        self.notice.offer = Some((id, "Find pear"));
        self.watch_food(id, world);
    }

    pub(in super::super) fn active_offer(&self, world: &World) -> Option<WorldEntityId> {
        let (id, _) = self.notice.offer?;
        if self.notice.seconds <= 0. || self.last_gift != Some(id) || self.drawer.open || self.feed_open {
            return None;
        }
        let item = world.get_resource::<PresentationFrames>()?.current.object(id)?;
        if let Some(key) = self.notice.crop_key {
            if item.kind != WorldObjectKind::Food
                || item.tracking_key != key
                || item.hazard_pain != 0.
                || world.get_non_send::<BrainRuntime>().is_some_and(|r| {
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

    pub(in super::super) fn record_targeted(
        &mut self,
        action: Action,
        evidence: Evidence,
        target: Option<StableVoxelObjectRef>,
        frame: &LiveBrainPresentationFrame,
    ) {
        self.record(action, evidence);
        if let (Action::Food, Evidence::Placed(gift)) = (action, evidence) {
            self.notice.bites = BiteWatch::starting_at(gift, frame.authoritative_world_tick.raw());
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
        if evidence == Evidence::Asleep
            && matches!(action, Action::Pet | Action::Praise)
            && target.is_some_and(|t| t.kind == StableVoxelRefKind::Creature)
        {
            self.notice.attempt = self.notice.attempt.wrapping_add(1);
            self.notice.asleep = Some(AwakeMiss { action, request, offered: None });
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
            let Some(row) =
                frame.organism(request.id).filter(|r| status_hud::valid_row(request.id, request.organism, r))
            else {
                continue;
            };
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
    offer: Option<(WorldEntityId, &'static str)>,
    crop_key: Option<alife_world::PhysicalTrackingKey>,
    sleeping_offer: Option<SleepingOffer>,
    inspection: Option<(WorldEntityId, alife_world::PhysicalTrackingKey)>,
    bed: Option<(VoxelTileCoord, orchard::BedCue)>,
    suggested_food: bool,
    text: std::sync::Arc<str>,
    when_paused: Option<std::sync::Arc<str>>,
    bites: BiteWatch,
    seconds: f32,
    covered: bool,
    intro: Intro,
    asleep: Option<AwakeMiss>,
    attempt: u64,
    harvest: Option<HarvestWatch>,
    hearing: HearingWatch,
    lead: Option<LeadSample>,
}

impl Feedback {
    pub(super) fn show(&mut self, text: impl Into<std::sync::Arc<str>>) {
        self.confirming = None;
        self.bites = BiteWatch::default();
        {
            (self.offer, self.crop_key, self.sleeping_offer, self.inspection, self.bed, self.asleep, self.harvest) =
                (None, None, None, None, None, None, None);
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
            (Action::Speech, Evidence::None) | (_, Evidence::Received) => return,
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

pub(super) fn spawn(world: &mut World) {
    watchers::spawn_lead(world);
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

#[derive(Component)]
struct FindButton(&'static str);

fn sync_find_button(world: &mut World, find: Option<(Control, &'static str)>) {
    if let Ok((entity, control, label)) = world.query::<(Entity, &Control, &FindButton)>().single(world) {
        if Some((*control, label.0)) == find {
            return;
        }
        world.despawn(entity);
    }
    let Some((control, label)) = find else { return };
    let width = if matches!(control, Control::FindListener(..) | Control::FindRecipient(..) | Control::FindAwake(..)) {
        144.
    } else {
        112.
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
    let column = left > edge && area.max.x - left < 460.;
    let (direction, offset) = (if column { FlexDirection::Column } else { FlexDirection::Row }, px(left - edge));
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
    let children = world.get::<Children>(banner)?;
    for child in [children.first().copied(), children.get(1).copied()].into_iter().flatten() {
        if let Some(mut label) = world.get_mut::<AccessibilityNode>(child) {
            set_a11y_hidden(&mut label, covered);
        }
    }
    (!covered).then_some(Rect::new(left, top, area.max.x, area.max.y))
}

pub(super) fn sync(world: &mut World, size: Vec2, hidden: bool) {
    if world.resource::<State>().awaiting_care.iter().any(Option::is_some) {
        world.resource_scope(|world, mut dock: Mut<State>| {
            if let Some(frame) = world.get_resource::<PresentationFrames>() {
                dock.confirm_care(&frame.current);
            }
        });
    }
    watchers::sync_hearing(world);
    if world.resource::<State>().notice.sleeping_offer.is_some_and(|o| !o.current(world)) {
        world.resource_mut::<State>().notice.sleeping_offer = None;
    }
    #[cfg(feature = "production-voxel-frontend")]
    let station_notice = world.query_filtered::<Entity, With<shaper::notice::Notice>>().iter(world).next().is_some();
    #[cfg(feature = "production-voxel-frontend")]
    if let Intro::Newborn(id, child, _) = world.resource::<State>().notice.intro {
        let selected = world.resource::<VoxelSelection>().selected;
        let current = selected.is_some_and(|s| s.kind == StableVoxelRefKind::Creature && s.stable_id == Some(id))
            && world
                .get_resource::<PresentationFrames>()
                .and_then(|f| f.current.organism(id))
                .is_some_and(|r| status_hud::valid_row(id, child, r));
        if !current || station_notice || world.resource::<State>().notice.seconds <= 0. {
            let mut dock = world.resource_mut::<State>();
            dock.notice.intro = Intro::Done;
            dock.notice.seconds = 0.;
        }
    }
    if station_open(world) {
        let mut dock = world.resource_mut::<State>();
        dock.notice.intro = Intro::Done;
        dock.notice.seconds = 0.;
        dock.notice.confirming = None;
        dock.notice.hearing.dismiss();
    }
    #[cfg(feature = "production-voxel-frontend")]
    let hidden = hidden || station_notice;
    let ux = world.resource::<PlayState>();
    let paused = ux.settings.paused;
    let hidden = hidden
        || ux.show_help
        || world.resource::<State>().drawer.open
        || world.get_resource::<menu::MenuState>().is_some_and(menu::captures_input_state);
    let hidden = hidden || world.get_resource::<ConversationLineageUi>().is_some_and(|s| s.blocks_world_shortcuts());
    let (stalled, sleeping) = watchers::sync_lead(world, hidden, paused);

    let recipient = watchers::sync_harvest(world, hidden);
    let awake = watchers::sync_awake(world, hidden, paused);
    let settings = world.get_resource::<settings_runtime::PlayerSettingsState>();
    let live = settings.map(|s| s.live_preview());
    let hidden = hidden || live.is_some_and(|s| !s.gameplay.contextual_hints);
    let ux = world.resource::<PlayState>();
    let dock = world.resource::<State>();
    let shown;
    let mut message = "";
    let mut food_move = None;
    let mut interaction = false;
    let resume_lead;
    let inset = live.map_or(0., |l| (100 - l.display.safe_area_percent.clamp(85, 100)) as f32 * 0.005);
    if hidden {
        watchers::sync_bites(world, true);
    } else {
        let hand = world.get_resource::<god_hand::HandInteraction>();
        let active = if hand.is_some_and(|h| h.leading.is_some()) {
            Some(if paused {
                let key = action_key_label(settings, crate::player_settings::GameAction::PlayPause);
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
        let active = active.or_else(|| {
            let hand = hand?;
            if hand.placement_valid == Some(false) || ux.last_error.is_some() {
                return hand.carry_hint();
            }
            dock.drawer.taken.filter(|(id, _)| hand.held == Some(*id)).map(|(_, tip)| tip).or_else(|| hand.carry_hint())
        });
        if ux.pending_food_move.is_some() {
            let key = action_key_label(settings, crate::player_settings::GameAction::MoveFood);
            food_move = Some(format!("Click the ground, then press {key} to move food. Esc cancels."));
        }
        let card = live.is_none_or(|s| s.interface.show_creature_panel)
            && world.resource::<VoxelSelection>().selected.is_some_and(|s| s.kind == StableVoxelRefKind::Creature);
        let toolbar = live.is_none_or(|s| s.interface.show_status_bar && s.interface.show_corner_buttons);
        let first = world
            .get_resource::<PresentationFrames>()
            .is_some_and(|f| f.current.authoritative_world_tick.raw() <= 240 && f.current.organisms().next().is_some());
        let dt = world.get_resource::<Time<Real>>().map_or(0., |t| t.delta_secs().min(0.25));
        if dock.notice.offer.is_some() && dock.active_offer(world).is_none() {
            let mut dock = world.resource_mut::<State>();
            dock.notice.offer = None;
            dock.notice.seconds = 0.;
        }
        watchers::sync_bites(world, active.is_some() || food_move.is_some());
        let mut dock = world.resource_mut::<State>();
        let fb = &mut dock.notice;
        if let Some(tip) = active.or(food_move.as_deref()) {
            interaction = true;
            (fb.intro, fb.confirming, fb.seconds) = (Intro::Done, None, 0.);
            fb.hearing.dismiss();
            message = tip;
        } else {
            if fb.intro == Intro::New && first {
                fb.show(match (card, toolbar) {
                    (true, true) => "Click the portrait to find your creature. Open ? for the field guide.",
                    (true, false) => "Click the portrait to find your creature. Use the apple to offer food.",
                    _ => "Click a creature to select it. Use the apple to offer food.",
                });
                if card {
                    fb.intro = Intro::Find;
                }
                fb.seconds = 14.;
            }
            if fb.seconds > 0. {
                if !fb.covered {
                    fb.seconds -= dt;
                }
                shown = fb.when_paused.as_ref().filter(|_| paused).unwrap_or(&fb.text).clone();
                message = &shown;
                if let Some(offer) = fb.sleeping_offer {
                    message = match (offer.source, paused) {
                        (FoodSource::Basket, true) => "Food placed. Your creature is asleep. Resume time.",
                        (FoodSource::Basket, false) => "Food placed. Wait for your creature to wake.",
                        (FoodSource::Pear, true) => "Pear placed nearby. Your creature is asleep. Resume time.",
                        (FoodSource::Pear, false) => "Pear placed nearby. Wait for your creature to wake.",
                    };
                }
                #[cfg(feature = "production-voxel-frontend")]
                if !card && matches!(fb.intro, Intro::Newborn(_, _, Welcome::Arrived | Welcome::Found)) {
                    message = "Your newborn has arrived.";
                }
            }
        }
    }
    {
        if message.is_empty() && !hidden {
            let dock = world.resource::<State>();
            if let Some((tile, cue)) = dock.notice.bed.filter(|_| dock.notice.seconds > 0.) {
                if orchard::soil_tile(world.resource::<VoxelSelection>().selected) == Some(tile) {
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
    let roll = toy_play::roll_caption(world, paused, hidden, message);
    let message = roll.as_deref().unwrap_or(message);
    let display = if message.is_empty() { Display::None } else { Display::Flex };
    let (edge, top) = (px(12. + inset * size.x), px(68. + inset * size.y));
    for (mut banner, mut node) in world.query::<(&mut Banner, &mut Node)>().iter_mut(world) {
        if banner.interaction != interaction {
            banner.interaction = interaction;
        }
        set_display_if_changed(&mut node, display);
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
            set_a11y_hidden(&mut label, message.is_empty());
        }
    }
}
