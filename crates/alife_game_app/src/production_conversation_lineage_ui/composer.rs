//! Speech and name entry. Owns presentation and draft controls only;
//! spatial routing and asynchronous emission remain in the conversation owner.
use super::*;
use crate::production_voxel_renderer::ui_kit::UiPointer;
use crate::production_voxel_renderer::{
    menu,
    sanctuary_ink::{self as ink, bevel},
    ui_kit::{self, a11y, hidden_decor, set_display_if_changed, set_text_if_changed},
};
use accesskit::{Action as AccessibleAction, ActionData, Live, Role, Toggled};
use bevy::{
    a11y::{AccessibilityNode, ActionRequest},
    asset::RenderAssetUsages,
    ecs::message::MessageCursor,
    image::{CompressedImageFormats, ImageSampler, ImageType},
    input_focus::InputFocus,
    picking::Pickable,
    prelude::*,
    ui::{BorderColor, BorderRadius, FocusPolicy, ScrollPosition},
};
use std::collections::BTreeMap;

#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Control {
    Address,
    Send,
    Cancel,
    Help,
    KeepDraft,
    Word(Word),
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Word {
    Eat,
    Look,
    Play,
    Rest,
}
impl Word {
    const ALL: [Self; 4] = [Self::Eat, Self::Look, Self::Play, Self::Rest];
    fn token(self) -> &'static str {
        match self {
            Self::Eat => "eat",
            Self::Look => "look",
            Self::Play => "play",
            Self::Rest => "rest",
        }
    }
}

#[derive(Component)]
struct AddressLabel;
#[derive(Component)]
struct SubmitLabel;
#[derive(Component)]
struct WordLabel;
#[derive(Component)]
struct PhrasePalette;
#[derive(Component)]
struct Glyph(Control);
#[derive(Component)]
struct Status;
#[derive(Component)]
pub(crate) struct DraftViewport;
#[derive(Component)]
struct Help;
#[derive(Component)]
struct WordButton;
#[derive(Resource)]
struct Icons(BTreeMap<&'static str, Handle<Image>>);

const CONTROLS: [Control; 4] = [Control::Address, Control::Send, Control::Cancel, Control::Help];
const HELP: &str = "Click Say or press Enter to speak from this spot.\nUse the first button or Tab to choose who you address.\nA name at the start overrides Tab. Range still applies.\nEsc discards the draft. F1 returns to it.";
const NAME_HELP: &str = "Use up to 32 characters. Click OK or press Enter.\nEsc cancels. F1 returns to the draft.";
const WIDTH: f32 = 640.0;
const SUBMIT_ICON_SPACE: f32 = 36.;
fn submit_icon_space(pw: f32) -> f32 {
    if pw >= 560. {
        SUBMIT_ICON_SPACE
    } else {
        0.
    }
}
const INSET: f32 = 16.0;
const EMBEDDED: [(&str, &[u8]); 12] = [
    ("eat", include_bytes!("../../../../assets/ui/care_dock/food.png")),
    ("look", include_bytes!("../../../../assets/ui/status_hud/selection.png")),
    ("play", include_bytes!("../../../../assets/ui/care_dock/toy.png")),
    ("rest", include_bytes!("../../../../assets/ui/status_hud/sleep.png")),
    ("broadcast", include_bytes!("../../../../assets/ui/speech_composer/broadcast.png")),
    ("selected", include_bytes!("../../../../assets/ui/speech_composer/selected.png")),
    ("send", include_bytes!("../../../../assets/ui/speech_composer/send.png")),
    ("cancel", include_bytes!("../../../../assets/ui/speech_composer/cancel.png")),
    ("help", include_bytes!("../../../../assets/ui/speech_composer/help.png")),
    ("pending", include_bytes!("../../../../assets/ui/care_dock/pending.png")),
    ("failed", include_bytes!("../../../../assets/ui/care_dock/failed.png")),
    ("unavailable", include_bytes!("../../../../assets/ui/care_dock/unavailable.png")),
];

#[derive(Default)]
struct AdaptCache {
    valid: bool,
    fallback: Fallback,
    named: Option<(WorldEntityId, OrganismId)>,
    far: bool,
    roster: Option<Vec<(WorldEntityId, OrganismId, String)>>,
    size: (u32, u32),
    bottom: u32,
    help: bool,
    selected: bool,
    naming: bool,
    cue: SpeechInputCue,
    input: String,
    preedit: String,
    error: Option<&'static str>,
}

#[derive(Default, Resource)]
pub(crate) struct InputState {
    pub(super) pending: Option<Control>,
    pressed: bool,
    reader: MessageCursor<ActionRequest>,
    previous_focus: Option<Entity>,
    owns_focus: bool,
    cache: AdaptCache,
}

fn spawn_icon(world: &mut World, parent: Entity, img: Handle<Image>, size: f32) -> Entity {
    world
        .spawn((
            ImageNode::new(img),
            hidden_decor(),
            Node { width: Val::Px(size), height: Val::Px(size), ..default() },
            ChildOf(parent),
        ))
        .id()
}

pub(crate) fn spawn(world: &mut World) {
    world.init_resource::<InputState>();
    world.init_resource::<naming::OpenInput>();
    world.init_resource::<InputFocus>();
    world.init_resource::<Assets<Image>>();
    let icons: BTreeMap<_, _> = EMBEDDED
        .into_iter()
        .map(|(name, bytes)| {
            let img = Image::from_buffer(
                bytes,
                ImageType::Extension("png"),
                CompressedImageFormats::NONE,
                true,
                ImageSampler::linear(),
                RenderAssetUsages::default(),
            )
            .expect("embedded speech composer icon");
            (name, world.resource_mut::<Assets<Image>>().add(img))
        })
        .collect();

    let (mut root_node, root_bg, root_border, root_fp) =
        ui_kit::panel(ink::GLASS, bevel(true), 3.0, 18.0, 6.0, 6.0, 6.0);
    root_node.position_type = PositionType::Absolute;
    root_node.left = Val::Px(INSET);
    root_node.right = Val::Px(INSET);
    root_node.bottom = Val::Px(92.0);
    root_node.height = Val::Px(120.0);
    let root = world
        .spawn((
            Name::new("Player speech composer"),
            ProductionSpeechComposerBounds,
            root_node,
            UiPointer::None,
            root_fp,
            root_border,
            root_bg,
            GlobalZIndex(80),
            Visibility::Hidden,
            a11y(Role::Group, "Speech from the Hand"),
        ))
        .id();

    let mut bar = ui_kit::row(6.0, AlignItems::Center, JustifyContent::Default);
    bar.height = Val::Px(48.0);
    bar.flex_shrink = 0.0;
    let toolbar = world.spawn((Name::new("Speech controls"), ChildOf(root), bar)).id();

    for control in CONTROLS {
        let (icon, label) = match control {
            Control::Word(w) => (w.token(), w.token()),
            Control::KeepDraft => unreachable!("draft recovery is in the word row"),
            Control::Address => (
                "broadcast",
                "Address preference. Tab switches between broadcast and selected. A matching name takes priority.",
            ),
            Control::Send => ("send", "Say. Enter."),
            Control::Cancel => ("cancel", "Cancel and discard draft. Escape."),
            Control::Help => ("help", "Keyboard help. F1. Typing returns to the draft."),
        };
        let btn = world
            .spawn((
                Name::new(label),
                control,
                UiPointer::None,
                FocusPolicy::Block,
                Node {
                    width: Val::Px(48.0),
                    height: Val::Px(48.0),
                    flex_shrink: 0.0,
                    border: UiRect::all(Val::Px(3.0)),
                    border_radius: BorderRadius::all(Val::Px(15.0)),
                    align_items: AlignItems::Center,
                    justify_content: JustifyContent::Center,
                    ..default()
                },
                BackgroundColor(ink::WELL),
                bevel(true),
                a11y(Role::Button, label),
                ChildOf(toolbar),
            ))
            .id();
        let g = spawn_icon(world, btn, icons[icon].clone(), if control == Control::Send { 24. } else { 32. });
        world.entity_mut(g).insert(Glyph(control));
        if control == Control::Send {
            world.spawn((SubmitLabel, ui_kit::live_label("Say", 15., ink::PORCELAIN), hidden_decor(), ChildOf(btn)));
        }
    }

    world.spawn((
        AddressLabel,
        ui_kit::live_label("", 14.0, ink::PORCELAIN),
        TextLayout::no_wrap(),
        Node {
            min_width: px(0.),
            max_height: px(48.),
            overflow: Overflow::clip(),
            margin: UiRect::left(px(8.)),
            ..default()
        },
        hidden_decor(),
        ChildOf(toolbar),
    ));
    let status = world
        .spawn((
            Status,
            Name::new("Speech dispatch status"),
            a11y(Role::Status, "No speech dispatch pending"),
            Node {
                width: Val::Px(24.0),
                height: Val::Px(24.0),
                margin: UiRect::left(Val::Auto),
                flex_shrink: 0.0,
                ..default()
            },
            ChildOf(toolbar),
        ))
        .id();
    world.spawn((
        ImageNode::new(icons["pending"].clone()),
        hidden_decor(),
        Node { width: Val::Percent(100.0), height: Val::Percent(100.0), ..default() },
        Visibility::Hidden,
        ChildOf(status),
    ));

    // Keep the word buttons within reach even when a long draft scrolls.
    let mut pal = ui_kit::row(6.0, AlignItems::Center, JustifyContent::Default);
    pal.height = Val::Px(34.0);
    pal.flex_shrink = 0.0;
    let palette = world.spawn((PhrasePalette, pal, ChildOf(root))).id();
    // While speech owns input the player can't select a new source. Make
    // that round trip explicit, without sending or losing the draft.
    let keep = world
        .spawn((
            Control::KeepDraft,
            UiPointer::None,
            FocusPolicy::Block,
            BackgroundColor(Color::srgb(0.16, 0.26, 0.25)),
            bevel(true),
            a11y(Role::Button, "Keep draft and return to the island to select another speaking spot"),
            Node {
                display: Display::None,
                width: Val::Percent(100.0),
                height: px(34.),
                border_radius: BorderRadius::all(px(10.)),
                align_items: AlignItems::Center,
                justify_content: JustifyContent::Center,
                ..default()
            },
            ChildOf(palette),
        ))
        .id();
    world.spawn((ui_kit::live_label("Keep draft", 15., ink::PORCELAIN), hidden_decor(), ChildOf(keep)));
    let mut vp = ui_kit::column(0.0);
    vp.width = Val::Percent(100.0);
    vp.flex_grow = 1.0;
    vp.min_height = Val::Px(0.0);
    vp.padding = UiRect::all(Val::Px(4.0));
    vp.overflow = bevy::ui::Overflow { x: bevy::ui::OverflowAxis::Clip, y: bevy::ui::OverflowAxis::Scroll };
    let viewport = world
        .spawn((
            DraftViewport,
            Name::new("Scrollable speech draft"),
            vp,
            ScrollPosition::default(),
            BackgroundColor(Color::srgb(0.025, 0.040, 0.050)),
            ChildOf(root),
        ))
        .id();

    for w in Word::ALL {
        let btn = world
            .spawn((
                Control::Word(w),
                WordButton,
                UiPointer::None,
                FocusPolicy::Block,
                BackgroundColor(Color::srgb(0.16, 0.26, 0.25)),
                bevel(true),
                a11y(Role::Button, w.token()),
                Node {
                    width: Val::Px(96.0),
                    height: Val::Px(34.0),
                    column_gap: px(7.),
                    border_radius: BorderRadius::all(Val::Px(10.0)),
                    align_items: AlignItems::Center,
                    justify_content: JustifyContent::Center,
                    ..default()
                },
                ChildOf(palette),
            ))
            .id();
        spawn_icon(world, btn, icons[w.token()].clone(), 21.0);
        world.spawn((WordLabel, ui_kit::live_label(w.token(), 15.0, ink::PORCELAIN), hidden_decor(), ChildOf(btn)));
    }

    let mut ea = a11y(
        Role::TextInput,
        "Speech draft. Enter sends, Tab changes the address preference, Escape cancels. A matching name overrides Tab.",
    );
    ea.add_action(AccessibleAction::Focus);
    ea.add_action(AccessibleAction::SetValue);
    world.spawn((
        Name::new("A-Life player Hand speech entry"),
        ProductionSpeechEntryPanel,
        ui_kit::live_label("|", 18.0, ink::PORCELAIN),
        TextLayout::linebreak(bevy::text::LineBreak::WordOrCharacter),
        Node { width: Val::Percent(100.0), flex_shrink: 0.0, ..default() },
        ea,
        Pickable::IGNORE,
        FocusPolicy::Pass,
        ChildOf(viewport),
    ));

    world.spawn((
        Help,
        Name::new("Speech keyboard help"),
        ui_kit::live_label(HELP, 15.0, ink::PORCELAIN),
        Node { width: Val::Percent(100.0), display: Display::None, flex_shrink: 0.0, ..default() },
        a11y(Role::Label, HELP),
        Pickable::IGNORE,
        FocusPolicy::Pass,
        ChildOf(viewport),
    ));
    world.insert_resource(Icons(icons));
}

// Once the composer closes, only inputs carried across the close still belong to it.
// A fresh shortcut can arrive in the same frame as the release of the submit key.
fn capture_held_input(
    open: bool,
    gated: bool,
    keys: &ButtonInput<KeyCode>,
    buttons: &ButtonInput<MouseButton>,
) -> bool {
    (open || gated)
        && (keys.get_pressed().any(|&k| open || !keys.just_pressed(k))
            || buttons.get_pressed().any(|&b| open || !buttons.just_pressed(b)))
}

pub(super) fn collect_input(world: &mut World) {
    naming::collect_input(world);
    let Some(state) = world.get_resource::<ProductionConversationLineageUiState>() else { return };
    let (open, gated) = (state.input_open, state.input_capture_held);
    let next_capture = capture_held_input(open, gated, world.resource(), world.resource());
    if next_capture != gated {
        world.resource_mut::<ProductionConversationLineageUiState>().input_capture_held = next_capture;
    }
    let blocked = world.get_resource::<menu::MenuState>().is_some_and(menu::captures_input_state);
    collect_available_input(world, open, blocked);
}

fn collect_available_input(world: &mut World, open: bool, blocked: bool) {
    let focused = world
        .query_filtered::<&Window, With<bevy::window::PrimaryWindow>>()
        .iter(world)
        .next()
        .is_none_or(|w| w.focused);
    let down = world.resource::<ButtonInput<MouseButton>>().pressed(MouseButton::Left);
    let controls: Vec<_> = world
        .query::<(Entity, &Control, &UiPointer, Option<&Node>)>()
        .iter(world)
        .filter(|(_, _, _, n)| n.is_none_or(|n| n.display != Display::None))
        .map(|(e, c, i, _)| (e, *c, *i))
        .collect();
    let entry = world.query_filtered::<Entity, With<ProductionSpeechEntryPanel>>().iter(world).next();
    let actions = world.resource_scope(|world, mut input: Mut<InputState>| {
        world
            .get_resource::<Messages<ActionRequest>>()
            .map(|m| input.reader.read(m).map(|r| r.0.clone()).collect::<Vec<_>>())
            .unwrap_or_default()
    });
    let prev_down = world.resource::<InputState>().pressed;
    let mut pending = (down && !prev_down)
        .then(|| controls.iter().find_map(|(_, c, i)| (*i == UiPointer::Pressed).then_some(*c)))
        .flatten();
    let speech = world.resource::<ProductionConversationLineageUiState>().naming.is_none();
    for req in actions {
        if !open || blocked || !focused {
            continue;
        }
        if req.action == AccessibleAction::Click {
            let clicked = controls.iter().find_map(|(e, c, _)| (e.to_bits() == req.target_node.0).then_some(*c));
            if clicked == Some(Control::Cancel)
                || (pending != Some(Control::Cancel) && !(speech && pending == Some(Control::Send)))
            {
                pending = clicked.or(pending);
            }
        } else if speech && matches!(pending, Some(Control::Send | Control::Cancel)) {
            continue;
        } else if entry.is_some_and(|e| e.to_bits() == req.target_node.0) {
            if req.action == AccessibleAction::Focus {
                world.resource_mut::<ProductionConversationLineageUiState>().input_help_open = false;
            } else if req.action == AccessibleAction::SetValue {
                if let Some(ActionData::Value(val)) = req.data {
                    let mut st = world.resource_mut::<ProductionConversationLineageUiState>();
                    let is_n = st.naming.is_some();
                    st.input = val.chars().filter(|c| is_n || !c.is_control()).take(MAX_TYPED_CHARS).collect();
                    if let Some(d) = st.naming.as_mut() {
                        d.error = None;
                        d.preedit.clear();
                    }
                    st.input_error = None;
                    if st.input_cue == SpeechInputCue::MissingSpot {
                        st.input_cue = SpeechInputCue::None;
                    }
                    st.input_help_open = false;
                }
            }
        }
    }
    let mut input = world.resource_mut::<InputState>();
    input.pressed = down;
    input.pending = (open && !blocked && focused).then_some(pending).flatten();
}

pub(super) fn apply_controls(
    state: &mut ProductionConversationLineageUiState,
    kb: &ButtonInput<KeyCode>,
    ptr: Option<Control>,
) -> bool {
    if kb.just_pressed(KeyCode::Escape) || ptr == Some(Control::Cancel) {
        state.input_open = false;
        state.input.clear();
        state.input_cue = SpeechInputCue::None;
        state.input_error = None;
        state.input_help_open = false;
        state.status = "Player speech cancelled".into();
        return true;
    }
    if let Some(Control::Word(word)) = ptr.filter(|_| state.naming.is_none()) {
        let tok = word.token();
        let sep = !state.input.is_empty() && !state.input.ends_with(char::is_whitespace);
        if state.input.chars().count() + tok.len() + usize::from(sep) <= MAX_TYPED_CHARS {
            if sep {
                state.input.push(' ');
            }
            state.input.push_str(tok);
            state.input_cue = SpeechInputCue::None;
            state.input_error = None;
            state.input_help_open = false;
        }
    }
    if kb.just_pressed(KeyCode::Tab) || ptr == Some(Control::Address) {
        state.address_selected = !state.address_selected;
    }
    if kb.just_pressed(KeyCode::F1) || ptr == Some(Control::Help) {
        state.input_help_open = !state.input_help_open;
    }
    false
}

fn width(size: Vec2) -> f32 {
    (size.x - 2.0 * INSET).clamp(0.0, WIDTH)
}
fn height(state: &ProductionConversationLineageUiState, size: Vec2, bottom: f32) -> f32 {
    let naming = state.naming.is_some();
    let help = state.input_help_open;
    let draft;
    let (text, font) = if help {
        (if naming { NAME_HELP } else { HELP }, 15.)
    } else {
        draft = entry_text(state);
        (draft.as_str(), 18.)
    };
    let cols = ((width(size) - 26.0) / font).floor().max(1.0) as usize;
    let lines: usize = text.split('\n').map(|s| s.chars().count().max(1).div_ceil(cols)).sum();
    let palette_height = if naming || help { 0. } else { 40. };
    (84.0 + palette_height + lines as f32 * font * 1.3).max(120.0).ceil().min((size.y - bottom - 12.0).max(0.0))
}
fn entry_text(state: &ProductionConversationLineageUiState) -> String {
    match state.naming.as_ref().map(|d| d.preedit.as_str()).filter(|t| !t.is_empty()) {
        Some(p) => format!("{}{p}|", state.input),
        None => speech_entry_text(state),
    }
}
pub(crate) fn composer_height(world: &World, size: Vec2) -> Option<f32> {
    let state = world.get_resource::<ProductionConversationLineageUiState>()?;
    state.input_open.then(|| height(state, size, speech_composer_bottom(world, size)))
}

// The sender resolves a name before consulting Tab. Never use a scene label as a
// parser or as proof of life (a paused rename can predate the next published tick).
#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum Fallback {
    #[default]
    Broadcast,
    Selected(WorldEntityId, OrganismId),
    Unknown,
}

fn fallback(world: &World, prefer_selected: bool) -> Fallback {
    if !prefer_selected {
        return Fallback::Broadcast;
    }
    let Some(selection) = world.get_resource::<Fvr03ProductionVoxelSelectionResource>() else {
        return Fallback::Unknown;
    };
    let Some(target) = selection.selected.filter(|s| s.kind == StableVoxelRefKind::Creature) else {
        return Fallback::Broadcast;
    };
    let Some(scene) = world.get_resource::<Fvr04ProductionCreatureSceneResource>() else {
        return Fallback::Unknown;
    };
    match (target.stable_id, selected_organism(selection, scene)) {
        (Some(id), Some(org)) if scene.sample_for_stable_id(id).is_some_and(|s| s.stable_id == id) => {
            Fallback::Selected(id, org)
        }
        _ => Fallback::Unknown,
    }
}

struct AddressBook<'a> {
    sim: &'a HeadlessWorld,
    frame: &'a crate::bevy_shell::LiveBrainPresentationFrame,
}

impl<'a> AddressBook<'a> {
    fn current(sim: &'a HeadlessWorld, frame: &'a crate::bevy_shell::LiveBrainPresentationFrame) -> Option<Self> {
        (frame.authoritative_world_tick == sim.tick()
            && frame.organism_count() == sim.organism_registry().len()
            && frame.organisms().all(|row| {
                let Some(record) = sim.organism_registry().get(row.organism_id) else { return false };
                record.world_entity_id() == row.world_entity_id
                    && record.lifecycle().is_alive() == row.lifecycle.is_alive()
                    && sim.entity(row.world_entity_id).is_some_and(|obj| {
                        obj.kind == WorldObjectKind::Agent
                            && obj.organism_id == Some(row.organism_id)
                            && obj.consumed == row.object.consumed
                            && obj.label == row.object.label
                    })
            }))
        .then_some(Self { sim, frame })
    }

    fn roster(&self) -> impl Iterator<Item = (WorldEntityId, OrganismId, &'a str)> + 'a {
        self.frame
            .organisms()
            .filter(|r| r.lifecycle.is_alive() && !r.object.consumed)
            .map(|r| (r.world_entity_id, r.organism_id, r.object.label.as_str()))
    }

    // current() already checked registry ownership and lifecycle against the world.
    // Check the two published poses as well: a hand edit can move a body within a tick.
    fn live_position(&self, id: WorldEntityId, org: OrganismId) -> Option<Vec3f> {
        let row = self.frame.organism(id)?;
        let body = self.frame.object(id)?;
        let obj = self.sim.entity(id)?;
        (id.is_valid()
            && org.is_valid()
            && row.organism_id == org
            && row.lifecycle.is_alive()
            && [obj, body, &row.object].into_iter().all(|o| {
                o.id == id
                    && o.kind == WorldObjectKind::Agent
                    && o.organism_id == Some(org)
                    && !o.consumed
                    && o.position == obj.position
            }))
        .then_some(obj.position)
    }

    // Only the explicit addressee matters, even with another creature at the Hand.
    fn distant(&self, world: &World, id: WorldEntityId, org: OrganismId) -> Option<bool> {
        let schedule = world.get_resource::<crate::bevy_shell::ProductionGpuBrainTickScheduleResource>()?;
        if schedule.is_paused()
            || schedule.performance_failed()
            || world.resource::<ProductionConversationLineageUiState>().input_cue != SpeechInputCue::None
            || player_translation_pending(world)
        {
            return None;
        }
        let selection = world.get_resource::<Fvr03ProductionVoxelSelectionResource>()?;
        let spot = selection.selected.filter(|s| s.is_stable())?;
        let source = player_speech_position(selection, self.sim).ok()?;
        if let Some(key) = spot.stable_id {
            match spot.kind {
                StableVoxelRefKind::Creature => {
                    let Fallback::Selected(_, who) = fallback(world, true) else { return None };
                    self.live_position(key, who)?;
                }
                StableVoxelRefKind::Hazard | StableVoxelRefKind::Resource => {
                    let obj = self.frame.object(key)?;
                    if obj.id != key
                        || obj.consumed
                        || obj.position != source
                        || obj.kind == WorldObjectKind::Agent
                        || obj.kind != self.sim.entity(key)?.kind
                        || (spot.kind == StableVoxelRefKind::Hazard && obj.kind != WorldObjectKind::Hazard)
                    {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        // Match alife_world::speech::distance, including height and the excluded boundary.
        let listener = self.live_position(id, org)?;
        let (x, y, z) = (listener.x - source.x, listener.y - source.y, listener.z - source.z);
        let distance = (x * x + y * y + z * z).sqrt();
        distance.is_finite().then_some(distance >= alife_world::DEFAULT_SPEECH_HEARING_RADIUS)
    }

    fn address(&self, input: &str, fallback: Fallback) -> DraftAddress<'a> {
        let Ok((explicit, _)) = resolve_addressed_player_speech(input, self.sim) else {
            return DraftAddress::Ambiguous;
        };
        if let Some(org) = explicit {
            return self
                .roster()
                .find(|&(_, id, _)| id == org)
                .map_or(DraftAddress::Unknown, |(id, org, name)| DraftAddress::Named(name, id, org));
        }
        match fallback {
            Fallback::Broadcast => DraftAddress::Broadcast,
            Fallback::Selected(id, org) => self
                .roster()
                .find(|&(i, o, _)| i == id && o == org)
                .map_or(DraftAddress::Unknown, |(_, _, name)| DraftAddress::Selected(name)),
            Fallback::Unknown => DraftAddress::Unknown,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum DraftAddress<'a> {
    Named(&'a str, WorldEntityId, OrganismId),
    Selected(&'a str),
    Broadcast,
    Ambiguous,
    Unknown,
}

impl DraftAddress<'_> {
    fn labels(&self, pw: f32, prefer_selected: bool, far: bool) -> (String, String) {
        let preference = if prefer_selected { "selected" } else { "broadcast" };
        let (title, detail) = match self {
            Self::Named(name, ..) if far => (format!("To {name}"), "Pick a closer spot"),
            Self::Named(name, ..) => (format!("To {name}"), "Name overrides Tab"),
            Self::Selected(name) => (format!("To {name}"), "Selected · Tab to switch"),
            Self::Broadcast if prefer_selected => ("Broadcast".into(), "No creature selected"),
            Self::Broadcast => ("Broadcast".into(), "Tab to prefer selected"),
            Self::Ambiguous => ("Ambiguous name".into(), "Use a unique name"),
            Self::Unknown => ("Address checked on send".into(), "A name overrides Tab"),
        };
        let description = format!("{title}. {detail}. Tab preference is {preference}.");
        // Reserve the buttons, gaps, panel edges and status icon. Keep the full name in AccessKit.
        let budget = ((pw - 272. - submit_icon_space(pw)) / 14.).floor().max(4.) as usize;
        let visible = if matches!(self, Self::Named(..) | Self::Selected(_)) && title.chars().count() > budget {
            format!("{}…", title.chars().take(budget - 1).collect::<String>())
        } else {
            title
        };
        (format!("{visible}\n{detail}"), description)
    }
}

// Keep roster changes separate from draft layout, scrolling and focus. Compare
// only creature identities and labels, never all island objects on a tick.
fn address_update(
    world: &World,
    sim: Option<&HeadlessWorld>,
    cache: &mut AdaptCache,
    size: Vec2,
) -> Option<(String, String)> {
    let s = world.resource::<ProductionConversationLineageUiState>();
    let resized = cache.size.0 != size.x.to_bits();
    if s.naming.is_some() {
        return (!cache.valid || !cache.naming || resized).then(|| ("Rename".into(), String::new()));
    }
    let book = sim.and_then(|sim| {
        AddressBook::current(sim, &world.get_resource::<LiveBrainPresentationFrameResource>()?.current)
    });
    let fallback = fallback(world, s.address_selected);
    let same_roster = match (&book, &cache.roster) {
        (Some(book), Some(roster)) => book.roster().eq(roster.iter().map(|(i, o, n)| (*i, *o, n.as_str()))),
        (None, None) => true,
        _ => false,
    };
    let same_draft = same_roster && cache.valid && !cache.naming && cache.input == s.input;
    let unchanged = same_draft && !resized && cache.selected == s.address_selected && cache.fallback == fallback;
    if !same_roster {
        cache.roster = book.as_ref().map(|b| b.roster().map(|(i, o, n)| (i, o, n.to_owned())).collect());
    }
    cache.fallback = fallback;
    // The name still overrides Tab after movement or reselection. Recheck the two
    // endpoints without parsing the draft or allocating labels on a steady frame.
    let address = if let (true, Some((id, org))) = (same_draft, cache.named) {
        let book = book.as_ref()?;
        let far = book.distant(world, id, org).unwrap_or(false);
        if unchanged && far == cache.far {
            return None;
        }
        cache.far = far;
        DraftAddress::Named(&book.frame.organism(id)?.object.label, id, org)
    } else {
        if unchanged {
            return None;
        }
        let address = book.as_ref().map_or(DraftAddress::Unknown, |b| b.address(&s.input, fallback));
        cache.named = match address {
            DraftAddress::Named(_, id, org) => Some((id, org)),
            _ => None,
        };
        cache.far = cache.named.and_then(|(id, org)| book.as_ref()?.distant(world, id, org)).unwrap_or(false);
        address
    };
    Some(address.labels(width(size), s.address_selected, cache.far))
}

fn sync_address(world: &mut World, size: Vec2) {
    let update = world.resource_scope(|world, mut input: Mut<InputState>| {
        let sim = world.get_non_send::<ProductionGpuBrainRuntimeResource>().map(|owner| owner.runtime.world());
        address_update(world, sim, &mut input.cache, size)
    });
    let Some((context, description)) = update else { return };
    for (mut label, mut node) in world.query_filtered::<(&mut Text, &mut Node), With<AddressLabel>>().iter_mut(world) {
        set_text_if_changed(&mut label, &context);
        set_display_if_changed(&mut node, if width(size) >= 460. { Display::Flex } else { Display::None });
    }
    type AddressReaders = Or<(With<ProductionSpeechEntryPanel>, With<Help>, With<Control>)>;
    for (mut a, control) in
        world.query_filtered::<(&mut AccessibilityNode, Option<&Control>), AddressReaders>().iter_mut(world)
    {
        if control.is_some_and(|c| *c != Control::Address) {
            continue;
        }
        if description.is_empty() {
            a.clear_description();
        } else if a.description() != Some(description.as_str()) {
            a.set_description(description.as_str());
        }
    }
}

fn player_translation_pending(world: &World) -> bool {
    world
        .get_non_send::<ProductionSpeechTranslationWorker>()
        .is_some_and(|w| w.active_key() == Some(SpeechTranslationJobKey::Player))
}

pub(crate) fn adapt(world: &mut World) {
    naming::sync_ime_window(world);
    if !world.resource::<ProductionConversationLineageUiState>().input_open {
        world.resource_mut::<InputState>().cache.valid = false;
        let mut newly_hidden = false;
        for (mut vis, mut a) in world
            .query_filtered::<(&mut Visibility, &mut AccessibilityNode), With<ProductionSpeechComposerBounds>>()
            .iter_mut(world)
        {
            if *vis != Visibility::Hidden || !a.is_hidden() {
                vis.set_if_neq(Visibility::Hidden);
                a.set_hidden();
                newly_hidden = true;
            }
        }
        if newly_hidden {
            for mut a in world.query_filtered::<&mut AccessibilityNode, Or<(With<ProductionSpeechEntryPanel>, With<Help>, With<Control>, With<Status>)>>().iter_mut(world) { a.set_hidden(); }
            for mut scroll in world.query_filtered::<&mut ScrollPosition, With<DraftViewport>>().iter_mut(world) {
                scroll.0.y = 0.0;
            }
        }
        sync_focus(world, false, false);
        return;
    }

    let size = menu::ui_layout_size(world);
    sync_address(world, size);
    let bottom = speech_composer_bottom(world, size);
    let (size_bits, bottom_bits) = ((size.x.to_bits(), size.y.to_bits()), bottom.to_bits());
    let (help, selected, naming, cue, err, unchanged, changed_data) = {
        let state = world.resource::<ProductionConversationLineageUiState>();
        let (help, selected, naming) = (state.input_help_open, state.address_selected, state.naming.is_some());
        let preedit = state.naming.as_ref().map_or("", |d| d.preedit.as_str());
        let err = state.naming.as_ref().and_then(|d| d.error).or(state.input_error);
        let mut cue = state.input_cue;
        if cue == SpeechInputCue::None && !naming && player_translation_pending(world) {
            cue = SpeechInputCue::Pending;
        }
        let c = &world.resource::<InputState>().cache;
        let unchanged = c.valid
            && c.size == size_bits
            && c.bottom == bottom_bits
            && c.help == help
            && c.selected == selected
            && c.naming == naming
            && c.cue == cue
            && c.error == err
            && c.input == state.input
            && c.preedit == preedit;
        let data = (!unchanged)
            .then(|| (entry_text(state), height(state, size, bottom), state.input.clone(), preedit.to_owned()));
        (help, selected, naming, cue, err, unchanged, data)
    };
    for (ctrl, interaction, mut border) in world.query::<(&Control, &UiPointer, &mut BorderColor)>().iter_mut(world) {
        border.set_if_neq(bevel(
            *interaction != UiPointer::Pressed
                && !(*ctrl == Control::Address && selected)
                && !(*ctrl == Control::Help && help),
        ));
    }
    if unchanged {
        sync_focus(world, true, help);
        return;
    }

    let (text, h, draft, preedit_owned) = changed_data.expect("checked above");
    {
        let c = &mut world.resource_mut::<InputState>().cache;
        c.valid = true;
        c.size = size_bits;
        c.bottom = bottom_bits;
        c.help = help;
        c.selected = selected;
        c.naming = naming;
        c.cue = cue;
        c.error = err;
        c.input.clone_from(&draft);
        c.preedit = preedit_owned;
    }

    let pw = width(size);
    for (mut node, mut vis, mut a) in world
        .query_filtered::<(&mut Node, &mut Visibility, &mut AccessibilityNode), With<ProductionSpeechComposerBounds>>()
        .iter_mut(world)
    {
        node.width = Val::Px(pw);
        node.right = Val::Auto;
        node.left = Val::Px((size.x - pw) * 0.5);
        node.height = Val::Px(h);
        node.bottom = Val::Px(bottom);
        vis.set_if_neq(Visibility::Inherited);
        a.set_label(if naming { "Name the selected individual" } else { "Speech from the Hand" });
        a.clear_hidden();
    }
    for mut scroll in world.query_filtered::<&mut ScrollPosition, With<DraftViewport>>().iter_mut(world) {
        scroll.0.y = if !help { 1_000_000.0 } else { 0.0 };
    }
    for (mut shown, mut node, mut a) in world
        .query_filtered::<(&mut Text, &mut Node, &mut AccessibilityNode), With<ProductionSpeechEntryPanel>>()
        .iter_mut(world)
    {
        set_text_if_changed(&mut shown, &text);
        set_display_if_changed(&mut node, if help { Display::None } else { Display::Flex });
        a.set_value(draft.clone());
        a.set_label(if naming { "Individual name. Up to 32 characters. Enter confirms; Escape cancels." } else { "Speech draft. Enter sends, Tab changes the address preference, Escape cancels. A matching name overrides Tab." });
        if help {
            a.set_hidden();
        } else {
            a.clear_hidden();
        }
    }
    for (mut node, mut a, mut ht) in
        world.query_filtered::<(&mut Node, &mut AccessibilityNode, &mut Text), With<Help>>().iter_mut(world)
    {
        let next = if naming { NAME_HELP } else { HELP };
        set_text_if_changed(&mut ht, next);
        a.set_label(next);
        set_display_if_changed(&mut node, if help { Display::Flex } else { Display::None });
        if help {
            a.clear_hidden();
        } else {
            a.set_hidden();
        }
    }
    for mut node in world.query_filtered::<&mut Node, With<PhrasePalette>>().iter_mut(world) {
        set_display_if_changed(&mut node, if naming || help { Display::None } else { Display::Flex });
    }
    for mut node in world.query_filtered::<&mut Node, With<WordButton>>().iter_mut(world) {
        let width = px(if pw >= 420. { 94. } else { 38. });
        if node.width != width {
            node.width = width;
        }
    }
    for mut node in world.query_filtered::<&mut Node, With<WordLabel>>().iter_mut(world) {
        set_display_if_changed(&mut node, if pw >= 420. { Display::Flex } else { Display::None });
    }

    let empty = draft.trim().is_empty();
    // The arrow on its own looks like an exit. Keep the verb when space runs short.
    let icon_space = submit_icon_space(pw);
    let disabled = Color::srgb(0.55, 0.61, 0.61);
    for (mut label, mut color) in
        world.query_filtered::<(&mut Text, &mut TextColor), With<SubmitLabel>>().iter_mut(world)
    {
        set_text_if_changed(&mut label, if naming { "OK" } else { "Say" });
        color.set_if_neq(TextColor(if empty { disabled } else { ink::PORCELAIN }));
    }
    for (ctrl, mut a, mut node) in world.query::<(&Control, &mut AccessibilityNode, &mut Node)>().iter_mut(world) {
        let needs_spot = cue == SpeechInputCue::MissingSpot && !empty;
        let hide = match ctrl {
            Control::Address => naming,
            Control::KeepDraft => naming || help || !needs_spot,
            Control::Word(_) => naming || help || needs_spot,
            _ => false,
        };
        set_display_if_changed(&mut node, if hide { Display::None } else { Display::Flex });
        match *ctrl {
            Control::Address => {
                a.set_toggled(if selected { Toggled::True } else { Toggled::False });
                a.set_label(if selected {
                    "Prefer the selected creature. Tab changes this preference."
                } else {
                    "Prefer broadcast. Tab changes this preference."
                });
            }
            Control::Help => a.set_toggled(if help { Toggled::True } else { Toggled::False }),
            Control::Send => {
                node.width = px(48. + icon_space);
                node.column_gap = px(4.);
                a.set_label(if naming { "OK. Confirm name. Enter." } else { "Say. Enter." })
            }
            _ => {}
        }
        if *ctrl == Control::Send && empty {
            a.set_disabled();
        } else {
            a.clear_disabled();
        }
        if hide {
            a.set_hidden();
        } else {
            a.clear_hidden();
        }
    }

    world.resource_scope(|world, icons: Mut<Icons>| {
        for (glyph, mut img, mut node) in world.query::<(&Glyph, &mut ImageNode, &mut Node)>().iter_mut(world) {
            if glyph.0 == Control::Send {
                set_display_if_changed(&mut node, if icon_space > 0. { Display::Flex } else { Display::None });
            }
            if glyph.0 == Control::Address {
                let h = &icons.0[if selected { "selected" } else { "broadcast" }];
                if img.image != *h {
                    img.image = h.clone();
                }
            }
            let c = if glyph.0 == Control::Send && empty { disabled } else { Color::WHITE };
            if img.color != c {
                img.color = c;
            }
        }
        let (icon, label) = match cue {
            SpeechInputCue::None => ("pending", "No speech dispatch pending"),
            SpeechInputCue::Pending => ("pending", "Speech translation pending; emission unconfirmed"),
            SpeechInputCue::Failed | SpeechInputCue::MissingSpot => {
                ("failed", err.unwrap_or("Speech could not be sent."))
            }
            SpeechInputCue::Unavailable => ("unavailable", "Speech unavailable."),
        };
        let status = world.query_filtered::<Entity, With<Status>>().single(world).expect("speech status");
        let mut a = world.get_mut::<AccessibilityNode>(status).unwrap();
        a.set_label(label);
        a.set_live(Live::Polite);
        a.clear_hidden();
        let child = world.get::<Children>(status).unwrap()[0];
        let mut img = world.get_mut::<ImageNode>(child).unwrap();
        if img.image != icons.0[icon] {
            img.image = icons.0[icon].clone();
        }
        let mut vis = world.get_mut::<Visibility>(child).unwrap();
        vis.set_if_neq(if cue == SpeechInputCue::None { Visibility::Hidden } else { Visibility::Inherited });
    });
    sync_focus(world, true, help);
}

fn sync_focus(world: &mut World, open: bool, help: bool) {
    let owns = world.resource::<InputState>().owns_focus;
    if !open {
        if owns {
            let prev = world.resource::<InputState>().previous_focus.filter(|e| world.get_entity(*e).is_ok());
            let mut f = world.resource_mut::<InputFocus>();
            crate::production_voxel_renderer::set_input_focus(&mut f, prev);
            world.resource_mut::<InputState>().owns_focus = false;
        }
        return;
    }
    let target = if help {
        world.query::<(Entity, &Control)>().iter(world).find_map(|(e, c)| (*c == Control::Help).then_some(e))
    } else {
        world.query_filtered::<Entity, With<ProductionSpeechEntryPanel>>().iter(world).next()
    };
    if !owns {
        let cur = world.resource::<InputFocus>().get();
        let mut st = world.resource_mut::<InputState>();
        st.previous_focus = cur;
        st.owns_focus = true;
    }
    let mut f = world.resource_mut::<InputFocus>();
    crate::production_voxel_renderer::set_input_focus(&mut f, target);
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[test]
fn draft_address_avoids_guessing_without_a_current_world_and_survives_hidden_labels() {
    let mut world = World::new();
    let mut state = super::speech_completion_state_tests::state();
    state.prepare_typed_speech_fixture("Pip, eat");
    state.input_cue = SpeechInputCue::Pending;
    world.insert_resource(state);
    spawn(&mut world);
    adapt(&mut world);
    let label = world.query_filtered::<Entity, With<AddressLabel>>().single(&world).unwrap();
    let entry = world.query_filtered::<Entity, With<ProductionSpeechEntryPanel>>().single(&world).unwrap();
    assert!(world.get::<Text>(label).unwrap().0.contains("checked on send"));
    world.spawn((Window { resolution: (400, 600).into(), ..default() }, bevy::window::PrimaryWindow));
    apply_controls(&mut world.resource_mut(), &ButtonInput::default(), Some(Control::Address));
    adapt(&mut world);
    assert_eq!(world.get::<Node>(label).unwrap().display, Display::None);
    let a = world.get::<AccessibilityNode>(entry).unwrap();
    assert_eq!(a.value(), Some("Pip, eat"));
    assert!(a.description().is_some_and(|s| s.contains("checked on send") && s.contains("broadcast")));
    assert_eq!(world.resource::<InputFocus>().get(), Some(entry));
    assert_eq!(world.resource::<ProductionConversationLineageUiState>().input_cue, SpeechInputCue::Pending);
    apply_controls(&mut world.resource_mut(), &ButtonInput::default(), Some(Control::Help));
    adapt(&mut world);
    assert!(world.query_filtered::<&Text, With<Help>>().single(&world).unwrap().0.contains("overrides Tab"));
    assert!(world.get::<AccessibilityNode>(entry).unwrap().is_hidden());
}

#[cfg(test)]
#[test]
fn draft_address_follows_sender_precedence_identity_and_live_roster() {
    use alife_core::{BiochemistryState, CreatureGenome, FoundationGeneticIdentity};
    use alife_world::{
        HeadlessScenarioBuilder, StableVoxelObjectRef, VoxelChunkCoord, VoxelTileCoord, WorldOrganismRecord,
    };

    let mut sim = HeadlessScenarioBuilder::new(21)
        .agent("Pip", OrganismId(1), Vec3f::ZERO)
        .agent("猫 Élan", OrganismId(2), Vec3f::new(3., 0., 0.))
        .agent("Pip Junior", OrganismId(3), Vec3f::new(6., 0., 0.))
        .build()
        .unwrap();
    for (name, org) in [("Pip", OrganismId(1)), ("猫 Élan", OrganismId(2)), ("Pip Junior", OrganismId(3))] {
        let genome = CreatureGenome::early_mammal_founder(
            21,
            FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
        )
        .unwrap();
        let pheno = genome.express().unwrap();
        let chem = BiochemistryState::new_with_age(&pheno, Tick::ZERO, Tick::ZERO).unwrap();
        sim.register_organism_record(
            WorldOrganismRecord::new(org, sim.entity_id(name).unwrap(), genome, pheno, chem, Tick::ZERO).unwrap(),
        )
        .unwrap();
    }
    let pip = sim.entity_id("Pip").unwrap();
    let frame = LiveBrainPresentationFrameResource::from_authoritative_world(&sim).unwrap();
    let book = AddressBook::current(&sim, &frame.current).unwrap();
    let selected = Fallback::Selected(pip, OrganismId(1));
    for fallback in [Fallback::Broadcast, selected] {
        for input in ["  猫 ÉLAN, eat ", "creature 2: look", "猫 Élan!"] {
            assert_eq!(
                book.address(input, fallback),
                DraftAddress::Named("猫 Élan", sim.entity_id("猫 Élan").unwrap(), OrganismId(2))
            );
        }
        assert_eq!(book.address("Pip Junior, eat", fallback), DraftAddress::Ambiguous);
    }
    assert_eq!(book.address("look at 猫 Élan", selected), DraftAddress::Selected("Pip"));
    assert_eq!(book.address("Piper", Fallback::Broadcast), DraftAddress::Broadcast);
    assert_eq!(book.address("eat", Fallback::Selected(pip, OrganismId(2))), DraftAddress::Unknown);

    let mut world = World::new();
    world.insert_resource(frame);
    let mut s = super::speech_completion_state_tests::state();
    s.prepare_typed_speech_fixture("eat");
    world.insert_resource(s);
    world.insert_resource(Fvr03ProductionVoxelSelectionResource {
        hovered: None,
        selected: Some(StableVoxelObjectRef {
            kind: StableVoxelRefKind::Tile,
            stable_id: None,
            chunk: VoxelChunkCoord::new(0, 0),
            tile: Some(VoxelTileCoord::new(1, 1)),
        }),
    });
    let size = Vec2::new(520., 600.);
    let mut cache = AdaptCache::default();
    let labels = address_update(&world, Some(&sim), &mut cache, size).unwrap();
    assert_eq!(labels.0, "Broadcast\nNo creature selected");
    cache.valid = true;
    cache.selected = true;
    cache.input = "eat".into();
    cache.size.0 = size.x.to_bits();
    assert!(address_update(&world, Some(&sim), &mut cache, size).is_none());
    sim.rename_agent(pip, "eat").unwrap();
    assert!(address_update(&world, Some(&sim), &mut cache, size).unwrap().0.contains("checked on send"));
    world.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&sim).unwrap());
    assert_eq!(address_update(&world, Some(&sim), &mut cache, size).unwrap().0, "To eat\nName overrides Tab");
    let long = "猫".repeat(32);
    for pw in [460., WIDTH] {
        let (short, full) = DraftAddress::Named(&long, pip, OrganismId(1)).labels(pw, false, false);
        assert!(short.ends_with("…\nName overrides Tab") && full.contains(&long));
    }
}
