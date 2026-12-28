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
const HELP: &str = "Type or pick words. Enter sends from the selected spot.\nTab switches between nearby and selected. A name takes priority.\nEsc discards the draft. F1 returns to it.";
const NAME_HELP: &str = "Use up to 32 characters. Enter confirms the name.\nEsc cancels. F1 returns to the draft.";
const WIDTH: f32 = 640.0;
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
            Control::Address => ("broadcast", "Address: nearby listeners or a name in your draft. Tab toggles selected creature; a name takes precedence."),
            Control::Send => ("send", "Send speech. Enter."),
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
        let g = spawn_icon(world, btn, icons[icon].clone(), 32.0);
        world.entity_mut(g).insert(Glyph(control));
    }

    world.spawn((
        AddressLabel,
        ui_kit::live_label("", 14.0, ink::PORCELAIN),
        Node { margin: UiRect::left(px(8.)), ..default() },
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

    let mut ea = a11y(Role::TextInput, "Speech draft. Enter sends, Tab changes address, Escape cancels. A name in the draft overrides selected addressing.");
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
    let bottom = speech_composer_bottom(world, size);
    let (size_bits, bottom_bits) = ((size.x.to_bits(), size.y.to_bits()), bottom.to_bits());
    let (help, selected, naming, cue, err, unchanged, changed_data) = {
        let state = world.resource::<ProductionConversationLineageUiState>();
        let (help, selected, naming) = (state.input_help_open, state.address_selected, state.naming.is_some());
        let preedit = state.naming.as_ref().map_or("", |d| d.preedit.as_str());
        let err = state.naming.as_ref().and_then(|d| d.error).or(state.input_error);
        let mut cue = state.input_cue;
        if cue == SpeechInputCue::None
            && !naming
            && world
                .get_non_send::<ProductionSpeechTranslationWorker>()
                .is_some_and(|w| w.active_key() == Some(SpeechTranslationJobKey::Player))
        {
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
        a.set_label(if naming { "Individual name. Up to 32 characters. Enter confirms; Escape cancels." } else { "Speech draft. Enter sends, Tab changes address, Escape cancels. A name in the draft overrides selected addressing." });
        if help {
            a.set_hidden();
        } else {
            a.clear_hidden();
        }
    }
    for (mut label, mut node) in world.query_filtered::<(&mut Text, &mut Node), With<AddressLabel>>().iter_mut(world) {
        let context = if naming {
            "Rename"
        } else if selected {
            if pw >= 550. {
                "Prefer selected · Tab to switch"
            } else {
                "Prefer selected"
            }
        } else if pw >= 550. {
            "Nearby listeners · Tab to switch"
        } else {
            "Nearby listeners"
        };
        set_text_if_changed(&mut label, context);
        set_display_if_changed(&mut node, if pw >= 460. { Display::Flex } else { Display::None });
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
                a.set_label(if selected { "Prefer the selected creature when available, otherwise nearby listeners. Tab toggles nearby listeners. A name in the draft takes precedence." } else { "Address nearby listeners or a name in the draft. Tab toggles selected creature." });
            }
            Control::Help => a.set_toggled(if help { Toggled::True } else { Toggled::False }),
            Control::Send => {
                a.set_label(if naming { "Confirm individual name. Enter." } else { "Send speech. Enter." })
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
        for (glyph, mut img) in world.query::<(&Glyph, &mut ImageNode)>().iter_mut(world) {
            if glyph.0 == Control::Address {
                let h = &icons.0[if selected { "selected" } else { "broadcast" }];
                if img.image != *h {
                    img.image = h.clone();
                }
            }
            let c = if glyph.0 == Control::Send && empty { Color::srgb(0.45, 0.50, 0.50) } else { Color::WHITE };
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
