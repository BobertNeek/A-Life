//! The satchel is a projection of the island's stored objects. A slot refers
//! to an entity ID, never to an index that could change on a save or a load.
use super::*;
use crate::player_settings::GameAction;

const SLOTS: usize = 6;
const MAX_ROWS: usize = 3;
const GAP: f32 = 9.;
const PANEL_PAD: f32 = 12.;
const PANEL_BORDER: f32 = 1.5;
const PANEL_GAP: f32 = 9.;
const TOP_BAR_HEIGHT: f32 = 27.;
const CELL_HEIGHT: f32 = 58.;
const CELL_GAP: f32 = 6.;
const DOCK_BORDER: f32 = 1.5;
const HINT_LINE_HEIGHT: f32 = 18.;
const MAX_HINT_CHARS: usize = 57;
const HINT_CHAR_WIDTH: f32 = 8.5;
const INTRO: &str = "Right-click an item, then click the satchel to store it.";
const EMPTY: &str = "Stored clay balls wait here without awakening.";

#[derive(Default)]
pub(super) struct Drawer {
    pub open: bool,
    page: usize,
    per_page: usize,
    reveal: Option<WorldEntityId>,
    message: Option<&'static str>,
    reader: MessageCursor<ActionRequest>,
    #[cfg(feature = "gpu-runtime")]
    pub(super) taken: Option<(WorldEntityId, &'static str)>,
}

#[derive(Component)]
pub(super) struct Bag;
#[derive(Component)]
struct Panel;
#[derive(Component)]
struct Title;
#[derive(Component)]
struct Hint;
#[derive(Component)]
struct Empty;
#[derive(Component)]
struct Rows;
#[derive(Component)]
struct Cell(usize);
#[derive(Component)]
struct NameOf(usize);
#[derive(Component)]
struct Info(usize);
#[derive(Component)]
struct Icon(usize);
#[derive(Component)]
struct Swatch(usize, usize);
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
enum Button {
    Bag,
    Close,
    Previous,
    Next,
    Take(WorldEntityId),
}

#[derive(Default)]
pub(super) struct Event {
    pub captured: bool,
    pub acted: bool,
}

struct Entry {
    id: WorldEntityId,
    label: String,
    detail: String,
    icon: Handle<Image>,
    colours: Option<[[u8; 3]; 3]>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Layout {
    width: f32,
    columns: usize,
    rows: usize,
    cell_width: f32,
}

impl Layout {
    fn per_page(self) -> usize {
        self.rows * self.columns
    }
}

struct Page {
    count: usize,
    index: usize,
    total: usize,
    visible: Vec<Entry>,
}

fn panel_layout_for(viewport: Vec2, dock: Vec2, safe_bottom: f32) -> Layout {
    let width = (dock.x - 4.).min(482.);
    let columns = if width < 430. { 1 } else { 2 };
    let inner_width = (width - 2. * (PANEL_PAD + PANEL_BORDER)).max(1.);
    let chars_per_line = (inner_width / HINT_CHAR_WIDTH).floor().max(1.) as usize;
    let hint_lines = MAX_HINT_CHARS.div_ceil(chars_per_line).max(2);
    let chrome =
        2. * (PANEL_BORDER + PANEL_PAD) + TOP_BAR_HEIGHT + 2. * PANEL_GAP + hint_lines as f32 * HINT_LINE_HEIGHT;
    // Panel sits above DockRoot's padding box (safe_bottom + DOCK_BORDER + dock.y + GAP)
    // and keeps the matching top safe margin (safe_bottom = BOTTOM + safe_inset_y).
    let available = viewport.y - (safe_bottom + DOCK_BORDER + dock.y + GAP) - safe_bottom;
    let rows = ((available - chrome + CELL_GAP) / (CELL_HEIGHT + CELL_GAP)).floor().clamp(1., MAX_ROWS as f32) as usize;
    let cell_width = (width - 28. - (columns - 1) as f32 * CELL_GAP) / columns as f32;
    Layout { width, columns, rows, cell_width }
}

fn panel_layout(world: &mut World, dock: Vec2) -> Layout {
    let viewport = menu::ui_layout_size(world);
    let safe_bottom = dock_bottom(world, viewport);
    panel_layout_for(viewport, dock, safe_bottom)
}

pub(in crate::production_voxel_renderer) fn food_detail(
    variety: alife_world::FoodVariety,
    stage: alife_world::FoodStage,
    bites: u8,
    count_suffix: &str,
) -> String {
    use alife_world::{FoodStage, FoodVariety};
    if matches!(variety, FoodVariety::VenomPuffShroom | FoodVariety::SpoiledFood) {
        return "Causes discomfort".into();
    }
    let age = match stage {
        FoodStage::Fresh => "Fresh",
        FoodStage::Aging => "Aging",
        FoodStage::Spoiled | FoodStage::Composted => return "Spoiled".into(),
    };
    format!("{age} · {bites} {}{count_suffix}", if bites == 1 { "bite" } else { "bites" })
}

pub(in crate::production_voxel_renderer) fn food_name(variety: alife_world::FoodVariety) -> &'static str {
    use alife_world::FoodVariety::*;
    match variety {
        Root | SweetRoot => "Sweet root",
        Fruit | LanternPear => "Lantern pear",
        Sunberry => "Sunberry",
        SunFig => "Sun fig",
        GoldenPeach => "Golden peach",
        HoneyMelon => "Honey melon",
        LotusBulb => "Lotus bulb",
        Seed | MeadowSeed => "Meadow seed",
        HearthAcorn => "Hearth acorn",
        PineNut => "Pine nut",
        GoldenChantrelle => "Golden chanterelle",
        SalveMoss => "Salve moss",
        AlpineStarBerry => "Star berry",
        VenomPuffShroom => "Venom puff",
        SpoiledFood => "Spoiled food",
    }
}

fn entry(world: &World, item: &alife_world::StoredItem) -> Entry {
    use alife_world::island_dressing::IslandCareKind as Care;
    use alife_world::FoodVariety::*;
    let ball = item.egg.as_ref().and_then(|e| e.form.as_deref());
    let colours = ball.map(|bp| {
        let coat = bp.variants.as_ref().map_or(&bp.coat, |v| &v.baby.coat);
        [coat.primary_rgb, coat.secondary_rgb, coat.accent_rgb]
    });
    let (label, detail, icon) = match item.care.map(|c| c.kind) {
        Some(Care::Egg) => {
            (ball.map(|b| b.name.trim()).filter(|n| !n.is_empty()).unwrap_or("Clay ball"), "Awakening paused", "clay")
        }
        Some(Care::Doll) => ("Woven doll", "Toy", "toy"),
        Some(Care::BellWheel) => ("Bell wheel", "Toy", "toy"),
        Some(Care::LeafBoat) => ("Leaf boat", "Toy", "toy"),
        Some(Care::Lantern) => ("Camp lantern", "Tool", "tool"),
        Some(Care::Nest) => ("Woven nest", "Tool", "tool"),
        None if item.object.kind == WorldObjectKind::Ball
            && alife_world::is_player_plaything_label(&item.object.label) =>
        {
            ("Offered ball", "Care dock toy", "toy")
        }
        _ if item.object.kind == WorldObjectKind::Ball => ("Stitched ball", "Toy", "toy"),
        _ if item.object.kind == WorldObjectKind::Food => {
            let variety = item.food.map(|f| f.visible_variety());
            let name = variety.map_or("Food", food_name);
            (name, "Food", if matches!(variety, Some(Fruit | LanternPear)) { "pick" } else { "food" })
        }
        _ => (item.object.label.as_str(), "Tool", "tool"),
    };
    // Keep the Studio and Kiln number visible even for two identical
    // designs with the same long name. Only shorten the display copy.
    let mut title = if item.egg.is_some() { format!("#{} ", item.object.id.raw()) } else { String::new() };
    let room = 17_usize.saturating_sub(title.len());
    let mut name = label.trim().chars().map(|c| if c.is_control() { ' ' } else { c });
    title.extend(name.by_ref().take(room));
    if room > 0 && name.next().is_some() {
        title.pop();
        title.push('…');
    }
    let label = title;
    let detail =
        item.food.map_or_else(|| detail.to_owned(), |f| food_detail(f.visible_variety(), f.stage, f.bites_left, ""));
    Entry { id: item.object.id, label, detail, icon: relief(world, icon), colours }
}

pub(super) fn spawn(world: &mut World, root: Entity) {
    let id = world
        .spawn((
            Bag,
            Button::Bag,
            Name::new("Hand satchel"),
            key_frame(),
            ChildOf(root),
            skin::label(Role::Button, "Open satchel or store the held item"),
        ))
        .id();
    world.get_mut::<Node>(id).unwrap().margin.left = px(7);
    world.spawn((key_face(relief(world, "satchel")), ChildOf(id)));
    hotkey_badge(world, id, GameAction::Inventory);
    skin::tooltip(world, id, "Satchel", false);

    let panel = world
        .spawn((
            Panel,
            DockPopup,
            ChildOf(root),
            UiPointer::None,
            FocusPolicy::Block,
            Name::new("Satchel drawer"),
            skin::label(Role::Group, "Satchel"),
            BackgroundColor(skin::PANEL),
            BorderColor::all(skin::BRONZE),
            skin::shadow(),
            GlobalZIndex(88),
            Node {
                display: Display::None,
                position_type: PositionType::Absolute,
                right: px(-1),
                bottom: px(HEIGHT + GAP),
                width: px(480),
                flex_direction: FlexDirection::Column,
                padding: UiRect::all(px(PANEL_PAD)),
                row_gap: px(PANEL_GAP),
                ..skin::border(PANEL_BORDER, 15.)
            },
        ))
        .id();
    let top = world
        .spawn((
            ChildOf(panel),
            skin::decoration(),
            Node { width: percent(100), align_items: AlignItems::Center, column_gap: px(6), ..default() },
        ))
        .id();
    world.spawn((Title, skin::text("Satchel", 17.), ChildOf(top), Node { flex_grow: 1., ..default() }));
    for (btn, text, label) in [
        (Button::Previous, "‹", "Previous page"),
        (Button::Next, "›", "Next page"),
        (Button::Close, "×", "Close inventory"),
    ] {
        let id = world
            .spawn((
                btn,
                ChildOf(top),
                UiPointer::None,
                FocusPolicy::Block,
                skin::button(30., TOP_BAR_HEIGHT),
                skin::label(Role::Button, label),
                BackgroundColor(skin::WELL),
                BorderColor::all(skin::SEAM),
            ))
            .id();
        world.spawn((skin::text(text, 18.), ChildOf(id)));
    }
    let rows = world
        .spawn((
            Rows,
            ChildOf(panel),
            skin::decoration(),
            Node {
                width: percent(100),
                flex_wrap: FlexWrap::Wrap,
                row_gap: px(CELL_GAP),
                column_gap: px(CELL_GAP),
                ..default()
            },
        ))
        .id();
    for i in 0..SLOTS {
        let cell = world
            .spawn((
                Cell(i),
                ChildOf(rows),
                UiPointer::None,
                FocusPolicy::Block,
                skin::label(Role::Button, "Take item"),
                BackgroundColor(skin::WELL),
                BorderColor::all(skin::SEAM),
                Node {
                    display: Display::None,
                    width: px(222),
                    height: px(CELL_HEIGHT),
                    padding: UiRect::all(px(5)),
                    column_gap: px(8),
                    align_items: AlignItems::Center,
                    ..skin::border(1., 9.)
                },
            ))
            .id();
        world.spawn((
            Icon(i),
            ChildOf(cell),
            skin::decoration(),
            ImageNode::default(),
            Node { width: px(44), height: px(44), flex_shrink: 0., ..default() },
        ));
        let text = world
            .spawn((
                ChildOf(cell),
                skin::decoration(),
                Node { flex_direction: FlexDirection::Column, row_gap: px(1), overflow: Overflow::clip(), ..default() },
            ))
            .id();
        world.spawn((NameOf(i), ChildOf(text), skin::text("", 14.), TextLayout::no_wrap()));
        let detail = world.spawn((Info(i), ChildOf(text), skin::text("", 12.), TextLayout::no_wrap())).id();
        world.entity_mut(detail).insert(TextColor(Color::srgb_u8(219, 179, 140)));
        let samples = world.spawn((ChildOf(text), skin::decoration(), Node { column_gap: px(2), ..default() })).id();
        for j in 0..3 {
            world.spawn((
                Swatch(i, j),
                ChildOf(samples),
                skin::decoration(),
                BackgroundColor(Color::NONE),
                Node { width: px(22), height: px(5), ..skin::border(0., 2.) },
            ));
        }
    }
    world.spawn((Empty, ChildOf(panel), skin::text(INTRO, 14.)));
    let hint = world.spawn((Hint, ChildOf(panel), skin::text(EMPTY, 13.))).id();
    world.entity_mut(hint).insert(TextColor(Color::srgb_u8(223, 184, 146)));
}

// Only a successful take reaches here. A held fruit cannot pass orchard_offering
// yet, and loose pears share the same variety as a real harvest.
#[cfg(feature = "gpu-runtime")]
fn take_hint(scene: &alife_world::HeadlessWorld, id: WorldEntityId) -> Option<&'static str> {
    use alife_world::FoodVariety::{Fruit, LanternPear};
    let object = scene.entity(id)?;
    match object.kind {
        WorldObjectKind::Ball
            if scene.island_care(id).is_none() && alife_world::is_player_plaything_label(&object.label) =>
        {
            Some("Click clear ground to set it down. Shift + right-drag the ball, then release to roll.")
        }
        WorldObjectKind::Food
            if scene.ecology().orchard_beds.iter().any(|bed| bed.last_fruit == Some(id) && !bed.offered)
                && scene.island_food(id).is_none_or(|f| matches!(f.visible_variety(), Fruit | LanternPear))
                && scene.organism_registry().iter().any(|r| r.lifecycle().is_alive()) =>
        {
            Some("Set it down near a creature. Select them, then click the pear beside the satchel.")
        }
        #[cfg(feature = "production-voxel-frontend")]
        WorldObjectKind::Token if scene.island_dressing_state()?.eggs.get(&id.raw())?.hatch_at != Tick::ZERO => {
            let village = scene.village_snapshot();
            let kiln = alife_world::sanctuary::Building::Kiln.asset();
            village
                .pieces
                .iter()
                .any(|(&n, p)| p.kind == kiln && village.progress(n) >= 1.)
                .then_some("It can’t awaken while held. Click clear ground, then choose Load ball at the Kiln.")
        }
        _ => None,
    }
}

#[cfg(feature = "gpu-runtime")]
fn take_failure(scene: &alife_world::HeadlessWorld, id: WorldEntityId, error: GameAppShellError) -> &'static str {
    use alife_core::ScaffoldContractError::{InvalidActionDecision, InvalidBounds, InvalidId};

    // The world rejects an occupied hand and a full island with the same error, in that order.
    match error {
        GameAppShellError::Core(InvalidActionDecision)
            if scene.player_held_object().is_some() || scene.led_creature().is_some() =>
        {
            "Free your hand before taking an item."
        }
        GameAppShellError::Core(InvalidActionDecision)
            if scene.object_count() >= scene.ecology().config.max_world_objects =>
        {
            "Island full. Store loose items in the satchel."
        }
        GameAppShellError::Core(InvalidBounds) => "Find some clear ground and try again.",
        GameAppShellError::Core(InvalidId)
            if !scene.island_dressing_state().is_some_and(|s| s.satchel.contains_key(&id.raw())) =>
        {
            "Item no longer stored. Reopen the satchel."
        }
        _ => "Couldn’t take this item. It’s still in the satchel.",
    }
}

#[cfg(feature = "gpu-runtime")]
fn transfer(world: &mut World, id: WorldEntityId, taking: bool) -> Result<(), &'static str> {
    let point =
        world.get_resource::<god_hand::HandInteraction>().and_then(|h| h.ground).map(|p| Vec3f::new(p.x, p.y, p.z));
    let Some(mut r) = world.get_non_send_mut::<ProductionGpuBrainRuntimeResource>() else {
        return Err("The island is busy. Try again in a moment.");
    };
    if taking {
        r.runtime.take_stored_item(id, point).map_err(|error| take_failure(r.runtime.world(), id, error))?;
        let hint = take_hint(r.runtime.world(), id);
        world.resource_mut::<god_hand::HandInteraction>().pin(id);
        world.resource_mut::<State>().drawer.taken = hint.map(|text| (id, text));
    } else {
        if !r.runtime.world().can_store_held_item(id) {
            return Err("Only loose food, tools, toys and clay balls fit here.");
        }
        r.runtime.store_held_item(id).map_err(|_| "This item could not be stored.")?;
        world.resource_mut::<god_hand::HandInteraction>().stored();
        let mut selection = world.resource_mut::<Fvr03ProductionVoxelSelectionResource>();
        if selection.hovered.is_some_and(|s| s.stable_id == Some(id)) {
            selection.hovered = None;
        }
        if selection.selected.is_some_and(|s| s.stable_id == Some(id)) {
            selection.selected = None;
        }
    }
    let _ = world.try_resource_scope(|world, mut frame: Mut<LiveBrainPresentationFrameResource>| {
        frame.refresh_world_objects(world.non_send::<ProductionGpuBrainRuntimeResource>().runtime.world());
    });
    Ok(())
}

#[cfg(not(feature = "gpu-runtime"))]
fn transfer(_: &mut World, _: WorldEntityId, _: bool) -> Result<(), &'static str> {
    Err("The satchel is available on the island.")
}

pub(super) fn collect(world: &mut World, blocked: bool, click: bool) -> Event {
    let open = world.resource::<State>().drawer.open;
    let mut over = open && world.query_filtered::<&UiPointer, With<Panel>>().iter(world).any(|p| *p != UiPointer::None);
    let mut on_bag = false;
    let mut action = None;
    for (&btn, pointer, node) in world.query::<(&Button, &UiPointer, Option<&Node>)>().iter(world) {
        if (btn == Button::Bag || open)
            && node.is_none_or(|n| n.display != Display::None)
            && *pointer != UiPointer::None
        {
            on_bag |= btn == Button::Bag;
            over = true;
            if click && *pointer == UiPointer::Pressed {
                action = Some(btn);
            }
        }
    }
    let mut buttons = world.query::<(Entity, &Button, Option<&Node>)>();
    let request = world.resource_scope(|world, mut state: Mut<State>| {
        let events = world.get_resource::<Messages<ActionRequest>>()?;
        let mut last = None;
        for req in state.drawer.reader.read(events) {
            if req.0.action == AccessibleAction::Click {
                last = buttons
                    .iter(world)
                    .find_map(|(e, &b, n)| {
                        (e.to_bits() == req.0.target_node.0
                            && (open || b == Button::Bag)
                            && n.is_none_or(|n| n.display != Display::None))
                        .then_some(b)
                    })
                    .or(last);
            }
        }
        last
    });
    if blocked {
        if open {
            world.resource_mut::<State>().drawer.open = false;
        }
        return Event::default();
    }
    let keys = world.get_resource::<ButtonInput<KeyCode>>();
    let shortcut = keys.is_some_and(|k| {
        !ux_input::system_chord(k)
            && settings_runtime::is_action_just_pressed(
                world.get_resource::<settings_runtime::PlayerSettingsState>(),
                k,
                GameAction::Inventory,
            )
    });
    let hand = world.get_resource::<god_hand::HandInteraction>();
    let held = hand.and_then(|h| h.held);
    // Never turn the tail of an interrupted drag or Take click into a transfer.
    let drop_on_bag = hand.is_some_and(god_hand::HandInteraction::dragging_item)
        && on_bag
        && !world.resource::<State>().release_gate
        && world.resource::<ButtonInput<MouseButton>>().just_released(MouseButton::Left);
    action = action.or(request);
    if shortcut || drop_on_bag {
        action = Some(Button::Bag);
    }
    let escape = open && keys.is_some_and(|k| k.just_pressed(KeyCode::Escape));
    if escape {
        world.resource_mut::<ButtonInput<KeyCode>>().clear_just_pressed(KeyCode::Escape);
        action = Some(Button::Close);
    }
    let dismissed = open && !over && click && action.is_none();
    if dismissed {
        world.resource_mut::<State>().drawer.open = false;
    }
    if let Some(cmd) = action {
        let mut show = true;
        let mut message = None;
        let mut reveal = None;
        match cmd {
            Button::Bag => {
                if let Some(id) = held {
                    message = Some(match transfer(world, id, false) {
                        Ok(()) => {
                            reveal = Some(id);
                            "Stored. Select an item to take it back."
                        }
                        Err(reason) => reason,
                    });
                } else {
                    show = !open;
                }
            }
            Button::Close => show = false,
            Button::Previous | Button::Next => {}
            Button::Take(id) => match transfer(world, id, true) {
                Ok(()) => show = false,
                Err(reason) => message = Some(reason),
            },
        }
        let mut dock = world.resource_mut::<State>();
        #[cfg(feature = "gpu-runtime")]
        if show || matches!(cmd, Button::Take(_)) {
            dock.hand_focus = None;
            dock.framing = None;
        }
        let drawer = &mut dock.drawer;
        drawer.open = show;
        drawer.message = message;
        drawer.reveal = reveal;
        drawer.page = match cmd {
            Button::Previous => drawer.page.saturating_sub(1),
            Button::Next => drawer.page.saturating_add(1),
            // Resume after closing or taking. project_page clamps an emptied last
            // page and still reveals newly stored items by ID.
            _ => drawer.page,
        };
    }
    // Escape is consumed above. Only a pointer over the UI should still own the cursor.
    // Clicking outside closes the drawer without grabbing the object behind it.
    // Still allow a direct click on another visible tool.
    Event { captured: dismissed || over || (action.is_some() && !escape), acted: action.is_some() }
}

fn sync_panel(world: &mut World, dock: Vec2, open: bool) -> Option<Layout> {
    let layout = open.then(|| panel_layout(world, dock));
    let mut just_closed = false;
    for (mut n, mut ptr) in world.query_filtered::<(&mut Node, &mut UiPointer), With<Panel>>().iter_mut(world) {
        if let Some(layout) = layout {
            set_display_if_changed(&mut n, Display::Flex);
            if n.width != px(layout.width) || n.bottom != px(dock.y + GAP) {
                n.width = px(layout.width);
                n.bottom = px(dock.y + GAP);
            }
        } else if n.display != Display::None {
            n.display = Display::None;
            ptr.set_if_neq(UiPointer::None);
            just_closed = true;
        }
    }
    if just_closed {
        for mut ptr in
            world.query_filtered::<&mut UiPointer, (Or<(With<Button>, With<Cell>)>, Without<Bag>)>().iter_mut(world)
        {
            ptr.set_if_neq(UiPointer::None);
        }
    }
    layout
}

fn project_page(
    world: &World,
    stored: Option<&BTreeMap<u64, alife_world::StoredItem>>,
    drawer: &Drawer,
    per_page: usize,
) -> Page {
    let count = stored.map_or(0, BTreeMap::len);
    let total = count.div_ceil(per_page).max(1);
    // IDs are assigned at spawn, so storing an older harvest can put it
    // several pages behind newer items. When viewport height or width changes
    // rows or columns, preserve the scroll position unless revealing an item.
    let reveal_page =
        drawer.reveal.and_then(|id| stored?.keys().rev().position(|&key| key == id.raw())).map(|slot| slot / per_page);
    let index = if let Some(target) = reveal_page {
        target
    } else if drawer.per_page > 0 && drawer.per_page != per_page {
        drawer.page.saturating_mul(drawer.per_page) / per_page
    } else {
        drawer.page
    }
    .min(total - 1);
    let visible = stored
        .into_iter()
        .flat_map(|s| s.values().rev())
        .skip(index * per_page)
        .take(per_page)
        .map(|s| entry(world, s))
        .collect();
    Page { count, index, total, visible }
}

fn apply_page(world: &mut World, layout: Layout, page: &Page) {
    let per_page = layout.per_page();
    let (message, reveal) = {
        let drawer = &world.resource::<State>().drawer;
        (drawer.message, drawer.reveal)
    };
    if reveal.is_some()
        || world.resource::<State>().drawer.page != page.index
        || world.resource::<State>().drawer.per_page != per_page
    {
        let drawer = &mut world.resource_mut::<State>().drawer;
        drawer.page = page.index;
        drawer.per_page = per_page;
        drawer.reveal = None;
    }
    let title = if page.total > 1 {
        format!("Satchel    {} / {}", page.index + 1, page.total)
    } else {
        format!("Satchel    {}", page.count)
    };
    let held = world.get_resource::<god_hand::HandInteraction>().is_some_and(|h| h.held.is_some());
    let hint = message.unwrap_or(if held {
        "Select the satchel to store the held item."
    } else if page.count == 0 {
        EMPTY
    } else {
        "Select an item to hold it, then click where it should go."
    });
    for mut text in world.query_filtered::<&mut Text, With<Title>>().iter_mut(world) {
        set_text_if_changed(&mut text, &title);
    }
    for mut text in world.query_filtered::<&mut Text, With<Hint>>().iter_mut(world) {
        set_text_if_changed(&mut text, hint);
    }
    for mut n in world.query_filtered::<&mut Node, With<Empty>>().iter_mut(world) {
        set_display_if_changed(&mut n, if page.count == 0 { Display::Flex } else { Display::None });
    }
    for mut n in world.query_filtered::<&mut Node, With<Rows>>().iter_mut(world) {
        set_display_if_changed(&mut n, if page.count == 0 { Display::None } else { Display::Flex });
    }
    let mut assignments = vec![];
    for (entity, slot, cmd, mut node, mut ptr, mut a11y) in world
        .query::<(Entity, &Cell, Option<&Button>, &mut Node, &mut UiPointer, &mut AccessibilityNode)>()
        .iter_mut(world)
    {
        let next = page.visible.get(slot.0);
        set_display_if_changed(&mut node, if next.is_some() { Display::Flex } else { Display::None });
        if next.is_none() {
            ptr.set_if_neq(UiPointer::None);
        }
        if node.width != px(layout.cell_width) {
            node.width = px(layout.cell_width);
        }
        if let Some(item) = next {
            let label = format!("Take {}. {}.", item.label, item.detail);
            if a11y.label() != Some(label.as_str()) {
                a11y.set_label(label);
            }
        }
        let next = next.map(|item| Button::Take(item.id));
        if cmd.copied() != next {
            assignments.push((entity, next));
        }
    }
    for (e, next) in assignments {
        if let Some(cmd) = next {
            world.entity_mut(e).insert(cmd);
        } else {
            world.entity_mut(e).remove::<Button>();
        }
    }
    for (cmd, mut ptr, mut bg, mut border, mut n) in world
        .query_filtered::<(&Button, &mut UiPointer, &mut BackgroundColor, &mut BorderColor, &mut Node), Without<Bag>>()
        .iter_mut(world)
    {
        if matches!(cmd, Button::Next | Button::Previous) {
            let valid = if *cmd == Button::Next { page.index + 1 < page.total } else { page.index > 0 };
            set_display_if_changed(&mut n, if valid { Display::Flex } else { Display::None });
            if !valid {
                ptr.set_if_neq(UiPointer::None);
            }
        }
        bg.set_if_neq(BackgroundColor(skin::button_color(*ptr, false)));
        border.set_if_neq(BorderColor::all(if *ptr == UiPointer::None { skin::SEAM } else { skin::AMBER }));
    }
    for (slot, mut text) in world.query::<(&NameOf, &mut Text)>().iter_mut(world) {
        if let Some(item) = page.visible.get(slot.0) {
            set_text_if_changed(&mut text, &item.label);
        }
    }
    for (slot, mut text) in world.query::<(&Info, &mut Text)>().iter_mut(world) {
        if let Some(item) = page.visible.get(slot.0) {
            set_text_if_changed(&mut text, &item.detail);
        }
    }
    for (slot, mut img) in world.query::<(&Icon, &mut ImageNode)>().iter_mut(world) {
        if let Some(item) = page.visible.get(slot.0) {
            if img.image != item.icon {
                img.image = item.icon.clone();
            }
        }
    }
    for (s, mut bg, mut n) in world.query::<(&Swatch, &mut BackgroundColor, &mut Node)>().iter_mut(world) {
        if let Some(colours) = page.visible.get(s.0).and_then(|e| e.colours) {
            let [r, g, b] = colours[s.1];
            bg.set_if_neq(BackgroundColor(Color::srgb_u8(r, g, b)));
            set_display_if_changed(&mut n, Display::Flex);
        } else {
            set_display_if_changed(&mut n, Display::None);
        }
    }
}

pub(super) fn sync(world: &mut World, dock: Vec2, hidden: bool) {
    // Retire even behind another screen. A later pickup (or restored hold)
    // of this same item is not a new satchel take.
    #[cfg(feature = "gpu-runtime")]
    if let Some((id, _)) = world.resource::<State>().drawer.taken {
        if hidden || world.get_resource::<god_hand::HandInteraction>().and_then(|h| h.held) != Some(id) {
            world.resource_mut::<State>().drawer.taken = None;
        }
    }
    // Shaper owns input while open, so collect() cannot close the drawer
    // during this switch. Do not let a hidden inventory reclaim Escape.
    #[cfg(feature = "production-voxel-frontend")]
    if hidden
        && world.resource::<State>().drawer.open
        && world.get_resource::<shaper::Tray>().is_some_and(|t| t.active())
    {
        world.resource_mut::<State>().drawer.open = false;
    }
    let open = world.resource::<State>().drawer.open && !hidden;
    let Some(layout) = sync_panel(world, dock, open) else { return };
    // The worker can own the runtime between ticks. An absent snapshot
    // must not blank the drawer, reset the page or discard its slot IDs.
    #[cfg(feature = "gpu-runtime")]
    if world.get_non_send::<ProductionGpuBrainRuntimeResource>().is_none() {
        if let Some(message) = world.resource::<State>().drawer.message {
            for mut text in world.query_filtered::<&mut Text, With<Hint>>().iter_mut(world) {
                set_text_if_changed(&mut text, message);
            }
        }
        return;
    }
    #[cfg(feature = "gpu-runtime")]
    let page = {
        let stored = world
            .get_non_send::<ProductionGpuBrainRuntimeResource>()
            .and_then(|r| r.runtime.world().island_dressing_state())
            .map(|s| &s.satchel);
        project_page(world, stored, &world.resource::<State>().drawer, layout.per_page())
    };
    #[cfg(not(feature = "gpu-runtime"))]
    let page = project_page(world, None, &world.resource::<State>().drawer, layout.per_page());
    apply_page(world, layout, &page);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn satchel_food_distinguishes_meals_from_discomfort() {
        use alife_world::{FoodStage::*, FoodVariety::*};
        assert_eq!(food_detail(LanternPear, Fresh, 1, ""), "Fresh · 1 bite");
        assert_eq!(food_detail(HoneyMelon, Aging, 2, ""), "Aging · 2 bites");
        assert_eq!(food_detail(SpoiledFood, Spoiled, 1, ""), "Causes discomfort");
        assert_eq!(food_detail(VenomPuffShroom, Fresh, 1, ""), "Causes discomfort");
        assert_eq!(food_detail(VenomPuffShroom, Fresh, 1, " left"), "Causes discomfort");
        assert_eq!(food_detail(LanternPear, Composted, 1, " left"), "Spoiled");
    }

    #[test]
    fn satchel_distinguishes_the_offered_ball_from_island_toys() {
        use alife_world::island_dressing::IslandCareKind;
        let mut scene = super::super::tests::authoritative_world();
        scene.enable_island_v2_for_new_game().unwrap();
        let offered = scene.offer_player_play(OrganismId(1)).unwrap();
        let care = &scene.island_dressing_state().unwrap().care;
        let island_toy = |kind| care.iter().find_map(|(&id, c)| (c.kind == kind).then_some(WorldEntityId(id))).unwrap();
        let ball = island_toy(IslandCareKind::Ball);
        let wheel = island_toy(IslandCareKind::BellWheel);
        for id in [ball, wheel, offered] {
            scene.begin_player_hold(id).unwrap();
            scene.store_held_item(id).unwrap();
        }
        let mut app = super::super::tests::layout_app(Vec2::new(640., 360.));
        let w = app.world_mut();
        w.resource_mut::<State>().drawer.open = true;
        sync_stored(w, &scene.island_dressing_state().unwrap().satchel);
        for (id, expected) in [
            (offered, "Take Offered ball. Care dock toy."),
            (ball, "Take Stitched ball. Toy."),
            (wheel, "Take Bell wheel. Toy."),
        ] {
            let (_, label) =
                w.query::<(&Button, &AccessibilityNode)>().iter(w).find(|(b, _)| **b == Button::Take(id)).unwrap();
            assert_eq!(label.label(), Some(expected));
        }
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn only_a_retrieved_offer_explains_setting_down_and_rolling() {
        let mut scene = super::super::tests::authoritative_world();
        scene.enable_island_v2_for_new_game().unwrap();
        for (label, offered) in [(alife_world::PLAYER_PLAYTHING_LABELS[3], true), ("player-plaything-extra", false)] {
            let id = scene.spawn_toy(label, Vec3f::new(97.5, 0., 186.5), true).unwrap();
            scene.begin_player_hold(id).unwrap();
            scene.store_held_item(id).unwrap();
            assert_eq!(take_hint(&scene, id), None);
            scene.take_stored_item(id, None).unwrap();
            assert_eq!(
                take_hint(&scene, id),
                offered
                    .then_some("Click clear ground to set it down. Shift + right-drag the ball, then release to roll.")
            );
            scene.store_held_item(id).unwrap();
        }
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn only_an_unoffered_harvest_gets_the_garden_hint() {
        let mut scene = super::super::tests::authoritative_world();
        let tile = VoxelTileCoord::new(4, 4);
        scene.tend_orchard(tile).unwrap();
        for _ in 0..440 {
            scene.try_advance_tick().unwrap();
        }
        let alife_world::orchard::OrchardReceipt::Picked(pear) = scene.tend_orchard(tile).unwrap() else {
            panic!("expected ripe fruit");
        };
        let loose = scene.spawn_player_food(Vec3f::new(7., 5., 0.), alife_world::FoodVariety::Fruit).unwrap();
        let toy = scene.spawn_toy("toy", Vec3f::new(7., 7., 0.), true).unwrap();
        assert_eq!(take_hint(&scene, loose), None);
        assert_eq!(take_hint(&scene, toy), None);
        let who = scene.entity_id("agent").unwrap();
        scene.begin_player_hold(pear).unwrap();
        assert_eq!(scene.orchard_offering(who), None);
        assert!(take_hint(&scene, pear).unwrap().contains("pear beside the satchel"));
        scene.release_player_hold().unwrap();
        assert_eq!(scene.offer_orchard_fruit(who, harvest_tile(&scene, who).unwrap()).unwrap(), pear);
        assert_eq!(take_hint(&scene, pear), None);
    }

    #[cfg(feature = "production-voxel-frontend")]
    #[test]
    fn retrieved_clay_ball_points_to_loading_without_claiming_a_birth() {
        let config = alife_world::CanonicalNewGameConfig::phase3(20261222, 2).unwrap();
        let foundation = alife_core::FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut scene = alife_world::create_canonical_new_game(&config, &foundation).unwrap().world;
        scene.enable_island_v2_for_new_game().unwrap();
        let village = scene.village_snapshot();
        let studio = village.pieces.iter().find_map(|(&id, p)| (p.kind == "studio").then_some(id)).unwrap();
        let mut form = bevy_ferracotta::ferracotta_core::CreatureBlueprint::preset_biped();
        form.auto_generate_variants();
        form.name = "Twin stars from the same workshop".into();
        let other = scene.create_studio_ball(studio, form.clone().into()).unwrap();
        let ball = scene.create_studio_ball(studio, form.into()).unwrap();
        let app = super::super::tests::layout_app(Vec2::new(640., 360.));
        for id in [other, ball] {
            scene.begin_player_hold(id).unwrap();
            scene.store_held_item(id).unwrap();
            let stored = &scene.island_dressing_state().unwrap().satchel[&id.raw()];
            let row = entry(app.world(), stored);
            assert!(row.label.starts_with(&format!("#{} Twin", id.raw())));
            assert!(row.label.ends_with('…'));
            assert_eq!(row.label.chars().count(), 17);
            assert_eq!(row.detail, "Awakening paused");
        }
        assert_eq!(take_hint(&scene, ball), None);
        scene.take_stored_item(ball, None).unwrap();
        let hint = take_hint(&scene, ball).unwrap();
        assert!(hint.contains("while held") && hint.contains("Load ball") && hint.contains("Kiln"));
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn satchel_take_at_capacity_keeps_the_item_until_more_food_is_stored() {
        let mut scene = super::super::tests::authoritative_world();
        scene.enable_island_v2_for_new_game().unwrap();
        let at = Vec3f::new(97.5, 0., 186.5);
        let food = |scene: &mut alife_world::HeadlessWorld| {
            assert!(tile_accepts_offering(scene, VoxelTileCoord::new(97, 186)));
            scene.spawn_player_food(at, BASKET[0].1).unwrap()
        };
        let id = food(&mut scene);
        scene.begin_player_hold(id).unwrap();
        scene.store_held_item(id).unwrap();
        let stored = scene.island_dressing_state().unwrap().satchel[&id.raw()].clone();

        // Use a small amount of headroom. Basket placement can pass the Take limit.
        let mut ecology = scene.ecology().clone();
        ecology.config.max_world_objects = scene.object_count() + 1;
        scene.configure_ecology(ecology).unwrap();
        let gifts = [food(&mut scene), food(&mut scene)];
        for gift in gifts {
            let error = scene.take_stored_item(id, Some(at)).unwrap_err();
            let hint = take_failure(&scene, id, error.into());
            assert_eq!(hint, "Island full. Store loose items in the satchel.");
            assert!(hint.chars().count() <= MAX_HINT_CHARS);
            assert_eq!(scene.island_dressing_state().unwrap().satchel[&id.raw()], stored);
            assert!(scene.entity(id).is_none() && scene.player_held_object().is_none());

            scene.begin_player_hold(gift).unwrap();
            let error = scene.take_stored_item(id, None).unwrap_err();
            assert_eq!(take_failure(&scene, id, error.into()), "Free your hand before taking an item.");
            scene.store_held_item(gift).unwrap();
        }
        scene.take_stored_item(id, None).unwrap();
        assert_eq!(scene.player_held_object(), Some(id));
        assert_eq!(scene.entity(id).unwrap().tracking_key, stored.object.tracking_key);
        assert!(!scene.island_dressing_state().unwrap().satchel.contains_key(&id.raw()));
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn satchel_take_only_suggests_clear_ground_for_placement_failure() {
        use alife_core::ScaffoldContractError::{InvalidActionDecision, InvalidBounds, InvalidId};
        let mut scene = super::super::tests::authoritative_world();
        scene.enable_island_v2_for_new_game().unwrap();
        let id = scene.entity_id("food").unwrap();
        let error = scene.take_stored_item(id, None).unwrap_err();
        assert_eq!(take_failure(&scene, id, error.into()), "Item no longer stored. Reopen the satchel.");
        scene.begin_player_hold(id).unwrap();
        scene.store_held_item(id).unwrap();
        assert!(take_failure(&scene, id, InvalidBounds.into()).contains("clear ground"));
        for error in [InvalidId, InvalidActionDecision] {
            assert_eq!(take_failure(&scene, id, error.into()), "Couldn’t take this item. It’s still in the satchel.");
        }
    }

    #[test]
    fn interrupted_take_keeps_the_page_and_does_not_retry_after_close() {
        let mut world = World::new();
        world.init_resource::<State>();
        world.init_resource::<ButtonInput<KeyCode>>();
        let drawer = &mut world.resource_mut::<State>().drawer;
        drawer.open = true;
        drawer.page = 2;
        let cell = world.spawn((Button::Take(WorldEntityId(41)), UiPointer::Pressed)).id();
        let event = collect(&mut world, false, true);
        assert!(event.acted && event.captured);
        let drawer = &world.resource::<State>().drawer;
        assert!(drawer.open);
        #[cfg(feature = "gpu-runtime")]
        assert_eq!(drawer.message, Some("The island is busy. Try again in a moment."));
        #[cfg(not(feature = "gpu-runtime"))]
        assert_eq!(drawer.message, Some("The satchel is available on the island."));
        assert_eq!(drawer.page, 2);
        #[cfg(feature = "gpu-runtime")]
        {
            sync(&mut world, Vec2::new(480., 60.), false);
            assert_eq!(world.resource::<State>().drawer.page, 2);
            assert!(matches!(world.get::<Button>(cell), Some(Button::Take(WorldEntityId(41)))));
        }
        let event = collect(&mut world, true, true);
        assert!(!event.acted && !world.resource::<State>().drawer.open);
        world.entity_mut(cell).insert(UiPointer::Hovered);
        let event = collect(&mut world, false, false);
        assert!(!event.acted && !event.captured);
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn delayed_release_over_the_bag_cannot_store_a_pinned_item() {
        let mut world = World::new();
        world.init_resource::<State>();
        world.init_resource::<god_hand::HandInteraction>();
        let item = WorldEntityId(41);
        world.resource_mut::<god_hand::HandInteraction>().pin(item);
        let bag = world.spawn((Button::Bag, UiPointer::Hovered)).id();
        let mut mouse = ButtonInput::default();
        mouse.press(MouseButton::Left);
        mouse.clear();
        mouse.release(MouseButton::Left);
        world.insert_resource(mouse);
        let event = collect(&mut world, false, false);
        assert!(event.captured && !event.acted);
        assert!(!world.resource::<State>().drawer.open);
        assert_eq!(world.resource::<god_hand::HandInteraction>().held, Some(item));
        world.entity_mut(bag).insert(UiPointer::Pressed);
        assert!(collect(&mut world, false, true).acted, "explicit bag click was ignored");
    }

    #[test]
    fn releasing_a_taken_item_over_the_bag_is_not_a_new_drag() {
        let mut world = World::new();
        world.init_resource::<State>();
        world.resource_mut::<State>().release_gate = true;
        world.init_resource::<god_hand::HandInteraction>();
        world.resource_mut::<god_hand::HandInteraction>().held = Some(WorldEntityId(41));
        world.spawn((Button::Bag, UiPointer::Hovered));
        let mut mouse = ButtonInput::default();
        mouse.press(MouseButton::Left);
        mouse.release(MouseButton::Left);
        world.insert_resource(mouse);
        let event = collect(&mut world, false, false);
        assert!(event.captured && !event.acted);
        assert!(!world.resource::<State>().drawer.open);
        world.resource_mut::<State>().release_gate = false;
        assert!(collect(&mut world, false, false).acted);
    }

    fn stored_items(count: usize) -> (Vec<WorldEntityId>, BTreeMap<u64, alife_world::StoredItem>) {
        let mut scene = super::super::tests::authoritative_world();
        scene.enable_island_v2_for_new_game().unwrap();
        let mut ids = Vec::with_capacity(count);
        for _ in 0..count {
            let food =
                scene.spawn_player_food(Vec3f::new(97.5, 0., 186.5), alife_world::FoodVariety::LanternPear).unwrap();
            scene.begin_player_hold(food).unwrap();
            scene.store_held_item(food).unwrap();
            ids.push(food);
        }
        let stored = scene.island_dressing_state().unwrap().satchel.clone();
        (ids, stored)
    }

    fn set_viewport(app: &mut App, size: Vec2, safe: u8) {
        let w = app.world_mut();
        for mut win in w.query_filtered::<&mut Window, With<PrimaryWindow>>().iter_mut(w) {
            win.resolution = (size.x as u32, size.y as u32).into();
        }
        for mut cam in w.query_filtered::<&mut Camera, With<Camera2d>>().iter_mut(w) {
            if let Some(info) = cam.computed.target_info.as_mut() {
                info.physical_size = size.as_uvec2();
            }
            if let Some(vp) = cam.viewport.as_mut() {
                vp.physical_size = size.as_uvec2();
            }
        }
        if safe < 100 {
            let mut settings = settings_runtime::tests::test_state(std::path::Path::new("."));
            settings.draft.display.safe_area_percent = safe;
            settings.applied.display.safe_area_percent = safe;
            w.insert_resource(settings);
        } else {
            w.remove_resource::<settings_runtime::PlayerSettingsState>();
        }
    }

    fn sync_stored(world: &mut World, stored: &BTreeMap<u64, alife_world::StoredItem>) -> Layout {
        let size = menu::ui_layout_size(world);
        let dock = dock_size(size);
        let open = world.resource::<State>().drawer.open;
        let Some(layout) = sync_panel(world, dock, open) else { return panel_layout(world, dock) };
        let page = project_page(world, Some(stored), &world.resource::<State>().drawer, layout.per_page());
        apply_page(world, layout, &page);
        layout
    }

    fn rect_of(node: &ComputedNode, tf: &bevy::ui::UiGlobalTransform) -> (Vec2, Vec2) {
        let center = tf.affine().transform_point2(Vec2::ZERO);
        let half = node.size() * 0.5;
        (center - half, center + half)
    }

    fn click_button(world: &mut World, target: Button) -> Event {
        let entity =
            world.query::<(Entity, &Button)>().iter(world).find_map(|(e, &b)| (b == target).then_some(e)).unwrap();
        world.entity_mut(entity).insert(UiPointer::Pressed);
        let event = collect(world, false, true);
        world.entity_mut(entity).insert(UiPointer::None);
        event
    }

    fn visible_takes(world: &mut World) -> Vec<WorldEntityId> {
        let mut items: Vec<_> = world
            .query::<(&Cell, &Node, Option<&Button>)>()
            .iter(world)
            .filter(|(_, node, _)| node.display != Display::None)
            .map(|(cell, _, btn)| match btn {
                Some(Button::Take(id)) => (cell.0, *id),
                _ => panic!("visible satchel cell {} missing Take button", cell.0),
            })
            .collect();
        items.sort_by_key(|(slot, _)| *slot);
        items.into_iter().map(|(_, id)| id).collect()
    }

    #[test]
    fn full_satchel_fits_viewport_and_safe_area_across_window_sizes() {
        let (_, stored) = stored_items(7);
        for (size, safe, expected_cols, expected_rows) in [
            (Vec2::new(640., 360.), 100, 2, 2),
            (Vec2::new(640., 360.), 85, 2, 1),
            (Vec2::new(1280., 720.), 100, 2, 3),
            (Vec2::new(1280., 720.), 85, 2, 3),
            (Vec2::new(360., 640.), 100, 1, 3),
            (Vec2::new(360., 640.), 85, 1, 3),
        ] {
            let mut app = super::super::tests::layout_app(size);
            set_viewport(&mut app, size, safe);
            super::super::sync(app.world_mut());
            let w = app.world_mut();
            // The CPU layout harness has no font atlas; reserve wrapped hint and title heights.
            for mut n in w.query_filtered::<&mut Node, With<Hint>>().iter_mut(w) {
                n.min_height = px(2. * HINT_LINE_HEIGHT);
            }
            for mut n in w.query_filtered::<&mut Node, With<Title>>().iter_mut(w) {
                n.min_height = px(20.);
            }
            w.resource_mut::<State>().drawer.open = true;
            let layout = sync_stored(w, &stored);
            assert_eq!((layout.columns, layout.rows), (expected_cols, expected_rows), "{size:?} safe={safe}");
            app.update();

            let w = app.world_mut();
            let safe_bottom = dock_bottom(w, size);
            let dock = dock_size(size);
            let (panel_node, panel_tf) =
                w.query_filtered::<(&ComputedNode, &bevy::ui::UiGlobalTransform), With<Panel>>().single(w).unwrap();
            let (p_min, p_max) = rect_of(panel_node, panel_tf);
            assert!(
                p_min.y >= safe_bottom - 0.5 && p_max.y <= size.y - safe_bottom - dock.y,
                "panel vertical bounds {p_min:?}..{p_max:?} violated {size:?} safe={safe}"
            );
            assert!(
                p_min.x >= 0. && p_max.x <= size.x + 0.5,
                "panel horizontal bounds {p_min:?}..{p_max:?} violated {size:?} safe={safe}"
            );
            let (title_node, title_tf) =
                w.query_filtered::<(&ComputedNode, &bevy::ui::UiGlobalTransform), With<Title>>().single(w).unwrap();
            let (t_min, t_max) = rect_of(title_node, title_tf);
            assert!(
                t_min.y >= safe_bottom - 0.5 && t_max.y <= p_max.y + 0.5 && t_min.x >= 0. && t_max.x <= size.x + 0.5,
                "title clipped at {size:?} safe={safe}: {t_min:?}..{t_max:?}"
            );
            for target in [Button::Next, Button::Close] {
                let (node, c_node, tf) = w
                    .query::<(&Button, &Node, &ComputedNode, &bevy::ui::UiGlobalTransform)>()
                    .iter(w)
                    .find_map(|(&b, n, c, tf)| (b == target).then_some((n, c, tf)))
                    .unwrap();
                assert_eq!(node.display, Display::Flex);
                let (b_min, b_max) = rect_of(c_node, tf);
                assert!(
                    b_min.y >= safe_bottom - 0.5
                        && b_max.y <= p_max.y + 0.5
                        && b_min.x >= 0.
                        && b_max.x <= size.x + 0.5,
                    "button clipped at {size:?} safe={safe}: {b_min:?}..{b_max:?}"
                );
                assert!(c_node.size().x >= 28. && c_node.size().y >= 26., "button too small: {:?}", c_node.size());
            }
            let visible_cells: Vec<_> = w
                .query_filtered::<(&Node, &ComputedNode, &bevy::ui::UiGlobalTransform), With<Cell>>()
                .iter(w)
                .filter(|(n, ..)| n.display != Display::None)
                .map(|(_, c, tf)| rect_of(c, tf))
                .collect();
            assert_eq!(visible_cells.len(), layout.per_page(), "{size:?} safe={safe}");
            assert!(visible_cells.iter().all(|(c_min, c_max)| {
                c_min.y >= p_min.y - 0.5
                    && c_max.y <= p_max.y + 0.5
                    && c_min.x >= p_min.x - 0.5
                    && c_max.x <= p_max.x + 0.5
            }));
        }
    }

    #[test]
    fn mouse_paging_reaches_every_stored_item_in_small_window() {
        let (ids, stored) = stored_items(7);
        let expected: Vec<_> = ids.into_iter().rev().collect();
        for (safe, expected_pages) in [(100, 2), (85, 4)] {
            let size = Vec2::new(640., 360.);
            let mut app = super::super::tests::layout_app(size);
            app.init_resource::<ButtonInput<KeyCode>>().init_resource::<ButtonInput<MouseButton>>();
            set_viewport(&mut app, size, safe);
            let w = app.world_mut();
            w.resource_mut::<State>().drawer.open = true;
            sync_stored(w, &stored);

            let mut seen = Vec::new();
            let prev_entity = w
                .query::<(Entity, &Button)>()
                .iter(w)
                .find_map(|(e, &b)| (b == Button::Previous).then_some(e))
                .unwrap();
            let next_entity =
                w.query::<(Entity, &Button)>().iter(w).find_map(|(e, &b)| (b == Button::Next).then_some(e)).unwrap();
            for page_idx in 0..expected_pages {
                assert_eq!(w.resource::<State>().drawer.page, page_idx);
                seen.extend(visible_takes(w));
                assert_eq!(w.get::<Node>(prev_entity).unwrap().display == Display::Flex, page_idx > 0);
                assert_eq!(w.get::<Node>(next_entity).unwrap().display == Display::Flex, page_idx + 1 < expected_pages);
                if page_idx + 1 < expected_pages {
                    w.entity_mut(next_entity).insert(UiPointer::Pressed);
                    let event = collect(w, false, true);
                    assert!(event.acted && event.captured);
                    if page_idx + 2 < expected_pages {
                        w.entity_mut(next_entity).insert(UiPointer::None);
                    }
                    sync_stored(w, &stored);
                }
            }
            assert_eq!(seen, expected);
            assert_eq!(w.get::<UiPointer>(next_entity), Some(&UiPointer::None));
            // Navigating back via Previous reaches page 0 cleanly and clears Previous pointer on hide.
            for page_idx in (1..expected_pages).rev() {
                w.entity_mut(prev_entity).insert(UiPointer::Pressed);
                let event = collect(w, false, true);
                assert!(event.acted && event.captured);
                if page_idx > 1 {
                    w.entity_mut(prev_entity).insert(UiPointer::None);
                }
                sync_stored(w, &stored);
                assert_eq!(w.resource::<State>().drawer.page, page_idx - 1);
            }
            assert_eq!(w.get::<UiPointer>(prev_entity), Some(&UiPointer::None));
            // Close button closes the drawer and clears stale pointer state.
            let close_entity =
                w.query::<(Entity, &Button)>().iter(w).find_map(|(e, &b)| (b == Button::Close).then_some(e)).unwrap();
            let panel_entity = w.query_filtered::<Entity, With<Panel>>().single(w).unwrap();
            w.entity_mut(panel_entity).insert(UiPointer::Hovered);
            w.entity_mut(close_entity).insert(UiPointer::Pressed);
            let event = collect(w, false, true);
            assert!(event.acted && event.captured && !w.resource::<State>().drawer.open);
            sync_stored(w, &stored);
            assert_eq!(w.get::<UiPointer>(close_entity), Some(&UiPointer::None));
            assert_eq!(w.get::<UiPointer>(panel_entity), Some(&UiPointer::None));
        }
    }

    #[test]
    fn reopening_keeps_the_last_card_and_clamps_when_its_page_empties() {
        let (ids, mut stored) = stored_items(7);
        let size = Vec2::new(640., 360.);
        let mut app = super::super::tests::layout_app(size);
        set_viewport(&mut app, size, 85);
        let w = app.world_mut();
        assert!(click_button(w, Button::Bag).acted);
        assert_eq!(sync_stored(w, &stored).per_page(), 2);
        for _ in 0..3 {
            assert!(click_button(w, Button::Next).acted);
            sync_stored(w, &stored);
        }
        assert_eq!(visible_takes(w), vec![ids[0]]);

        assert!(click_button(w, Button::Close).acted);
        sync_stored(w, &stored);
        assert!(click_button(w, Button::Bag).acted);
        sync_stored(w, &stored);
        assert_eq!(visible_takes(w), vec![ids[0]]);

        // The next snapshot no longer contains the only item on page four.
        assert!(click_button(w, Button::Bag).acted);
        sync_stored(w, &stored);
        stored.remove(&ids[0].raw()).unwrap();
        assert!(click_button(w, Button::Bag).acted);
        sync_stored(w, &stored);
        assert_eq!(visible_takes(w), vec![ids[2], ids[1]]);
    }

    #[test]
    fn resize_preserves_scroll_position_reveal_and_capture_state() {
        let (ids, stored) = stored_items(7);
        let oldest = ids[0];
        let mut app = super::super::tests::layout_app(Vec2::new(640., 360.));
        app.init_resource::<ButtonInput<KeyCode>>().init_resource::<ButtonInput<MouseButton>>();
        set_viewport(&mut app, Vec2::new(640., 360.), 85);
        let w = app.world_mut();
        w.resource_mut::<State>().drawer.open = true;
        assert_eq!(sync_stored(w, &stored).per_page(), 2);

        // Advance to page 2 (items at reverse indices 4..6 = ids[2], ids[1]).
        assert!(click_button(w, Button::Next).acted);
        sync_stored(w, &stored);
        assert!(click_button(w, Button::Next).acted);
        sync_stored(w, &stored);
        assert_eq!(w.resource::<State>().drawer.page, 2);
        assert_eq!(visible_takes(w), vec![ids[2], ids[1]]);

        // Relaxing safe area to 100% expands to 4/page and keeps ids[2], ids[1], ids[0] on page 1.
        set_viewport(&mut app, Vec2::new(640., 360.), 100);
        let w = app.world_mut();
        assert_eq!(sync_stored(w, &stored).per_page(), 4);
        assert_eq!(w.resource::<State>().drawer.page, 1);
        assert_eq!(visible_takes(w), vec![ids[2], ids[1], oldest]);

        // Growing to 1280x720 expands to 6/page, moving back to page 0.
        set_viewport(&mut app, Vec2::new(1280., 720.), 100);
        let w = app.world_mut();
        assert_eq!(sync_stored(w, &stored).per_page(), 6);
        assert_eq!(w.resource::<State>().drawer.page, 0);
        assert_eq!(visible_takes(w).len(), 6);

        // Hovering slot 5 before shrinking clears its pointer and removes its Take button when hidden.
        let slot5 = w.query::<(Entity, &Cell)>().iter(w).find_map(|(e, c)| (c.0 == 5).then_some(e)).unwrap();
        w.entity_mut(slot5).insert(UiPointer::Hovered);

        // Reveal targeting the oldest item lands on its exact page after resizing to 640x360 @ 85% (2/page -> page 3).
        w.resource_mut::<State>().drawer.reveal = Some(oldest);
        set_viewport(&mut app, Vec2::new(640., 360.), 85);
        let w = app.world_mut();
        assert_eq!(sync_stored(w, &stored).per_page(), 2);
        assert_eq!(w.resource::<State>().drawer.page, 3);
        assert_eq!(w.resource::<State>().drawer.reveal, None);
        assert_eq!(visible_takes(w), vec![oldest]);
        assert_eq!(w.get::<Button>(slot5), None);
        assert_eq!(w.get::<UiPointer>(slot5), Some(&UiPointer::None));

        // On the last page, Next is Display::None and cannot act or capture even with stale UiPointer.
        let next_entity =
            w.query::<(Entity, &Button)>().iter(w).find_map(|(e, &b)| (b == Button::Next).then_some(e)).unwrap();
        assert_eq!(w.get::<Node>(next_entity).unwrap().display, Display::None);
        w.entity_mut(next_entity).insert(UiPointer::Pressed);
        let stale_hover = collect(w, false, false);
        assert!(!stale_hover.acted && !stale_hover.captured);
        let panel_entity = w.query_filtered::<Entity, With<Panel>>().single(w).unwrap();
        w.entity_mut(panel_entity).insert(UiPointer::Hovered);
        let stale_click = collect(w, false, true);
        assert!(!stale_click.acted && stale_click.captured && w.resource::<State>().drawer.open);
        assert_eq!(w.resource::<State>().drawer.page, 3);
    }
}
