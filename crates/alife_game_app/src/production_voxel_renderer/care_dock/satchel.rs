//! The satchel is a projection of the island's stored objects. A slot refers
//! to an entity ID, never to an index that could change on a save or a load.
use super::*;
use crate::player_settings::GameAction;

const SLOTS: usize = 6;
const GAP: f32 = 9.;
const INTRO: &str = "Drag food, tools, toys or clay balls onto the satchel.";
const EMPTY: &str = "Stored clay balls wait here without awakening.";

#[derive(Default)]
pub(super) struct Drawer {
    pub open: bool,
    page: usize,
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
#[derive(Component, Clone, Copy, PartialEq, Eq)]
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
            (ball.map(|b| b.name.as_str()).filter(|n| !n.is_empty()).unwrap_or("Clay ball"), "Awakening paused", "clay")
        }
        Some(Care::Doll) => ("Woven doll", "Toy", "toy"),
        Some(Care::BellWheel) => ("Bell wheel", "Toy", "toy"),
        Some(Care::LeafBoat) => ("Leaf boat", "Toy", "toy"),
        Some(Care::Lantern) => ("Camp lantern", "Tool", "tool"),
        Some(Care::Nest) => ("Woven nest", "Tool", "tool"),
        _ if item.object.kind == WorldObjectKind::Ball => ("Stitched ball", "Toy", "toy"),
        _ if item.object.kind == WorldObjectKind::Food => {
            let name = match item.food.map(|f| f.visible_variety()) {
                Some(Root | SweetRoot) => "Sweet root",
                Some(Fruit | LanternPear) => "Lantern pear",
                Some(Sunberry) => "Sunberry",
                Some(SunFig) => "Sun fig",
                Some(GoldenPeach) => "Golden peach",
                Some(HoneyMelon) => "Honey melon",
                Some(LotusBulb) => "Lotus bulb",
                Some(Seed | MeadowSeed) => "Meadow seed",
                Some(HearthAcorn) => "Hearth acorn",
                Some(PineNut) => "Pine nut",
                Some(GoldenChantrelle) => "Golden chanterelle",
                Some(SalveMoss) => "Salve moss",
                Some(AlpineStarBerry) => "Star berry",
                Some(VenomPuffShroom) => "Venom puff",
                Some(SpoiledFood) => "Spoiled food",
                None => "Food",
            };
            (name, "Food", if name == "Lantern pear" { "pick" } else { "food" })
        }
        _ => (item.object.label.as_str(), "Tool", "tool"),
    };
    let label = if label.chars().count() > 17 {
        format!("{}…", label.chars().take(16).collect::<String>())
    } else {
        label.to_owned()
    };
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
                padding: UiRect::all(px(12)),
                row_gap: px(9),
                ..skin::border(1.5, 15.)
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
                skin::button(30., 27.),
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
            Node { width: percent(100), flex_wrap: FlexWrap::Wrap, row_gap: px(6), column_gap: px(6), ..default() },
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
                    height: px(58),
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
    match scene.entity(id)?.kind {
        WorldObjectKind::Food
            if scene.ecology().orchard_beds.iter().any(|bed| bed.last_fruit == Some(id) && !bed.offered)
                && scene.island_food(id).is_none_or(|f| matches!(f.visible_variety(), Fruit | LanternPear))
                && scene.organism_registry().iter().any(|r| r.lifecycle().is_alive()) =>
        {
            Some("Set the pear down nearby. Select a creature and use the garden tool to offer it.")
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
fn transfer(world: &mut World, id: WorldEntityId, taking: bool) -> Result<(), &'static str> {
    let point =
        world.get_resource::<god_hand::HandInteraction>().and_then(|h| h.ground).map(|p| Vec3f::new(p.x, p.y, p.z));
    let Some(mut r) = world.get_non_send_mut::<ProductionGpuBrainRuntimeResource>() else {
        return Err("The island is busy. Try again in a moment.");
    };
    if taking {
        if r.runtime.world().player_held_object().is_some() || r.runtime.world().led_creature().is_some() {
            return Err("Free your hand before taking an item.");
        }
        r.runtime.take_stored_item(id, point).map_err(|_| "Find some clear ground and try again.")?;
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
    for (&btn, pointer) in world.query::<(&Button, &UiPointer)>().iter(world) {
        if (btn == Button::Bag || open) && *pointer != UiPointer::None {
            on_bag |= btn == Button::Bag;
            over = true;
            if click && *pointer == UiPointer::Pressed {
                action = Some(btn);
            }
        }
    }
    let mut buttons = world.query::<(Entity, &Button)>();
    let request = world.resource_scope(|world, mut state: Mut<State>| {
        let events = world.get_resource::<Messages<ActionRequest>>()?;
        let mut last = None;
        for req in state.drawer.reader.read(events) {
            if req.0.action == AccessibleAction::Click {
                last = buttons
                    .iter(world)
                    .find_map(|(e, &b)| (e.to_bits() == req.0.target_node.0 && (open || b == Button::Bag)).then_some(b))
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
    let held = world.get_resource::<god_hand::HandInteraction>().and_then(|h| h.held);
    // Releasing a Take click over the bag must not put the item straight back.
    let drop_on_bag = held.is_some()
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
            Button::Take(_) if show => drawer.page,
            _ => 0,
        };
    }
    // Escape is consumed above. Only a pointer over the UI should still own the cursor.
    // Clicking outside closes the drawer without grabbing the object behind it.
    // Still allow a direct click on another visible tool.
    Event { captured: dismissed || over || (action.is_some() && !escape), acted: action.is_some() }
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
    let drawer = &world.resource::<State>().drawer;
    let (open, page, message, reveal) = (drawer.open && !hidden, drawer.page, drawer.message, drawer.reveal);
    let width = (dock.x - 4.).min(482.);
    let columns = if width < 430. { 1 } else { 2 };
    let per_page = 3 * columns;
    for mut n in world.query_filtered::<&mut Node, With<Panel>>().iter_mut(world) {
        set_display_if_changed(&mut n, if open { Display::Flex } else { Display::None });
        if n.width != px(width) || n.bottom != px(dock.y + GAP) {
            n.width = px(width);
            n.bottom = px(dock.y + GAP);
        }
    }
    if !open {
        return;
    }
    // The worker can own the runtime between ticks. An absent snapshot
    // must not blank the drawer, reset the page or discard its slot IDs.
    #[cfg(feature = "gpu-runtime")]
    if world.get_non_send::<ProductionGpuBrainRuntimeResource>().is_none() {
        if let Some(message) = message {
            for mut text in world.query_filtered::<&mut Text, With<Hint>>().iter_mut(world) {
                set_text_if_changed(&mut text, message);
            }
        }
        return;
    }
    #[cfg(feature = "gpu-runtime")]
    let stored = world
        .get_non_send::<ProductionGpuBrainRuntimeResource>()
        .and_then(|r| r.runtime.world().island_dressing_state())
        .map(|s| &s.satchel);
    #[cfg(not(feature = "gpu-runtime"))]
    let stored: Option<&BTreeMap<u64, alife_world::StoredItem>> = None;
    let count = stored.map_or(0, BTreeMap::len);
    let pages = count.div_ceil(per_page).max(1);
    // IDs are assigned at spawn, so storing an older harvest can put it
    // several pages behind newer items.
    let page = reveal
        .and_then(|id| stored?.keys().rev().position(|&key| key == id.raw()))
        .map_or(page, |slot| slot / per_page)
        .min(pages - 1);
    let visible: Vec<_> = stored
        .into_iter()
        .flat_map(|s| s.values().rev())
        .skip(page * per_page)
        .take(per_page)
        .map(|s| entry(world, s))
        .collect();
    if reveal.is_some() || world.resource::<State>().drawer.page != page {
        let drawer = &mut world.resource_mut::<State>().drawer;
        drawer.page = page;
        drawer.reveal = None;
    }
    let title = if pages > 1 { format!("Satchel    {} / {}", page + 1, pages) } else { format!("Satchel    {count}") };
    let held = world.get_resource::<god_hand::HandInteraction>().is_some_and(|h| h.held.is_some());
    let hint = message.unwrap_or(if held {
        "Select the satchel to store the held item."
    } else if count == 0 {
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
        set_display_if_changed(&mut n, if count == 0 { Display::Flex } else { Display::None });
    }
    for mut n in world.query_filtered::<&mut Node, With<Rows>>().iter_mut(world) {
        set_display_if_changed(&mut n, if count == 0 { Display::None } else { Display::Flex });
    }
    let cell_width = (width - 28. - (columns - 1) as f32 * 6.) / columns as f32;
    let mut assignments = vec![];
    for (entity, slot, cmd, mut node, mut a11y) in
        world.query::<(Entity, &Cell, Option<&Button>, &mut Node, &mut AccessibilityNode)>().iter_mut(world)
    {
        let next = visible.get(slot.0);
        set_display_if_changed(&mut node, if next.is_some() { Display::Flex } else { Display::None });
        if node.width != px(cell_width) {
            node.width = px(cell_width);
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
    for (cmd, ptr, mut bg, mut border, mut n) in world
        .query_filtered::<(&Button, &UiPointer, &mut BackgroundColor, &mut BorderColor, &mut Node), Without<Bag>>()
        .iter_mut(world)
    {
        if matches!(cmd, Button::Next | Button::Previous) {
            let valid = if *cmd == Button::Next { page + 1 < pages } else { page > 0 };
            set_display_if_changed(&mut n, if valid { Display::Flex } else { Display::None });
        }
        bg.set_if_neq(BackgroundColor(skin::button_color(*ptr, false)));
        border.set_if_neq(BorderColor::all(if *ptr == UiPointer::None { skin::SEAM } else { skin::AMBER }));
    }
    for (slot, mut text) in world.query::<(&NameOf, &mut Text)>().iter_mut(world) {
        if let Some(item) = visible.get(slot.0) {
            set_text_if_changed(&mut text, &item.label);
        }
    }
    for (slot, mut text) in world.query::<(&Info, &mut Text)>().iter_mut(world) {
        if let Some(item) = visible.get(slot.0) {
            set_text_if_changed(&mut text, &item.detail);
        }
    }
    for (slot, mut img) in world.query::<(&Icon, &mut ImageNode)>().iter_mut(world) {
        if let Some(item) = visible.get(slot.0) {
            if img.image != item.icon {
                img.image = item.icon.clone();
            }
        }
    }
    for (s, mut bg, mut n) in world.query::<(&Swatch, &mut BackgroundColor, &mut Node)>().iter_mut(world) {
        if let Some(colours) = visible.get(s.0).and_then(|e| e.colours) {
            let [r, g, b] = colours[s.1];
            bg.set_if_neq(BackgroundColor(Color::srgb_u8(r, g, b)));
            set_display_if_changed(&mut n, Display::Flex);
        } else {
            set_display_if_changed(&mut n, Display::None);
        }
    }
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
        assert!(take_hint(&scene, pear).unwrap().contains("garden tool"));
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
        let ball = scene.create_studio_ball(studio, form.into()).unwrap();
        scene.begin_player_hold(ball).unwrap();
        scene.store_held_item(ball).unwrap();
        assert_eq!(take_hint(&scene, ball), None);
        scene.take_stored_item(ball, None).unwrap();
        let hint = take_hint(&scene, ball).unwrap();
        assert!(hint.contains("while held") && hint.contains("Load ball") && hint.contains("Kiln"));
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
        assert!(drawer.open && drawer.message.is_some());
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
}
