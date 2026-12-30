//! A mouse-accessible reference that leaves the island running and the dock usable.
use super::*;
use crate::player_settings::GameAction;
use bevy::ui::ScrollPosition;

#[derive(Component)]
pub(super) struct Panel;

#[derive(Component)]
struct Body;

#[cfg(feature = "gpu-runtime")]
#[derive(Component)]
struct FindGiftRow;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Page {
    #[default]
    Hand,
    Care,
    Island,
    Keys,
}

pub(super) fn spawn(world: &mut World) {
    let panel = root(
        world,
        Panel,
        Node {
            display: Display::None,
            position_type: PositionType::Absolute,
            flex_direction: FlexDirection::Column,
            padding: UiRect::all(px(12.)),
            row_gap: px(10.),
            ..skin::border(1.5, 12.)
        },
        Role::Group,
        "Island field guide",
    );
    world.entity_mut(panel).insert((Visibility::Hidden, GlobalZIndex(76)));
    let row = world
        .spawn((
            Node { column_gap: px(4.), flex_shrink: 0., align_items: AlignItems::Center, ..default() },
            ChildOf(panel),
        ))
        .id();
    for (action, text, label) in [
        (Control::Guide(Page::Hand), "Hand", "Camera and hand"),
        (Control::Guide(Page::Care), "Care", "Food, gardening and speech"),
        (Control::Guide(Page::Island), "Island", "Shaper, Studio and Kiln"),
        (Control::Guide(Page::Keys), "Keys", "Keyboard shortcuts"),
        (Control::CloseGuide, "×", "Close field guide"),
    ] {
        button(world, row, action, text, label);
    }
    let viewport = world
        .spawn((
            ReadingPane::default(),
            ScrollPosition(Vec2::ZERO),
            Node {
                min_height: px(0.),
                flex_direction: FlexDirection::Column,
                overflow: Overflow::scroll_y(),
                ..default()
            },
            FocusPolicy::Pass,
            ChildOf(panel),
        ))
        .id();
    let contents = world
        .spawn((
            Node { flex_direction: FlexDirection::Column, row_gap: px(10.), flex_shrink: 0., ..default() },
            FocusPolicy::Pass,
            ChildOf(viewport),
        ))
        .id();
    #[cfg(feature = "gpu-runtime")]
    {
        let row = world
            .spawn((FindGiftRow, Node { display: Display::None, ..default() }, Visibility::Hidden, ChildOf(contents)))
            .id();
        button(world, row, Control::FindGift, "Find last gift", "Find last gift");
    }
    #[cfg(feature = "production-voxel-frontend")]
    workshop::spawn(world, contents);
    world.spawn((
        Body,
        Text::default(),
        TextFont::from_font_size(15.),
        TextColor(skin::IVORY),
        TextLayout::linebreak(bevy::text::LineBreak::WordOrCharacter),
        Node { width: percent(100), ..default() },
        FocusPolicy::Pass,
        bevy::picking::Pickable::IGNORE,
        ChildOf(contents),
    ));
    let pages = world
        .spawn((
            PageButtons,
            Node { display: Display::None, column_gap: px(6.), flex_shrink: 0., ..default() },
            Visibility::Hidden,
            ChildOf(panel),
        ))
        .id();
    button(world, pages, Control::GuideUp, "Scroll up", "Scroll guide up");
    button(world, pages, Control::GuideDown, "Scroll down", "Scroll guide down");
}

pub(super) fn button(world: &mut World, row: Entity, action: Control, text: &str, label: &str) -> Entity {
    let close = action == Control::CloseGuide;
    let button = world
        .spawn((
            action,
            UiPointer::None,
            FocusPolicy::Block,
            skin::label(Role::Button, label),
            Node { flex_grow: if close { 0. } else { 1. }, ..skin::button(if close { 30. } else { 0. }, 30.) },
            BackgroundColor(skin::WELL),
            BorderColor::all(skin::SEAM),
            ChildOf(row),
        ))
        .id();
    let mut caption = world.spawn((skin::text(text, if close { 18. } else { 14. }), ChildOf(button)));
    if matches!(action, Control::GuideUp | Control::GuideDown) {
        caption.insert(ScrollCaption(action));
    }
    caption.id()
}

fn contents(page: Page, key: impl Fn(GameAction) -> &'static str) -> String {
    use GameAction::*;
    let shortcut = |action, fallback| match key(action) {
        "Unbound" => fallback,
        k => k,
    };
    match page {
        Page::Hand => format!(
            "Click a creature to inspect it in place. Click its name to rename it. {} to find it. {}\n\n\
             Drag empty ground to pan. Right-drag to orbit. Scroll to zoom.{}\n\n\
             A creature can rest with its eyes open. Wait for the Asleep badge to clear before you pet or praise it.\n\n\
             Hold the left button and rub side to side for a second to pet. Hold the right button to lead. Release to let go.\n\n\
             Shift + right-click lifts a creature. Click open ground to set it down. Right-click an item to pick it up. Click again to place.",
            match key(FindCreature) {
                "Unbound" => "Click its portrait".to_owned(),
                k => format!("Click its portrait or press {k}"),
            },
            match key(NextCreature) {
                "Unbound" => "Click the arrow beside the portrait for the next creature.".to_owned(),
                "Tab" => "Tab focuses the next creature. Shift+Tab goes back.".to_owned(),
                k => format!("{k} focuses the next creature."),
            },
            match key(CameraReset) {
                "Unbound" => String::new(),
                k => format!(" {k} resets the view."),
            }),
        Page::Care => format!(
            "Select a creature or the ground. Open the apple and pick a food.{}\n\n\
             Select soil. Use the button beside the satchel to plant, water and pick. Select a nearby creature and click the pear to offer it. Or hold the ripe pear on the plant and click the satchel.\n\n\
             Click the sprout on the top bar{} to open Garden. Click a pin on the left to zoom in. Choose a bed or use Next Ready to find one to water or pick. Click Visit Bed.\n\n\
             Select a creature and click the striped ball to give it a toy. Shift + right-drag a loose toy ball or fruit. Aim the dots at a chime arch and release. Ripples show a hit.\n\n\
             Type or pick words in the speech bubble. Use the first button or Tab to choose who you address. Click Say or press Enter. Find listener shows who heard you. Next listener visits the others.\n\n\
             {} pauses or resumes life on the island.",
            match key(Fieldglass) {
                "Unbound" => String::new(),
                k => format!(" {k} finds the last food or toy you gave."),
            },
            match key(GardenSurvey) {
                "Unbound" => String::new(),
                k => format!(" or press {k}"),
            },
            shortcut(PlayPause, "The pause button")),
        Page::Island => format!(
            "Right-click a clay ball. Click the gold ring by a Studio to edit it. Choose Kiln to bring it there. Take ball returns it to your hand. Fire awakens it.\n\n\
             Click the satchel to store an item. {} to open it. Stored balls wait for you.\n\n\
             {} to open Shaper. Scroll over cards to browse or over land to zoom. While paused, trees and buildings grow only with Shaper open. R rotates. Click to place or hold to build faster. To help later, select Move and hold Shift + left mouse on the building.\n\n\
             In Grow, plant a Hearth oak for acorns. Hold the young stem to speed up growth. Point at its base to find an acorn. Press Esc, then right-click an acorn to carry it.\n\n\
             Drag to lay paths. Shift erases paving. In Sculpt, click both ends of a ramp. On page two, Scoop clay, then hold Shift to pour it. Middle-drag pans. Right-drag orbits. Right-click cancels. Ctrl+Z undoes, Ctrl+Y redoes.",
            match key(Inventory) {
                "Unbound" => "Click the satchel".to_owned(),
                k => format!("Click it or press {k}"),
            },
            match key(ToggleShaper) {
                "Unbound" => "Click the mountain".to_owned(),
                k => format!("Click the mountain or press {k}"),
            }),
        Page::Keys => format!(
            "{} Pause    {} 1x    {} 2x    {} 4x    {} Max\n{} Save    {} Load    Esc Menu\n\n\
             {} Find    {} Follow    {} Urgent\n{} Previous    {} Next    F2 Rename\n{} Isometric    {} Orbit    {} Reset\n\n\
             {} Feed    {} Move food    {} Pet    {} Play\n{} Praise    {} Scold    {} Slap (hurts)    {} Talk\n{} Plant    {} Satchel    {} Find gift\n\n\
             {} Map    {} Family    {} Garden    {} Shaper\n{} Photo    F12 Screenshot    {} Guide\n{} Narration    {} Translation",
            key(PlayPause), key(Speed1x), key(Speed2x), key(Speed4x), key(SpeedMax), key(QuickSave), key(QuickLoad),
            key(FindCreature), key(FollowToggle), key(UrgentCreature), key(PrevCreature), key(NextCreature),
            key(CameraIsometric), key(CameraOrbit), key(CameraReset), key(PlaceFood), key(MoveFood), key(Pet),
            key(OfferToy), key(Praise), key(Scold), key(Slap), key(OpenSpeech), key(GardenTool), key(Inventory),
            key(Fieldglass), key(OpenMap), key(OpenFamily), key(GardenSurvey), key(ToggleShaper), key(PhotoShutter), key(ToggleHelp),
            key(SpeechNarration), key(SpeechTranslation)),
    }
}

#[derive(Component, Default)]
struct ReadingPane {
    page: Option<Page>,
}

#[derive(Component)]
struct PageButtons;

fn scroll_room(node: &ComputedNode) -> f32 {
    ((node.content_size().y - node.size().y) * node.inverse_scale_factor()).max(0.)
}

// Called before the dock suppresses wheel zoom over the HUD. Mouse scrolling
// belongs to the guide only while the pointer is over the open guide.
pub(super) fn scroll(world: &mut World, action: &mut Option<Control>) {
    use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
    let page_step = match *action {
        Some(Control::GuideUp) => -1.,
        Some(Control::GuideDown) => 1.,
        _ => 0.,
    };
    if page_step != 0. {
        *action = None;
    }
    let wheel =
        if world.get_resource::<bevy::ecs::message::Messages<MouseWheel>>().is_some_and(|events| !events.is_empty())
            && world
                .query_filtered::<(&UiPointer, &InheritedVisibility), With<Panel>>()
                .iter(world)
                .any(|(i, visible)| visible.get() && *i != UiPointer::None)
        {
            world
                .resource_mut::<bevy::ecs::message::Messages<MouseWheel>>()
                .drain()
                .filter(|e| e.y.is_finite())
                .map(|e| {
                    -e.y * match e.unit {
                        MouseScrollUnit::Line => 42.,
                        MouseScrollUnit::Pixel => 1.,
                    }
                })
                .sum::<f32>()
        } else {
            0.
        };
    if wheel == 0. && page_step == 0. {
        return;
    }
    for (mut scroll, node) in
        world.query_filtered::<(&mut ScrollPosition, &ComputedNode), With<ReadingPane>>().iter_mut(world)
    {
        // Leave one line of context between clicks, even with larger text.
        let step = (node.size().y * node.inverse_scale_factor() - 24.).max(12.);
        let next = (scroll.0.y + page_step * step + wheel).clamp(0., scroll_room(node));
        if scroll.0.y != next {
            scroll.0.y = next;
        }
    }
}

#[derive(Component)]
struct ScrollCaption(Control);

#[derive(Default)]
pub(super) struct ScrollBounds {
    above: bool,
    below: bool,
}

impl ScrollBounds {
    pub(super) fn can_move(&self, control: Control) -> bool {
        match control {
            Control::GuideUp => self.above,
            Control::GuideDown => self.below,
            _ => false,
        }
    }

    pub(super) fn visible(&self) -> bool {
        self.above || self.below
    }
}

fn sync_pages(world: &mut World, page: Option<Page>) -> ScrollBounds {
    let mut bounds = ScrollBounds::default();
    for (mut pane, mut scroll, node) in
        world.query::<(&mut ReadingPane, &mut ScrollPosition, &ComputedNode)>().iter_mut(world)
    {
        let room = scroll_room(node);
        let offset = if pane.page != page || page.is_none() { 0. } else { scroll.0.y.clamp(0., room) };
        if scroll.0.y != offset {
            scroll.0.y = offset;
        }
        if pane.page != page {
            pane.page = page;
        }
        if page.is_some() && room > 0.5 {
            bounds.above = offset > 0.25;
            bounds.below = room - offset > 0.25;
        }
    }
    let overflow = bounds.visible();
    if overflow {
        for (caption, mut text) in world.query::<(&ScrollCaption, &mut Text)>().iter_mut(world) {
            let label = match (caption.0, bounds.can_move(caption.0)) {
                (Control::GuideUp, false) => "Top of page",
                (Control::GuideUp, true) => "Scroll up",
                (_, false) => "End of page",
                (_, true) => "Scroll down",
            };
            set_text_if_changed(&mut text, label);
        }
    }
    for (mut node, mut vis) in world.query_filtered::<(&mut Node, &mut Visibility), With<PageButtons>>().iter_mut(world)
    {
        set_display_if_changed(&mut node, if overflow { Display::Flex } else { Display::None });
        vis.set_if_neq(if overflow { Visibility::Inherited } else { Visibility::Hidden });
    }
    bounds
}

fn guide_text(page: Page, settings: Option<&settings_runtime::PlayerSettingsState>) -> String {
    contents(page, |action| {
        // The Hand page teaches the reversible gesture when either slot has Tab.
        // Keys still lists the player's preferred binding.
        if page == Page::Hand
            && action == GameAction::NextCreature
            && settings_runtime::action_keys(settings, action).any(|key| key == KeyCode::Tab)
        {
            return "Tab";
        }
        settings.map_or_else(
            || action.default_slot().primary.map_or("Unbound", crate::player_settings::BindableKey::label),
            |s| s.first_key_label(action),
        )
    })
}

pub(super) fn sync(world: &mut World, size: Vec2, blocked: bool) -> (bool, ScrollBounds) {
    let open = !blocked
        && world.resource::<Fvr05ProductionUxStateResource>().show_help
        && !world.get_resource::<menu::MenuState>().is_some_and(menu::captures_input_state)
        && !station_or_shaper_open(world);
    #[cfg(feature = "gpu-runtime")]
    let open = open
        && !world
            .get_resource::<ProductionConversationLineageUiState>()
            .is_some_and(|state| state.blocks_world_shortcuts());
    let settings = world.get_resource::<settings_runtime::PlayerSettingsState>();
    let inset =
        settings.map_or(0., |s| f32::from(100 - s.live_preview().display.safe_area_percent.clamp(85, 100)) * 0.005);
    let text_scale = settings.map_or(1., |s| s.live_preview().accessibility.ui_text_size.scale());
    let margin = Vec2::splat(12.) + size * inset;
    let page = world.resource::<HudInput>().page;
    let text = open.then(|| guide_text(page, settings));
    #[cfg(feature = "gpu-runtime")]
    for (mut node, mut vis) in world.query_filtered::<(&mut Node, &mut Visibility), With<FindGiftRow>>().iter_mut(world)
    {
        let show = open && page == Page::Care;
        set_display_if_changed(&mut node, if show { Display::Flex } else { Display::None });
        vis.set_if_neq(if show { Visibility::Inherited } else { Visibility::Hidden });
    }
    #[cfg(feature = "production-voxel-frontend")]
    workshop::sync(world, open && page == Page::Island);
    for (mut n, mut v, mut a) in
        world.query_filtered::<(&mut Node, &mut Visibility, &mut AccessibilityNode), With<Panel>>().iter_mut(world)
    {
        v.set_if_neq(if open { Visibility::Inherited } else { Visibility::Hidden });
        set_display_if_changed(&mut n, if open { Display::Flex } else { Display::None });
        if a.is_hidden() == open {
            if open {
                a.clear_hidden();
            } else {
                a.set_hidden();
            }
        }
        if open {
            let width = px((size.x - 2. * margin.x).clamp(0., 435.));
            // A small window may have no room between the strip and the dock.
            // Keep the tabs and close button in reach even there.
            let below_strip = if size.x - 2. * margin.x < 355. { 82. } else { 50. };
            let top = margin.y + if size.y - 2. * margin.y - below_strip >= 200. { below_strip } else { 0. };
            let height = px((size.y - top - margin.y).max(0.));
            if (n.left, n.top, n.width, n.max_height) != (px(margin.x), px(top), width, height) {
                n.left = px(margin.x);
                n.top = px(top);
                n.width = width;
                n.max_height = height;
            }
        }
    }
    if let Some(text) = text {
        for (mut value, mut font) in world.query_filtered::<(&mut Text, &mut TextFont), With<Body>>().iter_mut(world) {
            set_text_if_changed(&mut value, &text);
            let px = if size.y < 620. || size.x < 460. { 13. } else { 15. } * text_scale;
            if font.font_size != bevy::text::FontSize::Px(px) {
                font.font_size = bevy::text::FontSize::Px(px);
            }
        }
    }
    (open, sync_pages(world, open.then_some(page)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_scroll_button(w: &mut World, control: Control, label: &str, enabled: bool) {
        let (_, acc, children) =
            w.query::<(&Control, &AccessibilityNode, &Children)>().iter(w).find(|(c, _, _)| **c == control).unwrap();
        assert!(!acc.is_hidden());
        assert_eq!(!acc.is_disabled(), enabled, "{control:?}");
        assert_eq!(w.get::<Text>(children[0]).unwrap().0, label);
    }

    #[test]
    fn short_guide_scrolls_without_zooming_the_world_and_resets_for_each_tab() {
        use bevy::ecs::message::Messages;
        use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
        for size in [Vec2::new(320., 240.), Vec2::new(640., 360.), Vec2::new(800., 480.)] {
            let mut app = care_dock::tests::layout_app(size);
            let w = app.world_mut();
            super::super::spawn(w);
            w.init_resource::<ButtonInput<MouseButton>>();
            w.init_resource::<Messages<MouseWheel>>();
            w.resource_mut::<Fvr05ProductionUxStateResource>().show_help = true;
            w.resource_mut::<HudInput>().page = Page::Care;
            // This CPU layout fixture has no font atlas. Simulate a tall
            // wrapped page, leaving the rest to the real flex layout.
            w.query_filtered::<&mut Node, With<Body>>().single_mut(w).unwrap().min_height = px(510.);
            for _ in 0..4 {
                super::super::sync(app.world_mut());
                app.update();
            }
            let w = app.world_mut();
            let (panel, pose) =
                w.query_filtered::<(&ComputedNode, &bevy::ui::UiGlobalTransform), With<Panel>>().single(w).unwrap();
            let bottom = pose.affine().transform_point2(Vec2::ZERO).y + 0.5 * panel.size().y;
            assert!(bottom <= size.y - 11., "guide bottom {bottom} at {size:?}");
            let (pager, vis) = w.query_filtered::<(&ComputedNode, &Visibility), With<PageButtons>>().single(w).unwrap();
            assert!(*vis == Visibility::Inherited && pager.size().y >= 28.);
            let mut pane = w.query_filtered::<(&ComputedNode, &ScrollPosition), With<ReadingPane>>();
            let offset =
                |w: &mut World| w.query_filtered::<&ScrollPosition, With<ReadingPane>>().single(w).unwrap().0.y;
            let (node, pos) = pane.single(w).unwrap();
            let limit = scroll_room(node);
            assert!(node.size().y >= 40. && limit > 0. && pos.0.y == 0.);
            check_scroll_button(w, Control::GuideUp, "Top of page", false);
            check_scroll_button(w, Control::GuideDown, "Scroll down", true);
            w.write_message(MouseWheel {
                unit: MouseScrollUnit::Line,
                x: 0.,
                y: -1.,
                window: Entity::PLACEHOLDER,
                phase: bevy::input::touch::TouchPhase::Moved,
            });
            collect_input(w);
            assert!(!w.resource::<Messages<MouseWheel>>().is_empty(), "guide stole island zoom");
            let root = w.query_filtered::<Entity, With<Panel>>().single(w).unwrap();
            assert_eq!(w.get::<Visibility>(root), Some(&Visibility::Inherited));
            // The CPU layout app omits Bevy's visibility and pointer systems.
            // A stale hover on a hidden node must not take a wheel event.
            w.entity_mut(root).insert((UiPointer::Hovered, InheritedVisibility::HIDDEN));
            collect_input(w);
            assert!(!w.resource::<Messages<MouseWheel>>().is_empty());
            w.entity_mut(root).insert(InheritedVisibility::VISIBLE);
            collect_input(w);
            assert!(w.resource::<Messages<MouseWheel>>().is_empty(), "wheel leaked past the visible guide");
            assert!(w.resource::<HudInput>().pointer, "guide did not claim the pointer");
            assert_eq!(offset(w), 42.);
            for _ in 0..24 {
                let mut action = Some(Control::GuideDown);
                scroll(w, &mut action);
                assert!(action.is_none());
            }
            assert_eq!(offset(w), limit);
            super::super::sync(w);
            check_scroll_button(w, Control::GuideDown, "End of page", false);
            check_scroll_button(w, Control::GuideUp, "Scroll up", true);
            scroll(w, &mut Some(Control::GuideUp));
            super::super::sync(w);
            check_scroll_button(w, Control::GuideDown, "Scroll down", true);
            assert!(offset(w) < limit);
            w.resource_mut::<HudInput>().page = Page::Hand;
            super::super::sync(w);
            assert_eq!(offset(w), 0.);
            w.query_filtered::<&mut Node, With<Body>>().single_mut(w).unwrap().min_height = px(20.);
            for _ in 0..3 {
                app.update();
                super::super::sync(app.world_mut());
            }
            let w = app.world_mut();
            assert_eq!(*w.query_filtered::<&Visibility, With<PageButtons>>().single(w).unwrap(), Visibility::Hidden);
        }
    }

    fn navigation_app() -> App {
        use bevy::{ecs::message::Messages, input::mouse::MouseWheel};
        let mut app = care_dock::tests::layout_app(Vec2::new(640., 360.));
        super::super::spawn(app.world_mut());
        app.init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<Messages<MouseWheel>>()
            .init_resource::<menu::MenuState>()
            .init_resource::<god_hand::HandInteraction>()
            .insert_resource(Fvr04ProductionCreatureFollowResource { enabled: false, target_stable_id: None })
            .add_systems(
                Update,
                (
                    collect_input,
                    care_dock::collect_input,
                    menu::handle_input,
                    handle_fvr04_camera_follow_input.run_if(menu::world_input_allowed).run_if(navigation_input_allowed),
                )
                    .chain(),
            );
        let w = app.world_mut();
        w.query_filtered::<&mut Window, With<PrimaryWindow>>().single_mut(w).unwrap().focused = true;
        w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = true;
        for n in 1..=3 {
            let stable_id = WorldEntityId(n);
            w.spawn((
                ProductionCreatureAssemblyRoot { stable_id, organism_id: OrganismId(n), display_only: true },
                Fvr03ProductionVoxelCreatureMarker { stable_id, tile: VoxelTileCoord::new(n as i32, 0) },
            ));
        }
        app
    }

    fn navigate(w: &mut World, keys: &[KeyCode]) -> Option<WorldEntityId> {
        let mut input = w.resource_mut::<ButtonInput<KeyCode>>();
        input.reset_all();
        for &key in keys {
            input.press(key);
        }
        w.run_schedule(Update);
        w.resource::<Fvr03ProductionVoxelSelectionResource>().selected.and_then(|s| s.stable_id)
    }

    #[test]
    fn closing_compact_guide_leaves_creature_shortcuts_available_over_the_dock() {
        use bevy::{ecs::system::RunSystemOnce, ui::UiGlobalTransform};
        let mut app = navigation_app();
        let w = app.world_mut();
        w.resource_mut::<Fvr05ProductionUxStateResource>().show_help = true;
        w.resource_mut::<HudInput>().page = Page::Care;
        w.query_filtered::<&mut Node, With<Body>>().single_mut(w).unwrap().min_height = px(510.);
        for _ in 0..4 {
            super::super::sync(app.world_mut());
            app.update();
        }
        // The CPU layout fixture omits picking. Use the real button centre for both hits.
        let w = app.world_mut();
        let (down, at) = w
            .query::<(Entity, &Control, &UiGlobalTransform)>()
            .iter(w)
            .find_map(|(e, c, t)| (*c == Control::GuideDown).then(|| (e, t.affine().transform_point2(Vec2::ZERO))))
            .unwrap();
        let under = w
            .query_filtered::<(Entity, &ComputedNode, &UiGlobalTransform), With<care_dock::Action>>()
            .iter(w)
            .find_map(|(e, n, t)| n.contains_point(*t, at).then_some(e))
            .expect("guide button above care toolbar");
        w.entity_mut(down).insert((UiPointer::Pressed, InheritedVisibility::VISIBLE));
        w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
        assert_eq!(navigate(w, &[]), None);
        w.resource_mut::<ButtonInput<MouseButton>>().reset_all();
        w.entity_mut(down).insert(UiPointer::Hovered);
        assert_eq!(navigate(w, &[KeyCode::Tab]), None);
        assert_eq!(navigate(w, &[KeyCode::Escape]), None);
        assert!(!w.resource::<Fvr05ProductionUxStateResource>().show_help);
        w.entity_mut(down).insert((UiPointer::None, InheritedVisibility::HIDDEN));
        w.entity_mut(under).insert(UiPointer::Hovered);
        for _ in 0..3 {
            assert_eq!(navigate(w, &[]), None);
        }
        assert!(w.run_system_once(menu::world_input_allowed).unwrap());
        assert!(!w.run_system_once(care_dock::world_input_allowed).unwrap());
        assert_eq!(navigate(w, &[KeyCode::Tab]), Some(WorldEntityId(1)));
        assert_eq!(
            w.resource::<Fvr03ProductionVoxelSelectionResource>().selected.unwrap().kind,
            StableVoxelRefKind::Creature
        );
        assert_eq!(navigate(w, &[KeyCode::ShiftLeft, KeyCode::Tab]), Some(WorldEntityId(3)));
        assert!(!w.run_system_once(care_dock::world_input_allowed).unwrap());
    }

    #[test]
    fn toolbar_hover_respects_bindings_and_keeps_presses_and_trays_exclusive() {
        use crate::player_settings::{BindingSlotIndex, GamepadAction};
        let mut app = navigation_app();
        let w = app.world_mut();
        let button = w
            .query::<(Entity, &care_dock::Action)>()
            .iter(w)
            .find_map(|(e, a)| (*a == care_dock::Action::Pet).then_some(e))
            .unwrap();
        w.entity_mut(button).insert(UiPointer::Hovered);
        let mut settings = settings_runtime::tests::test_state(std::path::Path::new("."));
        assert_eq!(
            settings.draft.kbm.rebind_key(GameAction::NextCreature, BindingSlotIndex::Secondary, BindableKey::KeyD),
            None
        );
        w.insert_resource(settings);
        assert_eq!(navigate(w, &[KeyCode::Tab]), None);
        assert_eq!(navigate(w, &[KeyCode::KeyD]), Some(WorldEntityId(1)));
        w.insert_resource(settings_runtime::GamepadWorldInput {
            just_pressed: vec![GamepadAction::NextCreature],
            ..default()
        });
        assert_eq!(navigate(w, &[]), Some(WorldEntityId(2)));
        w.remove_resource::<settings_runtime::GamepadWorldInput>();
        w.resource_mut::<god_hand::HandInteraction>().held = Some(WorldEntityId(9));
        assert_eq!(navigate(w, &[KeyCode::KeyD]), Some(WorldEntityId(2)));
        assert_eq!(w.resource::<god_hand::HandInteraction>().held, Some(WorldEntityId(9)));
        w.resource_mut::<god_hand::HandInteraction>().held = None;
        w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Right);
        assert_eq!(navigate(w, &[KeyCode::KeyD]), Some(WorldEntityId(2)));
        w.resource_mut::<ButtonInput<MouseButton>>().reset_all();
        w.entity_mut(button).insert(UiPointer::Pressed);
        w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
        assert_eq!(navigate(w, &[KeyCode::KeyD]), Some(WorldEntityId(2)));
        w.resource_mut::<ButtonInput<MouseButton>>().reset_all();
        w.entity_mut(button).insert(UiPointer::Hovered);
        assert_eq!(navigate(w, &[KeyCode::KeyX]), Some(WorldEntityId(2)));
        assert_eq!(navigate(w, &[KeyCode::KeyD]), Some(WorldEntityId(2)));
        assert_eq!(navigate(w, &[KeyCode::Escape]), Some(WorldEntityId(2)));
        assert_eq!(navigate(w, &[KeyCode::KeyD]), Some(WorldEntityId(3)));
    }

    #[test]
    fn guide_teaches_mouse_controls_when_shortcuts_are_unassigned() {
        for page in [Page::Hand, Page::Care, Page::Island] {
            assert!(!contents(page, |_| "Unbound").contains("Unbound"));
        }
        let remap = |a| if a == GameAction::ToggleShaper { "Q" } else { "Unbound" };
        let island = contents(Page::Island, remap);
        assert!(island.contains("Hearth oak for acorns") && island.contains("Point at its base"));
        assert!(island.contains("Hold the young stem") && island.contains("Right-drag orbits. Right-click cancels."));
        assert!(island.contains("gold ring") && island.contains("Choose Kiln"));
        assert!(island.contains("Take ball"));
        assert!(island.contains("only with Shaper open") && island.contains("Scoop clay, then hold Shift"));
        assert!(island.contains("hold Shift + left mouse") && island.contains("Press Esc, then right-click an acorn"));
        let mouse = contents(Page::Hand, remap);
        assert!(mouse.contains("arrow beside the portrait"));
        assert!(mouse.contains("eyes open") && mouse.contains("Asleep badge") && mouse.contains("pet or praise"));
        assert!(guide_text(Page::Hand, None).contains("Shift+Tab goes back"));
        let mut settings = settings_runtime::tests::test_state(std::path::Path::new("."));
        settings.draft.kbm.rebind_key(
            GameAction::NextCreature,
            crate::player_settings::BindingSlotIndex::Secondary,
            BindableKey::KeyD,
        );
        let changed = guide_text(Page::Hand, Some(&settings));
        assert!(changed.contains("focuses the next creature") && !changed.contains("Tab"));
        assert!(contents(Page::Island, remap).contains("press Q to open Shaper"));
        assert!(contents(Page::Keys, remap).contains("Q Shaper"));
        let hand = contents(Page::Hand, remap);
        assert!(hand.contains("portrait") && hand.contains("rename"));
        let care = contents(Page::Care, remap);
        assert!(care.contains("beside the satchel") && care.contains("click the pear to offer it"));
        assert!(care.contains("hold the ripe pear") && care.contains("click the satchel"));
        assert!(care.contains("Shift + right-drag a loose toy ball") && care.contains("chime arch and release"));
        assert!(care.contains("Click Say or press Enter") && care.contains("first button or Tab"));
        assert!(
            care.contains("sprout on the top bar to open Garden")
                && care.contains("Click a pin")
                && care.contains("Visit Bed")
                && care.contains("pin on the left")
                && care.contains("Find listener")
                && care.contains("Next listener")
                && care.contains("Next Ready")
        );
        let care = contents(Page::Care, |a| if a == GameAction::GardenSurvey { "Q" } else { "Unbound" });
        assert!(care.contains("sprout on the top bar or press Q"));
    }

    #[test]
    fn guide_labels_follow_key_changes_and_the_panel_respects_the_viewport() {
        let keys = contents(Page::Keys, |action| if action == GameAction::QuickSave { "Q" } else { "Unbound" });
        assert!(keys.contains("Q Save") && keys.contains("Unbound Feed"));
        assert!(keys.contains("Unbound Slap (hurts)"));
        for size in [Vec2::new(360., 640.), Vec2::new(1280., 720.), Vec2::new(1920., 1080.)] {
            let mut app = care_dock::tests::layout_app(size);
            super::super::spawn(app.world_mut());
            app.world_mut().resource_mut::<Fvr05ProductionUxStateResource>().show_help = true;
            for page in [Page::Hand, Page::Care, Page::Island, Page::Keys] {
                let w = app.world_mut();
                w.resource_mut::<HudInput>().page = page;
                super::super::sync(w);
                app.update();
                let w = app.world_mut();
                let (panel, node, visible) =
                    w.query_filtered::<(&ComputedNode, &Node, &Visibility), With<Panel>>().single(w).unwrap();
                assert!(*visible == Visibility::Inherited && node.display == Display::Flex);
                assert!(panel.size().x <= size.x - 23. && panel.size().x >= 300., "{:?}", panel.size());
                let buttons: Vec<_> = w
                    .query::<(&Control, &ComputedNode)>()
                    .iter(w)
                    .filter(|(c, _)| matches!(c, Control::Guide(_) | Control::CloseGuide))
                    .collect();
                assert_eq!(buttons.len(), 5);
                assert!(
                    buttons.iter().all(|(_, n)| n.size().min_element() >= 28.),
                    "unusable pointer target at {size:?}"
                );
                #[cfg(feature = "gpu-runtime")]
                {
                    let (a, n) = w
                        .query::<(&AccessibilityNode, &ComputedNode)>()
                        .iter(w)
                        .find(|(a, _)| a.label() == Some("Find last gift"))
                        .unwrap();
                    assert_eq!(a.is_hidden(), page != Page::Care);
                    if page == Page::Care {
                        assert!(n.size().x >= 145. && n.size().y >= 28., "unusable gift finder at {size:?}");
                    }
                }
                let finders: Vec<_> = w
                    .query::<(&AccessibilityNode, &ComputedNode)>()
                    .iter(w)
                    .filter(|(a, _)| matches!(a.label(), Some("Find Studio" | "Find Kiln")))
                    .collect();
                assert_eq!(finders.len(), if cfg!(feature = "production-voxel-frontend") { 2 } else { 0 });
                for (a, n) in finders {
                    assert_eq!(a.is_hidden(), page != Page::Island);
                    if page == Page::Island {
                        assert!(n.size().x >= 100. && n.size().y >= 28., "unusable finder at {size:?}");
                    }
                }
                let text = w.query_filtered::<&Text, With<Body>>().single(w).unwrap();
                assert!(!text.0.is_empty());
            }
            let w = app.world_mut();
            w.resource_mut::<Fvr05ProductionUxStateResource>().show_help = false;
            super::super::sync(w);
            assert!(w.query_filtered::<&AccessibilityNode, With<Panel>>().single(w).unwrap().is_hidden());
        }
    }
}
