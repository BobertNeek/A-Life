//! A mouse-accessible reference that leaves the island running and the dock usable.
use super::*;
use crate::player_settings::GameAction;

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
    let row =
        world.spawn((Node { column_gap: px(4.), align_items: AlignItems::Center, ..default() }, ChildOf(panel))).id();
    for (action, text, label) in [
        (Control::Guide(Page::Hand), "Hand", "Camera and hand"),
        (Control::Guide(Page::Care), "Care", "Food, gardening and speech"),
        (Control::Guide(Page::Island), "Island", "Shaper, Studio and Kiln"),
        (Control::Guide(Page::Keys), "Keys", "Keyboard shortcuts"),
        (Control::CloseGuide, "×", "Close field guide"),
    ] {
        button(world, row, action, text, label);
    }
    #[cfg(feature = "gpu-runtime")]
    {
        let row = world
            .spawn((FindGiftRow, Node { display: Display::None, ..default() }, Visibility::Hidden, ChildOf(panel)))
            .id();
        button(world, row, Control::FindGift, "Find last gift", "Find last gift");
    }
    #[cfg(feature = "production-voxel-frontend")]
    workshop::spawn(world, panel);
    world.spawn((
        Body,
        Text::default(),
        TextFont::from_font_size(15.),
        TextColor(skin::IVORY),
        TextLayout::linebreak(bevy::text::LineBreak::WordOrCharacter),
        Node { width: percent(100), ..default() },
        FocusPolicy::Pass,
        bevy::picking::Pickable::IGNORE,
        ChildOf(panel),
    ));
}

pub(super) fn button(world: &mut World, row: Entity, action: Control, text: &str, label: &str) {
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
    world.spawn((skin::text(text, if close { 18. } else { 14. }), ChildOf(button)));
}

fn contents(page: Page, key: impl Fn(GameAction) -> &'static str) -> String {
    use GameAction::*;
    let shortcut = |action, fallback| match key(action) {
        "Unbound" => fallback,
        k => k,
    };
    match page {
        Page::Hand => format!(
            "Click a creature to see its needs. Click its name to rename it. {} to find it. {} visits the next one.\n\n\
             Drag empty ground to pan. Right-drag to orbit. Scroll to zoom.{}\n\n\
             Hold the left button and rub side to side for a second to pet. Hold the right button to lead. Release to let go.\n\n\
             Shift + right-click lifts a creature. Click open ground to set it down. Hold left to carry loose items.",
            match key(FindCreature) {
                "Unbound" => "Click its portrait".to_owned(),
                k => format!("Click its portrait or press {k}"),
            },
            shortcut(NextCreature, "The arrow beside the portrait"),
            match key(CameraReset) {
                "Unbound" => String::new(),
                k => format!(" {k} resets the view."),
            }),
        Page::Care => format!(
            "Select a creature or the ground. Open the apple and pick a food.{}\n\n\
             Select soil and use the garden tool to plant, water sprouts and pick pears. Select a nearby creature to offer a pear.\n\n\
             Click the sprout on the top bar{} to open Garden. Choose a bed with the arrows, then click Visit Bed in the middle.\n\n\
             Open the speech bubble to type or pick words. Enter sends from the selected spot. Nearby creatures can hear you.\n\n\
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
            "Choose Create ball in Studio. Set it down if held. At the Kiln, choose Load ball, then Fire to awaken a creature.\n\n\
             Drag items to the satchel. {} to open it. Stored balls wait for you.\n\n\
             {} to open Shaper. Click to build. Hold to finish faster. Drag to lay paths or shape land. Middle-drag pans. R turns a building. Right-click cancels. Ctrl+Z undoes, Ctrl+Y redoes.",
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
             {} Feed    {} Move food    {} Pet    {} Play\n{} Praise    {} Scold    {} Tap    {} Talk\n{} Plant    {} Satchel    {} Find gift\n\n\
             {} Map    {} Family    {} Garden    {} Shaper\n{} Photo    F12 Screenshot    {} Guide\n{} Narration    {} Translation",
            key(PlayPause), key(Speed1x), key(Speed2x), key(Speed4x), key(SpeedMax), key(QuickSave), key(QuickLoad),
            key(FindCreature), key(FollowToggle), key(UrgentCreature), key(PrevCreature), key(NextCreature),
            key(CameraIsometric), key(CameraOrbit), key(CameraReset), key(PlaceFood), key(MoveFood), key(Pet),
            key(OfferToy), key(Praise), key(Scold), key(Slap), key(OpenSpeech), key(GardenTool), key(Inventory),
            key(Fieldglass), key(OpenMap), key(OpenFamily), key(GardenSurvey), key(ToggleShaper), key(PhotoShutter), key(ToggleHelp),
            key(SpeechNarration), key(SpeechTranslation)),
    }
}

pub(super) fn sync(world: &mut World, size: Vec2, blocked: bool) -> bool {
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
    let margin = Vec2::splat(12.) + size * inset;
    let page = world.resource::<HudInput>().page;
    let text = open.then(|| {
        contents(page, |a| {
            settings.map_or_else(
                || a.default_slot().primary.map_or("Unbound", crate::player_settings::BindableKey::label),
                |s| s.first_key_label(a),
            )
        })
    });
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
            let top = px(margin.y + if size.x - 2. * margin.x < 355. { 82. } else { 50. });
            if (n.left, n.top, n.width) != (px(margin.x), top, width) {
                n.left = px(margin.x);
                n.top = top;
                n.width = width;
            }
        }
    }
    if let Some(text) = text {
        for (mut value, mut font) in world.query_filtered::<(&mut Text, &mut TextFont), With<Body>>().iter_mut(world) {
            set_text_if_changed(&mut value, &text);
            let px = if size.y < 620. || size.x < 460. { 13. } else { 15. };
            if font.font_size != bevy::text::FontSize::Px(px) {
                font.font_size = bevy::text::FontSize::Px(px);
            }
        }
    }
    open
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guide_teaches_mouse_controls_when_shortcuts_are_unassigned() {
        for page in [Page::Hand, Page::Care, Page::Island] {
            assert!(!contents(page, |_| "Unbound").contains("Unbound"));
        }
        let remap = |a| if a == GameAction::ToggleShaper { "Q" } else { "Unbound" };
        assert!(contents(Page::Island, remap).contains("press Q to open Shaper"));
        assert!(contents(Page::Keys, remap).contains("Q Shaper"));
        let hand = contents(Page::Hand, remap);
        assert!(hand.contains("portrait") && hand.contains("rename"));
        let care = contents(Page::Care, remap);
        assert!(care.contains("sprout on the top bar to open Garden") && care.contains("Visit Bed"));
        let care = contents(Page::Care, |a| if a == GameAction::GardenSurvey { "Q" } else { "Unbound" });
        assert!(care.contains("sprout on the top bar or press Q"));
    }

    #[test]
    fn guide_labels_follow_key_changes_and_the_panel_respects_the_viewport() {
        let keys = contents(Page::Keys, |action| if action == GameAction::QuickSave { "Q" } else { "Unbound" });
        assert!(keys.contains("Q Save") && keys.contains("Unbound Feed"));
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
