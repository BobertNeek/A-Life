//! Short, non-interactive captions. A request, a placement and a response are different events.
use super::*;

#[derive(Component)]
struct Banner;
#[derive(Component)]
struct Caption;

#[derive(Default)]
pub(super) struct Feedback {
    text: &'static str,
    seconds: f32,
    introduced: bool,
    #[cfg(feature = "gpu-runtime")]
    utterance: Option<u64>,
}

impl Feedback {
    pub(super) fn show(&mut self, text: &'static str) {
        self.text = text;
        self.seconds = 4.5;
        self.introduced = true;
    }

    pub(super) fn care(&mut self, action: Action, result: Evidence) {
        let msg = match (action, result) {
            (Action::Speech, Evidence::None) => return, // Opening the composer isn't speaking.
            (_, Evidence::Unavailable) => "This action is unavailable right now.",
            (Action::Food, Evidence::Rejected) => "Couldn’t place food. Try a clear patch of ground.",
            (_, Evidence::Rejected) => "Couldn’t reach a creature. Select one and try again.",
            (_, Evidence::None) => "Out of reach. Move the hand closer and try again.",
            (Action::Food, Evidence::Placed(_)) => "Food placed. Watch who takes a bite.",
            (_, Evidence::Placed(_)) => "Ball placed. Drag and release to roll it.",
            (_, Evidence::Rolled(_)) => "Ball nudged.",
            (Action::Pet, Evidence::Queued) => "Pet offered.",
            (Action::Praise, Evidence::Queued) => "Praise offered.",
            (Action::Scold, Evidence::Queued) => "Scolding offered.",
            (_, Evidence::Queued) => "Touch offered.",
        };
        self.show(msg);
    }
}

pub(super) fn spawn(world: &mut World) {
    let banner = world
        .spawn((
            Banner,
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

pub(super) fn sync(world: &mut World, size: Vec2, hidden: bool) {
    let settings = world.get_resource::<settings_runtime::PlayerSettingsState>();
    let live = settings.map(|s| s.live_preview());
    let ux = world.resource::<Fvr05ProductionUxStateResource>();
    let hidden = hidden
        || ux.show_help
        || live.is_some_and(|s| !s.gameplay.contextual_hints)
        || world.get_resource::<menu::MenuState>().is_some_and(menu::captures_input_state);
    #[cfg(feature = "gpu-runtime")]
    let speech = world.get_resource::<ProductionConversationLineageUiState>();
    #[cfg(feature = "gpu-runtime")]
    let hidden = hidden || speech.is_some_and(|s| s.blocks_world_shortcuts());
    let dock = world.resource::<State>();
    let hidden = hidden || dock.drawer.open;
    let mut message = "";
    let mut food_move = None;
    let inset = live.map_or(0., |l| (100 - l.display.safe_area_percent.clamp(85, 100)) as f32 * 0.005);
    if !hidden {
        let hand = world.get_resource::<god_hand::HandInteraction>();
        let active = if hand.is_some_and(|h| h.leading.is_some()) {
            Some("Release the right button to let go.")
        } else if dock.garden_armed {
            Some("Click open soil to plant. Esc puts the tool away.")
        } else if dock.feed_open {
            Some("Choose a food to place it. Esc closes the basket.")
        } else {
            None
        };
        #[cfg(feature = "gpu-runtime")]
        let active = active.or_else(|| hand.and_then(god_hand::HandInteraction::carry_hint));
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
        let spoken = speech.and_then(|s| s.last_player_emission.map(|(id, _)| id));
        let mut dock = world.resource_mut::<State>();
        let feedback = &mut dock.notice;
        #[cfg(feature = "gpu-runtime")]
        if feedback.utterance != spoken {
            feedback.utterance = spoken;
            if spoken.is_some() {
                feedback.show("Words spoken. The ring shows how far sound travels.");
            }
        }
        if let Some(tip) = active.or(food_move.as_deref()) {
            feedback.introduced = true;
            feedback.seconds = 0.;
            message = tip;
        } else {
            if !feedback.introduced && first {
                let tip = match (card, toolbar) {
                    (true, true) => "Click the portrait to find your creature. Open ? for the field guide.",
                    (true, false) => "Click the portrait to find your creature. Use the apple to offer food.",
                    _ => "Click a creature to select it. Use the apple to offer food.",
                };
                feedback.show(tip);
                feedback.seconds = 14.;
            }
            if feedback.seconds > 0. {
                feedback.seconds -= dt;
                message = feedback.text;
            }
        }
    }
    let display = if message.is_empty() { Display::None } else { Display::Flex };
    for mut node in world.query_filtered::<&mut Node, With<Banner>>().iter_mut(world) {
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
    fn captions_are_optional_and_distinguish_placement_from_an_animal_response() {
        let size = Vec2::new(1280., 720.);
        let mut app = super::super::tests::layout_app(size);
        let w = app.world_mut();
        let scene = super::super::tests::authoritative_world();
        w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&scene).unwrap());
        sync(w, size, false);
        assert!(caption(w).contains("Click"));
        w.resource_mut::<State>().record(Action::Food, Evidence::Placed(WorldEntityId(9)));
        sync(w, size, false);
        assert!(caption(w).starts_with("Food placed."));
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
        let mut settings = settings_runtime::tests::test_state(&std::env::temp_dir());
        settings.draft.gameplay.contextual_hints = false;
        settings.applied.gameplay.contextual_hints = false;
        w.insert_resource(settings);
        sync(w, size, false);
        assert_eq!(caption(w), "");
    }
}
