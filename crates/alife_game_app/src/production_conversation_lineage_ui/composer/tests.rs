//! Bounded CPU Bevy layout/hit-testing and shared control tests. No live GPU
//! input handler, OS accessibility service, neural execution or glyph rendering.
use super::*;
use crate::production_voxel_renderer::{
    care_dock::tests::{cpu_focus_fixture_stack, focus_cursor, layout_app},
    menu,
};
use bevy::{
    camera::RenderTarget,
    input::touch::Touches,
    ui::{ComputedNode, UiGlobalTransform},
};

fn state() -> ProductionConversationLineageUiState {
    super::super::speech_completion_state_tests::state()
}
fn app(size: Vec2, text: &str) -> App {
    let mut app = layout_app(size);
    let mut state = state();
    state.prepare_typed_speech_fixture(text);
    app.insert_resource(state);
    spawn(app.world_mut());
    adapt(app.world_mut());
    app.update();
    app.update();
    app
}
fn entity<T: Component>(world: &mut World) -> Entity {
    world
        .query_filtered::<Entity, With<T>>()
        .single(world)
        .unwrap()
}
fn bounds(world: &World, e: Entity) -> (Vec2, Vec2) {
    let center = world
        .get::<UiGlobalTransform>(e)
        .unwrap()
        .affine()
        .translation;
    let half = world.get::<ComputedNode>(e).unwrap().size() * 0.5;
    (center - half, center + half)
}
fn contains(parent: (Vec2, Vec2), child: (Vec2, Vec2)) -> bool {
    child.0.cmpge(parent.0 - Vec2::splat(0.1)).all()
        && child.1.cmple(parent.1 + Vec2::splat(0.1)).all()
}
fn control(world: &mut World, c: Control) -> Entity {
    world
        .query::<(Entity, &Control)>()
        .iter(world)
        .find_map(|(e, a)| (*a == c).then_some(e))
        .unwrap()
}
#[test]
fn wordless_controls_stay_fixed_above_long_drafts_at_four_viewports_and_error_gutters() {
    let mut fixtures = Vec::new();
    for size in [
        Vec2::new(1280.0, 720.0),
        Vec2::new(640.0, 360.0),
        Vec2::new(320.0, 480.0),
        Vec2::new(320.0, 240.0),
    ] {
        let dock_height = crate::production_voxel_renderer::care_dock::dock_size(size).y;
        for error in [false, true] {
            let draft = "x".repeat(MAX_TYPED_CHARS);
            let mut app = app(size, &draft);
            app.world_mut()
                .resource_mut::<Fvr05ProductionUxStateResource>()
                .last_error = error.then(|| "synthetic rejection".into());
            adapt(app.world_mut());
            app.update();
            app.update();
            let root = entity::<ProductionSpeechComposerBounds>(app.world_mut());
            let root_box = bounds(app.world(), root);
            assert!(contains((Vec2::ZERO, size), root_box));
            // Reserve the dock plus its inset and the error gutter.
            let clearance = dock_height + if error { 36.0 } else { 20.0 };
            assert!(
                (root_box.1.y - (size.y - clearance)).abs() <= 0.1,
                "composer bottom {:?} must clear dock at {size:?}, error={error}",
                root_box.1
            );
            let mut boxes = Vec::new();
            for c in CONTROLS {
                let e = control(app.world_mut(), c);
                let b = bounds(app.world(), e);
                assert!(contains(root_box, b));
                assert!(((b.1 - b.0) - Vec2::splat(48.0)).abs().max_element() < 0.1);
                assert!(!app
                    .world()
                    .get::<AccessibilityNode>(e)
                    .unwrap()
                    .label()
                    .unwrap()
                    .is_empty());
                assert!(app.world().get::<Text>(e).is_none());
                boxes.push(b);
            }
            for pair in boxes.windows(2) {
                assert!(pair[0].1.x <= pair[1].0.x);
            }
            let viewport = entity::<DraftViewport>(app.world_mut());
            let field = bounds(app.world(), viewport);
            assert!(contains(root_box, field));
            assert!(field.0.y >= boxes[0].1.y + 5.9);
            assert_eq!(
                app.world().get::<Node>(viewport).unwrap().overflow.y,
                bevy::ui::OverflowAxis::Scroll
            );
            let entry = entity::<ProductionSpeechEntryPanel>(app.world_mut());
            assert_eq!(
                app.world().get::<Text>(entry).unwrap().0,
                format!("{draft}|")
            );
            assert_eq!(
                app.world().get::<AccessibilityNode>(entry).unwrap().value(),
                Some(draft.as_str())
            );
            let mut texts = app.world_mut().query::<(Entity, &Text)>();
            for (entity, text) in texts.iter(app.world()) {
                let in_composer = std::iter::successors(Some(entity), |child| {
                    app.world().get::<ChildOf>(*child).map(ChildOf::parent)
                })
                .any(|ancestor| ancestor == root);
                if in_composer {
                    assert!(text.0 == format!("{draft}|") || text.0 == HELP);
                }
            }
            app.world_mut().clear_trackers();
            adapt(app.world_mut());
            assert!(
                !app.world()
                    .entity(entry)
                    .get_ref::<Text>()
                    .unwrap()
                    .is_changed(),
                "idle composer must not request text shaping again"
            );
            fixtures.push(serde_json::json!({"viewport":[size.x,size.y],"case":"long_draft","error":error,
                "nodes":crate::production_voxel_renderer::care_dock::tests::export_nodes(app.world_mut())}));
            app.world_mut()
                .resource_mut::<ProductionConversationLineageUiState>()
                .input_help_open = true;
            adapt(app.world_mut());
            app.update();
            app.update();
            let cancel = control(app.world_mut(), Control::Cancel);
            assert_eq!(bounds(app.world(), cancel), boxes[2]);
            assert_eq!(
                app.world()
                    .resource::<ProductionConversationLineageUiState>()
                    .input,
                draft
            );
            assert_eq!(
                app.world().get::<Node>(entry).unwrap().display,
                Display::None
            );
            assert_eq!(
                app.world().get::<ScrollPosition>(viewport).unwrap().0.y,
                0.0
            );
            fixtures.push(serde_json::json!({"viewport":[size.x,size.y],"case":"keyboard_help","error":error,
                "nodes":crate::production_voxel_renderer::care_dock::tests::export_nodes(app.world_mut())}));
            app.world_mut()
                .resource_mut::<ProductionConversationLineageUiState>()
                .input_help_open = false;
            app.world_mut()
                .resource_mut::<ProductionConversationLineageUiState>()
                .input = "what are you doing?".into();
            app.world_mut()
                .resource_mut::<ProductionConversationLineageUiState>()
                .address_selected = false;
            app.world_mut()
                .resource_mut::<ProductionConversationLineageUiState>()
                .input_cue = if error {
                SpeechInputCue::Failed
            } else {
                SpeechInputCue::Pending
            };
            adapt(app.world_mut());
            app.update();
            app.update();
            fixtures.push(serde_json::json!({"viewport":[size.x,size.y],"case":"broadcast_draft","error":error,
                "nodes":crate::production_voxel_renderer::care_dock::tests::export_nodes(app.world_mut())}));
        }
    }
    if let Ok(path) = std::env::var("ALIFE_SPEECH_COMPOSER_CPU_FIXTURE") {
        let receipt = serde_json::json!({"evidence_kind":"Actual CPU Bevy UiSurface geometry; synthetic draft and status state",
            "is_screenshot":false,"glyph_bounds_measured":false,"fixtures":fixtures});
        std::fs::write(path, serde_json::to_vec_pretty(&receipt).unwrap()).unwrap();
    }
}

#[test]
fn pictograms_compose_real_tokens_and_respect_the_draft_limit() {
    let mut draft = state();
    draft.prepare_typed_speech_fixture("");
    let keys = ButtonInput::default();
    for word in [Word::Look, Word::Eat] {
        assert!(!apply_controls(
            &mut draft,
            &keys,
            Some(Control::Word(word))
        ));
    }
    assert_eq!(draft.input, "look eat");
    draft.input = "x".repeat(MAX_TYPED_CHARS - 4);
    apply_controls(&mut draft, &keys, Some(Control::Word(Word::Eat)));
    assert!(draft.input.ends_with(" eat"));
    assert_eq!(draft.input.len(), MAX_TYPED_CHARS);
    let before = draft.input.clone();
    apply_controls(&mut draft, &keys, Some(Control::Word(Word::Rest)));
    assert_eq!(draft.input, before);
}

#[test]
fn keyboard_and_pointer_controls_preserve_addressing_and_cancel_wins() {
    let mut state = state();
    state.prepare_typed_speech_fixture("Ada, come here é猫");
    let draft = state.input.clone();
    let mut keys = ButtonInput::default();
    assert!(!apply_controls(&mut state, &keys, Some(Control::Address)));
    assert!(!state.address_selected);
    assert_eq!(state.input, draft);
    keys.press(KeyCode::Tab);
    assert!(!apply_controls(&mut state, &keys, Some(Control::Address)));
    assert!(
        state.address_selected,
        "simultaneous Tab and pointer toggle once"
    );
    keys.reset_all();
    keys.press(KeyCode::F1);
    assert!(!apply_controls(&mut state, &keys, Some(Control::Help)));
    assert!(state.input_help_open);
    assert_eq!(state.input, draft);
    keys.reset_all();
    keys.press(KeyCode::Escape);
    assert!(apply_controls(&mut state, &keys, Some(Control::Send)));
    assert!(!state.input_open);
    assert!(!state.input_help_open);
    assert!(state.input.is_empty());
    assert_eq!(state.input_cue, SpeechInputCue::None);
}
#[test]
fn status_cues_distinguish_pending_rejection_and_unavailable_without_success_claims() {
    let mut app = app(Vec2::new(320.0, 240.0), "new draft");
    let status = entity::<Status>(app.world_mut());
    let mut images = Vec::new();
    for cue in [
        SpeechInputCue::None,
        SpeechInputCue::Pending,
        SpeechInputCue::Failed,
        SpeechInputCue::Unavailable,
    ] {
        app.world_mut()
            .resource_mut::<ProductionConversationLineageUiState>()
            .input_cue = cue;
        adapt(app.world_mut());
        let a11y = app.world().get::<AccessibilityNode>(status).unwrap();
        assert!(!a11y.label().unwrap().contains("success"));
        let child = app.world().get::<Children>(status).unwrap()[0];
        assert_eq!(
            *app.world().get::<Visibility>(child).unwrap() == Visibility::Hidden,
            cue == SpeechInputCue::None
        );
        if cue != SpeechInputCue::None {
            images.push(app.world().get::<ImageNode>(child).unwrap().image.clone());
        }
        assert_eq!(
            app.world()
                .resource::<ProductionConversationLineageUiState>()
                .input,
            "new draft"
        );
    }
    assert!(images[0] != images[1] && images[1] != images[2] && images[0] != images[2]);
    let send = control(app.world_mut(), Control::Send);
    app.world_mut()
        .resource_mut::<ProductionConversationLineageUiState>()
        .input = " \t ".into();
    adapt(app.world_mut());
    assert!(app
        .world()
        .get::<AccessibilityNode>(send)
        .unwrap()
        .is_disabled());
}
fn install_focus_input(app: &mut App) {
    app.init_resource::<ButtonInput<MouseButton>>()
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<Touches>()
        .init_resource::<menu::MenuState>()
        .add_message::<ActionRequest>();
    let camera = entity::<Camera>(app.world_mut());
    app.world_mut()
        .entity_mut(camera)
        .insert(RenderTarget::default());
    app.add_systems(
        Update,
        (
            cpu_focus_fixture_stack,
            bevy::ui::ui_focus_system,
            collect_input,
        )
            .chain(),
    );
}
fn click(app: &mut App, c: Control) {
    let e = control(app.world_mut(), c);
    let b = bounds(app.world(), e);
    focus_cursor(app.world_mut(), (b.0 + b.1) * 0.5);
    app.world_mut()
        .resource_mut::<ButtonInput<MouseButton>>()
        .release(MouseButton::Left);
    app.update();
    app.world_mut()
        .resource_mut::<ButtonInput<MouseButton>>()
        .clear();
    app.world_mut()
        .resource_mut::<ButtonInput<MouseButton>>()
        .press(MouseButton::Left);
    app.update();
    assert_eq!(
        app.world().get::<Interaction>(e),
        Some(&Interaction::Pressed)
    );
}
#[test]
fn actual_ui_focus_clicks_repeated_cancel_and_held_dismissal_keep_world_capture() {
    let mut app = app(Vec2::new(320.0, 240.0), "é猫");
    install_focus_input(&mut app);
    let prior = app.world_mut().spawn_empty().id();
    app.world_mut().resource_mut::<InputState>().owns_focus = false;
    app.world_mut().resource_mut::<InputFocus>().0 = Some(prior);
    adapt(app.world_mut());
    let entry = entity::<ProductionSpeechEntryPanel>(app.world_mut());
    for _ in 0..4 {
        click(&mut app, Control::Address);
        let pending = app.world_mut().resource_mut::<InputState>().pending.take();
        assert_eq!(pending, Some(Control::Address));
        let keys = ButtonInput::default();
        apply_controls(
            &mut app
                .world_mut()
                .resource_mut::<ProductionConversationLineageUiState>(),
            &keys,
            pending,
        );
        adapt(app.world_mut());
        assert_eq!(app.world().resource::<InputFocus>().0, Some(entry));
        assert_eq!(
            app.world()
                .resource::<ProductionConversationLineageUiState>()
                .input,
            "é猫"
        );
        click(&mut app, Control::Cancel);
        let pending = app.world_mut().resource_mut::<InputState>().pending.take();
        assert_eq!(pending, Some(Control::Cancel));
        apply_controls(
            &mut app
                .world_mut()
                .resource_mut::<ProductionConversationLineageUiState>(),
            &keys,
            pending,
        );
        adapt(app.world_mut());
        assert_eq!(app.world().resource::<InputFocus>().0, Some(prior));
        assert!(app
            .world()
            .get::<AccessibilityNode>(entry)
            .unwrap()
            .is_hidden());
        app.world_mut().clear_trackers();
        adapt(app.world_mut());
        let hidden_entry = app.world().entity(entry);
        assert!(!hidden_entry.get_ref::<Text>().unwrap().is_changed());
        assert!(!hidden_entry.get_ref::<Node>().unwrap().is_changed());

        assert!(app
            .world()
            .resource::<ProductionConversationLineageUiState>()
            .blocks_world_shortcuts());
        focus_cursor(app.world_mut(), Vec2::new(2.0, 2.0));
        app.update();
        assert!(
            app.world()
                .resource::<ProductionConversationLineageUiState>()
                .blocks_world_shortcuts(),
            "held dismissal outside composer stays captured"
        );
        assert!(app.world().resource::<InputState>().pending.is_none());
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left);
        app.update();
        assert!(!app
            .world()
            .resource::<ProductionConversationLineageUiState>()
            .blocks_world_shortcuts());
        app.world_mut()
            .resource_mut::<ProductionConversationLineageUiState>()
            .prepare_typed_speech_fixture("é猫");
        adapt(app.world_mut());
        assert_eq!(app.world().get::<Text>(entry).unwrap().0, "é猫|");
        assert!(!app
            .world()
            .get::<AccessibilityNode>(entry)
            .unwrap()
            .is_hidden());
        app.update();
    }
}
#[test]
fn accessibility_requests_are_bounded_and_do_not_replay_after_focus_loss_or_close() {
    let mut app = app(Vec2::new(640.0, 360.0), "draft");
    install_focus_input(&mut app);
    let entry = entity::<ProductionSpeechEntryPanel>(app.world_mut());
    let send = control(app.world_mut(), Control::Send);
    let request = |action, target: Entity, data| {
        ActionRequest(accesskit::ActionRequest {
            action,
            target: accesskit::NodeId(target.to_bits()),
            data,
        })
    };
    app.world_mut().write_message(request(
        AccessibleAction::SetValue,
        entry,
        Some(ActionData::Value(("é猫\n".repeat(300)).into())),
    ));
    app.update();
    let state = app
        .world()
        .resource::<ProductionConversationLineageUiState>();
    assert_eq!(state.input.chars().count(), 512);
    assert!(!state.input.contains('\n'));
    let window = entity::<bevy::window::PrimaryWindow>(app.world_mut());
    app.world_mut().get_mut::<Window>(window).unwrap().focused = false;
    app.world_mut()
        .write_message(request(AccessibleAction::Click, send, None));
    app.update();
    assert!(app.world().resource::<InputState>().pending.is_none());
    app.world_mut().get_mut::<Window>(window).unwrap().focused = true;
    app.update();
    assert!(app.world().resource::<InputState>().pending.is_none());
    app.world_mut()
        .resource_mut::<ProductionConversationLineageUiState>()
        .input_open = false;
    app.world_mut()
        .write_message(request(AccessibleAction::Click, send, None));
    app.update();
    app.world_mut()
        .resource_mut::<ProductionConversationLineageUiState>()
        .open_player_speech_input();
    app.update();
    assert!(app.world().resource::<InputState>().pending.is_none());
    app.world_mut()
        .write_message(request(AccessibleAction::Click, send, None));
    app.update();
    assert_eq!(
        app.world().resource::<InputState>().pending,
        Some(Control::Send)
    );
}

#[test]
fn accepted_worker_completion_preserves_reopened_failed_or_cancelled_drafts() {
    let mut state = state();
    state.prepare_typed_speech_fixture("draft A");
    state.accept_player_speech_translation();
    state.prepare_typed_speech_fixture("é猫 draft B");
    state.input_cue = SpeechInputCue::Failed;
    state.complete_player_speech_input(PlayerSpeechCompletionOrigin::Worker);
    assert!(state.input_open);
    assert_eq!(state.input, "é猫 draft B");
    assert_eq!(state.input_cue, SpeechInputCue::Failed);
    let mut keys = ButtonInput::default();
    keys.press(KeyCode::Escape);
    assert!(apply_controls(&mut state, &keys, None));
    state.complete_player_speech_input(PlayerSpeechCompletionOrigin::Worker);
    assert!(!state.input_open);
    assert!(state.input.is_empty());
    assert_eq!(state.input_cue, SpeechInputCue::None);
    assert!(apply_controls(&mut state, &keys, None));
    assert!(!state.input_open);
    assert!(state.input.is_empty());
}

/// Exercise the production action collector without rendering or a runtime.
#[cfg(test)]
mod cancel_batches {
    use super::*;

    fn input_app() -> App {
        let mut app = App::new();
        let mut state = state();
        state.prepare_typed_speech_fixture("Ada, come here é猫");
        app.insert_resource(state)
            .init_resource::<InputState>()
            .init_resource::<ButtonInput<MouseButton>>()
            .add_message::<ActionRequest>();
        for control in CONTROLS {
            app.world_mut().spawn((control, Interaction::None));
        }
        app
    }

    fn request(app: &mut App, action: Control) {
        let target = control(app.world_mut(), action);
        app.world_mut()
            .write_message(ActionRequest(accesskit::ActionRequest {
                action: AccessibleAction::Click,
                target: accesskit::NodeId(target.to_bits()),
                data: None,
            }));
    }

    fn cancel_and_check_fresh_reopen(app: &mut App) {
        collect_available_input(app.world_mut(), true, false);
        let pending = app.world_mut().resource_mut::<InputState>().pending.take();
        assert_eq!(pending, Some(Control::Cancel));
        let mut state = app
            .world_mut()
            .resource_mut::<ProductionConversationLineageUiState>();
        let mut keyboard = ButtonInput::default();
        for key in [
            KeyCode::Enter,
            KeyCode::NumpadEnter,
            KeyCode::Tab,
            KeyCode::F1,
        ] {
            keyboard.press(key);
        }
        let address_selected = state.address_selected;
        assert!(apply_controls(&mut state, &keyboard, pending));
        assert_eq!(state.address_selected, address_selected);
        assert!(!state.input_open);
        assert!(state.input.is_empty());
        assert_eq!(state.input_cue, SpeechInputCue::None);
        state.open_player_speech_input();
        state.input = "new draft".into();
        collect_available_input(app.world_mut(), true, false);
        assert!(
            app.world().resource::<InputState>().pending.is_none(),
            "the drained Send must not replay into the next draft"
        );
        assert_eq!(
            app.world()
                .resource::<ProductionConversationLineageUiState>()
                .input,
            "new draft"
        );
        request(app, Control::Send);
        collect_available_input(app.world_mut(), true, false);
        assert_eq!(
            app.world().resource::<InputState>().pending,
            Some(Control::Send),
            "a genuinely new Send remains usable"
        );
    }

    #[test]
    fn accessible_cancel_wins_every_mixed_control_batch_in_either_order() {
        for other in [Control::Send, Control::Address, Control::Help] {
            for cancel_first in [false, true] {
                let mut app = input_app();
                let batch = if cancel_first {
                    [Control::Cancel, other]
                } else {
                    [other, Control::Cancel]
                };
                for action in batch {
                    request(&mut app, action);
                }
                cancel_and_check_fresh_reopen(&mut app);
            }
        }
    }

    #[test]
    fn pointer_and_accessible_cancel_win_mixed_input_without_replay() {
        for pointer in [Control::Cancel, Control::Send] {
            let mut app = input_app();
            let target = control(app.world_mut(), pointer);
            *app.world_mut().get_mut::<Interaction>(target).unwrap() = Interaction::Pressed;
            app.world_mut()
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(MouseButton::Left);
            request(
                &mut app,
                if pointer == Control::Cancel {
                    Control::Send
                } else {
                    Control::Cancel
                },
            );
            cancel_and_check_fresh_reopen(&mut app);
        }
    }

    #[test]
    fn blocked_cancel_send_batches_are_drained_before_a_new_draft() {
        for (open, blocked, focused) in [
            (false, false, true),
            (true, true, true),
            (true, false, false),
        ] {
            let mut app = input_app();
            let window = app
                .world_mut()
                .spawn((
                    Window {
                        focused,
                        ..default()
                    },
                    bevy::window::PrimaryWindow,
                ))
                .id();
            request(&mut app, Control::Cancel);
            request(&mut app, Control::Send);
            collect_available_input(app.world_mut(), open, blocked);
            assert!(app.world().resource::<InputState>().pending.is_none());
            app.world_mut().get_mut::<Window>(window).unwrap().focused = true;
            collect_available_input(app.world_mut(), true, false);
            assert!(app.world().resource::<InputState>().pending.is_none());
            request(&mut app, Control::Send);
            collect_available_input(app.world_mut(), true, false);
            assert_eq!(
                app.world().resource::<InputState>().pending,
                Some(Control::Send)
            );
        }
    }
}

/// The production collector's first speech Send is a terminal draft boundary.
#[cfg(test)]
mod submission_batches {
    use super::*;

    fn input_app(text: &str) -> App {
        let mut app = App::new();
        let mut state = state();
        state.prepare_typed_speech_fixture(text);
        app.insert_resource(state)
            .init_resource::<InputState>()
            .init_resource::<ButtonInput<MouseButton>>()
            .add_message::<ActionRequest>();
        for control in CONTROLS {
            app.world_mut().spawn((control, Interaction::None));
        }
        app.world_mut().spawn(ProductionSpeechEntryPanel);
        app
    }

    fn request(app: &mut App, action: AccessibleAction, target: Entity, value: Option<&str>) {
        app.world_mut()
            .write_message(ActionRequest(accesskit::ActionRequest {
                action,
                target: accesskit::NodeId(target.to_bits()),
                data: value.map(|value| ActionData::Value(value.into())),
            }));
    }

    fn click(app: &mut App, action: Control) {
        let target = control(app.world_mut(), action);
        request(app, AccessibleAction::Click, target, None);
    }

    fn set_value(app: &mut App, value: &str) {
        let entry = app
            .world_mut()
            .query_filtered::<Entity, With<ProductionSpeechEntryPanel>>()
            .single(app.world())
            .unwrap();
        request(app, AccessibleAction::SetValue, entry, Some(value));
    }

    fn key(key_code: KeyCode, text: Option<&str>, repeat: bool) -> KeyboardInput {
        KeyboardInput {
            key_code,
            logical_key: bevy::input::keyboard::Key::Character(text.unwrap_or_default().into()),
            state: ButtonState::Pressed,
            text: text.map(Into::into),
            repeat,
            window: Entity::PLACEHOLDER,
        }
    }

    fn edit_and_check_drained(
        app: &mut App,
        keys: &ButtonInput<KeyCode>,
        events: Vec<KeyboardInput>,
    ) -> bool {
        let mut messages = Messages::default();
        let mut reader = MessageCursor::default();
        messages.write_batch(events);
        let pending = app.world_mut().resource_mut::<InputState>().pending.take();
        let mut state = app
            .world_mut()
            .resource_mut::<ProductionConversationLineageUiState>();
        let submit = edit_player_speech_input(&mut state, keys, reader.read(&messages), pending);
        assert!(
            reader.is_empty(&messages),
            "all raw keys must be consumed, including ignored edits"
        );
        assert!(
            !edit_player_speech_input(
                &mut state,
                &ButtonInput::default(),
                reader.read(&messages),
                None
            ),
            "no repeated submission without new input"
        );
        submit
    }

    #[test]
    fn accessible_send_freezes_mixed_keyboard_edits_and_addressing_even_when_blank() {
        for text in ["Ada, come here é猫", "", " "] {
            let mut app = input_app(text);
            click(&mut app, Control::Send);
            set_value(&mut app, "after Send");
            let entry = app
                .world_mut()
                .query_filtered::<Entity, With<ProductionSpeechEntryPanel>>()
                .single(app.world())
                .unwrap();
            request(&mut app, AccessibleAction::Focus, entry, None);
            click(&mut app, Control::Address);
            click(&mut app, Control::Help);
            collect_available_input(app.world_mut(), true, false);
            let mut keys = ButtonInput::default();
            for code in [
                KeyCode::Enter,
                KeyCode::NumpadEnter,
                KeyCode::Tab,
                KeyCode::F1,
            ] {
                keys.press(code);
            }
            let submit = edit_and_check_drained(
                &mut app,
                &keys,
                vec![
                    key(KeyCode::KeyC, Some("before raw Enter"), false),
                    key(KeyCode::Backspace, None, true),
                    key(KeyCode::Enter, Some("\r"), false),
                    key(KeyCode::NumpadEnter, Some("\r"), false),
                    key(KeyCode::KeyC, Some("after raw Enter"), false),
                ],
            );
            assert_eq!(submit, !text.trim().is_empty());
            let state = app
                .world()
                .resource::<ProductionConversationLineageUiState>();
            assert_eq!(state.input, text);
            assert!(
                state.address_selected,
                "Tab must not change the captured Send destination"
            );
            assert!(!state.input_help_open);
        }
    }

    #[test]
    fn cancel_or_escape_wins_send_and_edits_without_replay_into_a_reopened_draft() {
        for cancel_first in [false, true] {
            for escape in [false, true] {
                let mut app = input_app("discard me");
                if cancel_first && !escape {
                    click(&mut app, Control::Cancel);
                }
                click(&mut app, Control::Send);
                set_value(&mut app, "never submit me");
                if !cancel_first && !escape {
                    click(&mut app, Control::Cancel);
                }
                collect_available_input(app.world_mut(), true, false);
                let mut keys = ButtonInput::default();
                keys.press(KeyCode::Enter);
                if escape {
                    keys.press(KeyCode::Escape);
                }
                assert!(!edit_and_check_drained(
                    &mut app,
                    &keys,
                    vec![
                        key(KeyCode::Enter, Some("\r"), false),
                        key(KeyCode::KeyC, Some("no replay"), false),
                    ]
                ));
                let mut state = app
                    .world_mut()
                    .resource_mut::<ProductionConversationLineageUiState>();
                assert!(!state.input_open);
                assert!(state.input.is_empty());
                state.prepare_typed_speech_fixture("fresh draft");
                collect_available_input(app.world_mut(), true, false);
                assert!(!edit_and_check_drained(
                    &mut app,
                    &ButtonInput::default(),
                    vec![]
                ));
                assert_eq!(
                    app.world()
                        .resource::<ProductionConversationLineageUiState>()
                        .input,
                    "fresh draft"
                );
            }
        }
    }

    #[test]
    fn failed_or_pending_dispatch_keeps_frozen_text_and_requires_a_fresh_request() {
        for cue in [SpeechInputCue::Failed, SpeechInputCue::Pending] {
            let mut app = input_app("at Send");
            click(&mut app, Control::Send);
            set_value(&mut app, "not submitted");
            // Simulate a delayed reader still within Bevy's retained message batch.
            app.world_mut()
                .resource_mut::<Messages<ActionRequest>>()
                .update();
            collect_available_input(app.world_mut(), true, false);
            assert!(edit_and_check_drained(
                &mut app,
                &ButtonInput::default(),
                vec![key(KeyCode::KeyC, Some("not appended"), false),]
            ));
            app.world_mut()
                .resource_mut::<ProductionConversationLineageUiState>()
                .input_cue = cue;
            collect_available_input(app.world_mut(), true, false);
            assert!(!edit_and_check_drained(
                &mut app,
                &ButtonInput::default(),
                vec![]
            ));
            assert_eq!(
                app.world()
                    .resource::<ProductionConversationLineageUiState>()
                    .input,
                "at Send"
            );
            set_value(&mut app, "a genuinely new edit");
            collect_available_input(app.world_mut(), true, false);
            assert!(!edit_and_check_drained(
                &mut app,
                &ButtonInput::default(),
                vec![]
            ));
            click(&mut app, Control::Send);
            collect_available_input(app.world_mut(), true, false);
            assert!(edit_and_check_drained(
                &mut app,
                &ButtonInput::default(),
                vec![]
            ));
            assert_eq!(
                app.world()
                    .resource::<ProductionConversationLineageUiState>()
                    .input,
                "a genuinely new edit"
            );
        }
    }

    #[test]
    fn blocked_closed_and_unfocused_accessible_edits_and_sends_are_drained() {
        for (open, blocked, focused) in [
            (false, false, true),
            (true, true, true),
            (true, false, false),
        ] {
            let mut app = input_app("unchanged");
            let window = app
                .world_mut()
                .spawn((
                    Window {
                        focused,
                        ..default()
                    },
                    bevy::window::PrimaryWindow,
                ))
                .id();
            set_value(&mut app, "stale value");
            click(&mut app, Control::Send);
            set_value(&mut app, "stale later value");
            collect_available_input(app.world_mut(), open, blocked);
            assert!(app.world().resource::<InputState>().pending.is_none());
            app.world_mut().get_mut::<Window>(window).unwrap().focused = true;
            app.world_mut()
                .resource_mut::<ProductionConversationLineageUiState>()
                .prepare_typed_speech_fixture("fresh draft");
            collect_available_input(app.world_mut(), true, false);
            assert!(!edit_and_check_drained(
                &mut app,
                &ButtonInput::default(),
                vec![]
            ));
            assert_eq!(
                app.world()
                    .resource::<ProductionConversationLineageUiState>()
                    .input,
                "fresh draft"
            );
        }
    }

    #[test]
    fn accessible_send_freezes_its_draft_and_cannot_be_replaced_by_later_controls() {
        for text in ["Ada, come here é猫", "", " "] {
            for later in [Control::Send, Control::Address, Control::Help] {
                let mut app = input_app(text);
                click(&mut app, Control::Send);
                set_value(&mut app, "replacement after Send");
                click(&mut app, later);
                collect_available_input(app.world_mut(), true, false);
                assert_eq!(
                    app.world().resource::<InputState>().pending,
                    Some(Control::Send)
                );
                assert_eq!(
                    app.world()
                        .resource::<ProductionConversationLineageUiState>()
                        .input,
                    text
                );
                collect_available_input(app.world_mut(), true, false);
                assert!(app.world().resource::<InputState>().pending.is_none());
                assert_eq!(
                    app.world()
                        .resource::<ProductionConversationLineageUiState>()
                        .input,
                    text
                );
            }
        }
    }

    #[test]
    fn accessible_edits_before_send_are_filtered_bounded_and_included() {
        let mut app = input_app("old");
        set_value(&mut app, "é猫\r\n\t");
        click(&mut app, Control::Send);
        set_value(&mut app, "later");
        collect_available_input(app.world_mut(), true, false);
        assert_eq!(
            app.world().resource::<InputState>().pending,
            Some(Control::Send)
        );
        assert_eq!(
            app.world()
                .resource::<ProductionConversationLineageUiState>()
                .input,
            "é猫"
        );

        collect_available_input(app.world_mut(), true, false);
        let bounded = "猫".repeat(MAX_TYPED_CHARS + 1);
        set_value(&mut app, &bounded);
        click(&mut app, Control::Send);
        collect_available_input(app.world_mut(), true, false);
        assert_eq!(
            app.world()
                .resource::<ProductionConversationLineageUiState>()
                .input,
            "猫".repeat(MAX_TYPED_CHARS)
        );
    }

    #[test]
    fn pointer_send_freezes_before_the_separate_accessibility_batch() {
        let mut app = input_app("pointer boundary");
        let send = control(app.world_mut(), Control::Send);
        *app.world_mut().get_mut::<Interaction>(send).unwrap() = Interaction::Pressed;
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        set_value(&mut app, "later replacement");
        click(&mut app, Control::Help);
        collect_available_input(app.world_mut(), true, false);
        assert_eq!(
            app.world().resource::<InputState>().pending,
            Some(Control::Send)
        );
        assert_eq!(
            app.world()
                .resource::<ProductionConversationLineageUiState>()
                .input,
            "pointer boundary"
        );
        collect_available_input(app.world_mut(), true, false);
        assert!(
            app.world().resource::<InputState>().pending.is_none(),
            "held pointer is not another Send"
        );
    }
}
