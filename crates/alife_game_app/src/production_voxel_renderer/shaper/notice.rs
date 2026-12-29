//! Short confirmations stay clear of the pointer and of each station's UI.
use super::*;
use bevy::ui::FocusPolicy;

#[derive(Component)]
pub(crate) struct Notice {
    seconds: f32,
    kind: Kind,
}

enum Kind {
    Workshop,
    History,
    Placement { tool: Tool, blocked: bool },
    StudioBall { ball: WorldEntityId, action: String },
}

pub(crate) fn show(commands: &mut Commands, label: impl Into<String>) {
    enqueue(commands, label.into(), Kind::Workshop);
}

pub(super) fn history(commands: &mut Commands, label: &str) {
    enqueue(commands, label.into(), Kind::History);
}

pub(super) fn placement(commands: &mut Commands, tool: Tool, label: String) {
    enqueue(commands, label, Kind::Placement { tool, blocked: false });
}

pub(super) fn blocked(commands: &mut Commands, tool: Tool, reason: &str) {
    enqueue(commands, format!("Can't place here. {reason}."), Kind::Placement { tool, blocked: true });
}

pub(in crate::production_voxel_renderer) fn studio_ball(
    commands: &mut Commands,
    ball: WorldEntityId,
    label: &str,
    settings: Option<&settings_runtime::PlayerSettingsState>,
) {
    enqueue(commands, studio_cue(label, settings), Kind::StudioBall { ball, action: label.into() });
}

fn studio_cue(label: &str, settings: Option<&settings_runtime::PlayerSettingsState>) -> String {
    use crate::player_settings::GameAction::ToggleHelp;
    let live = settings.map(|s| s.live_preview());
    if live.is_some_and(|s| !s.gameplay.contextual_hints) {
        return label.into();
    }
    let route = if live.is_none_or(|s| s.interface.show_status_bar && s.interface.show_corner_buttons) {
        "  Click ? > Island > Find Kiln.".to_owned()
    } else if let Some(key) = settings.map(|s| s.first_key_label(ToggleHelp)).filter(|&k| k != "Unbound") {
        format!("  Press {key}, then choose Island > Find Kiln.")
    } else {
        String::new()
    };
    format!("{label}{route}\nClick the Kiln, then choose Load ball.")
}

fn enqueue(commands: &mut Commands, label: String, kind: Kind) {
    commands.queue(move |world: &mut World| {
        let old = world.query_filtered::<Entity, With<Notice>>().iter(world).next();
        if let Some(e) = old {
            world.despawn(e);
        }
        let font = world.get_resource::<bevy_ferracotta::editor::StudioFonts>().cloned().unwrap_or_default().bold;
        let seconds = if matches!(kind, Kind::StudioBall { .. }) { 8.0 } else { 3.4 };
        let rail = world
            .spawn((
                Notice { seconds, kind },
                Pickable::IGNORE,
                FocusPolicy::Pass,
                Node {
                    position_type: PositionType::Absolute,
                    top: px(62.),
                    width: percent(100),
                    justify_content: JustifyContent::Center,
                    ..default()
                },
                GlobalZIndex(470),
            ))
            .id();
        world.spawn((
            Text::new(label),
            TextFont::from(font).with_font_size(16.),
            TextColor(Color::srgb_u8(255, 232, 192)),
            Node {
                padding: UiRect::axes(px(16.), px(8.)),
                max_width: percent(90),
                border: UiRect::all(px(1.)),
                border_radius: BorderRadius::all(px(10.)),
                ..default()
            },
            BackgroundColor(Color::srgba_u8(33, 22, 24, 243)),
            BorderColor::all(Color::srgb_u8(188, 112, 65)),
            ChildOf(rail),
            Pickable::IGNORE,
            FocusPolicy::Pass,
        ));
    });
}

#[allow(clippy::too_many_arguments)]
pub(in crate::production_voxel_renderer) fn fade(
    mut commands: Commands,
    time: Res<Time<Real>>,
    tray: Res<Tray>,
    mut notices: Query<(Entity, &mut Notice)>,
    workshop: Res<hearthling::ferracotta::kiln::Kiln>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
    menu: Option<Res<menu::MenuState>>,
    speech: Option<Res<ProductionConversationLineageUiState>>,
    dock: Option<Res<care_dock::State>>,
    hand: Option<Res<god_hand::HandInteraction>>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
) {
    for (e, mut n) in &mut notices {
        n.seconds -= time.delta_secs();
        // A station notice hides the care banner. Give it back as soon as
        // the player follows the guide, picks something up or switches tools.
        let superseded = match &n.kind {
            Kind::Workshop => false,
            Kind::History => !tray.active() || tray.down || tray.stroke,
            Kind::Placement { tool, blocked } => {
                !tray.active()
                    || (*blocked && matches!(tray.preview, Some((_, true))))
                    || tray.tab != Tab::Build
                    || tray.tool != *tool
                    || menu.as_deref().is_some_and(menu::captures_input_state)
                    || ux.as_ref().is_some_and(|u| u.show_help)
            }
            Kind::StudioBall { ball, action } => {
                tray.active()
                    || ux.as_ref().is_some_and(|u| {
                        u.last_action != *action || u.show_help || u.debug_mode || u.pending_food_move.is_some()
                    })
                    || menu.as_deref().is_some_and(menu::captures_input_state)
                    || speech.as_ref().is_some_and(|s| s.blocks_world_shortcuts())
                    || dock.as_ref().is_some_and(|d| d.picker_open() || d.garden_armed || d.hand_focus.is_some())
                    || hand.as_ref().is_some_and(|h| h.held.is_some() || h.leading.is_some())
                    || frame
                        .as_ref()
                        .is_some_and(|f| f.current.object(*ball).is_none_or(|o| o.consumed || o.carried_by.is_some()))
            }
        };
        if n.seconds <= 0. || workshop.active() || superseded {
            commands.entity(e).try_despawn();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::ecs::system::RunSystemOnce;

    #[test]
    fn placement_stays_visible_after_a_click_then_yields_to_a_new_tool() {
        let mut w = World::new();
        w.init_resource::<Time<Real>>();
        w.insert_resource(Tray { open: true, tool: Tool::Move, down: true, stroke: true, ..default() });
        w.init_resource::<hearthling::ferracotta::kiln::Kiln>();
        placement(&mut w.commands(), Tool::Move, "Studio placed.".into());
        w.flush();
        w.run_system_once(fade).unwrap();
        assert_eq!(w.query::<&Text>().single(&w).unwrap().0, "Studio placed.");
        w.resource_mut::<Tray>().reset();
        w.run_system_once(fade).unwrap();
        assert_eq!(w.query::<&Text>().single(&w).unwrap().0, "Studio placed.");
        w.resource_mut::<Tray>().act(Action::Tab(Tab::Paths));
        w.run_system_once(fade).unwrap();
        assert!(w.query::<&Notice>().iter(&w).next().is_none());
    }

    #[test]
    fn a_bad_site_warning_yields_to_a_valid_preview_even_when_the_same_card_stays_selected() {
        let mut w = World::new();
        w.init_resource::<Time<Real>>();
        let tool = Tool::Build(3);
        let piece = Piece { kind: "studio".into(), x: 90., z: 194., yaw: 0., scale: 1., born: 0 };
        w.insert_resource(Tray { open: true, tool, preview: Some((piece.clone(), false)), ..default() });
        w.init_resource::<hearthling::ferracotta::kiln::Kiln>();
        blocked(&mut w.commands(), tool, "Under water");
        w.flush();
        w.run_system_once(fade).unwrap();
        assert_eq!(w.query::<&Text>().single(&w).unwrap().0, "Can't place here. Under water.");
        w.resource_mut::<Tray>().preview = Some((piece, true));
        w.run_system_once(fade).unwrap();
        assert!(w.query::<&Notice>().iter(&w).next().is_none());
    }

    #[test]
    fn studio_route_uses_visible_help_or_a_real_binding() {
        use crate::player_settings::{BindableKey, BindingSlotIndex::*, GameAction::ToggleHelp};
        let mut settings = settings_runtime::tests::test_state(std::path::Path::new("."));
        let label = "Clay ball #31 updated.";
        let cue = |s: &settings_runtime::PlayerSettingsState| studio_cue(label, Some(s));
        assert_eq!(studio_cue(label, None), cue(&settings));
        assert!(cue(&settings).contains("#31 updated.  Click ? > Island > Find Kiln."));
        settings.draft.interface.show_corner_buttons = false;
        settings.draft.kbm.clear_key(ToggleHelp, Primary);
        settings.draft.kbm.rebind_key(ToggleHelp, Secondary, BindableKey::KeyQ);
        assert!(cue(&settings).contains("Press Q, then choose Island > Find Kiln."));
        settings.draft.interface.show_corner_buttons = true;
        settings.draft.interface.show_status_bar = false;
        settings.draft.kbm.clear_key(ToggleHelp, Secondary);
        assert_eq!(cue(&settings), "Clay ball #31 updated.\nClick the Kiln, then choose Load ball.");
        settings.draft.interface.show_status_bar = true;
        assert!(cue(&settings).contains("? > Island > Find Kiln"));
        settings.draft.gameplay.contextual_hints = false;
        assert_eq!(cue(&settings), label);
    }

    #[test]
    fn studio_notice_yields_to_guide_care_storage_and_new_notices() {
        let mut w = World::new();
        w.init_resource::<Time<Real>>();
        w.init_resource::<Tray>();
        w.init_resource::<hearthling::ferracotta::kiln::Kiln>();
        w.insert_resource(care_dock::tests::ux());
        let begin = |w: &mut World| {
            let label = "Clay ball #31 created.";
            w.resource_mut::<Fvr05ProductionUxStateResource>().last_action = label.into();
            studio_ball(&mut w.commands(), WorldEntityId(31), label, None);
            w.flush();
        };
        let visible = |w: &mut World| {
            w.run_system_once(fade).unwrap();
            w.query::<&Notice>().iter(w).next().is_some()
        };
        begin(&mut w);
        w.resource_mut::<Time<Real>>().advance_by(Duration::from_secs(4));
        assert!(visible(&mut w));
        assert!(w.query::<&Text>().single(&w).unwrap().0.contains("Load ball"));
        w.resource_mut::<Time<Real>>().advance_by(Duration::ZERO);
        w.resource_mut::<Fvr05ProductionUxStateResource>().show_help = true;
        assert!(!visible(&mut w));
        w.resource_mut::<Fvr05ProductionUxStateResource>().show_help = false;
        assert!(!visible(&mut w));
        begin(&mut w);
        w.resource_mut::<Fvr05ProductionUxStateResource>().last_action = "Food placed".into();
        assert!(!visible(&mut w));
        begin(&mut w);
        w.init_resource::<god_hand::HandInteraction>();
        w.resource_mut::<god_hand::HandInteraction>().pin(WorldEntityId(31));
        assert!(!visible(&mut w));
        w.resource_mut::<god_hand::HandInteraction>().stored();
        begin(&mut w);
        w.resource_mut::<Tray>().open = true;
        assert!(!visible(&mut w));
        w.resource_mut::<Tray>().open = false;
        begin(&mut w);
        // A stored ball disappears from the published frame even after the hand empties.
        let empty = LiveBrainPresentationFrame::try_new(vec![], Tick::ZERO, vec![]).unwrap();
        w.insert_resource(LiveBrainPresentationFrameResource::from_current_frame(empty));
        assert!(!visible(&mut w));
        begin(&mut w);
        show(&mut w.commands(), "Ball unchanged.");
        w.flush();
        assert!(visible(&mut w));
        assert_eq!(w.query::<&Text>().single(&w).unwrap().0, "Ball unchanged.");
    }
}
