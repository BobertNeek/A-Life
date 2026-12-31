//! Only the explicit Find Kiln button claims the pointer on a confirmation.
use super::*;
use bevy::ui::FocusPolicy;
use bevy_ferracotta::ferracotta_core::CreatureBlueprint;
use status_hud::workshop;
use std::sync::Weak;

fn accepted_form(live: &HeadlessWorld, ball: WorldEntityId) -> Option<&Arc<CreatureBlueprint>> {
    let state = live.island_dressing_state()?;
    let egg = state.eggs.get(&ball.raw())?;
    let body = live.entity(ball)?;
    if live.player_held_object().is_some()
        || live.led_creature().is_some()
        || state.editing_ball.is_some()
        || egg.hatch_at == Tick::ZERO
        || body.consumed
        || body.carried_by.is_some()
    {
        return None;
    }
    egg.form.as_ref()
}

// A new island or edit can reuse the number and even the same artwork.
struct KilnLink {
    form: Weak<CreatureBlueprint>,
    button: Entity,
    text: Entity,
}

impl KilnLink {
    fn matches(&self, live: &HeadlessWorld, ball: WorldEntityId) -> bool {
        accepted_form(live, ball).is_some_and(|form| self.form.ptr_eq(&Arc::downgrade(form)))
    }
}

#[derive(Component)]
pub(crate) struct Notice {
    seconds: f32,
    kind: Kind,
    link: Option<KilnLink>,
}

enum Kind {
    Workshop,
    Carry(WorldEntityId, &'static str),
    History,
    Placement { tool: Tool, blocked: Option<BlockedPlacement> },
    StudioBall { ball: WorldEntityId, action: String, hints: bool },
}

pub(crate) fn show(commands: &mut Commands, label: impl Into<String>) {
    enqueue(commands, label.into(), Kind::Workshop);
}

pub(super) fn carry(commands: &mut Commands, hand: Option<&god_hand::HandInteraction>) {
    let Some(hand) = hand else { return };
    let (Some(id), Some(hint)) = (hand.held, hand.carry_hint()) else { return };
    enqueue(commands, format!("Shaper needs a free hand. {hint}"), Kind::Carry(id, hint));
}

pub(super) fn history(commands: &mut Commands, label: &str) {
    enqueue(commands, label.into(), Kind::History);
}

pub(super) fn placement(commands: &mut Commands, tool: Tool, label: String) {
    enqueue(commands, label, Kind::Placement { tool, blocked: None });
}

pub(super) fn blocked(commands: &mut Commands, tool: Tool, rejection: BlockedPlacement) {
    let label = format!("Can't place here. {}.", rejection.reason);
    enqueue(commands, label, Kind::Placement { tool, blocked: Some(rejection) });
}

impl Notice {
    /// While explaining a failed click, let the player see what is inside the
    /// footprint. A different position or rotation gets its full preview again.
    pub(super) fn reveals_site(&self, tool: Tool, piece: &Piece) -> bool {
        let Kind::Placement { tool: clicked, blocked: Some(site) } = &self.kind else { return false };
        *clicked == tool && piece.yaw == site.yaw && site.center.distance_squared(Vec2::new(piece.x, piece.z)) <= 0.01
    }
}

pub(in crate::production_voxel_renderer) fn studio_ball(
    commands: &mut Commands,
    ball: WorldEntityId,
    label: &str,
    settings: Option<&settings_runtime::PlayerSettingsState>,
) {
    enqueue(commands, label.into(), Kind::StudioBall { ball, action: label.into(), hints: hints_enabled(settings) });
}

fn hints_enabled(settings: Option<&settings_runtime::PlayerSettingsState>) -> bool {
    settings.is_none_or(|s| s.live_preview().gameplay.contextual_hints)
}

fn shortcut(world: &mut World, kind: &Kind, label: &mut String) -> Option<Weak<CreatureBlueprint>> {
    let Kind::StudioBall { ball, hints: true, .. } = kind else { return None };
    if !hints_enabled(world.get_resource()) {
        return None;
    }
    world.get_resource::<LiveBrainPresentationFrameResource>()?.current.object(*ball)?;
    let live = world.get_non_send::<ProductionGpuBrainRuntimeResource>()?.runtime.world();
    let form = Arc::downgrade(accepted_form(live, *ball)?);
    if let Err(reason) = workshop::kiln_available(world) {
        label.push('\n');
        label.push_str(reason);
        return None;
    }
    label.push_str("\nRight-click the ball, then click the Kiln.");
    Some(form)
}

fn enqueue(commands: &mut Commands, mut label: String, kind: Kind) {
    commands.queue(move |world: &mut World| {
        let existing = world.query::<(Entity, &Notice)>().iter(world).next();
        if let Some((e, old)) = existing {
            if matches!(kind, Kind::Carry(..)) && matches!(old.kind, Kind::Workshop) {
                return;
            }
            world.despawn(e);
        }
        let form = shortcut(world, &kind, &mut label);
        spawn_notice(world, kind, label, form);
    });
}

fn spawn_notice(world: &mut World, kind: Kind, label: String, form: Option<Weak<CreatureBlueprint>>) {
    let font = world.get_resource::<bevy_ferracotta::editor::StudioFonts>().cloned().unwrap_or_default().bold;
    let seconds = if matches!(kind, Kind::StudioBall { .. }) { 8.0 } else { 3.4 };
    let rail = world
        .spawn((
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
    let panel = world
        .spawn((
            Node {
                padding: UiRect::axes(px(16.), px(8.)),
                max_width: percent(90),
                flex_wrap: FlexWrap::Wrap,
                align_items: AlignItems::Center,
                justify_content: JustifyContent::Center,
                column_gap: px(14.),
                row_gap: px(6.),
                border: UiRect::all(px(1.)),
                border_radius: BorderRadius::all(px(10.)),
                ..default()
            },
            BackgroundColor(Color::srgba_u8(33, 22, 24, 243)),
            BorderColor::all(Color::srgb_u8(188, 112, 65)),
            ChildOf(rail),
            Pickable::IGNORE,
            FocusPolicy::Pass,
        ))
        .id();
    let text = world
        .spawn((
            Text::new(label),
            TextFont::from(font.clone()).with_font_size(16.),
            TextColor(Color::srgb_u8(255, 232, 192)),
            Node { max_width: percent(100), ..default() },
            ChildOf(panel),
            Pickable::IGNORE,
            FocusPolicy::Pass,
        ))
        .id();
    let link = form.map(|form| KilnLink { form, button: kiln_button(world, rail, panel, font), text });
    world.entity_mut(rail).insert(Notice { seconds, kind, link });
}

fn kiln_button(world: &mut World, rail: Entity, panel: Entity, font: Handle<Font>) -> Entity {
    let button = world
        .spawn((
            status_hud::Control::FindKiln(rail),
            ui_kit::UiPointer::None,
            FocusPolicy::Block,
            hud_skin::label(accesskit::Role::Button, "Find Kiln"),
            hud_skin::button(104., 36.),
            BackgroundColor(hud_skin::WELL),
            BorderColor::all(hud_skin::SEAM),
            ChildOf(panel),
        ))
        .id();
    world.spawn((
        Text::new("Find Kiln"),
        TextFont::from(font).with_font_size(16.),
        TextColor(hud_skin::AMBER),
        hud_skin::decoration(),
        ChildOf(button),
    ));
    button
}

#[derive(bevy::ecs::system::SystemParam)]
pub(in crate::production_voxel_renderer) struct StudioContext<'w> {
    tray: Res<'w, Tray>,
    ux: Option<Res<'w, Fvr05ProductionUxStateResource>>,
    menu: Option<Res<'w, menu::MenuState>>,
    speech: Option<Res<'w, ProductionConversationLineageUiState>>,
    dock: Option<Res<'w, care_dock::State>>,
    hand: Option<Res<'w, god_hand::HandInteraction>>,
    frame: Option<Res<'w, LiveBrainPresentationFrameResource>>,
    settings: Option<Res<'w, settings_runtime::PlayerSettingsState>>,
    runtime: Option<NonSend<'w, ProductionGpuBrainRuntimeResource>>,
}

impl StudioContext<'_> {
    fn current(&self, ball: WorldEntityId, action: &str, hints: bool, link: Option<&KilnLink>) -> bool {
        !self.tray.active()
            && (!hints || hints_enabled(self.settings.as_deref()))
            && self.ux.as_ref().is_some_and(|u| {
                u.last_action == action && !u.show_help && !u.debug_mode && u.pending_food_move.is_none()
            })
            && !self.menu.as_deref().is_some_and(menu::captures_input_state)
            && !self.speech.as_ref().is_some_and(|s| s.blocks_world_shortcuts())
            && !self.dock.as_ref().is_some_and(|d| d.picker_open() || d.garden_armed || d.hand_focus.is_some())
            && !self.hand.as_ref().is_some_and(|h| h.held.is_some() || h.leading.is_some())
            && self
                .frame
                .as_ref()
                .is_none_or(|f| f.current.object(ball).is_some_and(|o| !o.consumed && o.carried_by.is_none()))
            && link.zip(self.runtime.as_ref()).is_none_or(|(l, r)| l.matches(r.runtime.world(), ball))
    }
}

fn clicked_ball(
    In(rail): In<Entity>,
    notices: Query<&Notice>,
    ctx: StudioContext,
    keys: Option<Res<ButtonInput<KeyCode>>>,
    pad: Option<Res<settings_runtime::GamepadWorldInput>>,
) -> Option<WorldEntityId> {
    let notice = notices.get(rail).ok()?;
    let Kind::StudioBall { ball, action, hints: true } = &notice.kind else { return None };
    // A missing runtime may return next frame. The press must never follow it.
    (notice.seconds > 0.
        && notice.link.is_some()
        && ctx.frame.is_some()
        && !keys.is_some_and(|k| k.get_just_pressed().next().is_some())
        && !pad.is_some_and(|p| !p.just_pressed.is_empty())
        && ctx.current(*ball, action, true, notice.link.as_ref()))
    .then_some(*ball)
}

pub(in crate::production_voxel_renderer) fn find_kiln(world: &mut World, rail: Entity) {
    let Ok(Some(ball)) = world.run_system_cached_with(clicked_ball, rail) else { return };
    // A busy tick does not establish that the live ball is still available.
    // Keep the button and require a new, independently checked press.
    if world.get_non_send::<ProductionGpuBrainRuntimeResource>().is_none() {
        let Some(mut notice) = world.get_mut::<Notice>(rail) else { return };
        notice.seconds = notice.seconds.max(3.4);
        let Some(line) = notice.link.as_ref().map(|l| l.text) else { return };
        if let Some(mut text) = world.get_mut::<Text>(line) {
            text.0 = format!("Clay ball #{}\nIsland busy. Try Find Kiln again.", ball.raw());
        }
        return;
    }
    let message = match workshop::frame_station(world, workshop::Station::Kiln) {
        Ok(()) => format!("Bring ball #{} here. Click the Kiln while holding it.", ball.raw()),
        Err(reason) => reason.to_owned(),
    };
    let Some(mut notice) = world.get_mut::<Notice>(rail) else { return };
    let Some(link) = notice.link.take() else { return };
    notice.seconds = 3.4;
    world.despawn(link.button);
    if let Some(mut text) = world.get_mut::<Text>(link.text) {
        text.0 = message;
    }
}

pub(in crate::production_voxel_renderer) fn fade(
    mut commands: Commands,
    time: Res<Time<Real>>,
    ctx: StudioContext,
    mut notices: Query<(Entity, &mut Notice)>,
    workshop: Res<hearthling::ferracotta::kiln::Kiln>,
    studio: Option<Res<bevy_ferracotta::StudioSession>>,
    save: Option<Res<save_feedback::SaveFeedbackState>>,
) {
    let tray = &ctx.tray;
    for (e, mut n) in &mut notices {
        n.seconds -= time.delta_secs();
        // A station notice hides the care banner. Give it back as soon as
        // the player follows the guide, picks something up or switches tools.
        let superseded = match &n.kind {
            Kind::Carry(id, hint) => {
                tray.active()
                    || ctx.hand.as_ref().is_none_or(|h| h.held != Some(*id) || h.carry_hint() != Some(*hint))
                    || ctx
                        .ux
                        .as_ref()
                        .is_some_and(|u| u.show_help || save_feedback::is_save_failure_action(&u.last_action))
                    || save.as_ref().is_some_and(|s| s.kind == save_feedback::SaveBannerKind::Failed)
                    || ctx.menu.as_deref().is_some_and(|m| {
                        menu::captures_input_state(m) || menu::is_captured(m) || menu::quit_captures_input(m)
                    })
                    || ctx.speech.as_ref().is_some_and(|s| s.blocks_world_shortcuts())
                    || ctx.dock.as_ref().is_some_and(|d| d.picker_open())
                    || studio.as_deref().is_some_and(bevy_ferracotta::StudioSession::is_open)
            }
            Kind::Workshop => {
                tray.active()
                    || ctx.ux.as_ref().is_some_and(|u| u.show_help)
                    || ctx.menu.as_deref().is_some_and(menu::captures_input_state)
            }
            Kind::History => !tray.active() || tray.down || tray.stroke,
            Kind::Placement { tool, blocked } => {
                !tray.active()
                    || blocked.as_ref().is_some_and(|site| match &tray.preview {
                        Some((_, valid)) => *valid || (!tray.status.is_empty() && tray.status != site.reason),
                        None => false,
                    })
                    || tray.tab != Tab::Build
                    || tray.tool != *tool
                    || ctx.menu.as_deref().is_some_and(menu::captures_input_state)
                    || ctx.ux.as_ref().is_some_and(|u| u.show_help)
            }
            Kind::StudioBall { ball, action, hints } => !ctx.current(*ball, action, *hints, n.link.as_ref()),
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
    fn workshop_notice_yields_when_the_player_follows_its_guide_or_reopens_shaper() {
        let mut w = World::new();
        w.init_resource::<Time<Real>>();
        w.init_resource::<Tray>();
        w.init_resource::<hearthling::ferracotta::kiln::Kiln>();
        w.insert_resource(care_dock::tests::ux());
        let visible = |w: &mut World| {
            w.run_system_once(fade).unwrap();
            w.query::<&Notice>().iter(w).next().is_some()
        };
        show(&mut w.commands(), "Draft kept for this session. Use ? > Island > Find draft.");
        w.flush();
        assert!(visible(&mut w));
        w.resource_mut::<Fvr05ProductionUxStateResource>().show_help = true;
        assert!(!visible(&mut w));
        w.resource_mut::<Fvr05ProductionUxStateResource>().show_help = false;
        assert!(!visible(&mut w));
        show(&mut w.commands(), "Studio 3% built. Resume or open Shaper to keep building.");
        w.flush();
        assert!(visible(&mut w));
        w.resource_mut::<Tray>().open = true;
        assert!(!visible(&mut w));
    }

    fn studio_test_ball() -> (HeadlessWorld, u64, Arc<CreatureBlueprint>, WorldEntityId) {
        let config = alife_world::CanonicalNewGameConfig::phase3(20261222, 2).unwrap();
        let foundation = alife_core::FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
        let mut live = alife_world::create_canonical_new_game(&config, &foundation).unwrap().world;
        live.enable_island_v2_for_new_game().unwrap();
        let village = live.village_snapshot();
        let (&studio, _) = village.pieces.iter().find(|(_, p)| p.kind == "studio").unwrap();
        let mut design = CreatureBlueprint::preset_biped();
        design.auto_generate_variants();
        let form = Arc::new(design);
        let ball = live.create_studio_ball(studio, form.clone()).unwrap();
        (live, studio, form, ball)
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
        assert_eq!(w.query::<&Text>().single(&w).unwrap().0, "Clay ball #31 created.");
        assert!(w.query::<&status_hud::Control>().iter(&w).next().is_none(), "no live runtime");
        w.resource_mut::<Time<Real>>().advance_by(Duration::ZERO);
        w.resource_mut::<Fvr05ProductionUxStateResource>().show_help = true;
        assert!(!visible(&mut w));
        w.resource_mut::<Fvr05ProductionUxStateResource>().show_help = false;
        assert!(!visible(&mut w));
        begin(&mut w);
        w.resource_mut::<Fvr05ProductionUxStateResource>().last_action = "Food placed".into();
        assert!(!visible(&mut w));
        begin(&mut w);
        w.init_resource::<menu::MenuState>();
        w.resource_mut::<menu::MenuState>().open_for_settings_test();
        assert!(!visible(&mut w));
        w.remove_resource::<menu::MenuState>();
        begin(&mut w);
        let mut settings = settings_runtime::tests::test_state(std::path::Path::new("."));
        settings.draft.gameplay.contextual_hints = false;
        w.insert_resource(settings);
        assert!(!visible(&mut w));
        w.remove_resource::<settings_runtime::PlayerSettingsState>();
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
