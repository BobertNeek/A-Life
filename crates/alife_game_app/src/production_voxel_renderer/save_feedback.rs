//! Explicit player-facing save status outside debug mode.
//! Audio confirmation is gated on confirmed disk completion, never on queuing.
use super::{
    hud_skin as skin,
    sanctuary_audio::AudioCue,
    ui_kit::{set_display_if_changed, set_text_if_changed},
    *,
};
use accesskit::{Live, Role};
use bevy::{
    a11y::AccessibilityNode,
    picking::Pickable,
    prelude::*,
    ui::{BorderColor, BorderRadius, FocusPolicy, UiRect},
};

const SAVED_DISPLAY_SECS: f32 = 4.0;
const TOP_MARGIN_PX: f32 = 12.0;
const COMPACT_TOP_PX: f32 = 108.0;
const COMPACT_SAFE_WIDTH_PX: f32 = 1000.0;
const EDGE_MARGIN_PX: f32 = 12.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SaveStatusTransition {
    #[cfg(feature = "gpu-runtime")]
    None,
    #[cfg(feature = "gpu-runtime")]
    Pending,
    Complete,
    Failed,
}

impl SaveStatusTransition {
    pub(super) const fn audio_cue(self) -> Option<AudioCue> {
        match self {
            #[cfg(feature = "gpu-runtime")]
            Self::None | Self::Pending => None,
            Self::Complete => Some(AudioCue::SaveChime),
            Self::Failed => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum SaveBannerKind {
    #[default]
    Idle,
    #[cfg(any(feature = "gpu-runtime", test))]
    Pending,
    Saved,
    Failed,
}

#[derive(Debug, Resource, Default)]
pub(super) struct SaveFeedbackState {
    pub(super) kind: SaveBannerKind,
    label: &'static str,
    accessible: String,
    remaining_secs: f32,
    observed_ux_error: Option<String>,
}

impl SaveFeedbackState {
    #[cfg(any(feature = "gpu-runtime", test))]
    pub(super) fn mark_pending(&mut self) {
        self.kind = SaveBannerKind::Pending;
        self.label = "Saving…";
        self.accessible = "Saving world…".into();
        self.remaining_secs = 0.0;
        self.observed_ux_error = None;
    }

    pub(super) fn mark_saved(&mut self) {
        self.kind = SaveBannerKind::Saved;
        self.label = "World saved";
        self.accessible = "World saved.".into();
        self.remaining_secs = SAVED_DISPLAY_SECS;
        self.observed_ux_error = None;
    }

    pub(super) fn mark_failed(&mut self, last_action: &str, last_error: Option<&str>) {
        let label = classify_save_failure_label(last_action, last_error);
        self.kind = SaveBannerKind::Failed;
        self.label = label;
        self.accessible = match last_error {
            Some(err) if label == FREE_DISK_SPACE => format!("Save failed. Free disk space, then retry Save. {err}"),
            Some(err) if !err.trim().is_empty() => format!("{label}. {err}"),
            _ => label.to_owned(),
        };
        self.remaining_secs = 0.0;
        self.observed_ux_error = last_error.map(str::to_owned);
    }

    pub(super) fn clear(&mut self) {
        *self = Self::default();
    }

    #[cfg(test)]
    pub(super) fn label(&self) -> &'static str {
        self.label
    }

    pub(super) fn apply_transition(
        &mut self,
        transition: SaveStatusTransition,
        last_action: &str,
        last_error: Option<&str>,
    ) -> Option<AudioCue> {
        match transition {
            #[cfg(feature = "gpu-runtime")]
            SaveStatusTransition::None => {}
            #[cfg(feature = "gpu-runtime")]
            SaveStatusTransition::Pending => self.mark_pending(),
            SaveStatusTransition::Complete => self.mark_saved(),
            SaveStatusTransition::Failed => self.mark_failed(last_action, last_error),
        }
        transition.audio_cue()
    }

    pub(super) fn advance(&mut self, dt: f32) {
        if self.kind == SaveBannerKind::Saved {
            self.remaining_secs -= dt.clamp(0.0, 0.25);
            if self.remaining_secs <= 0.0 {
                self.clear();
            }
        }
    }

    pub(super) fn is_visible_for(&self, debug_mode: bool, station_open: bool, quit_modal: bool) -> bool {
        self.kind != SaveBannerKind::Idle && !debug_mode && !station_open && !quit_modal
    }
}

pub(super) fn is_save_failure_action(last_action: &str) -> bool {
    last_action == "Save failed"
        || last_action == "UX settings save failed"
        || last_action == "Session stopped. Unable to save."
        || last_action == "Quit unavailable"
        || last_action.starts_with("GPU checkpoint save failed")
        || last_action.starts_with("Quit save failed")
}

const FREE_DISK_SPACE: &str = "Free disk space";

// Checkpoint completion carries a display string across the worker boundary.
// Compare the native message, including its OS code, in the current locale.
// A filename containing "disk full" or a numeric suffix is not evidence.
pub(super) fn out_of_space(message: &str) -> bool {
    let inner = message.strip_prefix("GPU runtime error: ").unwrap_or(message);
    let inner = inner.strip_prefix("persistence/config error: ").unwrap_or(inner);
    let detail = inner.strip_prefix("io error: ");
    // ERROR_HANDLE_DISK_FULL, ERROR_DISK_FULL, ERROR_DISK_QUOTA_EXCEEDED.
    #[cfg(windows)]
    let codes = [39, 112, 1295];
    #[cfg(not(windows))]
    let codes = [28]; // ENOSPC on Linux
    codes.into_iter().any(|code| {
        let source = std::io::Error::from_raw_os_error(code);
        #[cfg(feature = "gpu-runtime")]
        if message == crate::GpuManualCheckpointStatus::disk_full_message(&source) {
            return true;
        }
        detail.is_some_and(|text| text == source.to_string())
    })
}

pub(super) fn file_busy(message: &str) -> bool {
    message
        .strip_prefix("invalid production voxel frontend launch: ")
        .unwrap_or(message)
        .starts_with("Another session is saving this profile")
        || message.to_ascii_lowercase().contains("lock is busy")
}

pub(super) fn classify_save_failure_label(last_action: &str, last_error: Option<&str>) -> &'static str {
    if last_action == "UX settings save failed" {
        "Save failed: settings"
    } else if matches!(last_action, "Session stopped. Unable to save." | "Quit unavailable") {
        "Save unavailable: stopped"
    } else if last_error.is_some_and(file_busy) {
        "Save failed: file busy"
    } else if last_error.is_some_and(out_of_space) {
        FREE_DISK_SPACE
    } else {
        "Save failed — retry Save"
    }
}

pub(super) fn layout_position(size: Vec2, safe_area_percent: u8) -> (f32, f32, f32) {
    let safe = f32::from(safe_area_percent.clamp(85, 100));
    let inset = size * (((100.0 - safe) * 0.5) * 0.01);
    let safe_width = (size.x - 2.0 * inset.x).max(0.0);
    let top = if safe_width >= COMPACT_SAFE_WIDTH_PX { TOP_MARGIN_PX + inset.y } else { COMPACT_TOP_PX + inset.y };
    let right = EDGE_MARGIN_PX + inset.x;
    let max_width = (safe_width * 0.32).clamp(180.0, 280.0);
    (right, top, max_width)
}

#[derive(Component)]
pub(super) struct SaveFeedbackRoot;
#[derive(Component)]
struct SaveFeedbackDot;
#[derive(Component)]
struct SaveFeedbackText;

pub(super) fn spawn(world: &mut World) {
    world.init_resource::<SaveFeedbackState>();
    let mut a11y = skin::label(Role::Status, "");
    a11y.set_live(Live::Polite);
    a11y.set_hidden();
    let root = world
        .spawn((
            Name::new("Save status feedback"),
            SaveFeedbackRoot,
            Node {
                position_type: PositionType::Absolute,
                display: Display::None,
                right: Val::Px(EDGE_MARGIN_PX),
                top: Val::Px(TOP_MARGIN_PX),
                min_height: Val::Px(34.0),
                max_width: Val::Px(280.0),
                padding: UiRect::axes(Val::Px(12.0), Val::Px(6.0)),
                column_gap: Val::Px(8.0),
                align_items: AlignItems::Center,
                ..skin::border(2.0, 10.0)
            },
            BackgroundColor(skin::PANEL),
            BorderColor::all(skin::BRONZE),
            skin::shadow(),
            Visibility::Hidden,
            GlobalZIndex(105),
            FocusPolicy::Pass,
            Pickable::IGNORE,
            a11y,
        ))
        .id();
    world.spawn((
        SaveFeedbackDot,
        Node {
            width: Val::Px(8.0),
            height: Val::Px(8.0),
            flex_shrink: 0.0,
            border_radius: BorderRadius::all(Val::Percent(50.0)),
            ..default()
        },
        BackgroundColor(skin::AMBER),
        skin::decoration(),
        ChildOf(root),
    ));
    world.spawn((
        SaveFeedbackText,
        skin::text("", 14.0),
        TextLayout::no_wrap(),
        Node { flex_shrink: 1.0, overflow: Overflow::clip_x(), ..default() },
        ChildOf(root),
    ));
}

#[cfg(any(feature = "gpu-runtime", test))]
pub(super) fn reset(world: &mut World) {
    if let Some(mut state) = world.get_resource_mut::<SaveFeedbackState>() {
        state.clear();
    }
}

pub(super) fn sync(world: &mut World) {
    world.init_resource::<SaveFeedbackState>();
    let (debug_mode, ux_failure) = world.get_resource::<Fvr05ProductionUxStateResource>().map_or((false, None), |ux| {
        let failure = ux
            .last_error
            .as_ref()
            .filter(|_| is_save_failure_action(&ux.last_action))
            .map(|err| (ux.last_action.clone(), err.clone()));
        (ux.debug_mode, failure)
    });
    let dt = world.get_resource::<Time<bevy::time::Real>>().map_or(0.0, |t| t.delta_secs());
    {
        let mut state = world.resource_mut::<SaveFeedbackState>();
        if let Some((action, err)) = ux_failure {
            if state.kind != SaveBannerKind::Failed || state.observed_ux_error.as_deref() != Some(err.as_str()) {
                state.mark_failed(&action, Some(&err));
            }
        }
        state.advance(dt);
    }

    #[cfg(feature = "gpu-runtime")]
    let quit_modal = world.get_resource::<menu::MenuState>().is_some_and(menu::quit_captures_input);
    #[cfg(not(feature = "gpu-runtime"))]
    let quit_modal = false;
    let in_station = station_open(world);

    let (kind, label, accessible, visible) = {
        let state = world.resource::<SaveFeedbackState>();
        (state.kind, state.label, state.accessible.clone(), state.is_visible_for(debug_mode, in_station, quit_modal))
    };

    let (safe_pct, opacity, high_contrast, cb_mode, cb_amt) =
        if let Some(live) = world.get_resource::<settings_runtime::PlayerSettingsState>().map(|s| s.live_preview()) {
            (
                live.display.safe_area_percent.clamp(85, 100),
                f32::from(live.interface.hud_opacity_percent.clamp(25, 100)) / 100.0,
                live.accessibility.high_contrast_mode,
                live.accessibility.colorblind_mode,
                f32::from(live.accessibility.colorblind_intensity_percent.min(100)) / 100.0,
            )
        } else {
            let hc = world
                .get_resource::<Fvr05ProductionUxStateResource>()
                .is_some_and(|ux| ux.settings.preferences.high_contrast);
            (100, 1.0, hc, crate::player_settings::ColorblindMode::Off, 0.0)
        };

    let size = menu::ui_layout_size(world);
    let (right_px, top_px, max_width_px) = layout_position(size, safe_pct);
    let mut accent = match kind {
        #[cfg(any(feature = "gpu-runtime", test))]
        SaveBannerKind::Pending => skin::AMBER,
        SaveBannerKind::Saved => skin::SAGE,
        SaveBannerKind::Failed => skin::CORAL,
        SaveBannerKind::Idle => skin::BRONZE,
    };
    if cb_mode != crate::player_settings::ColorblindMode::Off && cb_amt > 0.0 {
        let s = accent.to_srgba();
        let rgb = crate::player_settings::transform_color_rgb([s.red, s.green, s.blue], cb_mode, cb_amt);
        accent = Color::srgba(rgb[0], rgb[1], rgb[2], s.alpha);
    }
    let panel_alpha = if high_contrast {
        1.0
    } else if kind == SaveBannerKind::Failed {
        (skin::PANEL.alpha() * opacity).max(0.88)
    } else {
        skin::PANEL.alpha() * opacity
    };
    let bg_color = skin::PANEL.with_alpha(panel_alpha);
    let border_color = if high_contrast { Color::WHITE } else { accent };

    for (mut node, mut vis, mut bg, mut border, mut acc) in world
        .query_filtered::<(
            &mut Node,
            &mut Visibility,
            &mut BackgroundColor,
            &mut BorderColor,
            &mut AccessibilityNode,
        ), With<SaveFeedbackRoot>>()
        .iter_mut(world)
    {
        set_display_if_changed(&mut node, if visible { Display::Flex } else { Display::None });
        let (right, top, max_width) = (Val::Px(right_px), Val::Px(top_px), Val::Px(max_width_px));
        if node.right != right || node.top != top || node.max_width != max_width {
            node.right = right;
            node.top = top;
            node.max_width = max_width;
        }
        vis.set_if_neq(if visible { Visibility::Inherited } else { Visibility::Hidden });
        bg.set_if_neq(BackgroundColor(bg_color));
        border.set_if_neq(BorderColor::all(border_color));
        if visible {
            let needs_update = acc.is_hidden() || acc.label() != Some(accessible.as_str());
            if acc.is_hidden() {
                acc.clear_hidden();
            }
            if needs_update {
                acc.set_live(if kind == SaveBannerKind::Failed { Live::Assertive } else { Live::Polite });
                acc.set_label(accessible.as_str());
            }
        } else if !acc.is_hidden() {
            acc.set_hidden();
        }
    }
    for mut dot_bg in world.query_filtered::<&mut BackgroundColor, With<SaveFeedbackDot>>().iter_mut(world) {
        dot_bg.set_if_neq(BackgroundColor(accent));
    }
    for mut text in world.query_filtered::<&mut Text, With<SaveFeedbackText>>().iter_mut(world) {
        set_text_if_changed(&mut text, if visible { label } else { "" });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::ui::{ComputedNode, UiGlobalTransform};

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn disk_full_reports_a_remedy_for_the_actual_save_error_and_clears_on_retry() {
        use std::io::Error;
        #[cfg(windows)]
        let codes = [39, 112, 1295];
        #[cfg(not(windows))]
        let codes = [28];
        for code in codes {
            let plain = crate::GameAppShellError::Io(Error::from_raw_os_error(code)).to_string();
            let nested = crate::GameAppShellError::GpuRuntime(alife_runtime::GpuRuntimeError::Persistence(
                alife_world::persistence::PersistenceError::Io(Error::from_raw_os_error(code)),
            ))
            .to_string();
            for message in [&plain, &nested] {
                let mut feedback = SaveFeedbackState::default();
                feedback.mark_failed("Save failed", Some(message));
                assert_eq!(feedback.label(), "Free disk space");
                assert!(feedback.accessible.contains(message) && feedback.accessible.contains("retry Save"));
                feedback.mark_saved();
                assert_eq!(feedback.label(), "World saved");
                assert!(!feedback.accessible.contains(message));
            }
            let label = |action, error: &str| classify_save_failure_label(action, Some(error));
            assert_eq!(label("UX settings save failed", &nested), "Save failed: settings");
            assert_eq!(label("Quit unavailable", &nested), "Save unavailable: stopped");
            assert_eq!(label("Save failed", &format!("lock is busy {plain}")), "Save failed: file busy");
            for other in [
                format!("io error: folder/{plain}"),
                format!("{plain}0"),
                format!("io error: name (os error {code})"),
                crate::GameAppShellError::Io(Error::from_raw_os_error(5)).to_string(),
            ] {
                assert_eq!(label("Save failed", &other), "Save failed — retry Save");
            }
        }
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn refused_manual_stage_keeps_the_player_informed_until_retry_completes() {
        use crate::GpuManualCheckpointStatus as Status;
        let destination = PathBuf::from("island.json");
        let checkpoint_tick = alife_core::Tick::new(14);
        let mut ux = care_dock::tests::ux();
        let mut feedback = SaveFeedbackState::default();
        let source = std::io::Error::from_raw_os_error(if cfg!(windows) { 112 } else { 28 });
        let message = format!("Disk full. The previous save is unchanged. Free space and retry saving. ({source})");
        let status = Status::Failed { destination: destination.clone(), message: message.clone() };
        let transition = ux.poll_gpu_runtime_save_status(&status);
        assert_eq!(feedback.apply_transition(transition, &ux.last_action, ux.last_error.as_deref()), None);
        assert_eq!(feedback.label(), "Free disk space");
        assert!(feedback.accessible.contains(&message));
        assert!(!out_of_space(&format!("{message}.bak")));
        assert!(!out_of_space(&message.replace(&source.to_string(), "mistake (os error 112)")));

        let queued = Status::Queued { destination: destination.clone(), checkpoint_tick };
        let transition = ux.poll_gpu_runtime_save_status(&queued);
        assert_eq!(feedback.apply_transition(transition, &ux.last_action, ux.last_error.as_deref()), None);
        assert_eq!(feedback.kind, SaveBannerKind::Pending);
        assert!(!feedback.accessible.contains("Disk full"));
        let complete = Status::Complete { destination, checkpoint_tick };
        let transition = ux.poll_gpu_runtime_save_status(&complete);
        assert_eq!(
            feedback.apply_transition(transition, &ux.last_action, ux.last_error.as_deref()),
            Some(AudioCue::SaveChime)
        );
        assert_eq!(feedback.label(), "World saved");
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn save_status_transition_emits_chime_only_on_confirmed_complete_including_same_tick_repeat() {
        let mut ux = care_dock::tests::ux();
        let mut feedback = SaveFeedbackState::default();
        let path = PathBuf::from("island.json");
        let tick = alife_core::Tick::new(14);

        // Idle -> Queued: visible pending state, no SaveChime.
        assert_eq!(
            ux.poll_gpu_runtime_save_status(&crate::GpuManualCheckpointStatus::Idle),
            SaveStatusTransition::None
        );
        let queued = crate::GpuManualCheckpointStatus::Queued { destination: path.clone(), checkpoint_tick: tick };
        let tr = ux.poll_gpu_runtime_save_status(&queued);
        assert_eq!(tr, SaveStatusTransition::Pending);
        assert_eq!(feedback.apply_transition(tr, &ux.last_action, ux.last_error.as_deref()), None);
        assert_eq!(feedback.kind, SaveBannerKind::Pending);
        assert_eq!(feedback.label(), "Saving…");

        // Coalesced repeat Queued: still pending, no SaveChime.
        assert_eq!(ux.poll_gpu_runtime_save_status(&queued), SaveStatusTransition::None);

        // Queued -> Failed: explicit failure, no SaveChime.
        let failed = crate::GpuManualCheckpointStatus::Failed {
            destination: path.clone(),
            message: "The save lock is busy. The previous save is unchanged.".into(),
        };
        let tr = ux.poll_gpu_runtime_save_status(&failed);
        assert_eq!(tr, SaveStatusTransition::Failed);
        assert_eq!(feedback.apply_transition(tr, &ux.last_action, ux.last_error.as_deref()), None);
        assert_eq!(feedback.kind, SaveBannerKind::Failed);
        assert_eq!(feedback.label(), "Save failed: file busy");
        assert!(ux.last_error.is_some());

        // Retry at same tick: Queued -> Complete emits SaveChime once.
        assert_eq!(ux.poll_gpu_runtime_save_status(&queued), SaveStatusTransition::Pending);
        let complete = crate::GpuManualCheckpointStatus::Complete { destination: path.clone(), checkpoint_tick: tick };
        let tr = ux.poll_gpu_runtime_save_status(&complete);
        assert_eq!(tr, SaveStatusTransition::Complete);
        assert_eq!(feedback.apply_transition(tr, &ux.last_action, ux.last_error.as_deref()), Some(AudioCue::SaveChime));
        assert_eq!(feedback.kind, SaveBannerKind::Saved);
        assert_eq!(feedback.label(), "World saved");
        assert!(ux.last_error.is_none());

        // Unchanged Complete on subsequent frame does not replay SaveChime.
        assert_eq!(ux.poll_gpu_runtime_save_status(&complete), SaveStatusTransition::None);

        // Same-tick paused repeat save: write_gpu_runtime_save records Queued so
        // completing again at the same tick still transitions and emits SaveChime.
        ux.last_manual_checkpoint_status = Some(queued);
        let tr = ux.poll_gpu_runtime_save_status(&complete);
        assert_eq!(tr, SaveStatusTransition::Complete);
        assert_eq!(feedback.apply_transition(tr, &ux.last_action, ux.last_error.as_deref()), Some(AudioCue::SaveChime));
    }

    #[test]
    fn save_feedback_banner_shows_pending_saved_and_failed_outside_debug_even_when_hints_off() {
        let mut app = care_dock::tests::layout_app(Vec2::new(1280.0, 720.0));
        let mut ps = settings_runtime::tests::test_state(std::path::Path::new("."));
        ps.draft.gameplay.contextual_hints = false;
        ps.draft.interface.show_status_bar = false;
        ps.applied.gameplay.contextual_hints = false;
        ps.applied.interface.show_status_bar = false;
        app.insert_resource(ps);
        app.init_resource::<Time<bevy::time::Real>>();
        spawn(app.world_mut());

        // Pending stays visible even with contextual hints and status bar disabled.
        app.world_mut().resource_mut::<SaveFeedbackState>().mark_pending();
        sync(app.world_mut());
        let check = |world: &mut World| {
            let (disp, vis, hidden, label) = {
                let (node, vis, acc) = world
                    .query_filtered::<(&Node, &Visibility, &AccessibilityNode), With<SaveFeedbackRoot>>()
                    .single(world)
                    .unwrap();
                (node.display, *vis, acc.is_hidden(), acc.label().map(str::to_owned))
            };
            let text = world.query_filtered::<&Text, With<SaveFeedbackText>>().single(world).unwrap().0.clone();
            (disp, vis, hidden, label, text)
        };
        let (disp, vis, hidden, label, text) = check(app.world_mut());
        assert_eq!((disp, vis, hidden, text.as_str()), (Display::Flex, Visibility::Inherited, false, "Saving…"));
        assert_eq!(label.as_deref(), Some("Saving world…"));

        // Saved shows outside debug and auto-dismisses after SAVED_DISPLAY_SECS.
        app.world_mut().resource_mut::<SaveFeedbackState>().mark_saved();
        sync(app.world_mut());
        let (disp, vis, hidden, _, text) = check(app.world_mut());
        assert_eq!((disp, vis, hidden, text.as_str()), (Display::Flex, Visibility::Inherited, false, "World saved"));
        for _ in 0..20 {
            app.world_mut().resource_mut::<SaveFeedbackState>().advance(0.25);
        }
        sync(app.world_mut());
        let (disp, vis, hidden, _, text) = check(app.world_mut());
        assert_eq!((disp, vis, hidden, text.as_str()), (Display::None, Visibility::Hidden, true, ""));

        // Failure via UX (e.g. QuitFailed -> Stay in game) stays visible with contextual hints off
        // and does not auto-dismiss.
        {
            let mut ux = app.world_mut().resource_mut::<Fvr05ProductionUxStateResource>();
            ux.last_action = "Quit save failed. Window remains open.".into();
            ux.last_error = Some("disk write failed".into());
        }
        sync(app.world_mut());
        for _ in 0..40 {
            app.world_mut().resource_mut::<SaveFeedbackState>().advance(0.25);
        }
        sync(app.world_mut());
        let (disp, vis, hidden, label, text) = check(app.world_mut());
        assert_eq!(
            (disp, vis, hidden, text.as_str()),
            (Display::Flex, Visibility::Inherited, false, "Save failed — retry Save")
        );
        assert!(label.as_deref().is_some_and(|l| l.contains("disk write failed")));

        // Debug mode hides the player-facing pill so it does not collide with F3 inspector rails.
        app.world_mut().resource_mut::<Fvr05ProductionUxStateResource>().debug_mode = true;
        sync(app.world_mut());
        let (disp, vis, hidden, _, _) = check(app.world_mut());
        assert_eq!((disp, vis, hidden), (Display::None, Visibility::Hidden, true));

        // Reset clears prior failure state on world load once UX error clears.
        {
            let mut ux = app.world_mut().resource_mut::<Fvr05ProductionUxStateResource>();
            ux.debug_mode = false;
            ux.last_action = "Loaded authoritative production runtime".into();
            ux.last_error = None;
        }
        reset(app.world_mut());
        sync(app.world_mut());
        let (disp, vis, hidden, _, text) = check(app.world_mut());
        assert_eq!((disp, vis, hidden, text.as_str()), (Display::None, Visibility::Hidden, true, ""));
    }

    fn urgent_hunger_frame() -> LiveBrainPresentationFrameResource {
        let mut world =
            alife_world::HeadlessScenarioBuilder::new(21).agent("hungry", OrganismId(1), Vec3f::ZERO).build().unwrap();
        let entity = world.entity_id("hungry").unwrap();
        let genome = alife_core::CreatureGenome::early_mammal_founder(
            21,
            alife_core::FoundationGeneticIdentity::new(10, 1, 7, alife_core::BrainCapacityClass::N512_ID).unwrap(),
        )
        .unwrap();
        let phenotype = genome.express().unwrap();
        let mut chemistry = alife_core::BiochemistryState::new_with_age(&phenotype, Tick::ZERO, Tick::ZERO).unwrap();
        chemistry.homeostasis.drives.hunger = 0.92;
        world
            .register_organism_record(
                alife_world::WorldOrganismRecord::new(OrganismId(1), entity, genome, phenotype, chemistry, Tick::ZERO)
                    .unwrap(),
            )
            .unwrap();
        LiveBrainPresentationFrameResource::from_authoritative_world(&world).unwrap()
    }

    #[test]
    fn save_feedback_upper_right_layout_avoids_toolbar_alert_and_care_notice() {
        for size in [Vec2::new(1280.0, 720.0), Vec2::new(1920.0, 1080.0)] {
            let mut app = care_dock::tests::layout_app(size);
            app.insert_resource(urgent_hunger_frame());
            status_hud::spawn(app.world_mut());
            spawn(app.world_mut());
            app.world_mut().resource_mut::<SaveFeedbackState>().mark_failed("Save failed", Some("disk full"));
            status_hud::sync(app.world_mut());
            sync(app.world_mut());
            // The CPU layout harness has no font atlas; reserve realistic text widths.
            let text_ent =
                app.world_mut().query_filtered::<Entity, With<SaveFeedbackText>>().single(app.world()).unwrap();
            app.world_mut().get_mut::<Node>(text_ent).unwrap().min_width = Val::Px(190.0);
            let alert_ent = app
                .world_mut()
                .query::<(Entity, &AccessibilityNode)>()
                .iter(app.world())
                .find(|(_, a)| a.label().is_some_and(|l| l.contains("Urgent Hunger")))
                .map(|(e, _)| e)
                .expect("urgent creature alert pill");
            app.world_mut().get_mut::<Node>(alert_ent).unwrap().min_width = Val::Px(160.0);
            app.update();

            let w = app.world_mut();
            let rect_of = |c: &ComputedNode, tf: &UiGlobalTransform| {
                let center = tf.affine().transform_point2(Vec2::ZERO);
                let half = c.size() * 0.5;
                (center - half, center + half)
            };
            let (pill_node, pill_tf) =
                w.query_filtered::<(&ComputedNode, &UiGlobalTransform), With<SaveFeedbackRoot>>().single(w).unwrap();
            let (p_min, p_max) = rect_of(pill_node, pill_tf);
            assert!(
                p_max.x <= size.x - 10.0 && p_min.x >= size.x * 0.65,
                "pill not upper-right at {size:?}: {p_min:?}..{p_max:?}"
            );
            // Must clear the centered care/hand notice band at y = 68.
            assert!(p_max.y < 64.0, "pill overlaps y=68 notice band at {size:?}: {p_min:?}..{p_max:?}");
            // Must clear both the top-left Sanctuary toolbar and the adjacent Urgent alert pill.
            for (name, rect) in [
                (
                    "Sanctuary toolbar",
                    w.query::<(&AccessibilityNode, &ComputedNode, &UiGlobalTransform)>()
                        .iter(w)
                        .find(|(a, _, _)| a.label() == Some("Sanctuary"))
                        .map(|(_, c, tf)| rect_of(c, tf))
                        .expect("Sanctuary toolbar"),
                ),
                (
                    "Urgent alert pill",
                    rect_of(w.get::<ComputedNode>(alert_ent).unwrap(), w.get::<UiGlobalTransform>(alert_ent).unwrap()),
                ),
            ] {
                let overlaps = p_min.x < rect.1.x && p_max.x > rect.0.x && p_min.y < rect.1.y && p_max.y > rect.0.y;
                assert!(!overlaps, "pill {p_min:?}..{p_max:?} overlapped {name} {rect:?} at {size:?}");
            }
        }
        // Narrow viewport drops safely below the y=68 centered notice band.
        let (_, compact_top, _) = layout_position(Vec2::new(800.0, 600.0), 100);
        assert!(compact_top >= 104.0);
    }
}
