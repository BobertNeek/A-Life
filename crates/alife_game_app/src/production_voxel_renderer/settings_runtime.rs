//! Live runtime application of player settings onto Bevy windowing, camera color grading,
//! graphics/AA/CAS/shadows/anisotropy/fog/water/LOD, gamepad input & rumble, frame pacing,
//! auto-save, UI scale, performance telemetry, and subtitle/urgent captions.

use std::path::PathBuf;
use std::time::Duration;

mod frame_limiter;
mod performance_overlay;

use bevy::anti_alias::{
    contrast_adaptive_sharpening::ContrastAdaptiveSharpening,
    fxaa::Fxaa,
    smaa::{Smaa, SmaaPreset},
};
use bevy::{
    camera::Viewport,
    core_pipeline::tonemapping::Tonemapping,
    diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin},
    image::{ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    input::gamepad::{
        AxisSettings, ButtonAxisSettings, ButtonSettings, Gamepad, GamepadButton, GamepadRumbleIntensity,
        GamepadRumbleRequest, GamepadSettings,
    },
    light::{DirectionalLightShadowMap, ShadowFilteringMethod},
    picking::Pickable,
    prelude::*,
    render::{
        render_resource::{TextureDimension, TextureUsages},
        view::{ColorGrading, Msaa},
    },
    ui::UiScale,
    window::{
        Monitor, MonitorSelection, PresentMode, PrimaryMonitor, PrimaryWindow, VideoMode, VideoModeSelection, Window,
        WindowMode, WindowPosition,
    },
};

#[cfg(feature = "gpu-runtime")]
use crate::production_conversation_lineage_ui::ProductionConversationLineageUiState;
#[cfg(feature = "vfx-hanabi")]
use crate::production_voxel_renderer::Fvr07ProductionHanabiVfxEmitter;
use crate::{
    player_settings::{
        auto_detect_graphics_preset, transform_color_rgb, AnisotropicLevel, AntiAliasingMode, AspectRatioMode,
        BindableGamepadButton, BindableKey, ColorblindMode, ColorblindScope, ControllerPromptStyle, DisplayMode,
        DisplaySettings, FpsLimit, GameAction, GamepadAction, GraphicsPreset, MenuFpsLimit, OverlayCorner,
        PerformanceOverlayMode, PlayerSettings, QualityLevel, QualityLevelWithOff, ShadowQuality, SubtitlesMode,
        TonemappingMode, VSyncMode,
    },
    production_voxel_renderer::{
        island::TerrainSun,
        menu, sanctuary_ink, status_hud,
        ui_kit::{set_text_if_changed, set_vis_if_changed},
        Fvr03ProductionVoxelCamera, Fvr07ProductionGpuVfxMarker, LiveBrainPresentationFrameResource,
        ProductionCreatureAssemblyRoot, ProductionVoxelPresentationSet,
    },
    Fvr05ProductionUxStateResource, GameAppShellError, ProductionFrontendProfileId, ProductionVoxelLaunchSummary,
};

const DISPLAY_REVERT_TIMEOUT_SECS: f32 = 15.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ActiveInputKind {
    #[default]
    KeyboardMouse,
    Gamepad,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PendingDisplayRevert {
    pub previous: DisplaySettings,
    pub remaining_secs: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DetectedMonitorInfo {
    pub entity: Entity,
    pub name: String,
    pub is_primary: bool,
    pub physical_position: IVec2,
    pub physical_size: UVec2,
    pub native_refresh_hz: Option<u32>,
    pub video_modes: Vec<(u32, u32, u32)>,
    pub raw_video_modes: Vec<VideoMode>,
}

impl DetectedMonitorInfo {
    pub(super) fn select<'a>(monitors: &'a [Self], name: Option<&str>) -> Option<&'a Self> {
        name.and_then(|n| monitors.iter().find(|m| m.name == n))
            .or_else(|| monitors.iter().find(|m| m.is_primary))
            .or_else(|| monitors.first())
    }

    pub(crate) fn exclusive_modes(&self) -> impl Iterator<Item = (u32, u32, u32)> + '_ {
        self.video_modes.iter().copied().filter(move |&(w, h, hz)| {
            (640..=7680).contains(&w)
                && (360..=4320).contains(&h)
                && w <= self.physical_size.x
                && h <= self.physical_size.y
                && (24..=500).contains(&hz)
        })
    }

    pub(crate) fn constrain_exclusive_mode(&self, display: &mut DisplaySettings) {
        if display.display_mode != DisplayMode::ExclusiveFullscreen {
            return;
        }
        if !self.exclusive_modes().any(|(w, h, _)| (w, h) == display.resolution) {
            let Some((w, h, _)) = self.exclusive_modes().max_by_key(|(w, h, _)| w * h) else {
                return;
            };
            display.resolution = (w, h);
        }
        if let Some(hz) = display.refresh_rate_hz {
            let (w, h) = display.resolution;
            if !self.exclusive_modes().any(|mode| mode == (w, h, hz)) {
                display.refresh_rate_hz = None;
            }
        }
    }
}

#[derive(Resource, Default, Clone)]
pub(crate) struct GamepadWorldInput {
    pub pan: Vec2,
    pub zoom_delta: f32,
    pub just_pressed: Vec<GamepadAction>,
    pub quick_pet_gamepad: Option<Entity>,
}

impl GamepadWorldInput {
    pub(crate) fn consumed_action(&self, action: GamepadAction) -> bool {
        self.just_pressed.contains(&action)
    }
}

#[derive(Resource, Clone)]
pub(crate) struct GraphicsQualityRuntime {
    pub draw_distance_scale: f32,
    pub foliage_density_ratio: f32,
    pub contact_shadows_enabled: bool,
    pub effects_quality: QualityLevelWithOff,
    pub ao_strength: f32,
    pub atmospheric_fog: QualityLevelWithOff,
    pub water_quality: QualityLevel,
    pub anisotropy_clamp: u16,
}

impl Default for GraphicsQualityRuntime {
    fn default() -> Self {
        Self {
            draw_distance_scale: 1.0,
            foliage_density_ratio: 0.75,
            contact_shadows_enabled: true,
            effects_quality: QualityLevelWithOff::High,
            ao_strength: 1.0,
            atmospheric_fog: QualityLevelWithOff::Medium,
            water_quality: QualityLevel::High,
            anisotropy_clamp: 8,
        }
    }
}

#[derive(Resource, Clone)]
pub(crate) struct PlayerSettingsState {
    pub path: PathBuf,
    pub applied: PlayerSettings,
    pub draft: PlayerSettings,
    pub hardware_preset: GraphicsPreset,
    pub default_profile: ProductionFrontendProfileId,
    pub launch_profile: ProductionFrontendProfileId,
    pub recovery_notice: Option<String>,
    pub status_notice: Option<String>,
    pub save_error_notice: Option<String>,
    pub pending_display_revert: Option<PendingDisplayRevert>,
    pub restart_required_pending: bool,
    pub active_input: ActiveInputKind,
    pub detected_vendor_style: ControllerPromptStyle,
    pub vendor_detected: bool,
    pub monitors: Vec<DetectedMonitorInfo>,
    pub detected_monitors_validated: bool,
    pub dirty_display_apply: bool,
    pub dirty_graphics_apply: bool,
    pub auto_save_elapsed_secs: f32,
    pub record_performance: bool,
    pub dry_run: bool,
    pub adapter_name: Option<String>,
    pub backend_api: Option<String>,
    pub test_rumble_requested: bool,
}

impl PlayerSettingsState {
    pub(crate) fn from_summary(summary: &ProductionVoxelLaunchSummary) -> Self {
        let applied = summary.player_settings.clone();
        Self {
            path: summary.player_settings_path.clone(),
            draft: applied.clone(),
            applied,
            hardware_preset: auto_detect_graphics_preset(
                summary.diagnostics.adapter_name.as_deref(),
                summary.diagnostics.adapter_type.as_deref(),
            ),
            default_profile: summary.profile_id,
            launch_profile: summary.profile_id,
            recovery_notice: summary.player_settings_recovery_notice.clone(),
            status_notice: None,
            save_error_notice: None,
            pending_display_revert: None,
            restart_required_pending: false,
            active_input: ActiveInputKind::KeyboardMouse,
            detected_vendor_style: ControllerPromptStyle::Xbox,
            vendor_detected: false,
            monitors: Vec::new(),
            detected_monitors_validated: false,
            dirty_display_apply: true,
            dirty_graphics_apply: true,
            auto_save_elapsed_secs: 0.0,
            record_performance: super::renderer_benchmark::uncapped(summary.record_performance),
            dry_run: summary.dry_run,
            adapter_name: summary.diagnostics.adapter_name.clone(),
            backend_api: summary.diagnostics.backend_api.clone(),
            test_rumble_requested: false,
        }
    }

    pub(crate) fn live_preview(&self) -> &PlayerSettings {
        &self.draft
    }

    pub(crate) fn effective_prompt_style(&self) -> ControllerPromptStyle {
        match self.draft.controller.button_prompts {
            ControllerPromptStyle::AutoDetect => self.detected_vendor_style,
            explicit => explicit,
        }
    }

    pub(crate) fn is_dirty(&self) -> bool {
        self.draft != self.applied
    }

    pub(crate) fn has_pending_display_hardware_change(&self) -> bool {
        let (d, a) = (&self.draft.display, &self.applied.display);
        d.display_mode != a.display_mode
            || d.monitor_name != a.monitor_name
            || d.resolution != a.resolution
            || d.refresh_rate_hz != a.refresh_rate_hz
    }

    pub(crate) fn apply_draft(&mut self) -> Result<bool, GameAppShellError> {
        if self.pending_display_revert.is_some() {
            return Ok(true);
        }
        self.draft.sanitize();
        self.constrain_draft_display();
        let next_applied = self.draft.clone();
        let graphics_changed = next_applied.graphics != self.applied.graphics;
        let display_hw_changed = self.has_pending_display_hardware_change();
        let prev_display = self.applied.display.clone();
        let next_restart_pending = next_applied.graphics.world_scale_profile != self.launch_profile;

        let to_save = if display_hw_changed && !self.dry_run {
            let mut safe = next_applied.clone();
            safe.display = prev_display.clone();
            safe
        } else {
            next_applied.clone()
        };
        if let Err(err) = to_save.save_atomic(&self.path) {
            self.save_error_notice = Some(format!("Save failed: {err}"));
            return Err(err);
        }
        self.save_error_notice = None;
        self.applied = next_applied;
        self.restart_required_pending = next_restart_pending;
        self.dirty_graphics_apply |= graphics_changed;
        if display_hw_changed && !self.dry_run {
            self.dirty_display_apply = true;
            self.pending_display_revert =
                Some(PendingDisplayRevert { previous: prev_display, remaining_secs: DISPLAY_REVERT_TIMEOUT_SECS });
            self.status_notice = Some("Confirm display changes within 15 seconds".to_string());
            Ok(true)
        } else {
            self.dirty_display_apply |= display_hw_changed;
            self.pending_display_revert = None;
            self.status_notice = Some(if self.restart_required_pending {
                "Settings saved (World Scale Profile takes effect on next launch)".to_string()
            } else {
                "Settings saved".to_string()
            });
            Ok(false)
        }
    }

    pub(crate) fn confirm_display_changes(&mut self) -> Result<(), GameAppShellError> {
        if let Err(err) = self.applied.save_atomic(&self.path) {
            self.save_error_notice = Some(format!("Save failed: {err}"));
            return Err(err);
        }
        self.save_error_notice = None;
        self.pending_display_revert = None;
        self.status_notice = Some("Display changes confirmed and saved".to_string());
        Ok(())
    }

    pub(crate) fn revert_display_changes(&mut self) {
        self.save_error_notice = None;
        if let Some(pending) = self.pending_display_revert.take() {
            self.applied.display = pending.previous.clone();
            self.draft.display = pending.previous;
            self.dirty_display_apply = true;
            self.detected_monitors_validated = false;
            self.status_notice = Some("Reverted unconfirmed display changes".to_string());
        }
    }

    pub(crate) fn discard_draft(&mut self) {
        self.save_error_notice = None;
        self.draft = self.applied.clone();
        self.status_notice = Some("Discarded unapplied changes".to_string());
    }

    pub(crate) fn first_key_label(&self, action: GameAction) -> &'static str {
        let slot = self.draft.kbm.slot_for(action);
        slot.primary.or(slot.secondary).map_or("Unbound", BindableKey::label)
    }

    pub(crate) fn selected_monitor(&self) -> Option<&DetectedMonitorInfo> {
        DetectedMonitorInfo::select(&self.monitors, self.applied.display.monitor_name.as_deref())
    }

    fn constrain_draft_display(&mut self) {
        let display = &mut self.draft.display;
        if let Some(monitor) = DetectedMonitorInfo::select(&self.monitors, display.monitor_name.as_deref()) {
            monitor.constrain_exclusive_mode(display);
        }
    }
}

pub(super) fn action_keys(settings: Option<&PlayerSettingsState>, action: GameAction) -> impl Iterator<Item = KeyCode> {
    let slot = settings.map_or_else(|| action.default_slot(), |s| s.draft.kbm.slot_for(action));
    [slot.primary, slot.secondary].into_iter().flatten().map(bindable_to_keycode)
}

pub(crate) fn is_action_pressed(
    settings: Option<&PlayerSettingsState>,
    keyboard: &ButtonInput<KeyCode>,
    action: GameAction,
) -> bool {
    action_keys(settings, action).any(|k| keyboard.pressed(k))
}

pub(crate) fn is_action_just_pressed(
    settings: Option<&PlayerSettingsState>,
    keyboard: &ButtonInput<KeyCode>,
    action: GameAction,
) -> bool {
    action_keys(settings, action).any(|k| keyboard.just_pressed(k))
}

macro_rules! bi_map_same {
    ($to_fn:ident, $from_fn:ident, $a:ident, $b:ident; $($v:ident),* $(,)?) => {
        pub(crate) fn $to_fn(k: $a) -> $b { match k { $($a::$v => $b::$v,)* } }
        pub(crate) fn $from_fn(k: $b) -> Option<$a> { Some(match k { $($b::$v => $a::$v,)* _ => return None }) }
    };
}

bi_map_same!(
    bindable_to_keycode, keycode_to_bindable, BindableKey, KeyCode;
    KeyA, KeyB, KeyC, KeyD, KeyE, KeyF, KeyG, KeyH, KeyI, KeyJ, KeyK, KeyL, KeyM,
    KeyN, KeyO, KeyP, KeyQ, KeyR, KeyS, KeyT, KeyU, KeyV, KeyW, KeyX, KeyY, KeyZ,
    Digit0, Digit1, Digit2, Digit3, Digit4, Digit5, Digit6, Digit7, Digit8, Digit9,
    ArrowUp, ArrowDown, ArrowLeft, ArrowRight, Space, Enter, NumpadEnter, Tab,
    Home, End, PageUp, PageDown, Insert, BracketLeft, BracketRight, Comma, Period,
    Slash, Semicolon, Minus, Equal,
    F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12,
);

// Declaration order preserves capture priority when several buttons are pressed in one frame.
macro_rules! gamepad_bindings {
    ($($button:ident <=> $input:ident),* $(,)?) => {
        pub(super) const CAPTURE_BUTTONS: &[GamepadButton] = &[$(GamepadButton::$input,)*];

        pub(crate) fn bindable_to_gamepad_button(v: BindableGamepadButton) -> GamepadButton {
            match v { $(BindableGamepadButton::$button => GamepadButton::$input,)* }
        }

        pub(crate) fn gamepad_button_to_bindable(v: GamepadButton) -> Option<BindableGamepadButton> {
            Some(match v { $(GamepadButton::$input => BindableGamepadButton::$button,)* _ => return None })
        }
    };
}

gamepad_bindings!(
    South <=> South, East <=> East, West <=> West, North <=> North,
    LeftBumper <=> LeftTrigger, RightBumper <=> RightTrigger,
    LeftTrigger2 <=> LeftTrigger2, RightTrigger2 <=> RightTrigger2,
    LeftThumb <=> LeftThumb, RightThumb <=> RightThumb,
    Select <=> Select, Start <=> Start,
    DPadUp <=> DPadUp, DPadDown <=> DPadDown, DPadLeft <=> DPadLeft, DPadRight <=> DPadRight,
);

pub(crate) fn safe_ui_scale_for_viewport(logical_size: Vec2, requested_percent: u8) -> f32 {
    if logical_size.x < 640.0 || logical_size.y < 480.0 {
        return 1.0;
    }
    (f32::from(requested_percent.clamp(75, 150)) / 100.0).clamp(0.75, 1.50)
}

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct FramePacing;

pub(crate) fn install(app: &mut App, summary: &ProductionVoxelLaunchSummary) {
    app.insert_resource(PlayerSettingsState::from_summary(summary))
        .init_resource::<GraphicsQualityRuntime>()
        .init_resource::<GamepadWorldInput>()
        .add_systems(Startup, spawn_settings_overlays)
        .add_systems(
            PreUpdate,
            (
                configure_gamepad_filters
                    .after(bevy::input::gamepad::gamepad_connection_system)
                    .before(bevy::input::gamepad::gamepad_event_processing_system),
                sync_gamepad_settings_and_input.after(bevy::input::InputSystems),
            ),
        )
        .add_systems(PostUpdate, advance_auto_save_clock)
        .add_systems(
            Update,
            queue_due_auto_save
                .in_set(ProductionVoxelPresentationSet::Input)
                .after(menu::handle_input)
                .before(super::handle_fvr05_production_ux_input),
        )
        .add_systems(
            Update,
            (
                sync_detected_monitors,
                tick_display_revert_timer,
                apply_display_settings,
                apply_graphics_settings,
                #[cfg(feature = "gpu-runtime")]
                sync_hatch_limit,
                sync_applied_ui_settings,
                sync_brightness_fallback_and_vignette_overlays,
                // Use the HUD's validated target from this frame, even when the status bar is hidden.
                sync_interface_and_accessibility_overlays.after(status_hud::sync),
            )
                .chain()
                .in_set(ProductionVoxelPresentationSet::RootReaders),
        )
        .add_systems(Last, pace_frame_rate.in_set(FramePacing));
}

#[derive(Component)]
struct BrightnessFallbackOverlay;
#[derive(Component)]
struct VignetteOverlay;
#[derive(Component)]
struct PerfOverlayRoot;
#[derive(Component)]
struct PerfOverlayText;
#[derive(Component)]
struct SubtitleBannerRoot;
#[derive(Component)]
struct SubtitleBannerText;
#[derive(Component)]
struct UrgentCaptionRoot;
#[derive(Component)]
struct UrgentCaptionText;

fn spawn_text_overlay(
    commands: &mut Commands,
    name: &'static str,
    (root_marker, text_marker): (impl Component, impl Component),
    z: i32,
    node: Node,
    (bg, border): (Color, Color),
    (font_px, text_color): (f32, Color),
) {
    commands
        .spawn((
            Name::new(name),
            root_marker,
            Visibility::Hidden,
            Pickable::IGNORE,
            GlobalZIndex(z),
            node,
            BackgroundColor(bg),
            BorderColor::all(border),
        ))
        .with_children(|p| {
            p.spawn((
                text_marker,
                Text::new(""),
                TextFont::from_font_size(font_px),
                TextColor(text_color),
                Pickable::IGNORE,
            ));
        });
}

fn spawn_settings_overlays(mut commands: Commands) {
    let full = Node {
        position_type: PositionType::Absolute,
        left: Val::Px(0.0),
        right: Val::Px(0.0),
        top: Val::Px(0.0),
        bottom: Val::Px(0.0),
        ..default()
    };
    commands.spawn((
        Name::new("A-Life Brightness Fallback Overlay"),
        BrightnessFallbackOverlay,
        Visibility::Hidden,
        Pickable::IGNORE,
        GlobalZIndex(18),
        full.clone(),
        BackgroundColor(Color::NONE),
    ));
    commands.spawn((
        Name::new("A-Life Settings Vignette"),
        VignetteOverlay,
        Visibility::Hidden,
        Pickable::IGNORE,
        GlobalZIndex(20),
        Node { border: UiRect::all(Val::Px(28.0)), ..full },
        BorderColor::all(Color::srgba(0.03, 0.04, 0.04, 0.36)),
        BackgroundColor(Color::NONE),
    ));
    spawn_text_overlay(
        &mut commands,
        "A-Life Performance Overlay",
        (PerfOverlayRoot, PerfOverlayText),
        92,
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(12.0),
            right: Val::Px(12.0),
            padding: UiRect::axes(Val::Px(10.0), Val::Px(6.0)),
            border: UiRect::all(Val::Px(1.5)),
            border_radius: BorderRadius::all(Val::Px(8.0)),
            ..default()
        },
        (Color::srgba(0.07, 0.10, 0.09, 0.84), sanctuary_ink::JADE),
        (12.0, sanctuary_ink::PORCELAIN),
    );
    spawn_text_overlay(
        &mut commands,
        "A-Life Dialogue Subtitle Banner",
        (SubtitleBannerRoot, SubtitleBannerText),
        85,
        Node {
            position_type: PositionType::Absolute,
            bottom: Val::Px(94.0),
            left: Val::Percent(18.0),
            right: Val::Percent(18.0),
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            padding: UiRect::axes(Val::Px(14.0), Val::Px(8.0)),
            border: UiRect::all(Val::Px(1.5)),
            border_radius: BorderRadius::all(Val::Px(10.0)),
            ..default()
        },
        (Color::srgba(0.06, 0.09, 0.08, 0.60), Color::srgba(0.75, 0.72, 0.62, 0.45)),
        (15.0, sanctuary_ink::PORCELAIN),
    );
    spawn_text_overlay(
        &mut commands,
        "A-Life Urgent Need Caption",
        (UrgentCaptionRoot, UrgentCaptionText),
        86,
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(58.0),
            left: Val::Percent(30.0),
            right: Val::Percent(30.0),
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            padding: UiRect::axes(Val::Px(12.0), Val::Px(5.0)),
            border: UiRect::all(Val::Px(2.0)),
            border_radius: BorderRadius::all(Val::Px(99.0)),
            ..default()
        },
        (Color::srgba(0.24, 0.09, 0.08, 0.90), Color::srgb(0.86, 0.34, 0.28)),
        (13.0, Color::srgb(0.99, 0.93, 0.88)),
    );
}

fn disambiguate_monitor_names(monitors: &mut [DetectedMonitorInfo]) {
    let mut seen: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for m in monitors.iter_mut() {
        let count = seen.entry(m.name.clone()).or_insert(0);
        *count += 1;
        if *count > 1 {
            m.name = format!("{} (#{count})", m.name);
        }
    }
}

fn sync_detected_monitors(
    mut settings: ResMut<PlayerSettingsState>,
    monitors: Query<(Entity, Ref<Monitor>, Has<PrimaryMonitor>)>,
) {
    if (settings.detected_monitors_validated || settings.monitors.is_empty())
        && monitors.iter().len() == settings.monitors.len()
        && settings
            .monitors
            .iter()
            .all(|cached| monitors.get(cached.entity).is_ok_and(|(_, m, p)| !m.is_changed() && p == cached.is_primary))
    {
        return;
    }
    let mut detected: Vec<DetectedMonitorInfo> = monitors
        .iter()
        .enumerate()
        .map(|(idx, (entity, monitor, primary))| {
            let name =
                monitor.name.clone().filter(|n| !n.trim().is_empty()).unwrap_or_else(|| format!("Display {}", idx + 1));
            let native_refresh_hz = monitor.refresh_rate_millihertz.map(|mhz| (mhz + 500) / 1000);
            let mut video_modes: Vec<(u32, u32, u32)> = monitor
                .video_modes
                .iter()
                .map(|m| (m.physical_size.x, m.physical_size.y, (m.refresh_rate_millihertz + 500) / 1000))
                .collect();
            video_modes.sort_unstable();
            video_modes.dedup();
            DetectedMonitorInfo {
                entity,
                name,
                is_primary: primary,
                physical_position: monitor.physical_position,
                physical_size: monitor.physical_size(),
                native_refresh_hz,
                video_modes,
                raw_video_modes: monitor.video_modes.clone(),
            }
        })
        .collect();
    detected.sort_by_key(|m| (!m.is_primary, m.physical_position.x, m.name.clone()));
    disambiguate_monitor_names(&mut detected);

    if settings.monitors == detected && settings.detected_monitors_validated {
        return;
    }
    let old_target = settings.selected_monitor().map(|m| m.entity);
    settings.monitors = detected;
    if settings.monitors.is_empty() {
        settings.detected_monitors_validated = false;
        return;
    }

    let new_target = settings.selected_monitor().map(|m| m.entity);
    if !settings.detected_monitors_validated || old_target != new_target {
        settings.dirty_display_apply = true;
        if settings.pending_display_revert.is_some() {
            settings.revert_display_changes();
        }
        settings.detected_monitors_validated = true;
        let summary: Vec<crate::player_settings::MonitorModeSummary> = settings
            .monitors
            .iter()
            .map(|m| (m.name.clone(), (m.physical_size.x, m.physical_size.y), m.video_modes.clone()))
            .collect();
        let notice = settings.applied.validate_against_monitors(&summary);
        settings.draft.validate_against_monitors(&summary);
        if settings.recovery_notice.is_none() {
            settings.recovery_notice = notice;
        }
    } else if settings
        .draft
        .display
        .monitor_name
        .as_ref()
        .is_some_and(|name| !settings.monitors.iter().any(|m| &m.name == name))
    {
        settings.draft.display.monitor_name = settings.applied.display.monitor_name.clone();
        settings.draft.display.resolution = settings.applied.display.resolution;
        settings.draft.display.refresh_rate_hz = settings.applied.display.refresh_rate_hz;
    }
    let settings = &mut *settings;
    if let Some(monitor) = settings.selected_monitor() {
        let mut display = settings.applied.display.clone();
        monitor.constrain_exclusive_mode(&mut display);
        if display != settings.applied.display {
            settings.applied.display = display;
            settings.dirty_display_apply = true;
        }
    }
    settings.constrain_draft_display();
}

fn tick_display_revert_timer(
    real_time: Option<Res<Time<bevy::time::Real>>>,
    time: Res<Time>,
    mut settings: ResMut<PlayerSettingsState>,
) {
    let dt = real_time.as_deref().map_or(0.0, Time::delta_secs).max(time.delta_secs());
    let timed_out = settings.pending_display_revert.as_mut().is_some_and(|p| {
        p.remaining_secs = (p.remaining_secs - dt).max(0.0);
        p.remaining_secs <= 0.0
    });
    if timed_out {
        settings.revert_display_changes();
    }
}

fn selected_video_mode(monitor: &DetectedMonitorInfo, display: &DisplaySettings) -> Option<VideoMode> {
    let size = UVec2::new(display.resolution.0, display.resolution.1);
    let target = display.refresh_rate_hz.or(monitor.native_refresh_hz);
    monitor
        .raw_video_modes
        .iter()
        .filter(|m| m.physical_size == size)
        .min_by_key(|m| {
            let r = m.refresh_rate_millihertz;
            target.map_or(u32::MAX - r, |hz| r.abs_diff(hz.saturating_mul(1000)))
        })
        .copied()
}

fn half_rate_cap(display: &DisplaySettings, monitor: Option<&DetectedMonitorInfo>) -> u32 {
    let desktop = monitor.and_then(|m| m.native_refresh_hz).unwrap_or(60);
    let hz = if display.display_mode == DisplayMode::ExclusiveFullscreen {
        monitor
            .and_then(|m| selected_video_mode(m, display))
            .map_or(desktop, |m| (m.refresh_rate_millihertz + 500) / 1000)
    } else {
        desktop
    };
    (hz / 2).max(15)
}

fn apply_display_settings(
    mut settings: ResMut<PlayerSettingsState>,
    menu: Option<Res<menu::MenuState>>,
    mut windows: Query<&mut Window, With<PrimaryWindow>>,
    mut cameras: Query<(&mut Camera, &mut ColorGrading), With<Fvr03ProductionVoxelCamera>>,
    #[cfg(feature = "gpu-runtime")] schedule: Option<Res<crate::bevy_shell::ProductionGpuBrainTickScheduleResource>>,
) {
    #[cfg(feature = "gpu-runtime")]
    let max_speed = schedule.as_deref().is_some_and(|s| s.run_mode() == crate::ProductionRunMode::MaxSpeed);
    #[cfg(not(feature = "gpu-runtime"))]
    let max_speed = false;

    let focused = windows.iter().next().is_none_or(|w| w.focused);
    let menu_open = menu.as_deref().is_some_and(menu::is_open);
    let dirty_display = settings.dirty_display_apply;
    if dirty_display || !settings.dry_run {
        settings.dirty_display_apply = false;
    }

    let display = &settings.applied.display;
    let target_present_mode = if settings.record_performance || (max_speed && focused && !menu_open) {
        PresentMode::AutoNoVsync
    } else {
        match display.vsync {
            VSyncMode::Off => PresentMode::AutoNoVsync,
            VSyncMode::On | VSyncMode::HalfRate => PresentMode::Fifo,
            VSyncMode::Adaptive => PresentMode::AutoVsync,
        }
    };

    let selected_monitor = settings.selected_monitor();
    let monitor_sel = selected_monitor.map_or(MonitorSelection::Primary, |m| MonitorSelection::Entity(m.entity));
    let video_mode_sel = selected_monitor
        .filter(|_| display.display_mode == DisplayMode::ExclusiveFullscreen && dirty_display)
        .and_then(|m| selected_video_mode(m, display))
        .map_or(VideoModeSelection::Current, VideoModeSelection::Specific);
    let desired_mode = match display.display_mode {
        DisplayMode::ExclusiveFullscreen => WindowMode::Fullscreen(monitor_sel, video_mode_sel),
        DisplayMode::BorderlessWindowed => WindowMode::BorderlessFullscreen(monitor_sel),
        DisplayMode::Windowed => WindowMode::Windowed,
    };

    if dirty_display || !settings.dry_run {
        for mut window in &mut windows {
            if window.present_mode != target_present_mode {
                window.present_mode = target_present_mode;
            }
            if dirty_display && !settings.dry_run && window.visible {
                if window.mode != desired_mode {
                    window.mode = desired_mode;
                }
                if display.display_mode == DisplayMode::Windowed {
                    if window.physical_width() != display.resolution.0
                        || window.physical_height() != display.resolution.1
                    {
                        window.resolution.set_physical_resolution(display.resolution.0, display.resolution.1);
                    }
                    if let Some(mon) = selected_monitor {
                        let cx = mon.physical_position.x
                            + ((mon.physical_size.x as i32 - display.resolution.0 as i32) / 2).max(0);
                        let cy = mon.physical_position.y
                            + ((mon.physical_size.y as i32 - display.resolution.1 as i32) / 2).max(0);
                        window.position = WindowPosition::At(IVec2::new(cx, cy));
                    }
                }
            }
        }
    }

    let win_phys = windows.iter().next().map_or(UVec2::new(1280, 720), Window::physical_size);
    let desired_viewport = compute_aspect_viewport(win_phys, display.aspect_ratio);

    let live = settings.live_preview();
    let norm_b = (f32::from(live.display.brightness_percent.min(100)) - 50.0) / 50.0;
    let exposure = (norm_b * 0.75).clamp(-0.75, 0.75);
    let mid_gamma = (1.0 - norm_b * 0.22).clamp(0.75, 1.35);

    let (hue_shift, tint_shift, post_sat) = if live.accessibility.colorblind_scope == ColorblindScope::WorldAndUi
        && live.accessibility.colorblind_mode != ColorblindMode::Off
        && live.accessibility.colorblind_intensity_percent > 0
    {
        let amt = f32::from(live.accessibility.colorblind_intensity_percent.min(100)) / 100.0;
        let base = [1.0, 0.5, 0.2];
        let s = transform_color_rgb(base, live.accessibility.colorblind_mode, amt);
        (
            (((s[2] - base[2]) - (s[0] - base[0])) * 0.85).clamp(-0.45, 0.45),
            ((s[1] - base[1]) * 0.65).clamp(-0.3, 0.3),
            1.0 + amt * 0.12,
        )
    } else {
        (0.0, 0.0, 1.0)
    };

    for (mut camera, mut grading) in &mut cameras {
        let same_vp = match (&camera.viewport, &desired_viewport) {
            (None, None) => true,
            (Some(a), Some(b)) => a.physical_position == b.physical_position && a.physical_size == b.physical_size,
            _ => false,
        };
        if !same_vp {
            camera.viewport = desired_viewport.clone();
        }
        if (grading.global.exposure - exposure).abs() > 1e-4
            || (grading.midtones.gamma - mid_gamma).abs() > 1e-4
            || (grading.global.hue - hue_shift).abs() > 1e-4
            || (grading.global.tint - tint_shift).abs() > 1e-4
            || (grading.global.post_saturation - post_sat).abs() > 1e-4
        {
            grading.global.exposure = exposure;
            grading.midtones.gamma = mid_gamma;
            grading.global.hue = hue_shift;
            grading.global.tint = tint_shift;
            grading.global.post_saturation = post_sat;
        }
    }
}

fn compute_aspect_viewport(window_size: UVec2, mode: AspectRatioMode) -> Option<Viewport> {
    let target_ratio = mode.ratio()?;
    if window_size.x == 0 || window_size.y == 0 {
        return None;
    }
    let (w, h) = (window_size.x as f32, window_size.y as f32);
    let actual = w / h;
    if (actual - target_ratio).abs() < 0.015 {
        return None;
    }
    let (vp_w, vp_h) = if actual > target_ratio {
        ((h * target_ratio).round().max(1.0) as u32, window_size.y)
    } else {
        (window_size.x, (w / target_ratio).round().max(1.0) as u32)
    };
    Some(Viewport {
        physical_position: UVec2::new(window_size.x.saturating_sub(vp_w) / 2, window_size.y.saturating_sub(vp_h) / 2),
        physical_size: UVec2::new(vp_w, vp_h),
        depth: 0.0..1.0,
    })
}

fn pace_frame_rate(
    settings: Res<PlayerSettingsState>,
    windows: Query<&Window, With<PrimaryWindow>>,
    menu: Option<Res<menu::MenuState>>,
    #[cfg(feature = "gpu-runtime")] schedule: Option<Res<crate::bevy_shell::ProductionGpuBrainTickScheduleResource>>,
    mut limiter: Local<frame_limiter::FrameLimiter>,
) {
    if settings.dry_run || settings.record_performance {
        limiter.pace(None);
        return;
    }
    #[cfg(feature = "gpu-runtime")]
    let max_speed = schedule.as_deref().is_some_and(|s| s.run_mode() == crate::ProductionRunMode::MaxSpeed);
    #[cfg(not(feature = "gpu-runtime"))]
    let max_speed = false;

    let focused = windows.iter().next().is_none_or(|w| w.focused);
    let menu_open = menu.as_deref().is_some_and(menu::is_open);
    let display = &settings.live_preview().display;
    let gameplay_cap = if max_speed && focused && !menu_open {
        None
    } else {
        match display.gameplay_fps_limit {
            FpsLimit::Unlimited => None,
            FpsLimit::Fixed(fps) => Some(u32::from(fps.max(15))),
        }
    };
    let mut cap = if !focused {
        display.background_fps_limit.as_fps()
    } else if menu_open {
        match display.menu_fps_limit {
            MenuFpsLimit::Fps30 => Some(30),
            MenuFpsLimit::Fps60 => Some(60),
            MenuFpsLimit::MatchGameplay => gameplay_cap,
        }
    } else {
        gameplay_cap
    };
    if settings.applied.display.vsync == VSyncMode::HalfRate && !(max_speed && focused && !menu_open) {
        let half = half_rate_cap(&settings.applied.display, settings.selected_monitor());
        cap = Some(cap.map_or(half, |existing| existing.min(half)));
    }
    limiter.pace(cap);
}

fn sampler_updates(images: &Assets<Image>, clamp: u16) -> Vec<(AssetId<Image>, ImageSamplerDescriptor)> {
    images
        .iter()
        .filter_map(|(id, image)| {
            if image.texture_descriptor.dimension != TextureDimension::D2
                || image.width() <= 1
                || image.height() <= 1
                || image.texture_descriptor.usage.contains(TextureUsages::RENDER_ATTACHMENT)
            {
                return None;
            }
            let mut sampler = match &image.sampler {
                ImageSampler::Default => ImageSamplerDescriptor::linear(),
                ImageSampler::Descriptor(d) => d.clone(),
            };
            if sampler.anisotropy_clamp == clamp
                || sampler.mag_filter != ImageFilterMode::Linear
                || sampler.min_filter != ImageFilterMode::Linear
                || sampler.mipmap_filter != ImageFilterMode::Linear
            {
                return None;
            }
            sampler.anisotropy_clamp = clamp;
            Some((id, sampler))
        })
        .collect()
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn apply_graphics_settings(
    mut commands: Commands,
    island: Option<Res<super::island::IslandAssets>>,
    mut settings: ResMut<PlayerSettingsState>,
    mut gfx_runtime: ResMut<GraphicsQualityRuntime>,
    mut shadow_map: Option<ResMut<DirectionalLightShadowMap>>,
    mut suns: Query<&mut TerrainSun>,
    mut images: Option<ResMut<Assets<Image>>>,
    mut cameras: Query<
        (
            Entity,
            &mut Fxaa,
            &mut Tonemapping,
            &mut DistanceFog,
            &mut ShadowFilteringMethod,
            Option<&Projection>,
            &mut ContrastAdaptiveSharpening,
            Option<&Msaa>,
            Option<&Smaa>,
        ),
        With<Fvr03ProductionVoxelCamera>,
    >,
    mut gpu_vfx: Query<&mut Visibility, With<Fvr07ProductionGpuVfxMarker>>,
    #[cfg(feature = "vfx-hanabi")] mut hanabi_vfx: Query<
        &mut Visibility,
        (With<Fvr07ProductionHanabiVfxEmitter>, Without<Fvr07ProductionGpuVfxMarker>),
    >,
) {
    let dirty = std::mem::take(&mut settings.dirty_graphics_apply);
    let applied_gfx = &settings.applied.graphics;
    let sharpening_percent = settings.live_preview().graphics.sharpening_percent;
    let cas_enabled = sharpening_percent > 0 && !settings.dry_run;
    let cas_strength = (f32::from(sharpening_percent.min(100)) / 100.0) * 0.75;

    let desired_msaa = match applied_gfx.anti_aliasing {
        AntiAliasingMode::Msaa4x => Msaa::Sample4,
        _ => Msaa::Off,
    };
    let desired_fxaa = applied_gfx.anti_aliasing == AntiAliasingMode::Fxaa;
    let desired_smaa = match applied_gfx.anti_aliasing {
        AntiAliasingMode::SmaaLow => Some(SmaaPreset::Low),
        AntiAliasingMode::SmaaMedium => Some(SmaaPreset::Medium),
        AntiAliasingMode::SmaaHigh => Some(SmaaPreset::High),
        _ => None,
    };
    let desired_tonemapping = match applied_gfx.tonemapping {
        TonemappingMode::TonyMcMapface => Tonemapping::TonyMcMapface,
        TonemappingMode::AcesFitted => Tonemapping::AcesFitted,
        TonemappingMode::AgX => Tonemapping::AgX,
        TonemappingMode::Reinhard => Tonemapping::Reinhard,
        TonemappingMode::None => Tonemapping::None,
    };
    let (fog_alpha, fog_start, fog_end) = match applied_gfx.atmospheric_fog {
        QualityLevelWithOff::Off => (0.0_f32, 420.0_f32, 600.0_f32),
        QualityLevelWithOff::Low => (0.28, 120.0, 290.0),
        QualityLevelWithOff::Medium => (0.56, 85.0, 235.0),
        QualityLevelWithOff::High => (0.76, 65.0, 200.0),
    };

    for (entity, mut fxaa, mut tm, mut fog, mut sf, proj, mut cas, cur_msaa, cur_smaa) in &mut cameras {
        let field = island.as_deref().zip(proj).is_some_and(|(a, l)| a.uses_field_shadows(l));
        let desired_filter = match applied_gfx.shadow_quality {
            ShadowQuality::Off | ShadowQuality::Low => ShadowFilteringMethod::Hardware2x2,
            ShadowQuality::High if field => ShadowFilteringMethod::Hardware2x2,
            ShadowQuality::Medium | ShadowQuality::High => ShadowFilteringMethod::Gaussian,
            ShadowQuality::Ultra => ShadowFilteringMethod::Temporal,
        };
        if *sf != desired_filter {
            *sf = desired_filter;
        }
        if cas.enabled != cas_enabled || (cas.sharpening_strength - cas_strength).abs() > 1e-4 {
            cas.enabled = cas_enabled;
            cas.sharpening_strength = cas_strength;
        }
        if dirty {
            if fxaa.enabled != desired_fxaa {
                fxaa.enabled = desired_fxaa;
            }
            if *tm != desired_tonemapping {
                *tm = desired_tonemapping;
            }
            if fog.color.alpha() != fog_alpha {
                fog.color = fog.color.with_alpha(fog_alpha);
                fog.falloff = FogFalloff::Linear { start: fog_start, end: fog_end };
            }
            if cur_msaa != Some(&desired_msaa) {
                commands.entity(entity).insert(desired_msaa);
            }
            match (desired_smaa, cur_smaa) {
                (Some(p), Some(e)) if e.preset == p => {}
                (Some(preset), _) => {
                    commands.entity(entity).insert(Smaa { preset });
                }
                (None, Some(_)) => {
                    commands.entity(entity).remove::<Smaa>();
                }
                (None, None) => {}
            }
        }
    }
    if !dirty {
        return;
    }

    let (map_size, shadows_enabled, cascades) = match applied_gfx.shadow_quality {
        ShadowQuality::Off => (1024, false, 1),
        ShadowQuality::Low => (1024, true, 1),
        ShadowQuality::Medium => (1536, true, 2),
        ShadowQuality::High => (2048, true, 3),
        ShadowQuality::Ultra => (4096, true, 4),
    };
    if let Some(ref mut map) = shadow_map {
        if map.size != map_size {
            map.size = map_size;
        }
    }
    for mut sun in &mut suns {
        if sun.enabled() != shadows_enabled || sun.cascades() != cascades {
            sun.set_shadow_config(shadows_enabled, cascades);
        }
    }

    let target_clamp: u16 = match applied_gfx.anisotropic_filtering {
        AnisotropicLevel::Trilinear => 1,
        AnisotropicLevel::X2 => 2,
        AnisotropicLevel::X4 => 4,
        AnisotropicLevel::X8 => 8,
        AnisotropicLevel::X16 => 16,
    };
    if let Some(ref mut imgs) = images {
        for (id, sampler) in sampler_updates(imgs, target_clamp) {
            if let Some(mut image) = imgs.get_mut(id) {
                image.sampler = ImageSampler::Descriptor(sampler);
            }
        }
    }

    gfx_runtime.draw_distance_scale = match applied_gfx.view_distance {
        QualityLevel::Low => 0.62,
        QualityLevel::Medium => 0.82,
        QualityLevel::High => 1.0,
        QualityLevel::Ultra => 1.35,
    };
    gfx_runtime.foliage_density_ratio = match applied_gfx.foliage_density {
        ShadowQuality::Off => 0.0,
        ShadowQuality::Low => 0.25,
        ShadowQuality::Medium => 0.50,
        ShadowQuality::High => 0.75,
        ShadowQuality::Ultra => 1.0,
    };
    gfx_runtime.contact_shadows_enabled = applied_gfx.soft_contact_shadows;
    gfx_runtime.effects_quality = applied_gfx.effects_quality;
    gfx_runtime.ao_strength = match applied_gfx.ambient_occlusion {
        QualityLevelWithOff::Off => 0.0,
        QualityLevelWithOff::Low => 0.35,
        QualityLevelWithOff::Medium => 0.65,
        QualityLevelWithOff::High => 1.0,
    };
    gfx_runtime.atmospheric_fog = applied_gfx.atmospheric_fog;
    gfx_runtime.water_quality = applied_gfx.water_shader_quality;
    gfx_runtime.anisotropy_clamp = target_clamp;

    for (idx, mut vis) in gpu_vfx.iter_mut().enumerate() {
        let show = match applied_gfx.effects_quality {
            QualityLevelWithOff::Off => false,
            QualityLevelWithOff::Low => idx % 2 == 0,
            QualityLevelWithOff::Medium | QualityLevelWithOff::High => true,
        };
        set_vis_if_changed(&mut vis, show);
    }
    #[cfg(feature = "vfx-hanabi")]
    {
        let show = matches!(applied_gfx.effects_quality, QualityLevelWithOff::Medium | QualityLevelWithOff::High);
        for mut vis in &mut hanabi_vfx {
            set_vis_if_changed(&mut vis, show);
        }
    }
}

#[cfg(feature = "gpu-runtime")]
fn sync_hatch_limit(
    settings: Res<PlayerSettingsState>,
    runtime: Option<NonSendMut<crate::bevy_shell::ProductionGpuBrainRuntimeResource>>,
) {
    if let Some(mut runtime) = runtime {
        runtime.runtime.set_island_hatch_limit(settings.applied.gameplay.island_hatch_limit);
    }
}

pub(super) fn sync_applied_ui_settings(
    settings: Res<PlayerSettingsState>,
    ux: Option<ResMut<Fvr05ProductionUxStateResource>>,
    mut previous: Local<Option<(ProductionFrontendProfileId, &'static str, bool)>>,
) {
    let Some(mut ux) = ux else {
        *previous = None;
        return;
    };
    let applied = &settings.applied;
    let current = (
        applied.graphics.world_scale_profile,
        applied.gameplay.default_camera_mode.runtime_label(),
        applied.gameplay.pause_on_focus_loss,
    );
    if *previous == Some(current) && !ux.is_added() {
        return;
    }
    *previous = Some(current);
    let (profile, camera, pause) = current;
    if ux.settings.preferred_profile_for_next_launch != profile
        || ux.settings.camera_mode != camera
        || ux.settings.pause_on_focus_loss != pause
    {
        ux.settings.preferred_profile_for_next_launch = profile;
        ux.settings.camera_mode = camera.to_owned();
        ux.settings.pause_on_focus_loss = pause;
        if !settings.dry_run {
            ux.persist_ui_settings();
        }
    }
}

fn configure_gamepad_filters(
    settings: Res<PlayerSettingsState>,
    mut gamepads: Query<&mut GamepadSettings, With<Gamepad>>,
) {
    use bevy::input::gamepad::GamepadAxis::*;
    if gamepads.is_empty() {
        return;
    }
    let press = (f32::from(settings.live_preview().controller.trigger_deadzone.min(50)) / 100.0).max(0.002);
    let trigger = ButtonSettings::new(press, press * 0.5).expect("bounded trigger thresholds");
    let raw = ButtonAxisSettings { low: 0.0, high: 1.0, threshold: f32::EPSILON };
    let stick = AxisSettings::new(-1.0, 0.0, 0.0, 1.0, f32::EPSILON).expect("full stick range");
    for mut pad in &mut gamepads {
        for axis in [LeftStickX, LeftStickY, RightStickX, RightStickY] {
            if pad.axis_settings.get(&axis) != Some(&stick) {
                pad.axis_settings.insert(axis, stick.clone());
            }
        }
        for button in [GamepadButton::LeftTrigger2, GamepadButton::RightTrigger2] {
            if pad.button_settings.get(&button) != Some(&trigger) {
                pad.button_settings.insert(button, trigger.clone());
            }
            let cur = pad.get_button_axis_settings(button);
            if (cur.low, cur.high, cur.threshold) != (raw.low, raw.high, raw.threshold) {
                pad.button_axis_settings.insert(button, raw.clone());
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sync_gamepad_settings_and_input(
    mut settings: ResMut<PlayerSettingsState>,
    mut world_input: ResMut<GamepadWorldInput>,
    keyboard: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    motion: Option<Res<bevy::input::mouse::AccumulatedMouseMotion>>,
    scroll: Option<Res<bevy::input::mouse::AccumulatedMouseScroll>>,
    menu: Option<Res<menu::MenuState>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    #[cfg(feature = "gpu-runtime")] conversation: Option<Res<ProductionConversationLineageUiState>>,
    gamepads: Query<(Entity, &Gamepad)>,
    mut rumble_writer: MessageWriter<GamepadRumbleRequest>,
) {
    world_input.pan = Vec2::ZERO;
    world_input.zoom_delta = 0.0;
    world_input.just_pressed.clear();
    world_input.quick_pet_gamepad = None;

    if gamepads.is_empty() {
        settings.active_input = ActiveInputKind::KeyboardMouse;
        settings.vendor_detected = false;
        settings.detected_vendor_style = ControllerPromptStyle::Xbox;
        if !settings.test_rumble_requested {
            return;
        }
    }

    let focused = windows.iter().all(|w| w.focused);
    let desktop_input = keyboard.get_just_pressed().next().is_some()
        || mouse.get_just_pressed().next().is_some()
        || scroll.is_some_and(|s| s.delta != Vec2::ZERO)
        || motion.is_some_and(|m| m.delta.length_squared() > 0.0);
    if focused && desktop_input {
        settings.active_input = ActiveInputKind::KeyboardMouse;
    }

    let trigger_test = std::mem::take(&mut settings.test_rumble_requested);
    let settings = &mut *settings;
    let ctrl = &settings.draft.controller;
    let left_in = (f32::from(ctrl.left_deadzone_inner.min(40)) / 100.0).clamp(0.0, 0.45);
    let left_out = (f32::from(ctrl.left_deadzone_outer.clamp(70, 100)) / 100.0).clamp(0.55, 1.0);
    let right_in = (f32::from(ctrl.right_deadzone_inner.min(40)) / 100.0).clamp(0.0, 0.45);
    let right_out = (f32::from(ctrl.right_deadzone_outer.clamp(70, 100)) / 100.0).clamp(0.55, 1.0);

    #[cfg(feature = "gpu-runtime")]
    let conv_blocked = conversation.as_deref().is_some_and(|c| c.captures_menu_input());
    #[cfg(not(feature = "gpu-runtime"))]
    let conv_blocked = false;
    let ui_blocked = menu.as_deref().is_some_and(menu::captures_input_state) || conv_blocked || !focused;

    let mut triggered_rumble = false;
    for (entity, pad) in &gamepads {
        let (ls, rs) = (pad.left_stick(), pad.right_stick());
        let pad_active = focused
            && !desktop_input
            && (ls.abs().max_element() > left_in.max(0.20)
                || rs.abs().max_element() > right_in.max(0.20)
                || pad.get_just_pressed().next().is_some());
        if pad_active {
            settings.active_input = ActiveInputKind::Gamepad;
        }
        if let Some(vid) = pad.vendor_id() {
            if pad_active || !settings.vendor_detected {
                settings.detected_vendor_style = match vid {
                    0x054C => ControllerPromptStyle::PlayStation,
                    0x057E => ControllerPromptStyle::NintendoSwitch,
                    0x045E | 0x0E6F | 0x24C6 | 0x2DC8 => ControllerPromptStyle::Xbox,
                    _ => ControllerPromptStyle::Generic,
                };
                settings.vendor_detected = true;
            }
        }
        if trigger_test && ctrl.vibration_enabled {
            let s = f32::from(ctrl.vibration_intensity.min(100)) / 100.0;
            rumble_writer.write(GamepadRumbleRequest::Add {
                gamepad: entity,
                duration: Duration::from_millis(240),
                intensity: GamepadRumbleIntensity {
                    strong_motor: (s * 0.7).clamp(0.0, 1.0),
                    weak_motor: (s * 0.85).clamp(0.0, 1.0),
                },
            });
            triggered_rumble = true;
        }
        if ui_blocked {
            continue;
        }

        let swap = ctrl.effective_swap_sticks();
        let (pan_raw, zoom_raw) = if swap { (rs, ls.y) } else { (ls, rs.y) };
        let ((p_in, p_out), (z_in, z_out)) = if swap {
            ((right_in, right_out), (left_in, left_out))
        } else {
            ((left_in, left_out), (right_in, right_out))
        };
        let (sx, sy) = (f32::from(ctrl.stick_sensitivity_x) / 100.0, f32::from(ctrl.stick_sensitivity_y) / 100.0);
        let sign = |inv: bool| if inv { -1.0 } else { 1.0 };
        world_input.pan.x += ctrl.response_curve.shape_axis(pan_raw.x, p_in, p_out) * sx * sign(ctrl.invert_stick_x);
        world_input.pan.y += ctrl.response_curve.shape_axis(pan_raw.y, p_in, p_out) * sy * sign(ctrl.invert_stick_y);
        world_input.zoom_delta += ctrl.response_curve.shape_axis(zoom_raw, z_in, z_out) * sy * sign(ctrl.invert_zoom);

        for action in [
            GamepadAction::PlayPause,
            GamepadAction::NextCreature,
            GamepadAction::PrevCreature,
            GamepadAction::UrgentCreature,
            GamepadAction::FollowToggle,
            GamepadAction::ResetView,
            GamepadAction::QuickPet,
        ] {
            if ctrl.button_for(action).is_some_and(|b| pad.just_pressed(bindable_to_gamepad_button(b)))
                && !world_input.just_pressed.contains(&action)
            {
                world_input.just_pressed.push(action);
                if matches!(action, GamepadAction::QuickPet) {
                    world_input.quick_pet_gamepad = Some(entity);
                }
            }
        }
    }

    if trigger_test && !triggered_rumble {
        settings.status_notice = Some(if ctrl.vibration_enabled {
            "No gamepad connected to test vibration".to_string()
        } else {
            "Enable Vibration first to test haptics".to_string()
        });
    }
}

fn advance_auto_save_clock(
    time: Res<Time<bevy::time::Real>>,
    mut settings: ResMut<PlayerSettingsState>,
    menu: Option<Res<menu::MenuState>>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
) {
    if settings.dry_run {
        return;
    }
    let Some(interval) = settings.applied.gameplay.auto_save.interval_seconds() else {
        settings.auto_save_elapsed_secs = 0.0;
        return;
    };
    if ux.as_deref().is_some_and(|u| u.settings.paused) || menu.as_deref().is_some_and(menu::is_open) {
        return;
    }
    settings.auto_save_elapsed_secs = (settings.auto_save_elapsed_secs + time.delta_secs()).min(interval);
}

fn queue_due_auto_save(
    mut settings: ResMut<PlayerSettingsState>,
    mut menu: ResMut<menu::MenuState>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
) {
    let Some(interval) = settings.applied.gameplay.auto_save.interval_seconds() else { return };
    if settings.dry_run || settings.auto_save_elapsed_secs < interval {
        return;
    }
    if menu.pending == Some(menu::Action::Save) {
        settings.auto_save_elapsed_secs = 0.0;
        return;
    }
    if menu.pending.is_some()
        || menu::is_open(&menu)
        || menu::is_captured(&menu)
        || ux.is_some_and(|u| u.settings.paused)
    {
        return;
    }
    menu.pending = Some(menu::Action::Save);
    settings.auto_save_elapsed_secs = 0.0;
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn sync_brightness_fallback_and_vignette_overlays(
    settings: Res<PlayerSettingsState>,
    mut ux: Option<ResMut<Fvr05ProductionUxStateResource>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut ui_scale: Option<ResMut<UiScale>>,
    mut brightness_fallback: Query<
        (&mut BackgroundColor, &mut Visibility),
        (
            With<BrightnessFallbackOverlay>,
            Without<VignetteOverlay>,
            Without<PerfOverlayRoot>,
            Without<SubtitleBannerRoot>,
            Without<UrgentCaptionRoot>,
        ),
    >,
    mut vignette: Query<&mut Visibility, (With<VignetteOverlay>, Without<BrightnessFallbackOverlay>)>,
) {
    let live = settings.live_preview();
    if let Some(ref mut ux_res) = ux {
        let bus = |vol: u8, muted: bool| if muted { 0.0 } else { f32::from(vol.min(100)) / 100.0 };
        let prefs = &mut ux_res.settings.preferences;
        prefs.volumes = [
            bus(live.audio.master_volume, live.audio.master_muted),
            bus(live.audio.ambient_volume, live.audio.ambient_muted),
            bus(live.audio.voice_volume, live.audio.voice_muted),
            bus(live.audio.sfx_volume, live.audio.sfx_muted),
        ];
        prefs.mute_on_unfocus = live.audio.mute_when_unfocused;
        prefs.high_contrast = live.accessibility.high_contrast_mode;
        prefs.reduced_motion = live.accessibility.reduced_motion;
        prefs.captions = live.interface.subtitles_mode != SubtitlesMode::Off || live.accessibility.urgent_need_captions;
    }

    let logical_size = windows.iter().next().map_or(Vec2::new(1280.0, 720.0), |w| Vec2::new(w.width(), w.height()));
    if let Some(ref mut scale) = ui_scale {
        let wanted = safe_ui_scale_for_viewport(logical_size, live.interface.ui_scale_percent);
        if (scale.0 - wanted).abs() > 1e-4 {
            scale.0 = wanted;
        }
    }

    let world_cb = live.accessibility.colorblind_scope == ColorblindScope::WorldAndUi
        && live.accessibility.colorblind_mode != ColorblindMode::Off
        && live.accessibility.colorblind_intensity_percent > 0;
    let needs_fallback = settings.applied.graphics.tonemapping == TonemappingMode::None
        && (live.display.brightness_percent != 50 || world_cb);
    let fallback_color = if needs_fallback {
        let b = (f32::from(live.display.brightness_percent.min(100)) - 50.0) / 50.0;
        let mut color = if b < 0.0 {
            Color::srgba(0.0, 0.0, 0.0, (-b * 0.55).clamp(0.0, 0.55))
        } else {
            Color::srgba(1.0, 1.0, 1.0, (b * 0.28).clamp(0.0, 0.28))
        };
        if world_cb {
            let amt = f32::from(live.accessibility.colorblind_intensity_percent.min(100)) / 100.0;
            let shifted = transform_color_rgb([0.55, 0.50, 0.45], live.accessibility.colorblind_mode, amt);
            let alpha = (color.to_srgba().alpha + amt * 0.14).clamp(0.0, 0.62);
            color = Color::srgba(shifted[0], shifted[1], shifted[2], alpha);
        }
        color
    } else {
        Color::NONE
    };
    for (mut bg, mut vis) in &mut brightness_fallback {
        set_vis_if_changed(&mut vis, needs_fallback);
        bg.set_if_neq(BackgroundColor(fallback_color));
    }
    for mut vis in &mut vignette {
        set_vis_if_changed(&mut vis, live.graphics.vignette);
    }
}

#[derive(bevy::ecs::system::SystemParam)]
struct CaptionNavigation<'w> {
    hud: Option<Res<'w, status_hud::HudInput>>,
    dock: Option<Res<'w, super::care_dock::State>>,
    ux: Option<Res<'w, Fvr05ProductionUxStateResource>>,
    keys: Option<Res<'w, ButtonInput<KeyCode>>>,
    menu: Option<Res<'w, menu::MenuState>>,
    #[cfg(feature = "gpu-runtime")]
    conversation: Option<Res<'w, ProductionConversationLineageUiState>>,
    #[cfg(feature = "production-voxel-frontend")]
    kiln: Option<Res<'w, super::hearthling::ferracotta::kiln::Kiln>>,
    #[cfg(feature = "production-voxel-frontend")]
    studio: Option<Res<'w, bevy_ferracotta::StudioSession>>,
    #[cfg(feature = "production-voxel-frontend")]
    shaper: Option<Res<'w, super::shaper::Tray>>,
}

impl CaptionNavigation<'_> {
    fn shortcut(self, settings: &PlayerSettings) -> Option<BindableKey> {
        #[cfg(feature = "gpu-runtime")]
        if self.conversation.is_some_and(|c| c.blocks_world_shortcuts()) {
            return None;
        }
        #[cfg(feature = "production-voxel-frontend")]
        if self.kiln.is_some_and(|k| k.active())
            || self.studio.is_some_and(|s| s.is_open())
            || self.shaper.is_some_and(|t| t.captured())
        {
            return None;
        }
        self.hud.as_ref()?.urgent?;
        if self.ux.is_some_and(|s| s.debug_mode || s.show_help)
            || self.keys.as_deref().is_some_and(super::ux_input::system_chord)
            || self.dock.as_ref().is_some_and(|d| d.tools_suspended || d.picker_open())
            || !menu::world_input_allowed(self.menu)
            || !status_hud::navigation_input_allowed(self.dock, self.hud)
        {
            return None;
        }
        let slot = settings.kbm.slot_for(GameAction::UrgentCreature);
        slot.primary.or(slot.secondary)
    }
}

fn urgent_caption(
    frame: &super::LiveBrainPresentationFrame,
    target: Option<super::WorldEntityId>,
    shortcut: Option<BindableKey>,
    offscreen: impl Fn(&super::WorldOrganismPresentationRow) -> bool,
) -> Option<String> {
    let urgent = target.and_then(|id| {
        let row = frame.organism(id)?;
        let (need, severity) = status_hud::urgent_need(row)?;
        if frame.object(id) != Some(&row.object) || !offscreen(row) {
            return None;
        }
        let reason = match need {
            status_hud::Quantity::Hunger => "needs food",
            status_hud::Quantity::Warmth => "needs warmth",
            status_hud::Quantity::Health if row.biochemistry.homeostasis.drives.pain == severity => "is in pain",
            status_hud::Quantity::Health => "has low health",
            _ => return None,
        };
        Some((row, reason, shortcut))
    });
    // Early advisories never inherit a shortcut to a different (or absent) resident.
    let (row, reason, key) = urgent.or_else(|| {
        frame.organisms().find_map(|row| {
            if row.object.consumed || !row.lifecycle.is_alive() || !offscreen(row) {
                return None;
            }
            let h = &row.biochemistry.homeostasis;
            let reason = if h.drives.hunger >= 0.65 {
                "needs food"
            } else if h.hormones.sleep_pressure >= 0.65 || h.drives.fatigue >= 0.65 {
                "needs rest"
            } else if h.drives.fear >= 0.65 {
                "needs comfort"
            } else if 1.0 - row.biochemistry.body.energy >= 0.65 {
                "needs energy"
            } else {
                return None;
            };
            Some((row, reason, None))
        })
    })?;
    let name = if row.object.label.trim().is_empty() {
        format!("Creature #{}", row.organism_id.0)
    } else {
        row.object.label.clone()
    };
    Some(match key {
        Some(key) => format!("! {name} {reason} (Press {})", key.label()),
        None => format!("! {name} {reason}"),
    })
}

#[cfg(test)]
mod urgent_caption_tests;

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn sync_interface_and_accessibility_overlays(
    settings: Res<PlayerSettingsState>,
    mut readout: Local<performance_overlay::Readout>,
    windows: Query<&Window, With<PrimaryWindow>>,
    diagnostics: Option<Res<DiagnosticsStore>>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    navigation: CaptionNavigation,
    voxel_cameras: Query<(&Camera, &GlobalTransform), With<Fvr03ProductionVoxelCamera>>,
    creature_roots: Query<(&ProductionCreatureAssemblyRoot, &GlobalTransform)>,
    mut perf: Query<
        (&mut Node, &mut Visibility),
        (With<PerfOverlayRoot>, Without<VignetteOverlay>, Without<BrightnessFallbackOverlay>),
    >,
    mut perf_text: Query<&mut Text, (With<PerfOverlayText>, Without<SubtitleBannerText>, Without<UrgentCaptionText>)>,
    mut subtitle_root: Query<
        (&mut Node, &mut BackgroundColor, &mut BorderColor, &mut Visibility),
        (
            With<SubtitleBannerRoot>,
            Without<PerfOverlayRoot>,
            Without<VignetteOverlay>,
            Without<BrightnessFallbackOverlay>,
        ),
    >,
    mut subtitle_text: Query<
        (&mut Text, &mut TextFont, &mut TextColor),
        (With<SubtitleBannerText>, Without<PerfOverlayText>, Without<UrgentCaptionText>),
    >,
    mut urgent_root: Query<
        (&mut Node, &mut Visibility),
        (
            With<UrgentCaptionRoot>,
            Without<PerfOverlayRoot>,
            Without<SubtitleBannerRoot>,
            Without<VignetteOverlay>,
            Without<BrightnessFallbackOverlay>,
        ),
    >,
    mut urgent_text: Query<&mut Text, (With<UrgentCaptionText>, Without<PerfOverlayText>, Without<SubtitleBannerText>)>,
) {
    let live = settings.live_preview();
    let logical_size = windows.iter().next().map_or(Vec2::new(1280.0, 720.0), |w| Vec2::new(w.width(), w.height()));
    let menu_open = navigation.menu.as_deref().is_some_and(menu::is_open);

    let margin = ((100.0 - f32::from(live.display.safe_area_percent.clamp(85, 100))) * 0.5) * 0.01;
    let (pad_x, pad_y) = ((logical_size.x * margin).clamp(8.0, 96.0), (logical_size.y * margin).clamp(8.0, 64.0));

    let perf_mode = live.interface.performance_overlay;
    let show_perf = perf_mode != PerformanceOverlayMode::Off;
    for (mut node, mut vis) in &mut perf {
        set_vis_if_changed(&mut vis, show_perf);
        if !show_perf {
            continue;
        }
        let pos = match live.interface.overlay_position {
            OverlayCorner::TopLeft => (Val::Px(pad_x), Val::Auto, Val::Px(pad_y), Val::Auto),
            OverlayCorner::TopRight => (Val::Auto, Val::Px(pad_x), Val::Px(pad_y), Val::Auto),
            OverlayCorner::BottomLeft => (Val::Px(pad_x), Val::Auto, Val::Auto, Val::Px(pad_y)),
            OverlayCorner::BottomRight => (Val::Auto, Val::Px(pad_x), Val::Auto, Val::Px(pad_y)),
        };
        if (node.left, node.right, node.top, node.bottom) != pos {
            (node.left, node.right, node.top, node.bottom) = pos;
        }
    }
    if readout.refresh_due(perf_mode, std::time::Instant::now()) {
        let diag = |id| diagnostics.as_deref().and_then(|d| d.get(id)).and_then(|d| d.smoothed()).unwrap_or(0.0);
        let (fps, frame_ms) = (diag(&FrameTimeDiagnosticsPlugin::FPS), diag(&FrameTimeDiagnosticsPlugin::FRAME_TIME));
        let text_str = match perf_mode {
            PerformanceOverlayMode::Off => String::new(),
            PerformanceOverlayMode::FpsOnly => format!("{fps:.0} FPS"),
            PerformanceOverlayMode::Detailed => {
                let usage = readout.process_usage(diagnostics.as_deref());
                let tick = frame.as_deref().map_or(0, |f| f.current.authoritative_world_tick.raw());
                let gpu = settings.adapter_name.as_deref().unwrap_or("GPU");
                format!("{fps:.0} FPS | {frame_ms:.1} ms | {usage} | Tick {tick} | {gpu}")
            }
        };
        for mut text in &mut perf_text {
            set_text_if_changed(&mut text, &text_str);
        }
    }

    #[cfg(feature = "gpu-runtime")]
    let subtitle_payload = if !menu_open && live.interface.subtitles_mode != SubtitlesMode::Off {
        navigation
            .conversation
            .as_deref()
            .and_then(|c| c.active_subtitle_receipt())
            .map(|(speaker, r)| {
                let prefix = if live.interface.subtitle_speaker_names {
                    let name = speaker
                        .and_then(|id| {
                            frame.as_deref().and_then(|f| {
                                f.current.organisms().find(|o| o.organism_id == id).map(|o| o.object.label.as_str())
                            })
                        })
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or("Creature");
                    format!("{name}: ")
                } else {
                    String::new()
                };
                match live.interface.subtitles_mode {
                    SubtitlesMode::Off => String::new(),
                    SubtitlesMode::SpeechOnly => format!("{prefix}{}", r.literal_text),
                    SubtitlesMode::FullWithTranslation if r.rendered_text.trim().is_empty() => {
                        format!("{prefix}{}", r.literal_text)
                    }
                    SubtitlesMode::FullWithTranslation => {
                        format!("{prefix}{} — \"{}\"", r.literal_text, r.rendered_text)
                    }
                }
            })
            .filter(|s| !s.trim().is_empty())
    } else {
        None
    };
    #[cfg(not(feature = "gpu-runtime"))]
    let subtitle_payload: Option<String> = None;

    let bg_alpha = f32::from(live.interface.subtitle_bg_opacity_percent.min(100)) / 100.0;
    let shifted = transform_color_rgb(
        live.interface.subtitle_text_color.rgb(),
        live.accessibility.colorblind_mode,
        f32::from(live.accessibility.colorblind_intensity_percent.min(100)) / 100.0,
    );
    let hc = live.accessibility.high_contrast_mode;
    let sub_color = if hc { Color::WHITE } else { Color::srgb(shifted[0], shifted[1], shifted[2]) };
    let sub_bg =
        if hc { Color::srgba(0.0, 0.0, 0.0, bg_alpha.max(0.85)) } else { Color::srgba(0.05, 0.08, 0.07, bg_alpha) };
    let sub_font_size = live.interface.subtitle_text_size.font_px() * live.accessibility.ui_text_size.scale();

    for (mut node, mut bg, mut border, mut vis) in &mut subtitle_root {
        set_vis_if_changed(&mut vis, subtitle_payload.is_some());
        if subtitle_payload.is_none() {
            continue;
        }
        let bottom = Val::Px((pad_y + 82.0).max(86.0));
        if node.bottom != bottom {
            node.bottom = bottom;
        }
        bg.set_if_neq(BackgroundColor(sub_bg));
        border.set_if_neq(BorderColor::all(if hc { Color::WHITE } else { Color::srgba(0.75, 0.72, 0.62, 0.45) }));
    }
    if let Some(msg) = subtitle_payload {
        for (mut text, mut font, mut color) in &mut subtitle_text {
            set_text_if_changed(&mut text, &msg);
            if font.font_size != bevy::text::FontSize::Px(sub_font_size) {
                font.font_size = bevy::text::FontSize::Px(sub_font_size);
            }
            color.set_if_neq(TextColor(sub_color));
        }
    }

    let urgent_msg = if !menu_open && live.accessibility.urgent_need_captions {
        frame.as_deref().and_then(|f| {
            let cam_info =
                voxel_cameras.iter().next().and_then(|(c, tf)| c.logical_viewport_rect().map(|r| (c, tf, r)));
            let target = navigation.hud.as_ref().and_then(|h| h.urgent);
            let shortcut =
                cam_info.filter(|_| windows.iter().all(|w| w.focused)).and_then(|_| navigation.shortcut(live));
            urgent_caption(&f.current, target, shortcut, |row| {
                let Some((cam, cam_tf, rect)) = cam_info else { return true };
                let pos = creature_roots
                    .iter()
                    .find_map(|(r, tf)| {
                        (r.stable_id == row.world_entity_id && r.organism_id == row.organism_id)
                            .then(|| tf.translation())
                    })
                    .unwrap_or_else(|| Vec3::new(row.object.position.x, row.object.position.y, row.object.position.z));
                !cam.world_to_viewport(cam_tf, pos).is_ok_and(|vp| rect.contains(vp))
            })
        })
    } else {
        None
    };

    for (mut node, mut vis) in &mut urgent_root {
        set_vis_if_changed(&mut vis, urgent_msg.is_some());
        let top = Val::Px(pad_y + 46.0);
        if urgent_msg.is_some() && node.top != top {
            node.top = top;
        }
    }
    if let Some(msg) = urgent_msg {
        for mut text in &mut urgent_text {
            set_text_if_changed(&mut text, &msg);
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::fs;

    pub(in crate::production_voxel_renderer) fn test_state(dir: &std::path::Path) -> PlayerSettingsState {
        let mut s = PlayerSettingsState {
            path: dir.join("config/player_settings.json"),
            applied: PlayerSettings::default(),
            draft: PlayerSettings::default(),
            hardware_preset: GraphicsPreset::High,
            default_profile: ProductionFrontendProfileId::MinSpecComfort1080p,
            launch_profile: ProductionFrontendProfileId::MinSpecComfort1080p,
            recovery_notice: None,
            status_notice: None,
            save_error_notice: None,
            pending_display_revert: None,
            restart_required_pending: false,
            active_input: ActiveInputKind::KeyboardMouse,
            detected_vendor_style: ControllerPromptStyle::Xbox,
            vendor_detected: false,
            monitors: vec![],
            detected_monitors_validated: false,
            dirty_display_apply: false,
            dirty_graphics_apply: false,
            auto_save_elapsed_secs: 0.0,
            record_performance: false,
            dry_run: false,
            adapter_name: None,
            backend_api: None,
            test_rumble_requested: false,
        };
        s.applied.display.resolution = (1920, 1080);
        s.draft = s.applied.clone();
        s
    }

    fn refresh_fixture() -> (DetectedMonitorInfo, DisplaySettings) {
        let physical_size = UVec2::new(1920, 1080);
        (
            DetectedMonitorInfo {
                entity: Entity::PLACEHOLDER,
                name: "Display".into(),
                is_primary: true,
                physical_position: IVec2::ZERO,
                physical_size,
                native_refresh_hz: Some(60),
                video_modes: vec![(1920, 1080, 60), (1920, 1080, 120)],
                raw_video_modes: [119_880, 59_940]
                    .map(|refresh_rate_millihertz| VideoMode { physical_size, bit_depth: 24, refresh_rate_millihertz })
                    .to_vec(),
            },
            DisplaySettings {
                display_mode: DisplayMode::ExclusiveFullscreen,
                resolution: (1920, 1080),
                refresh_rate_hz: None,
                ..Default::default()
            },
        )
    }

    #[test]
    fn sampler_updates_ui_scale_and_tonemap_none_fallback() {
        use bevy::render::render_resource::TextureFormat;
        let mut images = Assets::<Image>::default();
        let mut tex = Image::new_target_texture(8, 8, TextureFormat::Rgba8UnormSrgb, None);
        tex.sampler = ImageSampler::linear();
        let _portrait = images.add(tex.clone());
        tex.texture_descriptor.usage.remove(TextureUsages::RENDER_ATTACHMENT);
        let material = images.add(tex.clone());
        tex.sampler = ImageSampler::nearest();
        let _mask = images.add(tex);
        let updates = sampler_updates(&images, 8);
        assert_eq!(updates.len(), 1);
        assert_eq!(updates[0].0, material.id());
        images.get_mut(updates[0].0).unwrap().sampler = ImageSampler::Descriptor(updates[0].1.clone());
        assert!(sampler_updates(&images, 8).is_empty());

        assert_eq!(safe_ui_scale_for_viewport(Vec2::new(320.0, 240.0), 150), 1.0);
        assert!((safe_ui_scale_for_viewport(Vec2::new(1280.0, 720.0), 125) - 1.25).abs() < 1e-5);
        let zero = transform_color_rgb([0.37, 0.61, 0.29], ColorblindMode::Deuteranopia, 0.0);
        assert!((zero[0] - 0.37).abs() < 1e-6 && (zero[1] - 0.61).abs() < 1e-6);

        let dir = std::env::temp_dir().join(format!("alife-settings-rt-fb-{}", std::process::id()));
        let mut state = test_state(&dir);
        state.applied.graphics.tonemapping = TonemappingMode::None;
        state.draft.display.brightness_percent = 20;
        let mut app = App::new();
        app.insert_resource(state)
            .add_systems(Startup, spawn_settings_overlays)
            .add_systems(Update, sync_brightness_fallback_and_vignette_overlays);
        app.update();
        assert_eq!(
            *app.world_mut()
                .query_filtered::<&Visibility, With<BrightnessFallbackOverlay>>()
                .single(app.world())
                .unwrap(),
            Visibility::Visible
        );
        app.world_mut().resource_mut::<PlayerSettingsState>().draft.display.brightness_percent = 50;
        app.update();
        assert_eq!(
            *app.world_mut()
                .query_filtered::<&Visibility, With<BrightnessFallbackOverlay>>()
                .single(app.world())
                .unwrap(),
            Visibility::Hidden
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn refresh_selection_exclusive_validation_and_half_rate_cap() {
        let (mut monitor, mut display) = refresh_fixture();
        assert_eq!(selected_video_mode(&monitor, &display).unwrap().refresh_rate_millihertz, 59_940);
        display.refresh_rate_hz = Some(119);
        assert_eq!(selected_video_mode(&monitor, &display).unwrap().refresh_rate_millihertz, 119_880);
        display.refresh_rate_hz = Some(120);
        assert_eq!(half_rate_cap(&display, Some(&monitor)), 60);
        display.display_mode = DisplayMode::BorderlessWindowed;
        assert_eq!(half_rate_cap(&display, Some(&monitor)), 30);

        let dir = std::env::temp_dir().join(format!("alife-settings-excl-{}", std::process::id()));
        let mut state = test_state(&dir);
        monitor.video_modes.push((1280, 720, 60));
        display.display_mode = DisplayMode::ExclusiveFullscreen;
        display.resolution = (1280, 720);
        display.refresh_rate_hz = Some(120);
        state.monitors.push(monitor);
        state.draft.display = display.clone();
        assert!(state.apply_draft().unwrap());
        assert_eq!(state.applied.display.refresh_rate_hz, None);
        state.confirm_display_changes().unwrap();
        let saved: PlayerSettings = serde_json::from_slice(&fs::read(&state.path).unwrap()).unwrap();
        assert_eq!((saved.display.resolution, saved.display.refresh_rate_hz), ((1280, 720), None));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn monitor_cache_tracks_changes_and_hotswap_recovers_safely() {
        let (fixture, _) = refresh_fixture();
        let mut app = App::new();
        let mut settings = test_state(std::path::Path::new("."));
        settings.applied.display.monitor_name = Some("TV".into());
        settings.draft = settings.applied.clone();
        app.insert_resource(settings).add_systems(Update, sync_detected_monitors);

        let make_mon = |name: &str, w: u32, h: u32, modes: Vec<VideoMode>| Monitor {
            name: Some(name.into()),
            physical_width: w,
            physical_height: h,
            physical_position: IVec2::ZERO,
            scale_factor: 1.0,
            refresh_rate_millihertz: Some(60_000),
            video_modes: modes,
        };
        let id = app.world_mut().spawn((make_mon("TV", 1920, 1080, fixture.raw_video_modes), PrimaryMonitor)).id();
        app.update();
        app.world_mut().get_mut::<Monitor>(id).unwrap().refresh_rate_millihertz = Some(120_000);
        app.update();
        assert_eq!(app.world().resource::<PlayerSettingsState>().monitors[0].native_refresh_hz, Some(120));

        {
            let mut st = app.world_mut().resource_mut::<PlayerSettingsState>();
            st.pending_display_revert =
                Some(PendingDisplayRevert { previous: st.applied.display.clone(), remaining_secs: 8.0 });
            st.applied.display.display_mode = DisplayMode::ExclusiveFullscreen;
            st.draft.audio.master_volume = 24;
            st.dirty_display_apply = false;
        }
        app.world_mut().despawn(id);
        app.update();
        let new_id = app.world_mut().spawn((make_mon("Desk", 1280, 720, vec![]), PrimaryMonitor)).id();
        app.update();
        let st = app.world().resource::<PlayerSettingsState>();
        assert_eq!(st.selected_monitor().unwrap().entity, new_id);
        assert!(st.pending_display_revert.is_none() && st.dirty_display_apply);
        assert_eq!(
            (st.applied.display.monitor_name.as_deref(), st.applied.display.resolution, st.draft.audio.master_volume),
            (None, (1280, 720), 24)
        );
    }

    #[test]
    fn autosave_counts_render_frames_and_waits_for_free_world_update() {
        use crate::player_settings::AutoSaveFrequency;
        let mut app = App::new();
        let mut settings = test_state(std::path::Path::new("."));
        settings.applied.gameplay.auto_save = AutoSaveFrequency::Every5Min;
        settings.draft.gameplay.auto_save = AutoSaveFrequency::Off;
        app.insert_resource(settings)
            .init_resource::<Time<bevy::time::Real>>()
            .init_resource::<menu::MenuState>()
            .add_systems(PostUpdate, advance_auto_save_clock)
            .add_systems(Update, queue_due_auto_save);
        let w = app.world_mut();
        let render = |world: &mut World, secs| {
            world.resource_mut::<Time<bevy::time::Real>>().advance_by(Duration::from_secs(secs));
            world.run_schedule(PostUpdate);
        };
        render(w, 299);
        w.run_schedule(Update);
        assert_eq!(w.resource::<menu::MenuState>().pending, None);
        render(w, 1);
        w.resource_mut::<menu::MenuState>().pending = Some(menu::Action::Quit);
        w.run_schedule(Update);
        assert_eq!(w.resource_mut::<menu::MenuState>().pending.take(), Some(menu::Action::Quit));
        w.run_schedule(Update);
        assert_eq!(w.resource_mut::<menu::MenuState>().pending.take(), Some(menu::Action::Save));
        w.resource_mut::<PlayerSettingsState>().applied.gameplay.auto_save = AutoSaveFrequency::Off;
        render(w, 600);
        assert_eq!(w.resource::<PlayerSettingsState>().auto_save_elapsed_secs, 0.0);
    }

    #[test]
    fn gamepad_thresholds_stick_swap_focus_loss_and_prompt_switching() {
        use bevy::input::gamepad::{
            GamepadAxis, RawGamepadAxisChangedEvent, RawGamepadButtonChangedEvent, RawGamepadEvent,
        };
        use bevy::input::mouse::{MouseMotion, MouseScrollUnit, MouseWheel};
        let mut app = App::new();
        let mut settings = test_state(std::path::Path::new("."));
        settings.draft.controller.trigger_deadzone = 2;
        settings.draft.controller.left_deadzone_inner = 0;
        settings.draft.controller.rebind_button(GamepadAction::QuickPet, BindableGamepadButton::LeftTrigger2);
        app.add_plugins(bevy::input::InputPlugin)
            .insert_resource(settings)
            .init_resource::<GamepadWorldInput>()
            .add_systems(
                PreUpdate,
                (
                    configure_gamepad_filters
                        .after(bevy::input::gamepad::gamepad_connection_system)
                        .before(bevy::input::gamepad::gamepad_event_processing_system),
                    sync_gamepad_settings_and_input.after(bevy::input::InputSystems),
                ),
            );
        let win = app.world_mut().spawn((Window::default(), PrimaryWindow)).id();
        let id = app.world_mut().spawn((Gamepad::default(), GamepadSettings::default())).id();

        app.world_mut().write_message(RawGamepadEvent::Button(RawGamepadButtonChangedEvent::new(
            id,
            GamepadButton::LeftTrigger2,
            0.021,
        )));
        app.update();
        assert!(app.world().resource::<GamepadWorldInput>().consumed_action(GamepadAction::QuickPet));
        assert_eq!(app.world().resource::<PlayerSettingsState>().active_input, ActiveInputKind::Gamepad);

        // InputPlugin rebuilds the accumulated deltas from mouse messages each frame.
        app.world_mut().write_message(MouseMotion { delta: Vec2::X });
        app.update();
        assert_eq!(app.world().resource::<PlayerSettingsState>().active_input, ActiveInputKind::KeyboardMouse);

        app.world_mut().write_message(RawGamepadEvent::Axis(RawGamepadAxisChangedEvent::new(
            id,
            GamepadAxis::LeftStickX,
            0.5,
        )));
        app.update();
        assert!(app.world().resource::<GamepadWorldInput>().pan.x > 0.0);
        assert_eq!(app.world().resource::<PlayerSettingsState>().active_input, ActiveInputKind::Gamepad);

        app.world_mut().write_message(MouseWheel {
            phase: bevy::input::touch::TouchPhase::Moved,
            unit: MouseScrollUnit::Line,
            x: 0.0,
            y: 1.0,
            window: win,
        });
        app.update();
        assert_eq!(app.world().resource::<PlayerSettingsState>().active_input, ActiveInputKind::KeyboardMouse);

        app.world_mut().resource_mut::<PlayerSettingsState>().draft.controller.swap_sticks = true;
        app.world_mut().write_message(RawGamepadEvent::Axis(RawGamepadAxisChangedEvent::new(
            id,
            GamepadAxis::RightStickX,
            -0.5,
        )));
        app.update();
        assert!(app.world().resource::<GamepadWorldInput>().pan.x < 0.0);

        app.world_mut().get_mut::<Window>(win).unwrap().focused = false;
        app.update();
        assert_eq!(app.world().resource::<GamepadWorldInput>().pan, Vec2::ZERO);
    }

    #[test]
    fn dirty_apply_15s_revert_and_save_failure_preserve_safe_state() {
        let dir = std::env::temp_dir().join(format!("alife-settings-rt-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let mut state = test_state(&dir);
        state.draft.audio.master_volume = 35;
        assert!(state.is_dirty());
        state.discard_draft();
        assert!(!state.is_dirty() && state.draft.audio.master_volume == 100);

        state.draft.audio.master_volume = 67;
        assert!(!state.apply_draft().unwrap());
        state.draft.display.resolution = (2560, 1440);
        assert!(state.apply_draft().unwrap());
        let (on_disk, _) = PlayerSettings::load_or_recover(
            &state.path,
            None,
            None,
            None,
            ProductionFrontendProfileId::MinSpecComfort1080p,
        );
        assert_eq!((on_disk.display.resolution, on_disk.audio.master_volume), ((1920, 1080), 67));

        state.revert_display_changes();
        assert_eq!(state.applied.display.resolution, (1920, 1080));
        state.draft.display.resolution = (2560, 1440);
        assert!(state.apply_draft().unwrap());
        state.confirm_display_changes().unwrap();
        let (confirmed, _) = PlayerSettings::load_or_recover(
            &state.path,
            None,
            None,
            None,
            ProductionFrontendProfileId::MinSpecComfort1080p,
        );
        assert_eq!(confirmed.display.resolution, (2560, 1440));

        let blocking = dir.join("blocked");
        fs::create_dir_all(&blocking).unwrap();
        state.path = blocking;
        state.draft.audio.master_volume = 42;
        assert!(state.apply_draft().is_err());
        assert_eq!(state.applied.audio.master_volume, 67);
        assert!(state.save_error_notice.is_some());
        let _ = fs::remove_dir_all(&dir);
    }
}
