//! Live runtime application of versioned player settings onto Bevy windowing,
//! camera color grading, shadows/AA/CAS/anisotropy/fog/water/LOD, gamepad input & rumble,
//! frame-rate pacing, auto-save, UI scale, performance telemetry, and subtitle/urgent captions.

use std::path::PathBuf;
use std::time::Duration;

mod frame_limiter;
mod performance_overlay;

use bevy::{
    camera::Viewport,
    core_pipeline::tonemapping::Tonemapping,
    diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin},
    image::{ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    input::gamepad::{
        AxisSettings, ButtonAxisSettings, ButtonSettings, Gamepad, GamepadButton,
        GamepadRumbleIntensity, GamepadRumbleRequest, GamepadSettings,
    },
    light::{DirectionalLightShadowMap, ShadowFilteringMethod},
    picking::Pickable,
    prelude::*,
    render::{
        render_resource::TextureDimension,
        render_resource::TextureUsages,
        view::{ColorGrading, Msaa},
    },
    ui::UiScale,
    window::{
        Monitor, MonitorSelection, PresentMode, PrimaryMonitor, PrimaryWindow, VideoMode,
        VideoModeSelection, Window, WindowMode, WindowPosition,
    },
};
use bevy_anti_alias::{
    contrast_adaptive_sharpening::ContrastAdaptiveSharpening,
    fxaa::Fxaa,
    smaa::{Smaa, SmaaPreset},
};

#[cfg(feature = "gpu-runtime")]
use crate::production_conversation_lineage_ui::ProductionConversationLineageUiState;
#[cfg(feature = "vfx-hanabi")]
use crate::production_voxel_renderer::Fvr07ProductionHanabiVfxEmitter;
use crate::{
    player_settings::{
        auto_detect_graphics_preset, transform_color_rgb, AnisotropicLevel, AntiAliasingMode,
        AspectRatioMode, BindableGamepadButton, BindableKey, ColorblindScope,
        ControllerPromptStyle, DisplayMode, DisplaySettings, FpsLimit, GameAction, GamepadAction,
        GraphicsPreset, PerformanceOverlayMode, PlayerSettings, QualityLevel, QualityLevelWithOff,
        ShadowQuality, SubtitlesMode, TonemappingMode, VSyncMode,
    },
    production_voxel_renderer::{
        island::TerrainSun, menu, sanctuary_ink, Fvr03ProductionVoxelCamera,
        Fvr07ProductionGpuVfxMarker, LiveBrainPresentationFrameResource,
        ProductionCreatureAssemblyRoot, ProductionVoxelPresentationSet,
    },
    Fvr05ProductionUxStateResource, GameAppShellError, ProductionFrontendProfileId,
    ProductionVoxelLaunchSummary,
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
    // Match the bounds checked by DisplaySettings and startup monitor validation.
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
        // Keep arbitrary dimensions for windowed mode and for drivers which
        // do not advertise any usable modes. Otherwise prefer native size.
        if !self
            .exclusive_modes()
            .any(|(w, h, _)| (w, h) == display.resolution)
        {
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
        let hardware_preset = auto_detect_graphics_preset(
            summary.diagnostics.adapter_name.as_deref(),
            summary.diagnostics.adapter_type.as_deref(),
        );
        let applied = summary.player_settings.clone();
        Self {
            path: summary.player_settings_path.clone(),
            draft: applied.clone(),
            applied,
            hardware_preset,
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
            // Match the launch present mode. Otherwise the first settings sync
            // silently reinstates VSync and the unfocused window cap during capture.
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
        self.draft.display.display_mode != self.applied.display.display_mode
            || self.draft.display.monitor_name != self.applied.display.monitor_name
            || self.draft.display.resolution != self.applied.display.resolution
            || self.draft.display.refresh_rate_hz != self.applied.display.refresh_rate_hz
    }

    /// Commits `draft` into `applied` once disk persistence succeeds. If display mode,
    /// monitor, resolution, or refresh rate changed on a live window, starts a 15-second
    /// confirmation timer while keeping the previous display settings on disk until confirmed.
    pub(crate) fn apply_draft(&mut self) -> Result<bool, GameAppShellError> {
        // Two activation sources can arrive in one frame. Only an explicit
        // Keep in the display dialog may replace the last safe mode on disk.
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

        if display_hw_changed && !self.dry_run {
            let mut safe_disk_copy = next_applied.clone();
            safe_disk_copy.display = prev_display.clone();
            if let Err(err) = safe_disk_copy.save_atomic(&self.path) {
                self.save_error_notice = Some(format!("Save failed: {err}"));
                return Err(err);
            }
            self.save_error_notice = None;
            self.applied = next_applied;
            self.restart_required_pending = next_restart_pending;
            self.dirty_display_apply = true;
            self.dirty_graphics_apply |= graphics_changed;
            self.pending_display_revert = Some(PendingDisplayRevert {
                previous: prev_display,
                remaining_secs: DISPLAY_REVERT_TIMEOUT_SECS,
            });
            self.status_notice = Some("Confirm display changes within 15 seconds".to_string());
            Ok(true)
        } else {
            if let Err(err) = next_applied.save_atomic(&self.path) {
                self.save_error_notice = Some(format!("Save failed: {err}"));
                return Err(err);
            }
            self.save_error_notice = None;
            self.applied = next_applied;
            self.restart_required_pending = next_restart_pending;
            // Leave a manually moved or resized window alone on unrelated
            // saves. Startup and pending hardware work still take priority.
            self.dirty_display_apply |= display_hw_changed;
            self.dirty_graphics_apply |= graphics_changed;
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
            // apply_draft already persisted this safe mode. Reverting must
            // work even if the settings file is now locked or read-only.
            self.status_notice = Some("Reverted unconfirmed display changes".to_string());
        }
    }

    pub(crate) fn discard_draft(&mut self) {
        self.save_error_notice = None;
        self.draft = self.applied.clone();
        // Live previews read the draft each frame. Hardware changes and
        // applied-only graphics settings never ran for this discarded draft.
        self.status_notice = Some("Discarded unapplied changes".to_string());
    }

    pub(crate) fn action_pressed(
        &self,
        keyboard: &ButtonInput<KeyCode>,
        action: GameAction,
    ) -> bool {
        let slot = self.draft.kbm.slot_for(action);
        [slot.primary, slot.secondary]
            .into_iter()
            .flatten()
            .any(|key| keyboard.pressed(bindable_to_keycode(key)))
    }

    pub(crate) fn action_just_pressed(
        &self,
        keyboard: &ButtonInput<KeyCode>,
        action: GameAction,
    ) -> bool {
        let slot = self.draft.kbm.slot_for(action);
        [slot.primary, slot.secondary]
            .into_iter()
            .flatten()
            .any(|key| keyboard.just_pressed(bindable_to_keycode(key)))
    }

    pub(crate) fn first_key_label(&self, action: GameAction) -> &'static str {
        let slot = self.draft.kbm.slot_for(action);
        slot.primary
            .or(slot.secondary)
            .map_or("Unbound", BindableKey::label)
    }

    pub(crate) fn selected_monitor(&self) -> Option<&DetectedMonitorInfo> {
        let saved = self.applied.display.monitor_name.as_deref();
        saved
            .and_then(|name| self.monitors.iter().find(|m| m.name == name))
            .or_else(|| self.monitors.iter().find(|m| m.is_primary))
            .or_else(|| self.monitors.first())
    }

    fn constrain_draft_display(&mut self) {
        if let Some(monitor) = self.draft_selected_monitor() {
            let mut display = self.draft.display.clone();
            monitor.constrain_exclusive_mode(&mut display);
            self.draft.display = display;
        }
    }

    pub(crate) fn draft_selected_monitor(&self) -> Option<&DetectedMonitorInfo> {
        let draft = self.draft.display.monitor_name.as_deref();
        draft
            .and_then(|name| self.monitors.iter().find(|m| m.name == name))
            .or_else(|| self.monitors.iter().find(|m| m.is_primary))
            .or_else(|| self.monitors.first())
    }
}

pub(crate) fn is_action_pressed(
    settings: Option<&PlayerSettingsState>,
    keyboard: &ButtonInput<KeyCode>,
    action: GameAction,
) -> bool {
    if let Some(settings) = settings {
        settings.action_pressed(keyboard, action)
    } else {
        let slot = action.default_slot();
        [slot.primary, slot.secondary]
            .into_iter()
            .flatten()
            .any(|key| keyboard.pressed(bindable_to_keycode(key)))
    }
}

pub(crate) fn is_action_just_pressed(
    settings: Option<&PlayerSettingsState>,
    keyboard: &ButtonInput<KeyCode>,
    action: GameAction,
) -> bool {
    if let Some(settings) = settings {
        settings.action_just_pressed(keyboard, action)
    } else {
        let slot = action.default_slot();
        [slot.primary, slot.secondary]
            .into_iter()
            .flatten()
            .any(|key| keyboard.just_pressed(bindable_to_keycode(key)))
    }
}

pub(crate) fn bindable_to_keycode(key: BindableKey) -> KeyCode {
    match key {
        BindableKey::KeyA => KeyCode::KeyA,
        BindableKey::KeyB => KeyCode::KeyB,
        BindableKey::KeyC => KeyCode::KeyC,
        BindableKey::KeyD => KeyCode::KeyD,
        BindableKey::KeyE => KeyCode::KeyE,
        BindableKey::KeyF => KeyCode::KeyF,
        BindableKey::KeyG => KeyCode::KeyG,
        BindableKey::KeyH => KeyCode::KeyH,
        BindableKey::KeyI => KeyCode::KeyI,
        BindableKey::KeyJ => KeyCode::KeyJ,
        BindableKey::KeyK => KeyCode::KeyK,
        BindableKey::KeyL => KeyCode::KeyL,
        BindableKey::KeyM => KeyCode::KeyM,
        BindableKey::KeyN => KeyCode::KeyN,
        BindableKey::KeyO => KeyCode::KeyO,
        BindableKey::KeyP => KeyCode::KeyP,
        BindableKey::KeyQ => KeyCode::KeyQ,
        BindableKey::KeyR => KeyCode::KeyR,
        BindableKey::KeyS => KeyCode::KeyS,
        BindableKey::KeyT => KeyCode::KeyT,
        BindableKey::KeyU => KeyCode::KeyU,
        BindableKey::KeyV => KeyCode::KeyV,
        BindableKey::KeyW => KeyCode::KeyW,
        BindableKey::KeyX => KeyCode::KeyX,
        BindableKey::KeyY => KeyCode::KeyY,
        BindableKey::KeyZ => KeyCode::KeyZ,
        BindableKey::Digit0 => KeyCode::Digit0,
        BindableKey::Digit1 => KeyCode::Digit1,
        BindableKey::Digit2 => KeyCode::Digit2,
        BindableKey::Digit3 => KeyCode::Digit3,
        BindableKey::Digit4 => KeyCode::Digit4,
        BindableKey::Digit5 => KeyCode::Digit5,
        BindableKey::Digit6 => KeyCode::Digit6,
        BindableKey::Digit7 => KeyCode::Digit7,
        BindableKey::Digit8 => KeyCode::Digit8,
        BindableKey::Digit9 => KeyCode::Digit9,
        BindableKey::ArrowUp => KeyCode::ArrowUp,
        BindableKey::ArrowDown => KeyCode::ArrowDown,
        BindableKey::ArrowLeft => KeyCode::ArrowLeft,
        BindableKey::ArrowRight => KeyCode::ArrowRight,
        BindableKey::Space => KeyCode::Space,
        BindableKey::Enter => KeyCode::Enter,
        BindableKey::NumpadEnter => KeyCode::NumpadEnter,
        BindableKey::Tab => KeyCode::Tab,
        BindableKey::Home => KeyCode::Home,
        BindableKey::End => KeyCode::End,
        BindableKey::PageUp => KeyCode::PageUp,
        BindableKey::PageDown => KeyCode::PageDown,
        BindableKey::Insert => KeyCode::Insert,
        BindableKey::BracketLeft => KeyCode::BracketLeft,
        BindableKey::BracketRight => KeyCode::BracketRight,
        BindableKey::Comma => KeyCode::Comma,
        BindableKey::Period => KeyCode::Period,
        BindableKey::Slash => KeyCode::Slash,
        BindableKey::Semicolon => KeyCode::Semicolon,
        BindableKey::Minus => KeyCode::Minus,
        BindableKey::Equal => KeyCode::Equal,
        BindableKey::F1 => KeyCode::F1,
        BindableKey::F2 => KeyCode::F2,
        BindableKey::F3 => KeyCode::F3,
        BindableKey::F4 => KeyCode::F4,
        BindableKey::F5 => KeyCode::F5,
        BindableKey::F6 => KeyCode::F6,
        BindableKey::F7 => KeyCode::F7,
        BindableKey::F8 => KeyCode::F8,
        BindableKey::F9 => KeyCode::F9,
        BindableKey::F10 => KeyCode::F10,
        BindableKey::F11 => KeyCode::F11,
        BindableKey::F12 => KeyCode::F12,
    }
}

pub(crate) fn keycode_to_bindable(code: KeyCode) -> Option<BindableKey> {
    Some(match code {
        KeyCode::KeyA => BindableKey::KeyA,
        KeyCode::KeyB => BindableKey::KeyB,
        KeyCode::KeyC => BindableKey::KeyC,
        KeyCode::KeyD => BindableKey::KeyD,
        KeyCode::KeyE => BindableKey::KeyE,
        KeyCode::KeyF => BindableKey::KeyF,
        KeyCode::KeyG => BindableKey::KeyG,
        KeyCode::KeyH => BindableKey::KeyH,
        KeyCode::KeyI => BindableKey::KeyI,
        KeyCode::KeyJ => BindableKey::KeyJ,
        KeyCode::KeyK => BindableKey::KeyK,
        KeyCode::KeyL => BindableKey::KeyL,
        KeyCode::KeyM => BindableKey::KeyM,
        KeyCode::KeyN => BindableKey::KeyN,
        KeyCode::KeyO => BindableKey::KeyO,
        KeyCode::KeyP => BindableKey::KeyP,
        KeyCode::KeyQ => BindableKey::KeyQ,
        KeyCode::KeyR => BindableKey::KeyR,
        KeyCode::KeyS => BindableKey::KeyS,
        KeyCode::KeyT => BindableKey::KeyT,
        KeyCode::KeyU => BindableKey::KeyU,
        KeyCode::KeyV => BindableKey::KeyV,
        KeyCode::KeyW => BindableKey::KeyW,
        KeyCode::KeyX => BindableKey::KeyX,
        KeyCode::KeyY => BindableKey::KeyY,
        KeyCode::KeyZ => BindableKey::KeyZ,
        KeyCode::Digit0 => BindableKey::Digit0,
        KeyCode::Digit1 => BindableKey::Digit1,
        KeyCode::Digit2 => BindableKey::Digit2,
        KeyCode::Digit3 => BindableKey::Digit3,
        KeyCode::Digit4 => BindableKey::Digit4,
        KeyCode::Digit5 => BindableKey::Digit5,
        KeyCode::Digit6 => BindableKey::Digit6,
        KeyCode::Digit7 => BindableKey::Digit7,
        KeyCode::Digit8 => BindableKey::Digit8,
        KeyCode::Digit9 => BindableKey::Digit9,
        KeyCode::ArrowUp => BindableKey::ArrowUp,
        KeyCode::ArrowDown => BindableKey::ArrowDown,
        KeyCode::ArrowLeft => BindableKey::ArrowLeft,
        KeyCode::ArrowRight => BindableKey::ArrowRight,
        KeyCode::Space => BindableKey::Space,
        KeyCode::Enter => BindableKey::Enter,
        KeyCode::NumpadEnter => BindableKey::NumpadEnter,
        KeyCode::Tab => BindableKey::Tab,
        KeyCode::Home => BindableKey::Home,
        KeyCode::End => BindableKey::End,
        KeyCode::PageUp => BindableKey::PageUp,
        KeyCode::PageDown => BindableKey::PageDown,
        KeyCode::Insert => BindableKey::Insert,
        KeyCode::BracketLeft => BindableKey::BracketLeft,
        KeyCode::BracketRight => BindableKey::BracketRight,
        KeyCode::Comma => BindableKey::Comma,
        KeyCode::Period => BindableKey::Period,
        KeyCode::Slash => BindableKey::Slash,
        KeyCode::Semicolon => BindableKey::Semicolon,
        KeyCode::Minus => BindableKey::Minus,
        KeyCode::Equal => BindableKey::Equal,
        KeyCode::F1 => BindableKey::F1,
        KeyCode::F2 => BindableKey::F2,
        KeyCode::F3 => BindableKey::F3,
        KeyCode::F4 => BindableKey::F4,
        KeyCode::F5 => BindableKey::F5,
        KeyCode::F6 => BindableKey::F6,
        KeyCode::F7 => BindableKey::F7,
        KeyCode::F8 => BindableKey::F8,
        KeyCode::F9 => BindableKey::F9,
        KeyCode::F10 => BindableKey::F10,
        KeyCode::F11 => BindableKey::F11,
        KeyCode::F12 => BindableKey::F12,
        _ => return None,
    })
}

pub(crate) fn bindable_to_gamepad_button(btn: BindableGamepadButton) -> GamepadButton {
    match btn {
        BindableGamepadButton::South => GamepadButton::South,
        BindableGamepadButton::East => GamepadButton::East,
        BindableGamepadButton::West => GamepadButton::West,
        BindableGamepadButton::North => GamepadButton::North,
        BindableGamepadButton::LeftBumper => GamepadButton::LeftTrigger,
        BindableGamepadButton::RightBumper => GamepadButton::RightTrigger,
        BindableGamepadButton::LeftTrigger2 => GamepadButton::LeftTrigger2,
        BindableGamepadButton::RightTrigger2 => GamepadButton::RightTrigger2,
        BindableGamepadButton::LeftThumb => GamepadButton::LeftThumb,
        BindableGamepadButton::RightThumb => GamepadButton::RightThumb,
        BindableGamepadButton::Select => GamepadButton::Select,
        BindableGamepadButton::Start => GamepadButton::Start,
        BindableGamepadButton::DPadUp => GamepadButton::DPadUp,
        BindableGamepadButton::DPadDown => GamepadButton::DPadDown,
        BindableGamepadButton::DPadLeft => GamepadButton::DPadLeft,
        BindableGamepadButton::DPadRight => GamepadButton::DPadRight,
    }
}

pub(crate) fn gamepad_button_to_bindable(btn: GamepadButton) -> Option<BindableGamepadButton> {
    Some(match btn {
        GamepadButton::South => BindableGamepadButton::South,
        GamepadButton::East => BindableGamepadButton::East,
        GamepadButton::West => BindableGamepadButton::West,
        GamepadButton::North => BindableGamepadButton::North,
        GamepadButton::LeftTrigger => BindableGamepadButton::LeftBumper,
        GamepadButton::RightTrigger => BindableGamepadButton::RightBumper,
        GamepadButton::LeftTrigger2 => BindableGamepadButton::LeftTrigger2,
        GamepadButton::RightTrigger2 => BindableGamepadButton::RightTrigger2,
        GamepadButton::LeftThumb => BindableGamepadButton::LeftThumb,
        GamepadButton::RightThumb => BindableGamepadButton::RightThumb,
        GamepadButton::Select => BindableGamepadButton::Select,
        GamepadButton::Start => BindableGamepadButton::Start,
        GamepadButton::DPadUp => BindableGamepadButton::DPadUp,
        GamepadButton::DPadDown => BindableGamepadButton::DPadDown,
        GamepadButton::DPadLeft => BindableGamepadButton::DPadLeft,
        GamepadButton::DPadRight => BindableGamepadButton::DPadRight,
        _ => return None,
    })
}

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
        // Gamepad edges must be available before the gameplay input readers.
        // PreUpdate still runs when a worker owns the world for several frames.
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
                sync_interface_and_accessibility_overlays,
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

fn spawn_settings_overlays(mut commands: Commands) {
    // 0. Software brightness/tint fallback when Tonemapping::None bypasses HDR ColorGrading
    commands.spawn((
        Name::new("A-Life Brightness Fallback Overlay"),
        BrightnessFallbackOverlay,
        Visibility::Hidden,
        Pickable::IGNORE,
        GlobalZIndex(18),
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(0.0),
            right: Val::Px(0.0),
            top: Val::Px(0.0),
            bottom: Val::Px(0.0),
            ..default()
        },
        BackgroundColor(Color::NONE),
    ));

    // 1. Soft presentation vignette frame (border ring, completely non-interactive)
    commands.spawn((
        Name::new("A-Life Settings Vignette"),
        VignetteOverlay,
        Visibility::Hidden,
        Pickable::IGNORE,
        GlobalZIndex(20),
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(0.0),
            right: Val::Px(0.0),
            top: Val::Px(0.0),
            bottom: Val::Px(0.0),
            border: UiRect::all(Val::Px(28.0)),
            ..default()
        },
        BorderColor::all(Color::srgba(0.03, 0.04, 0.04, 0.36)),
        BackgroundColor(Color::NONE),
    ));

    // 2. Performance telemetry overlay
    commands
        .spawn((
            Name::new("A-Life Performance Overlay"),
            PerfOverlayRoot,
            Visibility::Hidden,
            Pickable::IGNORE,
            GlobalZIndex(92),
            Node {
                position_type: PositionType::Absolute,
                top: Val::Px(12.0),
                right: Val::Px(12.0),
                padding: UiRect::axes(Val::Px(10.0), Val::Px(6.0)),
                border: UiRect::all(Val::Px(1.5)),
                border_radius: BorderRadius::all(Val::Px(8.0)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.07, 0.10, 0.09, 0.84)),
            BorderColor::all(sanctuary_ink::JADE),
        ))
        .with_children(|parent| {
            parent.spawn((
                PerfOverlayText,
                Text::new(""),
                TextFont::from_font_size(12.0),
                TextColor(sanctuary_ink::PORCELAIN),
                Pickable::IGNORE,
            ));
        });

    // 3. Dialogue Subtitle Banner
    commands
        .spawn((
            Name::new("A-Life Dialogue Subtitle Banner"),
            SubtitleBannerRoot,
            Visibility::Hidden,
            Pickable::IGNORE,
            GlobalZIndex(85),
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
            BackgroundColor(Color::srgba(0.06, 0.09, 0.08, 0.60)),
            BorderColor::all(Color::srgba(0.75, 0.72, 0.62, 0.45)),
        ))
        .with_children(|parent| {
            parent.spawn((
                SubtitleBannerText,
                Text::new(""),
                TextFont::from_font_size(15.0),
                TextColor(sanctuary_ink::PORCELAIN),
                Pickable::IGNORE,
            ));
        });

    // 4. Accessibility Off-Screen Urgent Need Caption Pill
    commands
        .spawn((
            Name::new("A-Life Urgent Need Caption"),
            UrgentCaptionRoot,
            Visibility::Hidden,
            Pickable::IGNORE,
            GlobalZIndex(86),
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
            BackgroundColor(Color::srgba(0.24, 0.09, 0.08, 0.90)),
            BorderColor::all(Color::srgb(0.86, 0.34, 0.28)),
        ))
        .with_children(|parent| {
            parent.spawn((
                UrgentCaptionText,
                Text::new(""),
                TextFont::from_font_size(13.0),
                TextColor(Color::srgb(0.99, 0.93, 0.88)),
                Pickable::IGNORE,
            ));
        });
}

fn disambiguate_monitor_names(monitors: &mut [DetectedMonitorInfo]) {
    let mut seen: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for m in monitors.iter_mut() {
        let base = m.name.clone();
        let count = seen.entry(base.clone()).or_insert(0);
        *count += 1;
        if *count > 1 {
            m.name = format!("{base} (#{count})");
        }
    }
}

fn sync_detected_monitors(
    mut settings: ResMut<PlayerSettingsState>,
    monitors: Query<(Entity, Ref<Monitor>, Has<PrimaryMonitor>)>,
) {
    // Avoid cloning and sorting the driver's full video mode list every frame.
    // Primary status is a separate component, and a hot swap can keep the count.
    if (settings.detected_monitors_validated || settings.monitors.is_empty())
        && monitors.iter().len() == settings.monitors.len()
        && settings.monitors.iter().all(|cached| {
            monitors
                .get(cached.entity)
                .is_ok_and(|(_, monitor, primary)| {
                    !monitor.is_changed() && primary == cached.is_primary
                })
        })
    {
        return;
    }
    let mut detected: Vec<DetectedMonitorInfo> = monitors
        .iter()
        .enumerate()
        .map(|(idx, (entity, monitor, primary))| {
            let name = monitor
                .name
                .clone()
                .filter(|n| !n.trim().is_empty())
                .unwrap_or_else(|| format!("Display {}", idx + 1));
            let native_refresh_hz = monitor
                .refresh_rate_millihertz
                .map(|mhz| (mhz + 500) / 1000);
            let mut video_modes: Vec<(u32, u32, u32)> = monitor
                .video_modes
                .iter()
                .map(|m| {
                    (
                        m.physical_size.x,
                        m.physical_size.y,
                        (m.refresh_rate_millihertz + 500) / 1000,
                    )
                })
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
    let old_target = settings.selected_monitor().map(|monitor| monitor.entity);
    settings.monitors = detected;
    if settings.monitors.is_empty() {
        // During a hot swap the replacement can arrive on a later frame.
        settings.detected_monitors_validated = false;
        return;
    }

    let new_target = settings.selected_monitor().map(|monitor| monitor.entity);
    if !settings.detected_monitors_validated || old_target != new_target {
        // A replacement can have the same name but a different Bevy entity.
        settings.dirty_display_apply = true;
        if settings.pending_display_revert.is_some() {
            settings.revert_display_changes();
        }
        settings.detected_monitors_validated = true;
        let summary: Vec<crate::player_settings::MonitorModeSummary> = settings
            .monitors
            .iter()
            .map(|m| {
                (
                    m.name.clone(),
                    (m.physical_size.x, m.physical_size.y),
                    m.video_modes.clone(),
                )
            })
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
        // A secondary display disappeared while it was selected only in
        // the draft. Leave unrelated edits and the live window alone.
        let display = settings.applied.display.clone();
        settings.draft.display.monitor_name = display.monitor_name;
        settings.draft.display.resolution = display.resolution;
        settings.draft.display.refresh_rate_hz = display.refresh_rate_hz;
    }
    // Saved settings may have come from another mode list, including a
    // refresh advertised only at a different resolution on the same panel.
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
    let dt = real_time
        .as_deref()
        .map(Time::delta_secs)
        .unwrap_or(0.0)
        .max(time.delta_secs());
    let timed_out = if let Some(pending) = settings.pending_display_revert.as_mut() {
        pending.remaining_secs = (pending.remaining_secs - dt).max(0.0);
        pending.remaining_secs <= 0.0
    } else {
        false
    };
    if timed_out {
        settings.revert_display_changes();
    }
}

fn selected_video_mode(
    monitor: &DetectedMonitorInfo,
    display: &DisplaySettings,
) -> Option<VideoMode> {
    let size = UVec2::new(display.resolution.0, display.resolution.1);
    let target = display.refresh_rate_hz.or(monitor.native_refresh_hz);
    monitor
        .raw_video_modes
        .iter()
        .filter(|mode| mode.physical_size == size)
        .min_by_key(|mode| {
            let rate = mode.refresh_rate_millihertz;
            // Driver enumeration order is arbitrary. Prefer the desktop rate for Native.
            target.map_or(u32::MAX - rate, |hz| rate.abs_diff(hz.saturating_mul(1000)))
        })
        .copied()
}

fn half_rate_cap(display: &DisplaySettings, monitor: Option<&DetectedMonitorInfo>) -> u32 {
    let desktop = monitor.and_then(|m| m.native_refresh_hz).unwrap_or(60);
    let hz = if display.display_mode == DisplayMode::ExclusiveFullscreen {
        monitor
            .and_then(|m| selected_video_mode(m, display))
            .map_or(desktop, |mode| (mode.refresh_rate_millihertz + 500) / 1000)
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
    #[cfg(feature = "gpu-runtime")] schedule: Option<
        Res<crate::bevy_shell::ProductionGpuBrainTickScheduleResource>,
    >,
) {
    let display = settings.applied.display.clone();
    let max_speed = {
        #[cfg(feature = "gpu-runtime")]
        {
            schedule
                .as_deref()
                .is_some_and(|s| s.run_mode() == crate::ProductionRunMode::MaxSpeed)
        }
        #[cfg(not(feature = "gpu-runtime"))]
        {
            false
        }
    };
    let focused = windows.iter().next().is_none_or(|w| w.focused);
    let menu_open = menu.as_deref().is_some_and(menu::is_open);

    let target_present_mode = if settings.record_performance || (max_speed && focused && !menu_open)
    {
        PresentMode::AutoNoVsync
    } else {
        match display.vsync {
            VSyncMode::Off => PresentMode::AutoNoVsync,
            VSyncMode::On | VSyncMode::HalfRate => PresentMode::Fifo,
            VSyncMode::Adaptive => PresentMode::AutoVsync,
        }
    };

    let selected_monitor = settings.selected_monitor();
    let monitor_sel = selected_monitor.map_or(MonitorSelection::Primary, |m| {
        MonitorSelection::Entity(m.entity)
    });
    let video_mode_sel = selected_monitor
        .filter(|_| {
            display.display_mode == DisplayMode::ExclusiveFullscreen && settings.dirty_display_apply
        })
        .and_then(|m| selected_video_mode(m, &display))
        .map_or(VideoModeSelection::Current, VideoModeSelection::Specific);

    let desired_mode = match display.display_mode {
        DisplayMode::ExclusiveFullscreen => WindowMode::Fullscreen(monitor_sel, video_mode_sel),
        DisplayMode::BorderlessWindowed => WindowMode::BorderlessFullscreen(monitor_sel),
        DisplayMode::Windowed => WindowMode::Windowed,
    };

    if settings.dirty_display_apply || !settings.dry_run {
        for mut window in &mut windows {
            if window.present_mode != target_present_mode {
                window.present_mode = target_present_mode;
            }
            // A hidden review window must never request exclusive fullscreen
            // or replace the capture resolution with the player's monitor size.
            if settings.dirty_display_apply && !settings.dry_run && window.visible {
                if window.mode != desired_mode {
                    window.mode = desired_mode;
                }
                if display.display_mode == DisplayMode::Windowed {
                    let cur_w = window.physical_width();
                    let cur_h = window.physical_height();
                    if cur_w != display.resolution.0 || cur_h != display.resolution.1 {
                        window
                            .resolution
                            .set_physical_resolution(display.resolution.0, display.resolution.1);
                    }
                    if let Some(mon) = selected_monitor {
                        let cx = mon.physical_position.x
                            + ((mon.physical_size.x as i32 - display.resolution.0 as i32) / 2)
                                .max(0);
                        let cy = mon.physical_position.y
                            + ((mon.physical_size.y as i32 - display.resolution.1 as i32) / 2)
                                .max(0);
                        window.position = WindowPosition::At(IVec2::new(cx, cy));
                    }
                }
            }
        }
        settings.dirty_display_apply = false;
    }

    // Aspect ratio viewport (requires applied.display.aspect_ratio) + Live brightness/colorblind ColorGrading
    let win_phys = windows
        .iter()
        .next()
        .map(|w| w.physical_size())
        .unwrap_or(UVec2::new(1280, 720));
    let desired_viewport = compute_aspect_viewport(win_phys, display.aspect_ratio);

    let live = settings.live_preview();
    let norm_brightness = (f32::from(live.display.brightness_percent.min(100)) - 50.0) / 50.0;
    let exposure = (norm_brightness * 0.75).clamp(-0.75, 0.75);
    let mid_gamma = (1.0 - norm_brightness * 0.22).clamp(0.75, 1.35);

    let (hue_shift, tint_shift, post_sat) = if live.accessibility.colorblind_scope
        == ColorblindScope::WorldAndUi
        && live.accessibility.colorblind_mode != crate::player_settings::ColorblindMode::Off
        && live.accessibility.colorblind_intensity_percent > 0
    {
        let amt = f32::from(live.accessibility.colorblind_intensity_percent.min(100)) / 100.0;
        let base = [1.0, 0.5, 0.2];
        let sample = transform_color_rgb(base, live.accessibility.colorblind_mode, amt);
        let d0 = sample[0] - base[0];
        let d1 = sample[1] - base[1];
        let d2 = sample[2] - base[2];
        let hue = ((d2 - d0) * 0.85).clamp(-0.45, 0.45);
        let tint = (d1 * 0.65).clamp(-0.3, 0.3);
        (hue, tint, 1.0 + amt * 0.12)
    } else {
        (0.0, 0.0, 1.0)
    };

    for (mut camera, mut grading) in &mut cameras {
        let same_vp = match (&camera.viewport, &desired_viewport) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.physical_position == b.physical_position && a.physical_size == b.physical_size
            }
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
    let w = window_size.x as f32;
    let h = window_size.y as f32;
    let actual = w / h;
    if (actual - target_ratio).abs() < 0.015 {
        return None;
    }
    let (vp_w, vp_h) = if actual > target_ratio {
        ((h * target_ratio).round().max(1.0) as u32, window_size.y)
    } else {
        (window_size.x, (w / target_ratio).round().max(1.0) as u32)
    };
    let pos_x = (window_size.x.saturating_sub(vp_w)) / 2;
    let pos_y = (window_size.y.saturating_sub(vp_h)) / 2;
    Some(Viewport {
        physical_position: UVec2::new(pos_x, pos_y),
        physical_size: UVec2::new(vp_w, vp_h),
        depth: 0.0..1.0,
    })
}

fn pace_frame_rate(
    settings: Res<PlayerSettingsState>,
    windows: Query<&Window, With<PrimaryWindow>>,
    menu: Option<Res<menu::MenuState>>,
    #[cfg(feature = "gpu-runtime")] schedule: Option<
        Res<crate::bevy_shell::ProductionGpuBrainTickScheduleResource>,
    >,
    mut limiter: Local<frame_limiter::FrameLimiter>,
) {
    if settings.dry_run || settings.record_performance {
        limiter.pace(None);
        return;
    }
    #[cfg(feature = "gpu-runtime")]
    let max_speed = schedule
        .as_deref()
        .is_some_and(|s| s.run_mode() == crate::ProductionRunMode::MaxSpeed);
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
            crate::player_settings::MenuFpsLimit::Fps30 => Some(30),
            crate::player_settings::MenuFpsLimit::Fps60 => Some(60),
            crate::player_settings::MenuFpsLimit::MatchGameplay => gameplay_cap,
        }
    } else {
        gameplay_cap
    };

    if settings.applied.display.vsync == VSyncMode::HalfRate
        && !(max_speed && focused && !menu_open)
    {
        let half = half_rate_cap(&settings.applied.display, settings.selected_monitor());
        cap = Some(cap.map_or(half, |existing| existing.min(half)));
    }

    limiter.pace(cap);
}

// Assets::iter_mut emits Modified even for images skipped in the loop.
// Re-uploading a live render target discards the content its camera wrote.
fn sampler_updates(
    images: &Assets<Image>,
    clamp: u16,
) -> Vec<(AssetId<Image>, ImageSamplerDescriptor)> {
    images
        .iter()
        .filter_map(|(id, image)| {
            if image.texture_descriptor.dimension != TextureDimension::D2
                || image.width() <= 1
                || image.height() <= 1
                || image
                    .texture_descriptor
                    .usage
                    .contains(TextureUsages::RENDER_ATTACHMENT)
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

#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "Bevy injects independent ECS queries and graphics resources."
)]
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
        (
            With<Fvr07ProductionHanabiVfxEmitter>,
            Without<Fvr07ProductionGpuVfxMarker>,
        ),
    >,
) {
    let applied_gfx = settings.applied.graphics.clone();
    let sharpening_percent = settings.live_preview().graphics.sharpening_percent;
    let vignette_enabled = settings.live_preview().graphics.vignette;

    // Live CAS sharpening
    let cas_enabled = sharpening_percent > 0 && !settings.dry_run;
    let cas_strength = (f32::from(sharpening_percent.min(100)) / 100.0) * 0.75;

    let desired_msaa = match applied_gfx.anti_aliasing {
        AntiAliasingMode::Msaa4x => Msaa::Sample4,
        _ => Msaa::Off,
    };
    let desired_fxaa_enabled = applied_gfx.anti_aliasing == AntiAliasingMode::Fxaa;
    let desired_smaa = match applied_gfx.anti_aliasing {
        AntiAliasingMode::SmaaLow => Some(SmaaPreset::Low),
        AntiAliasingMode::SmaaMedium => Some(SmaaPreset::Medium),
        AntiAliasingMode::SmaaHigh => Some(SmaaPreset::High),
        _ => Option::None,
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
    for (
        entity,
        mut fxaa,
        mut tonemapping,
        mut fog,
        mut shadow_filter,
        projection,
        mut cas,
        cur_msaa,
        cur_smaa,
    ) in &mut cameras
    {
        // The field camera concentrates the High preset's three maps near
        // the eye. One bilinear depth comparison covers four texels there.
        // A projection switch can occur without an edit to player settings.
        let field = island
            .as_deref()
            .zip(projection)
            .is_some_and(|(assets, lens)| assets.uses_field_shadows(lens));
        let desired_filter = match applied_gfx.shadow_quality {
            ShadowQuality::Off | ShadowQuality::Low => ShadowFilteringMethod::Hardware2x2,
            ShadowQuality::High if field => ShadowFilteringMethod::Hardware2x2,
            ShadowQuality::Medium | ShadowQuality::High => ShadowFilteringMethod::Gaussian,
            ShadowQuality::Ultra => ShadowFilteringMethod::Temporal,
        };
        if *shadow_filter != desired_filter {
            *shadow_filter = desired_filter;
        }
        if (cas.enabled != cas_enabled) || (cas.sharpening_strength - cas_strength).abs() > 1e-4 {
            cas.enabled = cas_enabled;
            cas.sharpening_strength = cas_strength;
        }
        if settings.dirty_graphics_apply {
            if fxaa.enabled != desired_fxaa_enabled {
                fxaa.enabled = desired_fxaa_enabled;
            }
            if *tonemapping != desired_tonemapping {
                *tonemapping = desired_tonemapping;
            }
            if fog.color.alpha() != fog_alpha {
                fog.color = fog.color.with_alpha(fog_alpha);
                fog.falloff = FogFalloff::Linear {
                    start: fog_start,
                    end: fog_end,
                };
            }
            if cur_msaa != Some(&desired_msaa) {
                commands.entity(entity).insert(desired_msaa);
            }
            match (desired_smaa, cur_smaa) {
                (Some(preset), Some(existing)) if existing.preset == preset => {}
                (Some(preset), _) => {
                    commands.entity(entity).insert(Smaa { preset });
                }
                (Option::None, Some(_)) => {
                    commands.entity(entity).remove::<Smaa>();
                }
                (Option::None, Option::None) => {}
            }
        }
    }

    if !settings.dirty_graphics_apply {
        let _ = vignette_enabled;
        return;
    }
    settings.dirty_graphics_apply = false;

    // Shadows via DirectionalLightShadowMap + TerrainSun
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

    // Anisotropic filtering (strictly valid D2 non-render-target Linear textures > 1x1)
    let target_clamp: u16 = match applied_gfx.anisotropic_filtering {
        AnisotropicLevel::Trilinear => 1,
        AnisotropicLevel::X2 => 2,
        AnisotropicLevel::X4 => 4,
        AnisotropicLevel::X8 => 8,
        AnisotropicLevel::X16 => 16,
    };
    if let Some(ref mut imgs) = images {
        for (id, sampler) in sampler_updates(imgs, target_clamp) {
            if let Some(image) = imgs.get_mut(id) {
                image.sampler = ImageSampler::Descriptor(sampler);
            }
        }
    }

    // Shader quality params
    let ao_strength = match applied_gfx.ambient_occlusion {
        QualityLevelWithOff::Off => 0.0,
        QualityLevelWithOff::Low => 0.35,
        QualityLevelWithOff::Medium => 0.65,
        QualityLevelWithOff::High => 1.0,
    };

    // Runtime quality budgets read by island/groundlight/effects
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
    gfx_runtime.ao_strength = ao_strength;
    gfx_runtime.atmospheric_fog = applied_gfx.atmospheric_fog;
    gfx_runtime.water_quality = applied_gfx.water_shader_quality;
    gfx_runtime.anisotropy_clamp = target_clamp;

    // VFX marker/emitter visibility
    for (idx, mut vis) in gpu_vfx.iter_mut().enumerate() {
        let show = match applied_gfx.effects_quality {
            QualityLevelWithOff::Off => false,
            QualityLevelWithOff::Low => idx % 2 == 0,
            QualityLevelWithOff::Medium | QualityLevelWithOff::High => true,
        };
        vis.set_if_neq(if show {
            Visibility::Visible
        } else {
            Visibility::Hidden
        });
    }
    #[cfg(feature = "vfx-hanabi")]
    {
        let show_hanabi = matches!(
            applied_gfx.effects_quality,
            QualityLevelWithOff::Medium | QualityLevelWithOff::High
        );
        for mut vis in &mut hanabi_vfx {
            vis.set_if_neq(if show_hanabi {
                Visibility::Visible
            } else {
                Visibility::Hidden
            });
        }
    }
}

#[cfg(feature = "gpu-runtime")]
fn sync_hatch_limit(
    settings: Res<PlayerSettingsState>,
    runtime: Option<NonSendMut<crate::bevy_shell::ProductionGpuBrainRuntimeResource>>,
) {
    if let Some(mut runtime) = runtime {
        runtime
            .runtime
            .set_island_hatch_limit(settings.applied.gameplay.island_hatch_limit);
    }
}

// These preferences can change without a graphics rebuild. Never write
// previews to the legacy file, or touch the disk just for closing a menu.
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
    let profile = applied.graphics.world_scale_profile;
    let camera = applied.gameplay.default_camera_mode.runtime_label();
    let pause = applied.gameplay.pause_on_focus_loss;
    let current = (profile, camera, pause);
    if *previous == Some(current) && !ux.is_added() {
        return;
    }
    *previous = Some(current);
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

// Configure before the first raw sample, including the frame a pad connects.
// Otherwise a light press may be lost before the digital thresholds run.
fn configure_gamepad_filters(
    settings: Res<PlayerSettingsState>,
    mut gamepads: Query<&mut GamepadSettings, With<Gamepad>>,
) {
    use bevy::input::gamepad::GamepadAxis::*;
    if gamepads.is_empty() {
        return;
    }
    let ctrl = &settings.live_preview().controller;
    let press = (f32::from(ctrl.trigger_deadzone.min(50)) / 100.).max(0.002);
    let trigger = ButtonSettings::new(press, press * 0.5).expect("bounded trigger thresholds");
    // Bevy otherwise rounds the bottom 5% to zero for change detection and
    // ignores movements below 1%. Both can hide a press or a release edge.
    let raw = ButtonAxisSettings {
        low: 0.,
        high: 1.,
        threshold: f32::EPSILON,
    };
    // Read the full stick range. The player curve below applies the selected
    // inner and outer deadzones to the raw position, also for held sticks.
    let stick = AxisSettings::new(-1., 0., 0., 1., f32::EPSILON).expect("full stick range");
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
            let current = pad.get_button_axis_settings(button);
            if (current.low, current.high, current.threshold) != (raw.low, raw.high, raw.threshold)
            {
                pad.button_axis_settings.insert(button, raw.clone());
            }
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Bevy injects independent ECS gamepad, UI, and input resources."
)]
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

    if gamepads.is_empty() {
        settings.active_input = ActiveInputKind::KeyboardMouse;
        settings.vendor_detected = false;
        settings.detected_vendor_style = ControllerPromptStyle::Xbox;
        if !settings.test_rumble_requested {
            return;
        }
    }

    let focused = windows.iter().all(|window| window.focused);
    let desktop_input = keyboard.get_just_pressed().next().is_some()
        || mouse.get_just_pressed().next().is_some()
        || scroll.is_some_and(|s| s.delta != Vec2::ZERO)
        || motion.is_some_and(|m| m.delta.length_squared() > 0.);
    if focused && desktop_input {
        settings.active_input = ActiveInputKind::KeyboardMouse;
    }

    let trigger_test = std::mem::take(&mut settings.test_rumble_requested);
    let settings = &mut *settings;
    let ctrl = &settings.draft.controller;
    let left_inner = (f32::from(ctrl.left_deadzone_inner.min(40)) / 100.0).clamp(0.0, 0.45);
    let left_outer = (f32::from(ctrl.left_deadzone_outer.clamp(70, 100)) / 100.0).clamp(0.55, 1.0);
    let right_inner = (f32::from(ctrl.right_deadzone_inner.min(40)) / 100.0).clamp(0.0, 0.45);
    let right_outer =
        (f32::from(ctrl.right_deadzone_outer.clamp(70, 100)) / 100.0).clamp(0.55, 1.0);

    #[cfg(feature = "gpu-runtime")]
    let conv_blocked = conversation
        .as_deref()
        .is_some_and(|c| c.captures_menu_input());
    #[cfg(not(feature = "gpu-runtime"))]
    let conv_blocked = false;
    let ui_blocked =
        menu.as_deref().is_some_and(menu::captures_input_state) || conv_blocked || !focused;

    let mut triggered_rumble = false;
    for (entity, pad) in &gamepads {
        let ls = pad.left_stick();
        let rs = pad.right_stick();
        let pad_active = focused
            && !desktop_input
            && (ls.abs().max_element() > left_inner.max(0.20)
                || rs.abs().max_element() > right_inner.max(0.20)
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
            let strength = f32::from(ctrl.vibration_intensity.min(100)) / 100.0;
            rumble_writer.write(GamepadRumbleRequest::Add {
                gamepad: entity,
                duration: Duration::from_millis(240),
                intensity: GamepadRumbleIntensity {
                    strong_motor: (strength * 0.7).clamp(0.0, 1.0),
                    weak_motor: (strength * 0.85).clamp(0.0, 1.0),
                },
            });
            triggered_rumble = true;
        }

        if ui_blocked {
            continue;
        }

        let swap_sticks = ctrl.effective_swap_sticks();
        let pan_raw = if swap_sticks { rs } else { ls };
        let zoom_raw = if swap_sticks { ls.y } else { rs.y };
        let (p_in, p_out) = if swap_sticks {
            (right_inner, right_outer)
        } else {
            (left_inner, left_outer)
        };
        let (z_in, z_out) = if swap_sticks {
            (left_inner, left_outer)
        } else {
            (right_inner, right_outer)
        };

        let sens_x = f32::from(ctrl.stick_sensitivity_x) / 100.0;
        let sens_y = f32::from(ctrl.stick_sensitivity_y) / 100.0;
        let sign_x = if ctrl.invert_stick_x { -1.0 } else { 1.0 };
        let sign_y = if ctrl.invert_stick_y { -1.0 } else { 1.0 };
        let sign_zoom = if ctrl.invert_zoom { -1.0 } else { 1.0 };

        world_input.pan.x +=
            ctrl.response_curve.shape_axis(pan_raw.x, p_in, p_out) * sens_x * sign_x;
        world_input.pan.y +=
            ctrl.response_curve.shape_axis(pan_raw.y, p_in, p_out) * sens_y * sign_y;
        world_input.zoom_delta +=
            ctrl.response_curve.shape_axis(zoom_raw, z_in, z_out) * sens_y * sign_zoom;

        for action in [
            GamepadAction::PlayPause,
            GamepadAction::NextCreature,
            GamepadAction::PrevCreature,
            GamepadAction::UrgentCreature,
            GamepadAction::FollowToggle,
            GamepadAction::ResetView,
            GamepadAction::QuickPet,
        ] {
            if ctrl
                .button_for(action)
                .is_some_and(|b| pad.just_pressed(bindable_to_gamepad_button(b)))
                && !world_input.just_pressed.contains(&action)
            {
                world_input.just_pressed.push(action);
                if ctrl.vibration_enabled && matches!(action, GamepadAction::QuickPet) {
                    let strength = f32::from(ctrl.vibration_intensity.min(100)) / 100.0;
                    rumble_writer.write(GamepadRumbleRequest::Add {
                        gamepad: entity,
                        duration: Duration::from_millis(90),
                        intensity: GamepadRumbleIntensity::weak_motor(strength * 0.45),
                    });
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

// Count real playing time even on render frames without a simulation Update.
// Keep a due save outstanding until the world is available for dispatch.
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
    let paused = ux.as_deref().is_some_and(|u| u.settings.paused);
    let menu_open = menu.as_deref().is_some_and(menu::is_open);
    if paused || menu_open {
        return;
    }
    settings.auto_save_elapsed_secs =
        (settings.auto_save_elapsed_secs + time.delta_secs()).min(interval);
}

fn queue_due_auto_save(
    mut settings: ResMut<PlayerSettingsState>,
    mut menu: ResMut<menu::MenuState>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
) {
    let Some(interval) = settings.applied.gameplay.auto_save.interval_seconds() else {
        return;
    };
    if settings.dry_run || settings.auto_save_elapsed_secs < interval {
        return;
    }
    if menu.pending == Some(menu::Action::Save) {
        // A manual save already scheduled for this update covers this interval.
        settings.auto_save_elapsed_secs = 0.0;
        return;
    }
    if menu.pending.is_some()
        || menu::is_open(&menu)
        || menu::is_captured(&menu)
        || ux.is_some_and(|ux| ux.settings.paused)
    {
        return;
    }
    menu.pending = Some(menu::Action::Save);
    settings.auto_save_elapsed_secs = 0.0;
}

#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "Bevy injects independent ECS HUD overlay queries."
)]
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
    mut vignette: Query<
        &mut Visibility,
        (With<VignetteOverlay>, Without<BrightnessFallbackOverlay>),
    >,
) {
    let live = settings.live_preview();
    if let Some(ref mut ux_res) = ux {
        let master = if live.audio.master_muted {
            0.0
        } else {
            f32::from(live.audio.master_volume.min(100)) / 100.0
        };
        let bus = |vol: u8, muted: bool| {
            if muted {
                0.0
            } else {
                f32::from(vol.min(100)) / 100.0
            }
        };
        let desired_vols = [
            master,
            bus(live.audio.ambient_volume, live.audio.ambient_muted),
            bus(live.audio.voice_volume, live.audio.voice_muted),
            bus(live.audio.sfx_volume, live.audio.sfx_muted),
        ];
        ux_res.settings.preferences.volumes = desired_vols;
        ux_res.settings.preferences.mute_on_unfocus = live.audio.mute_when_unfocused;
        ux_res.settings.preferences.high_contrast = live.accessibility.high_contrast_mode;
        ux_res.settings.preferences.reduced_motion = live.accessibility.reduced_motion;
        ux_res.settings.preferences.captions = live.interface.subtitles_mode != SubtitlesMode::Off
            || live.accessibility.urgent_need_captions;
    }

    let logical_size = windows
        .iter()
        .next()
        .map(|w| Vec2::new(w.width(), w.height()))
        .unwrap_or(Vec2::new(1280.0, 720.0));
    if let Some(ref mut scale) = ui_scale {
        let wanted = safe_ui_scale_for_viewport(logical_size, live.interface.ui_scale_percent);
        if (scale.0 - wanted).abs() > 1e-4 {
            scale.0 = wanted;
        }
    }

    // Software fallback when Tonemapping::None skips HDR ColorGrading pass
    let world_cb_active = live.accessibility.colorblind_scope == ColorblindScope::WorldAndUi
        && live.accessibility.colorblind_mode != crate::player_settings::ColorblindMode::Off
        && live.accessibility.colorblind_intensity_percent > 0;
    let needs_tonemap_none_fallback = settings.applied.graphics.tonemapping
        == TonemappingMode::None
        && (live.display.brightness_percent != 50 || world_cb_active);
    let fallback_color = if needs_tonemap_none_fallback {
        let b = (f32::from(live.display.brightness_percent.min(100)) - 50.0) / 50.0;
        let mut color = if b < 0.0 {
            Color::srgba(0.0, 0.0, 0.0, (-b * 0.55).clamp(0.0, 0.55))
        } else {
            Color::srgba(1.0, 1.0, 1.0, (b * 0.28).clamp(0.0, 0.28))
        };
        if world_cb_active {
            let amt = f32::from(live.accessibility.colorblind_intensity_percent.min(100)) / 100.0;
            let shifted =
                transform_color_rgb([0.55, 0.50, 0.45], live.accessibility.colorblind_mode, amt);
            let old = color.to_srgba();
            let blend_alpha = (old.alpha + amt * 0.14).clamp(0.0, 0.62);
            color = Color::srgba(shifted[0], shifted[1], shifted[2], blend_alpha);
        }
        color
    } else {
        Color::NONE
    };
    for (mut bg, mut vis) in &mut brightness_fallback {
        vis.set_if_neq(if needs_tonemap_none_fallback {
            Visibility::Visible
        } else {
            Visibility::Hidden
        });
        bg.set_if_neq(BackgroundColor(fallback_color));
    }

    // Vignette
    let vig_vis = if live.graphics.vignette {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    for mut vis in &mut vignette {
        vis.set_if_neq(vig_vis);
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "Bevy injects independent ECS HUD overlay queries."
)]
fn sync_interface_and_accessibility_overlays(
    settings: Res<PlayerSettingsState>,
    mut readout: Local<performance_overlay::Readout>,
    windows: Query<&Window, With<PrimaryWindow>>,
    diagnostics: Option<Res<DiagnosticsStore>>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    #[cfg(feature = "gpu-runtime")] conversation: Option<Res<ProductionConversationLineageUiState>>,
    menu: Option<Res<menu::MenuState>>,
    voxel_cameras: Query<(&Camera, &GlobalTransform), With<Fvr03ProductionVoxelCamera>>,
    creature_roots: Query<(&ProductionCreatureAssemblyRoot, &GlobalTransform)>,
    mut perf: Query<
        (&mut Node, &mut Visibility),
        (
            With<PerfOverlayRoot>,
            Without<VignetteOverlay>,
            Without<BrightnessFallbackOverlay>,
        ),
    >,
    mut perf_text: Query<
        &mut Text,
        (
            With<PerfOverlayText>,
            Without<SubtitleBannerText>,
            Without<UrgentCaptionText>,
        ),
    >,
    mut subtitle_root: Query<
        (
            &mut Node,
            &mut BackgroundColor,
            &mut BorderColor,
            &mut Visibility,
        ),
        (
            With<SubtitleBannerRoot>,
            Without<PerfOverlayRoot>,
            Without<VignetteOverlay>,
            Without<BrightnessFallbackOverlay>,
        ),
    >,
    mut subtitle_text: Query<
        (&mut Text, &mut TextFont, &mut TextColor),
        (
            With<SubtitleBannerText>,
            Without<PerfOverlayText>,
            Without<UrgentCaptionText>,
        ),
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
    mut urgent_text: Query<
        &mut Text,
        (
            With<UrgentCaptionText>,
            Without<PerfOverlayText>,
            Without<SubtitleBannerText>,
        ),
    >,
) {
    let live = settings.live_preview();
    let logical_size = windows
        .iter()
        .next()
        .map(|w| Vec2::new(w.width(), w.height()))
        .unwrap_or(Vec2::new(1280.0, 720.0));
    let menu_open = menu.as_deref().is_some_and(menu::is_open);

    // Safe area margin offset
    let margin = ((100.0 - f32::from(live.display.safe_area_percent.clamp(85, 100))) * 0.5) * 0.01;
    let pad_x = (logical_size.x * margin).clamp(8.0, 96.0);
    let pad_y = (logical_size.y * margin).clamp(8.0, 64.0);

    // Performance Overlay
    let perf_mode = live.interface.performance_overlay;
    let show_perf = perf_mode != PerformanceOverlayMode::Off;
    for (mut node, mut vis) in &mut perf {
        vis.set_if_neq(if show_perf {
            Visibility::Visible
        } else {
            Visibility::Hidden
        });
        if !show_perf {
            continue;
        }
        let (left, right, top, bottom) = match live.interface.overlay_position {
            crate::player_settings::OverlayCorner::TopLeft => {
                (Val::Px(pad_x), Val::Auto, Val::Px(pad_y), Val::Auto)
            }
            crate::player_settings::OverlayCorner::TopRight => {
                (Val::Auto, Val::Px(pad_x), Val::Px(pad_y), Val::Auto)
            }
            crate::player_settings::OverlayCorner::BottomLeft => {
                (Val::Px(pad_x), Val::Auto, Val::Auto, Val::Px(pad_y))
            }
            crate::player_settings::OverlayCorner::BottomRight => {
                (Val::Auto, Val::Px(pad_x), Val::Auto, Val::Px(pad_y))
            }
        };
        if (node.left, node.right, node.top, node.bottom) != (left, right, top, bottom) {
            (node.left, node.right, node.top, node.bottom) = (left, right, top, bottom);
        }
    }
    if readout.refresh_due(perf_mode, std::time::Instant::now()) {
        let fps = diagnostics
            .as_deref()
            .and_then(|d| d.get(&FrameTimeDiagnosticsPlugin::FPS))
            .and_then(|d| d.smoothed())
            .unwrap_or(0.0);
        let frame_ms = diagnostics
            .as_deref()
            .and_then(|d| d.get(&FrameTimeDiagnosticsPlugin::FRAME_TIME))
            .and_then(|d| d.smoothed())
            .unwrap_or(0.0);
        let text_str = match perf_mode {
            PerformanceOverlayMode::Off => String::new(),
            PerformanceOverlayMode::FpsOnly => format!("{fps:.0} FPS"),
            PerformanceOverlayMode::Detailed => {
                let usage = readout.process_usage(diagnostics.as_deref());
                let tick = frame
                    .as_deref()
                    .map_or(0, |f| f.current.authoritative_world_tick.raw());
                let gpu = settings.adapter_name.as_deref().unwrap_or("GPU");
                format!("{fps:.0} FPS | {frame_ms:.1} ms | {usage} | Tick {tick} | {gpu}")
            }
        };
        for mut text in &mut perf_text {
            if text.0 != text_str {
                text.0 = text_str.clone();
            }
        }
    }

    // Dialogue Subtitles Banner
    #[cfg(feature = "gpu-runtime")]
    let subtitle_payload = if !menu_open && live.interface.subtitles_mode != SubtitlesMode::Off {
        conversation
            .as_deref()
            .and_then(|conv| conv.active_subtitle_receipt())
            .map(|(speaker, receipt)| {
                let prefix = if live.interface.subtitle_speaker_names {
                    let name = speaker
                        .and_then(|id| {
                            frame.as_deref().and_then(|f| {
                                f.current
                                    .organisms()
                                    .find(|o| o.organism_id == id)
                                    .map(|o| o.object.label.as_str())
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
                    SubtitlesMode::SpeechOnly => format!("{prefix}{}", receipt.literal_text),
                    SubtitlesMode::FullWithTranslation => {
                        if receipt.rendered_text.trim().is_empty() {
                            format!("{prefix}{}", receipt.literal_text)
                        } else {
                            format!(
                                "{prefix}{} — \"{}\"",
                                receipt.literal_text, receipt.rendered_text
                            )
                        }
                    }
                }
            })
            .filter(|s| !s.trim().is_empty())
    } else {
        Option::None
    };
    #[cfg(not(feature = "gpu-runtime"))]
    let subtitle_payload: Option<String> = Option::None;

    let bg_alpha = f32::from(live.interface.subtitle_bg_opacity_percent.min(100)) / 100.0;
    let text_rgb = live.interface.subtitle_text_color.rgb();
    let shifted_rgb = transform_color_rgb(
        text_rgb,
        live.accessibility.colorblind_mode,
        f32::from(live.accessibility.colorblind_intensity_percent.min(100)) / 100.0,
    );
    let sub_color = if live.accessibility.high_contrast_mode {
        Color::WHITE
    } else {
        Color::srgb(shifted_rgb[0], shifted_rgb[1], shifted_rgb[2])
    };
    let sub_bg = if live.accessibility.high_contrast_mode {
        Color::srgba(0.0, 0.0, 0.0, bg_alpha.max(0.85))
    } else {
        Color::srgba(0.05, 0.08, 0.07, bg_alpha)
    };
    let sub_font_size =
        live.interface.subtitle_text_size.font_px() * live.accessibility.ui_text_size.scale();

    for (mut node, mut bg, mut border, mut vis) in &mut subtitle_root {
        vis.set_if_neq(if subtitle_payload.is_some() {
            Visibility::Visible
        } else {
            Visibility::Hidden
        });
        if subtitle_payload.is_none() {
            continue;
        }
        let bottom = Val::Px((pad_y + 82.0).max(86.0));
        if node.bottom != bottom {
            node.bottom = bottom;
        }
        bg.set_if_neq(BackgroundColor(sub_bg));
        border.set_if_neq(if live.accessibility.high_contrast_mode {
            BorderColor::all(Color::WHITE)
        } else {
            BorderColor::all(Color::srgba(0.75, 0.72, 0.62, 0.45))
        });
    }
    if let Some(msg) = subtitle_payload {
        for (mut text, mut font, mut color) in &mut subtitle_text {
            if text.0 != msg {
                text.0 = msg.clone();
            }
            if font.font_size != sub_font_size {
                font.font_size = sub_font_size;
            }
            color.set_if_neq(TextColor(sub_color));
        }
    }

    // Off-Screen Urgent Need Captions
    let cam_info = voxel_cameras
        .iter()
        .next()
        .and_then(|(cam, tf)| cam.logical_viewport_rect().map(|rect| (cam, tf, rect)));
    let urgent_msg = if !menu_open && live.accessibility.urgent_need_captions {
        frame.as_deref().and_then(|f| {
            f.current.organisms().find_map(|row| {
                if row.object.consumed || !row.lifecycle.is_alive() {
                    return Option::None;
                }
                if let Some((cam, cam_tf, rect)) = cam_info {
                    let world_pos = creature_roots
                        .iter()
                        .find_map(|(root, tf)| {
                            (root.stable_id == row.world_entity_id).then(|| tf.translation())
                        })
                        .unwrap_or_else(|| {
                            Vec3::new(
                                row.object.position.x,
                                row.object.position.y,
                                row.object.position.z,
                            )
                        });
                    if cam
                        .world_to_viewport(cam_tf, world_pos)
                        .is_ok_and(|vp| rect.contains(vp))
                    {
                        return Option::None;
                    }
                }
                let h = &row.biochemistry.homeostasis;
                let low_energy = 1.0 - row.biochemistry.body.energy;
                let reason = if h.drives.hunger >= 0.65 {
                    Some("food")
                } else if h.hormones.sleep_pressure >= 0.65 || h.drives.fatigue >= 0.65 {
                    Some("rest")
                } else if h.drives.fear >= 0.65 {
                    Some("comfort")
                } else if low_energy >= 0.65 {
                    Some("energy")
                } else {
                    Option::None
                }?;
                let name = if row.object.label.trim().is_empty() {
                    format!("Creature #{}", row.organism_id.0)
                } else {
                    row.object.label.clone()
                };
                Some(format!(
                    "! {name} needs {reason} (Press {})",
                    settings.first_key_label(GameAction::UrgentCreature)
                ))
            })
        })
    } else {
        Option::None
    };

    for (mut node, mut vis) in &mut urgent_root {
        vis.set_if_neq(if urgent_msg.is_some() {
            Visibility::Visible
        } else {
            Visibility::Hidden
        });
        let top = Val::Px(pad_y + 46.0);
        if urgent_msg.is_some() && node.top != top {
            node.top = top;
        }
    }
    if let Some(msg) = urgent_msg {
        for mut text in &mut urgent_text {
            if text.0 != msg {
                text.0 = msg.clone();
            }
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    #[test]
    fn filtering_only_updates_changed_linear_textures_and_leaves_live_views_alone() {
        use bevy::render::render_resource::TextureFormat;
        let mut images = Assets::<Image>::default();
        let mut texture = Image::new_target_texture(8, 8, TextureFormat::Rgba8UnormSrgb, None);
        texture.sampler = ImageSampler::linear();
        let _portrait = images.add(texture.clone());
        texture
            .texture_descriptor
            .usage
            .remove(TextureUsages::RENDER_ATTACHMENT);
        let material = images.add(texture.clone());
        texture.sampler = ImageSampler::nearest();
        let _mask = images.add(texture);
        let updates = sampler_updates(&images, 8);
        assert_eq!(updates.len(), 1);
        for (id, sampler) in updates {
            assert_eq!(id, material.id());
            images.get_mut(id).unwrap().sampler = ImageSampler::Descriptor(sampler);
        }
        assert!(sampler_updates(&images, 8).is_empty());
    }
    use std::fs;

    pub(in crate::production_voxel_renderer) fn test_state(
        dir: &std::path::Path,
    ) -> PlayerSettingsState {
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
        let monitor = DetectedMonitorInfo {
            entity: Entity::PLACEHOLDER,
            name: "Display".into(),
            is_primary: true,
            physical_position: IVec2::ZERO,
            physical_size,
            native_refresh_hz: Some(60),
            video_modes: vec![(1920, 1080, 60), (1920, 1080, 120)],
            raw_video_modes: [119_880, 59_940]
                .map(|refresh_rate_millihertz| VideoMode {
                    physical_size,
                    bit_depth: 24,
                    refresh_rate_millihertz,
                })
                .to_vec(),
        };
        let display = DisplaySettings {
            display_mode: DisplayMode::ExclusiveFullscreen,
            resolution: (1920, 1080),
            refresh_rate_hz: None,
            ..Default::default()
        };
        (monitor, display)
    }

    #[test]
    fn native_and_explicit_refresh_pick_nearest_supported_rate_at_selected_resolution() {
        let (mut monitor, mut display) = refresh_fixture();
        assert_eq!(
            selected_video_mode(&monitor, &display)
                .unwrap()
                .refresh_rate_millihertz,
            59_940
        );
        monitor.raw_video_modes.push(VideoMode {
            physical_size: UVec2::new(1280, 720),
            bit_depth: 24,
            refresh_rate_millihertz: 119_000,
        });
        display.refresh_rate_hz = Some(119);
        assert_eq!(
            selected_video_mode(&monitor, &display)
                .unwrap()
                .refresh_rate_millihertz,
            119_880
        );
        display.resolution = (800, 600);
        assert!(selected_video_mode(&monitor, &display).is_none());
    }

    #[test]
    fn exclusive_refresh_is_validated_for_the_resolution_before_saving() {
        let dir =
            std::env::temp_dir().join(format!("alife-settings-exclusive-{}", std::process::id()));
        let mut state = test_state(&dir);
        let (mut monitor, mut display) = refresh_fixture();
        monitor.video_modes.push((1280, 720, 60));
        display.resolution = (1280, 720);
        display.refresh_rate_hz = Some(120);
        state.monitors.push(monitor);
        state.draft.display = display.clone();
        assert!(state.apply_draft().unwrap());
        assert_eq!(state.draft.display.refresh_rate_hz, None);
        assert_eq!(state.applied.display.refresh_rate_hz, None);
        state.confirm_display_changes().unwrap();
        let saved: PlayerSettings =
            serde_json::from_slice(&fs::read(&state.path).unwrap()).unwrap();
        assert_eq!(saved.display.resolution, (1280, 720));
        assert_eq!(saved.display.refresh_rate_hz, None);

        display.resolution = (1600, 900);
        display.display_mode = DisplayMode::Windowed;
        state.draft.display = display.clone();
        state.constrain_draft_display();
        assert_eq!(state.draft.display, display);
        state.monitors[0].video_modes.clear();
        display.display_mode = DisplayMode::ExclusiveFullscreen;
        state.draft.display = display.clone();
        state.constrain_draft_display();
        assert_eq!(state.draft.display, display);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn half_rate_uses_exclusive_mode_only_when_active_and_available() {
        let (monitor, mut display) = refresh_fixture();
        display.refresh_rate_hz = Some(120);
        assert_eq!(half_rate_cap(&display, Some(&monitor)), 60);
        display.display_mode = DisplayMode::BorderlessWindowed;
        assert_eq!(half_rate_cap(&display, Some(&monitor)), 30);
        display.display_mode = DisplayMode::ExclusiveFullscreen;
        display.resolution = (800, 600);
        assert_eq!(half_rate_cap(&display, Some(&monitor)), 30);
    }

    #[test]
    fn monitor_cache_detects_refresh_modes_position_and_primary_changes() {
        let (fixture, _) = refresh_fixture();
        let mut app = App::new();
        app.insert_resource(test_state(std::path::Path::new(".")))
            .add_systems(Update, sync_detected_monitors);
        let id = app
            .world_mut()
            .spawn((
                Monitor {
                    name: Some(fixture.name),
                    physical_width: 1920,
                    physical_height: 1080,
                    physical_position: IVec2::ZERO,
                    scale_factor: 1.0,
                    refresh_rate_millihertz: Some(60_000),
                    video_modes: fixture.raw_video_modes,
                },
                PrimaryMonitor,
            ))
            .id();
        app.update();
        let cached = |app: &App| app.world().resource::<PlayerSettingsState>().monitors[0].clone();
        assert_eq!(cached(&app).native_refresh_hz, Some(60));
        app.world_mut()
            .get_mut::<Monitor>(id)
            .unwrap()
            .refresh_rate_millihertz = Some(120_000);
        app.update();
        assert_eq!(cached(&app).native_refresh_hz, Some(120));
        app.world_mut()
            .get_mut::<Monitor>(id)
            .unwrap()
            .video_modes
            .truncate(1);
        app.update();
        assert_eq!(cached(&app).video_modes, vec![(1920, 1080, 120)]);
        app.world_mut()
            .get_mut::<Monitor>(id)
            .unwrap()
            .physical_position
            .x = -1920;
        app.update();
        assert_eq!(cached(&app).physical_position.x, -1920);
        app.world_mut().entity_mut(id).remove::<PrimaryMonitor>();
        app.update();
        assert!(!cached(&app).is_primary);
        let replacement = app.world_mut().entity_mut(id).take::<Monitor>().unwrap();
        let new_id = app.world_mut().spawn(replacement).id();
        app.update();
        assert_eq!(cached(&app).entity, new_id);
        app.world_mut().despawn(new_id);
        app.update();
        assert!(app
            .world()
            .resource::<PlayerSettingsState>()
            .monitors
            .is_empty());
    }

    #[test]
    fn replacing_the_display_during_confirmation_recovers_without_losing_other_edits() {
        let mut app = App::new();
        let mut settings = test_state(std::path::Path::new("."));
        settings.applied.display.monitor_name = Some("TV".into());
        settings.draft = settings.applied.clone();
        app.insert_resource(settings)
            .add_systems(Update, sync_detected_monitors);
        let monitor = |name: &str, width: u32, height: u32| Monitor {
            name: Some(name.into()),
            physical_width: width,
            physical_height: height,
            physical_position: IVec2::ZERO,
            scale_factor: 1.,
            refresh_rate_millihertz: Some(60_000),
            video_modes: vec![],
        };
        let old = app
            .world_mut()
            .spawn((monitor("TV", 1920, 1080), PrimaryMonitor))
            .id();
        app.update();
        {
            let mut state = app.world_mut().resource_mut::<PlayerSettingsState>();
            state.pending_display_revert = Some(PendingDisplayRevert {
                previous: state.applied.display.clone(),
                remaining_secs: 8.,
            });
            state.applied.display.display_mode = DisplayMode::ExclusiveFullscreen;
            state.draft.audio.master_volume = 24;
            state.dirty_display_apply = false;
        }
        app.world_mut().despawn(old);
        app.update();
        let new = app
            .world_mut()
            .spawn((monitor("Desk", 1280, 720), PrimaryMonitor))
            .id();
        app.update();
        let state = app.world().resource::<PlayerSettingsState>();
        assert_eq!(state.selected_monitor().unwrap().entity, new);
        assert!(state.pending_display_revert.is_none());
        assert!(state.dirty_display_apply);
        assert_eq!(state.applied.display.monitor_name, None);
        assert_eq!(state.applied.display.resolution, (1280, 720));
        assert_eq!(
            state.applied.display.display_mode,
            DisplayMode::BorderlessWindowed
        );
        assert_eq!(state.draft.display, state.applied.display);
        assert_eq!(state.draft.audio.master_volume, 24);
    }

    #[test]
    fn autosave_counts_render_frames_and_waits_for_a_free_world_update() {
        use crate::player_settings::AutoSaveFrequency;
        let mut app = App::new();
        let mut settings = test_state(std::path::Path::new("."));
        settings.applied.gameplay.auto_save = AutoSaveFrequency::Every5Min;
        // An uncommitted preview is not the active save policy.
        settings.draft.gameplay.auto_save = AutoSaveFrequency::Off;
        app.insert_resource(settings)
            .init_resource::<Time<bevy::time::Real>>()
            .init_resource::<menu::MenuState>()
            .add_systems(PostUpdate, advance_auto_save_clock)
            .add_systems(Update, queue_due_auto_save);
        let w = app.world_mut();
        let render = |world: &mut World, seconds| {
            world
                .resource_mut::<Time<bevy::time::Real>>()
                .advance_by(Duration::from_secs(seconds));
            world.run_schedule(PostUpdate);
        };
        for _ in 0..299 {
            render(w, 1);
        }
        w.run_schedule(Update);
        assert_eq!(w.resource::<menu::MenuState>().pending, None);
        render(w, 1);
        w.resource_mut::<menu::MenuState>().pending = Some(menu::Action::Quit);
        w.run_schedule(Update);
        assert_eq!(
            w.resource_mut::<menu::MenuState>().pending.take(),
            Some(menu::Action::Quit)
        );
        w.run_schedule(Update);
        assert_eq!(
            w.resource_mut::<menu::MenuState>().pending.take(),
            Some(menu::Action::Save)
        );
        w.run_schedule(Update);
        assert_eq!(w.resource::<menu::MenuState>().pending, None);
        render(w, 300);
        w.resource_mut::<menu::MenuState>().pending = Some(menu::Action::Save);
        w.run_schedule(Update);
        assert_eq!(
            w.resource_mut::<menu::MenuState>().pending.take(),
            Some(menu::Action::Save)
        );
        w.run_schedule(Update);
        assert_eq!(w.resource::<menu::MenuState>().pending, None);
        w.resource_mut::<PlayerSettingsState>()
            .applied
            .gameplay
            .auto_save = AutoSaveFrequency::Off;
        render(w, 600);
        assert_eq!(
            w.resource::<PlayerSettingsState>().auto_save_elapsed_secs,
            0.
        );
    }

    #[test]
    fn raw_trigger_edges_and_small_stick_movements_use_current_player_thresholds() {
        use bevy::input::gamepad::{
            GamepadAxis, RawGamepadAxisChangedEvent, RawGamepadButtonChangedEvent, RawGamepadEvent,
        };
        let mut app = App::new();
        let mut settings = test_state(std::path::Path::new("."));
        settings.draft.controller.trigger_deadzone = 2;
        settings.draft.controller.left_deadzone_inner = 0;
        settings
            .draft
            .controller
            .rebind_button(GamepadAction::QuickPet, BindableGamepadButton::LeftTrigger2);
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
        let id = app
            .world_mut()
            .spawn((Gamepad::default(), GamepadSettings::default()))
            .id();
        let button = GamepadButton::LeftTrigger2;
        let sample = |app: &mut App, value, pressed, edge| {
            app.world_mut().write_message(RawGamepadEvent::Button(
                RawGamepadButtonChangedEvent::new(id, button, value),
            ));
            app.update();
            assert_eq!(
                app.world().get::<Gamepad>(id).unwrap().pressed(button),
                pressed,
                "trigger {value}"
            );
            assert_eq!(
                app.world()
                    .resource::<GamepadWorldInput>()
                    .consumed_action(GamepadAction::QuickPet),
                edge
            );
        };
        sample(&mut app, 0.021, true, true);
        sample(&mut app, 0.011, true, false);
        sample(&mut app, 0.009, false, false);
        app.world_mut()
            .resource_mut::<PlayerSettingsState>()
            .draft
            .controller
            .trigger_deadzone = 50;
        sample(&mut app, 0.499, false, false);
        sample(&mut app, 0.501, true, true);
        sample(&mut app, 0.251, true, false);
        sample(&mut app, 0.249, false, false);
        for x in [0.008, 0.] {
            app.world_mut()
                .write_message(RawGamepadEvent::Axis(RawGamepadAxisChangedEvent::new(
                    id,
                    GamepadAxis::LeftStickX,
                    x,
                )));
            app.update();
            assert_eq!(
                app.world().resource::<GamepadWorldInput>().pan.x > 0.,
                x > 0.
            );
        }
    }

    #[test]
    fn mouse_motion_and_disconnect_restore_keyboard_prompts() {
        use bevy::input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll};
        let mut app = App::new();
        app.insert_resource(test_state(std::path::Path::new(".")))
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<AccumulatedMouseMotion>()
            .init_resource::<AccumulatedMouseScroll>()
            .init_resource::<GamepadWorldInput>()
            .add_message::<GamepadRumbleRequest>()
            .add_systems(PreUpdate, sync_gamepad_settings_and_input);
        let w = app.world_mut();
        let mut pad = Gamepad::default();
        pad.digital_mut().press(GamepadButton::LeftTrigger2);
        let id = w.spawn(pad).id();
        let read = |w: &mut World| {
            w.run_schedule(PreUpdate);
            w.resource::<PlayerSettingsState>().active_input
        };
        assert_eq!(read(w), ActiveInputKind::Gamepad);
        w.resource_mut::<AccumulatedMouseMotion>().delta = Vec2::X;
        assert_eq!(read(w), ActiveInputKind::KeyboardMouse);
        w.resource_mut::<AccumulatedMouseMotion>().delta = Vec2::ZERO;
        assert_eq!(read(w), ActiveInputKind::Gamepad);
        w.resource_mut::<AccumulatedMouseScroll>().delta = Vec2::Y;
        assert_eq!(read(w), ActiveInputKind::KeyboardMouse);
        w.resource_mut::<AccumulatedMouseScroll>().delta = Vec2::ZERO;
        assert_eq!(read(w), ActiveInputKind::Gamepad);
        w.despawn(id);
        assert_eq!(read(w), ActiveInputKind::KeyboardMouse);
    }

    #[test]
    fn gamepad_press_and_sticks_are_current_before_update_and_clear_on_focus_loss() {
        use bevy::input::gamepad::GamepadAxis;
        let mut app = App::new();
        app.insert_resource(test_state(std::path::Path::new(".")))
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<GamepadWorldInput>()
            .add_message::<GamepadRumbleRequest>()
            .add_systems(PreUpdate, sync_gamepad_settings_and_input);
        let w = app.world_mut();
        let window = w.spawn((Window::default(), PrimaryWindow)).id();
        let mut pad = Gamepad::default();
        pad.digital_mut().press(GamepadButton::West);
        pad.analog_mut().set(GamepadAxis::RightStickY, 1.);
        pad.analog_mut().set(GamepadAxis::LeftStickX, -1.);
        let id = w.spawn((pad, GamepadSettings::default())).id();
        w.run_schedule(PreUpdate);
        let input = w.resource::<GamepadWorldInput>();
        assert!(input.consumed_action(GamepadAction::PlayPause));
        assert_eq!(input.zoom_delta, 1.);
        assert_eq!(input.pan, Vec2::NEG_X);
        w.get_mut::<Gamepad>(id).unwrap().digital_mut().clear();
        w.resource_mut::<PlayerSettingsState>()
            .draft
            .controller
            .swap_sticks = true;
        w.run_schedule(PreUpdate);
        let input = w.resource::<GamepadWorldInput>();
        assert!(input.just_pressed.is_empty());
        assert_eq!(input.pan, Vec2::Y);
        assert_eq!(input.zoom_delta, 0.);
        w.get_mut::<Window>(window).unwrap().focused = false;
        w.run_schedule(PreUpdate);
        let input = w.resource::<GamepadWorldInput>();
        assert_eq!(input.pan, Vec2::ZERO);
        assert_eq!(input.zoom_delta, 0.);
    }

    #[test]
    fn dirty_state_apply_discard_and_15s_display_revert_behave_cleanly() {
        let dir = std::env::temp_dir().join(format!("alife-settings-rt-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let mut state = test_state(&dir);
        assert!(!state.is_dirty());

        // Live preview modification sets dirty state; discard restores applied cleanly.
        state.draft.audio.master_volume = 35;
        assert!(state.is_dirty());
        state.discard_draft();
        assert!(!state.is_dirty());
        assert_eq!(state.draft.audio.master_volume, 100);
        assert!(!state.dirty_display_apply && !state.dirty_graphics_apply);
        state.draft.audio.master_volume = 67;
        assert!(!state.apply_draft().unwrap());
        assert!(!state.dirty_display_apply && !state.dirty_graphics_apply);

        // Display hardware change initiates 15-second confirmation window and preserves previous resolution on disk.
        state.draft.display.resolution = (2560, 1440);
        assert!(state.has_pending_display_hardware_change());
        let needs_confirm = state.apply_draft().unwrap();
        assert!(needs_confirm);
        state
            .pending_display_revert
            .as_mut()
            .unwrap()
            .remaining_secs = 7.;
        assert!(state.apply_draft().unwrap());
        assert_eq!(
            state
                .pending_display_revert
                .as_ref()
                .unwrap()
                .remaining_secs,
            7.
        );
        let (on_disk, _) = PlayerSettings::load_or_recover(
            &state.path,
            None,
            None,
            None,
            ProductionFrontendProfileId::MinSpecComfort1080p,
        );
        assert_eq!(on_disk.display.resolution, (1920, 1080));
        assert_eq!(on_disk.audio.master_volume, 67);

        // Simulating timeout auto-reverts back to safe previous display settings.
        state.revert_display_changes();
        assert!(state.pending_display_revert.is_none());
        assert_eq!(state.applied.display.resolution, (1920, 1080));
        assert_eq!(state.draft.display.resolution, (1920, 1080));

        // Confirming persists the new display resolution to disk.
        state.draft.display.resolution = (2560, 1440);
        assert!(state.apply_draft().unwrap());
        state.confirm_display_changes().unwrap();
        let (confirmed_disk, _) = PlayerSettings::load_or_recover(
            &state.path,
            None,
            None,
            None,
            ProductionFrontendProfileId::MinSpecComfort1080p,
        );
        assert_eq!(confirmed_disk.display.resolution, (2560, 1440));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ui_scale_clamps_to_safe_unity_on_tiny_viewports() {
        assert_eq!(
            safe_ui_scale_for_viewport(Vec2::new(320.0, 240.0), 150),
            1.0
        );
        assert_eq!(
            safe_ui_scale_for_viewport(Vec2::new(640.0, 360.0), 140),
            1.0
        );
        assert!((safe_ui_scale_for_viewport(Vec2::new(1280.0, 720.0), 125) - 1.25).abs() < 1e-5);
    }

    #[test]
    fn atomic_save_failure_preserves_applied_and_display_revert_and_surfaces_error() {
        let dir =
            std::env::temp_dir().join(format!("alife-settings-rt-fail-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let mut state = test_state(&dir);
        // Occupy settings target path with a directory so save_atomic fails cleanly.
        let blocking_dir = dir.join("blocked_config");
        fs::create_dir_all(&blocking_dir).unwrap();
        state.path = blocking_dir;

        state.draft.audio.master_volume = 42;
        assert!(state.apply_draft().is_err());
        assert_eq!(state.applied.audio.master_volume, 100);
        assert!(state.save_error_notice.is_some());

        // Pending display revert remains intact when confirm_display_changes fails to save.
        state.pending_display_revert = Some(PendingDisplayRevert {
            previous: DisplaySettings::default(),
            remaining_secs: 10.0,
        });
        assert!(state.confirm_display_changes().is_err());
        assert!(state.pending_display_revert.is_some());
        assert!(state.save_error_notice.is_some());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn zero_colorblind_intensity_and_tonemap_none_brightness_fallback_work() {
        let zero = transform_color_rgb(
            [0.37, 0.61, 0.29],
            crate::player_settings::ColorblindMode::Deuteranopia,
            0.0,
        );
        assert!((zero[0] - 0.37).abs() < 1e-6);
        assert!((zero[1] - 0.61).abs() < 1e-6);
        assert!((zero[2] - 0.29).abs() < 1e-6);

        let dir = std::env::temp_dir().join(format!("alife-settings-rt-fb-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let mut state = test_state(&dir);
        state.applied.graphics.tonemapping = TonemappingMode::None;
        state.draft.display.brightness_percent = 20;

        let mut app = App::new();
        app.insert_resource(state)
            .add_systems(Startup, spawn_settings_overlays)
            .add_systems(Update, sync_brightness_fallback_and_vignette_overlays);
        app.update();

        let vis = app
            .world_mut()
            .query_filtered::<&Visibility, With<BrightnessFallbackOverlay>>()
            .single(app.world())
            .unwrap();
        assert_eq!(*vis, Visibility::Visible);

        app.world_mut()
            .resource_mut::<PlayerSettingsState>()
            .draft
            .display
            .brightness_percent = 50;
        app.update();
        let vis_neutral = app
            .world_mut()
            .query_filtered::<&Visibility, With<BrightnessFallbackOverlay>>()
            .single(app.world())
            .unwrap();
        assert_eq!(*vis_neutral, Visibility::Hidden);
        let _ = fs::remove_dir_all(&dir);
    }
}
