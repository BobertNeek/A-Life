//! Versioned plain-text player settings, hardware auto-detect, safe-mode recovery,
//! keybinding conflict management, and pure math helpers.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{GameAppShellError, ProductionFrontendProfileId};

pub const PLAYER_SETTINGS_SCHEMA: &str = "alife.player_settings.v1";
pub const PLAYER_SETTINGS_SCHEMA_VERSION: u16 = 1;
pub const PLAYER_SETTINGS_DEFAULT_REL_PATH: &str = "config/player_settings.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SettingsTab {
    Display,
    Graphics,
    Audio,
    Keyboard,
    Controller,
    Gameplay,
    Interface,
    Accessibility,
}

impl SettingsTab {
    pub const ALL: [Self; 8] = [
        Self::Display,
        Self::Graphics,
        Self::Audio,
        Self::Keyboard,
        Self::Controller,
        Self::Gameplay,
        Self::Interface,
        Self::Accessibility,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Display => "Display",
            Self::Graphics => "Graphics",
            Self::Audio => "Audio",
            Self::Keyboard => "Controls",
            Self::Controller => "Gamepad",
            Self::Gameplay => "Gameplay",
            Self::Interface => "HUD",
            Self::Accessibility => "Access",
        }
    }

    pub const fn full_title(self) -> &'static str {
        match self {
            Self::Display => "Display",
            Self::Graphics => "Graphics (Video)",
            Self::Audio => "Audio",
            Self::Keyboard => "Controls: Keyboard & Mouse",
            Self::Controller => "Controls: Gamepad",
            Self::Gameplay => "Gameplay & Camera",
            Self::Interface => "Interface (HUD) & Subtitles",
            Self::Accessibility => "Accessibility",
        }
    }

    pub const fn index(self) -> usize {
        match self {
            Self::Display => 0,
            Self::Graphics => 1,
            Self::Audio => 2,
            Self::Keyboard => 3,
            Self::Controller => 4,
            Self::Gameplay => 5,
            Self::Interface => 6,
            Self::Accessibility => 7,
        }
    }

    pub fn next(self) -> Self {
        Self::ALL[(self.index() + 1) % Self::ALL.len()]
    }

    pub fn prev(self) -> Self {
        Self::ALL[(self.index() + Self::ALL.len() - 1) % Self::ALL.len()]
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HardwareFingerprint {
    pub adapter_name: Option<String>,
    pub backend_api: Option<String>,
    pub primary_monitor_name: Option<String>,
    pub primary_monitor_resolution: Option<(u32, u32)>,
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum DisplayMode {
    ExclusiveFullscreen,
    #[default]
    BorderlessWindowed,
    Windowed,
}

impl DisplayMode {
    pub const ALL: [Self; 3] = [
        Self::ExclusiveFullscreen,
        Self::BorderlessWindowed,
        Self::Windowed,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::ExclusiveFullscreen => "Exclusive Fullscreen",
            Self::BorderlessWindowed => "Borderless Windowed",
            Self::Windowed => "Windowed",
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum AspectRatioMode {
    #[default]
    Auto,
    Ratio16x9,
    Ratio16x10,
    Ratio21x9,
    Ratio32x9,
    Ratio4x3,
}

impl AspectRatioMode {
    pub const ALL: [Self; 6] = [
        Self::Auto,
        Self::Ratio16x9,
        Self::Ratio16x10,
        Self::Ratio21x9,
        Self::Ratio32x9,
        Self::Ratio4x3,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Ratio16x9 => "16:9",
            Self::Ratio16x10 => "16:10",
            Self::Ratio21x9 => "21:9",
            Self::Ratio32x9 => "32:9",
            Self::Ratio4x3 => "4:3",
        }
    }

    pub const fn ratio(self) -> Option<f32> {
        match self {
            Self::Auto => None,
            Self::Ratio16x9 => Some(16.0 / 9.0),
            Self::Ratio16x10 => Some(16.0 / 10.0),
            Self::Ratio21x9 => Some(21.0 / 9.0),
            Self::Ratio32x9 => Some(32.0 / 9.0),
            Self::Ratio4x3 => Some(4.0 / 3.0),
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum VSyncMode {
    Off,
    On,
    #[default]
    Adaptive,
    HalfRate,
}

impl VSyncMode {
    pub const ALL: [Self; 4] = [Self::Off, Self::On, Self::Adaptive, Self::HalfRate];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::On => "On",
            Self::Adaptive => "Adaptive",
            Self::HalfRate => "Half-Rate",
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum FpsLimit {
    #[default]
    Unlimited,
    Fixed(u16),
}

impl FpsLimit {
    pub const PRESETS: [Self; 8] = [
        Self::Fixed(30),
        Self::Fixed(60),
        Self::Fixed(90),
        Self::Fixed(120),
        Self::Fixed(144),
        Self::Fixed(165),
        Self::Fixed(240),
        Self::Unlimited,
    ];

    pub fn label(self) -> String {
        match self {
            Self::Unlimited => "Unlimited".to_string(),
            Self::Fixed(fps) => format!("{fps} FPS"),
        }
    }

    pub fn sanitize(self) -> Self {
        match self {
            Self::Unlimited => Self::Unlimited,
            Self::Fixed(fps) => Self::Fixed(fps.clamp(30, 300)),
        }
    }

    pub fn as_slider_value(self) -> u16 {
        match self {
            Self::Unlimited => 305,
            Self::Fixed(fps) => fps.clamp(30, 300),
        }
    }

    pub fn from_slider_value(value: u16) -> Self {
        if value > 300 {
            Self::Unlimited
        } else {
            Self::Fixed(value.clamp(30, 300))
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum MenuFpsLimit {
    Fps30,
    #[default]
    Fps60,
    MatchGameplay,
}

impl MenuFpsLimit {
    pub const ALL: [Self; 3] = [Self::Fps30, Self::Fps60, Self::MatchGameplay];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Fps30 => "30 FPS",
            Self::Fps60 => "60 FPS",
            Self::MatchGameplay => "Match Gameplay",
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum BackgroundFpsLimit {
    Fps15,
    #[default]
    Fps30,
    Fps60,
    Unlimited,
}

impl BackgroundFpsLimit {
    pub const ALL: [Self; 4] = [Self::Fps15, Self::Fps30, Self::Fps60, Self::Unlimited];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Fps15 => "15 FPS",
            Self::Fps30 => "30 FPS",
            Self::Fps60 => "60 FPS",
            Self::Unlimited => "Unlimited",
        }
    }

    pub const fn as_fps(self) -> Option<u32> {
        match self {
            Self::Fps15 => Some(15),
            Self::Fps30 => Some(30),
            Self::Fps60 => Some(60),
            Self::Unlimited => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct DisplaySettings {
    pub display_mode: DisplayMode,
    pub monitor_name: Option<String>,
    pub resolution: (u32, u32),
    pub aspect_ratio: AspectRatioMode,
    pub refresh_rate_hz: Option<u32>,
    pub vsync: VSyncMode,
    pub gameplay_fps_limit: FpsLimit,
    pub menu_fps_limit: MenuFpsLimit,
    pub background_fps_limit: BackgroundFpsLimit,
    pub brightness_percent: u8,
    pub safe_area_percent: u8,
}

impl Default for DisplaySettings {
    fn default() -> Self {
        Self {
            display_mode: DisplayMode::BorderlessWindowed,
            monitor_name: None,
            resolution: (1920, 1080),
            aspect_ratio: AspectRatioMode::Auto,
            refresh_rate_hz: None,
            vsync: VSyncMode::Adaptive,
            gameplay_fps_limit: FpsLimit::Unlimited,
            menu_fps_limit: MenuFpsLimit::Fps60,
            background_fps_limit: BackgroundFpsLimit::Fps30,
            brightness_percent: 50,
            safe_area_percent: 100,
        }
    }
}

impl DisplaySettings {
    pub fn sanitize(&mut self) {
        self.resolution.0 = self.resolution.0.clamp(640, 7680);
        self.resolution.1 = self.resolution.1.clamp(360, 4320);
        if let Some(hz) = self.refresh_rate_hz {
            self.refresh_rate_hz = Some(hz.clamp(24, 500));
        }
        self.gameplay_fps_limit = self.gameplay_fps_limit.sanitize();
        self.brightness_percent = self.brightness_percent.min(100);
        self.safe_area_percent = self.safe_area_percent.clamp(85, 100);
        if self
            .monitor_name
            .as_deref()
            .is_some_and(|name| name.trim().is_empty())
        {
            self.monitor_name = None;
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum GraphicsPreset {
    Low,
    Medium,
    #[default]
    High,
    Ultra,
    Custom,
}

impl GraphicsPreset {
    pub const ALL: [Self; 5] = [
        Self::Low,
        Self::Medium,
        Self::High,
        Self::Ultra,
        Self::Custom,
    ];

    pub const SELECTABLE: [Self; 4] = [Self::Low, Self::Medium, Self::High, Self::Ultra];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::Ultra => "Ultra",
            Self::Custom => "Custom",
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum AntiAliasingMode {
    Off,
    #[default]
    Fxaa,
    SmaaLow,
    SmaaMedium,
    SmaaHigh,
    Msaa4x,
}

impl AntiAliasingMode {
    pub const ALL: [Self; 6] = [
        Self::Off,
        Self::Fxaa,
        Self::SmaaLow,
        Self::SmaaMedium,
        Self::SmaaHigh,
        Self::Msaa4x,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Fxaa => "FXAA",
            Self::SmaaLow => "SMAA Low",
            Self::SmaaMedium => "SMAA Medium",
            Self::SmaaHigh => "SMAA High",
            Self::Msaa4x => "MSAA 4x",
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum AnisotropicLevel {
    Trilinear,
    X2,
    X4,
    X8,
    #[default]
    X16,
}

impl AnisotropicLevel {
    pub const ALL: [Self; 5] = [Self::Trilinear, Self::X2, Self::X4, Self::X8, Self::X16];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Trilinear => "Trilinear",
            Self::X2 => "2x",
            Self::X4 => "4x",
            Self::X8 => "8x",
            Self::X16 => "16x",
        }
    }

    pub const fn clamp_value(self) -> u16 {
        match self {
            Self::Trilinear => 1,
            Self::X2 => 2,
            Self::X4 => 4,
            Self::X8 => 8,
            Self::X16 => 16,
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum ShadowQuality {
    Off,
    Low,
    Medium,
    #[default]
    High,
    Ultra,
}

impl ShadowQuality {
    pub const ALL: [Self; 5] = [Self::Off, Self::Low, Self::Medium, Self::High, Self::Ultra];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::Ultra => "Ultra",
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum QualityLevelWithOff {
    Off,
    Low,
    Medium,
    #[default]
    High,
}

impl QualityLevelWithOff {
    pub const ALL: [Self; 4] = [Self::Off, Self::Low, Self::Medium, Self::High];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum QualityLevel {
    Low,
    Medium,
    #[default]
    High,
    Ultra,
}

impl QualityLevel {
    pub const ALL: [Self; 4] = [Self::Low, Self::Medium, Self::High, Self::Ultra];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::Ultra => "Ultra",
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum TonemappingMode {
    #[default]
    TonyMcMapface,
    AcesFitted,
    AgX,
    Reinhard,
    None,
}

impl TonemappingMode {
    pub const ALL: [Self; 5] = [
        Self::TonyMcMapface,
        Self::AcesFitted,
        Self::AgX,
        Self::Reinhard,
        Self::None,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::TonyMcMapface => "TonyMcMapface",
            Self::AcesFitted => "ACES Fitted",
            Self::AgX => "AgX",
            Self::Reinhard => "Reinhard",
            Self::None => "None",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphicsSettings {
    pub preset: GraphicsPreset,
    pub world_scale_profile: ProductionFrontendProfileId,
    pub anti_aliasing: AntiAliasingMode,
    pub sharpening_percent: u8,
    pub anisotropic_filtering: AnisotropicLevel,
    pub shadow_quality: ShadowQuality,
    pub soft_contact_shadows: bool,
    pub ambient_occlusion: QualityLevelWithOff,
    pub atmospheric_fog: QualityLevelWithOff,
    pub view_distance: QualityLevel,
    pub foliage_density: ShadowQuality,
    pub effects_quality: QualityLevelWithOff,
    pub water_shader_quality: QualityLevel,
    pub tonemapping: TonemappingMode,
    pub vignette: bool,
}

impl Default for GraphicsSettings {
    fn default() -> Self {
        Self::for_preset(
            GraphicsPreset::High,
            ProductionFrontendProfileId::MinSpecComfort1080p,
        )
    }
}

impl GraphicsSettings {
    pub fn for_preset(
        preset: GraphicsPreset,
        world_scale_profile: ProductionFrontendProfileId,
    ) -> Self {
        match preset {
            GraphicsPreset::Low => Self {
                preset: GraphicsPreset::Low,
                world_scale_profile,
                anti_aliasing: AntiAliasingMode::Off,
                sharpening_percent: 0,
                anisotropic_filtering: AnisotropicLevel::X2,
                shadow_quality: ShadowQuality::Off,
                soft_contact_shadows: true,
                ambient_occlusion: QualityLevelWithOff::Off,
                atmospheric_fog: QualityLevelWithOff::Low,
                view_distance: QualityLevel::Low,
                foliage_density: ShadowQuality::Low,
                effects_quality: QualityLevelWithOff::Low,
                water_shader_quality: QualityLevel::Low,
                tonemapping: TonemappingMode::TonyMcMapface,
                vignette: false,
            },
            GraphicsPreset::Medium => Self {
                preset: GraphicsPreset::Medium,
                world_scale_profile,
                anti_aliasing: AntiAliasingMode::Fxaa,
                sharpening_percent: 0,
                anisotropic_filtering: AnisotropicLevel::X4,
                shadow_quality: ShadowQuality::Medium,
                soft_contact_shadows: true,
                ambient_occlusion: QualityLevelWithOff::Medium,
                atmospheric_fog: QualityLevelWithOff::Medium,
                view_distance: QualityLevel::Medium,
                foliage_density: ShadowQuality::Medium,
                effects_quality: QualityLevelWithOff::Medium,
                water_shader_quality: QualityLevel::Medium,
                tonemapping: TonemappingMode::TonyMcMapface,
                vignette: false,
            },
            GraphicsPreset::High | GraphicsPreset::Custom => Self {
                preset: GraphicsPreset::High,
                world_scale_profile,
                anti_aliasing: AntiAliasingMode::Fxaa,
                sharpening_percent: 0,
                anisotropic_filtering: AnisotropicLevel::X16,
                shadow_quality: ShadowQuality::High,
                soft_contact_shadows: true,
                ambient_occlusion: QualityLevelWithOff::High,
                atmospheric_fog: QualityLevelWithOff::Medium,
                view_distance: QualityLevel::High,
                foliage_density: ShadowQuality::High,
                effects_quality: QualityLevelWithOff::High,
                water_shader_quality: QualityLevel::High,
                tonemapping: TonemappingMode::TonyMcMapface,
                vignette: false,
            },
            GraphicsPreset::Ultra => Self {
                preset: GraphicsPreset::Ultra,
                world_scale_profile,
                anti_aliasing: AntiAliasingMode::SmaaHigh,
                sharpening_percent: 0,
                anisotropic_filtering: AnisotropicLevel::X16,
                shadow_quality: ShadowQuality::Ultra,
                soft_contact_shadows: true,
                ambient_occlusion: QualityLevelWithOff::High,
                atmospheric_fog: QualityLevelWithOff::High,
                view_distance: QualityLevel::Ultra,
                foliage_density: ShadowQuality::Ultra,
                effects_quality: QualityLevelWithOff::High,
                water_shader_quality: QualityLevel::Ultra,
                tonemapping: TonemappingMode::TonyMcMapface,
                vignette: false,
            },
        }
    }

    pub fn apply_preset(&mut self, preset: GraphicsPreset) {
        if preset == GraphicsPreset::Custom {
            self.preset = GraphicsPreset::Custom;
            return;
        }
        *self = Self::for_preset(preset, self.world_scale_profile);
    }

    pub fn matches_quality_of(&self, other: &Self) -> bool {
        self.anti_aliasing == other.anti_aliasing
            && self.sharpening_percent == other.sharpening_percent
            && self.anisotropic_filtering == other.anisotropic_filtering
            && self.shadow_quality == other.shadow_quality
            && self.soft_contact_shadows == other.soft_contact_shadows
            && self.ambient_occlusion == other.ambient_occlusion
            && self.atmospheric_fog == other.atmospheric_fog
            && self.view_distance == other.view_distance
            && self.foliage_density == other.foliage_density
            && self.effects_quality == other.effects_quality
            && self.water_shader_quality == other.water_shader_quality
            && self.tonemapping == other.tonemapping
            && self.vignette == other.vignette
    }

    pub fn sync_preset_from_subsettings(&mut self) {
        for candidate in GraphicsPreset::SELECTABLE {
            let reference = Self::for_preset(candidate, self.world_scale_profile);
            if self.matches_quality_of(&reference) {
                self.preset = candidate;
                return;
            }
        }
        self.preset = GraphicsPreset::Custom;
    }

    pub fn sanitize(&mut self) {
        self.sharpening_percent = self.sharpening_percent.min(100);
        self.sync_preset_from_subsettings();
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum DynamicRangeMode {
    Wide,
    #[default]
    Standard,
    NightMode,
}

impl DynamicRangeMode {
    pub const ALL: [Self; 3] = [Self::Wide, Self::Standard, Self::NightMode];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Wide => "Wide / Cinema",
            Self::Standard => "Standard",
            Self::NightMode => "Night Mode",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioSettings {
    pub master_volume: u8,
    pub master_muted: bool,
    pub music_volume: u8,
    pub music_muted: bool,
    pub sfx_volume: u8,
    pub sfx_muted: bool,
    pub voice_volume: u8,
    pub voice_muted: bool,
    pub ambient_volume: u8,
    pub ambient_muted: bool,
    pub ui_volume: u8,
    pub ui_muted: bool,
    pub dynamic_range: DynamicRangeMode,
    pub spatial_audio: bool,
    pub mono_audio: bool,
    pub mute_when_unfocused: bool,
}

impl Default for AudioSettings {
    fn default() -> Self {
        Self {
            master_volume: 100,
            master_muted: false,
            music_volume: 70,
            music_muted: false,
            sfx_volume: 100,
            sfx_muted: false,
            voice_volume: 100,
            voice_muted: false,
            ambient_volume: 80,
            ambient_muted: false,
            ui_volume: 80,
            ui_muted: false,
            dynamic_range: DynamicRangeMode::Standard,
            spatial_audio: true,
            mono_audio: false,
            mute_when_unfocused: true,
        }
    }
}

impl AudioSettings {
    pub fn sanitize(&mut self) {
        self.master_volume = self.master_volume.min(100);
        self.music_volume = self.music_volume.min(100);
        self.sfx_volume = self.sfx_volume.min(100);
        self.voice_volume = self.voice_volume.min(100);
        self.ambient_volume = self.ambient_volume.min(100);
        self.ui_volume = self.ui_volume.min(100);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BindableKey {
    KeyA,
    KeyB,
    KeyC,
    KeyD,
    KeyE,
    KeyF,
    KeyG,
    KeyH,
    KeyI,
    KeyJ,
    KeyK,
    KeyL,
    KeyM,
    KeyN,
    KeyO,
    KeyP,
    KeyQ,
    KeyR,
    KeyS,
    KeyT,
    KeyU,
    KeyV,
    KeyW,
    KeyX,
    KeyY,
    KeyZ,
    Digit0,
    Digit1,
    Digit2,
    Digit3,
    Digit4,
    Digit5,
    Digit6,
    Digit7,
    Digit8,
    Digit9,
    ArrowUp,
    ArrowDown,
    ArrowLeft,
    ArrowRight,
    Space,
    Enter,
    NumpadEnter,
    Tab,
    Home,
    End,
    PageUp,
    PageDown,
    Insert,
    BracketLeft,
    BracketRight,
    Comma,
    Period,
    Slash,
    Semicolon,
    Minus,
    Equal,
    F1,
    F2,
    F3,
    F4,
    F5,
    F6,
    F7,
    F8,
    F9,
    F10,
    F11,
    F12,
}

impl BindableKey {
    pub const fn label(self) -> &'static str {
        match self {
            Self::KeyA => "A",
            Self::KeyB => "B",
            Self::KeyC => "C",
            Self::KeyD => "D",
            Self::KeyE => "E",
            Self::KeyF => "F",
            Self::KeyG => "G",
            Self::KeyH => "H",
            Self::KeyI => "I",
            Self::KeyJ => "J",
            Self::KeyK => "K",
            Self::KeyL => "L",
            Self::KeyM => "M",
            Self::KeyN => "N",
            Self::KeyO => "O",
            Self::KeyP => "P",
            Self::KeyQ => "Q",
            Self::KeyR => "R",
            Self::KeyS => "S",
            Self::KeyT => "T",
            Self::KeyU => "U",
            Self::KeyV => "V",
            Self::KeyW => "W",
            Self::KeyX => "X",
            Self::KeyY => "Y",
            Self::KeyZ => "Z",
            Self::Digit0 => "0",
            Self::Digit1 => "1",
            Self::Digit2 => "2",
            Self::Digit3 => "3",
            Self::Digit4 => "4",
            Self::Digit5 => "5",
            Self::Digit6 => "6",
            Self::Digit7 => "7",
            Self::Digit8 => "8",
            Self::Digit9 => "9",
            Self::ArrowUp => "Up",
            Self::ArrowDown => "Down",
            Self::ArrowLeft => "Left",
            Self::ArrowRight => "Right",
            Self::Space => "Space",
            Self::Enter => "Enter",
            Self::NumpadEnter => "NumEnter",
            Self::Tab => "Tab",
            Self::Home => "Home",
            Self::End => "End",
            Self::PageUp => "PgUp",
            Self::PageDown => "PgDn",
            Self::Insert => "Ins",
            Self::BracketLeft => "[",
            Self::BracketRight => "]",
            Self::Comma => ",",
            Self::Period => ".",
            Self::Slash => "/",
            Self::Semicolon => ";",
            Self::Minus => "-",
            Self::Equal => "=",
            Self::F1 => "F1",
            Self::F2 => "F2",
            Self::F3 => "F3",
            Self::F4 => "F4",
            Self::F5 => "F5",
            Self::F6 => "F6",
            Self::F7 => "F7",
            Self::F8 => "F8",
            Self::F9 => "F9",
            Self::F10 => "F10",
            Self::F11 => "F11",
            Self::F12 => "F12",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum GameActionCategory {
    Camera,
    Care,
    Simulation,
    Tools,
}

impl GameActionCategory {
    pub const ALL: [Self; 4] = [Self::Camera, Self::Care, Self::Simulation, Self::Tools];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Camera => "Camera & Navigation",
            Self::Care => "Creature Care & World",
            Self::Simulation => "Simulation & Saves",
            Self::Tools => "Tools & Speech",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum GameAction {
    PanUp,
    PanDown,
    PanLeft,
    PanRight,
    CameraIsometric,
    CameraOrbit,
    CameraReset,
    FollowToggle,
    FindCreature,
    NextCreature,
    PrevCreature,
    UrgentCreature,
    PlaceFood,
    MoveFood,
    Pet,
    OfferToy,
    Praise,
    Scold,
    Slap,
    OpenSpeech,
    GardenTool,
    Fieldglass,
    PlayPause,
    Speed1x,
    Speed2x,
    Speed4x,
    SpeedMax,
    OpenMap,
    OpenFamily,
    QuickSave,
    QuickLoad,
    PhotoShutter,
    GardenSurvey,
    ToggleHelp,
    SpeechNarration,
    SpeechTranslation,
}

impl GameAction {
    pub const ALL: [Self; 36] = [
        Self::PanUp,
        Self::PanDown,
        Self::PanLeft,
        Self::PanRight,
        Self::CameraIsometric,
        Self::CameraOrbit,
        Self::CameraReset,
        Self::FollowToggle,
        Self::FindCreature,
        Self::NextCreature,
        Self::PrevCreature,
        Self::UrgentCreature,
        Self::PlaceFood,
        Self::MoveFood,
        Self::Pet,
        Self::OfferToy,
        Self::Praise,
        Self::Scold,
        Self::Slap,
        Self::OpenSpeech,
        Self::GardenTool,
        Self::Fieldglass,
        Self::PlayPause,
        Self::Speed1x,
        Self::Speed2x,
        Self::Speed4x,
        Self::SpeedMax,
        Self::OpenMap,
        Self::OpenFamily,
        Self::QuickSave,
        Self::QuickLoad,
        Self::PhotoShutter,
        Self::GardenSurvey,
        Self::ToggleHelp,
        Self::SpeechNarration,
        Self::SpeechTranslation,
    ];

    pub const fn category(self) -> GameActionCategory {
        match self {
            Self::PanUp
            | Self::PanDown
            | Self::PanLeft
            | Self::PanRight
            | Self::CameraIsometric
            | Self::CameraOrbit
            | Self::CameraReset
            | Self::FollowToggle
            | Self::FindCreature
            | Self::NextCreature
            | Self::PrevCreature
            | Self::UrgentCreature => GameActionCategory::Camera,
            Self::PlaceFood
            | Self::MoveFood
            | Self::Pet
            | Self::OfferToy
            | Self::Praise
            | Self::Scold
            | Self::Slap
            | Self::OpenSpeech
            | Self::GardenTool
            | Self::Fieldglass => GameActionCategory::Care,
            Self::PlayPause
            | Self::Speed1x
            | Self::Speed2x
            | Self::Speed4x
            | Self::SpeedMax
            | Self::QuickSave
            | Self::QuickLoad => GameActionCategory::Simulation,
            Self::OpenMap
            | Self::OpenFamily
            | Self::PhotoShutter
            | Self::GardenSurvey
            | Self::ToggleHelp
            | Self::SpeechNarration
            | Self::SpeechTranslation => GameActionCategory::Tools,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::PanUp => "Pan Camera Up",
            Self::PanDown => "Pan Camera Down",
            Self::PanLeft => "Pan Camera Left",
            Self::PanRight => "Pan Camera Right",
            Self::CameraIsometric => "Isometric View",
            Self::CameraOrbit => "Orbit View",
            Self::CameraReset => "Reset Camera View",
            Self::FollowToggle => "Toggle Follow",
            Self::FindCreature => "Find Creature",
            Self::NextCreature => "Next Creature",
            Self::PrevCreature => "Previous Creature",
            Self::UrgentCreature => "Most Urgent Creature",
            Self::PlaceFood => "Place Food",
            Self::MoveFood => "Move Loose Food",
            Self::Pet => "Pet Creature",
            Self::OfferToy => "Offer / Roll Toy",
            Self::Praise => "Praise Creature",
            Self::Scold => "Scold Creature",
            Self::Slap => "Boundary Tap",
            Self::OpenSpeech => "Open Speech Bar",
            Self::GardenTool => "Garden Tool",
            Self::Fieldglass => "Fieldglass",
            Self::PlayPause => "Play / Pause",
            Self::Speed1x => "Speed 1x",
            Self::Speed2x => "Speed 2x",
            Self::Speed4x => "Speed 4x",
            Self::SpeedMax => "Speed Max",
            Self::OpenMap => "Island Map",
            Self::OpenFamily => "Family Tree",
            Self::QuickSave => "Quick Save",
            Self::QuickLoad => "Quick Load",
            Self::PhotoShutter => "Take Photograph",
            Self::GardenSurvey => "Garden Survey",
            Self::ToggleHelp => "Toggle Help",
            Self::SpeechNarration => "Cycle Speech Freq",
            Self::SpeechTranslation => "Toggle Translation",
        }
    }

    pub const fn default_slot(self) -> KeyBindingSlot {
        let (primary, secondary) = match self {
            Self::PanUp => (Some(BindableKey::ArrowUp), None),
            Self::PanDown => (Some(BindableKey::ArrowDown), None),
            Self::PanLeft => (Some(BindableKey::ArrowLeft), None),
            Self::PanRight => (Some(BindableKey::ArrowRight), None),
            Self::CameraIsometric => (Some(BindableKey::KeyI), None),
            Self::CameraOrbit => (Some(BindableKey::KeyO), None),
            Self::CameraReset => (Some(BindableKey::KeyR), None),
            Self::FollowToggle => (Some(BindableKey::KeyF), None),
            Self::FindCreature => (Some(BindableKey::Home), None),
            Self::NextCreature => (Some(BindableKey::PageDown), Some(BindableKey::Tab)),
            Self::PrevCreature => (Some(BindableKey::PageUp), None),
            Self::UrgentCreature => (Some(BindableKey::KeyN), None),
            Self::PlaceFood => (Some(BindableKey::KeyE), None),
            Self::MoveFood => (Some(BindableKey::KeyG), None),
            Self::Pet => (Some(BindableKey::KeyC), None),
            Self::OfferToy => (Some(BindableKey::KeyJ), None),
            Self::Praise => (Some(BindableKey::KeyK), None),
            Self::Scold => (Some(BindableKey::KeyV), None),
            Self::Slap => (Some(BindableKey::KeyB), None),
            Self::OpenSpeech => (Some(BindableKey::Enter), Some(BindableKey::NumpadEnter)),
            Self::GardenTool => (Some(BindableKey::KeyU), None),
            Self::Fieldglass => (Some(BindableKey::KeyZ), None),
            Self::PlayPause => (Some(BindableKey::Space), Some(BindableKey::KeyP)),
            Self::Speed1x => (Some(BindableKey::Digit1), Some(BindableKey::BracketLeft)),
            Self::Speed2x => (Some(BindableKey::Digit2), None),
            Self::Speed4x => (Some(BindableKey::Digit4), None),
            Self::SpeedMax => (Some(BindableKey::BracketRight), None),
            Self::OpenMap => (Some(BindableKey::KeyM), None),
            Self::OpenFamily => (Some(BindableKey::KeyY), None),
            Self::QuickSave => (Some(BindableKey::KeyS), None),
            Self::QuickLoad => (Some(BindableKey::KeyL), None),
            Self::PhotoShutter => (Some(BindableKey::F5), None),
            Self::GardenSurvey => (Some(BindableKey::F6), None),
            Self::ToggleHelp => (Some(BindableKey::F1), None),
            Self::SpeechNarration => (Some(BindableKey::F7), None),
            Self::SpeechTranslation => (Some(BindableKey::F8), None),
        };
        KeyBindingSlot { primary, secondary }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BindingSlotIndex {
    Primary,
    Secondary,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyBindingSlot {
    pub primary: Option<BindableKey>,
    pub secondary: Option<BindableKey>,
}

impl KeyBindingSlot {
    pub fn get(self, slot: BindingSlotIndex) -> Option<BindableKey> {
        match slot {
            BindingSlotIndex::Primary => self.primary,
            BindingSlotIndex::Secondary => self.secondary,
        }
    }

    pub fn set(&mut self, slot: BindingSlotIndex, key: Option<BindableKey>) {
        match slot {
            BindingSlotIndex::Primary => self.primary = key,
            BindingSlotIndex::Secondary => self.secondary = key,
        }
    }
}

pub fn default_keybindings() -> BTreeMap<GameAction, KeyBindingSlot> {
    GameAction::ALL
        .into_iter()
        .map(|action| (action, action.default_slot()))
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct KeyboardMouseSettings {
    pub pan_sensitivity: u16,
    pub drag_sensitivity_x: u16,
    pub drag_sensitivity_y: u16,
    pub link_drag_xy: bool,
    pub zoom_sensitivity: u16,
    pub edge_scrolling: bool,
    pub invert_drag_x: bool,
    pub invert_drag_y: bool,
    pub invert_zoom: bool,
    pub keybindings: BTreeMap<GameAction, KeyBindingSlot>,
}

impl Default for KeyboardMouseSettings {
    fn default() -> Self {
        Self {
            pan_sensitivity: 100,
            drag_sensitivity_x: 100,
            drag_sensitivity_y: 100,
            link_drag_xy: true,
            zoom_sensitivity: 100,
            edge_scrolling: true,
            invert_drag_x: false,
            invert_drag_y: false,
            invert_zoom: false,
            keybindings: default_keybindings(),
        }
    }
}

impl KeyboardMouseSettings {
    pub fn sanitize(&mut self) {
        self.pan_sensitivity = self.pan_sensitivity.clamp(20, 300);
        self.drag_sensitivity_x = self.drag_sensitivity_x.clamp(20, 300);
        self.drag_sensitivity_y = self.drag_sensitivity_y.clamp(20, 300);
        if self.link_drag_xy {
            self.drag_sensitivity_y = self.drag_sensitivity_x;
        }
        self.zoom_sensitivity = self.zoom_sensitivity.clamp(20, 300);
        // Only migrate the old, untouched Max shortcut. New defaults must
        // never take a key that a player already assigned to another action.
        if !self.keybindings.contains_key(&GameAction::Speed2x)
            && self.keybindings.get(&GameAction::SpeedMax)
                == Some(&KeyBindingSlot {
                    primary: Some(BindableKey::Digit2),
                    secondary: Some(BindableKey::BracketRight),
                })
        {
            self.keybindings
                .insert(GameAction::SpeedMax, GameAction::SpeedMax.default_slot());
        }
        for action in GameAction::ALL {
            if self.keybindings.contains_key(&action) {
                continue;
            }
            let free = |key: &BindableKey| {
                !self
                    .keybindings
                    .values()
                    .any(|s| s.primary == Some(*key) || s.secondary == Some(*key))
            };
            let mut slot = action.default_slot();
            slot.primary = slot.primary.filter(free);
            slot.secondary = slot.secondary.filter(free);
            self.keybindings.insert(action, slot);
        }
    }

    pub fn slot_for(&self, action: GameAction) -> KeyBindingSlot {
        self.keybindings
            .get(&action)
            .copied()
            .unwrap_or_else(|| action.default_slot())
    }

    pub fn clear_key(&mut self, action: GameAction, slot: BindingSlotIndex) {
        let entry = self
            .keybindings
            .entry(action)
            .or_insert_with(|| action.default_slot());
        entry.set(slot, None);
    }

    /// Rebinds `action` slot `slot` to `new_key`, swapping/clearing any duplicate conflict
    /// across other actions (returns a human-readable notice if a conflict was resolved).
    pub fn rebind_key(
        &mut self,
        action: GameAction,
        slot: BindingSlotIndex,
        new_key: BindableKey,
    ) -> Option<String> {
        let previous = self.slot_for(action).get(slot);
        if previous == Some(new_key) {
            return None;
        }
        let mut conflict = None;
        for (&other_action, other_slot) in &mut self.keybindings {
            if other_action == action {
                let other_idx = match slot {
                    BindingSlotIndex::Primary => BindingSlotIndex::Secondary,
                    BindingSlotIndex::Secondary => BindingSlotIndex::Primary,
                };
                if other_slot.get(other_idx) == Some(new_key) {
                    other_slot.set(other_idx, previous);
                }
                continue;
            }
            for other_idx in [BindingSlotIndex::Primary, BindingSlotIndex::Secondary] {
                if other_slot.get(other_idx) == Some(new_key) {
                    other_slot.set(other_idx, previous);
                    conflict = Some(format!(
                        "{} swapped with {}",
                        new_key.label(),
                        other_action.label()
                    ));
                }
            }
        }
        let entry = self
            .keybindings
            .entry(action)
            .or_insert_with(|| action.default_slot());
        entry.set(slot, Some(new_key));
        conflict
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum ControllerPromptStyle {
    #[default]
    AutoDetect,
    Xbox,
    PlayStation,
    NintendoSwitch,
    Generic,
}

impl ControllerPromptStyle {
    pub const ALL: [Self; 5] = [
        Self::AutoDetect,
        Self::Xbox,
        Self::PlayStation,
        Self::NintendoSwitch,
        Self::Generic,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::AutoDetect => "Auto-Detect",
            Self::Xbox => "Xbox",
            Self::PlayStation => "PlayStation",
            Self::NintendoSwitch => "Nintendo Switch",
            Self::Generic => "Generic",
        }
    }

    pub const fn confirm_glyph(self) -> &'static str {
        match self {
            Self::AutoDetect | Self::Xbox => "A",
            Self::PlayStation => "Cross",
            Self::NintendoSwitch => "B",
            Self::Generic => "Btn 1",
        }
    }

    pub const fn back_glyph(self) -> &'static str {
        match self {
            Self::AutoDetect | Self::Xbox => "B",
            Self::PlayStation => "Circle",
            Self::NintendoSwitch => "A",
            Self::Generic => "Btn 2",
        }
    }

    pub const fn apply_glyph(self) -> &'static str {
        match self {
            Self::AutoDetect | Self::Xbox => "X",
            Self::PlayStation => "Square",
            Self::NintendoSwitch => "Y",
            Self::Generic => "Btn 3",
        }
    }

    pub const fn reset_glyph(self) -> &'static str {
        match self {
            Self::AutoDetect | Self::Xbox => "Y",
            Self::PlayStation => "Triangle",
            Self::NintendoSwitch => "X",
            Self::Generic => "Btn 4",
        }
    }

    pub const fn tab_prev_glyph(self) -> &'static str {
        match self {
            Self::PlayStation | Self::Generic => "L1",
            Self::NintendoSwitch => "L",
            _ => "LB",
        }
    }

    pub const fn tab_next_glyph(self) -> &'static str {
        match self {
            Self::PlayStation | Self::Generic => "R1",
            Self::NintendoSwitch => "R",
            _ => "RB",
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum ControllerScheme {
    #[default]
    Default,
    Southpaw,
    Custom,
}

impl ControllerScheme {
    pub const ALL: [Self; 3] = [Self::Default, Self::Southpaw, Self::Custom];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Default => "Default",
            Self::Southpaw => "Southpaw",
            Self::Custom => "Custom",
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum StickResponseCurve {
    #[default]
    Standard,
    Linear,
    Dynamic,
}

impl StickResponseCurve {
    pub const ALL: [Self; 3] = [Self::Standard, Self::Linear, Self::Dynamic];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Standard => "Standard",
            Self::Linear => "Linear",
            Self::Dynamic => "Dynamic (S-Curve)",
        }
    }

    pub fn shape_axis(self, raw: f32, inner_deadzone: f32, outer_deadzone: f32) -> f32 {
        if !raw.is_finite() {
            return 0.0;
        }
        let inner = inner_deadzone.clamp(0.0, 0.45);
        let outer = outer_deadzone.clamp(inner + 0.05, 1.0);
        let abs = raw.abs();
        if abs <= inner {
            return 0.0;
        }
        let norm = ((abs - inner) / (outer - inner)).clamp(0.0, 1.0);
        let curved = match self {
            Self::Linear => norm,
            Self::Standard => norm * norm,
            Self::Dynamic => norm * norm * (3.0 - 2.0 * norm),
        };
        curved.copysign(raw)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BindableGamepadButton {
    South,
    East,
    West,
    North,
    LeftBumper,
    RightBumper,
    LeftTrigger2,
    RightTrigger2,
    LeftThumb,
    RightThumb,
    Select,
    Start,
    DPadUp,
    DPadDown,
    DPadLeft,
    DPadRight,
}

impl BindableGamepadButton {
    pub fn label_for(self, style: ControllerPromptStyle) -> &'static str {
        match (self, style) {
            (Self::South, ControllerPromptStyle::PlayStation) => "Cross",
            (Self::South, ControllerPromptStyle::NintendoSwitch) => "B",
            (Self::South, ControllerPromptStyle::Generic) => "Btn 1",
            (Self::South, _) => "A",
            (Self::East, ControllerPromptStyle::PlayStation) => "Circle",
            (Self::East, ControllerPromptStyle::NintendoSwitch) => "A",
            (Self::East, ControllerPromptStyle::Generic) => "Btn 2",
            (Self::East, _) => "B",
            (Self::West, ControllerPromptStyle::PlayStation) => "Square",
            (Self::West, ControllerPromptStyle::NintendoSwitch) => "Y",
            (Self::West, ControllerPromptStyle::Generic) => "Btn 3",
            (Self::West, _) => "X",
            (Self::North, ControllerPromptStyle::PlayStation) => "Triangle",
            (Self::North, ControllerPromptStyle::NintendoSwitch) => "X",
            (Self::North, ControllerPromptStyle::Generic) => "Btn 4",
            (Self::North, _) => "Y",
            (
                Self::LeftBumper,
                ControllerPromptStyle::PlayStation | ControllerPromptStyle::Generic,
            ) => "L1",
            (Self::LeftBumper, ControllerPromptStyle::NintendoSwitch) => "L",
            (Self::LeftBumper, _) => "LB",
            (
                Self::RightBumper,
                ControllerPromptStyle::PlayStation | ControllerPromptStyle::Generic,
            ) => "R1",
            (Self::RightBumper, ControllerPromptStyle::NintendoSwitch) => "R",
            (Self::RightBumper, _) => "RB",
            (
                Self::LeftTrigger2,
                ControllerPromptStyle::PlayStation | ControllerPromptStyle::Generic,
            ) => "L2",
            (Self::LeftTrigger2, ControllerPromptStyle::NintendoSwitch) => "ZL",
            (Self::LeftTrigger2, _) => "LT",
            (
                Self::RightTrigger2,
                ControllerPromptStyle::PlayStation | ControllerPromptStyle::Generic,
            ) => "R2",
            (Self::RightTrigger2, ControllerPromptStyle::NintendoSwitch) => "ZR",
            (Self::RightTrigger2, _) => "RT",
            (Self::LeftThumb, ControllerPromptStyle::PlayStation) => "L3",
            (Self::LeftThumb, ControllerPromptStyle::Generic) => "L-Stick",
            (Self::LeftThumb, _) => "LS",
            (Self::RightThumb, ControllerPromptStyle::PlayStation) => "R3",
            (Self::RightThumb, ControllerPromptStyle::Generic) => "R-Stick",
            (Self::RightThumb, _) => "RS",
            (Self::Select, ControllerPromptStyle::PlayStation) => "Create",
            (Self::Select, ControllerPromptStyle::NintendoSwitch) => "Minus",
            (Self::Select, ControllerPromptStyle::Generic) => "Back",
            (Self::Select, _) => "View",
            (Self::Start, ControllerPromptStyle::PlayStation) => "Options",
            (Self::Start, ControllerPromptStyle::NintendoSwitch) => "Plus",
            (Self::Start, ControllerPromptStyle::Generic) => "Start",
            (Self::Start, _) => "Menu",
            (Self::DPadUp, _) => "D-Pad Up",
            (Self::DPadDown, _) => "D-Pad Down",
            (Self::DPadLeft, _) => "D-Pad Left",
            (Self::DPadRight, _) => "D-Pad Right",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum GamepadAction {
    Confirm,
    Back,
    PlayPause,
    NextCreature,
    PrevCreature,
    UrgentCreature,
    FollowToggle,
    ResetView,
    QuickPet,
    OpenMap,
    OpenMenu,
}

impl GamepadAction {
    pub const ALL: [Self; 11] = [
        Self::Confirm,
        Self::Back,
        Self::PlayPause,
        Self::NextCreature,
        Self::PrevCreature,
        Self::UrgentCreature,
        Self::FollowToggle,
        Self::ResetView,
        Self::QuickPet,
        Self::OpenMap,
        Self::OpenMenu,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Confirm => "Select / Confirm",
            Self::Back => "Cancel / Back",
            Self::PlayPause => "Play / Pause",
            Self::NextCreature => "Next Creature",
            Self::PrevCreature => "Previous Creature",
            Self::UrgentCreature => "Most Urgent Creature",
            Self::FollowToggle => "Toggle Follow",
            Self::ResetView => "Reset Camera View",
            Self::QuickPet => "Pet Selected Creature",
            Self::OpenMap => "Island Map",
            Self::OpenMenu => "Open / Close Menu",
        }
    }

    pub const fn default_button(self) -> BindableGamepadButton {
        match self {
            Self::Confirm => BindableGamepadButton::South,
            Self::Back => BindableGamepadButton::East,
            Self::PlayPause => BindableGamepadButton::West,
            Self::NextCreature => BindableGamepadButton::RightBumper,
            Self::PrevCreature => BindableGamepadButton::LeftBumper,
            Self::UrgentCreature => BindableGamepadButton::North,
            Self::FollowToggle => BindableGamepadButton::RightThumb,
            Self::ResetView => BindableGamepadButton::LeftThumb,
            Self::QuickPet => BindableGamepadButton::DPadUp,
            Self::OpenMap => BindableGamepadButton::Select,
            Self::OpenMenu => BindableGamepadButton::Start,
        }
    }
}

pub fn default_gamepad_map() -> BTreeMap<GamepadAction, Option<BindableGamepadButton>> {
    GamepadAction::ALL
        .into_iter()
        .map(|action| (action, Some(action.default_button())))
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ControllerSettings {
    pub button_prompts: ControllerPromptStyle,
    pub control_scheme: ControllerScheme,
    #[serde(default)]
    pub swap_sticks: bool,
    pub stick_sensitivity_x: u8,
    pub stick_sensitivity_y: u8,
    pub invert_stick_x: bool,
    pub invert_stick_y: bool,
    pub invert_zoom: bool,
    pub response_curve: StickResponseCurve,
    pub left_deadzone_inner: u8,
    pub left_deadzone_outer: u8,
    pub right_deadzone_inner: u8,
    pub right_deadzone_outer: u8,
    pub trigger_deadzone: u8,
    pub vibration_enabled: bool,
    pub vibration_intensity: u8,
    pub button_map: BTreeMap<GamepadAction, Option<BindableGamepadButton>>,
}

impl Default for ControllerSettings {
    fn default() -> Self {
        Self {
            button_prompts: ControllerPromptStyle::AutoDetect,
            control_scheme: ControllerScheme::Default,
            swap_sticks: false,
            stick_sensitivity_x: 100,
            stick_sensitivity_y: 100,
            invert_stick_x: false,
            invert_stick_y: false,
            invert_zoom: false,
            response_curve: StickResponseCurve::Standard,
            left_deadzone_inner: 12,
            left_deadzone_outer: 95,
            right_deadzone_inner: 12,
            right_deadzone_outer: 95,
            trigger_deadzone: 5,
            vibration_enabled: true,
            vibration_intensity: 100,
            button_map: default_gamepad_map(),
        }
    }
}

impl ControllerSettings {
    pub fn sanitize(&mut self) {
        self.stick_sensitivity_x = self.stick_sensitivity_x.clamp(10, 200);
        self.stick_sensitivity_y = self.stick_sensitivity_y.clamp(10, 200);
        self.left_deadzone_inner = self.left_deadzone_inner.min(40);
        self.left_deadzone_outer = self.left_deadzone_outer.clamp(70, 100);
        self.right_deadzone_inner = self.right_deadzone_inner.min(40);
        self.right_deadzone_outer = self.right_deadzone_outer.clamp(70, 100);
        self.trigger_deadzone = self.trigger_deadzone.min(50);
        self.vibration_intensity = self.vibration_intensity.min(100);
        if self.control_scheme == ControllerScheme::Southpaw {
            self.swap_sticks = true;
        } else if self.control_scheme == ControllerScheme::Default {
            self.swap_sticks = false;
        }
        for action in GamepadAction::ALL {
            self.button_map
                .entry(action)
                .or_insert_with(|| Some(action.default_button()));
        }
    }

    pub fn effective_swap_sticks(&self) -> bool {
        self.swap_sticks || self.control_scheme == ControllerScheme::Southpaw
    }

    pub fn set_control_scheme(&mut self, scheme: ControllerScheme) {
        self.control_scheme = scheme;
        match scheme {
            ControllerScheme::Default => self.swap_sticks = false,
            ControllerScheme::Southpaw => self.swap_sticks = true,
            ControllerScheme::Custom => {}
        }
    }

    pub fn button_for(&self, action: GamepadAction) -> Option<BindableGamepadButton> {
        self.button_map
            .get(&action)
            .copied()
            .unwrap_or_else(|| Some(action.default_button()))
    }

    pub fn clear_button(&mut self, action: GamepadAction) {
        let was_southpaw = self.effective_swap_sticks();
        self.swap_sticks = was_southpaw;
        self.button_map.insert(action, None);
        self.control_scheme = ControllerScheme::Custom;
    }

    pub fn rebind_button(
        &mut self,
        action: GamepadAction,
        button: BindableGamepadButton,
    ) -> Option<String> {
        let previous = self.button_for(action);
        if previous == Some(button) {
            return None;
        }
        let was_southpaw = self.effective_swap_sticks();
        let mut conflict = None;
        for (&other_action, other_btn) in &mut self.button_map {
            if other_action != action && *other_btn == Some(button) {
                *other_btn = previous;
                conflict = Some(format!(
                    "{} swapped with {}",
                    button.label_for(self.button_prompts),
                    other_action.label()
                ));
            }
        }
        self.swap_sticks = was_southpaw;
        self.button_map.insert(action, Some(button));
        self.control_scheme = ControllerScheme::Custom;
        conflict
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum DefaultPlaybackSpeed {
    #[default]
    OneX,
    MaxSpeed,
}

impl DefaultPlaybackSpeed {
    pub const ALL: [Self; 2] = [Self::OneX, Self::MaxSpeed];

    pub const fn label(self) -> &'static str {
        match self {
            Self::OneX => "1x (Normal)",
            Self::MaxSpeed => "Max Speed",
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum AutoSaveFrequency {
    Off,
    Every5Min,
    #[default]
    Every10Min,
    Every15Min,
}

impl AutoSaveFrequency {
    pub const ALL: [Self; 4] = [
        Self::Off,
        Self::Every5Min,
        Self::Every10Min,
        Self::Every15Min,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Every5Min => "Every 5 Min",
            Self::Every10Min => "Every 10 Min",
            Self::Every15Min => "Every 15 Min",
        }
    }

    pub const fn interval_seconds(self) -> Option<f32> {
        match self {
            Self::Off => None,
            Self::Every5Min => Some(300.0),
            Self::Every10Min => Some(600.0),
            Self::Every15Min => Some(900.0),
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum CameraViewMode {
    #[default]
    Isometric,
    Orbit,
}

impl CameraViewMode {
    pub const ALL: [Self; 2] = [Self::Isometric, Self::Orbit];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Isometric => "Isometric",
            Self::Orbit => "Orbit",
        }
    }

    pub const fn runtime_label(self) -> &'static str {
        match self {
            Self::Isometric => "orthographic-isometric",
            Self::Orbit => "orbit",
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum CameraDistancePreset {
    Close,
    #[default]
    Medium,
    Far,
}

impl CameraDistancePreset {
    pub const ALL: [Self; 3] = [Self::Close, Self::Medium, Self::Far];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Close => "Close",
            Self::Medium => "Medium",
            Self::Far => "Far",
        }
    }

    pub const fn scale_factor(self) -> f32 {
        match self {
            Self::Close => 0.70,
            Self::Medium => 1.0,
            Self::Far => 1.45,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GameplaySettings {
    pub pause_on_focus_loss: bool,
    pub default_speed: DefaultPlaybackSpeed,
    pub island_hatch_limit: u8,
    pub auto_save: AutoSaveFrequency,
    pub default_camera_mode: CameraViewMode,
    pub default_camera_distance: CameraDistancePreset,
    pub auto_follow_selection: bool,
    pub smooth_portrait_camera: bool,
    pub contextual_hints: bool,
    pub field_signs_footprints: bool,
    pub care_and_sleep_cues: bool,
}

impl Default for GameplaySettings {
    fn default() -> Self {
        Self {
            pause_on_focus_loss: true,
            default_speed: DefaultPlaybackSpeed::OneX,
            island_hatch_limit: alife_world::DEFAULT_ISLAND_HATCH_LIMIT,
            auto_save: AutoSaveFrequency::Every10Min,
            default_camera_mode: CameraViewMode::Isometric,
            default_camera_distance: CameraDistancePreset::Medium,
            auto_follow_selection: true,
            smooth_portrait_camera: true,
            contextual_hints: true,
            field_signs_footprints: true,
            care_and_sleep_cues: true,
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum HudPreset {
    #[default]
    Full,
    Minimal,
    Off,
    Custom,
}

impl HudPreset {
    pub const ALL: [Self; 4] = [Self::Full, Self::Minimal, Self::Off, Self::Custom];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Full => "Full",
            Self::Minimal => "Minimal",
            Self::Off => "Off",
            Self::Custom => "Custom",
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum SubtitlesMode {
    Off,
    SpeechOnly,
    #[default]
    FullWithTranslation,
}

impl SubtitlesMode {
    pub const ALL: [Self; 3] = [Self::Off, Self::SpeechOnly, Self::FullWithTranslation];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::SpeechOnly => "Speech Only",
            Self::FullWithTranslation => "Full + Translation",
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum SpeechFrequencySetting {
    Off,
    Sparse,
    #[default]
    Normal,
    Frequent,
}

impl SpeechFrequencySetting {
    pub const ALL: [Self; 4] = [Self::Off, Self::Sparse, Self::Normal, Self::Frequent];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Sparse => "Sparse",
            Self::Normal => "Normal",
            Self::Frequent => "Frequent",
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum SubtitleSize {
    Small,
    #[default]
    Medium,
    Large,
    ExtraLarge,
}

impl SubtitleSize {
    pub const ALL: [Self; 4] = [Self::Small, Self::Medium, Self::Large, Self::ExtraLarge];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Small => "Small",
            Self::Medium => "Medium",
            Self::Large => "Large",
            Self::ExtraLarge => "Extra Large",
        }
    }

    pub const fn font_px(self) -> f32 {
        match self {
            Self::Small => 14.0,
            Self::Medium => 17.0,
            Self::Large => 21.0,
            Self::ExtraLarge => 25.0,
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum SubtitleColor {
    #[default]
    Porcelain,
    White,
    Yellow,
    Cyan,
    Green,
}

impl SubtitleColor {
    pub const ALL: [Self; 5] = [
        Self::Porcelain,
        Self::White,
        Self::Yellow,
        Self::Cyan,
        Self::Green,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Porcelain => "Porcelain",
            Self::White => "White",
            Self::Yellow => "Yellow",
            Self::Cyan => "Cyan",
            Self::Green => "Green",
        }
    }

    pub const fn rgb(self) -> [f32; 3] {
        match self {
            Self::Porcelain => [1.0, 0.94, 0.80],
            Self::White => [0.98, 0.98, 0.98],
            Self::Yellow => [1.0, 0.90, 0.38],
            Self::Cyan => [0.56, 0.92, 0.95],
            Self::Green => [0.56, 0.92, 0.68],
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum PerformanceOverlayMode {
    #[default]
    Off,
    FpsOnly,
    Detailed,
}

impl PerformanceOverlayMode {
    pub const ALL: [Self; 3] = [Self::Off, Self::FpsOnly, Self::Detailed];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::FpsOnly => "FPS Only",
            Self::Detailed => "Detailed",
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum OverlayCorner {
    TopLeft,
    #[default]
    TopRight,
    BottomLeft,
    BottomRight,
}

impl OverlayCorner {
    pub const ALL: [Self; 4] = [
        Self::TopLeft,
        Self::TopRight,
        Self::BottomLeft,
        Self::BottomRight,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::TopLeft => "Top-Left",
            Self::TopRight => "Top-Right",
            Self::BottomLeft => "Bottom-Left",
            Self::BottomRight => "Bottom-Right",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct InterfaceSettings {
    pub ui_scale_percent: u8,
    pub hud_opacity_percent: u8,
    pub hud_preset: HudPreset,
    pub show_status_bar: bool,
    pub show_creature_panel: bool,
    pub show_care_dock: bool,
    pub show_corner_buttons: bool,
    pub show_focus_lantern: bool,
    pub subtitles_mode: SubtitlesMode,
    pub speech_frequency: SpeechFrequencySetting,
    pub subtitle_text_size: SubtitleSize,
    pub subtitle_bg_opacity_percent: u8,
    pub subtitle_speaker_names: bool,
    pub subtitle_text_color: SubtitleColor,
    pub performance_overlay: PerformanceOverlayMode,
    pub overlay_position: OverlayCorner,
}

impl Default for InterfaceSettings {
    fn default() -> Self {
        Self {
            ui_scale_percent: 100,
            hud_opacity_percent: 100,
            hud_preset: HudPreset::Full,
            show_status_bar: true,
            show_creature_panel: true,
            show_care_dock: true,
            show_corner_buttons: true,
            show_focus_lantern: true,
            subtitles_mode: SubtitlesMode::FullWithTranslation,
            speech_frequency: SpeechFrequencySetting::Normal,
            subtitle_text_size: SubtitleSize::Medium,
            subtitle_bg_opacity_percent: 60,
            subtitle_speaker_names: true,
            subtitle_text_color: SubtitleColor::Porcelain,
            performance_overlay: PerformanceOverlayMode::Off,
            overlay_position: OverlayCorner::TopRight,
        }
    }
}

impl InterfaceSettings {
    pub fn apply_hud_preset(&mut self, preset: HudPreset) {
        self.hud_preset = preset;
        match preset {
            HudPreset::Full => {
                self.show_status_bar = true;
                self.show_creature_panel = true;
                self.show_care_dock = true;
                self.show_corner_buttons = true;
                self.show_focus_lantern = true;
            }
            HudPreset::Minimal => {
                self.show_status_bar = false;
                self.show_creature_panel = true;
                self.show_care_dock = true;
                self.show_corner_buttons = true;
                self.show_focus_lantern = false;
            }
            HudPreset::Off => {
                self.show_status_bar = false;
                self.show_creature_panel = false;
                self.show_care_dock = false;
                self.show_corner_buttons = false;
                self.show_focus_lantern = false;
            }
            HudPreset::Custom => {}
        }
    }

    pub fn sync_hud_preset(&mut self) {
        self.hud_preset = if self.show_status_bar
            && self.show_creature_panel
            && self.show_care_dock
            && self.show_corner_buttons
            && self.show_focus_lantern
        {
            HudPreset::Full
        } else if !self.show_status_bar
            && self.show_creature_panel
            && self.show_care_dock
            && self.show_corner_buttons
            && !self.show_focus_lantern
        {
            HudPreset::Minimal
        } else if !self.show_status_bar
            && !self.show_creature_panel
            && !self.show_care_dock
            && !self.show_corner_buttons
            && !self.show_focus_lantern
        {
            HudPreset::Off
        } else {
            HudPreset::Custom
        };
    }

    pub fn sanitize(&mut self) {
        self.ui_scale_percent = self.ui_scale_percent.clamp(75, 150);
        self.hud_opacity_percent = self.hud_opacity_percent.clamp(25, 100);
        self.subtitle_bg_opacity_percent = self.subtitle_bg_opacity_percent.min(100);
        self.sync_hud_preset();
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum ColorblindMode {
    #[default]
    Off,
    Deuteranopia,
    Protanopia,
    Tritanopia,
}

impl ColorblindMode {
    pub const ALL: [Self; 4] = [
        Self::Off,
        Self::Deuteranopia,
        Self::Protanopia,
        Self::Tritanopia,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Deuteranopia => "Deuteranopia",
            Self::Protanopia => "Protanopia",
            Self::Tritanopia => "Tritanopia",
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum ColorblindScope {
    #[default]
    UiHudOnly,
    WorldAndUi,
}

impl ColorblindScope {
    pub const ALL: [Self; 2] = [Self::UiHudOnly, Self::WorldAndUi];

    pub const fn label(self) -> &'static str {
        match self {
            Self::UiHudOnly => "UI / HUD Only",
            Self::WorldAndUi => "Full World + UI",
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum UiTextSize {
    #[default]
    Normal,
    Large,
}

impl UiTextSize {
    pub const ALL: [Self; 2] = [Self::Normal, Self::Large];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Normal => "Normal",
            Self::Large => "Large",
        }
    }

    pub const fn scale(self) -> f32 {
        match self {
            Self::Normal => 1.0,
            Self::Large => 1.18,
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum HoldTimingMode {
    #[default]
    Standard,
    Short,
    Instant,
}

impl HoldTimingMode {
    pub const ALL: [Self; 3] = [Self::Standard, Self::Short, Self::Instant];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Standard => "Standard",
            Self::Short => "Short",
            Self::Instant => "Instant",
        }
    }

    pub const fn delay_seconds(self, is_resource: bool) -> f64 {
        match (self, is_resource) {
            (Self::Standard, true) => 0.08,
            (Self::Standard, false) => 0.25,
            (Self::Short, true) => 0.04,
            (Self::Short, false) => 0.12,
            (Self::Instant, _) => 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AccessibilitySettings {
    pub colorblind_mode: ColorblindMode,
    pub colorblind_scope: ColorblindScope,
    pub colorblind_intensity_percent: u8,
    pub high_contrast_mode: bool,
    pub ui_text_size: UiTextSize,
    pub reduced_motion: bool,
    pub urgent_need_captions: bool,
    pub hold_to_grab_timing: HoldTimingMode,
    pub mono_audio: bool,
}

impl Default for AccessibilitySettings {
    fn default() -> Self {
        Self {
            colorblind_mode: ColorblindMode::Off,
            colorblind_scope: ColorblindScope::UiHudOnly,
            colorblind_intensity_percent: 100,
            high_contrast_mode: false,
            ui_text_size: UiTextSize::Normal,
            reduced_motion: false,
            urgent_need_captions: false,
            hold_to_grab_timing: HoldTimingMode::Standard,
            mono_audio: false,
        }
    }
}

impl AccessibilitySettings {
    pub fn sanitize(&mut self) {
        self.colorblind_intensity_percent = self.colorblind_intensity_percent.min(100);
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PlayerSettings {
    pub schema: String,
    pub schema_version: u16,
    pub hardware: HardwareFingerprint,
    pub display: DisplaySettings,
    pub graphics: GraphicsSettings,
    pub audio: AudioSettings,
    pub kbm: KeyboardMouseSettings,
    pub controller: ControllerSettings,
    pub gameplay: GameplaySettings,
    pub interface: InterfaceSettings,
    pub accessibility: AccessibilitySettings,
}

impl Default for PlayerSettings {
    fn default() -> Self {
        Self {
            schema: PLAYER_SETTINGS_SCHEMA.to_string(),
            schema_version: PLAYER_SETTINGS_SCHEMA_VERSION,
            hardware: HardwareFingerprint::default(),
            display: DisplaySettings::default(),
            graphics: GraphicsSettings::default(),
            audio: AudioSettings::default(),
            kbm: KeyboardMouseSettings::default(),
            controller: ControllerSettings::default(),
            gameplay: GameplaySettings::default(),
            interface: InterfaceSettings::default(),
            accessibility: AccessibilitySettings::default(),
        }
    }
}

pub fn auto_detect_graphics_preset(
    adapter_name: Option<&str>,
    adapter_type: Option<&str>,
) -> GraphicsPreset {
    let name = adapter_name.unwrap_or("").to_ascii_lowercase();
    let kind = adapter_type.unwrap_or("").to_ascii_lowercase();
    if kind.contains("cpu") || kind.contains("software") || name.contains("swiftshader") {
        return GraphicsPreset::Low;
    }
    if kind.contains("integrated")
        || name.contains("intel(r) uhd")
        || name.contains("iris")
        || name.contains("radeon graphics")
    {
        return GraphicsPreset::Medium;
    }
    if name.contains("4090")
        || name.contains("4080")
        || name.contains("4070")
        || name.contains("5090")
        || name.contains("5080")
        || name.contains("5070")
        || name.contains("7900")
        || name.contains("7800")
        || name.contains("3090")
        || name.contains("3080")
    {
        return GraphicsPreset::Ultra;
    }
    if kind.contains("discrete") || !name.is_empty() {
        return GraphicsPreset::High;
    }
    GraphicsPreset::High
}

/// Applies Daltonization/re-colorization shift to sRGB `[r, g, b]` in `0.0..=1.0`.
pub fn transform_color_rgb(rgb: [f32; 3], mode: ColorblindMode, intensity: f32) -> [f32; 3] {
    let amount = intensity.clamp(0.0, 1.0);
    if mode == ColorblindMode::Off || amount <= 0.0 {
        return rgb;
    }
    let [r, g, b] = rgb;
    let shifted = match mode {
        ColorblindMode::Off => rgb,
        ColorblindMode::Deuteranopia => [
            (r * 0.45 + b * 0.22 + 0.08).clamp(0.0, 1.0),
            (g * 0.72 + b * 0.25).clamp(0.0, 1.0),
            (b * 0.85 + g * 0.22 + r * 0.08).clamp(0.0, 1.0),
        ],
        ColorblindMode::Protanopia => [
            (r * 0.35 + g * 0.25 + b * 0.15).clamp(0.0, 1.0),
            (g * 0.78 + b * 0.22).clamp(0.0, 1.0),
            (b * 0.88 + r * 0.26).clamp(0.0, 1.0),
        ],
        ColorblindMode::Tritanopia => [
            (r * 0.92 + b * 0.12).clamp(0.0, 1.0),
            (g * 0.78 + b * 0.22).clamp(0.0, 1.0),
            (b * 0.42 + g * 0.38).clamp(0.0, 1.0),
        ],
    };
    [
        r + (shifted[0] - r) * amount,
        g + (shifted[1] - g) * amount,
        b + (shifted[2] - b) * amount,
    ]
}

impl PlayerSettings {
    pub fn with_hardware(
        adapter_name: Option<&str>,
        backend_api: Option<&str>,
        adapter_type: Option<&str>,
        profile: ProductionFrontendProfileId,
    ) -> Self {
        let preset = auto_detect_graphics_preset(adapter_name, adapter_type);
        let mut settings = Self {
            hardware: HardwareFingerprint {
                adapter_name: adapter_name.map(str::to_string),
                backend_api: backend_api.map(str::to_string),
                primary_monitor_name: None,
                primary_monitor_resolution: None,
            },
            graphics: GraphicsSettings::for_preset(preset, profile),
            ..Self::default()
        };
        settings.sanitize();
        settings
    }

    pub fn sanitize(&mut self) {
        self.schema = PLAYER_SETTINGS_SCHEMA.to_string();
        self.schema_version = PLAYER_SETTINGS_SCHEMA_VERSION;
        self.display.sanitize();
        self.graphics.sanitize();
        self.audio.sanitize();
        self.kbm.sanitize();
        self.controller.sanitize();
        self.gameplay.island_hatch_limit = self
            .gameplay
            .island_hatch_limit
            .min(alife_world::MAX_ISLAND_HATCH_LIMIT);
        self.interface.sanitize();
        self.accessibility.sanitize();
        self.accessibility.mono_audio = self.audio.mono_audio;
    }

    pub fn set_mono_audio(&mut self, enabled: bool) {
        self.audio.mono_audio = enabled;
        self.accessibility.mono_audio = enabled;
    }

    pub fn reset_tab(
        &mut self,
        tab: SettingsTab,
        hardware_preset: GraphicsPreset,
        default_profile: ProductionFrontendProfileId,
    ) {
        match tab {
            SettingsTab::Display => self.display = DisplaySettings::default(),
            SettingsTab::Graphics => {
                self.graphics = GraphicsSettings::for_preset(hardware_preset, default_profile);
            }
            SettingsTab::Audio => {
                self.audio = AudioSettings::default();
                self.accessibility.mono_audio = self.audio.mono_audio;
            }
            SettingsTab::Keyboard => self.kbm = KeyboardMouseSettings::default(),
            SettingsTab::Controller => self.controller = ControllerSettings::default(),
            SettingsTab::Gameplay => self.gameplay = GameplaySettings::default(),
            SettingsTab::Interface => self.interface = InterfaceSettings::default(),
            SettingsTab::Accessibility => {
                self.accessibility = AccessibilitySettings::default();
                self.audio.mono_audio = self.accessibility.mono_audio;
            }
        }
        self.sanitize();
    }

    pub fn load_or_recover(
        path: &Path,
        adapter_name: Option<&str>,
        backend_api: Option<&str>,
        adapter_type: Option<&str>,
        fallback_profile: ProductionFrontendProfileId,
    ) -> (Self, Option<String>) {
        let hardware_default =
            Self::with_hardware(adapter_name, backend_api, adapter_type, fallback_profile);
        if !path.exists() {
            return (hardware_default, None);
        }
        let Ok(raw) = fs::read_to_string(path) else {
            return (
                hardware_default,
                Some("Settings file unreadable; restored safe defaults".to_string()),
            );
        };
        let Ok(value) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return (
                hardware_default,
                Some("Settings file corrupted; restored safe defaults".to_string()),
            );
        };
        let schema_ok = value
            .get("schema")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|schema| schema == PLAYER_SETTINGS_SCHEMA)
            && value
                .get("schema_version")
                .and_then(serde_json::Value::as_u64)
                .is_some_and(|version| version == u64::from(PLAYER_SETTINGS_SCHEMA_VERSION));
        if !schema_ok {
            return (
                hardware_default,
                Some("Unsupported settings schema; restored safe defaults".to_string()),
            );
        }
        let Ok(mut parsed) = serde_json::from_value::<Self>(value) else {
            return (
                hardware_default,
                Some("Settings file invalid; restored safe defaults".to_string()),
            );
        };

        // The old named presets added contrast after anti-aliasing. Update
        // exact preset matches on load only, leaving the live slider and
        // explicitly customized profiles alone.
        let graphics = &mut parsed.graphics;
        let mut previous =
            GraphicsSettings::for_preset(graphics.preset, graphics.world_scale_profile);
        previous.sharpening_percent = match graphics.preset {
            GraphicsPreset::Medium => 15,
            GraphicsPreset::High => 25,
            GraphicsPreset::Ultra => 35,
            _ => 0,
        };
        if *graphics == previous {
            graphics.sharpening_percent = 0;
        }

        // Resolve mono_audio if one side was edited externally.
        if parsed.audio.mono_audio != parsed.accessibility.mono_audio {
            let synced = parsed.audio.mono_audio || parsed.accessibility.mono_audio;
            parsed.audio.mono_audio = synced;
            parsed.accessibility.mono_audio = synced;
        }
        parsed.sanitize();

        let mut notice = None;
        if adapter_name.is_some()
            && parsed.hardware.adapter_name.is_some()
            && parsed.hardware.adapter_name.as_deref() != adapter_name
        {
            let preset = auto_detect_graphics_preset(adapter_name, adapter_type);
            parsed.graphics =
                GraphicsSettings::for_preset(preset, parsed.graphics.world_scale_profile);
            notice = Some("GPU changed; graphics preset auto-detected".to_string());
        }
        parsed.hardware.adapter_name = adapter_name.map(str::to_string);
        parsed.hardware.backend_api = backend_api.map(str::to_string);
        (parsed, notice)
    }
}

/// Summary tuple of a detected monitor: `(name, (width, height), video_modes)`.
pub type MonitorModeSummary = (String, (u32, u32), Vec<(u32, u32, u32)>);

impl PlayerSettings {
    /// Validates display settings against detected `(name, (width, height), video_modes)`.
    /// Safely resets out-of-range monitor/resolution combinations so the window never launches off-screen.
    pub fn validate_against_monitors(&mut self, monitors: &[MonitorModeSummary]) -> Option<String> {
        if monitors.is_empty() {
            return None;
        }
        let mut notices = Vec::new();
        let target = if let Some(saved_name) = self.display.monitor_name.as_deref() {
            if let Some(found) = monitors.iter().find(|(name, _, _)| name == saved_name) {
                found
            } else {
                self.display.monitor_name = None;
                notices.push("Saved display not detected; switched to Primary Display");
                &monitors[0]
            }
        } else {
            &monitors[0]
        };
        let max_size = target.1;
        let (w, h) = self.display.resolution;
        if max_size.0 >= 640
            && max_size.1 >= 360
            && (w > max_size.0 || h > max_size.1 || w < 640 || h < 360)
        {
            self.display.resolution = max_size;
            self.display.display_mode = DisplayMode::BorderlessWindowed;
            notices.push("Display resolution exceeded monitor bounds; reset to native");
        }
        if let Some(hz) = self.display.refresh_rate_hz {
            if !target.2.is_empty() && !target.2.iter().any(|&(_, _, mode_hz)| mode_hz == hz) {
                self.display.refresh_rate_hz = None;
            }
        }
        self.hardware.primary_monitor_name = Some(monitors[0].0.clone());
        self.hardware.primary_monitor_resolution = Some(monitors[0].1);
        (!notices.is_empty()).then(|| notices.join("; "))
    }

    pub fn to_json_string_pretty(&self) -> Result<String, GameAppShellError> {
        let mut copy = self.clone();
        copy.sanitize();
        Ok(serde_json::to_string_pretty(&copy)?)
    }

    pub fn save_atomic(&self, path: &Path) -> Result<(), GameAppShellError> {
        write_settings_atomic(path, &self.to_json_string_pretty()?)
    }
}

pub(crate) fn write_settings_atomic(path: &Path, json: &str) -> Result<(), GameAppShellError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_SAVE: AtomicU64 = AtomicU64::new(0);
    let tmp_name = format!(
        ".{}.tmp.{}.{}",
        path.file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("player_settings.json"),
        std::process::id(),
        NEXT_SAVE.fetch_add(1, Ordering::Relaxed)
    );
    let tmp_path = path.with_file_name(tmp_name);
    let mut file = fs::File::create_new(&tmp_path)?;
    let written = file.write_all(json.as_bytes());
    drop(file);
    // Rename replaces a regular file atomically. On failure the old file
    // may be the only record of a working display mode. Never unlink it.
    if let Err(err) = written.and_then(|()| fs::rename(&tmp_path, path)) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_shortcuts_migrate_old_defaults_without_stealing_custom_keys() {
        use GameAction::*;
        let mut kbm = KeyboardMouseSettings::default();
        for action in [Speed2x, Speed4x, OpenMap, OpenFamily] {
            kbm.keybindings.remove(&action);
        }
        kbm.keybindings.insert(
            SpeedMax,
            KeyBindingSlot {
                primary: Some(BindableKey::Digit2),
                secondary: Some(BindableKey::BracketRight),
            },
        );
        kbm.rebind_key(Pet, BindingSlotIndex::Secondary, BindableKey::Digit4);
        kbm.sanitize();
        assert_eq!(kbm.slot_for(Speed2x), Speed2x.default_slot());
        assert_eq!(kbm.slot_for(SpeedMax), SpeedMax.default_slot());
        assert_eq!(kbm.slot_for(Speed4x), KeyBindingSlot::default());
        assert_eq!(kbm.slot_for(Pet).secondary, Some(BindableKey::Digit4));
        let previous = kbm.clone();
        kbm.sanitize();
        assert_eq!(previous, kbm);
    }

    struct TempDirGuard(std::path::PathBuf);
    impl TempDirGuard {
        fn new(label: &str) -> Self {
            static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "alife-player-settings-{label}-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    #[cfg(windows)]
    fn locked_settings_survive_failed_replacement_and_can_be_retried() {
        use std::os::windows::fs::OpenOptionsExt;
        let dir = TempDirGuard::new("locked");
        let path = dir.0.join("player_settings.json");
        let mut settings = PlayerSettings::default();
        settings.save_atomic(&path).unwrap();
        let saved = fs::read(&path).unwrap();
        let lock = fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(&path)
            .unwrap();
        settings.audio.master_volume = 23;
        assert!(settings.save_atomic(&path).is_err());
        drop(lock);
        assert_eq!(fs::read(&path).unwrap(), saved);
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 1);
        settings.save_atomic(&path).unwrap();
        let loaded: PlayerSettings = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(loaded.audio.master_volume, 23);
    }

    #[test]
    fn json_roundtrip_and_atomic_save_preserve_schema_and_all_fields() {
        let dir = TempDirGuard::new("roundtrip");
        let path = dir.0.join("config/player_settings.json");
        let mut settings = PlayerSettings::with_hardware(
            Some("RTX 4080"),
            Some("Vulkan"),
            Some("DiscreteGpu"),
            ProductionFrontendProfileId::Balanced1080p,
        );
        settings.display.display_mode = DisplayMode::Windowed;
        settings.display.resolution = (1600, 900);
        settings.display.gameplay_fps_limit = FpsLimit::Fixed(144);
        settings.audio.music_volume = 42;
        settings.set_mono_audio(true);
        settings.kbm.rebind_key(
            GameAction::Pet,
            BindingSlotIndex::Primary,
            BindableKey::KeyT,
        );
        settings.gameplay.island_hatch_limit = 17;
        settings.interface.performance_overlay = PerformanceOverlayMode::Detailed;
        settings.accessibility.colorblind_mode = ColorblindMode::Deuteranopia;

        settings.save_atomic(&path).unwrap();
        let (loaded, notice) = PlayerSettings::load_or_recover(
            &path,
            Some("RTX 4080"),
            Some("Vulkan"),
            Some("DiscreteGpu"),
            ProductionFrontendProfileId::MinSpecComfort1080p,
        );
        assert!(notice.is_none(), "unexpected notice: {notice:?}");
        assert_eq!(loaded.schema, PLAYER_SETTINGS_SCHEMA);
        assert_eq!(loaded.schema_version, PLAYER_SETTINGS_SCHEMA_VERSION);
        assert_eq!(loaded.display.display_mode, DisplayMode::Windowed);
        assert_eq!(loaded.display.resolution, (1600, 900));
        assert_eq!(loaded.display.gameplay_fps_limit, FpsLimit::Fixed(144));
        assert_eq!(loaded.gameplay.island_hatch_limit, 17);
        assert_eq!(loaded.audio.music_volume, 42);
        assert!(loaded.audio.mono_audio && loaded.accessibility.mono_audio);
        assert_eq!(
            loaded.kbm.slot_for(GameAction::Pet).primary,
            Some(BindableKey::KeyT)
        );
        assert_eq!(
            loaded.interface.performance_overlay,
            PerformanceOverlayMode::Detailed
        );
        assert_eq!(
            loaded.accessibility.colorblind_mode,
            ColorblindMode::Deuteranopia
        );
    }

    #[test]
    fn corrupt_or_incompatible_config_recovers_to_hardware_safe_defaults() {
        let dir = TempDirGuard::new("recover");
        let missing = dir.0.join("missing.json");
        let (settings, notice) = PlayerSettings::load_or_recover(
            &missing,
            Some("Intel(R) UHD Graphics"),
            Some("Vulkan"),
            Some("IntegratedGpu"),
            ProductionFrontendProfileId::MinSpecComfort1080p,
        );
        assert!(notice.is_none());
        assert_eq!(settings.graphics.preset, GraphicsPreset::Medium);

        let corrupt = dir.0.join("corrupt.json");
        fs::write(&corrupt, "{ not valid json").unwrap();
        let (recovered, notice) = PlayerSettings::load_or_recover(
            &corrupt,
            Some("RTX 4090"),
            Some("Vulkan"),
            Some("DiscreteGpu"),
            ProductionFrontendProfileId::MinSpecComfort1080p,
        );
        assert!(notice.is_some());
        assert_eq!(recovered.graphics.preset, GraphicsPreset::Ultra);

        let old_schema = dir.0.join("old_schema.json");
        fs::write(
            &old_schema,
            serde_json::json!({
                "schema": "alife.player_settings.v0",
                "schema_version": 99
            })
            .to_string(),
        )
        .unwrap();
        let (_, notice) = PlayerSettings::load_or_recover(
            &old_schema,
            None,
            None,
            None,
            ProductionFrontendProfileId::MinSpecComfort1080p,
        );
        assert!(notice.unwrap().contains("schema"));
    }

    #[test]
    fn gpu_change_re_detects_preset_and_monitor_bounds_clamp_out_of_range_resolution() {
        let dir = TempDirGuard::new("hardware");
        let path = dir.0.join("player_settings.json");
        let saved = PlayerSettings::with_hardware(
            Some("RTX 4090"),
            Some("Vulkan"),
            Some("DiscreteGpu"),
            ProductionFrontendProfileId::MinSpecComfort1080p,
        );
        assert_eq!(saved.graphics.preset, GraphicsPreset::Ultra);
        saved.save_atomic(&path).unwrap();

        let (mut loaded, notice) = PlayerSettings::load_or_recover(
            &path,
            Some("Intel(R) UHD 770"),
            Some("Vulkan"),
            Some("IntegratedGpu"),
            ProductionFrontendProfileId::MinSpecComfort1080p,
        );
        assert!(notice.unwrap().contains("GPU changed"));
        assert_eq!(loaded.graphics.preset, GraphicsPreset::Medium);

        loaded.display.monitor_name = Some("Disconnected Monitor".to_string());
        loaded.display.resolution = (3840, 2160);
        loaded.display.display_mode = DisplayMode::ExclusiveFullscreen;
        let monitor_notice = loaded.validate_against_monitors(&[(
            "Primary 1080p".to_string(),
            (1920, 1080),
            vec![(1920, 1080, 60)],
        )]);
        assert!(monitor_notice.is_some());
        assert_eq!(loaded.display.monitor_name, None);
        assert_eq!(loaded.display.resolution, (1920, 1080));
        assert_eq!(loaded.display.display_mode, DisplayMode::BorderlessWindowed);
    }

    #[test]
    fn named_presets_disable_sharpening_and_respect_custom_values_on_load() {
        let dir = TempDirGuard::new("sharpening");
        let path = dir.0.join("player_settings.json");
        let profile = ProductionFrontendProfileId::Balanced1080p;
        let reload = |settings: &PlayerSettings| {
            fs::write(&path, serde_json::to_vec(settings).unwrap()).unwrap();
            let (loaded, notice) =
                PlayerSettings::load_or_recover(&path, None, None, None, profile);
            assert_eq!(notice, None);
            loaded.graphics
        };
        for (preset, old) in [
            (GraphicsPreset::Low, 0),
            (GraphicsPreset::Medium, 15),
            (GraphicsPreset::High, 25),
            (GraphicsPreset::Ultra, 35),
        ] {
            let mut settings = PlayerSettings::with_hardware(None, None, None, profile);
            settings.graphics.apply_preset(preset);
            assert_eq!(settings.graphics.sharpening_percent, 0);
            let expected = settings.graphics.clone();
            settings.graphics.sharpening_percent = old;
            assert_eq!(reload(&settings), expected);
            settings.graphics.vignette = !settings.graphics.vignette;
            assert_eq!(reload(&settings).sharpening_percent, old);
            settings.graphics = expected;
            settings.graphics.preset = GraphicsPreset::Custom;
            settings.graphics.sharpening_percent = old;
            assert_eq!(reload(&settings).sharpening_percent, old);
        }
    }

    #[test]
    fn graphics_and_hud_presets_switch_to_custom_when_modified() {
        let mut gfx = GraphicsSettings::for_preset(
            GraphicsPreset::High,
            ProductionFrontendProfileId::MinSpecComfort1080p,
        );
        assert_eq!(gfx.preset, GraphicsPreset::High);
        gfx.vignette = true;
        gfx.sync_preset_from_subsettings();
        assert_eq!(gfx.preset, GraphicsPreset::Custom);

        let mut hud = InterfaceSettings::default();
        hud.apply_hud_preset(HudPreset::Minimal);
        assert!(!hud.show_status_bar && hud.show_care_dock);
        hud.show_focus_lantern = true;
        hud.sync_hud_preset();
        assert_eq!(hud.hud_preset, HudPreset::Custom);
    }

    #[test]
    fn keybind_and_gamepad_rebind_resolve_conflicts_by_swapping() {
        let mut kbm = KeyboardMouseSettings::default();
        // Praise defaults to K, Pet defaults to C. Rebinding Pet -> K swaps K and C cleanly.
        let conflict = kbm.rebind_key(
            GameAction::Pet,
            BindingSlotIndex::Primary,
            BindableKey::KeyK,
        );
        assert!(conflict.is_some());
        assert_eq!(
            kbm.slot_for(GameAction::Pet).primary,
            Some(BindableKey::KeyK)
        );
        assert_eq!(
            kbm.slot_for(GameAction::Praise).primary,
            Some(BindableKey::KeyC)
        );

        kbm.clear_key(GameAction::Pet, BindingSlotIndex::Primary);
        assert_eq!(kbm.slot_for(GameAction::Pet).primary, None);

        let mut pad = ControllerSettings::default();
        let pad_conflict = pad.rebind_button(GamepadAction::Confirm, BindableGamepadButton::East);
        assert!(pad_conflict.is_some());
        assert_eq!(
            pad.button_for(GamepadAction::Confirm),
            Some(BindableGamepadButton::East)
        );
        assert_eq!(
            pad.button_for(GamepadAction::Back),
            Some(BindableGamepadButton::South)
        );
        assert_eq!(pad.control_scheme, ControllerScheme::Custom);
    }

    #[test]
    fn colorblind_shift_and_stick_curve_stay_bounded() {
        for mode in ColorblindMode::ALL {
            let out = transform_color_rgb([0.9, 0.2, 0.1], mode, 1.0);
            for c in out {
                assert!((0.0..=1.0).contains(&c));
            }
        }
        assert_eq!(
            StickResponseCurve::Standard.shape_axis(0.05, 0.12, 0.95),
            0.0
        );
        assert!((StickResponseCurve::Linear.shape_axis(0.95, 0.12, 0.95) - 1.0).abs() < 1e-5);
        assert!((StickResponseCurve::Dynamic.shape_axis(-0.99, 0.12, 0.95) + 1.0).abs() < 1e-5);
    }

    #[test]
    fn generic_glyphs_open_map_and_southpaw_swap_persist_across_rebinds() {
        let generic_face: Vec<&str> = [
            BindableGamepadButton::South,
            BindableGamepadButton::East,
            BindableGamepadButton::West,
            BindableGamepadButton::North,
        ]
        .into_iter()
        .map(|b| b.label_for(ControllerPromptStyle::Generic))
        .collect();
        assert_ne!(generic_face, ["A", "B", "X", "Y"]);
        let unique: std::collections::BTreeSet<&str> = generic_face.iter().copied().collect();
        assert_eq!(unique.len(), 4);

        let mut pad = ControllerSettings::default();
        assert_eq!(
            pad.button_for(GamepadAction::OpenMap),
            Some(BindableGamepadButton::Select)
        );
        pad.set_control_scheme(ControllerScheme::Southpaw);
        assert!(pad.effective_swap_sticks());
        pad.rebind_button(GamepadAction::OpenMap, BindableGamepadButton::RightThumb);
        assert_eq!(pad.control_scheme, ControllerScheme::Custom);
        assert!(
            pad.effective_swap_sticks(),
            "Southpaw stick swap must persist when rebinding buttons into Custom scheme"
        );
        pad.clear_button(GamepadAction::OpenMap);
        assert_eq!(pad.button_for(GamepadAction::OpenMap), None);
        assert!(pad.effective_swap_sticks());
    }
}
