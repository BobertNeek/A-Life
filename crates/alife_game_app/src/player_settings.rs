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

macro_rules! settings_enum {
    (
        $(#[$enum_meta:meta])*
        pub enum $name:ident (no_default) {
            $( $(#[$vmeta:meta])* $var:ident => $label:expr ),+ $(,)?
        }
    ) => {
        $(#[$enum_meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        pub enum $name {
            $( $(#[$vmeta])* $var ),+
        }
        settings_enum!(@impl $name { $( $var => $label ),+ });
    };
    (
        $(#[$enum_meta:meta])*
        pub enum $name:ident {
            $( $(#[$vmeta:meta])* $var:ident => $label:expr ),+ $(,)?
        }
    ) => {
        $(#[$enum_meta])*
        #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        pub enum $name {
            $( $(#[$vmeta])* $var ),+
        }
        settings_enum!(@impl $name { $( $var => $label ),+ });
    };
    (@impl $name:ident { $( $var:ident => $label:expr ),+ }) => {
        impl $name {
            pub const ALL: [Self; <[()]>::len(&[$( { let _ = stringify!($var); } ),+])] = [
                $( Self::$var ),+
            ];

            pub const fn label(self) -> &'static str {
                match self {
                    $( Self::$var => $label ),+
                }
            }

            pub const fn index(self) -> usize {
                self as usize
            }

            pub fn next(self) -> Self {
                Self::ALL[(self.index() + 1) % Self::ALL.len()]
            }

            pub fn prev(self) -> Self {
                Self::ALL[(self.index() + Self::ALL.len() - 1) % Self::ALL.len()]
            }
        }
    };
}

settings_enum! {
    pub enum SettingsTab (no_default) {
        Display => "Display",
        Graphics => "Graphics",
        Audio => "Audio",
        Keyboard => "Controls",
        Controller => "Gamepad",
        Gameplay => "Gameplay",
        Interface => "HUD",
        Accessibility => "Access",
    }
}

impl SettingsTab {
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
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HardwareFingerprint {
    pub adapter_name: Option<String>,
    pub backend_api: Option<String>,
    pub primary_monitor_name: Option<String>,
    pub primary_monitor_resolution: Option<(u32, u32)>,
}

settings_enum! {
    pub enum DisplayMode {
        ExclusiveFullscreen => "Exclusive Fullscreen",
        #[default] BorderlessWindowed => "Borderless Windowed",
        Windowed => "Windowed",
    }
}

settings_enum! {
    pub enum AspectRatioMode {
        #[default] Auto => "Auto",
        Ratio16x9 => "16:9",
        Ratio16x10 => "16:10",
        Ratio21x9 => "21:9",
        Ratio32x9 => "32:9",
        Ratio4x3 => "4:3",
    }
}

impl AspectRatioMode {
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

settings_enum! {
    pub enum VSyncMode {
        Off => "Off",
        On => "On",
        #[default] Adaptive => "Adaptive",
        HalfRate => "Half-Rate",
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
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

settings_enum! {
    pub enum MenuFpsLimit {
        Fps30 => "30 FPS",
        #[default] Fps60 => "60 FPS",
        MatchGameplay => "Match Gameplay",
    }
}

settings_enum! {
    pub enum BackgroundFpsLimit {
        Fps15 => "15 FPS",
        #[default] Fps30 => "30 FPS",
        Fps60 => "60 FPS",
        Unlimited => "Unlimited",
    }
}

impl BackgroundFpsLimit {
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
        self.resolution = (self.resolution.0.clamp(640, 7680), self.resolution.1.clamp(360, 4320));
        self.refresh_rate_hz = self.refresh_rate_hz.map(|hz| hz.clamp(24, 500));
        self.gameplay_fps_limit = self.gameplay_fps_limit.sanitize();
        self.brightness_percent = self.brightness_percent.min(100);
        self.safe_area_percent = self.safe_area_percent.clamp(85, 100);
        if self.monitor_name.as_deref().is_some_and(|n| n.trim().is_empty()) {
            self.monitor_name = None;
        }
    }
}

settings_enum! {
    pub enum GraphicsPreset {
        Low => "Low",
        Medium => "Medium",
        #[default] High => "High",
        Ultra => "Ultra",
        Custom => "Custom",
    }
}

impl GraphicsPreset {
    pub const SELECTABLE: [Self; 4] = [Self::Low, Self::Medium, Self::High, Self::Ultra];
}

settings_enum! {
    pub enum AntiAliasingMode {
        Off => "Off",
        #[default] Fxaa => "FXAA",
        SmaaLow => "SMAA Low",
        SmaaMedium => "SMAA Medium",
        SmaaHigh => "SMAA High",
        Msaa4x => "MSAA 4x",
    }
}

settings_enum! {
    pub enum AnisotropicLevel {
        Trilinear => "Trilinear",
        X2 => "2x",
        X4 => "4x",
        X8 => "8x",
        #[default] X16 => "16x",
    }
}

impl AnisotropicLevel {
    pub const fn clamp_value(self) -> u16 {
        [1, 2, 4, 8, 16][self as usize]
    }
}

settings_enum! {
    pub enum ShadowQuality {
        Off => "Off",
        Low => "Low",
        Medium => "Medium",
        #[default] High => "High",
        Ultra => "Ultra",
    }
}

settings_enum! {
    pub enum QualityLevelWithOff {
        Off => "Off",
        Low => "Low",
        Medium => "Medium",
        #[default] High => "High",
    }
}

settings_enum! {
    pub enum QualityLevel {
        Low => "Low",
        Medium => "Medium",
        #[default] High => "High",
        Ultra => "Ultra",
    }
}

settings_enum! {
    pub enum TonemappingMode {
        #[default] TonyMcMapface => "TonyMcMapface",
        AcesFitted => "ACES Fitted",
        AgX => "AgX",
        Reinhard => "Reinhard",
        None => "None",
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
        Self::for_preset(GraphicsPreset::High, ProductionFrontendProfileId::MinSpecComfort1080p)
    }
}

impl GraphicsSettings {
    pub fn for_preset(preset: GraphicsPreset, world_scale_profile: ProductionFrontendProfileId) -> Self {
        use AnisotropicLevel as Aniso;
        use AntiAliasingMode as AA;
        use QualityLevel as Q;
        use QualityLevelWithOff as Qo;
        use ShadowQuality as SQ;
        let (preset, aa, aniso, shadow, ao, fog, view, foliage, fx, water) = match preset {
            GraphicsPreset::Low => {
                (GraphicsPreset::Low, AA::Off, Aniso::X2, SQ::Off, Qo::Off, Qo::Low, Q::Low, SQ::Low, Qo::Low, Q::Low)
            }
            GraphicsPreset::Medium => (
                GraphicsPreset::Medium,
                AA::Fxaa,
                Aniso::X4,
                SQ::Medium,
                Qo::Medium,
                Qo::Medium,
                Q::Medium,
                SQ::Medium,
                Qo::Medium,
                Q::Medium,
            ),
            GraphicsPreset::High | GraphicsPreset::Custom => (
                GraphicsPreset::High,
                AA::Fxaa,
                Aniso::X16,
                SQ::High,
                Qo::High,
                Qo::Medium,
                Q::High,
                SQ::High,
                Qo::High,
                Q::High,
            ),
            GraphicsPreset::Ultra => (
                GraphicsPreset::Ultra,
                AA::SmaaHigh,
                Aniso::X16,
                SQ::Ultra,
                Qo::High,
                Qo::High,
                Q::Ultra,
                SQ::Ultra,
                Qo::High,
                Q::Ultra,
            ),
        };
        Self {
            preset,
            world_scale_profile,
            anti_aliasing: aa,
            sharpening_percent: 0,
            anisotropic_filtering: aniso,
            shadow_quality: shadow,
            soft_contact_shadows: true,
            ambient_occlusion: ao,
            atmospheric_fog: fog,
            view_distance: view,
            foliage_density: foliage,
            effects_quality: fx,
            water_shader_quality: water,
            tonemapping: TonemappingMode::TonyMcMapface,
            vignette: false,
        }
    }

    pub fn apply_preset(&mut self, preset: GraphicsPreset) {
        if preset == GraphicsPreset::Custom {
            self.preset = GraphicsPreset::Custom;
        } else {
            *self = Self::for_preset(preset, self.world_scale_profile);
        }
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
        self.preset = GraphicsPreset::SELECTABLE
            .into_iter()
            .find(|&p| self.matches_quality_of(&Self::for_preset(p, self.world_scale_profile)))
            .unwrap_or(GraphicsPreset::Custom);
    }

    pub fn sanitize(&mut self) {
        self.sharpening_percent = self.sharpening_percent.min(100);
        self.sync_preset_from_subsettings();
    }
}

settings_enum! {
    pub enum DynamicRangeMode {
        Wide => "Wide / Cinema",
        #[default] Standard => "Standard",
        NightMode => "Night Mode",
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
        for v in [
            &mut self.master_volume,
            &mut self.music_volume,
            &mut self.sfx_volume,
            &mut self.voice_volume,
            &mut self.ambient_volume,
            &mut self.ui_volume,
        ] {
            *v = (*v).min(100);
        }
    }
}

settings_enum! {
    pub enum BindableKey (no_default) {
        KeyA => "A", KeyB => "B", KeyC => "C", KeyD => "D", KeyE => "E", KeyF => "F",
        KeyG => "G", KeyH => "H", KeyI => "I", KeyJ => "J", KeyK => "K", KeyL => "L",
        KeyM => "M", KeyN => "N", KeyO => "O", KeyP => "P", KeyQ => "Q", KeyR => "R",
        KeyS => "S", KeyT => "T", KeyU => "U", KeyV => "V", KeyW => "W", KeyX => "X",
        KeyY => "Y", KeyZ => "Z",
        Digit0 => "0", Digit1 => "1", Digit2 => "2", Digit3 => "3", Digit4 => "4",
        Digit5 => "5", Digit6 => "6", Digit7 => "7", Digit8 => "8", Digit9 => "9",
        ArrowUp => "Up", ArrowDown => "Down", ArrowLeft => "Left", ArrowRight => "Right",
        Space => "Space", Enter => "Enter", NumpadEnter => "NumEnter", Tab => "Tab",
        Home => "Home", End => "End", PageUp => "PgUp", PageDown => "PgDn", Insert => "Ins",
        BracketLeft => "[", BracketRight => "]", Comma => ",", Period => ".", Slash => "/",
        Semicolon => ";", Minus => "-", Equal => "=",
        F1 => "F1", F2 => "F2", F3 => "F3", F4 => "F4", F5 => "F5", F6 => "F6",
        F7 => "F7", F8 => "F8", F9 => "F9", F10 => "F10", F11 => "F11", F12 => "F12",
    }
}

settings_enum! {
    pub enum GameActionCategory (no_default) {
        Camera => "Camera & Navigation",
        Care => "Creature Care & World",
        Simulation => "Simulation & Saves",
        Tools => "Tools & Speech",
    }
}

macro_rules! game_actions {
    ($( $var:ident => ($cat:ident, $label:expr, $p:ident $(, $s:ident)?) ),+ $(,)?) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        pub enum GameAction { $( $var ),+ }

        impl GameAction {
            pub const ALL: [Self; <[()]>::len(&[$( { let _ = stringify!($var); } ),+])] = [
                $( Self::$var ),+
            ];

            pub const fn category(self) -> GameActionCategory {
                match self { $( Self::$var => GameActionCategory::$cat ),+ }
            }

            pub const fn label(self) -> &'static str {
                match self { $( Self::$var => $label ),+ }
            }

            pub const fn default_slot(self) -> KeyBindingSlot {
                match self {
                    $(
                        Self::$var => KeyBindingSlot {
                            primary: Some(BindableKey::$p),
                            secondary: game_actions!(@opt $($s)?),
                        }
                    ),+
                }
            }
        }
    };
    (@opt) => { None };
    (@opt $k:ident) => { Some(BindableKey::$k) };
}

game_actions! {
    PanUp             => (Camera, "Pan Camera Up", ArrowUp),
    PanDown           => (Camera, "Pan Camera Down", ArrowDown),
    PanLeft           => (Camera, "Pan Camera Left", ArrowLeft),
    PanRight          => (Camera, "Pan Camera Right", ArrowRight),
    CameraIsometric   => (Camera, "Isometric View", KeyI),
    CameraOrbit       => (Camera, "Orbit View", KeyO),
    CameraReset       => (Camera, "Reset Camera View", KeyR),
    FollowToggle      => (Camera, "Toggle Follow", KeyF),
    FindCreature      => (Camera, "Find Creature", Home),
    NextCreature      => (Camera, "Next Creature", PageDown, Tab),
    PrevCreature      => (Camera, "Previous Creature", PageUp),
    UrgentCreature    => (Camera, "Most Urgent Creature", KeyN),
    PlaceFood         => (Care, "Place Food", KeyE),
    MoveFood          => (Care, "Move Loose Food", KeyG),
    Pet               => (Care, "Pet Creature", KeyC),
    OfferToy          => (Care, "Offer / Roll Toy", KeyJ),
    Praise            => (Care, "Praise Creature", KeyK),
    Scold             => (Care, "Scold Creature", KeyV),
    Slap              => (Care, "Slap (hurts)", KeyB),
    OpenSpeech        => (Care, "Open Speech Bar", Enter, NumpadEnter),
    GardenTool        => (Care, "Garden Tool", KeyU),
    Inventory         => (Care, "Satchel / Store Held Item", KeyX),
    Fieldglass        => (Care, "Fieldglass", KeyZ),
    PlayPause         => (Simulation, "Play / Pause", Space, KeyP),
    Speed1x           => (Simulation, "Speed 1x", Digit1, BracketLeft),
    Speed2x           => (Simulation, "Speed 2x", Digit2),
    Speed4x           => (Simulation, "Speed 4x", Digit4),
    SpeedMax          => (Simulation, "Speed Max", BracketRight),
    OpenMap           => (Tools, "Island Map", KeyM),
    OpenFamily        => (Tools, "Family Tree", KeyY),
    QuickSave         => (Simulation, "Quick Save", KeyS),
    QuickLoad         => (Simulation, "Quick Load", KeyL),
    PhotoShutter      => (Tools, "Take Photograph", F5),
    GardenSurvey      => (Tools, "Garden Survey", F6),
    ToggleHelp        => (Tools, "Toggle Help", F1),
    SpeechNarration   => (Tools, "Cycle Speech Freq", F7),
    SpeechTranslation => (Tools, "Toggle Translation", F8),
    ToggleShaper      => (Tools, "Open / Close Shaper", F9),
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
    GameAction::ALL.into_iter().map(|a| (a, a.default_slot())).collect()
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
        self.drag_sensitivity_y =
            if self.link_drag_xy { self.drag_sensitivity_x } else { self.drag_sensitivity_y.clamp(20, 300) };
        self.zoom_sensitivity = self.zoom_sensitivity.clamp(20, 300);
        // The map is keyed by the complete enum. Only older or partial saves can lack an action.
        if self.keybindings.len() == GameAction::ALL.len() {
            return;
        }
        if !self.keybindings.contains_key(&GameAction::Speed2x)
            && self.keybindings.get(&GameAction::SpeedMax)
                == Some(&KeyBindingSlot {
                    primary: Some(BindableKey::Digit2),
                    secondary: Some(BindableKey::BracketRight),
                })
        {
            self.keybindings.insert(GameAction::SpeedMax, GameAction::SpeedMax.default_slot());
        }
        for action in GameAction::ALL {
            if self.keybindings.contains_key(&action) {
                continue;
            }
            let free = |key: &BindableKey| {
                !self.keybindings.values().any(|s| s.primary == Some(*key) || s.secondary == Some(*key))
            };
            let mut slot = action.default_slot();
            slot.primary = slot.primary.filter(free);
            slot.secondary = slot.secondary.filter(free);
            self.keybindings.insert(action, slot);
        }
    }

    pub fn slot_for(&self, action: GameAction) -> KeyBindingSlot {
        self.keybindings.get(&action).copied().unwrap_or_else(|| action.default_slot())
    }

    pub fn clear_key(&mut self, action: GameAction, slot: BindingSlotIndex) {
        self.keybindings.entry(action).or_insert_with(|| action.default_slot()).set(slot, None);
    }

    /// Rebinds `action` slot `slot` to `new_key`, swapping/clearing any duplicate conflict
    /// across other actions (returns a human-readable notice if a conflict was resolved).
    pub fn rebind_key(&mut self, action: GameAction, slot: BindingSlotIndex, new_key: BindableKey) -> Option<String> {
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
                    conflict = Some(format!("{} swapped with {}", new_key.label(), other_action.label()));
                }
            }
        }
        self.keybindings.entry(action).or_insert_with(|| action.default_slot()).set(slot, Some(new_key));
        conflict
    }
}

settings_enum! {
    pub enum ControllerPromptStyle {
        #[default] AutoDetect => "Auto-Detect",
        Xbox => "Xbox",
        PlayStation => "PlayStation",
        NintendoSwitch => "Nintendo Switch",
        Generic => "Generic",
    }
}

impl ControllerPromptStyle {
    pub const fn confirm_glyph(self) -> &'static str {
        BindableGamepadButton::South.label_for(self)
    }

    pub const fn back_glyph(self) -> &'static str {
        BindableGamepadButton::East.label_for(self)
    }

    pub const fn apply_glyph(self) -> &'static str {
        BindableGamepadButton::West.label_for(self)
    }

    pub const fn reset_glyph(self) -> &'static str {
        BindableGamepadButton::North.label_for(self)
    }

    pub const fn tab_prev_glyph(self) -> &'static str {
        BindableGamepadButton::LeftBumper.label_for(self)
    }

    pub const fn tab_next_glyph(self) -> &'static str {
        BindableGamepadButton::RightBumper.label_for(self)
    }
}

settings_enum! {
    pub enum ControllerScheme {
        #[default] Default => "Default",
        Southpaw => "Southpaw",
        Custom => "Custom",
    }
}

settings_enum! {
    pub enum StickResponseCurve {
        #[default] Standard => "Standard",
        Linear => "Linear",
        Dynamic => "Dynamic (S-Curve)",
    }
}

impl StickResponseCurve {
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
    pub const fn label_for(self, style: ControllerPromptStyle) -> &'static str {
        let (xbox, playstation, switch, generic) = match self {
            Self::South => ("A", "Cross", "B", "Btn 1"),
            Self::East => ("B", "Circle", "A", "Btn 2"),
            Self::West => ("X", "Square", "Y", "Btn 3"),
            Self::North => ("Y", "Triangle", "X", "Btn 4"),
            Self::LeftBumper => ("LB", "L1", "L", "L1"),
            Self::RightBumper => ("RB", "R1", "R", "R1"),
            Self::LeftTrigger2 => ("LT", "L2", "ZL", "L2"),
            Self::RightTrigger2 => ("RT", "R2", "ZR", "R2"),
            Self::LeftThumb => ("LS", "L3", "LS", "L-Stick"),
            Self::RightThumb => ("RS", "R3", "RS", "R-Stick"),
            Self::Select => ("View", "Create", "Minus", "Back"),
            Self::Start => ("Menu", "Options", "Plus", "Start"),
            Self::DPadUp => return "D-Pad Up",
            Self::DPadDown => return "D-Pad Down",
            Self::DPadLeft => return "D-Pad Left",
            Self::DPadRight => return "D-Pad Right",
        };
        match style {
            ControllerPromptStyle::AutoDetect | ControllerPromptStyle::Xbox => xbox,
            ControllerPromptStyle::PlayStation => playstation,
            ControllerPromptStyle::NintendoSwitch => switch,
            ControllerPromptStyle::Generic => generic,
        }
    }
}

settings_enum! {
    pub enum GamepadAction (no_default) {
        Confirm => "Select / Confirm",
        Back => "Cancel / Back",
        PlayPause => "Play / Pause",
        NextCreature => "Next Creature",
        PrevCreature => "Previous Creature",
        UrgentCreature => "Most Urgent Creature",
        FollowToggle => "Toggle Follow",
        ResetView => "Reset Camera View",
        QuickPet => "Pet Selected Creature",
        OpenMap => "Island Map",
        OpenMenu => "Open / Close Menu",
    }
}

impl GamepadAction {
    pub const fn default_button(self) -> BindableGamepadButton {
        use BindableGamepadButton as B;
        match self {
            Self::Confirm => B::South,
            Self::Back => B::East,
            Self::PlayPause => B::West,
            Self::NextCreature => B::RightBumper,
            Self::PrevCreature => B::LeftBumper,
            Self::UrgentCreature => B::North,
            Self::FollowToggle => B::RightThumb,
            Self::ResetView => B::LeftThumb,
            Self::QuickPet => B::DPadUp,
            Self::OpenMap => B::Select,
            Self::OpenMenu => B::Start,
        }
    }
}

pub fn default_gamepad_map() -> BTreeMap<GamepadAction, Option<BindableGamepadButton>> {
    GamepadAction::ALL.into_iter().map(|a| (a, Some(a.default_button()))).collect()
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
        if self.button_map.len() < GamepadAction::ALL.len() {
            for action in GamepadAction::ALL {
                self.button_map.entry(action).or_insert_with(|| Some(action.default_button()));
            }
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
        self.button_map.get(&action).copied().unwrap_or_else(|| Some(action.default_button()))
    }

    pub fn clear_button(&mut self, action: GamepadAction) {
        self.swap_sticks = self.effective_swap_sticks();
        self.button_map.insert(action, None);
        self.control_scheme = ControllerScheme::Custom;
    }

    pub fn rebind_button(&mut self, action: GamepadAction, button: BindableGamepadButton) -> Option<String> {
        let previous = self.button_for(action);
        if previous == Some(button) {
            return None;
        }
        let was_southpaw = self.effective_swap_sticks();
        let mut conflict = None;
        for (&other_action, other_btn) in &mut self.button_map {
            if other_action != action && *other_btn == Some(button) {
                *other_btn = previous;
                conflict =
                    Some(format!("{} swapped with {}", button.label_for(self.button_prompts), other_action.label()));
            }
        }
        self.swap_sticks = was_southpaw;
        self.button_map.insert(action, Some(button));
        self.control_scheme = ControllerScheme::Custom;
        conflict
    }
}

settings_enum! {
    pub enum DefaultPlaybackSpeed {
        #[default] OneX => "1x (Normal)",
        MaxSpeed => "Max Speed",
    }
}

settings_enum! {
    pub enum AutoSaveFrequency {
        #[default] Off => "Off",
        Every5Min => "Every 5 Min",
        Every10Min => "Every 10 Min",
        Every15Min => "Every 15 Min",
    }
}

impl AutoSaveFrequency {
    pub const fn interval_seconds(self) -> Option<f32> {
        match self {
            Self::Off => None,
            Self::Every5Min => Some(300.0),
            Self::Every10Min => Some(600.0),
            Self::Every15Min => Some(900.0),
        }
    }
}

settings_enum! {
    pub enum CameraViewMode {
        #[default] Isometric => "Isometric",
        Orbit => "Orbit",
    }
}

impl CameraViewMode {
    pub const fn runtime_label(self) -> &'static str {
        match self {
            Self::Isometric => "orthographic-isometric",
            Self::Orbit => "orbit",
        }
    }
}

settings_enum! {
    pub enum CameraDistancePreset {
        Close => "Close",
        #[default] Medium => "Medium",
        Far => "Far",
    }
}

impl CameraDistancePreset {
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
    pub resume_on_focus_gain: bool,
    pub pause_in_studio: bool,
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
            resume_on_focus_gain: true,
            pause_in_studio: false,
            default_speed: DefaultPlaybackSpeed::OneX,
            island_hatch_limit: alife_world::DEFAULT_ISLAND_HATCH_LIMIT,
            auto_save: AutoSaveFrequency::Off,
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

settings_enum! {
    pub enum HudPreset {
        #[default] Full => "Full",
        Minimal => "Minimal",
        Off => "Off",
        Custom => "Custom",
    }
}

settings_enum! {
    pub enum SubtitlesMode {
        Off => "Off",
        #[default] SpeechOnly => "Speech Only",
        FullWithTranslation => "Full + Translation",
    }
}

settings_enum! {
    pub enum SpeechFrequencySetting {
        Off => "Off",
        Sparse => "Sparse",
        #[default] Normal => "Normal",
        Frequent => "Frequent",
    }
}

settings_enum! {
    pub enum SubtitleSize {
        Small => "Small",
        #[default] Medium => "Medium",
        Large => "Large",
        ExtraLarge => "Extra Large",
    }
}

impl SubtitleSize {
    pub const fn font_px(self) -> f32 {
        [14.0, 17.0, 21.0, 25.0][self as usize]
    }
}

settings_enum! {
    pub enum SubtitleColor {
        #[default] Porcelain => "Porcelain",
        White => "White",
        Yellow => "Yellow",
        Cyan => "Cyan",
        Green => "Green",
    }
}

impl SubtitleColor {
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

settings_enum! {
    pub enum PerformanceOverlayMode {
        #[default] Off => "Off",
        FpsOnly => "FPS Only",
        Detailed => "Detailed",
    }
}

settings_enum! {
    pub enum OverlayCorner {
        TopLeft => "Top-Left",
        #[default] TopRight => "Top-Right",
        BottomLeft => "Bottom-Left",
        BottomRight => "Bottom-Right",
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
            subtitles_mode: SubtitlesMode::default(),
            speech_frequency: SpeechFrequencySetting::Normal,
            subtitle_text_size: SubtitleSize::Medium,
            subtitle_bg_opacity_percent: 60,
            subtitle_speaker_names: false,
            subtitle_text_color: SubtitleColor::Porcelain,
            performance_overlay: PerformanceOverlayMode::Off,
            overlay_position: OverlayCorner::TopRight,
        }
    }
}

impl InterfaceSettings {
    pub fn apply_hud_preset(&mut self, preset: HudPreset) {
        self.hud_preset = preset;
        let flags = match preset {
            HudPreset::Full => (true, true, true, true, true),
            HudPreset::Minimal => (false, true, true, true, false),
            HudPreset::Off => (false, false, false, false, false),
            HudPreset::Custom => return,
        };
        (
            self.show_status_bar,
            self.show_creature_panel,
            self.show_care_dock,
            self.show_corner_buttons,
            self.show_focus_lantern,
        ) = flags;
    }

    pub fn sync_hud_preset(&mut self) {
        self.hud_preset = match (
            self.show_status_bar,
            self.show_creature_panel,
            self.show_care_dock,
            self.show_corner_buttons,
            self.show_focus_lantern,
        ) {
            (true, true, true, true, true) => HudPreset::Full,
            (false, true, true, true, false) => HudPreset::Minimal,
            (false, false, false, false, false) => HudPreset::Off,
            _ => HudPreset::Custom,
        };
    }

    pub fn sanitize(&mut self) {
        self.ui_scale_percent = self.ui_scale_percent.clamp(75, 150);
        self.hud_opacity_percent = self.hud_opacity_percent.clamp(25, 100);
        self.subtitle_bg_opacity_percent = self.subtitle_bg_opacity_percent.min(100);
        self.sync_hud_preset();
    }
}

settings_enum! {
    pub enum ColorblindMode {
        #[default] Off => "Off",
        Deuteranopia => "Deuteranopia",
        Protanopia => "Protanopia",
        Tritanopia => "Tritanopia",
    }
}

settings_enum! {
    pub enum ColorblindScope {
        #[default] UiHudOnly => "UI / HUD Only",
        WorldAndUi => "Full World + UI",
    }
}

settings_enum! {
    pub enum UiTextSize {
        #[default] Normal => "Normal",
        Large => "Large",
    }
}

impl UiTextSize {
    pub const fn scale(self) -> f32 {
        match self {
            Self::Normal => 1.0,
            Self::Large => 1.18,
        }
    }
}

settings_enum! {
    pub enum HoldTimingMode {
        #[default] Standard => "Standard",
        Short => "Short",
        Instant => "Instant",
    }
}

impl HoldTimingMode {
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

pub fn auto_detect_graphics_preset(adapter_name: Option<&str>, adapter_type: Option<&str>) -> GraphicsPreset {
    let name = adapter_name.unwrap_or("").to_ascii_lowercase();
    let kind = adapter_type.unwrap_or("").to_ascii_lowercase();
    if kind.contains("cpu") || kind.contains("software") || name.contains("swiftshader") {
        return GraphicsPreset::Low;
    }
    if kind.contains("integrated") || ["intel(r) uhd", "iris", "radeon graphics"].iter().any(|k| name.contains(k)) {
        return GraphicsPreset::Medium;
    }
    if ["4090", "4080", "4070", "5090", "5080", "5070", "7900", "7800", "3090", "3080"].iter().any(|k| name.contains(k))
    {
        return GraphicsPreset::Ultra;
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
    [r + (shifted[0] - r) * amount, g + (shifted[1] - g) * amount, b + (shifted[2] - b) * amount]
}

/// Summary tuple of a detected monitor: `(name, (width, height), video_modes)`.
pub type MonitorModeSummary = (String, (u32, u32), Vec<(u32, u32, u32)>);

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
        if self.schema != PLAYER_SETTINGS_SCHEMA {
            PLAYER_SETTINGS_SCHEMA.clone_into(&mut self.schema);
        }
        self.schema_version = PLAYER_SETTINGS_SCHEMA_VERSION;
        self.display.sanitize();
        self.graphics.sanitize();
        self.audio.sanitize();
        self.kbm.sanitize();
        self.controller.sanitize();
        self.gameplay.island_hatch_limit = self.gameplay.island_hatch_limit.min(alife_world::MAX_ISLAND_HATCH_LIMIT);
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
        let hardware_default = Self::with_hardware(adapter_name, backend_api, adapter_type, fallback_profile);
        let raw = match fs::read_to_string(path) {
            Ok(raw) => raw,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                // A dangling symlink still exists on disk and must not silently look absent.
                return match fs::symlink_metadata(path) {
                    Ok(_) => (hardware_default, Some("Settings file unreadable; restored safe defaults".to_string())),
                    Err(meta_err) if meta_err.kind() == std::io::ErrorKind::NotFound => (hardware_default, None),
                    Err(_) => (hardware_default, Some("Settings file unreadable; restored safe defaults".to_string())),
                };
            }
            Err(_) => {
                return (hardware_default, Some("Settings file unreadable; restored safe defaults".to_string()));
            }
        };
        let Ok(value) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return (hardware_default, Some("Settings file corrupted; restored safe defaults".to_string()));
        };
        let schema_ok =
            value.get("schema").and_then(serde_json::Value::as_str).is_some_and(|s| s == PLAYER_SETTINGS_SCHEMA)
                && value
                    .get("schema_version")
                    .and_then(serde_json::Value::as_u64)
                    .is_some_and(|v| v == u64::from(PLAYER_SETTINGS_SCHEMA_VERSION));
        if !schema_ok {
            return (hardware_default, Some("Unsupported settings schema; restored safe defaults".to_string()));
        }
        let Ok(mut parsed) = serde_json::from_value::<Self>(value) else {
            return (hardware_default, Some("Settings file invalid; restored safe defaults".to_string()));
        };

        let graphics = &mut parsed.graphics;
        let mut previous = GraphicsSettings::for_preset(graphics.preset, graphics.world_scale_profile);
        previous.sharpening_percent = match graphics.preset {
            GraphicsPreset::Medium => 15,
            GraphicsPreset::High => 25,
            GraphicsPreset::Ultra => 35,
            _ => 0,
        };
        if *graphics == previous {
            graphics.sharpening_percent = 0;
        }

        if parsed.audio.mono_audio != parsed.accessibility.mono_audio {
            let synced = parsed.audio.mono_audio || parsed.accessibility.mono_audio;
            parsed.set_mono_audio(synced);
        }
        parsed.sanitize();

        let mut notice = None;
        if adapter_name.is_some()
            && parsed.hardware.adapter_name.is_some()
            && parsed.hardware.adapter_name.as_deref() != adapter_name
        {
            let preset = auto_detect_graphics_preset(adapter_name, adapter_type);
            parsed.graphics = GraphicsSettings::for_preset(preset, parsed.graphics.world_scale_profile);
            notice = Some("GPU changed; graphics preset auto-detected".to_string());
        }
        parsed.hardware.adapter_name = adapter_name.map(str::to_string);
        parsed.hardware.backend_api = backend_api.map(str::to_string);
        (parsed, notice)
    }

    /// Validates display settings against detected `(name, (width, height), video_modes)`.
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
        if max_size.0 >= 640 && max_size.1 >= 360 && (w > max_size.0 || h > max_size.1 || w < 640 || h < 360) {
            self.display.resolution = max_size;
            self.display.display_mode = DisplayMode::BorderlessWindowed;
            notices.push("Display resolution exceeded monitor bounds; reset to native");
        }
        if let Some(hz) = self.display.refresh_rate_hz {
            if !target.2.is_empty() && !target.2.iter().any(|&(_, _, mhz)| mhz == hz) {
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
    alife_storage::write_atomic(path, json.as_bytes())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let lock = fs::OpenOptions::new().read(true).share_mode(0).open(&path).unwrap();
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
    fn subtitles_start_with_speech_only_and_preserve_explicit_choices_until_reset() {
        let profile = ProductionFrontendProfileId::Balanced1080p;
        let mut settings = PlayerSettings::with_hardware(None, None, None, profile);
        assert_eq!(settings.interface.subtitles_mode, SubtitlesMode::SpeechOnly);
        assert!(!settings.interface.subtitle_speaker_names);

        settings.interface.subtitles_mode = SubtitlesMode::FullWithTranslation;
        settings.interface.subtitle_speaker_names = true;
        let mut loaded: PlayerSettings = serde_json::from_str(&settings.to_json_string_pretty().unwrap()).unwrap();
        assert_eq!(loaded.interface.subtitles_mode, SubtitlesMode::FullWithTranslation);
        assert!(loaded.interface.subtitle_speaker_names);

        loaded.reset_tab(SettingsTab::Interface, GraphicsPreset::High, profile);
        assert_eq!(loaded.interface.subtitles_mode, SubtitlesMode::SpeechOnly);
        assert!(!loaded.interface.subtitle_speaker_names);
    }

    #[test]
    fn json_roundtrip_recovery_hardware_and_sharpening_migration() {
        let dir = TempDirGuard::new("roundtrip");
        let path = dir.0.join("config/player_settings.json");
        let profile = ProductionFrontendProfileId::Balanced1080p;
        let mut settings =
            PlayerSettings::with_hardware(Some("RTX 4080"), Some("Vulkan"), Some("DiscreteGpu"), profile);
        settings.display.display_mode = DisplayMode::Windowed;
        settings.display.resolution = (1600, 900);
        settings.display.gameplay_fps_limit = FpsLimit::Fixed(144);
        settings.audio.music_volume = 42;
        settings.set_mono_audio(true);
        settings.kbm.rebind_key(GameAction::Pet, BindingSlotIndex::Primary, BindableKey::KeyT);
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
        assert!(notice.is_none());
        assert_eq!(loaded.display.resolution, (1600, 900));
        assert_eq!(loaded.gameplay.island_hatch_limit, 17);
        assert!(loaded.audio.mono_audio && loaded.accessibility.mono_audio);
        assert_eq!(loaded.kbm.slot_for(GameAction::Pet).primary, Some(BindableKey::KeyT));

        // GPU change + monitor bounds clamp
        let (mut gpu_changed, notice) = PlayerSettings::load_or_recover(
            &path,
            Some("Intel(R) UHD 770"),
            Some("Vulkan"),
            Some("IntegratedGpu"),
            ProductionFrontendProfileId::MinSpecComfort1080p,
        );
        assert!(notice.unwrap().contains("GPU changed"));
        assert_eq!(gpu_changed.graphics.preset, GraphicsPreset::Medium);
        gpu_changed.display.monitor_name = Some("Disconnected".into());
        gpu_changed.display.resolution = (3840, 2160);
        gpu_changed.display.display_mode = DisplayMode::ExclusiveFullscreen;
        assert!(gpu_changed
            .validate_against_monitors(&[("Primary".into(), (1920, 1080), vec![(1920, 1080, 60)])])
            .is_some());
        assert_eq!(gpu_changed.display.resolution, (1920, 1080));
        assert_eq!(gpu_changed.display.display_mode, DisplayMode::BorderlessWindowed);

        // Corrupt & schema recovery
        let corrupt = dir.0.join("corrupt.json");
        fs::write(&corrupt, "{ bad json").unwrap();
        let (rec, n) = PlayerSettings::load_or_recover(&corrupt, Some("RTX 4090"), None, Some("DiscreteGpu"), profile);
        assert!(n.is_some() && rec.graphics.preset == GraphicsPreset::Ultra);
        fs::write(&corrupt, r#"{"schema":"old","schema_version":99}"#).unwrap();
        assert!(PlayerSettings::load_or_recover(&corrupt, None, None, None, profile).1.unwrap().contains("schema"));

        // Legacy sharpening migration
        let mut legacy = PlayerSettings::with_hardware(None, None, None, profile);
        legacy.graphics.apply_preset(GraphicsPreset::High);
        legacy.graphics.sharpening_percent = 25;
        fs::write(&corrupt, serde_json::to_vec(&legacy).unwrap()).unwrap();
        assert_eq!(
            PlayerSettings::load_or_recover(&corrupt, None, None, None, profile).0.graphics.sharpening_percent,
            0
        );
    }

    #[test]
    fn older_keymaps_keep_owned_f9_and_only_give_shaper_a_free_key() {
        use BindableKey::*;
        use BindingSlotIndex::Primary;
        use GameAction::*;
        for claimed in [false, true] {
            let mut keyboard = KeyboardMouseSettings::default();
            keyboard.keybindings.remove(&ToggleShaper);
            if claimed {
                keyboard.rebind_key(Pet, Primary, F9);
            }
            keyboard.sanitize();
            assert_eq!(keyboard.slot_for(Pet).primary, Some(if claimed { F9 } else { KeyC }));
            assert_eq!(keyboard.slot_for(ToggleShaper).primary, (!claimed).then_some(F9));
            assert!(keyboard.slot_for(ToggleShaper).secondary.is_none());
        }
    }

    #[test]
    fn keybind_migration_conflict_swap_and_southpaw_persistence() {
        use GameAction::*;
        let mut kbm = KeyboardMouseSettings::default();
        for a in [Speed2x, Speed4x, OpenMap, OpenFamily] {
            kbm.keybindings.remove(&a);
        }
        kbm.keybindings.insert(
            SpeedMax,
            KeyBindingSlot { primary: Some(BindableKey::Digit2), secondary: Some(BindableKey::BracketRight) },
        );
        kbm.rebind_key(Pet, BindingSlotIndex::Secondary, BindableKey::Digit4);
        kbm.sanitize();
        assert_eq!(kbm.slot_for(Speed2x), Speed2x.default_slot());
        assert_eq!(kbm.slot_for(SpeedMax), SpeedMax.default_slot());
        assert_eq!(kbm.slot_for(Speed4x), KeyBindingSlot::default());
        assert!(kbm.rebind_key(Pet, BindingSlotIndex::Primary, BindableKey::KeyK).is_some());
        assert_eq!(kbm.slot_for(Praise).primary, Some(BindableKey::KeyC));
        kbm.clear_key(Pet, BindingSlotIndex::Primary);
        assert_eq!(kbm.slot_for(Pet).primary, None);

        let mut pad = ControllerSettings::default();
        pad.set_control_scheme(ControllerScheme::Southpaw);
        assert!(pad.rebind_button(GamepadAction::Confirm, BindableGamepadButton::East).is_some());
        assert_eq!(pad.button_for(GamepadAction::Back), Some(BindableGamepadButton::South));
        assert_eq!(pad.control_scheme, ControllerScheme::Custom);
        assert!(pad.effective_swap_sticks());
    }

    #[test]
    fn presets_colorblind_and_stick_curve_invariants() {
        let mut gfx =
            GraphicsSettings::for_preset(GraphicsPreset::High, ProductionFrontendProfileId::MinSpecComfort1080p);
        gfx.vignette = true;
        gfx.sync_preset_from_subsettings();
        assert_eq!(gfx.preset, GraphicsPreset::Custom);

        let mut hud = InterfaceSettings::default();
        hud.apply_hud_preset(HudPreset::Minimal);
        hud.show_focus_lantern = true;
        hud.sync_hud_preset();
        assert_eq!(hud.hud_preset, HudPreset::Custom);

        for mode in ColorblindMode::ALL {
            for c in transform_color_rgb([0.9, 0.2, 0.1], mode, 1.0) {
                assert!((0.0..=1.0).contains(&c));
            }
        }
        assert_eq!(StickResponseCurve::Standard.shape_axis(0.05, 0.12, 0.95), 0.0);
        assert!((StickResponseCurve::Linear.shape_axis(0.95, 0.12, 0.95) - 1.0).abs() < 1e-5);
        assert!((StickResponseCurve::Dynamic.shape_axis(-0.99, 0.12, 0.95) + 1.0).abs() < 1e-5);
    }

    #[test]
    fn unreadable_settings_report_recovery_and_atomic_save_respects_budget() {
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let profile = ProductionFrontendProfileId::Balanced1080p;

        let missing = scratch.path().join("missing.json");
        assert!(PlayerSettings::load_or_recover(&missing, None, None, None, profile).1.is_none());

        // A directory or inaccessible/dangling target must never silently return None.
        let as_dir = scratch.path().join("dir_settings.json");
        fs::create_dir(&as_dir).unwrap();
        let (_, dir_notice) = PlayerSettings::load_or_recover(&as_dir, None, None, None, profile);
        assert!(dir_notice
            .as_deref()
            .is_some_and(|n| n.contains("unreadable") && n.contains("restored safe defaults")));

        #[cfg(unix)]
        {
            let dangling = scratch.path().join("dangling.json");
            std::os::unix::fs::symlink(scratch.path().join("absent.json"), &dangling).unwrap();
            let (_, link_notice) = PlayerSettings::load_or_recover(&dangling, None, None, None, profile);
            assert!(link_notice
                .as_deref()
                .is_some_and(|n| n.contains("unreadable") && n.contains("restored safe defaults")));
        }

        let budgeted_dir = alife_storage::TemporaryDirectory::new().unwrap();
        let path = budgeted_dir.path().join("player_settings.json");
        let mut settings = PlayerSettings::default();
        settings.save_atomic(&path).unwrap();
        let saved = fs::read(&path).unwrap();

        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            let lock = fs::OpenOptions::new().read(true).share_mode(0).open(&path).unwrap();
            let (_, lock_notice) = PlayerSettings::load_or_recover(&path, None, None, None, profile);
            assert!(lock_notice
                .as_deref()
                .is_some_and(|n| n.contains("unreadable") && n.contains("restored safe defaults")));
            drop(lock);
        }

        let budget = alife_storage::OutputBudget::register(budgeted_dir.path(), saved.len() as u64 + 32).unwrap();
        settings.audio.master_volume = 37;
        let err = settings.save_atomic(&path).unwrap_err();
        assert!(matches!(err, GameAppShellError::Io(ref io) if io.kind() == std::io::ErrorKind::StorageFull));
        assert_eq!(fs::read(&path).unwrap(), saved);
        assert_eq!(budget.usage().unwrap().used, saved.len() as u64);
        assert_eq!(fs::read_dir(budgeted_dir.path()).unwrap().count(), 1);
    }
}
