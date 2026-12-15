//! Full 8-tab PC Settings Menu UI with Mouse, Keyboard, Gamepad, and AccessKit parity,
//! live preview vs staged Apply, 15s display revert confirmation, Reset confirms,
//! scrollable rows, and dynamic Descriptions & GPU/CPU/VRAM Performance Impact panel.

use accesskit::{Action as AccessibleAction, Role, Toggled};
use alife_world::MAX_ISLAND_HATCH_LIMIT;
use bevy::{
    a11y::{AccessibilityNode, ActionRequest},
    ecs::message::MessageCursor,
    input::{
        gamepad::{Gamepad, GamepadButton},
        keyboard::{KeyCode, KeyboardInput},
        mouse::MouseWheel,
        ButtonState,
    },
    input_focus::InputFocus,
    prelude::*,
    ui::{ComputedNode, ComputedUiTargetCamera, FocusPolicy, ScrollPosition, UiGlobalTransform},
    window::{PrimaryWindow, Window},
};

use super::{MenuState, Screen};
use crate::{
    player_settings::{
        transform_color_rgb, AnisotropicLevel, AntiAliasingMode, AspectRatioMode,
        AutoSaveFrequency, BackgroundFpsLimit, BindableGamepadButton, BindingSlotIndex,
        CameraDistancePreset, CameraViewMode, ColorblindMode, ColorblindScope,
        ControllerPromptStyle, ControllerScheme, ControllerSettings, DefaultPlaybackSpeed,
        DisplayMode, DynamicRangeMode, FpsLimit, GameAction, GamepadAction, GraphicsPreset,
        HoldTimingMode, HudPreset, MenuFpsLimit, OverlayCorner, PerformanceOverlayMode,
        PlayerSettings, QualityLevel, QualityLevelWithOff, SettingsTab, ShadowQuality,
        SpeechFrequencySetting, StickResponseCurve, SubtitleColor, SubtitleSize, SubtitlesMode,
        TonemappingMode, UiTextSize, VSyncMode,
    },
    production_voxel_renderer::{
        sanctuary_audio::{AudioCue, AudioEventQueue},
        sanctuary_ink as ink,
        settings_runtime::{
            bindable_to_gamepad_button, gamepad_button_to_bindable, keycode_to_bindable,
            ActiveInputKind, DetectedMonitorInfo, PlayerSettingsState,
        },
    },
    ProductionFrontendProfileId,
};

const MAX_ROWS_POOL: usize = 9 + GameAction::ALL.len();
const ROW_STRIDE_PX: f32 = 42.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SettingApplyMode {
    LivePreview,
    RequiresApply,
    RestartRequired,
}

impl SettingApplyMode {
    const fn label(self) -> &'static str {
        match self {
            Self::LivePreview => "Applies Live",
            Self::RequiresApply => "Requires Apply",
            Self::RestartRequired => "Restart Required",
        }
    }

    const fn color(self) -> Color {
        match self {
            Self::LivePreview => Color::srgb(0.53, 0.86, 0.76),
            Self::RequiresApply => Color::srgb(0.95, 0.78, 0.42),
            Self::RestartRequired => Color::srgb(0.95, 0.48, 0.38),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ImpactLevel {
    Low,
    Medium,
    High,
}

impl ImpactLevel {
    const fn short(self) -> &'static str {
        match self {
            Self::Low => "Low",
            Self::Medium => "Med",
            Self::High => "High",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ControlKind {
    Toggle,
    Stepper,
    Slider,
    AudioBus,
    Keybind,
    GamepadBind,
    Action,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SettingId {
    // 1. Display
    DisplayMode,
    Monitor,
    Resolution,
    AspectRatio,
    RefreshRate,
    Vsync,
    GameplayFpsLimit,
    MenuFpsLimit,
    BackgroundFpsLimit,
    Brightness,
    SafeArea,
    // 2. Graphics
    GraphicsPreset,
    WorldScaleProfile,
    AntiAliasing,
    Sharpening,
    AnisotropicFiltering,
    ShadowQuality,
    SoftContactShadows,
    AmbientOcclusion,
    AtmosphericFog,
    ViewDistance,
    FoliageDensity,
    EffectsQuality,
    WaterQuality,
    Tonemapping,
    Vignette,
    // 3. Audio
    MasterVolume,
    MusicVolume,
    SfxVolume,
    VoiceVolume,
    AmbientVolume,
    UiVolume,
    DynamicRange,
    SpatialAudio,
    MonoAudio,
    MuteWhenUnfocused,
    TestAudio,
    // 4. Keyboard & Mouse
    KbmPanSens,
    KbmDragSensX,
    KbmDragSensY,
    KbmLinkDragXy,
    KbmZoomSens,
    KbmEdgeScrolling,
    KbmInvertDragX,
    KbmInvertDragY,
    KbmInvertZoom,
    Keybind(GameAction),
    // 5. Controller / Gamepad
    PadButtonPrompts,
    PadScheme,
    PadSensX,
    PadSensY,
    PadInvertX,
    PadInvertY,
    PadInvertZoom,
    PadResponseCurve,
    PadLeftDeadInner,
    PadLeftDeadOuter,
    PadRightDeadInner,
    PadRightDeadOuter,
    PadTriggerDeadzone,
    PadVibrationEnabled,
    PadVibrationIntensity,
    PadTestVibration,
    PadBind(GamepadAction),
    // 6. Gameplay
    PauseOnFocusLoss,
    DefaultSpeed,
    IslandHatchLimit,
    AutoSave,
    DefaultCameraMode,
    DefaultCameraDistance,
    AutoFollowSelection,
    SmoothPortraitCamera,
    ContextualHints,
    Footprints,
    CareSleepCues,
    // 7. Interface & Subtitles
    UiScale,
    HudOpacity,
    HudPreset,
    ShowStatusBar,
    ShowCreaturePanel,
    ShowCareDock,
    ShowCornerButtons,
    ShowFocusLantern,
    SubtitlesMode,
    SpeechFrequency,
    SubtitleSize,
    SubtitleBgOpacity,
    SubtitleSpeakerNames,
    SubtitleColor,
    PerfOverlay,
    OverlayPosition,
    // 8. Accessibility
    ColorblindMode,
    ColorblindScope,
    ColorblindIntensity,
    HighContrastMode,
    UiTextSize,
    ReducedMotion,
    UrgentNeedCaptions,
    HoldToGrabTiming,
    AccessMonoAudio,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SettingMeta {
    pub title: &'static str,
    pub description: &'static str,
    pub kind: ControlKind,
    pub apply_mode: SettingApplyMode,
    pub gpu: ImpactLevel,
    pub cpu: ImpactLevel,
    pub vram: ImpactLevel,
}

pub(crate) fn rows_for_tab(tab: SettingsTab) -> Vec<SettingId> {
    match tab {
        SettingsTab::Display => vec![
            SettingId::DisplayMode,
            SettingId::Monitor,
            SettingId::Resolution,
            SettingId::AspectRatio,
            SettingId::RefreshRate,
            SettingId::Vsync,
            SettingId::GameplayFpsLimit,
            SettingId::MenuFpsLimit,
            SettingId::BackgroundFpsLimit,
            SettingId::Brightness,
            SettingId::SafeArea,
        ],
        SettingsTab::Graphics => vec![
            SettingId::GraphicsPreset,
            SettingId::WorldScaleProfile,
            SettingId::AntiAliasing,
            SettingId::Sharpening,
            SettingId::AnisotropicFiltering,
            SettingId::ShadowQuality,
            SettingId::SoftContactShadows,
            SettingId::AmbientOcclusion,
            SettingId::AtmosphericFog,
            SettingId::ViewDistance,
            SettingId::FoliageDensity,
            SettingId::EffectsQuality,
            SettingId::WaterQuality,
            SettingId::Tonemapping,
            SettingId::Vignette,
        ],
        SettingsTab::Audio => vec![
            SettingId::MasterVolume,
            SettingId::MusicVolume,
            SettingId::SfxVolume,
            SettingId::VoiceVolume,
            SettingId::AmbientVolume,
            SettingId::UiVolume,
            SettingId::DynamicRange,
            SettingId::SpatialAudio,
            SettingId::MonoAudio,
            SettingId::MuteWhenUnfocused,
            SettingId::TestAudio,
        ],
        SettingsTab::Keyboard => {
            let mut rows = vec![
                SettingId::KbmPanSens,
                SettingId::KbmDragSensX,
                SettingId::KbmDragSensY,
                SettingId::KbmLinkDragXy,
                SettingId::KbmZoomSens,
                SettingId::KbmEdgeScrolling,
                SettingId::KbmInvertDragX,
                SettingId::KbmInvertDragY,
                SettingId::KbmInvertZoom,
            ];
            for action in GameAction::ALL {
                rows.push(SettingId::Keybind(action));
            }
            rows
        }
        SettingsTab::Controller => {
            let mut rows = vec![
                SettingId::PadButtonPrompts,
                SettingId::PadScheme,
                SettingId::PadSensX,
                SettingId::PadSensY,
                SettingId::PadInvertX,
                SettingId::PadInvertY,
                SettingId::PadInvertZoom,
                SettingId::PadResponseCurve,
                SettingId::PadLeftDeadInner,
                SettingId::PadLeftDeadOuter,
                SettingId::PadRightDeadInner,
                SettingId::PadRightDeadOuter,
                SettingId::PadTriggerDeadzone,
                SettingId::PadVibrationEnabled,
                SettingId::PadVibrationIntensity,
                SettingId::PadTestVibration,
            ];
            for action in GamepadAction::ALL {
                rows.push(SettingId::PadBind(action));
            }
            rows
        }
        SettingsTab::Gameplay => vec![
            SettingId::PauseOnFocusLoss,
            SettingId::DefaultSpeed,
            SettingId::IslandHatchLimit,
            SettingId::AutoSave,
            SettingId::DefaultCameraMode,
            SettingId::DefaultCameraDistance,
            SettingId::AutoFollowSelection,
            SettingId::SmoothPortraitCamera,
            SettingId::ContextualHints,
            SettingId::Footprints,
            SettingId::CareSleepCues,
        ],
        SettingsTab::Interface => vec![
            SettingId::UiScale,
            SettingId::HudOpacity,
            SettingId::HudPreset,
            SettingId::ShowStatusBar,
            SettingId::ShowCreaturePanel,
            SettingId::ShowCareDock,
            SettingId::ShowCornerButtons,
            SettingId::ShowFocusLantern,
            SettingId::SubtitlesMode,
            SettingId::SpeechFrequency,
            SettingId::SubtitleSize,
            SettingId::SubtitleBgOpacity,
            SettingId::SubtitleSpeakerNames,
            SettingId::SubtitleColor,
            SettingId::PerfOverlay,
            SettingId::OverlayPosition,
        ],
        SettingsTab::Accessibility => vec![
            SettingId::ColorblindMode,
            SettingId::ColorblindScope,
            SettingId::ColorblindIntensity,
            SettingId::HighContrastMode,
            SettingId::UiTextSize,
            SettingId::ReducedMotion,
            SettingId::UrgentNeedCaptions,
            SettingId::HoldToGrabTiming,
            SettingId::AccessMonoAudio,
        ],
    }
}

pub(crate) fn meta(id: SettingId) -> SettingMeta {
    use ControlKind::*;
    use ImpactLevel::*;
    use SettingApplyMode::*;
    let m = |title, description, kind, apply_mode, gpu, cpu, vram| SettingMeta {
        title,
        description,
        kind,
        apply_mode,
        gpu,
        cpu,
        vram,
    };
    match id {
        SettingId::DisplayMode => m("Display Mode", "Windowed mode across OS monitors. Borderless Windowed switches seamlessly; Exclusive Fullscreen locks video mode.", Stepper, RequiresApply, Low, Low, Low),
        SettingId::Monitor => m("Display Monitor", "Selects which connected display hosts the Sanctuary window.", Stepper, RequiresApply, Low, Low, Low),
        SettingId::Resolution => m("Resolution", "Output window dimensions in pixels. Higher resolutions sharpen terrain and creatures at higher GPU fill cost.", Stepper, RequiresApply, High, Low, Medium),
        SettingId::AspectRatio => m("Aspect Ratio", "Constrains the camera viewport aspect ratio (Auto fills the window; fixed ratios add letterboxing/pillarboxing).", Stepper, RequiresApply, Low, Low, Low),
        SettingId::RefreshRate => m("Refresh Rate", "Target monitor refresh rate in Exclusive Fullscreen mode.", Stepper, RequiresApply, Medium, Low, Low),
        SettingId::Vsync => m("V-Sync", "Synchronizes presentation with display vblank to prevent tearing. Half-Rate caps to half monitor Hz.", Stepper, RequiresApply, Low, Low, Low),
        SettingId::GameplayFpsLimit => m("FPS Limit (Gameplay)", "Caps frame pacing during active habitat play (30-300 FPS or Unlimited) to manage GPU heat.", Slider, LivePreview, Medium, Medium, Low),
        SettingId::MenuFpsLimit => m("FPS Limit (Menus)", "Caps frame rate while the Sanctuary menu is open to prevent coil whine.", Stepper, LivePreview, Low, Low, Low),
        SettingId::BackgroundFpsLimit => m("Background FPS Limit", "Limits frame rate while unfocused or Alt-Tabbed to save power.", Stepper, LivePreview, Low, Low, Low),
        SettingId::Brightness => m("Brightness / Gamma", "Adjusts midtone gamma and exposure using live ColorGrading. Use the 3-swatch calibration chart to tune darks and highlights.", Slider, LivePreview, Low, Low, Low),
        SettingId::SafeArea => m("Safe Area / Screen Bounds", "Insets corner HUD panels, Status Bar, Care Dock, and performance overlays inward from display edges (85%-100%).", Slider, LivePreview, Low, Low, Low),

        SettingId::GraphicsPreset => m("Graphics Preset", "Sets coordinated visual quality tiers. Automatically switches to Custom if any graphics option is changed.", Stepper, RequiresApply, High, Medium, Medium),
        SettingId::WorldScaleProfile => m("World Scale Profile", "Selects next-launch habitat scale, creature capacity budget, and neural heap allocation.", Stepper, RestartRequired, High, High, High),
        SettingId::AntiAliasing => m("Anti-Aliasing", "Smooths jagged polygon edges using FXAA, SMAA (Low/Med/High), or 4x MSAA.", Stepper, RequiresApply, Medium, Low, Medium),
        SettingId::Sharpening => m("Contrast Sharpening", "Post-process Contrast Adaptive Sharpening intensity over terrain details and foliage.", Slider, LivePreview, Low, Low, Low),
        SettingId::AnisotropicFiltering => m("Texture Filtering", "Improves oblique ground and terrain texture clarity at grazing angles.", Stepper, RequiresApply, Low, Low, Low),
        SettingId::ShadowQuality => m("Shadow Quality", "Controls directional sun shadow map resolution, cascade count, and shadow edge filtering.", Stepper, RequiresApply, High, Medium, Medium),
        SettingId::SoftContactShadows => m("Contact Shadows", "Renders soft penumbra pools directly beneath resting creatures, toys, and food.", Toggle, RequiresApply, Low, Low, Low),
        SettingId::AmbientOcclusion => m("Terrain AO", "Baked horizon-angle crevice darkening across island valleys and ridges.", Stepper, RequiresApply, Low, Low, Low),
        SettingId::AtmosphericFog => m("Atmospheric Fog", "Controls warm aerial distance haze and far-plane softening across the island.", Stepper, RequiresApply, Low, Low, Low),
        SettingId::ViewDistance => m("View / Draw Distance", "Scales prop culling distance across the island diorama.", Stepper, RequiresApply, High, Medium, Low),
        SettingId::FoliageDensity => m("Foliage / Grass Density", "Thins or enriches instanced groundcover tuft clusters across meadows and coasts.", Stepper, RequiresApply, High, Low, Low),
        SettingId::EffectsQuality => m("Effects / Particles", "Toggles and scales GPU particle emitters and care feedback sparkles.", Stepper, RequiresApply, Medium, Low, Low),
        SettingId::WaterQuality => m("Water Shader Quality", "Scales shoreline wave strength, animated hexagonal ripples, and coastal foam density.", Stepper, RequiresApply, Medium, Low, Low),
        SettingId::Tonemapping => m("Tonemapping", "Selects HDR-to-display filmic tone curve (TonyMcMapface, ACES Fitted, AgX, Reinhard, None).", Stepper, RequiresApply, Low, Low, Low),
        SettingId::Vignette => m("Edge Vignette", "Adds a gentle, tactile dark perimeter frame around the viewport edges.", Toggle, LivePreview, Low, Low, Low),

        SettingId::MasterVolume => m("Master Volume", "Overall gain applied across every Sanctuary audio bus. Includes quick Mute toggle.", AudioBus, LivePreview, Low, Low, Low),
        SettingId::MusicVolume => m("Music Volume", "Controls the gentle procedural pentatonic sanctuary bed.", AudioBus, LivePreview, Low, Low, Low),
        SettingId::SfxVolume => m("SFX Volume", "Controls creature care touches, pebbles, shutter clicks, and save chimes.", AudioBus, LivePreview, Low, Low, Low),
        SettingId::VoiceVolume => m("Creature Voice Volume", "Controls vocalized creature chirps and syllable tones.", AudioBus, LivePreview, Low, Low, Low),
        SettingId::AmbientVolume => m("Ambient Volume", "Controls gentle habitat wind breeze and continuous environmental ambience.", AudioBus, LivePreview, Low, Low, Low),
        SettingId::UiVolume => m("UI / Menu Sounds", "Controls tactile menu hover, navigation, toggle, and confirm sounds.", AudioBus, LivePreview, Low, Low, Low),
        SettingId::DynamicRange => m("Dynamic Range", "Shapes stereo dynamics between Wide Cinema, Standard, and compressed Night Mode.", Stepper, LivePreview, Low, Low, Low),
        SettingId::SpatialAudio => m("Spatial / 3D Stereo", "Applies gentle stereo left/right panning to creature voices and world cues.", Toggle, LivePreview, Low, Low, Low),
        SettingId::MonoAudio => m("Mono Audio", "Mixes left and right stereo channels equally into mono output (mirrored in Accessibility).", Toggle, LivePreview, Low, Low, Low),
        SettingId::MuteWhenUnfocused => m("Mute When Unfocused", "Silences all active audio buses automatically while Alt-Tabbed away.", Toggle, LivePreview, Low, Low, Low),
        SettingId::TestAudio => m("Test Audio Output", "Plays a brief 3-note chime across stereo channels using current volume and mix settings.", Action, LivePreview, Low, Low, Low),

        SettingId::KbmPanSens => m("Pan Sensitivity", "Scales keyboard and screen-edge camera pan speed (20%-300%).", Slider, LivePreview, Low, Low, Low),
        SettingId::KbmDragSensX => m("Mouse Drag X", "Scales horizontal middle-mouse camera drag speed.", Slider, LivePreview, Low, Low, Low),
        SettingId::KbmDragSensY => m("Mouse Drag Y", "Scales vertical middle-mouse camera drag speed (tracks X while Linked).", Slider, LivePreview, Low, Low, Low),
        SettingId::KbmLinkDragXy => m("Link Drag X/Y", "Keeps horizontal and vertical middle-mouse drag sensitivity synchronized.", Toggle, LivePreview, Low, Low, Low),
        SettingId::KbmZoomSens => m("Zoom Sensitivity", "Scales scroll wheel camera zoom step speed.", Slider, LivePreview, Low, Low, Low),
        SettingId::KbmEdgeScrolling => m("Edge Scrolling", "Pans the camera when the cursor rests near the edges of the focused window.", Toggle, LivePreview, Low, Low, Low),
        SettingId::KbmInvertDragX => m("Invert Drag X", "Reverses horizontal middle-mouse camera dragging direction.", Toggle, LivePreview, Low, Low, Low),
        SettingId::KbmInvertDragY => m("Invert Drag Y", "Reverses vertical middle-mouse camera dragging direction.", Toggle, LivePreview, Low, Low, Low),
        SettingId::KbmInvertZoom => m("Invert Zoom Scroll", "Reverses scroll wheel zoom direction.", Toggle, LivePreview, Low, Low, Low),
        SettingId::Keybind(act) => SettingMeta {
            title: act.label(),
            description: "Primary & Secondary keyboard bindings. Click a slot or press Enter to rebind (Esc cancels, Del/Backspace clears; conflicts swap cleanly).",
            kind: Keybind,
            apply_mode: LivePreview,
            gpu: Low,
            cpu: Low,
            vram: Low,
        },

        SettingId::PadButtonPrompts => m("Button Prompts", "Overrides on-screen controller glyph style (Auto-Detect uses USB vendor ID).", Stepper, LivePreview, Low, Low, Low),
        SettingId::PadScheme => m("Control Scheme", "Default (Left Stick pan, Right Stick zoom) or Southpaw (swapped sticks).", Stepper, LivePreview, Low, Low, Low),
        SettingId::PadSensX => m("Stick Sens X", "Scales horizontal analog stick camera pan rate (10%-200%).", Slider, LivePreview, Low, Low, Low),
        SettingId::PadSensY => m("Stick Sens Y", "Scales vertical stick pan & zoom rate (10%-200%).", Slider, LivePreview, Low, Low, Low),
        SettingId::PadInvertX => m("Invert Stick X", "Reverses horizontal controller pan axis.", Toggle, LivePreview, Low, Low, Low),
        SettingId::PadInvertY => m("Invert Stick Y", "Reverses vertical controller pan axis.", Toggle, LivePreview, Low, Low, Low),
        SettingId::PadInvertZoom => m("Invert Stick Zoom", "Reverses controller zoom stick direction.", Toggle, LivePreview, Low, Low, Low),
        SettingId::PadResponseCurve => m("Response Curve", "Shapes stick ramp across Standard exponential, Linear, or S-Curve Dynamic.", Stepper, LivePreview, Low, Low, Low),
        SettingId::PadLeftDeadInner => m("Left Stick Inner DZ", "Ignores slight left-stick drift near center (0%-40%).", Slider, LivePreview, Low, Low, Low),
        SettingId::PadLeftDeadOuter => m("Left Stick Outer DZ", "Outer deflection saturation threshold for Left Stick (70%-100%).", Slider, LivePreview, Low, Low, Low),
        SettingId::PadRightDeadInner => m("Right Stick Inner DZ", "Ignores slight right-stick drift near center (0%-40%).", Slider, LivePreview, Low, Low, Low),
        SettingId::PadRightDeadOuter => m("Right Stick Outer DZ", "Outer deflection saturation threshold for Right Stick (70%-100%).", Slider, LivePreview, Low, Low, Low),
        SettingId::PadTriggerDeadzone => m("Trigger Deadzone", "Minimum depression before LT/RT triggers register input.", Slider, LivePreview, Low, Low, Low),
        SettingId::PadVibrationEnabled => m("Vibration / Haptics", "Enables subtle haptic rumble on tactile actions and confirmation pulses.", Toggle, LivePreview, Low, Low, Low),
        SettingId::PadVibrationIntensity => m("Vibration Intensity", "Scales motor strength when gamepad vibration triggers (0%-100%).", Slider, LivePreview, Low, Low, Low),
        SettingId::PadTestVibration => m("Test Vibration", "Pulses connected controllers using the configured haptic strength.", Action, LivePreview, Low, Low, Low),
        SettingId::PadBind(act) => SettingMeta {
            title: act.label(),
            description: "Custom gamepad button assignment. Conflicts automatically swap with the displaced action.",
            kind: GamepadBind,
            apply_mode: LivePreview,
            gpu: Low,
            cpu: Low,
            vram: Low,
        },

        SettingId::PauseOnFocusLoss => m("Pause on Focus Loss", "Automatically pauses world time when window loses focus.", Toggle, LivePreview, Low, Low, Low),
        SettingId::DefaultSpeed => m("Default Playback Speed", "Initial world tick speed chosen on future launches (1x Normal vs Max Speed).", Stepper, LivePreview, Low, Medium, Low),
        SettingId::IslandHatchLimit => m("Island Hatch Limit", "Eggs wait when the living population reaches this number. Eggs don't count toward it. Set to 0 to pause hatching. Larger populations use more memory.", Slider, RequiresApply, High, High, High),
        SettingId::AutoSave => m("Auto-Save Frequency", "Periodically commits a durable habitat save while running unpaused outside menus.", Stepper, LivePreview, Low, Low, Low),
        SettingId::DefaultCameraMode => m("Default Camera Mode", "Camera view restored when launching or pressing Reset Camera View.", Stepper, LivePreview, Low, Low, Low),
        SettingId::DefaultCameraDistance => m("Camera Zoom Distance", "Initial and Reset View zoom framing distance (Close, Medium, Far).", Stepper, LivePreview, Low, Low, Low),
        SettingId::AutoFollowSelection => m("Auto-Follow Selection", "Locks camera tracking onto newly clicked or selected creatures.", Toggle, LivePreview, Low, Low, Low),
        SettingId::SmoothPortraitCamera => m("Smooth Portrait Camera", "Tilts gently into close creature framing and keepsake focus glides.", Toggle, LivePreview, Low, Low, Low),
        SettingId::ContextualHints => m("Contextual Hints", "Shows first-visit floating invitation hints beside the Care Dock.", Toggle, LivePreview, Low, Low, Low),
        SettingId::Footprints => m("Creature Footprints", "Renders tactile soft soil trails behind moving creatures.", Toggle, LivePreview, Low, Low, Low),
        SettingId::CareSleepCues => m("Care & Sleep World Cues", "Renders 3D floating care feedback icons and sleep bubbles above creatures.", Toggle, LivePreview, Low, Low, Low),

        SettingId::UiScale => m("HUD / UI Scale", "Scales interface layout across high-DPI displays (75%-150%; safely locked on small viewports).", Slider, LivePreview, Low, Low, Low),
        SettingId::HudOpacity => m("HUD Opacity", "Controls background translucency for Status Bar and Care Dock (25%-100%).", Slider, LivePreview, Low, Low, Low),
        SettingId::HudPreset => m("HUD Preset", "Switches between Full, Minimal, Off, and Custom HUD element visibility.", Stepper, LivePreview, Low, Low, Low),
        SettingId::ShowStatusBar => m("Status Bar", "Shows top-left rendered creature counter and playback speed chip.", Toggle, LivePreview, Low, Low, Low),
        SettingId::ShowCreaturePanel => m("Creature Needs Panel", "Shows top-left selected creature drive bars when a creature is selected.", Toggle, LivePreview, Low, Low, Low),
        SettingId::ShowCareDock => m("Care Dock", "Shows bottom-center food, pet, toy, praise, scold, garden, and fieldglass tools.", Toggle, LivePreview, Low, Low, Low),
        SettingId::ShowCornerButtons => m("Menu & Shutter Buttons", "Shows top-right corner Menu and Field Camera shutter buttons.", Toggle, LivePreview, Low, Low, Low),
        SettingId::ShowFocusLantern => m("Focus Lantern Marker", "Displays floating 3D marker lantern above hovered/selected creatures.", Toggle, LivePreview, Low, Low, Low),
        SettingId::SubtitlesMode => m("Dialogue Subtitles", "Displays creature vocalizations and rendered SLM translations at the bottom banner.", Stepper, LivePreview, Low, Low, Low),
        SettingId::SpeechFrequency => m("Speech Frequency", "Controls how frequently nearby creature utterances surface visually.", Stepper, LivePreview, Low, Low, Low),
        SettingId::SubtitleSize => m("Subtitle Text Size", "Sets Dialogue Subtitle banner typography scale (Small to Extra Large).", Stepper, LivePreview, Low, Low, Low),
        SettingId::SubtitleBgOpacity => m("Subtitle Backing Opacity", "Controls contrast plate darkness behind Dialogue Subtitles (0%-100%).", Slider, LivePreview, Low, Low, Low),
        SettingId::SubtitleSpeakerNames => m("Subtitle Speaker Names", "Prefixes active subtitles with the speaking creature's name.", Toggle, LivePreview, Low, Low, Low),
        SettingId::SubtitleColor => m("Subtitle Text Color", "Selects high-legibility ink tint for dialogue subtitles.", Stepper, LivePreview, Low, Low, Low),
        SettingId::PerfOverlay => m("Performance Overlay", "Displays real-time FPS, frame time ms, CPU/RAM usage, adapter, and simulation tick.", Stepper, LivePreview, Low, Low, Low),
        SettingId::OverlayPosition => m("Overlay Position", "Selects screen corner for the Performance Telemetry overlay.", Stepper, LivePreview, Low, Low, Low),

        SettingId::ColorblindMode => m("Colorblind Mode", "Applies Daltonization shift to warning meters, subtitles, and optional full-world color grading.", Stepper, LivePreview, Low, Low, Low),
        SettingId::ColorblindScope => m("Colorblind Scope", "Choose between UI/HUD Only or Full World + UI color adaptation.", Stepper, LivePreview, Low, Low, Low),
        SettingId::ColorblindIntensity => m("Colorblind Intensity", "Scales blend strength of the active colorblind transformation (0%-100%).", Slider, LivePreview, Low, Low, Low),
        SettingId::HighContrastMode => m("High Contrast Mode", "Maximizes borders, text brightness, and subtitle contrast cards for high legibility.", Toggle, LivePreview, Low, Low, Low),
        SettingId::UiTextSize => m("UI Text Size", "Enlarges menu, settings, and subtitle typography (Normal vs Large).", Stepper, LivePreview, Low, Low, Low),
        SettingId::ReducedMotion => m("Reduced Motion", "Disables grass wind sway, camera portrait tilt sweeps, and floating cue bobbing.", Toggle, LivePreview, Low, Low, Low),
        SettingId::UrgentNeedCaptions => m("Off-Screen Urgent Captions", "Shows a clear visual alert pill whenever any creature has an urgent unaddressed need.", Toggle, LivePreview, Low, Low, Low),
        SettingId::HoldToGrabTiming => m("Hold-to-Grab Timing", "Reduces mouse hold duration required to pick up creatures or food (Standard, Short, Instant).", Stepper, LivePreview, Low, Low, Low),
        SettingId::AccessMonoAudio => m("Mono Audio (Synced)", "Mixes stereo audio down to mono output (mirrored with Audio tab).", Toggle, LivePreview, Low, Low, Low),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SettingsModal {
    UnsavedChanges {
        selected: usize,
    },
    DisplayRevertConfirm {
        selected: usize,
    },
    ConfirmResetTab {
        selected: usize,
    },
    ConfirmResetAll {
        selected: usize,
    },
    CaptureKey {
        action: GameAction,
        slot: BindingSlotIndex,
    },
    CaptureGamepad {
        action: GamepadAction,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum FocusZone {
    #[default]
    Rows,
    Footer,
}

#[derive(Resource, Clone, PartialEq)]
pub(crate) struct SettingsUiState {
    pub tab: SettingsTab,
    pub focus_zone: FocusZone,
    pub selected_row: usize,
    pub selected_footer: usize,
    pub sub_slot: usize,
    pub hovered_row: Option<usize>,
    last_cursor: Option<Vec2>,
    pub scroll_y: f32,
    pub dragging_slider: Option<SettingId>,
    pub active_modal: Option<SettingsModal>,
    pub release_gate: bool,
    pub gp_repeat_timer: f32,
    gp_repeat_direction: IVec2,
    pub last_conflict_notice: Option<String>,
    pub last_panel_size: Vec2,
    pub exit_after_display_confirm: bool,
    pub capture_back_hold_secs: f32,
    capture_back_pad: Option<Entity>,
}

impl Default for SettingsUiState {
    fn default() -> Self {
        Self {
            tab: SettingsTab::Display,
            focus_zone: FocusZone::Rows,
            selected_row: 0,
            selected_footer: 0,
            sub_slot: 0,
            hovered_row: None,
            last_cursor: None,
            scroll_y: 0.0,
            dragging_slider: None,
            active_modal: None,
            release_gate: true,
            gp_repeat_timer: 0.0,
            gp_repeat_direction: IVec2::ZERO,
            last_conflict_notice: None,
            last_panel_size: Vec2::new(1020.0, 620.0),
            exit_after_display_confirm: false,
            capture_back_hold_secs: 0.0,
            capture_back_pad: None,
        }
    }
}

#[derive(Resource, Default)]
pub(super) struct SettingsInputCursors {
    pub accessible_reader: MessageCursor<ActionRequest>,
    pub nav_key_reader: MessageCursor<KeyboardInput>,
    wheel_reader: MessageCursor<MouseWheel>,
}

pub(super) fn on_enter_settings(world: &mut World) {
    world.init_resource::<SettingsUiState>();
    world.init_resource::<SettingsInputCursors>();
    let has_pending_revert = world
        .get_resource::<PlayerSettingsState>()
        .is_some_and(|s| s.pending_display_revert.is_some());
    {
        let mut ui = world.resource_mut::<SettingsUiState>();
        ui.on_open();
        if has_pending_revert {
            ui.active_modal = Some(SettingsModal::DisplayRevertConfirm { selected: 0 });
        }
    }
    discard_settings_input(world);
}

fn discard_settings_input(world: &mut World) {
    world.resource_scope(|world, mut cursors: Mut<SettingsInputCursors>| {
        if let Some(msgs) = world.get_resource::<Messages<KeyboardInput>>() {
            cursors.nav_key_reader.clear(msgs);
        }
        if let Some(msgs) = world.get_resource::<Messages<ActionRequest>>() {
            cursors.accessible_reader.clear(msgs);
        }
        if let Some(msgs) = world.get_resource::<Messages<MouseWheel>>() {
            cursors.wheel_reader.clear(msgs);
        }
    });
}

impl SettingsUiState {
    pub(crate) fn on_open(&mut self) {
        self.active_modal = None;
        self.focus_zone = FocusZone::Rows;
        self.selected_row = 0;
        self.sub_slot = 0;
        self.scroll_y = 0.0;
        self.dragging_slider = None;
        self.hovered_row = None;
        self.release_gate = true;
        self.last_conflict_notice = None;
        self.exit_after_display_confirm = false;
        self.capture_back_hold_secs = 0.0;
        self.capture_back_pad = None;
        self.gp_repeat_direction = IVec2::ZERO;
        self.gp_repeat_timer = 0.;
    }

    pub(crate) fn select_tab(&mut self, tab: SettingsTab) {
        if self.tab != tab {
            self.tab = tab;
            self.selected_row = 0;
            self.sub_slot = 0;
            self.scroll_y = 0.0;
            self.hovered_row = None;
            self.dragging_slider = None;
            self.focus_zone = FocusZone::Rows;
        }
    }
}

// ---------- UI Marker Components ----------

#[derive(Component)]
pub(crate) struct SettingsRootMarker;
#[derive(Component)]
pub(super) struct SettingsAccessNode;
#[derive(Component)]
struct SettingsRowMember(usize);
#[derive(Component)]
struct SettingsModalNode;
#[derive(Component)]
struct SettingsFooterActionRow;
#[derive(Component)]
struct SettingsTabStrip;
#[derive(Component)]
struct SettingsTabBtn(SettingsTab);
#[derive(Component)]
struct SettingsTabBtnLabel;
#[derive(Component)]
struct SettingsBannerText;
#[derive(Component)]
struct SettingsBodySplit;
#[derive(Component)]
struct SettingsRowsViewport;
#[derive(Component)]
struct SettingsInspectorPane;
#[derive(Component)]
struct SettingsInspectorTitle;
#[derive(Component)]
struct SettingsInspectorDesc;
#[derive(Component)]
struct SettingsInspectorImpact;
#[derive(Component)]
struct SettingsInspectorHardware;
#[derive(Component)]
struct SettingsCalibSwatch(usize);
#[derive(Component)]
struct SettingsCbSwatch(usize);
#[derive(Component)]
struct SettingsSubPreviewBox;
#[derive(Component)]
struct SettingsSubPreviewText;

#[derive(Component)]
struct SettingsRow(usize);
#[derive(Component)]
struct SettingsRowLabel(usize);
#[derive(Component)]
struct SettingsRowBadge(usize);
#[derive(Component)]
struct SettingsRowStepWrap(usize);
#[derive(Component)]
struct SettingsRowStepBtn {
    index: usize,
    dir: i8,
}
#[derive(Component)]
struct SettingsRowValueText(usize);
#[derive(Component)]
struct SettingsRowSliderWrap(usize);
#[derive(Component)]
struct SettingsSliderTrack(usize);
#[derive(Component)]
struct SettingsSliderFill(usize);
#[derive(Component)]
struct SettingsRowMuteBtn(usize);
#[derive(Component)]
struct SettingsRowMuteText(usize);
#[derive(Component)]
struct SettingsRowBindWrap(usize);
#[derive(Component)]
struct SettingsRowBindBtn {
    index: usize,
    slot: usize,
}
#[derive(Component)]
struct SettingsRowBindText {
    index: usize,
    slot: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FooterAction {
    Apply,
    ResetTab,
    ResetAll,
    Back,
}

#[derive(Component)]
struct SettingsFooterBar;
#[derive(Component)]
struct SettingsFooterBtn(FooterAction, usize);
#[derive(Component)]
struct SettingsFooterBtnLabel(FooterAction);
#[derive(Component)]
struct SettingsLegendText;

#[derive(Component)]
struct SettingsModalOverlay;
#[derive(Component)]
struct SettingsModalBox;
#[derive(Component)]
struct SettingsModalTitle;
#[derive(Component)]
struct SettingsModalBody;
#[derive(Component)]
struct SettingsModalBtn(usize);
#[derive(Component)]
struct SettingsModalBtnLabel(usize);

fn acc_node(role: Role, label: &str) -> AccessibilityNode {
    let mut node = accesskit::Node::new(role);
    if !label.is_empty() {
        node.set_label(label);
    }
    node.set_hidden();
    match role {
        Role::Button | Role::Tab | Role::Switch => {
            node.add_action(AccessibleAction::Click);
        }
        Role::Slider => {
            node.add_action(AccessibleAction::Increment);
            node.add_action(AccessibleAction::Decrement);
            node.add_action(AccessibleAction::SetValue);
        }
        Role::Dialog => {
            node.set_modal();
        }
        _ => {}
    }
    AccessibilityNode(node)
}

fn btn_style(height: f32) -> Node {
    Node {
        height: Val::Px(height),
        padding: UiRect::axes(Val::Px(8.0), Val::Px(3.0)),
        border: UiRect::all(Val::Px(2.0)),
        border_radius: BorderRadius::all(Val::Px(8.0)),
        justify_content: JustifyContent::Center,
        align_items: AlignItems::Center,
        flex_shrink: 0.0,
        ..default()
    }
}

pub(super) fn mount(panel: &mut ChildSpawner) {
    panel
        .spawn((
            Name::new("Settings Container"),
            SettingsRootMarker,
            SettingsAccessNode,
            acc_node(Role::GenericContainer, "Settings Content"),
            Node {
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(6.0),
                ..default()
            },
        ))
        .with_children(|root| {
            // Top tab bar
            root.spawn((
                Name::new("Settings Tabs"),
                SettingsTabStrip,
                SettingsAccessNode,
                acc_node(Role::TabList, "Settings Categories"),
                Node {
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Row,
                    flex_wrap: FlexWrap::Wrap,
                    column_gap: Val::Px(4.0),
                    row_gap: Val::Px(4.0),
                    flex_shrink: 0.0,
                    ..default()
                },
            ))
            .with_children(|tabs| {
                for tab in SettingsTab::ALL {
                    tabs.spawn((
                        Name::new(format!("Settings Tab {}", tab.label())),
                        SettingsTabBtn(tab),
                        SettingsAccessNode,
                        Interaction::None,
                        FocusPolicy::Block,
                        acc_node(Role::Tab, tab.full_title()),
                        btn_style(28.0),
                        BackgroundColor(ink::WELL),
                        ink::bevel(true),
                    ))
                    .with_children(|btn| {
                        btn.spawn((
                            SettingsTabBtnLabel,
                            SettingsAccessNode,
                            acc_node(Role::GenericContainer, ""),
                            Text::new(tab.label()),
                            TextFont::from_font_size(12.0),
                            TextColor(ink::PORCELAIN),
                            Pickable::IGNORE,
                        ));
                    });
                }
            });

            // Status / recovery / restart banner
            root.spawn((
                Name::new("Settings Status Banner"),
                SettingsBannerText,
                SettingsAccessNode,
                acc_node(Role::GenericContainer, "Settings Notice"),
                Text::new(""),
                TextFont::from_font_size(11.5),
                TextColor(Color::srgb(0.96, 0.80, 0.42)),
                Node {
                    display: Display::None,
                    flex_shrink: 0.0,
                    ..default()
                },
            ));

            // Middle Split: Left scrollable settings list + Right Descriptions & Performance panel
            root.spawn((
                Name::new("Settings Body Split"),
                SettingsBodySplit,
                SettingsAccessNode,
                acc_node(Role::GenericContainer, "Settings Body"),
                Node {
                    width: Val::Percent(100.0),
                    flex_grow: 1.0,
                    min_height: Val::Px(60.0),
                    flex_direction: FlexDirection::Row,
                    column_gap: Val::Px(10.0),
                    row_gap: Val::Px(6.0),
                    ..default()
                },
            ))
            .with_children(|split| {
                // Scrollable list viewport
                split
                    .spawn((
                        Name::new("Settings Scroll List"),
                        SettingsRowsViewport,
                        SettingsAccessNode,
                        {
                            let mut node = acc_node(Role::GenericContainer, "Settings Controls");
                            node.add_action(AccessibleAction::ScrollUp);
                            node.add_action(AccessibleAction::ScrollDown);
                            node
                        },
                        ScrollPosition(Vec2::ZERO),
                        Node {
                            flex_grow: 1.8,
                            flex_basis: Val::Percent(64.0),
                            height: Val::Percent(100.0),
                            min_height: Val::Px(48.0),
                            flex_direction: FlexDirection::Column,
                            row_gap: Val::Px(4.0),
                            padding: UiRect::all(Val::Px(6.0)),
                            border: UiRect::all(Val::Px(2.0)),
                            border_radius: BorderRadius::all(Val::Px(12.0)),
                            overflow: Overflow::scroll_y(),
                            ..default()
                        },
                        BackgroundColor(Color::srgba(0.055, 0.095, 0.125, 0.86)),
                        ink::bevel(false),
                    ))
                    .with_children(|list| {
                        for idx in 0..MAX_ROWS_POOL {
                            spawn_setting_row(list, idx);
                        }
                    });

                // Descriptions + Performance Impact + Visual Calibrations Inspector
                split
                    .spawn((
                        Name::new("Settings Inspector Panel"),
                        SettingsInspectorPane,
                        SettingsAccessNode,
                        acc_node(Role::Region, "Setting Description & Performance Impact"),
                        Node {
                            flex_grow: 1.0,
                            flex_basis: Val::Percent(36.0),
                            flex_direction: FlexDirection::Column,
                            row_gap: Val::Px(6.0),
                            padding: UiRect::all(Val::Px(10.0)),
                            border: UiRect::all(Val::Px(2.0)),
                            border_radius: BorderRadius::all(Val::Px(12.0)),
                            overflow: Overflow::clip(),
                            ..default()
                        },
                        BackgroundColor(Color::srgba(0.075, 0.125, 0.155, 0.90)),
                        ink::bevel(false),
                    ))
                    .with_children(|insp| {
                        insp.spawn((
                            SettingsInspectorTitle,
                            SettingsAccessNode,
                            acc_node(Role::GenericContainer, ""),
                            Text::new("Display Mode"),
                            TextFont::from_font_size(14.0),
                            TextColor(ink::JADE),
                        ));
                        insp.spawn((
                            SettingsInspectorImpact,
                            SettingsAccessNode,
                            acc_node(Role::GenericContainer, ""),
                            Text::new("GPU: Low | CPU: Low | VRAM: Low"),
                            TextFont::from_font_size(11.5),
                            TextColor(Color::srgb(0.95, 0.80, 0.44)),
                        ));
                        insp.spawn((
                            SettingsInspectorDesc,
                            SettingsAccessNode,
                            acc_node(Role::GenericContainer, ""),
                            Text::new(""),
                            TextFont::from_font_size(12.0),
                            TextColor(ink::PORCELAIN),
                        ));

                        // Visual Brightness 3-Swatch Chart
                        insp.spawn((
                            SettingsAccessNode,
                            acc_node(Role::GenericContainer, "Brightness Reference"),
                            Node {
                                width: Val::Percent(100.0),
                                flex_direction: FlexDirection::Row,
                                column_gap: Val::Px(6.0),
                                padding: UiRect::all(Val::Px(4.0)),
                                border: UiRect::all(Val::Px(1.0)),
                                border_radius: BorderRadius::all(Val::Px(6.0)),
                                align_items: AlignItems::Center,
                                ..default()
                            },
                            BackgroundColor(Color::srgb(0.03, 0.04, 0.04)),
                            BorderColor::all(Color::srgb(0.22, 0.30, 0.30)),
                        ))
                        .with_children(|row| {
                            row.spawn((
                                SettingsAccessNode,
                                acc_node(Role::GenericContainer, ""),
                                Text::new("Luma"),
                                TextFont::from_font_size(10.0),
                                TextColor(Color::srgb(0.70, 0.78, 0.78)),
                            ));
                            for i in 0..3 {
                                row.spawn((
                                    SettingsCalibSwatch(i),
                                    SettingsAccessNode,
                                    acc_node(Role::GenericContainer, ""),
                                    Node {
                                        flex_grow: 1.0,
                                        height: Val::Px(16.0),
                                        border_radius: BorderRadius::all(Val::Px(3.0)),
                                        ..default()
                                    },
                                    BackgroundColor(Color::srgb(0.2, 0.2, 0.2)),
                                ));
                            }
                        });

                        // Colorblind Palette Preview (4 swatches)
                        insp.spawn((
                            SettingsAccessNode,
                            acc_node(Role::GenericContainer, "Palette Preview"),
                            Node {
                                width: Val::Percent(100.0),
                                flex_direction: FlexDirection::Row,
                                column_gap: Val::Px(6.0),
                                padding: UiRect::all(Val::Px(4.0)),
                                border: UiRect::all(Val::Px(1.0)),
                                border_radius: BorderRadius::all(Val::Px(6.0)),
                                align_items: AlignItems::Center,
                                ..default()
                            },
                            BackgroundColor(Color::srgb(0.05, 0.08, 0.09)),
                            BorderColor::all(Color::srgb(0.22, 0.30, 0.30)),
                        ))
                        .with_children(|row| {
                            row.spawn((
                                SettingsAccessNode,
                                acc_node(Role::GenericContainer, ""),
                                Text::new("Tint"),
                                TextFont::from_font_size(10.0),
                                TextColor(Color::srgb(0.70, 0.78, 0.78)),
                            ));
                            for i in 0..4 {
                                row.spawn((
                                    SettingsCbSwatch(i),
                                    SettingsAccessNode,
                                    acc_node(Role::GenericContainer, ""),
                                    Node {
                                        flex_grow: 1.0,
                                        height: Val::Px(14.0),
                                        border_radius: BorderRadius::all(Val::Px(3.0)),
                                        ..default()
                                    },
                                    BackgroundColor(ink::JADE),
                                ));
                            }
                        });

                        // Live Subtitle Card Preview
                        insp.spawn((
                            SettingsSubPreviewBox,
                            SettingsAccessNode,
                            acc_node(Role::GenericContainer, "Subtitle Preview"),
                            Node {
                                width: Val::Percent(100.0),
                                padding: UiRect::axes(Val::Px(8.0), Val::Px(4.0)),
                                border: UiRect::all(Val::Px(1.0)),
                                border_radius: BorderRadius::all(Val::Px(6.0)),
                                ..default()
                            },
                            BackgroundColor(Color::srgba(0.05, 0.08, 0.07, 0.60)),
                            BorderColor::all(Color::srgba(0.75, 0.72, 0.62, 0.4)),
                        ))
                        .with_children(|card| {
                            card.spawn((
                                SettingsSubPreviewText,
                                SettingsAccessNode,
                                acc_node(Role::GenericContainer, ""),
                                Text::new("Pip: \"chirp-warm\" — \"Looking for berries.\""),
                                TextFont::from_font_size(11.5),
                                TextColor(ink::PORCELAIN),
                            ));
                        });

                        insp.spawn((
                            SettingsInspectorHardware,
                            SettingsAccessNode,
                            acc_node(Role::GenericContainer, "Hardware Info"),
                            Text::new(""),
                            TextFont::from_font_size(10.5),
                            TextColor(Color::srgb(0.66, 0.76, 0.76)),
                        ));
                    });
            });

            // Footer Bar + Dynamic Glyph Legend
            root.spawn((
                Name::new("Settings Footer"),
                SettingsFooterBar,
                SettingsAccessNode,
                acc_node(Role::GenericContainer, "Settings Actions"),
                Node {
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Row,
                    flex_wrap: FlexWrap::Wrap,
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(6.0),
                    row_gap: Val::Px(4.0),
                    flex_shrink: 0.0,
                    ..default()
                },
            ))
            .with_children(|footer| {
                footer.spawn((
                    SettingsLegendText,
                    SettingsAccessNode,
                    acc_node(Role::GenericContainer, ""),
                    Text::new("Q/E Tabs | Arrows/WASD Nav & Adjust | Enter Select | Esc Back"),
                    TextFont::from_font_size(12.0),
                    TextColor(Color::srgb(0.15, 0.22, 0.22)),
                ));
                footer
                    .spawn((
                        SettingsFooterActionRow,
                        SettingsAccessNode,
                        acc_node(Role::GenericContainer, "Footer Buttons"),
                        Node {
                            flex_direction: FlexDirection::Row,
                            flex_wrap: FlexWrap::Wrap,
                            column_gap: Val::Px(6.0),
                            row_gap: Val::Px(4.0),
                            ..default()
                        },
                    ))
                    .with_children(|btns| {
                        for (idx, (act, label)) in [
                            (FooterAction::Apply, "Apply"),
                            (FooterAction::ResetTab, "Reset Tab"),
                            (FooterAction::ResetAll, "Reset All"),
                            (FooterAction::Back, "Back"),
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            btns.spawn((
                                SettingsFooterBtn(act, idx),
                                SettingsAccessNode,
                                Interaction::None,
                                FocusPolicy::Block,
                                acc_node(Role::Button, label),
                                btn_style(32.0),
                                BackgroundColor(ink::WELL),
                                ink::bevel(true),
                            ))
                            .with_children(|b| {
                                b.spawn((
                                    SettingsFooterBtnLabel(act),
                                    SettingsAccessNode,
                                    acc_node(Role::GenericContainer, ""),
                                    Text::new(label),
                                    TextFont::from_font_size(12.5),
                                    TextColor(ink::PORCELAIN),
                                    Pickable::IGNORE,
                                ));
                            });
                        }
                    });
            });

            // Confirmation & Rebind Modal Overlay
            root.spawn((
                Name::new("Settings Modal Overlay"),
                SettingsModalOverlay,
                SettingsModalNode,
                SettingsAccessNode,
                Interaction::None,
                FocusPolicy::Block,
                acc_node(Role::GenericContainer, "Confirmation Dialog Overlay"),
                Node {
                    display: Display::None,
                    position_type: PositionType::Absolute,
                    left: Val::Px(0.0),
                    right: Val::Px(0.0),
                    top: Val::Px(0.0),
                    bottom: Val::Px(0.0),
                    justify_content: JustifyContent::Center,
                    align_items: AlignItems::Center,
                    ..default()
                },
                BackgroundColor(Color::srgba(0.03, 0.06, 0.09, 0.78)),
                GlobalZIndex(125),
            ))
            .with_children(|overlay| {
                overlay
                    .spawn((
                        Name::new("Settings Modal Dialog"),
                        SettingsModalBox,
                        SettingsModalNode,
                        SettingsAccessNode,
                        acc_node(Role::Dialog, "Confirm"),
                        Node {
                            width: Val::Px(340.0),
                            max_width: Val::Percent(92.0),
                            padding: UiRect::all(Val::Px(14.0)),
                            border: UiRect::all(Val::Px(3.0)),
                            border_radius: BorderRadius::all(Val::Px(14.0)),
                            flex_direction: FlexDirection::Column,
                            row_gap: Val::Px(10.0),
                            ..default()
                        },
                        BackgroundColor(ink::GLASS),
                        ink::bevel(true),
                    ))
                    .with_children(|dialog| {
                        dialog.spawn((
                            SettingsModalTitle,
                            SettingsModalNode,
                            SettingsAccessNode,
                            acc_node(Role::GenericContainer, ""),
                            Text::new("Confirm"),
                            TextFont::from_font_size(15.0),
                            TextColor(ink::JADE),
                        ));
                        dialog.spawn((
                            SettingsModalBody,
                            SettingsModalNode,
                            SettingsAccessNode,
                            acc_node(Role::GenericContainer, ""),
                            Text::new(""),
                            TextFont::from_font_size(12.5),
                            TextColor(ink::PORCELAIN),
                        ));
                        dialog
                            .spawn((
                                SettingsModalNode,
                                SettingsAccessNode,
                                acc_node(Role::GenericContainer, "Modal Actions"),
                                Node {
                                    width: Val::Percent(100.0),
                                    flex_direction: FlexDirection::Row,
                                    flex_wrap: FlexWrap::Wrap,
                                    justify_content: JustifyContent::FlexEnd,
                                    column_gap: Val::Px(8.0),
                                    row_gap: Val::Px(6.0),
                                    ..default()
                                },
                            ))
                            .with_children(|row| {
                                for btn_idx in 0..3 {
                                    row.spawn((
                                        SettingsModalBtn(btn_idx),
                                        SettingsModalNode,
                                        SettingsAccessNode,
                                        Interaction::None,
                                        FocusPolicy::Block,
                                        acc_node(Role::Button, "Action"),
                                        btn_style(32.0),
                                        BackgroundColor(ink::WELL),
                                        ink::bevel(true),
                                    ))
                                    .with_children(|b| {
                                        b.spawn((
                                            SettingsModalBtnLabel(btn_idx),
                                            SettingsModalNode,
                                            SettingsAccessNode,
                                            acc_node(Role::GenericContainer, ""),
                                            Text::new("OK"),
                                            TextFont::from_font_size(12.5),
                                            TextColor(ink::PORCELAIN),
                                            Pickable::IGNORE,
                                        ));
                                    });
                                }
                            });
                    });
            });
        });
}

fn spawn_setting_row(list: &mut ChildSpawner, idx: usize) {
    list.spawn((
        Name::new(format!("Settings Row {idx}")),
        SettingsRow(idx),
        SettingsRowMember(idx),
        SettingsAccessNode,
        Interaction::None,
        FocusPolicy::Pass,
        acc_node(Role::GenericContainer, ""),
        Node {
            width: Val::Percent(100.0),
            min_height: Val::Px(36.0),
            padding: UiRect::axes(Val::Px(8.0), Val::Px(4.0)),
            border: UiRect::all(Val::Px(2.0)),
            border_radius: BorderRadius::all(Val::Px(8.0)),
            flex_direction: FlexDirection::Row,
            flex_wrap: FlexWrap::Wrap,
            justify_content: JustifyContent::SpaceBetween,
            align_items: AlignItems::Center,
            column_gap: Val::Px(6.0),
            row_gap: Val::Px(4.0),
            flex_shrink: 0.0,
            ..default()
        },
        BackgroundColor(ink::WELL),
        BorderColor::all(Color::srgba(0.25, 0.38, 0.40, 0.45)),
    ))
    .with_children(|row| {
        // Left: title + badge
        row.spawn((
            SettingsRowMember(idx),
            SettingsAccessNode,
            acc_node(Role::GenericContainer, ""),
            Node {
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: Val::Px(6.0),
                flex_shrink: 1.0,
                ..default()
            },
        ))
        .with_children(|left| {
            left.spawn((
                SettingsRowLabel(idx),
                SettingsRowMember(idx),
                SettingsAccessNode,
                acc_node(Role::GenericContainer, ""),
                Text::new(""),
                TextFont::from_font_size(12.5),
                TextColor(ink::PORCELAIN),
                Pickable::IGNORE,
            ));
            left.spawn((
                SettingsRowBadge(idx),
                SettingsRowMember(idx),
                SettingsAccessNode,
                acc_node(Role::GenericContainer, ""),
                Text::new(""),
                TextFont::from_font_size(10.0),
                TextColor(Color::srgb(0.95, 0.78, 0.42)),
                Pickable::IGNORE,
            ));
        });

        // Right controls: Stepper/Toggle/Action | Slider + Value (+ Optional Mute) | Keybind/Gamepad Bind Slots
        row.spawn((
            SettingsRowMember(idx),
            SettingsAccessNode,
            acc_node(Role::GenericContainer, ""),
            Node {
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: Val::Px(4.0),
                flex_shrink: 0.0,
                ..default()
            },
        ))
        .with_children(|right| {
            // 1. Stepper / Toggle / Action wrap
            right
                .spawn((
                    SettingsRowStepWrap(idx),
                    SettingsRowMember(idx),
                    SettingsAccessNode,
                    acc_node(Role::GenericContainer, ""),
                    Node {
                        flex_direction: FlexDirection::Row,
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(4.0),
                        ..default()
                    },
                ))
                .with_children(|wrap| {
                    wrap.spawn((
                        SettingsRowStepBtn {
                            index: idx,
                            dir: -1,
                        },
                        SettingsRowMember(idx),
                        SettingsAccessNode,
                        Interaction::None,
                        FocusPolicy::Block,
                        acc_node(Role::Button, "Previous option"),
                        btn_style(26.0),
                        BackgroundColor(ink::GLASS),
                        ink::bevel(true),
                    ))
                    .with_children(|b| {
                        b.spawn((
                            SettingsRowMember(idx),
                            SettingsAccessNode,
                            acc_node(Role::GenericContainer, ""),
                            Text::new("<"),
                            TextFont::from_font_size(12.0),
                            TextColor(ink::PORCELAIN),
                            Pickable::IGNORE,
                        ));
                    });

                    wrap.spawn((
                        SettingsRowStepBtn { index: idx, dir: 0 },
                        SettingsRowMember(idx),
                        SettingsAccessNode,
                        Interaction::None,
                        FocusPolicy::Block,
                        acc_node(Role::Button, "Value"),
                        btn_style(26.0),
                        BackgroundColor(ink::GLASS),
                        ink::bevel(true),
                    ))
                    .with_children(|b| {
                        b.spawn((
                            SettingsRowValueText(idx),
                            SettingsRowMember(idx),
                            SettingsAccessNode,
                            acc_node(Role::GenericContainer, ""),
                            Text::new(""),
                            TextFont::from_font_size(12.0),
                            TextColor(ink::PORCELAIN),
                            Pickable::IGNORE,
                        ));
                    });

                    wrap.spawn((
                        SettingsRowStepBtn { index: idx, dir: 1 },
                        SettingsRowMember(idx),
                        SettingsAccessNode,
                        Interaction::None,
                        FocusPolicy::Block,
                        acc_node(Role::Button, "Next option"),
                        btn_style(26.0),
                        BackgroundColor(ink::GLASS),
                        ink::bevel(true),
                    ))
                    .with_children(|b| {
                        b.spawn((
                            SettingsRowMember(idx),
                            SettingsAccessNode,
                            acc_node(Role::GenericContainer, ""),
                            Text::new(">"),
                            TextFont::from_font_size(12.0),
                            TextColor(ink::PORCELAIN),
                            Pickable::IGNORE,
                        ));
                    });
                });

            // 2. Slider + optional Audio Mute wrap
            right
                .spawn((
                    SettingsRowSliderWrap(idx),
                    SettingsRowMember(idx),
                    SettingsAccessNode,
                    acc_node(Role::GenericContainer, ""),
                    Node {
                        display: Display::None,
                        flex_direction: FlexDirection::Row,
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(6.0),
                        ..default()
                    },
                ))
                .with_children(|wrap| {
                    wrap.spawn((
                        SettingsRowValueText(idx),
                        SettingsRowMember(idx),
                        // Reserve room for the longest value (Unlimited) so a
                        // digit change cannot move or wrap a track mid-drag.
                        Node {
                            width: Val::Px(64.),
                            flex_shrink: 0.,
                            ..default()
                        },
                        TextLayout::new_with_no_wrap().with_justify(Justify::Right),
                        Text::new(""),
                        TextFont::from_font_size(12.0),
                        TextColor(ink::PORCELAIN),
                        Pickable::IGNORE,
                    ));
                    wrap.spawn((
                        SettingsSliderTrack(idx),
                        SettingsRowMember(idx),
                        SettingsAccessNode,
                        Interaction::None,
                        FocusPolicy::Block,
                        acc_node(Role::Slider, "Slider"),
                        Node {
                            width: Val::Px(116.0),
                            height: Val::Px(14.0),
                            border: UiRect::all(Val::Px(1.5)),
                            border_radius: BorderRadius::all(Val::Px(7.0)),
                            overflow: Overflow::clip(),
                            ..default()
                        },
                        BackgroundColor(Color::srgb(0.05, 0.09, 0.11)),
                        BorderColor::all(Color::srgb(0.35, 0.50, 0.50)),
                    ))
                    .with_children(|track| {
                        track.spawn((
                            SettingsSliderFill(idx),
                            SettingsRowMember(idx),
                            SettingsAccessNode,
                            acc_node(Role::GenericContainer, ""),
                            Node {
                                width: Val::Percent(50.0),
                                height: Val::Percent(100.0),
                                ..default()
                            },
                            BackgroundColor(ink::JADE),
                            Pickable::IGNORE,
                        ));
                    });

                    wrap.spawn((
                        SettingsRowMuteBtn(idx),
                        SettingsRowMember(idx),
                        SettingsAccessNode,
                        Interaction::None,
                        FocusPolicy::Block,
                        acc_node(Role::Switch, "Mute Bus"),
                        Node {
                            width: Val::Px(66.),
                            ..btn_style(24.0)
                        },
                        BackgroundColor(ink::GLASS),
                        ink::bevel(true),
                    ))
                    .with_children(|b| {
                        b.spawn((
                            SettingsRowMuteText(idx),
                            SettingsRowMember(idx),
                            SettingsAccessNode,
                            acc_node(Role::GenericContainer, ""),
                            Text::new("Mute"),
                            TextFont::from_font_size(10.5),
                            TextColor(ink::PORCELAIN),
                            Pickable::IGNORE,
                        ));
                    });
                });

            // 3. Keybind / Gamepad Bind wrap (Primary / Secondary / Clear)
            right
                .spawn((
                    SettingsRowBindWrap(idx),
                    SettingsRowMember(idx),
                    SettingsAccessNode,
                    acc_node(Role::GenericContainer, ""),
                    Node {
                        display: Display::None,
                        flex_direction: FlexDirection::Row,
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(4.0),
                        ..default()
                    },
                ))
                .with_children(|wrap| {
                    for slot in 0..3 {
                        let role_label = match slot {
                            0 => "Primary Binding",
                            1 => "Secondary Binding",
                            _ => "Clear Binding",
                        };
                        wrap.spawn((
                            SettingsRowBindBtn { index: idx, slot },
                            SettingsRowMember(idx),
                            SettingsAccessNode,
                            Interaction::None,
                            FocusPolicy::Block,
                            acc_node(Role::Button, role_label),
                            btn_style(24.0),
                            BackgroundColor(ink::GLASS),
                            ink::bevel(true),
                        ))
                        .with_children(|b| {
                            b.spawn((
                                SettingsRowBindText { index: idx, slot },
                                SettingsRowMember(idx),
                                SettingsAccessNode,
                                acc_node(Role::GenericContainer, ""),
                                Text::new(if slot == 2 { "Clr" } else { "-" }),
                                TextFont::from_font_size(11.0),
                                TextColor(ink::PORCELAIN),
                                Pickable::IGNORE,
                            ));
                        });
                    }
                });
        });
    });
}

// ---------- Value Reading, Formatting & Mutation ----------

fn monitor_choices(monitors: &[DetectedMonitorInfo]) -> Vec<Option<String>> {
    let mut list = vec![None];
    for mon in monitors {
        if !list
            .iter()
            .any(|existing| existing.as_deref() == Some(mon.name.as_str()))
        {
            list.push(Some(mon.name.clone()));
        }
    }
    list
}

fn resolution_choices(
    selected_monitor: Option<&DetectedMonitorInfo>,
    current: (u32, u32),
    mode: DisplayMode,
) -> Vec<(u32, u32)> {
    if let Some(mon) = selected_monitor.filter(|_| mode == DisplayMode::ExclusiveFullscreen) {
        let mut supported: Vec<_> = mon.exclusive_modes().map(|(w, h, _)| (w, h)).collect();
        if !supported.is_empty() {
            supported.sort_unstable();
            supported.dedup();
            return supported;
        }
    }
    let mut res = vec![
        (1280, 720),
        (1600, 900),
        (1920, 1080),
        (2560, 1080),
        (2560, 1440),
        (3440, 1440),
        (3840, 2160),
    ];
    if let Some(mon) = selected_monitor {
        for &(w, h, _) in &mon.video_modes {
            if w >= 640 && h >= 360 {
                res.push((w, h));
            }
        }
        res.push((mon.physical_size.x.max(640), mon.physical_size.y.max(360)));
        res.retain(|&(w, h)| {
            w <= mon.physical_size.x.max(1280) && h <= mon.physical_size.y.max(720)
        });
    }
    res.push(current);
    res.sort_unstable();
    res.dedup();
    res
}

fn refresh_choices(
    selected_monitor: Option<&DetectedMonitorInfo>,
    resolution: (u32, u32),
    current: Option<u32>,
    mode: DisplayMode,
) -> Vec<Option<u32>> {
    let mut rates = vec![None];
    if let Some(mon) = selected_monitor.filter(|_| mode == DisplayMode::ExclusiveFullscreen) {
        if mon.exclusive_modes().next().is_some() {
            rates.extend(
                mon.exclusive_modes()
                    .filter_map(|(w, h, hz)| ((w, h) == resolution).then_some(Some(hz))),
            );
            rates.sort_unstable();
            rates.dedup();
            return rates;
        }
    }
    if let Some(mon) = selected_monitor {
        let mut detected: Vec<u32> = mon
            .video_modes
            .iter()
            .filter_map(|&(w, h, hz)| ((w, h) == resolution && hz >= 30).then_some(hz))
            .collect();
        if detected.is_empty() {
            detected = mon
                .video_modes
                .iter()
                .map(|m| m.2)
                .filter(|&hz| hz >= 30)
                .collect();
            if let Some(native) = mon.native_refresh_hz {
                detected.push(native);
            }
        } else if let Some(native) = mon.native_refresh_hz {
            if mon.physical_size == UVec2::new(resolution.0, resolution.1) {
                detected.push(native);
            }
        }
        detected.sort_unstable();
        detected.dedup();
        for hz in detected {
            rates.push(Some(hz));
        }
    } else {
        for hz in [60, 120, 144, 165, 240] {
            rates.push(Some(hz));
        }
    }
    if let Some(cur) = current {
        if !rates.contains(&Some(cur)) {
            rates.push(Some(cur));
        }
    }
    rates
}

fn cycle_slice<T: PartialEq + Copy>(slice: &[T], current: T, dir: i8) -> T {
    if slice.is_empty() {
        return current;
    }
    let pos = slice.iter().position(|v| *v == current).unwrap_or(0);
    let next = if dir >= 0 {
        (pos + 1) % slice.len()
    } else {
        (pos + slice.len() - 1) % slice.len()
    };
    slice[next]
}

fn step_u8(val: u8, min: u8, max: u8, step: u8, dir: i8) -> u8 {
    if dir >= 0 {
        val.saturating_add(step).min(max)
    } else {
        val.saturating_sub(step).max(min)
    }
}

fn step_u16(val: u16, min: u16, max: u16, step: u16, dir: i8) -> u16 {
    if dir >= 0 {
        val.saturating_add(step).min(max)
    } else {
        val.saturating_sub(step).max(min)
    }
}

fn slider_fraction(settings: &PlayerSettings, id: SettingId) -> Option<f32> {
    let f = match id {
        SettingId::IslandHatchLimit => {
            f32::from(settings.gameplay.island_hatch_limit) / f32::from(MAX_ISLAND_HATCH_LIMIT)
        }
        SettingId::GameplayFpsLimit => match settings.display.gameplay_fps_limit {
            FpsLimit::Fixed(fps) => ((f32::from(fps) - 30.0) / 275.0).clamp(0.0, 1.0),
            FpsLimit::Unlimited => 1.0,
        },
        SettingId::Brightness => f32::from(settings.display.brightness_percent) / 100.0,
        SettingId::SafeArea => {
            (f32::from(settings.display.safe_area_percent.clamp(85, 100)) - 85.0) / 15.0
        }
        SettingId::Sharpening => f32::from(settings.graphics.sharpening_percent) / 100.0,
        SettingId::MasterVolume => f32::from(settings.audio.master_volume) / 100.0,
        SettingId::MusicVolume => f32::from(settings.audio.music_volume) / 100.0,
        SettingId::SfxVolume => f32::from(settings.audio.sfx_volume) / 100.0,
        SettingId::VoiceVolume => f32::from(settings.audio.voice_volume) / 100.0,
        SettingId::AmbientVolume => f32::from(settings.audio.ambient_volume) / 100.0,
        SettingId::UiVolume => f32::from(settings.audio.ui_volume) / 100.0,
        SettingId::KbmPanSens => {
            (f32::from(settings.kbm.pan_sensitivity.clamp(20, 300)) - 20.0) / 280.0
        }
        SettingId::KbmDragSensX => {
            (f32::from(settings.kbm.drag_sensitivity_x.clamp(20, 300)) - 20.0) / 280.0
        }
        SettingId::KbmDragSensY => {
            (f32::from(settings.kbm.drag_sensitivity_y.clamp(20, 300)) - 20.0) / 280.0
        }
        SettingId::KbmZoomSens => {
            (f32::from(settings.kbm.zoom_sensitivity.clamp(20, 300)) - 20.0) / 280.0
        }
        SettingId::PadSensX => {
            (f32::from(settings.controller.stick_sensitivity_x.clamp(10, 200)) - 10.0) / 190.0
        }
        SettingId::PadSensY => {
            (f32::from(settings.controller.stick_sensitivity_y.clamp(10, 200)) - 10.0) / 190.0
        }
        SettingId::PadLeftDeadInner => {
            f32::from(settings.controller.left_deadzone_inner.min(40)) / 40.0
        }
        SettingId::PadLeftDeadOuter => {
            (f32::from(settings.controller.left_deadzone_outer.clamp(70, 100)) - 70.0) / 30.0
        }
        SettingId::PadRightDeadInner => {
            f32::from(settings.controller.right_deadzone_inner.min(40)) / 40.0
        }
        SettingId::PadRightDeadOuter => {
            (f32::from(settings.controller.right_deadzone_outer.clamp(70, 100)) - 70.0) / 30.0
        }
        SettingId::PadTriggerDeadzone => {
            f32::from(settings.controller.trigger_deadzone.min(50)) / 50.0
        }
        SettingId::PadVibrationIntensity => {
            f32::from(settings.controller.vibration_intensity.min(100)) / 100.0
        }
        SettingId::UiScale => {
            (f32::from(settings.interface.ui_scale_percent.clamp(75, 150)) - 75.0) / 75.0
        }
        SettingId::HudOpacity => {
            (f32::from(settings.interface.hud_opacity_percent.clamp(25, 100)) - 25.0) / 75.0
        }
        SettingId::SubtitleBgOpacity => {
            f32::from(settings.interface.subtitle_bg_opacity_percent.min(100)) / 100.0
        }
        SettingId::ColorblindIntensity => {
            f32::from(settings.accessibility.colorblind_intensity_percent.min(100)) / 100.0
        }
        _ => return None,
    };
    Some(f.clamp(0.0, 1.0))
}

fn apply_slider_fraction(settings: &mut PlayerSettings, id: SettingId, t: f32) {
    let t = t.clamp(0.0, 1.0);
    let u8_range = |min: u8, max: u8, step: u8| -> u8 {
        let raw = min as f32 + t * (max - min) as f32;
        (((raw / step as f32).round() as u8).saturating_mul(step)).clamp(min, max)
    };
    let u16_range = |min: u16, max: u16, step: u16| -> u16 {
        let raw = min as f32 + t * (max - min) as f32;
        (((raw / step as f32).round() as u16).saturating_mul(step)).clamp(min, max)
    };
    match id {
        SettingId::IslandHatchLimit => {
            settings.gameplay.island_hatch_limit = u8_range(0, MAX_ISLAND_HATCH_LIMIT, 1);
        }
        SettingId::GameplayFpsLimit => {
            let v = 30.0 + t * 275.0;
            settings.display.gameplay_fps_limit = if v >= 303.0 {
                FpsLimit::Unlimited
            } else {
                let stepped = ((v / 5.0).round() as u16).saturating_mul(5).clamp(30, 300);
                FpsLimit::Fixed(stepped)
            };
        }
        SettingId::Brightness => settings.display.brightness_percent = u8_range(0, 100, 1),
        SettingId::SafeArea => settings.display.safe_area_percent = u8_range(85, 100, 1),
        SettingId::Sharpening => settings.graphics.sharpening_percent = u8_range(0, 100, 5),
        SettingId::MasterVolume => settings.audio.master_volume = u8_range(0, 100, 1),
        SettingId::MusicVolume => settings.audio.music_volume = u8_range(0, 100, 1),
        SettingId::SfxVolume => settings.audio.sfx_volume = u8_range(0, 100, 1),
        SettingId::VoiceVolume => settings.audio.voice_volume = u8_range(0, 100, 1),
        SettingId::AmbientVolume => settings.audio.ambient_volume = u8_range(0, 100, 1),
        SettingId::UiVolume => settings.audio.ui_volume = u8_range(0, 100, 1),
        SettingId::KbmPanSens => settings.kbm.pan_sensitivity = u16_range(20, 300, 5),
        SettingId::KbmDragSensX => {
            settings.kbm.drag_sensitivity_x = u16_range(20, 300, 5);
            if settings.kbm.link_drag_xy {
                settings.kbm.drag_sensitivity_y = settings.kbm.drag_sensitivity_x;
            }
        }
        SettingId::KbmDragSensY => {
            settings.kbm.drag_sensitivity_y = u16_range(20, 300, 5);
            if settings.kbm.link_drag_xy {
                settings.kbm.drag_sensitivity_x = settings.kbm.drag_sensitivity_y;
            }
        }
        SettingId::KbmZoomSens => settings.kbm.zoom_sensitivity = u16_range(20, 300, 5),
        SettingId::PadSensX => settings.controller.stick_sensitivity_x = u8_range(10, 200, 5),
        SettingId::PadSensY => settings.controller.stick_sensitivity_y = u8_range(10, 200, 5),
        SettingId::PadLeftDeadInner => settings.controller.left_deadzone_inner = u8_range(0, 40, 1),
        SettingId::PadLeftDeadOuter => {
            settings.controller.left_deadzone_outer = u8_range(70, 100, 1)
        }
        SettingId::PadRightDeadInner => {
            settings.controller.right_deadzone_inner = u8_range(0, 40, 1)
        }
        SettingId::PadRightDeadOuter => {
            settings.controller.right_deadzone_outer = u8_range(70, 100, 1)
        }
        SettingId::PadTriggerDeadzone => settings.controller.trigger_deadzone = u8_range(0, 50, 1),
        SettingId::PadVibrationIntensity => {
            settings.controller.vibration_intensity = u8_range(0, 100, 5)
        }
        SettingId::UiScale => settings.interface.ui_scale_percent = u8_range(75, 150, 5),
        SettingId::HudOpacity => settings.interface.hud_opacity_percent = u8_range(25, 100, 5),
        SettingId::SubtitleBgOpacity => {
            settings.interface.subtitle_bg_opacity_percent = u8_range(0, 100, 5)
        }
        SettingId::ColorblindIntensity => {
            settings.accessibility.colorblind_intensity_percent = u8_range(0, 100, 5)
        }
        _ => {}
    }
    settings.sanitize();
}

fn slider_numeric_spec(settings: &PlayerSettings, id: SettingId) -> Option<(f64, f64, f64, f64)> {
    let spec = match id {
        SettingId::IslandHatchLimit => (
            f64::from(settings.gameplay.island_hatch_limit),
            0.0,
            f64::from(MAX_ISLAND_HATCH_LIMIT),
            1.0,
        ),
        SettingId::GameplayFpsLimit => {
            let val = match settings.display.gameplay_fps_limit {
                FpsLimit::Fixed(fps) => f64::from(fps.clamp(30, 300)),
                FpsLimit::Unlimited => 305.0,
            };
            (val, 30.0, 305.0, 5.0)
        }
        SettingId::Brightness => (
            f64::from(settings.display.brightness_percent.min(100)),
            0.0,
            100.0,
            1.0,
        ),
        SettingId::SafeArea => (
            f64::from(settings.display.safe_area_percent.clamp(85, 100)),
            85.0,
            100.0,
            1.0,
        ),
        SettingId::Sharpening => (
            f64::from(settings.graphics.sharpening_percent.min(100)),
            0.0,
            100.0,
            5.0,
        ),
        SettingId::MasterVolume => (
            f64::from(settings.audio.master_volume.min(100)),
            0.0,
            100.0,
            1.0,
        ),
        SettingId::MusicVolume => (
            f64::from(settings.audio.music_volume.min(100)),
            0.0,
            100.0,
            1.0,
        ),
        SettingId::SfxVolume => (
            f64::from(settings.audio.sfx_volume.min(100)),
            0.0,
            100.0,
            1.0,
        ),
        SettingId::VoiceVolume => (
            f64::from(settings.audio.voice_volume.min(100)),
            0.0,
            100.0,
            1.0,
        ),
        SettingId::AmbientVolume => (
            f64::from(settings.audio.ambient_volume.min(100)),
            0.0,
            100.0,
            1.0,
        ),
        SettingId::UiVolume => (
            f64::from(settings.audio.ui_volume.min(100)),
            0.0,
            100.0,
            1.0,
        ),
        SettingId::KbmPanSens => (
            f64::from(settings.kbm.pan_sensitivity.clamp(20, 300)),
            20.0,
            300.0,
            5.0,
        ),
        SettingId::KbmDragSensX => (
            f64::from(settings.kbm.drag_sensitivity_x.clamp(20, 300)),
            20.0,
            300.0,
            5.0,
        ),
        SettingId::KbmDragSensY => (
            f64::from(settings.kbm.drag_sensitivity_y.clamp(20, 300)),
            20.0,
            300.0,
            5.0,
        ),
        SettingId::KbmZoomSens => (
            f64::from(settings.kbm.zoom_sensitivity.clamp(20, 300)),
            20.0,
            300.0,
            5.0,
        ),
        SettingId::PadSensX => (
            f64::from(settings.controller.stick_sensitivity_x.clamp(10, 200)),
            10.0,
            200.0,
            5.0,
        ),
        SettingId::PadSensY => (
            f64::from(settings.controller.stick_sensitivity_y.clamp(10, 200)),
            10.0,
            200.0,
            5.0,
        ),
        SettingId::PadLeftDeadInner => (
            f64::from(settings.controller.left_deadzone_inner.min(40)),
            0.0,
            40.0,
            1.0,
        ),
        SettingId::PadLeftDeadOuter => (
            f64::from(settings.controller.left_deadzone_outer.clamp(70, 100)),
            70.0,
            100.0,
            1.0,
        ),
        SettingId::PadRightDeadInner => (
            f64::from(settings.controller.right_deadzone_inner.min(40)),
            0.0,
            40.0,
            1.0,
        ),
        SettingId::PadRightDeadOuter => (
            f64::from(settings.controller.right_deadzone_outer.clamp(70, 100)),
            70.0,
            100.0,
            1.0,
        ),
        SettingId::PadTriggerDeadzone => (
            f64::from(settings.controller.trigger_deadzone.min(50)),
            0.0,
            50.0,
            1.0,
        ),
        SettingId::PadVibrationIntensity => (
            f64::from(settings.controller.vibration_intensity.min(100)),
            0.0,
            100.0,
            5.0,
        ),
        SettingId::UiScale => (
            f64::from(settings.interface.ui_scale_percent.clamp(75, 150)),
            75.0,
            150.0,
            5.0,
        ),
        SettingId::HudOpacity => (
            f64::from(settings.interface.hud_opacity_percent.clamp(25, 100)),
            25.0,
            100.0,
            5.0,
        ),
        SettingId::SubtitleBgOpacity => (
            f64::from(settings.interface.subtitle_bg_opacity_percent.min(100)),
            0.0,
            100.0,
            5.0,
        ),
        SettingId::ColorblindIntensity => (
            f64::from(settings.accessibility.colorblind_intensity_percent.min(100)),
            0.0,
            100.0,
            5.0,
        ),
        _ => return None,
    };
    Some(spec)
}

fn apply_slider_numeric_value(settings: &mut PlayerSettings, id: SettingId, value: f64) {
    if !value.is_finite() {
        return;
    }
    let Some((_, min, max, step)) = slider_numeric_spec(settings, id) else {
        return;
    };
    let stepped = (((value.clamp(min, max) - min) / step).round() * step + min).clamp(min, max);
    let t = ((stepped - min) / (max - min).max(1.0)) as f32;
    apply_slider_fraction(settings, id, t);
}

fn value_label(settings_state: &PlayerSettingsState, id: SettingId) -> String {
    let s = &settings_state.draft;
    let bool_str = |v: bool| {
        if v {
            "On".to_string()
        } else {
            "Off".to_string()
        }
    };
    match id {
        SettingId::DisplayMode => s.display.display_mode.label().to_string(),
        SettingId::Monitor => s
            .display
            .monitor_name
            .clone()
            .unwrap_or_else(|| "Primary Display".to_string()),
        SettingId::Resolution => {
            if s.display.display_mode == DisplayMode::BorderlessWindowed {
                format!(
                    "{}x{} (Desktop in Borderless)",
                    s.display.resolution.0, s.display.resolution.1
                )
            } else {
                format!("{}x{}", s.display.resolution.0, s.display.resolution.1)
            }
        }
        SettingId::AspectRatio => s.display.aspect_ratio.label().to_string(),
        SettingId::RefreshRate => s
            .display
            .refresh_rate_hz
            .map_or_else(|| "Native".to_string(), |hz| format!("{hz} Hz")),
        SettingId::Vsync => s.display.vsync.label().to_string(),
        SettingId::GameplayFpsLimit => s.display.gameplay_fps_limit.label(),
        SettingId::MenuFpsLimit => s.display.menu_fps_limit.label().to_string(),
        SettingId::BackgroundFpsLimit => s.display.background_fps_limit.label().to_string(),
        SettingId::Brightness => format!("{}%", s.display.brightness_percent),
        SettingId::SafeArea => format!("{}%", s.display.safe_area_percent),

        SettingId::GraphicsPreset => s.graphics.preset.label().to_string(),
        SettingId::WorldScaleProfile => s.graphics.world_scale_profile.label().to_string(),
        SettingId::AntiAliasing => s.graphics.anti_aliasing.label().to_string(),
        SettingId::Sharpening => format!("{}%", s.graphics.sharpening_percent),
        SettingId::AnisotropicFiltering => s.graphics.anisotropic_filtering.label().to_string(),
        SettingId::ShadowQuality => s.graphics.shadow_quality.label().to_string(),
        SettingId::SoftContactShadows => bool_str(s.graphics.soft_contact_shadows),
        SettingId::AmbientOcclusion => s.graphics.ambient_occlusion.label().to_string(),
        SettingId::AtmosphericFog => s.graphics.atmospheric_fog.label().to_string(),
        SettingId::ViewDistance => s.graphics.view_distance.label().to_string(),
        SettingId::FoliageDensity => s.graphics.foliage_density.label().to_string(),
        SettingId::EffectsQuality => s.graphics.effects_quality.label().to_string(),
        SettingId::WaterQuality => s.graphics.water_shader_quality.label().to_string(),
        SettingId::Tonemapping => s.graphics.tonemapping.label().to_string(),
        SettingId::Vignette => bool_str(s.graphics.vignette),

        SettingId::MasterVolume => format!("{}%", s.audio.master_volume),
        SettingId::MusicVolume => format!("{}%", s.audio.music_volume),
        SettingId::SfxVolume => format!("{}%", s.audio.sfx_volume),
        SettingId::VoiceVolume => format!("{}%", s.audio.voice_volume),
        SettingId::AmbientVolume => format!("{}%", s.audio.ambient_volume),
        SettingId::UiVolume => format!("{}%", s.audio.ui_volume),
        SettingId::DynamicRange => s.audio.dynamic_range.label().to_string(),
        SettingId::SpatialAudio => bool_str(s.audio.spatial_audio),
        SettingId::MonoAudio | SettingId::AccessMonoAudio => bool_str(s.audio.mono_audio),
        SettingId::MuteWhenUnfocused => bool_str(s.audio.mute_when_unfocused),
        SettingId::TestAudio => "Play Chime".to_string(),

        SettingId::KbmPanSens => format!("{}%", s.kbm.pan_sensitivity),
        SettingId::KbmDragSensX => format!("{}%", s.kbm.drag_sensitivity_x),
        SettingId::KbmDragSensY => format!("{}%", s.kbm.drag_sensitivity_y),
        SettingId::KbmLinkDragXy => bool_str(s.kbm.link_drag_xy),
        SettingId::KbmZoomSens => format!("{}%", s.kbm.zoom_sensitivity),
        SettingId::KbmEdgeScrolling => bool_str(s.kbm.edge_scrolling),
        SettingId::KbmInvertDragX => bool_str(s.kbm.invert_drag_x),
        SettingId::KbmInvertDragY => bool_str(s.kbm.invert_drag_y),
        SettingId::KbmInvertZoom => bool_str(s.kbm.invert_zoom),
        SettingId::Keybind(_) => String::new(),

        SettingId::PadButtonPrompts => s.controller.button_prompts.label().to_string(),
        SettingId::PadScheme => s.controller.control_scheme.label().to_string(),
        SettingId::PadSensX => format!("{}%", s.controller.stick_sensitivity_x),
        SettingId::PadSensY => format!("{}%", s.controller.stick_sensitivity_y),
        SettingId::PadInvertX => bool_str(s.controller.invert_stick_x),
        SettingId::PadInvertY => bool_str(s.controller.invert_stick_y),
        SettingId::PadInvertZoom => bool_str(s.controller.invert_zoom),
        SettingId::PadResponseCurve => s.controller.response_curve.label().to_string(),
        SettingId::PadLeftDeadInner => format!("{}%", s.controller.left_deadzone_inner),
        SettingId::PadLeftDeadOuter => format!("{}%", s.controller.left_deadzone_outer),
        SettingId::PadRightDeadInner => format!("{}%", s.controller.right_deadzone_inner),
        SettingId::PadRightDeadOuter => format!("{}%", s.controller.right_deadzone_outer),
        SettingId::PadTriggerDeadzone => format!("{}%", s.controller.trigger_deadzone),
        SettingId::PadVibrationEnabled => bool_str(s.controller.vibration_enabled),
        SettingId::PadVibrationIntensity => format!("{}%", s.controller.vibration_intensity),
        SettingId::PadTestVibration => "Pulse".to_string(),
        SettingId::PadBind(_) => String::new(),

        SettingId::PauseOnFocusLoss => bool_str(s.gameplay.pause_on_focus_loss),
        SettingId::DefaultSpeed => s.gameplay.default_speed.label().to_string(),
        SettingId::IslandHatchLimit => match s.gameplay.island_hatch_limit {
            0 => "Paused".to_string(),
            n => n.to_string(),
        },
        SettingId::AutoSave => s.gameplay.auto_save.label().to_string(),
        SettingId::DefaultCameraMode => s.gameplay.default_camera_mode.label().to_string(),
        SettingId::DefaultCameraDistance => s.gameplay.default_camera_distance.label().to_string(),
        SettingId::AutoFollowSelection => bool_str(s.gameplay.auto_follow_selection),
        SettingId::SmoothPortraitCamera => bool_str(s.gameplay.smooth_portrait_camera),
        SettingId::ContextualHints => bool_str(s.gameplay.contextual_hints),
        SettingId::Footprints => bool_str(s.gameplay.field_signs_footprints),
        SettingId::CareSleepCues => bool_str(s.gameplay.care_and_sleep_cues),

        SettingId::UiScale => format!("{}%", s.interface.ui_scale_percent),
        SettingId::HudOpacity => format!("{}%", s.interface.hud_opacity_percent),
        SettingId::HudPreset => s.interface.hud_preset.label().to_string(),
        SettingId::ShowStatusBar => bool_str(s.interface.show_status_bar),
        SettingId::ShowCreaturePanel => bool_str(s.interface.show_creature_panel),
        SettingId::ShowCareDock => bool_str(s.interface.show_care_dock),
        SettingId::ShowCornerButtons => bool_str(s.interface.show_corner_buttons),
        SettingId::ShowFocusLantern => bool_str(s.interface.show_focus_lantern),
        SettingId::SubtitlesMode => s.interface.subtitles_mode.label().to_string(),
        SettingId::SpeechFrequency => s.interface.speech_frequency.label().to_string(),
        SettingId::SubtitleSize => s.interface.subtitle_text_size.label().to_string(),
        SettingId::SubtitleBgOpacity => format!("{}%", s.interface.subtitle_bg_opacity_percent),
        SettingId::SubtitleSpeakerNames => bool_str(s.interface.subtitle_speaker_names),
        SettingId::SubtitleColor => s.interface.subtitle_text_color.label().to_string(),
        SettingId::PerfOverlay => s.interface.performance_overlay.label().to_string(),
        SettingId::OverlayPosition => s.interface.overlay_position.label().to_string(),

        SettingId::ColorblindMode => s.accessibility.colorblind_mode.label().to_string(),
        SettingId::ColorblindScope => s.accessibility.colorblind_scope.label().to_string(),
        SettingId::ColorblindIntensity => {
            format!("{}%", s.accessibility.colorblind_intensity_percent)
        }
        SettingId::HighContrastMode => bool_str(s.accessibility.high_contrast_mode),
        SettingId::UiTextSize => s.accessibility.ui_text_size.label().to_string(),
        SettingId::ReducedMotion => bool_str(s.accessibility.reduced_motion),
        SettingId::UrgentNeedCaptions => bool_str(s.accessibility.urgent_need_captions),
        SettingId::HoldToGrabTiming => s.accessibility.hold_to_grab_timing.label().to_string(),
    }
}

fn audio_bus_muted(s: &PlayerSettings, id: SettingId) -> Option<bool> {
    Some(match id {
        SettingId::MasterVolume => s.audio.master_muted,
        SettingId::MusicVolume => s.audio.music_muted,
        SettingId::SfxVolume => s.audio.sfx_muted,
        SettingId::VoiceVolume => s.audio.voice_muted,
        SettingId::AmbientVolume => s.audio.ambient_muted,
        SettingId::UiVolume => s.audio.ui_muted,
        _ => return None,
    })
}

fn toggle_audio_bus_mute(s: &mut PlayerSettings, id: SettingId) {
    match id {
        SettingId::MasterVolume => s.audio.master_muted = !s.audio.master_muted,
        SettingId::MusicVolume => s.audio.music_muted = !s.audio.music_muted,
        SettingId::SfxVolume => s.audio.sfx_muted = !s.audio.sfx_muted,
        SettingId::VoiceVolume => s.audio.voice_muted = !s.audio.voice_muted,
        SettingId::AmbientVolume => s.audio.ambient_muted = !s.audio.ambient_muted,
        SettingId::UiVolume => s.audio.ui_muted = !s.audio.ui_muted,
        _ => {}
    }
}

pub(crate) fn adjust_setting(
    state: &mut PlayerSettingsState,
    ui: &mut SettingsUiState,
    id: SettingId,
    dir: i8,
    audio: &mut Option<AudioEventQueue>,
) {
    let monitors = state.monitors.clone();
    let sel_mon = state.draft_selected_monitor().cloned();
    let d = &mut state.draft;
    match id {
        SettingId::DisplayMode => {
            d.display.display_mode = cycle_slice(&DisplayMode::ALL, d.display.display_mode, dir);
            if let Some(mon) = &sel_mon {
                mon.constrain_exclusive_mode(&mut d.display);
            }
        }
        SettingId::Monitor => {
            let choices = monitor_choices(&monitors);
            let pos = choices
                .iter()
                .position(|c| *c == d.display.monitor_name)
                .unwrap_or(0);
            let next = if dir >= 0 {
                (pos + 1) % choices.len()
            } else {
                (pos + choices.len() - 1) % choices.len()
            };
            d.display.monitor_name = choices[next].clone();
            let next_mon = match d.display.monitor_name.as_deref() {
                Some(name) => monitors.iter().find(|m| m.name == name),
                None => monitors
                    .iter()
                    .find(|m| m.is_primary)
                    .or_else(|| monitors.first()),
            };
            if let Some(mon) = next_mon {
                let native = (mon.physical_size.x.max(640), mon.physical_size.y.max(360));
                mon.constrain_exclusive_mode(&mut d.display);
                let valid_res = resolution_choices(Some(mon), native, d.display.display_mode);
                if !valid_res.contains(&d.display.resolution) {
                    d.display.resolution = native;
                }
                let valid_rates = refresh_choices(
                    Some(mon),
                    d.display.resolution,
                    None,
                    d.display.display_mode,
                );
                if d.display
                    .refresh_rate_hz
                    .is_some_and(|hz| !valid_rates.contains(&Some(hz)))
                {
                    d.display.refresh_rate_hz = None;
                }
            }
        }
        SettingId::Resolution => {
            let choices = resolution_choices(
                sel_mon.as_ref(),
                d.display.resolution,
                d.display.display_mode,
            );
            d.display.resolution = cycle_slice(&choices, d.display.resolution, dir);
            if let Some(mon) = sel_mon.as_ref() {
                let valid_rates = refresh_choices(
                    Some(mon),
                    d.display.resolution,
                    None,
                    d.display.display_mode,
                );
                if d.display
                    .refresh_rate_hz
                    .is_some_and(|hz| !valid_rates.contains(&Some(hz)))
                {
                    d.display.refresh_rate_hz = None;
                }
            }
        }
        SettingId::AspectRatio => {
            d.display.aspect_ratio = cycle_slice(&AspectRatioMode::ALL, d.display.aspect_ratio, dir)
        }
        SettingId::RefreshRate => {
            let choices = refresh_choices(
                sel_mon.as_ref(),
                d.display.resolution,
                d.display.refresh_rate_hz,
                d.display.display_mode,
            );
            d.display.refresh_rate_hz = cycle_slice(&choices, d.display.refresh_rate_hz, dir);
        }
        SettingId::Vsync => d.display.vsync = cycle_slice(&VSyncMode::ALL, d.display.vsync, dir),
        SettingId::GameplayFpsLimit => {
            let presets: [FpsLimit; 9] = [
                FpsLimit::Fixed(30),
                FpsLimit::Fixed(60),
                FpsLimit::Fixed(90),
                FpsLimit::Fixed(120),
                FpsLimit::Fixed(144),
                FpsLimit::Fixed(165),
                FpsLimit::Fixed(240),
                FpsLimit::Fixed(300),
                FpsLimit::Unlimited,
            ];
            let current = d.display.gameplay_fps_limit;
            if let Some(found) = presets.iter().position(|p| *p == current) {
                d.display.gameplay_fps_limit = presets[if dir >= 0 {
                    (found + 1) % presets.len()
                } else {
                    (found + presets.len() - 1) % presets.len()
                }];
            } else if let FpsLimit::Fixed(v) = current {
                d.display.gameplay_fps_limit = if dir >= 0 {
                    presets
                        .iter()
                        .copied()
                        .find(|p| matches!(p, FpsLimit::Fixed(fps) if *fps > v))
                        .unwrap_or(FpsLimit::Unlimited)
                } else {
                    presets
                        .iter()
                        .rev()
                        .copied()
                        .find(|p| matches!(p, FpsLimit::Fixed(fps) if *fps < v))
                        .unwrap_or(FpsLimit::Unlimited)
                };
            } else {
                d.display.gameplay_fps_limit = FpsLimit::Fixed(if dir >= 0 { 120 } else { 60 });
            }
        }
        SettingId::MenuFpsLimit => {
            d.display.menu_fps_limit =
                cycle_slice(&MenuFpsLimit::ALL, d.display.menu_fps_limit, dir)
        }
        SettingId::BackgroundFpsLimit => {
            d.display.background_fps_limit = cycle_slice(
                &BackgroundFpsLimit::ALL,
                d.display.background_fps_limit,
                dir,
            )
        }
        SettingId::Brightness => {
            d.display.brightness_percent = step_u8(d.display.brightness_percent, 0, 100, 5, dir)
        }
        SettingId::SafeArea => {
            d.display.safe_area_percent = step_u8(d.display.safe_area_percent, 85, 100, 1, dir)
        }

        SettingId::GraphicsPreset => {
            let next = cycle_slice(
                &GraphicsPreset::SELECTABLE,
                match d.graphics.preset {
                    GraphicsPreset::Custom => GraphicsPreset::High,
                    other => other,
                },
                dir,
            );
            d.graphics.apply_preset(next);
        }
        SettingId::WorldScaleProfile => {
            d.graphics.world_scale_profile = cycle_slice(
                ProductionFrontendProfileId::all(),
                d.graphics.world_scale_profile,
                dir,
            )
        }
        SettingId::AntiAliasing => {
            d.graphics.anti_aliasing =
                cycle_slice(&AntiAliasingMode::ALL, d.graphics.anti_aliasing, dir);
            d.graphics.sync_preset_from_subsettings();
        }
        SettingId::Sharpening => {
            d.graphics.sharpening_percent = step_u8(d.graphics.sharpening_percent, 0, 100, 5, dir);
            d.graphics.sync_preset_from_subsettings();
        }
        SettingId::AnisotropicFiltering => {
            d.graphics.anisotropic_filtering = cycle_slice(
                &AnisotropicLevel::ALL,
                d.graphics.anisotropic_filtering,
                dir,
            );
            d.graphics.sync_preset_from_subsettings();
        }
        SettingId::ShadowQuality => {
            d.graphics.shadow_quality =
                cycle_slice(&ShadowQuality::ALL, d.graphics.shadow_quality, dir);
            d.graphics.sync_preset_from_subsettings();
        }
        SettingId::SoftContactShadows => {
            d.graphics.soft_contact_shadows = !d.graphics.soft_contact_shadows;
            d.graphics.sync_preset_from_subsettings();
        }
        SettingId::AmbientOcclusion => {
            d.graphics.ambient_occlusion =
                cycle_slice(&QualityLevelWithOff::ALL, d.graphics.ambient_occlusion, dir);
            d.graphics.sync_preset_from_subsettings();
        }
        SettingId::AtmosphericFog => {
            d.graphics.atmospheric_fog =
                cycle_slice(&QualityLevelWithOff::ALL, d.graphics.atmospheric_fog, dir);
            d.graphics.sync_preset_from_subsettings();
        }
        SettingId::ViewDistance => {
            d.graphics.view_distance =
                cycle_slice(&QualityLevel::ALL, d.graphics.view_distance, dir);
            d.graphics.sync_preset_from_subsettings();
        }
        SettingId::FoliageDensity => {
            d.graphics.foliage_density =
                cycle_slice(&ShadowQuality::ALL, d.graphics.foliage_density, dir);
            d.graphics.sync_preset_from_subsettings();
        }
        SettingId::EffectsQuality => {
            d.graphics.effects_quality =
                cycle_slice(&QualityLevelWithOff::ALL, d.graphics.effects_quality, dir);
            d.graphics.sync_preset_from_subsettings();
        }
        SettingId::WaterQuality => {
            d.graphics.water_shader_quality =
                cycle_slice(&QualityLevel::ALL, d.graphics.water_shader_quality, dir);
            d.graphics.sync_preset_from_subsettings();
        }
        SettingId::Tonemapping => {
            d.graphics.tonemapping =
                cycle_slice(&TonemappingMode::ALL, d.graphics.tonemapping, dir);
            d.graphics.sync_preset_from_subsettings();
        }
        SettingId::Vignette => {
            d.graphics.vignette = !d.graphics.vignette;
            d.graphics.sync_preset_from_subsettings();
        }

        SettingId::MasterVolume => {
            d.audio.master_volume = step_u8(d.audio.master_volume, 0, 100, 5, dir)
        }
        SettingId::MusicVolume => {
            d.audio.music_volume = step_u8(d.audio.music_volume, 0, 100, 5, dir)
        }
        SettingId::SfxVolume => d.audio.sfx_volume = step_u8(d.audio.sfx_volume, 0, 100, 5, dir),
        SettingId::VoiceVolume => {
            d.audio.voice_volume = step_u8(d.audio.voice_volume, 0, 100, 5, dir)
        }
        SettingId::AmbientVolume => {
            d.audio.ambient_volume = step_u8(d.audio.ambient_volume, 0, 100, 5, dir)
        }
        SettingId::UiVolume => d.audio.ui_volume = step_u8(d.audio.ui_volume, 0, 100, 5, dir),
        SettingId::DynamicRange => {
            d.audio.dynamic_range = cycle_slice(&DynamicRangeMode::ALL, d.audio.dynamic_range, dir)
        }
        SettingId::SpatialAudio => d.audio.spatial_audio = !d.audio.spatial_audio,
        SettingId::MonoAudio | SettingId::AccessMonoAudio => {
            let next = !d.audio.mono_audio;
            d.set_mono_audio(next);
        }
        SettingId::MuteWhenUnfocused => d.audio.mute_when_unfocused = !d.audio.mute_when_unfocused,
        SettingId::TestAudio => {
            if let Some(ref mut queue) = audio {
                queue.push(AudioCue::TestTone);
            }
            return;
        }

        SettingId::KbmPanSens => {
            d.kbm.pan_sensitivity = step_u16(d.kbm.pan_sensitivity, 20, 300, 10, dir)
        }
        SettingId::KbmDragSensX => {
            d.kbm.drag_sensitivity_x = step_u16(d.kbm.drag_sensitivity_x, 20, 300, 10, dir);
            if d.kbm.link_drag_xy {
                d.kbm.drag_sensitivity_y = d.kbm.drag_sensitivity_x;
            }
        }
        SettingId::KbmDragSensY => {
            d.kbm.drag_sensitivity_y = step_u16(d.kbm.drag_sensitivity_y, 20, 300, 10, dir);
            if d.kbm.link_drag_xy {
                d.kbm.drag_sensitivity_x = d.kbm.drag_sensitivity_y;
            }
        }
        SettingId::KbmLinkDragXy => {
            d.kbm.link_drag_xy = !d.kbm.link_drag_xy;
            if d.kbm.link_drag_xy {
                d.kbm.drag_sensitivity_y = d.kbm.drag_sensitivity_x;
            }
        }
        SettingId::KbmZoomSens => {
            d.kbm.zoom_sensitivity = step_u16(d.kbm.zoom_sensitivity, 20, 300, 10, dir)
        }
        SettingId::KbmEdgeScrolling => d.kbm.edge_scrolling = !d.kbm.edge_scrolling,
        SettingId::KbmInvertDragX => d.kbm.invert_drag_x = !d.kbm.invert_drag_x,
        SettingId::KbmInvertDragY => d.kbm.invert_drag_y = !d.kbm.invert_drag_y,
        SettingId::KbmInvertZoom => d.kbm.invert_zoom = !d.kbm.invert_zoom,
        SettingId::Keybind(action) => {
            let slot = if ui.sub_slot == 1 {
                BindingSlotIndex::Secondary
            } else {
                BindingSlotIndex::Primary
            };
            if ui.sub_slot == 2 {
                d.kbm.clear_key(action, BindingSlotIndex::Primary);
                d.kbm.clear_key(action, BindingSlotIndex::Secondary);
            } else {
                ui.active_modal = Some(SettingsModal::CaptureKey { action, slot });
                ui.release_gate = true;
            }
        }

        SettingId::PadButtonPrompts => {
            d.controller.button_prompts = cycle_slice(
                &ControllerPromptStyle::ALL,
                d.controller.button_prompts,
                dir,
            )
        }
        SettingId::PadScheme => {
            let next = cycle_slice(
                &[ControllerScheme::Default, ControllerScheme::Southpaw],
                d.controller.control_scheme,
                dir,
            );
            d.controller.set_control_scheme(next);
        }
        SettingId::PadSensX => {
            d.controller.stick_sensitivity_x =
                step_u8(d.controller.stick_sensitivity_x, 10, 200, 10, dir)
        }
        SettingId::PadSensY => {
            d.controller.stick_sensitivity_y =
                step_u8(d.controller.stick_sensitivity_y, 10, 200, 10, dir)
        }
        SettingId::PadInvertX => d.controller.invert_stick_x = !d.controller.invert_stick_x,
        SettingId::PadInvertY => d.controller.invert_stick_y = !d.controller.invert_stick_y,
        SettingId::PadInvertZoom => d.controller.invert_zoom = !d.controller.invert_zoom,
        SettingId::PadResponseCurve => {
            d.controller.response_curve =
                cycle_slice(&StickResponseCurve::ALL, d.controller.response_curve, dir)
        }
        SettingId::PadLeftDeadInner => {
            d.controller.left_deadzone_inner =
                step_u8(d.controller.left_deadzone_inner, 0, 40, 2, dir)
        }
        SettingId::PadLeftDeadOuter => {
            d.controller.left_deadzone_outer =
                step_u8(d.controller.left_deadzone_outer, 70, 100, 2, dir)
        }
        SettingId::PadRightDeadInner => {
            d.controller.right_deadzone_inner =
                step_u8(d.controller.right_deadzone_inner, 0, 40, 2, dir)
        }
        SettingId::PadRightDeadOuter => {
            d.controller.right_deadzone_outer =
                step_u8(d.controller.right_deadzone_outer, 70, 100, 2, dir)
        }
        SettingId::PadTriggerDeadzone => {
            d.controller.trigger_deadzone = step_u8(d.controller.trigger_deadzone, 0, 50, 2, dir)
        }
        SettingId::PadVibrationEnabled => {
            d.controller.vibration_enabled = !d.controller.vibration_enabled
        }
        SettingId::PadVibrationIntensity => {
            d.controller.vibration_intensity =
                step_u8(d.controller.vibration_intensity, 0, 100, 5, dir)
        }
        SettingId::PadTestVibration => {
            state.test_rumble_requested = true;
            return;
        }
        SettingId::PadBind(action) => {
            if ui.sub_slot == 2 {
                d.controller.clear_button(action);
            } else {
                ui.active_modal = Some(SettingsModal::CaptureGamepad { action });
                ui.release_gate = true;
            }
        }

        SettingId::PauseOnFocusLoss => {
            d.gameplay.pause_on_focus_loss = !d.gameplay.pause_on_focus_loss
        }
        SettingId::DefaultSpeed => {
            d.gameplay.default_speed =
                cycle_slice(&DefaultPlaybackSpeed::ALL, d.gameplay.default_speed, dir)
        }
        SettingId::IslandHatchLimit => {
            d.gameplay.island_hatch_limit = step_u8(
                d.gameplay.island_hatch_limit,
                0,
                MAX_ISLAND_HATCH_LIMIT,
                1,
                dir,
            );
        }
        SettingId::AutoSave => {
            d.gameplay.auto_save = cycle_slice(&AutoSaveFrequency::ALL, d.gameplay.auto_save, dir)
        }
        SettingId::DefaultCameraMode => {
            d.gameplay.default_camera_mode =
                cycle_slice(&CameraViewMode::ALL, d.gameplay.default_camera_mode, dir)
        }
        SettingId::DefaultCameraDistance => {
            d.gameplay.default_camera_distance = cycle_slice(
                &CameraDistancePreset::ALL,
                d.gameplay.default_camera_distance,
                dir,
            )
        }
        SettingId::AutoFollowSelection => {
            d.gameplay.auto_follow_selection = !d.gameplay.auto_follow_selection
        }
        SettingId::SmoothPortraitCamera => {
            d.gameplay.smooth_portrait_camera = !d.gameplay.smooth_portrait_camera
        }
        SettingId::ContextualHints => d.gameplay.contextual_hints = !d.gameplay.contextual_hints,
        SettingId::Footprints => {
            d.gameplay.field_signs_footprints = !d.gameplay.field_signs_footprints
        }
        SettingId::CareSleepCues => {
            d.gameplay.care_and_sleep_cues = !d.gameplay.care_and_sleep_cues
        }

        SettingId::UiScale => {
            d.interface.ui_scale_percent = step_u8(d.interface.ui_scale_percent, 75, 150, 5, dir)
        }
        SettingId::HudOpacity => {
            d.interface.hud_opacity_percent =
                step_u8(d.interface.hud_opacity_percent, 25, 100, 5, dir)
        }
        SettingId::HudPreset => {
            let next = cycle_slice(
                &[HudPreset::Full, HudPreset::Minimal, HudPreset::Off],
                match d.interface.hud_preset {
                    HudPreset::Custom => HudPreset::Full,
                    other => other,
                },
                dir,
            );
            d.interface.apply_hud_preset(next);
        }
        SettingId::ShowStatusBar => {
            d.interface.show_status_bar = !d.interface.show_status_bar;
            d.interface.sync_hud_preset();
        }
        SettingId::ShowCreaturePanel => {
            d.interface.show_creature_panel = !d.interface.show_creature_panel;
            d.interface.sync_hud_preset();
        }
        SettingId::ShowCareDock => {
            d.interface.show_care_dock = !d.interface.show_care_dock;
            d.interface.sync_hud_preset();
        }
        SettingId::ShowCornerButtons => {
            d.interface.show_corner_buttons = !d.interface.show_corner_buttons;
            d.interface.sync_hud_preset();
        }
        SettingId::ShowFocusLantern => {
            d.interface.show_focus_lantern = !d.interface.show_focus_lantern;
            d.interface.sync_hud_preset();
        }
        SettingId::SubtitlesMode => {
            d.interface.subtitles_mode =
                cycle_slice(&SubtitlesMode::ALL, d.interface.subtitles_mode, dir)
        }
        SettingId::SpeechFrequency => {
            d.interface.speech_frequency = cycle_slice(
                &SpeechFrequencySetting::ALL,
                d.interface.speech_frequency,
                dir,
            )
        }
        SettingId::SubtitleSize => {
            d.interface.subtitle_text_size =
                cycle_slice(&SubtitleSize::ALL, d.interface.subtitle_text_size, dir)
        }
        SettingId::SubtitleBgOpacity => {
            d.interface.subtitle_bg_opacity_percent =
                step_u8(d.interface.subtitle_bg_opacity_percent, 0, 100, 10, dir)
        }
        SettingId::SubtitleSpeakerNames => {
            d.interface.subtitle_speaker_names = !d.interface.subtitle_speaker_names
        }
        SettingId::SubtitleColor => {
            d.interface.subtitle_text_color =
                cycle_slice(&SubtitleColor::ALL, d.interface.subtitle_text_color, dir)
        }
        SettingId::PerfOverlay => {
            d.interface.performance_overlay = cycle_slice(
                &PerformanceOverlayMode::ALL,
                d.interface.performance_overlay,
                dir,
            )
        }
        SettingId::OverlayPosition => {
            d.interface.overlay_position =
                cycle_slice(&OverlayCorner::ALL, d.interface.overlay_position, dir)
        }

        SettingId::ColorblindMode => {
            d.accessibility.colorblind_mode =
                cycle_slice(&ColorblindMode::ALL, d.accessibility.colorblind_mode, dir)
        }
        SettingId::ColorblindScope => {
            d.accessibility.colorblind_scope =
                cycle_slice(&ColorblindScope::ALL, d.accessibility.colorblind_scope, dir)
        }
        SettingId::ColorblindIntensity => {
            d.accessibility.colorblind_intensity_percent = step_u8(
                d.accessibility.colorblind_intensity_percent,
                0,
                100,
                10,
                dir,
            )
        }
        SettingId::HighContrastMode => {
            d.accessibility.high_contrast_mode = !d.accessibility.high_contrast_mode
        }
        SettingId::UiTextSize => {
            d.accessibility.ui_text_size =
                cycle_slice(&UiTextSize::ALL, d.accessibility.ui_text_size, dir)
        }
        SettingId::ReducedMotion => {
            d.accessibility.reduced_motion = !d.accessibility.reduced_motion
        }
        SettingId::UrgentNeedCaptions => {
            d.accessibility.urgent_need_captions = !d.accessibility.urgent_need_captions
        }
        SettingId::HoldToGrabTiming => {
            d.accessibility.hold_to_grab_timing = cycle_slice(
                &HoldTimingMode::ALL,
                d.accessibility.hold_to_grab_timing,
                dir,
            )
        }
    }
    state.draft.sanitize();
    if let Some(ref mut queue) = audio {
        queue.push(AudioCue::UiToggle);
    }
}

// ---------- Input Handling (Runs BEFORE menu's wheel.clear!) ----------

fn pressed_control<T: Component>(world: &mut World, left_pressed: bool) -> Option<&T> {
    if !left_pressed {
        return None;
    }
    world
        .query::<(&T, Ref<Interaction>)>()
        .iter(world)
        .find_map(|(control, interaction)| {
            (interaction.is_changed() && *interaction == Interaction::Pressed).then_some(control)
        })
}

// AccessKit targets are Bevy entity bits. Resolve the requested entity only,
// including its generation, so a retired button cannot activate its replacement.
fn requested_control<T: Component>(world: &World, target: u64) -> Option<&T> {
    world.get::<T>(Entity::try_from_bits(target)?)
}

pub(super) fn handle_input(world: &mut World) {
    let is_settings_screen = world
        .get_resource::<MenuState>()
        .is_some_and(|m| m.screen == Screen::Settings);
    if !is_settings_screen {
        return;
    }

    world.init_resource::<SettingsUiState>();
    world.init_resource::<SettingsInputCursors>();
    let primary = world
        .query_filtered::<(Entity, &Window), With<PrimaryWindow>>()
        .iter(world)
        .next();
    if primary.is_some_and(|(_, window)| !window.focused) {
        // Input posted while inactive must not confirm a display change,
        // finish a rebind or resume a drag when the player returns.
        discard_settings_input(world);
        let mut ui = world.resource_mut::<SettingsUiState>();
        ui.dragging_slider = None;
        ui.capture_back_pad = None;
        ui.capture_back_hold_secs = 0.;
        ui.gp_repeat_timer = 0.;
        ui.gp_repeat_direction = IVec2::ZERO;
        return;
    }
    let window_id = primary.map(|(entity, _)| entity);
    let cursor = primary.and_then(|(_, window)| window.physical_cursor_position());
    let keyboard = world.resource::<ButtonInput<KeyCode>>().clone();
    let mouse = world.resource::<ButtonInput<MouseButton>>().clone();
    let left_down = mouse.pressed(MouseButton::Left);
    let left_pressed = mouse.just_pressed(MouseButton::Left);
    let left_released = mouse.just_released(MouseButton::Left);

    let dt = world
        .get_resource::<Time>()
        .map_or(0.016, |t| t.delta_secs());

    // Ensure pending display revert automatically surfaces confirmation modal
    let has_pending_revert = world
        .get_resource::<PlayerSettingsState>()
        .is_some_and(|s| s.pending_display_revert.is_some());
    {
        let mut ui = world.resource_mut::<SettingsUiState>();
        if has_pending_revert
            && !matches!(
                ui.active_modal,
                Some(SettingsModal::DisplayRevertConfirm { .. })
            )
        {
            ui.active_modal = Some(SettingsModal::DisplayRevertConfirm { selected: 0 });
        } else if !has_pending_revert
            && matches!(
                ui.active_modal,
                Some(SettingsModal::DisplayRevertConfirm { .. })
            )
        {
            ui.active_modal = None;
            ui.exit_after_display_confirm = false;
            // The timeout ended the dialog. A last-moment click or confirm
            // was aimed at that dialog, not at the control behind it.
            ui.release_gate = true;
            discard_settings_input(world);
            return;
        }
    }

    // Drain keyboard & ActionRequest messages once per frame cleanly
    let key_msgs: Vec<KeyboardInput> =
        world.resource_scope(|world, mut cursors: Mut<SettingsInputCursors>| {
            world
                .get_resource::<bevy::ecs::message::Messages<KeyboardInput>>()
                .map(|m| cursors.nav_key_reader.read(m).cloned().collect())
                .unwrap_or_default()
        });
    let acc_reqs: Vec<(u64, AccessibleAction, Option<accesskit::ActionData>)> = world
        .resource_scope(|world, mut cursors: Mut<SettingsInputCursors>| {
            world
                .get_resource::<bevy::ecs::message::Messages<ActionRequest>>()
                .map(|m| {
                    cursors
                        .accessible_reader
                        .read(m)
                        .map(|r| (r.0.target.0, r.0.action, r.0.data.clone()))
                        .collect()
                })
                .unwrap_or_default()
        });
    let viewport = world
        .query_filtered::<(Entity, &ComputedNode, &UiGlobalTransform), With<SettingsRowsViewport>>()
        .iter(world)
        .next()
        .map(|(e, node, tf)| (e.to_bits(), *node, *tf));
    let acc_viewport_id = viewport.map(|v| v.0);
    let measured = viewport.filter(|(_, node, _)| node.size().y > 0.);
    let units = measured.map_or(1., |(_, node, _)| node.inverse_scale_factor());
    let ui_cam_entity = world
        .query_filtered::<&ComputedUiTargetCamera, With<SettingsRootMarker>>()
        .iter(world)
        .next()
        .and_then(|c| c.get());
    let viewport_origin_x = ui_cam_entity
        .and_then(|e| world.get::<Camera>(e))
        .and_then(|cam| cam.viewport.as_ref())
        .map_or(0.0, |v| v.physical_position.x as f32);
    let enter_fresh = [KeyCode::Enter, KeyCode::NumpadEnter, KeyCode::Space]
        .into_iter()
        .any(|key| {
            if !keyboard.just_pressed(key) {
                return false;
            }
            // A held key can look like a new press after a focus change.
            // Synthetic inputs may supply only ButtonInput, without a message.
            let mut presses = key_msgs
                .iter()
                .filter(|msg| msg.key_code == key && msg.state == ButtonState::Pressed)
                .peekable();
            presses.peek().is_none()
                || presses
                    .any(|msg| !msg.repeat && window_id.is_none_or(|window| msg.window == window))
        });
    // Winit may post before First rotates the message buffers. Read both
    // buffers exactly once, including events delivered between live ticks.
    let wheel_lines: f32 = world.resource_scope(|world, mut cursors: Mut<SettingsInputCursors>| {
        let Some(m) = world.get_resource::<Messages<MouseWheel>>() else {
            return 0.0;
        };
        let mut total = 0.0;
        for ev in cursors.wheel_reader.read(m) {
            if !ev.y.is_finite() || window_id.is_some_and(|window| ev.window != window) {
                continue;
            }
            total += match ev.unit {
                bevy::input::mouse::MouseScrollUnit::Line => ev.y * 36.0,
                bevy::input::mouse::MouseScrollUnit::Pixel => ev.y * units,
            };
        }
        total
    });

    let tab_click = pressed_control::<SettingsTabBtn>(world, left_pressed).map(|b| b.0);
    let footer_click =
        pressed_control::<SettingsFooterBtn>(world, left_pressed).map(|b| (b.0, b.1));
    let modal_click = pressed_control::<SettingsModalBtn>(world, left_pressed).map(|b| b.0);
    let step_click =
        pressed_control::<SettingsRowStepBtn>(world, left_pressed).map(|b| (b.index, b.dir));
    let mute_click = pressed_control::<SettingsRowMuteBtn>(world, left_pressed).map(|b| b.0);
    let bind_click =
        pressed_control::<SettingsRowBindBtn>(world, left_pressed).map(|b| (b.index, b.slot));
    let slider_pressed_row =
        pressed_control::<SettingsSliderTrack>(world, left_pressed).map(|s| s.0);
    let row_hovered = world
        .query::<(&SettingsRow, &Interaction)>()
        .iter(world)
        .find_map(|(r, int)| (*int != Interaction::None).then_some(r.0));

    // Collect gamepad inputs
    let mut gp_confirm = false;
    let mut back_pressed_by = None;
    let mut gp_tab_next = false;
    let mut gp_tab_prev = false;
    let mut gp_apply = false;
    let mut gp_reset_tab = false;
    let mut gp_dpad_x = 0_i8;
    let mut gp_dpad_y = 0_i8;
    let mut nav_stick = Vec2::ZERO;
    let mut gp_any_bind: Option<crate::player_settings::BindableGamepadButton> = None;

    let mut ui = world
        .remove_resource::<SettingsUiState>()
        .unwrap_or_default();
    let mut audio = world.remove_resource::<AudioEventQueue>();
    let mut settings_opt = world.remove_resource::<PlayerSettingsState>();
    let mut exit_to_main = false;

    let shortcuts = PadShortcuts::new(settings_opt.as_ref().map(|s| &s.draft.controller));
    let confirm_btn = shortcuts.confirm.map(bindable_to_gamepad_button);
    let back_btn = shortcuts.back.map(bindable_to_gamepad_button);
    for (entity, pad) in world.query::<(Entity, &Gamepad)>().iter(world) {
        gp_confirm |= confirm_btn.is_some_and(|btn| pad.just_pressed(btn));
        if back_btn.is_some_and(|b| pad.just_pressed(b)) {
            back_pressed_by = Some(entity);
        }
        let is_confirm_or_back =
            |btn: GamepadButton| Some(btn) == confirm_btn || back_btn == Some(btn);
        gp_tab_prev |= pad.just_pressed(bindable_to_gamepad_button(shortcuts.prev));
        gp_tab_next |= pad.just_pressed(bindable_to_gamepad_button(shortcuts.next));
        gp_apply |= shortcuts
            .apply
            .is_some_and(|b| pad.just_pressed(bindable_to_gamepad_button(b)));
        gp_reset_tab |= shortcuts
            .reset
            .is_some_and(|b| pad.just_pressed(bindable_to_gamepad_button(b)));

        let nav = |btn| !is_confirm_or_back(btn) && pad.just_pressed(btn);
        if nav(GamepadButton::DPadUp) {
            gp_dpad_y = -1;
        } else if nav(GamepadButton::DPadDown) {
            gp_dpad_y = 1;
        }
        if nav(GamepadButton::DPadLeft) {
            gp_dpad_x = -1;
        } else if nav(GamepadButton::DPadRight) {
            gp_dpad_x = 1;
        }
        let stick = pad.left_stick();
        if stick.is_finite() && stick.abs().max_element() > nav_stick.abs().max_element() {
            nav_stick = stick;
        }
        for b in [
            GamepadButton::South,
            GamepadButton::East,
            GamepadButton::West,
            GamepadButton::North,
            GamepadButton::LeftTrigger,
            GamepadButton::RightTrigger,
            GamepadButton::LeftTrigger2,
            GamepadButton::RightTrigger2,
            GamepadButton::LeftThumb,
            GamepadButton::RightThumb,
            GamepadButton::Select,
            GamepadButton::Start,
            GamepadButton::DPadUp,
            GamepadButton::DPadDown,
            GamepadButton::DPadLeft,
            GamepadButton::DPadRight,
        ] {
            if pad.just_pressed(b) && gp_any_bind.is_none() {
                gp_any_bind = gamepad_button_to_bindable(b);
            }
        }
    }

    // Advance the repeat clock once per frame. A second, idle controller
    // must not reset the first one's clock or turn a hold into rapid taps.
    let direction = if nav_stick.abs().max_element() <= 0.55 {
        IVec2::ZERO
    } else if nav_stick.y.abs() >= nav_stick.x.abs() {
        IVec2::new(0, -nav_stick.y.signum() as i32)
    } else {
        IVec2::new(nav_stick.x.signum() as i32, 0)
    };
    if direction != ui.gp_repeat_direction {
        ui.gp_repeat_timer = 0.;
        ui.gp_repeat_direction = direction;
    }
    if direction != IVec2::ZERO {
        ui.gp_repeat_timer -= dt;
        if ui.gp_repeat_timer <= 0. {
            ui.gp_repeat_timer = 0.20;
            if gp_dpad_x == 0 && gp_dpad_y == 0 {
                gp_dpad_x = direction.x as i8;
                gp_dpad_y = direction.y as i8;
            }
        }
    }

    let gp_back = back_pressed_by.is_some();
    if let Some(mut settings) = settings_opt.take() {
        let previous_focus = (ui.tab, ui.focus_zone, ui.selected_row);
        let current_rows = rows_for_tab(ui.tab);
        let row_shortcut = match current_rows.get(ui.selected_row) {
            Some(SettingId::Keybind(_) | SettingId::PadBind(_)) => {
                keyboard.any_just_pressed([KeyCode::Delete, KeyCode::Backspace])
            }
            Some(id) if keyboard.just_pressed(KeyCode::KeyM) => {
                matches!(meta(*id).kind, ControlKind::AudioBus)
            }
            _ => false,
        };
        // Only navigation or an action on the focused control can move
        // the list back to keyboard focus after a manual scroll.
        let keyboard_nav = keyboard.any_just_pressed([
            KeyCode::ArrowUp,
            KeyCode::ArrowDown,
            KeyCode::ArrowLeft,
            KeyCode::ArrowRight,
            KeyCode::KeyW,
            KeyCode::KeyA,
            KeyCode::KeyS,
            KeyCode::KeyD,
            KeyCode::Tab,
        ]) || enter_fresh
            || row_shortcut
            || gp_dpad_x != 0
            || gp_dpad_y != 0
            || gp_confirm;
        if keyboard_nav {
            ui.hovered_row = None;
        } else if cursor != ui.last_cursor
            || row_hovered.is_none()
            || wheel_lines.abs() > 0.1
            || left_pressed
        {
            ui.hovered_row = row_hovered;
        }
        ui.last_cursor = cursor;

        // Release gate ensures keys held on entry don't confirm immediately
        if ui.release_gate {
            if !left_down && keyboard.get_pressed().next().is_none() {
                ui.release_gate = false;
            } else {
                // While gated, ignore keyboard edges except active drag/capture
                if ui.active_modal.is_none() {
                    world.insert_resource(settings);
                    if let Some(a) = audio {
                        world.insert_resource(a);
                    }
                    world.insert_resource(ui);
                    return;
                }
            }
        }

        let max_scroll = measured.map_or_else(
            || (current_rows.len() as f32 * ROW_STRIDE_PX - 220.).max(0.),
            |(_, node, _)| ((node.content_size().y - node.size().y) * units).max(0.),
        );
        let original_scroll = ui.scroll_y.clamp(0., max_scroll);
        ui.scroll_y = original_scroll;

        // A footer click can arrive with a keyboard or controller confirm.
        // Resolve it once, before row navigation can re-activate the button.
        let footer_request = footer_click.or_else(|| {
            acc_reqs.iter().find_map(|&(target, action, _)| {
                if action != AccessibleAction::Click {
                    return None;
                }
                let button = requested_control::<SettingsFooterBtn>(world, target)?;
                Some((button.0, button.1))
            })
        });
        // All row entities and their indices still describe the tab that
        // was rendered. A tab switch consumes this frame's activation.
        let tab_request = tab_click.map(|tab| (tab, true)).or_else(|| {
            acc_reqs.iter().find_map(|&(target, action, _)| {
                let tab = requested_control::<SettingsTabBtn>(world, target)?.0;
                match action {
                    AccessibleAction::Focus if tab != ui.tab => Some((tab, false)),
                    AccessibleAction::Click => Some((tab, true)),
                    _ => None,
                }
            })
        });
        // Active modal takes exclusive priority over normal Settings controls
        if let Some(modal) = ui.active_modal {
            ui.dragging_slider = None;
            let mut close_modal = false;
            let modal_acc_focus = acc_reqs.iter().find_map(|&(target, action, _)| {
                (action == AccessibleAction::Focus)
                    .then(|| requested_control::<SettingsModalBtn>(world, target).map(|b| b.0))
                    .flatten()
            });
            let (previous_selection, cancel_idx) = match modal {
                SettingsModal::UnsavedChanges { selected } => (selected, 2),
                SettingsModal::DisplayRevertConfirm { selected }
                | SettingsModal::ConfirmResetTab { selected }
                | SettingsModal::ConfirmResetAll { selected } => (selected, 1),
                SettingsModal::CaptureKey { .. } | SettingsModal::CaptureGamepad { .. } => (0, 0),
            };
            let modal_acc_hit = acc_reqs
                .iter()
                .filter_map(|&(target, action, _)| {
                    (action == AccessibleAction::Click)
                        .then(|| requested_control::<SettingsModalBtn>(world, target).map(|b| b.0))
                        .flatten()
                })
                .filter(|&idx| idx <= cancel_idx)
                .min_by_key(|&idx| idx != cancel_idx);
            let modal_btn_choice = |selected: usize| -> Option<usize> {
                // All devices get a veto. A new keyboard or stick selection
                // must be visible for one frame before it can be accepted.
                if keyboard.just_pressed(KeyCode::Escape)
                    || gp_back
                    || modal_click == Some(cancel_idx)
                    || modal_acc_hit == Some(cancel_idx)
                {
                    return Some(cancel_idx);
                }
                modal_click
                    .or(modal_acc_hit)
                    .or(
                        ((enter_fresh || gp_confirm) && selected == previous_selection)
                            .then_some(selected),
                    )
            };
            match modal {
                SettingsModal::CaptureKey { action, slot } => {
                    if keyboard.just_pressed(KeyCode::Escape)
                        || gp_back
                        || modal_click.is_some()
                        || modal_acc_hit.is_some()
                    {
                        close_modal = true;
                        if let Some(ref mut a) = audio {
                            a.push(AudioCue::UiBack);
                        }
                    } else if keyboard.just_pressed(KeyCode::Delete)
                        || keyboard.just_pressed(KeyCode::Backspace)
                    {
                        settings.draft.kbm.clear_key(action, slot);
                        ui.last_conflict_notice = Some(format!("Cleared {} bind", action.label()));
                        close_modal = true;
                    } else {
                        for code in keyboard.get_just_pressed() {
                            if matches!(code, KeyCode::F2 | KeyCode::F12) {
                                ui.last_conflict_notice = Some("F2 renames a creature and F12 takes a screenshot. Choose another key.".into());
                                close_modal = true;
                                break;
                            }
                            if let Some(bind_key) = keycode_to_bindable(*code) {
                                ui.last_conflict_notice =
                                    settings.draft.kbm.rebind_key(action, slot, bind_key);
                                close_modal = true;
                                if let Some(ref mut a) = audio {
                                    a.push(AudioCue::UiConfirm);
                                }
                                break;
                            }
                        }
                    }
                }
                SettingsModal::CaptureGamepad { action } => {
                    let back_bind = settings.draft.controller.button_for(GamepadAction::Back);
                    if keyboard.just_pressed(KeyCode::Escape)
                        || modal_click.is_some()
                        || modal_acc_hit.is_some()
                    {
                        close_modal = true;
                        if let Some(ref mut a) = audio {
                            a.push(AudioCue::UiBack);
                        }
                    } else if keyboard.just_pressed(KeyCode::Delete)
                        || keyboard.just_pressed(KeyCode::Backspace)
                    {
                        settings.draft.controller.clear_button(action);
                        ui.last_conflict_notice = Some(format!("Cleared {}", action.label()));
                        close_modal = true;
                    } else if let Some(btn) = gp_any_bind.filter(|&b| Some(b) != back_bind) {
                        ui.last_conflict_notice =
                            settings.draft.controller.rebind_button(action, btn);
                        close_modal = true;
                        if let Some(ref mut a) = audio {
                            a.push(AudioCue::UiConfirm);
                        }
                    } else if let (Some(id), Some(btn)) =
                        (ui.capture_back_pad.or(back_pressed_by), back_bind)
                    {
                        // A tap requires the matching release from the original pad.
                        // Losing a controller is never a request to steal Back.
                        if ui.capture_back_pad.is_some() {
                            ui.capture_back_hold_secs += dt;
                        }
                        let button = bindable_to_gamepad_button(btn);
                        let pad = world.get::<Gamepad>(id);
                        if ui.capture_back_hold_secs >= 0.45 || pad.is_none() {
                            close_modal = true;
                            if let Some(ref mut a) = audio {
                                a.push(AudioCue::UiBack);
                            }
                        } else if pad.is_some_and(|p| p.just_released(button)) {
                            ui.last_conflict_notice =
                                settings.draft.controller.rebind_button(action, btn);
                            if let Some(ref mut a) = audio {
                                a.push(AudioCue::UiConfirm);
                            }
                            close_modal = true;
                        } else if pad.is_some_and(|p| p.pressed(button)) {
                            ui.capture_back_pad = Some(id);
                        } else {
                            close_modal = true;
                        }
                    }
                }
                SettingsModal::UnsavedChanges { mut selected } => {
                    if let Some(fidx) = modal_acc_focus.filter(|&i| i < 3) {
                        selected = fidx;
                    } else if keyboard.just_pressed(KeyCode::ArrowLeft)
                        || keyboard.just_pressed(KeyCode::KeyA)
                        || gp_dpad_x < 0
                    {
                        selected = (selected + 2) % 3;
                    } else if keyboard.just_pressed(KeyCode::ArrowRight)
                        || keyboard.just_pressed(KeyCode::KeyD)
                        || gp_dpad_x > 0
                    {
                        selected = (selected + 1) % 3;
                    }
                    ui.active_modal = Some(SettingsModal::UnsavedChanges { selected });
                    match modal_btn_choice(selected) {
                        Some(0) => match settings.apply_draft() {
                            Ok(true) => {
                                ui.exit_after_display_confirm = true;
                                ui.active_modal =
                                    Some(SettingsModal::DisplayRevertConfirm { selected: 0 });
                            }
                            Ok(false) => {
                                ui.exit_after_display_confirm = false;
                                close_modal = true;
                                exit_to_main = true;
                            }
                            Err(_) => {
                                ui.exit_after_display_confirm = false;
                                close_modal = true;
                            }
                        },
                        Some(1) => {
                            ui.exit_after_display_confirm = false;
                            settings.discard_draft();
                            close_modal = true;
                            exit_to_main = true;
                        }
                        Some(2) => {
                            ui.exit_after_display_confirm = false;
                            close_modal = true;
                        }
                        _ => {}
                    }
                }
                SettingsModal::DisplayRevertConfirm { mut selected } => {
                    if let Some(fidx) = modal_acc_focus.filter(|&i| i < 2) {
                        selected = fidx;
                    } else if keyboard.just_pressed(KeyCode::ArrowLeft)
                        || keyboard.just_pressed(KeyCode::ArrowRight)
                        || gp_dpad_x != 0
                    {
                        selected = 1 - selected;
                    }
                    ui.active_modal = Some(SettingsModal::DisplayRevertConfirm { selected });
                    match modal_btn_choice(selected) {
                        Some(0) => {
                            if settings.confirm_display_changes().is_ok() {
                                close_modal = true;
                                if ui.exit_after_display_confirm {
                                    ui.exit_after_display_confirm = false;
                                    exit_to_main = true;
                                }
                                if let Some(ref mut a) = audio {
                                    a.push(AudioCue::UiConfirm);
                                }
                            }
                        }
                        Some(1) => {
                            ui.exit_after_display_confirm = false;
                            settings.revert_display_changes();
                            close_modal = true;
                            if let Some(ref mut a) = audio {
                                a.push(AudioCue::UiBack);
                            }
                        }
                        _ => {}
                    }
                }
                SettingsModal::ConfirmResetTab { mut selected } => {
                    if let Some(fidx) = modal_acc_focus.filter(|&i| i < 2) {
                        selected = fidx;
                    } else if keyboard.just_pressed(KeyCode::ArrowLeft)
                        || keyboard.just_pressed(KeyCode::ArrowRight)
                        || gp_dpad_x != 0
                    {
                        selected = 1 - selected;
                    }
                    ui.active_modal = Some(SettingsModal::ConfirmResetTab { selected });
                    let chosen = modal_btn_choice(selected);
                    if chosen == Some(0) {
                        let preset = settings.hardware_preset;
                        let prof = settings.default_profile;
                        settings.draft.reset_tab(ui.tab, preset, prof);
                        ui.last_conflict_notice =
                            Some(format!("Reset {} tab to defaults", ui.tab.label()));
                        close_modal = true;
                        if let Some(ref mut a) = audio {
                            a.push(AudioCue::UiToggle);
                        }
                    } else if chosen == Some(1) {
                        close_modal = true;
                    }
                }
                SettingsModal::ConfirmResetAll { mut selected } => {
                    if let Some(fidx) = modal_acc_focus.filter(|&i| i < 2) {
                        selected = fidx;
                    } else if keyboard.just_pressed(KeyCode::ArrowLeft)
                        || keyboard.just_pressed(KeyCode::ArrowRight)
                        || gp_dpad_x != 0
                    {
                        selected = 1 - selected;
                    }
                    ui.active_modal = Some(SettingsModal::ConfirmResetAll { selected });
                    let chosen = modal_btn_choice(selected);
                    if chosen == Some(0) {
                        let hw = settings.hardware_preset;
                        let prof = settings.default_profile;
                        let mut fresh = PlayerSettings {
                            graphics: crate::player_settings::GraphicsSettings::for_preset(
                                hw, prof,
                            ),
                            ..PlayerSettings::default()
                        };
                        fresh.sanitize();
                        settings.draft = fresh;
                        ui.last_conflict_notice =
                            Some("Reset all settings to defaults".to_string());
                        close_modal = true;
                        if let Some(ref mut a) = audio {
                            a.push(AudioCue::UiToggle);
                        }
                    } else if chosen == Some(1) {
                        close_modal = true;
                    }
                }
            }
            if close_modal {
                ui.active_modal = None;
                ui.capture_back_pad = None;
                ui.capture_back_hold_secs = 0.0;
                ui.release_gate = true;
            }
        } else if keyboard.just_pressed(KeyCode::Escape) || gp_back {
            trigger_footer(
                FooterAction::Back,
                &mut settings,
                &mut ui,
                &mut audio,
                &mut exit_to_main,
            );
        } else if let Some((action, index)) = footer_request {
            ui.selected_footer = index;
            ui.focus_zone = FocusZone::Footer;
            ui.dragging_slider = None;
            trigger_footer(
                action,
                &mut settings,
                &mut ui,
                &mut audio,
                &mut exit_to_main,
            );
        } else if let Some((tab, click)) = tab_request {
            ui.select_tab(tab);
            if click {
                if let Some(ref mut a) = audio {
                    a.push(AudioCue::UiClick);
                }
            }
        } else {
            // Handle slider mouse drag (only when no modal is open)
            if let Some(idx) = slider_pressed_row {
                if let Some(&id) = current_rows.get(idx) {
                    ui.dragging_slider = Some(id);
                    ui.selected_row = idx;
                    ui.focus_zone = FocusZone::Rows;
                }
            }
            // A short tap can begin and end in one frame. Sample the release
            // coordinate before dropping capture, even outside the track.
            if let (Some(drag_id), Some(cur)) = (
                ui.dragging_slider,
                cursor.filter(|_| left_down || left_released),
            ) {
                if let Some(pos) = current_rows.iter().position(|r| *r == drag_id) {
                    if let Some((_, cnode, ctf)) = world
                        .query::<(&SettingsSliderTrack, &ComputedNode, &UiGlobalTransform)>()
                        .iter(world)
                        .find(|(track, _, _)| track.0 == pos)
                    {
                        let size_x = cnode.size().x.max(1.0);
                        let left_x = ctf.translation.x - size_x * 0.5;
                        let t = (((cur.x - viewport_origin_x) - left_x) / size_x).clamp(0.0, 1.0);
                        apply_slider_fraction(&mut settings.draft, drag_id, t);
                        if let Some(ref mut a) = audio {
                            if left_pressed {
                                a.push(AudioCue::UiClick);
                            }
                        }
                    }
                }
            }

            if !left_down {
                ui.dragging_slider = None;
            }
            // Apply scroll wheel
            if wheel_lines.abs() > 0.1 && ui.dragging_slider.is_none() {
                ui.scroll_y = (ui.scroll_y - wheel_lines).clamp(0.0, max_scroll);
            }

            // 1. AccessKit navigation, scrolling, direct SetValue, and activations
            for &(target, req_action, ref req_data) in &acc_reqs {
                if acc_viewport_id == Some(target)
                    && matches!(
                        req_action,
                        AccessibleAction::ScrollUp | AccessibleAction::ScrollDown
                    )
                {
                    let delta = if req_action == AccessibleAction::ScrollUp {
                        -ROW_STRIDE_PX * 3.0
                    } else {
                        ROW_STRIDE_PX * 3.0
                    };
                    ui.scroll_y = (ui.scroll_y + delta).clamp(0.0, max_scroll);
                    continue;
                }
                if req_action == AccessibleAction::Focus {
                    if let Some(&SettingsRowStepBtn { index: idx, .. }) =
                        requested_control::<SettingsRowStepBtn>(world, target)
                    {
                        if idx < current_rows.len() {
                            ui.selected_row = idx;
                            ui.focus_zone = FocusZone::Rows;
                        }
                    } else if let Some(&SettingsSliderTrack(idx)) =
                        requested_control::<SettingsSliderTrack>(world, target)
                    {
                        if idx < current_rows.len() {
                            ui.selected_row = idx;
                            ui.focus_zone = FocusZone::Rows;
                        }
                    } else if let Some(&SettingsRowMuteBtn(idx)) =
                        requested_control::<SettingsRowMuteBtn>(world, target)
                    {
                        if idx < current_rows.len() {
                            ui.selected_row = idx;
                            ui.focus_zone = FocusZone::Rows;
                        }
                    } else if let Some(&SettingsRowBindBtn { index: idx, slot }) =
                        requested_control::<SettingsRowBindBtn>(world, target)
                    {
                        if idx < current_rows.len() {
                            ui.selected_row = idx;
                            ui.sub_slot = slot;
                            ui.focus_zone = FocusZone::Rows;
                        }
                    } else if let Some(&SettingsFooterBtn(_, fidx)) =
                        requested_control::<SettingsFooterBtn>(world, target)
                    {
                        ui.selected_footer = fidx;
                        ui.focus_zone = FocusZone::Footer;
                    }
                    continue;
                }
                if req_action == AccessibleAction::SetValue {
                    if let Some(&SettingsSliderTrack(idx)) =
                        requested_control::<SettingsSliderTrack>(world, target)
                    {
                        if let Some(&id) = current_rows.get(idx) {
                            if let Some(accesskit::ActionData::NumericValue(v)) = req_data {
                                apply_slider_numeric_value(&mut settings.draft, id, *v);
                                ui.selected_row = idx;
                                ui.focus_zone = FocusZone::Rows;
                                if let Some(ref mut a) = audio {
                                    a.push(AudioCue::UiClick);
                                }
                            }
                        }
                    }
                    continue;
                }
                if !matches!(
                    req_action,
                    AccessibleAction::Click
                        | AccessibleAction::Increment
                        | AccessibleAction::Decrement
                ) {
                    continue;
                }
                if let Some(&SettingsRowStepBtn { index: idx, dir }) =
                    requested_control::<SettingsRowStepBtn>(world, target)
                {
                    if let Some(&id) = current_rows.get(idx) {
                        let adj = if req_action == AccessibleAction::Decrement {
                            -1
                        } else if dir == 0 {
                            1
                        } else {
                            dir
                        };
                        adjust_setting(&mut settings, &mut ui, id, adj, &mut audio);
                        ui.selected_row = idx;
                        ui.focus_zone = FocusZone::Rows;
                    }
                } else if let Some(&SettingsSliderTrack(idx)) =
                    requested_control::<SettingsSliderTrack>(world, target)
                {
                    if let Some(&id) = current_rows.get(idx) {
                        let adj = if req_action == AccessibleAction::Decrement {
                            -1
                        } else {
                            1
                        };
                        adjust_setting(&mut settings, &mut ui, id, adj, &mut audio);
                        ui.selected_row = idx;
                        ui.focus_zone = FocusZone::Rows;
                    }
                } else if let Some(&SettingsRowMuteBtn(idx)) =
                    requested_control::<SettingsRowMuteBtn>(world, target)
                {
                    if let Some(&id) = current_rows.get(idx) {
                        ui.selected_row = idx;
                        ui.focus_zone = FocusZone::Rows;
                        toggle_audio_bus_mute(&mut settings.draft, id);
                        if let Some(ref mut a) = audio {
                            a.push(AudioCue::UiToggle);
                        }
                    }
                } else if let Some(&SettingsRowBindBtn { index: idx, slot }) =
                    requested_control::<SettingsRowBindBtn>(world, target)
                {
                    if let Some(&id) = current_rows.get(idx) {
                        ui.selected_row = idx;
                        ui.sub_slot = slot;
                        ui.focus_zone = FocusZone::Rows;
                        adjust_setting(&mut settings, &mut ui, id, 1, &mut audio);
                    }
                }
            }

            // 2. Pointer clicks
            if let Some((idx, dir)) = step_click {
                if let Some(&id) = current_rows.get(idx) {
                    ui.selected_row = idx;
                    ui.focus_zone = FocusZone::Rows;
                    adjust_setting(
                        &mut settings,
                        &mut ui,
                        id,
                        if dir == 0 { 1 } else { dir },
                        &mut audio,
                    );
                }
            }
            if let Some(idx) = mute_click {
                if let Some(&id) = current_rows.get(idx) {
                    ui.selected_row = idx;
                    toggle_audio_bus_mute(&mut settings.draft, id);
                    if let Some(ref mut a) = audio {
                        a.push(AudioCue::UiToggle);
                    }
                }
            }
            if let Some((idx, slot)) = bind_click {
                if let Some(&id) = current_rows.get(idx) {
                    ui.selected_row = idx;
                    ui.sub_slot = slot;
                    ui.focus_zone = FocusZone::Rows;
                    adjust_setting(&mut settings, &mut ui, id, 1, &mut audio);
                }
            }

            // 3. Keyboard & Gamepad navigation
            if gp_tab_next || keyboard.just_pressed(KeyCode::KeyE) {
                ui.select_tab(ui.tab.next());
                if let Some(ref mut a) = audio {
                    a.push(AudioCue::UiNavigate);
                }
            } else if gp_tab_prev || keyboard.just_pressed(KeyCode::KeyQ) {
                ui.select_tab(ui.tab.prev());
                if let Some(ref mut a) = audio {
                    a.push(AudioCue::UiNavigate);
                }
            } else if keyboard.just_pressed(KeyCode::Tab) {
                ui.focus_zone = match ui.focus_zone {
                    FocusZone::Rows => FocusZone::Footer,
                    FocusZone::Footer => FocusZone::Rows,
                };
                if let Some(ref mut a) = audio {
                    a.push(AudioCue::UiNavigate);
                }
            } else if gp_apply {
                trigger_footer(
                    FooterAction::Apply,
                    &mut settings,
                    &mut ui,
                    &mut audio,
                    &mut exit_to_main,
                );
            } else if gp_reset_tab {
                trigger_footer(
                    FooterAction::ResetTab,
                    &mut settings,
                    &mut ui,
                    &mut audio,
                    &mut exit_to_main,
                );
            } else {
                let row_count = current_rows.len().max(1);
                let up = keyboard.just_pressed(KeyCode::ArrowUp)
                    || keyboard.just_pressed(KeyCode::KeyW)
                    || gp_dpad_y < 0;
                let down = keyboard.just_pressed(KeyCode::ArrowDown)
                    || keyboard.just_pressed(KeyCode::KeyS)
                    || gp_dpad_y > 0;
                let left = keyboard.just_pressed(KeyCode::ArrowLeft)
                    || keyboard.just_pressed(KeyCode::KeyA)
                    || gp_dpad_x < 0;
                let right = keyboard.just_pressed(KeyCode::ArrowRight)
                    || keyboard.just_pressed(KeyCode::KeyD)
                    || gp_dpad_x > 0;

                match ui.focus_zone {
                    FocusZone::Rows => {
                        if down {
                            if ui.selected_row + 1 >= row_count {
                                ui.focus_zone = FocusZone::Footer;
                            } else {
                                ui.selected_row += 1;
                                ui.sub_slot = 0;
                            }
                            if let Some(ref mut a) = audio {
                                a.push(AudioCue::UiNavigate);
                            }
                        } else if up {
                            if ui.selected_row == 0 {
                                ui.selected_row = row_count - 1;
                            } else {
                                ui.selected_row -= 1;
                            }
                            ui.sub_slot = 0;
                            if let Some(ref mut a) = audio {
                                a.push(AudioCue::UiNavigate);
                            }
                        }
                        if let Some(&id) = current_rows.get(ui.selected_row) {
                            let m = meta(id);
                            if left || right {
                                let dir = if right { 1 } else { -1 };
                                match m.kind {
                                    ControlKind::Keybind => {
                                        ui.sub_slot = if dir > 0 {
                                            (ui.sub_slot + 1) % 3
                                        } else {
                                            (ui.sub_slot + 2) % 3
                                        };
                                    }
                                    ControlKind::GamepadBind => {
                                        ui.sub_slot = if ui.sub_slot == 2 { 0 } else { 2 };
                                    }
                                    _ => {
                                        adjust_setting(&mut settings, &mut ui, id, dir, &mut audio)
                                    }
                                }
                            } else if enter_fresh || gp_confirm {
                                if matches!(m.kind, ControlKind::AudioBus) {
                                    toggle_audio_bus_mute(&mut settings.draft, id);
                                    if let Some(ref mut a) = audio {
                                        a.push(AudioCue::UiToggle);
                                    }
                                } else {
                                    adjust_setting(&mut settings, &mut ui, id, 1, &mut audio);
                                }
                            } else if matches!(m.kind, ControlKind::AudioBus)
                                && keyboard.just_pressed(KeyCode::KeyM)
                            {
                                toggle_audio_bus_mute(&mut settings.draft, id);
                                if let Some(ref mut a) = audio {
                                    a.push(AudioCue::UiToggle);
                                }
                            } else if matches!(
                                m.kind,
                                ControlKind::Keybind | ControlKind::GamepadBind
                            ) && (keyboard.just_pressed(KeyCode::Delete)
                                || keyboard.just_pressed(KeyCode::Backspace))
                            {
                                match id {
                                    SettingId::Keybind(act) => {
                                        if ui.sub_slot == 2 {
                                            settings
                                                .draft
                                                .kbm
                                                .clear_key(act, BindingSlotIndex::Primary);
                                            settings
                                                .draft
                                                .kbm
                                                .clear_key(act, BindingSlotIndex::Secondary);
                                            ui.last_conflict_notice =
                                                Some(format!("Cleared {} binds", m.title));
                                        } else {
                                            let slot = if ui.sub_slot == 1 {
                                                BindingSlotIndex::Secondary
                                            } else {
                                                BindingSlotIndex::Primary
                                            };
                                            settings.draft.kbm.clear_key(act, slot);
                                        }
                                    }
                                    SettingId::PadBind(act) => {
                                        settings.draft.controller.clear_button(act);
                                        ui.last_conflict_notice =
                                            Some(format!("Cleared {}", m.title));
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    FocusZone::Footer => {
                        if up {
                            ui.focus_zone = FocusZone::Rows;
                            ui.selected_row = row_count.saturating_sub(1);
                        } else if down {
                            ui.focus_zone = FocusZone::Rows;
                            ui.selected_row = 0;
                        } else if left {
                            ui.selected_footer = (ui.selected_footer + 3) % 4;
                        } else if right {
                            ui.selected_footer = (ui.selected_footer + 1) % 4;
                        } else if enter_fresh || gp_confirm {
                            let fact = [
                                FooterAction::Apply,
                                FooterAction::ResetTab,
                                FooterAction::ResetAll,
                                FooterAction::Back,
                            ][ui.selected_footer.min(3)];
                            trigger_footer(
                                fact,
                                &mut settings,
                                &mut ui,
                                &mut audio,
                                &mut exit_to_main,
                            );
                        }
                    }
                }
            }
            // Use actual layout bounds, including wrapped rows, viewport padding
            // and DPI scaling. A wheel scroll alone must not refocus the old row.
            if ui.tab == previous_focus.0
                && ui.focus_zone == FocusZone::Rows
                && (previous_focus != (ui.tab, ui.focus_zone, ui.selected_row) || keyboard_nav)
            {
                if let Some((_, view, transform)) = measured {
                    if let Some((_, row, pos)) = world
                        .query::<(&SettingsRow, &ComputedNode, &UiGlobalTransform)>()
                        .iter(world)
                        .find(|(r, _, _)| r.0 == ui.selected_row)
                    {
                        let center = (pos.translation.y - transform.translation.y) * units;
                        let room = ((view.size().y - row.size().y) * units * 0.5 - 6.).max(0.);
                        ui.scroll_y = (original_scroll + center - center.clamp(-room, room))
                            .clamp(0., max_scroll);
                    }
                }
            }
        }
        world.insert_resource(settings);
    } else {
        if ui.release_gate && !left_down && keyboard.get_pressed().next().is_none() {
            ui.release_gate = false;
        }
        let back_acc = acc_reqs.iter().any(|&(target, action, _)| {
            action == AccessibleAction::Click
                && requested_control::<SettingsFooterBtn>(world, target)
                    .is_some_and(|button| button.0 == FooterAction::Back)
        });
        let back_click = footer_click.is_some_and(|(fact, _)| fact == FooterAction::Back);
        if back_acc
            || back_click
            || (!ui.release_gate && (keyboard.just_pressed(KeyCode::Escape) || gp_back))
        {
            exit_to_main = true;
            if let Some(ref mut a) = audio {
                a.push(AudioCue::UiBack);
            }
        }
    }

    if let Some(a) = audio {
        world.insert_resource(a);
    }
    world.insert_resource(ui);

    if exit_to_main {
        let mut menu = world.resource_mut::<MenuState>();
        menu.screen = Screen::Main;
        menu.selected = 0;
        menu.release_gate = left_down || keyboard.get_pressed().next().is_some();
    }
}

fn trigger_footer(
    action: FooterAction,
    settings: &mut PlayerSettingsState,
    ui: &mut SettingsUiState,
    audio: &mut Option<AudioEventQueue>,
    exit_to_main: &mut bool,
) {
    match action {
        FooterAction::Apply => match settings.apply_draft() {
            Ok(true) => {
                ui.active_modal = Some(SettingsModal::DisplayRevertConfirm { selected: 0 });
                if let Some(ref mut a) = audio {
                    a.push(AudioCue::UiConfirm);
                }
            }
            Ok(false) => {
                if let Some(ref mut a) = audio {
                    a.push(AudioCue::SaveChime);
                }
            }
            Err(_) => {}
        },
        FooterAction::ResetTab => {
            ui.active_modal = Some(SettingsModal::ConfirmResetTab { selected: 0 });
            ui.release_gate = true;
        }
        FooterAction::ResetAll => {
            ui.active_modal = Some(SettingsModal::ConfirmResetAll { selected: 0 });
            ui.release_gate = true;
        }
        FooterAction::Back => {
            if settings.is_dirty() {
                ui.active_modal = Some(SettingsModal::UnsavedChanges { selected: 0 });
                ui.release_gate = true;
            } else {
                *exit_to_main = true;
                if let Some(ref mut a) = audio {
                    a.push(AudioCue::UiBack);
                }
            }
        }
    }
}

// ---------- UI Presentation Sync & Responsive Layout ----------

fn show_step_button(kind: ControlKind, dir: i8) -> bool {
    matches!(
        (kind, dir),
        (ControlKind::Stepper, _) | (ControlKind::Toggle | ControlKind::Action, 0)
    )
}

fn modal_view(
    modal: SettingsModal,
    tab: SettingsTab,
    settings_opt: Option<&PlayerSettingsState>,
) -> (&'static str, String, [Option<&'static str>; 3], usize) {
    match modal {
        SettingsModal::UnsavedChanges { selected } => (
            "Unsaved Changes",
            "You have unapplied settings changes. Apply before leaving?".to_string(),
            [Some("Apply Changes"), Some("Discard"), Some("Cancel")],
            selected,
        ),
        SettingsModal::DisplayRevertConfirm { selected } => {
            let secs = settings_opt
                .as_ref()
                .and_then(|s| s.pending_display_revert.as_ref())
                .map_or(15, |p| p.remaining_secs.ceil().max(0.0) as u32);
            (
                "Keep Display Changes?",
                format!("Reverting to previous display settings in {secs}s..."),
                [Some("Keep Changes"), Some("Revert Now"), None],
                selected,
            )
        }
        SettingsModal::ConfirmResetTab { selected } => (
            "Reset Current Tab?",
            format!("Reset all settings in {} to defaults?", tab.full_title()),
            [Some("Reset Tab"), Some("Cancel"), None],
            selected,
        ),
        SettingsModal::ConfirmResetAll { selected } => (
            "Reset All Settings?",
            "Restore every setting across all 8 tabs to hardware defaults?".to_string(),
            [Some("Reset All"), Some("Cancel"), None],
            selected,
        ),
        SettingsModal::CaptureKey { action, slot } => {
            let slot_name = match slot {
                BindingSlotIndex::Primary => "Primary",
                BindingSlotIndex::Secondary => "Secondary",
            };
            (
                "Press Any Key",
                format!(
                    "Rebinding {} ({slot_name}).\nPress Del/Backspace to clear, or Esc to cancel.",
                    action.label()
                ),
                [Some("Cancel"), None, None],
                0,
            )
        }
        SettingsModal::CaptureGamepad { action } => (
            "Press Controller Button",
            format!(
                "Rebinding {}.\nHold Back to cancel, press Del/Backspace to clear, or click Cancel.",
                action.label()
            ),
            [Some("Cancel"), None, None],
            0,
        ),
    }
}

// The legend and the input reader must agree after rebinding Select or Back.
// Keep both tab directions reachable even when both bumpers are reassigned.
struct PadShortcuts {
    confirm: Option<BindableGamepadButton>,
    back: Option<BindableGamepadButton>,
    prev: BindableGamepadButton,
    next: BindableGamepadButton,
    apply: Option<BindableGamepadButton>,
    reset: Option<BindableGamepadButton>,
}

impl PadShortcuts {
    fn new(ctrl: Option<&ControllerSettings>) -> Self {
        use BindableGamepadButton::*;
        let button = |action: GamepadAction| {
            ctrl.map_or_else(|| Some(action.default_button()), |c| c.button_for(action))
        };
        let confirm = button(GamepadAction::Confirm);
        let back = button(GamepadAction::Back);
        let free = |b| ![confirm, back].contains(&Some(b));
        let tab = |bumper, trigger, thumb| {
            if free(bumper) {
                bumper
            } else if free(trigger) {
                trigger
            } else {
                thumb
            }
        };
        Self {
            confirm,
            back,
            prev: tab(LeftBumper, LeftTrigger2, LeftThumb),
            next: tab(RightBumper, RightTrigger2, RightThumb),
            apply: free(West).then_some(West),
            reset: free(North).then_some(North),
        }
    }

    fn legend(&self, style: ControllerPromptStyle) -> String {
        let mut labels = vec![format!(
            "{}/{} Tabs",
            self.prev.label_for(style),
            self.next.label_for(style)
        )];
        for (button, action) in [
            (self.confirm, "Select"),
            (self.apply, "Apply"),
            (self.reset, "Reset Tab"),
            (self.back, "Back"),
        ] {
            if let Some(b) = button {
                labels.push(format!("{} {action}", b.label_for(style)));
            }
        }
        labels.join(" | ")
    }
}

// Rewriting every hidden row dirties the Bevy layout and accessibility trees.
// Cache only what can change the presentation. Timer text updates once per second.
#[derive(Resource, PartialEq)]
struct SettingsPresentation {
    viewport: Vec2,
    tab: SettingsTab,
    focus: (FocusZone, usize, usize, usize),
    hovered_row: Option<usize>,
    scroll_y: f32,
    modal: Option<SettingsModal>,
    conflict: Option<String>,
    draft: PlayerSettings,
    dirty: bool,
    input: ActiveInputKind,
    prompts: ControllerPromptStyle,
    restart: bool,
    notices: [Option<String>; 3],
    seconds: Option<u32>,
    monitors: Vec<(Entity, UVec2, String, Option<u32>)>,
    hovered_button: Option<Entity>,
}

#[derive(Resource)]
struct SettingsHidden;

pub(super) fn sync_and_adapt(world: &mut World, viewport: Vec2) {
    let menu_open_settings = world
        .get_resource::<MenuState>()
        .is_some_and(|m| m.screen == Screen::Settings);

    world.init_resource::<SettingsUiState>();
    world.init_resource::<SettingsInputCursors>();
    let ui = world.resource::<SettingsUiState>().clone();
    if !menu_open_settings {
        if world.contains_resource::<SettingsHidden>() {
            return;
        }
        world.remove_resource::<SettingsPresentation>();
        world.insert_resource(SettingsHidden);
    } else {
        world.remove_resource::<SettingsHidden>();
        let hovered_button = world
            .query_filtered::<(Entity, &Interaction), Or<(With<SettingsTabBtn>, With<SettingsFooterBtn>)>>()
            .iter(world)
            .find_map(|(e, interaction)| (*interaction == Interaction::Hovered).then_some(e));
        if let Some(ps) = world.get_resource::<PlayerSettingsState>() {
            let next = SettingsPresentation {
                viewport,
                // Mouse coordinates and repeat/hold timers change while the
                // visible controls remain identical. Keep those input-only.
                tab: ui.tab,
                focus: (
                    ui.focus_zone,
                    ui.selected_row,
                    ui.selected_footer,
                    ui.sub_slot,
                ),
                hovered_row: ui.hovered_row,
                scroll_y: ui.scroll_y,
                modal: ui.active_modal,
                conflict: ui.last_conflict_notice.clone(),
                draft: ps.draft.clone(),
                dirty: ps.is_dirty(),
                input: ps.active_input,
                prompts: ps.effective_prompt_style(),
                restart: ps.restart_required_pending,
                notices: [
                    ps.save_error_notice.clone(),
                    ps.recovery_notice.clone(),
                    ps.status_notice.clone(),
                ],
                seconds: ps
                    .pending_display_revert
                    .as_ref()
                    .map(|r| r.remaining_secs.ceil() as u32),
                monitors: ps
                    .monitors
                    .iter()
                    .map(|m| {
                        (
                            m.entity,
                            m.physical_size,
                            m.name.clone(),
                            m.native_refresh_hz,
                        )
                    })
                    .collect(),
                hovered_button,
            };
            if world.get_resource::<SettingsPresentation>() == Some(&next) {
                return;
            }
            world.insert_resource(next);
        }
    }
    let settings_opt = world.get_resource::<PlayerSettingsState>().cloned();
    let default_settings = PlayerSettings::default();
    let active_settings = settings_opt
        .as_ref()
        .map_or(&default_settings, |s| &s.draft);
    let text_scale = active_settings.accessibility.ui_text_size.scale();
    let high_contrast = active_settings.accessibility.high_contrast_mode;
    let cb_mode = active_settings.accessibility.colorblind_mode;
    let cb_amt = f32::from(
        active_settings
            .accessibility
            .colorblind_intensity_percent
            .min(100),
    ) / 100.0;

    // 1. AccessKit visibility across Settings tree only
    let modal_active = menu_open_settings && ui.active_modal.is_some();
    let modal_info = ui
        .active_modal
        .map(|m| modal_view(m, ui.tab, settings_opt.as_ref()));
    let modal_labels = modal_info.as_ref().map_or([None; 3], |info| info.2);
    let rows = rows_for_tab(ui.tab);
    for (
        mut node,
        row_member_opt,
        tab_opt,
        step_opt,
        slider_opt,
        mute_opt,
        bind_opt,
        modal_node_opt,
        modal_box_opt,
        modal_btn_opt,
    ) in world
        .query_filtered::<(
            &mut AccessibilityNode,
            Option<&SettingsRowMember>,
            Option<&SettingsTabBtn>,
            Option<&SettingsRowStepBtn>,
            Option<&SettingsSliderTrack>,
            Option<&SettingsRowMuteBtn>,
            Option<&SettingsRowBindBtn>,
            Option<&SettingsModalNode>,
            Option<&SettingsModalBox>,
            Option<&SettingsModalBtn>,
        ), With<SettingsAccessNode>>()
        .iter_mut(world)
    {
        if !menu_open_settings {
            node.set_hidden();
            continue;
        }
        if modal_active {
            if modal_node_opt.is_none() {
                node.set_hidden();
                continue;
            }
            if modal_box_opt.is_some() {
                node.clear_hidden();
                if let Some((ref title, ref body, _, _)) = modal_info {
                    node.set_label(*title);
                    node.set_description(body.clone());
                }
                continue;
            }
        } else if modal_node_opt.is_some() {
            node.set_hidden();
            continue;
        }
        if let Some(mb) = modal_btn_opt {
            if let Some(lbl) = modal_labels.get(mb.0).copied().flatten() {
                node.clear_hidden();
                node.set_label(lbl);
            } else {
                node.set_hidden();
            }
            continue;
        }
        node.clear_hidden();
        if let Some(t) = tab_opt {
            node.set_selected(t.0 == ui.tab);
        }
        if let Some(&SettingsRowMember(ridx)) = row_member_opt {
            let Some(&sid) = rows.get(ridx) else {
                node.set_hidden();
                continue;
            };
            let m = meta(sid);
            if let Some(sb) = step_opt {
                let show = show_step_button(m.kind, sb.dir);
                if !show {
                    node.set_hidden();
                    continue;
                }
                let val_str = settings_opt
                    .as_ref()
                    .map_or_else(String::new, |s| value_label(s, sid));
                let lbl = match sb.dir {
                    -1 => format!("{}: Previous", m.title),
                    0 if val_str.is_empty() => m.title.to_string(),
                    0 => format!("{}: {}", m.title, val_str),
                    _ => format!("{}: Next", m.title),
                };
                node.set_label(lbl);
                if matches!(m.kind, ControlKind::Toggle) && sb.dir == 0 {
                    node.set_toggled(if val_str == "On" {
                        Toggled::True
                    } else {
                        Toggled::False
                    });
                }
            } else if slider_opt.is_some() {
                if !matches!(m.kind, ControlKind::Slider | ControlKind::AudioBus) {
                    node.set_hidden();
                    continue;
                }
                node.set_label(m.title);
                if let Some((val, min, max, step)) = slider_numeric_spec(active_settings, sid) {
                    node.set_min_numeric_value(min);
                    node.set_max_numeric_value(max);
                    node.set_numeric_value(val);
                    node.set_numeric_value_step(step);
                }
                if let Some(ref ps) = settings_opt {
                    node.set_value(value_label(ps, sid));
                }
            } else if mute_opt.is_some() {
                if !matches!(m.kind, ControlKind::AudioBus) {
                    node.set_hidden();
                    continue;
                }
                node.set_label(format!("Mute {}", m.title));
                if let Some(muted) = audio_bus_muted(active_settings, sid) {
                    node.set_toggled(if muted { Toggled::True } else { Toggled::False });
                }
            } else if let Some(bb) = bind_opt {
                let show = match m.kind {
                    ControlKind::Keybind => true,
                    ControlKind::GamepadBind => bb.slot != 1,
                    _ => false,
                };
                if !show {
                    node.set_hidden();
                    continue;
                }
                let lbl = match bb.slot {
                    0 => format!("{} Primary", m.title),
                    1 => format!("{} Secondary", m.title),
                    _ => format!("Clear {}", m.title),
                };
                node.set_label(lbl);
            }
        }
    }

    if !menu_open_settings {
        return;
    }

    // 2. Responsive Layout sizing inside MenuPanel(Screen::Settings)
    let compact = viewport.x < 720.0 || viewport.y < 420.0;
    let tiny = viewport.x < 400.0 || viewport.y < 300.0;
    let hide_inspector = viewport.y < 300.0;
    let hide_legend = viewport.x < 480.0 || viewport.y < 300.0;
    let bottom = if viewport.y >= 600.0 {
        100.0
    } else if viewport.y >= 420.0 {
        40.0
    } else {
        32.0
    };
    let panel_w = (viewport.x - 24.0).clamp(288.0, 1060.0);
    let panel_h = (viewport.y - bottom - 24.0).clamp(184.0, 640.0);
    world.resource_mut::<SettingsUiState>().last_panel_size = Vec2::new(panel_w, panel_h);

    for (mut node, split_opt, insp_opt, scroll_opt, legend_opt) in world
        .query_filtered::<(
            &mut Node,
            Option<&SettingsBodySplit>,
            Option<&SettingsInspectorPane>,
            Option<&SettingsRowsViewport>,
            Option<&SettingsLegendText>,
        ), Or<(
            With<SettingsBodySplit>,
            With<SettingsInspectorPane>,
            With<SettingsRowsViewport>,
            With<SettingsLegendText>,
        )>>()
        .iter_mut(world)
    {
        if split_opt.is_some() {
            node.flex_direction = if compact {
                FlexDirection::Column
            } else {
                FlexDirection::Row
            };
        } else if insp_opt.is_some() {
            node.display = if hide_inspector {
                Display::None
            } else {
                Display::Flex
            };
            if compact {
                node.flex_basis = Val::Auto;
                node.flex_grow = 0.0;
                node.max_height = Val::Px(if tiny { 64.0 } else { 96.0 });
                node.padding = UiRect::all(Val::Px(if tiny { 4.0 } else { 6.0 }));
            } else {
                node.flex_basis = Val::Percent(36.0);
                node.flex_grow = 1.0;
                node.max_height = Val::Auto;
                node.padding = UiRect::all(Val::Px(10.0));
            }
        } else if scroll_opt.is_some() {
            node.flex_basis = if compact {
                Val::Auto
            } else {
                Val::Percent(64.0)
            };
        } else if legend_opt.is_some() {
            node.display = if hide_legend {
                Display::None
            } else {
                Display::Flex
            };
        }
    }

    for mut sp in world
        .query_filtered::<&mut ScrollPosition, With<SettingsRowsViewport>>()
        .iter_mut(world)
    {
        sp.0.y = ui.scroll_y;
    }

    // 3. Tabs highlight & compact sizing
    for (btn, int, mut node, mut bg, mut border) in world
        .query::<(
            &SettingsTabBtn,
            &Interaction,
            &mut Node,
            &mut BackgroundColor,
            &mut BorderColor,
        )>()
        .iter_mut(world)
    {
        node.height = Val::Px(if tiny { 20.0 } else { 28.0 });
        node.padding = UiRect::axes(
            Val::Px(if tiny { 4.0 } else { 8.0 }),
            Val::Px(if tiny { 1.0 } else { 3.0 }),
        );
        let active = btn.0 == ui.tab;
        bg.0 = if active {
            Color::srgb(0.10, 0.34, 0.31)
        } else if *int == Interaction::Hovered {
            Color::srgb(0.16, 0.28, 0.30)
        } else {
            ink::WELL
        };
        *border = if active {
            BorderColor::all(if high_contrast {
                Color::WHITE
            } else {
                ink::JADE
            })
        } else {
            ink::bevel(!active)
        };
    }
    for mut font in world
        .query_filtered::<&mut TextFont, With<SettingsTabBtnLabel>>()
        .iter_mut(world)
    {
        font.font_size = if tiny { 9.5 } else { 11.5 * text_scale };
    }

    // 4. Status / recovery / restart / conflict banner
    let save_err = settings_opt
        .as_ref()
        .and_then(|s| s.save_error_notice.clone());
    let is_save_err = save_err.is_some();
    let banner_msg = save_err
        .or_else(|| ui.last_conflict_notice.clone())
        .or_else(|| {
            settings_opt
                .as_ref()
                .and_then(|s| s.recovery_notice.clone())
        })
        .or_else(|| settings_opt.as_ref().and_then(|s| s.status_notice.clone()))
        .or_else(|| {
            settings_opt.as_ref().and_then(|s| {
                (s.restart_required_pending
                    || s.draft.graphics.world_scale_profile != s.launch_profile)
                    .then(|| {
                        "World Scale Profile change requires restart to take effect".to_string()
                    })
            })
        });
    for (mut node, mut txt, mut color) in world
        .query_filtered::<(&mut Node, &mut Text, &mut TextColor), With<SettingsBannerText>>()
        .iter_mut(world)
    {
        if let Some(ref msg) = banner_msg {
            node.display = Display::Flex;
            if txt.0 != *msg {
                txt.0 = msg.clone();
            }
            color.0 = if is_save_err {
                Color::srgb(0.55, 0.09, 0.06)
            } else {
                Color::srgb(0.24, 0.18, 0.08)
            };
        } else {
            node.display = Display::None;
        }
    }

    // 5. Update visible rows for active tab
    let rows = rows_for_tab(ui.tab);
    for (row, int, mut node, mut bg, mut border) in world
        .query::<(
            &SettingsRow,
            &Interaction,
            &mut Node,
            &mut BackgroundColor,
            &mut BorderColor,
        )>()
        .iter_mut(world)
    {
        let active_idx = row.0;
        let show = active_idx < rows.len();
        node.display = if show { Display::Flex } else { Display::None };
        if !show {
            continue;
        }
        let focused = ui.focus_zone == FocusZone::Rows && ui.selected_row == active_idx;
        let hovered = *int != Interaction::None;
        bg.0 = if focused {
            Color::srgb(0.14, 0.24, 0.28)
        } else if hovered {
            Color::srgb(0.11, 0.19, 0.22)
        } else {
            ink::WELL
        };
        *border = BorderColor::all(if focused {
            if high_contrast {
                Color::WHITE
            } else {
                ink::JADE
            }
        } else {
            Color::srgba(0.28, 0.40, 0.42, 0.45)
        });
    }

    for (lbl, mut text, mut font, mut color) in world
        .query::<(&SettingsRowLabel, &mut Text, &mut TextFont, &mut TextColor)>()
        .iter_mut(world)
    {
        if let Some(&sid) = rows.get(lbl.0) {
            let title = meta(sid).title;
            if text.0 != title {
                text.0 = title.to_string();
            }
            font.font_size = if tiny { 10.5 } else { 12.5 * text_scale };
            color.0 = if high_contrast {
                Color::WHITE
            } else {
                ink::PORCELAIN
            };
        }
    }

    for (badge, mut text, mut color) in world
        .query::<(&SettingsRowBadge, &mut Text, &mut TextColor)>()
        .iter_mut(world)
    {
        if let Some(&sid) = rows.get(badge.0) {
            let mode = meta(sid).apply_mode;
            let btxt = match mode {
                SettingApplyMode::RestartRequired => "[Restart]",
                SettingApplyMode::RequiresApply => "[Apply]",
                SettingApplyMode::LivePreview => "",
            };
            if text.0 != btxt {
                text.0 = btxt.to_string();
            }
            color.0 = mode.color();
        }
    }

    for (step_wrap, mut node) in world
        .query::<(&SettingsRowStepWrap, &mut Node)>()
        .iter_mut(world)
    {
        if let Some(&sid) = rows.get(step_wrap.0) {
            let show = matches!(
                meta(sid).kind,
                ControlKind::Toggle | ControlKind::Stepper | ControlKind::Action
            );
            node.display = if show { Display::Flex } else { Display::None };
        }
    }

    for (step_btn, mut node) in world
        .query::<(&SettingsRowStepBtn, &mut Node)>()
        .iter_mut(world)
    {
        if let Some(&sid) = rows.get(step_btn.index) {
            let k = meta(sid).kind;
            node.display = if show_step_button(k, step_btn.dir) {
                Display::Flex
            } else {
                Display::None
            };
        }
    }

    for (val_txt, mut text, mut color) in world
        .query::<(&SettingsRowValueText, &mut Text, &mut TextColor)>()
        .iter_mut(world)
    {
        if let Some(&sid) = rows.get(val_txt.0) {
            let lbl = settings_opt
                .as_ref()
                .map_or_else(String::new, |s| value_label(s, sid));
            if text.0 != lbl {
                text.0 = lbl.clone();
            }
            color.0 = if lbl == "On" {
                ink::JADE
            } else {
                ink::PORCELAIN
            };
        }
    }

    for (sw, mut node) in world
        .query::<(&SettingsRowSliderWrap, &mut Node)>()
        .iter_mut(world)
    {
        if let Some(&sid) = rows.get(sw.0) {
            let k = meta(sid).kind;
            node.display = if matches!(k, ControlKind::Slider | ControlKind::AudioBus) {
                Display::Flex
            } else {
                Display::None
            };
        }
    }

    for (fill, mut node) in world
        .query::<(&SettingsSliderFill, &mut Node)>()
        .iter_mut(world)
    {
        if let Some(&sid) = rows.get(fill.0) {
            let frac = slider_fraction(active_settings, sid).unwrap_or(0.0);
            node.width = Val::Percent(frac * 100.0);
        }
    }

    for (mb, mut node) in world
        .query::<(&SettingsRowMuteBtn, &mut Node)>()
        .iter_mut(world)
    {
        if let Some(&sid) = rows.get(mb.0) {
            node.display = if matches!(meta(sid).kind, ControlKind::AudioBus) {
                Display::Flex
            } else {
                Display::None
            };
        }
    }

    for (mt, mut text, mut color) in world
        .query::<(&SettingsRowMuteText, &mut Text, &mut TextColor)>()
        .iter_mut(world)
    {
        if let Some(&sid) = rows.get(mt.0) {
            let muted = audio_bus_muted(active_settings, sid).unwrap_or(false);
            let label = if muted { "Unmute" } else { "Mute" };
            if text.0 != label {
                text.0 = label.to_owned();
            }
            color.0 = if muted {
                Color::srgb(0.96, 0.50, 0.42)
            } else {
                ink::PORCELAIN
            };
        }
    }

    for (bw, mut node) in world
        .query::<(&SettingsRowBindWrap, &mut Node)>()
        .iter_mut(world)
    {
        if let Some(&sid) = rows.get(bw.0) {
            node.display = if matches!(
                meta(sid).kind,
                ControlKind::Keybind | ControlKind::GamepadBind
            ) {
                Display::Flex
            } else {
                Display::None
            };
        }
    }

    for (bb, mut node, mut border) in world
        .query::<(&SettingsRowBindBtn, &mut Node, &mut BorderColor)>()
        .iter_mut(world)
    {
        if let Some(&sid) = rows.get(bb.index) {
            let m = meta(sid);
            let show = match m.kind {
                ControlKind::Keybind => true,
                ControlKind::GamepadBind => bb.slot != 1,
                _ => false,
            };
            node.display = if show { Display::Flex } else { Display::None };
            let sub_focused = ui.focus_zone == FocusZone::Rows
                && ui.selected_row == bb.index
                && ((m.kind == ControlKind::Keybind && ui.sub_slot == bb.slot)
                    || (m.kind == ControlKind::GamepadBind
                        && ((bb.slot == 0 && ui.sub_slot != 2)
                            || (bb.slot == 2 && ui.sub_slot == 2))));
            *border = if sub_focused {
                BorderColor::all(ink::JADE)
            } else {
                ink::bevel(true)
            };
        }
    }

    let prompt_style = settings_opt.as_ref().map_or(
        ControllerPromptStyle::Xbox,
        PlayerSettingsState::effective_prompt_style,
    );
    for (bt, mut text) in world
        .query::<(&SettingsRowBindText, &mut Text)>()
        .iter_mut(world)
    {
        if let Some(&sid) = rows.get(bt.index) {
            let next = match sid {
                SettingId::Keybind(act) => {
                    let s = active_settings.kbm.slot_for(act);
                    match bt.slot {
                        0 => s.primary.map_or("-", |k| k.label()).to_string(),
                        1 => s.secondary.map_or("-", |k| k.label()).to_string(),
                        _ => "Clr".to_string(),
                    }
                }
                SettingId::PadBind(act) => {
                    if bt.slot == 0 {
                        active_settings
                            .controller
                            .button_for(act)
                            .map_or("-", |b| b.label_for(prompt_style))
                            .to_string()
                    } else {
                        "Clr".to_string()
                    }
                }
                _ => String::new(),
            };
            if text.0 != next {
                text.0 = next;
            }
        }
    }

    // 6. Descriptions + Impact + Calibration Swatches
    let inspect_idx = ui.hovered_row.unwrap_or(ui.selected_row);
    let inspect_id = rows
        .get(inspect_idx)
        .copied()
        .unwrap_or(SettingId::DisplayMode);
    let inspect_meta = meta(inspect_id);

    for (mut t, mut font) in world
        .query_filtered::<(&mut Text, &mut TextFont), With<SettingsInspectorTitle>>()
        .iter_mut(world)
    {
        let label = format!(
            "{}  [{}]",
            inspect_meta.title,
            inspect_meta.apply_mode.label()
        );
        if t.0 != label {
            t.0 = label;
        }
        font.font_size = if tiny { 11.0 } else { 13.5 * text_scale };
    }
    for (mut t, mut c) in world
        .query_filtered::<(&mut Text, &mut TextColor), With<SettingsInspectorImpact>>()
        .iter_mut(world)
    {
        let next = format!(
            "Impact — GPU: {} | CPU: {} | VRAM: {}",
            inspect_meta.gpu.short(),
            inspect_meta.cpu.short(),
            inspect_meta.vram.short(),
        );
        if t.0 != next {
            t.0 = next;
        }
        c.0 = inspect_meta.apply_mode.color();
    }
    for (mut t, mut font) in world
        .query_filtered::<(&mut Text, &mut TextFont), With<SettingsInspectorDesc>>()
        .iter_mut(world)
    {
        if t.0 != inspect_meta.description {
            t.0 = inspect_meta.description.to_string();
        }
        font.font_size = if tiny { 9.5 } else { 11.5 * text_scale };
    }

    let bright_offset =
        ((f32::from(active_settings.display.brightness_percent) - 50.0) / 50.0) * 0.14;
    for (swatch, mut bg) in world
        .query::<(&SettingsCalibSwatch, &mut BackgroundColor)>()
        .iter_mut(world)
    {
        let base = [0.06_f32, 0.42, 0.86][swatch.0.min(2)];
        let l = (base + bright_offset).clamp(0.01, 0.99);
        bg.0 = Color::srgb(l, l, l);
    }

    let base_palette: [[f32; 3]; 4] = [
        [0.92, 0.28, 0.24],
        [0.32, 0.80, 0.48],
        [0.30, 0.72, 0.92],
        [0.96, 0.76, 0.28],
    ];
    for (swatch, mut bg) in world
        .query::<(&SettingsCbSwatch, &mut BackgroundColor)>()
        .iter_mut(world)
    {
        let shifted = transform_color_rgb(base_palette[swatch.0.min(3)], cb_mode, cb_amt);
        bg.0 = Color::srgb(shifted[0], shifted[1], shifted[2]);
    }

    let sub_rgb = transform_color_rgb(
        active_settings.interface.subtitle_text_color.rgb(),
        cb_mode,
        cb_amt,
    );
    let sub_alpha = f32::from(active_settings.interface.subtitle_bg_opacity_percent) / 100.0;
    for mut bg in world
        .query_filtered::<&mut BackgroundColor, With<SettingsSubPreviewBox>>()
        .iter_mut(world)
    {
        bg.0 = Color::srgba(
            0.05,
            0.08,
            0.07,
            if high_contrast {
                sub_alpha.max(0.85)
            } else {
                sub_alpha
            },
        );
    }
    for (mut text, mut font, mut color) in world
        .query_filtered::<(&mut Text, &mut TextFont, &mut TextColor), With<SettingsSubPreviewText>>(
        )
        .iter_mut(world)
    {
        let prefix = if active_settings.interface.subtitle_speaker_names {
            "Pip: "
        } else {
            ""
        };
        let next = match active_settings.interface.subtitles_mode {
            SubtitlesMode::Off => "(Subtitles Off)".to_string(),
            SubtitlesMode::SpeechOnly => format!("{prefix}\"chirp-warm\""),
            SubtitlesMode::FullWithTranslation => {
                format!("{prefix}\"chirp-warm\" — \"Looking for berries.\"")
            }
        };
        if text.0 != next {
            text.0 = next;
        }
        font.font_size =
            (active_settings.interface.subtitle_text_size.font_px() * 0.68).clamp(10.0, 18.0);
        color.0 = if high_contrast {
            Color::WHITE
        } else {
            Color::srgb(sub_rgb[0], sub_rgb[1], sub_rgb[2])
        };
    }

    for mut hw in world
        .query_filtered::<&mut Text, With<SettingsInspectorHardware>>()
        .iter_mut(world)
    {
        let gpu = settings_opt
            .as_ref()
            .and_then(|s| s.adapter_name.as_deref())
            .unwrap_or("Detected GPU");
        let api = settings_opt.as_ref().and_then(|s| s.backend_api.as_deref());
        let mon_cnt = settings_opt.as_ref().map_or(0, |s| s.monitors.len());
        let next = match api {
            Some(backend) if !backend.is_empty() => {
                format!("Adapter: {gpu} ({backend}) | Monitors: {mon_cnt}")
            }
            _ => format!("Adapter: {gpu} | Monitors: {mon_cnt}"),
        };
        if hw.0 != next {
            hw.0 = next;
        }
    }

    // 7. Footer styling + Input Legend
    let dirty = settings_opt
        .as_ref()
        .is_some_and(PlayerSettingsState::is_dirty);
    let active_pad = settings_opt
        .as_ref()
        .is_some_and(|s| s.active_input == ActiveInputKind::Gamepad);
    for mut leg in world
        .query_filtered::<&mut Text, With<SettingsLegendText>>()
        .iter_mut(world)
    {
        let next = if active_pad {
            PadShortcuts::new(Some(&active_settings.controller)).legend(prompt_style)
        } else if tiny {
            "Q/E Tabs | Enter Act | Esc Back".to_string()
        } else {
            "Q/E Tabs | Arrows/WASD Nav & Adjust | Enter Select | Esc Back".to_string()
        };
        if leg.0 != next {
            leg.0 = next;
        }
    }

    for (fbtn, int, mut node, mut bg, mut border) in world
        .query::<(
            &SettingsFooterBtn,
            &Interaction,
            &mut Node,
            &mut BackgroundColor,
            &mut BorderColor,
        )>()
        .iter_mut(world)
    {
        node.height = Val::Px(if tiny { 22.0 } else { 32.0 });
        node.padding = UiRect::axes(
            Val::Px(if tiny { 5.0 } else { 8.0 }),
            Val::Px(if tiny { 1.0 } else { 3.0 }),
        );
        let focused = ui.focus_zone == FocusZone::Footer && ui.selected_footer == fbtn.1;
        bg.0 = if fbtn.0 == FooterAction::Apply && dirty {
            Color::srgb(0.18, 0.42, 0.36)
        } else if *int == Interaction::Hovered || focused {
            Color::srgb(0.16, 0.27, 0.30)
        } else {
            ink::WELL
        };
        *border = BorderColor::all(if focused {
            if high_contrast {
                Color::WHITE
            } else {
                ink::JADE
            }
        } else {
            Color::srgb(0.32, 0.46, 0.46)
        });
    }
    for (lbl, mut text, mut font) in world
        .query::<(&SettingsFooterBtnLabel, &mut Text, &mut TextFont)>()
        .iter_mut(world)
    {
        let next = match lbl.0 {
            FooterAction::Apply => {
                if dirty {
                    "Apply*"
                } else {
                    "Apply"
                }
            }
            FooterAction::ResetTab => "Reset Tab",
            FooterAction::ResetAll => "Reset All",
            FooterAction::Back => "Back",
        };
        if text.0 != next {
            text.0 = next.to_string();
        }
        font.font_size = if tiny { 10.0 } else { 12.5 * text_scale };
    }

    // 8. Sub-modal synchronization
    for mut node in world
        .query_filtered::<&mut Node, With<SettingsModalOverlay>>()
        .iter_mut(world)
    {
        node.display = if ui.active_modal.is_some() {
            Display::Flex
        } else {
            Display::None
        };
    }
    if let Some(modal) = ui.active_modal {
        let (title, body, labels, selected) = modal_view(modal, ui.tab, settings_opt.as_ref());
        for mut t in world
            .query_filtered::<&mut Text, With<SettingsModalTitle>>()
            .iter_mut(world)
        {
            if t.0 != title {
                t.0 = title.to_string();
            }
        }
        for mut t in world
            .query_filtered::<&mut Text, With<SettingsModalBody>>()
            .iter_mut(world)
        {
            if t.0 != body {
                t.0 = body.clone();
            }
        }
        for (b, mut node, mut bg, mut border) in world
            .query::<(
                &SettingsModalBtn,
                &mut Node,
                &mut BackgroundColor,
                &mut BorderColor,
            )>()
            .iter_mut(world)
        {
            let opt = labels.get(b.0).copied().flatten();
            node.display = if opt.is_some() {
                Display::Flex
            } else {
                Display::None
            };
            bg.0 = if b.0 == selected {
                Color::srgb(0.18, 0.36, 0.36)
            } else {
                ink::WELL
            };
            *border = BorderColor::all(if b.0 == selected {
                ink::JADE
            } else {
                Color::srgb(0.35, 0.45, 0.45)
            });
        }
        for (bl, mut t) in world
            .query::<(&SettingsModalBtnLabel, &mut Text)>()
            .iter_mut(world)
        {
            if let Some(lbl) = labels.get(bl.0).copied().flatten() {
                if t.0 != lbl {
                    t.0 = lbl.to_string();
                }
            }
        }
    }

    let focus_target = if modal_active {
        let modal_selected = modal_info.as_ref().map_or(0, |info| info.3);
        world
            .query::<(Entity, &SettingsModalBtn)>()
            .iter(world)
            .find_map(|(e, b)| (b.0 == modal_selected).then_some(e))
            .or_else(|| {
                world
                    .query_filtered::<Entity, With<SettingsModalBox>>()
                    .iter(world)
                    .next()
            })
    } else if ui.focus_zone == FocusZone::Footer {
        world
            .query::<(Entity, &SettingsFooterBtn)>()
            .iter(world)
            .find_map(|(e, f)| (f.1 == ui.selected_footer).then_some(e))
    } else {
        match rows.get(ui.selected_row).map(|&sid| meta(sid).kind) {
            Some(ControlKind::Keybind) => world
                .query::<(Entity, &SettingsRowBindBtn)>()
                .iter(world)
                .find_map(|(e, b)| {
                    (b.index == ui.selected_row && b.slot == ui.sub_slot).then_some(e)
                }),
            Some(ControlKind::GamepadBind) => {
                let target_slot = if ui.sub_slot == 2 { 2 } else { 0 };
                world
                    .query::<(Entity, &SettingsRowBindBtn)>()
                    .iter(world)
                    .find_map(|(e, b)| {
                        (b.index == ui.selected_row && b.slot == target_slot).then_some(e)
                    })
            }
            Some(ControlKind::Slider | ControlKind::AudioBus) => world
                .query::<(Entity, &SettingsSliderTrack)>()
                .iter(world)
                .find_map(|(e, s)| (s.0 == ui.selected_row).then_some(e)),
            Some(ControlKind::Stepper | ControlKind::Toggle | ControlKind::Action) => world
                .query::<(Entity, &SettingsRowStepBtn)>()
                .iter(world)
                .find_map(|(e, s)| (s.index == ui.selected_row && s.dir == 0).then_some(e)),
            None => None,
        }
    };
    world.init_resource::<InputFocus>();
    let mut input_focus = world.resource_mut::<InputFocus>();
    if input_focus.0 != focus_target {
        input_focus.0 = focus_target;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::player_settings::{BindableGamepadButton, BindableKey};
    use crate::production_voxel_renderer::menu::{
        apply_layout, handle_input as menu_handle_input, spawn_ui, MenuPanel, MenuRoot,
    };
    use crate::production_voxel_renderer::settings_runtime::PendingDisplayRevert;
    use bevy::camera::{ComputedCameraValues, RenderTargetInfo, Viewport};
    use bevy::input::gamepad::GamepadButton;
    use bevy::input::keyboard::Key;
    use bevy::ui::{
        ui_layout_system, ui_surface::UiSurface, update::propagate_ui_target_cameras,
        ComputedUiRenderTargetInfo, ComputedUiTargetCamera, UiScale,
    };
    use bevy::window::PrimaryWindow;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEST_ID: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(name: &str) -> PathBuf {
        let id = NEXT_TEST_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "alife-settings-ui-{name}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn test_settings_state(dir: &std::path::Path) -> PlayerSettingsState {
        let path = dir.join("config").join("player_settings.json");
        let mut s = PlayerSettingsState {
            path,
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
            monitors: vec![DetectedMonitorInfo {
                entity: Entity::PLACEHOLDER,
                name: "Primary Test Monitor".to_string(),
                is_primary: true,
                physical_position: IVec2::ZERO,
                physical_size: UVec2::new(1920, 1080),
                native_refresh_hz: Some(144),
                video_modes: vec![(1280, 720, 60), (1920, 1080, 144), (2560, 1440, 144)],
                raw_video_modes: Vec::new(),
            }],
            detected_monitors_validated: true,
            dirty_display_apply: false,
            dirty_graphics_apply: false,
            auto_save_elapsed_secs: 0.0,
            record_performance: false,
            dry_run: false,
            adapter_name: Some("Test GPU".to_string()),
            backend_api: Some("Vulkan".to_string()),
            test_rumble_requested: false,
        };
        s.applied.display.resolution = (1920, 1080);
        s.draft = s.applied.clone();
        s
    }

    fn settings_test_app(dir: &std::path::Path) -> App {
        let mut app = App::new();
        app.add_plugins(bevy::input::InputPlugin);
        app.init_resource::<Time>()
            .init_resource::<Assets<Image>>()
            .init_resource::<Messages<ActionRequest>>()
            .init_resource::<AudioEventQueue>();
        app.world_mut().spawn((Window::default(), PrimaryWindow));
        spawn_ui(app.world_mut());
        let mut menu = MenuState::default();
        menu.open_for_settings_test();
        app.insert_resource(menu);
        app.insert_resource(test_settings_state(dir));
        let ui = SettingsUiState {
            release_gate: false,
            ..SettingsUiState::default()
        };
        app.insert_resource(ui);
        app
    }

    fn step_settings_ui(app: &mut App) {
        let size = Vec2::new(1280.0, 720.0);
        menu_handle_input(app.world_mut());
        apply_layout(app.world_mut(), size);
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn tv_safe_area_keeps_the_speech_box_above_the_dock() {
        let mut world = World::new();
        let mut settings = test_settings_state(std::path::Path::new("."));
        settings.draft.display.safe_area_percent = 85;
        world.insert_resource(settings);
        let size = Vec2::new(1280., 720.);
        let top = crate::production_voxel_renderer::care_dock::occupied_top(&mut world, size);
        let bottom =
            crate::production_conversation_lineage_ui::speech_composer_bottom(&world, size);
        assert!((top - 600.).abs() < 0.01);
        assert!((top - (size.y - bottom) - 8.).abs() < 0.01);
    }

    #[test]
    fn closed_menu_stays_idle_until_resize_or_reopen() {
        use crate::production_voxel_renderer::menu::adapt_layout;
        let dir = temp_dir("closed_layout");
        let mut app = settings_test_app(&dir);
        let world = app.world_mut();
        let panel = world
            .query::<(Entity, &MenuPanel)>()
            .iter(world)
            .find(|(_, panel)| panel.0 == Screen::Settings)
            .unwrap()
            .0;
        let mut controls = world.query_filtered::<&AccessibilityNode, With<SettingsAccessNode>>();
        world.run_system_cached(adapt_layout).unwrap();
        assert!(controls.iter(world).any(|a| !a.is_hidden()));
        world.resource_mut::<MenuState>().screen = Screen::Closed;
        world.run_system_cached(adapt_layout).unwrap();
        assert!(controls.iter(world).all(|a| a.is_hidden()));
        world.clear_trackers();
        world.run_system_cached(adapt_layout).unwrap();
        assert!(!world.entity(panel).get_ref::<Node>().unwrap().is_changed());
        world
            .query::<&mut Window>()
            .single_mut(world)
            .unwrap()
            .resolution
            .set(680., 420.);
        world.run_system_cached(adapt_layout).unwrap();
        assert_eq!(world.get::<Node>(panel).unwrap().width, Val::Px(656.));
        world.resource_mut::<MenuState>().screen = Screen::Settings;
        world.run_system_cached(adapt_layout).unwrap();
        assert!(controls.iter(world).any(|a| !a.is_hidden()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stable_menu_layout_keeps_focus_and_only_reacts_to_visible_changes() {
        use crate::production_voxel_renderer::menu::adapt_layout;
        let dir = temp_dir("open_layout");
        let mut app = settings_test_app(&dir);
        let w = app.world_mut();
        let layout = |world: &mut World| world.run_system_cached(adapt_layout).unwrap();
        let mut changed = w.query_filtered::<Entity, Changed<Node>>();
        layout(w);
        let first = w.resource::<InputFocus>().0.unwrap();
        w.clear_trackers();
        {
            let mut ui = w.resource_mut::<SettingsUiState>();
            ui.last_cursor = Some(Vec2::new(400., 200.));
            ui.gp_repeat_timer = 0.1;
        }
        layout(w);
        assert_eq!(changed.iter(w).count(), 0, "unchanged Settings layout");
        w.resource_mut::<SettingsUiState>().selected_row = 1;
        layout(w);
        assert_ne!(w.resource::<InputFocus>().0.unwrap(), first);
        w.resource_mut::<MenuState>().screen = Screen::Main;
        layout(w);
        let main = w.resource::<InputFocus>().0.unwrap();
        w.clear_trackers();
        w.resource_mut::<MenuState>().selected = 1;
        layout(w);
        assert_ne!(w.resource::<InputFocus>().0.unwrap(), main);
        assert_eq!(
            changed.iter(w).count(),
            0,
            "focus should not reflow the menu"
        );
        w.query::<&mut Window>()
            .single_mut(w)
            .unwrap()
            .resolution
            .set(680., 420.);
        layout(w);
        assert!(changed.iter(w).count() > 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn exclusive_choices_track_supported_pairs_without_limiting_windowed_or_unknown_displays() {
        let mut ps = test_settings_state(std::path::Path::new("."));
        let exclusive = DisplayMode::ExclusiveFullscreen;
        let mon = ps.draft_selected_monitor();
        let custom = (1600, 900);
        assert_eq!(
            resolution_choices(mon, custom, exclusive),
            vec![(1280, 720), (1920, 1080)]
        );
        assert_eq!(
            refresh_choices(mon, (1280, 720), Some(144), exclusive),
            vec![None, Some(60)]
        );
        assert_eq!(
            refresh_choices(mon, custom, Some(144), exclusive),
            vec![None]
        );
        assert!(resolution_choices(mon, custom, DisplayMode::Windowed).contains(&custom));
        assert!(resolution_choices(None, custom, exclusive).contains(&custom));
        let mut ui = SettingsUiState::default();
        ps.draft.display.resolution = custom;
        ps.draft.display.refresh_rate_hz = Some(60);
        adjust_setting(&mut ps, &mut ui, SettingId::DisplayMode, -1, &mut None);
        assert_eq!(ps.draft.display.display_mode, exclusive);
        assert_eq!(ps.draft.display.resolution, (1920, 1080));
        assert_eq!(ps.draft.display.refresh_rate_hz, None);
        adjust_setting(&mut ps, &mut ui, SettingId::RefreshRate, 1, &mut None);
        assert_eq!(ps.draft.display.refresh_rate_hz, Some(144));
        adjust_setting(&mut ps, &mut ui, SettingId::Resolution, 1, &mut None);
        assert_eq!(ps.draft.display.resolution, (1280, 720));
        assert_eq!(ps.draft.display.refresh_rate_hz, None);
        ps.monitors[0].video_modes.clear();
        assert!(
            resolution_choices(ps.draft_selected_monitor(), custom, exclusive).contains(&custom)
        );
    }

    #[test]
    fn every_setting_routes_to_a_value_binding_or_test_and_discards_cleanly() {
        let dir = temp_dir("settings-matrix");
        let mut ps = test_settings_state(&dir);
        for tab in SettingsTab::ALL {
            for id in rows_for_tab(tab) {
                let mut ui = SettingsUiState { tab, ..default() };
                let mut audio = Some(AudioEventQueue::default());
                let before = value_label(&ps, id);
                adjust_setting(&mut ps, &mut ui, id, 1, &mut audio);
                match id {
                    SettingId::TestAudio => assert!(matches!(
                        audio.as_ref().unwrap().pending.last(),
                        Some(AudioCue::TestTone)
                    )),
                    SettingId::PadTestVibration => {
                        assert!(std::mem::take(&mut ps.test_rumble_requested))
                    }
                    SettingId::Keybind(a) => assert_eq!(
                        ui.active_modal,
                        Some(SettingsModal::CaptureKey {
                            action: a,
                            slot: BindingSlotIndex::Primary
                        })
                    ),
                    SettingId::PadBind(a) => assert_eq!(
                        ui.active_modal,
                        Some(SettingsModal::CaptureGamepad { action: a })
                    ),
                    _ => {
                        if before == value_label(&ps, id) {
                            adjust_setting(&mut ps, &mut ui, id, -1, &mut audio);
                        }
                        assert_ne!(before, value_label(&ps, id), "{id:?}");
                        assert!(ps.is_dirty(), "{id:?}");
                        if matches!(meta(id).kind, ControlKind::Slider | ControlKind::AudioBus) {
                            for end in [0., 1.] {
                                apply_slider_fraction(&mut ps.draft, id, end);
                                assert_eq!(slider_fraction(&ps.draft, id), Some(end), "{id:?}");
                            }
                        }
                    }
                }
                ps.discard_draft();
                assert_eq!(before, value_label(&ps, id), "{id:?}");
                assert!(!ps.is_dirty());
            }
        }
    }

    #[test]
    fn mouse_reaches_every_tab_and_drags_audio_from_real_layout_coordinates() {
        let mut app = super::super::load_tests::accessible_input::cpu_ui_app();
        app.insert_resource(test_settings_state(&temp_dir("mouse-layout")));
        app.world_mut()
            .resource_mut::<MenuState>()
            .open_for_settings_test();
        app.update();
        app.update();
        let release_left = |app: &mut App| {
            // The CPU fixture has no InputPlugin. Supply the release edge that
            // ui_focus_system uses to clear a button's pressed state.
            let mut mouse = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            mouse.clear();
            mouse.release(MouseButton::Left);
            app.update();
            app.world_mut()
                .resource_mut::<ButtonInput<MouseButton>>()
                .clear();
        };
        let point_at = |app: &mut App, entity: Entity, fraction: f32| {
            let world = app.world_mut();
            let center = world.get::<UiGlobalTransform>(entity).unwrap().translation;
            let width = world.get::<ComputedNode>(entity).unwrap().size().x;
            assert!(width > 0.);
            let position = center + Vec2::X * width * (fraction - 0.5);
            world
                .query_filtered::<&mut Window, With<PrimaryWindow>>()
                .single_mut(world)
                .unwrap()
                .set_cursor_position(Some(position));
            app.update();
        };
        for tab in SettingsTab::ALL.into_iter().chain([SettingsTab::Audio]) {
            let world = app.world_mut();
            let entity = world
                .query::<(Entity, &SettingsTabBtn)>()
                .iter(world)
                .find(|(_, b)| b.0 == tab)
                .unwrap()
                .0;
            point_at(&mut app, entity, 0.5);
            assert_eq!(
                app.world().get::<Interaction>(entity),
                Some(&Interaction::Hovered),
                "{tab:?}"
            );
            app.world_mut()
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(MouseButton::Left);
            app.update();
            assert_eq!(app.world().resource::<SettingsUiState>().tab, tab);
            release_left(&mut app);
        }
        let world = app.world_mut();
        let track = world
            .query::<(Entity, &SettingsSliderTrack)>()
            .iter(world)
            .find(|(_, t)| t.0 == 0)
            .unwrap()
            .0;
        point_at(&mut app, track, 0.25);
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        app.update();
        let volume = |app: &App| {
            app.world()
                .resource::<PlayerSettingsState>()
                .draft
                .audio
                .master_volume
        };
        assert!(volume(&app).abs_diff(25) <= 1);
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .clear();
        point_at(&mut app, track, 0.75);
        assert!(volume(&app).abs_diff(75) <= 1);
        release_left(&mut app);
        point_at(&mut app, track, 0.5);
        assert!(volume(&app).abs_diff(75) <= 1);
    }

    fn primary_window(app: &mut App) -> Entity {
        let w = app.world_mut();
        w.query_filtered::<Entity, With<PrimaryWindow>>()
            .single(w)
            .unwrap()
    }

    #[test]
    fn changing_tabs_does_not_edit_a_row_from_the_previous_tab() {
        let dir = temp_dir("tab-switch-input");
        for accessible in [false, true] {
            let mut app = settings_test_app(&dir);
            step_settings_ui(&mut app);
            let w = app.world_mut();
            let tab = w
                .query::<(Entity, &SettingsTabBtn)>()
                .iter(w)
                .find(|(_, b)| b.0 == SettingsTab::Audio)
                .unwrap()
                .0;
            let before = w.resource::<PlayerSettingsState>().draft.clone();
            if accessible {
                let old_button = w
                    .query::<(Entity, &SettingsRowStepBtn)>()
                    .iter(w)
                    .find(|(_, b)| b.index == 0 && b.dir == 0)
                    .unwrap()
                    .0;
                for target in [tab, old_button] {
                    w.write_message(ActionRequest(accesskit::ActionRequest {
                        action: AccessibleAction::Click,
                        target: accesskit::NodeId(target.to_bits()),
                        data: None,
                    }));
                }
            } else {
                w.entity_mut(tab).insert(Interaction::Pressed);
                w.resource_mut::<ButtonInput<MouseButton>>()
                    .press(MouseButton::Left);
                w.resource_mut::<ButtonInput<KeyCode>>()
                    .press(KeyCode::ArrowRight);
            }
            step_settings_ui(&mut app);
            assert_eq!(
                app.world().resource::<SettingsUiState>().tab,
                SettingsTab::Audio
            );
            assert_eq!(app.world().resource::<PlayerSettingsState>().draft, before);
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn unrelated_press_keeps_manual_scroll_until_navigation_resumes() {
        let mut app = super::super::load_tests::accessible_input::cpu_ui_app();
        let dir = temp_dir("scroll-unbound");
        app.insert_resource(test_settings_state(&dir));
        app.world_mut()
            .resource_mut::<MenuState>()
            .open_for_settings_test();
        app.update();
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .select_tab(SettingsTab::Keyboard);
        app.update();
        app.update();
        app.world_mut().resource_mut::<SettingsUiState>().scroll_y = 390.;
        app.update();
        app.update();
        let scroll = |app: &App| app.world().resource::<SettingsUiState>().scroll_y;
        let before = scroll(&app);
        assert!(before > 300.);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyJ);
        app.update();
        assert_eq!(scroll(&app), before);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::ArrowDown);
        app.update();
        assert!(scroll(&app) < before);
        assert_eq!(app.world().resource::<SettingsUiState>().selected_row, 1);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn hatch_limit_supports_pause_and_single_creature_steps() {
        let mut settings = PlayerSettings::default();
        let id = SettingId::IslandHatchLimit;
        assert_eq!(settings.gameplay.island_hatch_limit, 24);
        apply_slider_numeric_value(&mut settings, id, 0.0);
        assert_eq!(slider_fraction(&settings, id), Some(0.0));
        apply_slider_numeric_value(&mut settings, id, 25.0);
        assert_eq!(settings.gameplay.island_hatch_limit, 25);
        apply_slider_fraction(&mut settings, id, 1.0);
        assert_eq!(settings.gameplay.island_hatch_limit, MAX_ISLAND_HATCH_LIMIT);
    }

    #[test]
    fn slider_finishes_at_release_and_accepts_a_tap_within_one_frame() {
        let mut app = super::super::load_tests::accessible_input::cpu_ui_app();
        let dir = temp_dir("slider-release");
        app.insert_resource(test_settings_state(&dir));
        app.world_mut()
            .resource_mut::<MenuState>()
            .open_for_settings_test();
        app.update();
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .select_tab(SettingsTab::Audio);
        app.update();
        app.update();
        let window = primary_window(&mut app);
        let w = app.world_mut();
        let track = w
            .query::<(Entity, &SettingsSliderTrack)>()
            .iter(w)
            .find(|(_, t)| t.0 == 0)
            .unwrap()
            .0;
        let center = w.get::<UiGlobalTransform>(track).unwrap().translation;
        let width = w.get::<ComputedNode>(track).unwrap().size().x;
        assert!(width > 0.);
        let sample = |app: &mut App, fraction: f32, press: bool, release: bool| {
            let w = app.world_mut();
            assert_eq!(
                w.get::<UiGlobalTransform>(track).unwrap().translation,
                center
            );
            assert_eq!(w.get::<ComputedNode>(track).unwrap().size().x, width);
            w.get_mut::<Window>(window)
                .unwrap()
                .set_cursor_position(Some(center + Vec2::X * width * (fraction - 0.5)));
            let mut mouse = w.resource_mut::<ButtonInput<MouseButton>>();
            mouse.clear();
            if press {
                mouse.press(MouseButton::Left);
            }
            if release {
                mouse.release(MouseButton::Left);
            }
            app.update();
            app.world()
                .resource::<PlayerSettingsState>()
                .draft
                .audio
                .master_volume
        };
        sample(&mut app, 0.2, false, false);
        assert!(sample(&mut app, 0.2, true, false).abs_diff(20) <= 1);
        assert_eq!(
            app.world().resource::<SettingsUiState>().dragging_slider,
            Some(SettingId::MasterVolume)
        );
        let released = sample(&mut app, 0.8, false, true);
        assert!(
            released.abs_diff(80) <= 1,
            "release at 80% yielded {released}%"
        );
        sample(&mut app, 0.4, false, false);
        let tapped = sample(&mut app, 0.4, true, true);
        assert!(tapped.abs_diff(40) <= 1, "tap at 40% yielded {tapped}%");
        assert_eq!(
            app.world().resource::<SettingsUiState>().dragging_slider,
            None
        );
        assert!(sample(&mut app, 0.9, false, false).abs_diff(40) <= 1);
        let w = app.world_mut();
        let mute = w
            .query::<(Entity, &SettingsRowMuteBtn)>()
            .iter(w)
            .find(|(_, b)| b.0 == 0)
            .unwrap()
            .0;
        let button = w.get::<UiGlobalTransform>(mute).unwrap().translation;
        w.get_mut::<Window>(window)
            .unwrap()
            .set_cursor_position(Some(button));
        for muted in [true, false] {
            app.update();
            let mut mouse = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            mouse.press(MouseButton::Left);
            mouse.release(MouseButton::Left);
            app.update();
            app.world_mut()
                .resource_mut::<ButtonInput<MouseButton>>()
                .clear();
            let audio = &app.world().resource::<PlayerSettingsState>().draft.audio;
            assert_eq!(audio.master_muted, muted);
            assert_eq!(audio.master_volume, tapped);
            assert_eq!(
                app.world()
                    .get::<UiGlobalTransform>(track)
                    .unwrap()
                    .translation,
                center
            );
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn unfocused_settings_discard_pending_confirm_and_accessibility_clicks() {
        let dir = temp_dir("inactive-confirm");
        let mut app = settings_test_app(&dir);
        let window = primary_window(&mut app);
        let w = app.world_mut();
        w.resource_mut::<PlayerSettingsState>()
            .draft
            .audio
            .master_volume = 17;
        let modal = SettingsModal::ConfirmResetAll { selected: 0 };
        w.resource_mut::<SettingsUiState>().active_modal = Some(modal);
        let confirm = w
            .query::<(Entity, &SettingsModalBtn)>()
            .iter(w)
            .find(|(_, b)| b.0 == 0)
            .unwrap()
            .0;
        w.get_mut::<Window>(window).unwrap().focused = false;
        w.write_message(KeyboardInput {
            key_code: KeyCode::Enter,
            logical_key: Key::Enter,
            state: ButtonState::Pressed,
            repeat: false,
            text: None,
            window,
        });
        w.write_message(ActionRequest(accesskit::ActionRequest {
            action: AccessibleAction::Click,
            target: accesskit::NodeId(confirm.to_bits()),
            data: None,
        }));
        step_settings_ui(&mut app);
        app.world_mut().get_mut::<Window>(window).unwrap().focused = true;
        step_settings_ui(&mut app);
        assert_eq!(
            app.world().resource::<SettingsUiState>().active_modal,
            Some(modal)
        );
        assert_eq!(
            app.world()
                .resource::<PlayerSettingsState>()
                .draft
                .audio
                .master_volume,
            17
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn foreign_window_events_and_held_space_cannot_scroll_or_confirm() {
        let dir = temp_dir("foreign-input");
        let mut app = settings_test_app(&dir);
        let primary = primary_window(&mut app);
        let w = app.world_mut();
        let other = w.spawn(Window::default()).id();
        let original = w.resource::<PlayerSettingsState>().draft.display.clone();
        w.write_message(MouseWheel {
            unit: bevy::input::mouse::MouseScrollUnit::Line,
            x: 0.,
            y: -3.,
            window: other,
        });
        for (window, repeat) in [(other, false), (primary, true)] {
            w.write_message(KeyboardInput {
                key_code: KeyCode::Space,
                logical_key: Key::Space,
                state: ButtonState::Pressed,
                repeat,
                text: None,
                window,
            });
        }
        w.resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Space);
        step_settings_ui(&mut app);
        assert_eq!(app.world().resource::<SettingsUiState>().scroll_y, 0.);
        assert_eq!(
            app.world().resource::<PlayerSettingsState>().draft.display,
            original
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn changing_modal_selection_cannot_confirm_it_in_the_same_frame() {
        let dir = temp_dir("selection-before-confirm");
        for controller in [false, true] {
            let mut app = settings_test_app(&dir);
            let w = app.world_mut();
            let mut settings = w.resource_mut::<PlayerSettingsState>();
            settings.draft.display.resolution = (1280, 720);
            assert!(settings.apply_draft().unwrap());
            w.resource_mut::<SettingsUiState>().active_modal =
                Some(SettingsModal::DisplayRevertConfirm { selected: 1 });
            if controller {
                let mut pad = Gamepad::default();
                pad.digital_mut().press(GamepadButton::DPadLeft);
                pad.digital_mut().press(GamepadButton::South);
                w.spawn(pad);
            } else {
                let mut keys = w.resource_mut::<ButtonInput<KeyCode>>();
                keys.press(KeyCode::ArrowLeft);
                keys.press(KeyCode::Enter);
            }
            step_settings_ui(&mut app);
            assert_eq!(
                app.world().resource::<SettingsUiState>().active_modal,
                Some(SettingsModal::DisplayRevertConfirm { selected: 0 })
            );
            assert!(app
                .world()
                .resource::<PlayerSettingsState>()
                .pending_display_revert
                .is_some());
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn accessible_cancel_beats_pointer_and_accessible_reset_in_any_order() {
        let dir = temp_dir("cancel-reset-batch");
        for order in [[0, 1], [1, 0]] {
            let mut app = settings_test_app(&dir);
            let w = app.world_mut();
            w.resource_mut::<PlayerSettingsState>()
                .draft
                .audio
                .master_volume = 17;
            w.resource_mut::<SettingsUiState>().active_modal =
                Some(SettingsModal::ConfirmResetAll { selected: 0 });
            for idx in order {
                let id = w
                    .query::<(Entity, &SettingsModalBtn)>()
                    .iter(w)
                    .find(|(_, b)| b.0 == idx)
                    .unwrap()
                    .0;
                if idx == 0 {
                    w.entity_mut(id).insert(Interaction::Pressed);
                    w.resource_mut::<ButtonInput<MouseButton>>()
                        .press(MouseButton::Left);
                }
                w.write_message(ActionRequest(accesskit::ActionRequest {
                    action: AccessibleAction::Click,
                    target: accesskit::NodeId(id.to_bits()),
                    data: None,
                }));
            }
            step_settings_ui(&mut app);
            assert_eq!(app.world().resource::<SettingsUiState>().active_modal, None);
            assert_eq!(
                app.world()
                    .resource::<PlayerSettingsState>()
                    .draft
                    .audio
                    .master_volume,
                17
            );
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn escape_wins_over_simultaneous_reset_click_and_confirm_key() {
        let dir = temp_dir("cancel-reset");
        let mut app = settings_test_app(&dir);
        let w = app.world_mut();
        w.resource_mut::<PlayerSettingsState>()
            .draft
            .audio
            .master_volume = 17;
        w.resource_mut::<SettingsUiState>().active_modal =
            Some(SettingsModal::ConfirmResetAll { selected: 0 });
        let confirm = w
            .query::<(Entity, &SettingsModalBtn)>()
            .iter(w)
            .find(|(_, b)| b.0 == 0)
            .unwrap()
            .0;
        w.entity_mut(confirm).insert(Interaction::Pressed);
        w.resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        w.resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Escape);
        w.resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Enter);
        step_settings_ui(&mut app);
        assert_eq!(app.world().resource::<SettingsUiState>().active_modal, None);
        assert_eq!(
            app.world()
                .resource::<PlayerSettingsState>()
                .draft
                .audio
                .master_volume,
            17
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn losing_focus_or_unplugging_while_holding_back_never_rebinds_it() {
        for unplug in [false, true] {
            let dir = temp_dir("interrupt-back");
            let mut app = settings_test_app(&dir);
            let window = primary_window(&mut app);
            let w = app.world_mut();
            let mut pad = Gamepad::default();
            pad.digital_mut().press(GamepadButton::East);
            let id = w.spawn(pad).id();
            let before = w.resource::<PlayerSettingsState>().draft.controller.clone();
            w.resource_mut::<SettingsUiState>().active_modal =
                Some(SettingsModal::CaptureGamepad {
                    action: GamepadAction::QuickPet,
                });
            step_settings_ui(&mut app);
            if unplug {
                app.world_mut().despawn(id);
            } else {
                app.world_mut().get_mut::<Window>(window).unwrap().focused = false;
                step_settings_ui(&mut app);
                app.world_mut()
                    .get_mut::<Gamepad>(id)
                    .unwrap()
                    .digital_mut()
                    .reset_all();
                app.world_mut().get_mut::<Window>(window).unwrap().focused = true;
            }
            step_settings_ui(&mut app);
            assert_eq!(
                app.world()
                    .resource::<PlayerSettingsState>()
                    .draft
                    .controller,
                before,
                "unplug={unplug}"
            );
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn held_pointer_cannot_activate_another_tab_or_button() {
        let dir = temp_dir("settings-pointer");
        let mut app = settings_test_app(&dir);
        step_settings_ui(&mut app);
        let world = app.world_mut();
        let graphics = world
            .query::<(Entity, &SettingsTabBtn)>()
            .iter(world)
            .find(|(_, b)| b.0 == SettingsTab::Graphics)
            .unwrap()
            .0;
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .clear_just_pressed(MouseButton::Left);
        world.entity_mut(graphics).insert(Interaction::Pressed);
        step_settings_ui(&mut app);
        assert_eq!(
            app.world().resource::<SettingsUiState>().tab,
            SettingsTab::Display
        );
        let world = app.world_mut();
        world.resource_mut::<ButtonInput<MouseButton>>().reset_all();
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        world.entity_mut(graphics).insert(Interaction::Pressed);
        step_settings_ui(&mut app);
        assert_eq!(
            app.world().resource::<SettingsUiState>().tab,
            SettingsTab::Graphics
        );
    }

    #[test]
    fn all_8_tabs_cover_all_settings_and_have_valid_metadata() {
        for tab in SettingsTab::ALL {
            let rows = rows_for_tab(tab);
            assert!(!rows.is_empty(), "tab {:?} has no rows", tab);
            assert!(rows.len() <= MAX_ROWS_POOL, "tab {:?} exceeds pool", tab);
            for id in rows {
                let m = meta(id);
                assert!(!m.title.is_empty());
                assert!(!m.description.is_empty());
            }
        }
    }

    #[test]
    fn responsive_layout_keeps_all_8_tabs_and_controls_inside_supported_viewports() {
        use crate::production_voxel_renderer::menu::{adapt_layout, ui_layout_size};
        for (size, dpi, ui_scale) in [
            (Vec2::new(1280.0, 720.0), 1., 1.),
            (Vec2::new(640.0, 360.0), 1., 1.),
            (Vec2::new(320.0, 480.0), 1., 1.),
            (Vec2::new(320.0, 240.0), 1., 1.),
            (Vec2::new(1440., 1080.), 1.5, 1.5),
            (Vec2::new(1920., 810.), 1.25, 1.5),
        ] {
            for tab in SettingsTab::ALL {
                let mut app = App::new();
                app.add_plugins(
                    bevy::app::HierarchyPropagatePlugin::<ComputedUiTargetCamera>::new(PostUpdate),
                );
                app.add_plugins(bevy::app::HierarchyPropagatePlugin::<
                    ComputedUiRenderTargetInfo,
                >::new(PostUpdate));
                app.init_resource::<UiScale>()
                    .init_resource::<UiSurface>()
                    .init_resource::<bevy::text::TextPipeline>()
                    .init_resource::<bevy::text::CosmicFontSystem>()
                    .init_resource::<bevy::text::SwashCache>()
                    .init_resource::<Assets<Image>>()
                    .init_resource::<Messages<ActionRequest>>();
                app.add_systems(
                    PostUpdate,
                    (ApplyDeferred, propagate_ui_target_cameras, ui_layout_system).chain(),
                );
                app.configure_sets(
                    PostUpdate,
                    bevy::app::PropagateSet::<ComputedUiTargetCamera>::default()
                        .after(propagate_ui_target_cameras)
                        .before(ui_layout_system),
                );
                app.configure_sets(
                    PostUpdate,
                    bevy::app::PropagateSet::<ComputedUiRenderTargetInfo>::default()
                        .after(propagate_ui_target_cameras)
                        .before(ui_layout_system),
                );
                app.insert_resource(UiScale(ui_scale));
                let target = if dpi > 1. {
                    UVec2::new(1920, 1080)
                } else {
                    size.as_uvec2()
                };
                let mut resolution = bevy::window::WindowResolution::new(target.x, target.y);
                resolution.set_scale_factor(dpi);
                app.world_mut().spawn((
                    Window {
                        resolution,
                        ..default()
                    },
                    PrimaryWindow,
                ));
                app.world_mut().spawn((
                    Camera2d,
                    Camera {
                        computed: ComputedCameraValues {
                            target_info: Some(RenderTargetInfo {
                                physical_size: target,
                                scale_factor: dpi,
                            }),
                            ..default()
                        },
                        viewport: Some(Viewport {
                            physical_position: (target - size.as_uvec2()) / 2,
                            physical_size: size.as_uvec2(),
                            ..default()
                        }),
                        ..default()
                    },
                ));
                let mut menu = MenuState::default();
                menu.open_for_settings_test();
                app.insert_resource(menu);
                let ui = SettingsUiState {
                    tab,
                    release_gate: false,
                    ..SettingsUiState::default()
                };
                app.insert_resource(ui);
                spawn_ui(app.world_mut());
                for (root, mut node) in app
                    .world_mut()
                    .query::<(&MenuRoot, &mut Node)>()
                    .iter_mut(app.world_mut())
                {
                    node.display = if root.0 == Screen::Settings {
                        Display::Flex
                    } else {
                        Display::None
                    };
                }
                app.update();
                assert!(
                    (ui_layout_size(app.world_mut()) - size / (dpi * ui_scale)).length() < 0.01
                );
                app.world_mut().run_system_cached(adapt_layout).unwrap();
                app.update();

                let world = app.world_mut();
                let (panel_cnode, panel_tf) = world
                    .query::<(&MenuPanel, &ComputedNode, &UiGlobalTransform)>()
                    .iter(world)
                    .find_map(|(p, c, t)| (p.0 == Screen::Settings).then_some((*c, *t)))
                    .unwrap();
                let p_center = panel_tf.affine().translation;
                let p_half = panel_cnode.size() * 0.5;
                let p_min = p_center - p_half;
                let p_max = p_center + p_half;
                assert!(
                    p_min.x >= -0.5
                        && p_min.y >= -0.5
                        && p_max.x <= size.x + 0.5
                        && p_max.y <= size.y + 0.5,
                    "panel out of bounds at {size:?} {tab:?}: {p_min:?}..{p_max:?}"
                );

                for (tbtn, cnode, tf) in world
                    .query::<(&SettingsTabBtn, &ComputedNode, &UiGlobalTransform)>()
                    .iter(world)
                {
                    let c = tf.affine().translation;
                    let h = cnode.size() * 0.5;
                    assert!(
                        c.x - h.x >= -0.5
                            && c.y - h.y >= -0.5
                            && c.x + h.x <= size.x + 0.5
                            && c.y + h.y <= size.y + 0.5,
                        "tab {:?} outside viewport {size:?}: {:?}..{:?}",
                        tbtn.0,
                        c - h,
                        c + h
                    );
                }

                for (fbtn, cnode, tf) in world
                    .query::<(&SettingsFooterBtn, &ComputedNode, &UiGlobalTransform)>()
                    .iter(world)
                {
                    let c = tf.affine().translation;
                    let h = cnode.size() * 0.5;
                    assert!(
                        c.x - h.x >= -0.5
                            && c.y - h.y >= -0.5
                            && c.x + h.x <= size.x + 0.5
                            && c.y + h.y <= size.y + 0.5,
                        "footer button at {:?} {size:?} outside: {:?}..{:?}",
                        fbtn.1,
                        c - h,
                        c + h
                    );
                }
            }
        }
    }

    #[test]
    fn keyboard_navigation_tabs_rows_footer_adjust_and_repeat_enter_guard() {
        let dir = temp_dir("kbd");
        let mut app = settings_test_app(&dir);
        step_settings_ui(&mut app);

        // Q/E switches tabs
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyE);
        step_settings_ui(&mut app);
        assert_eq!(
            app.world().resource::<SettingsUiState>().tab,
            SettingsTab::Graphics
        );
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyQ);
        step_settings_ui(&mut app);
        assert_eq!(
            app.world().resource::<SettingsUiState>().tab,
            SettingsTab::Display
        );
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();

        // ArrowDown & WASD move row focus; ArrowRight toggles DisplayMode
        let before_mode = app
            .world()
            .resource::<PlayerSettingsState>()
            .draft
            .display
            .display_mode;
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::ArrowRight);
        step_settings_ui(&mut app);
        let after_mode = app
            .world()
            .resource::<PlayerSettingsState>()
            .draft
            .display
            .display_mode;
        assert_ne!(before_mode, after_mode);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();

        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyS);
        step_settings_ui(&mut app);
        assert_eq!(app.world().resource::<SettingsUiState>().selected_row, 1);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();

        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::ArrowUp);
        step_settings_ui(&mut app);
        assert_eq!(app.world().resource::<SettingsUiState>().selected_row, 0);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();

        let window = primary_window(&mut app);
        // Repeat Enter must not activate DisplayMode toggle
        app.world_mut()
            .resource_mut::<Messages<KeyboardInput>>()
            .write(KeyboardInput {
                key_code: KeyCode::Enter,
                logical_key: Key::Unidentified(bevy::input::keyboard::NativeKey::Unidentified),
                state: ButtonState::Pressed,
                text: None,
                repeat: true,
                window,
            });
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Enter);
        step_settings_ui(&mut app);
        assert_eq!(
            app.world()
                .resource::<PlayerSettingsState>()
                .draft
                .display
                .display_mode,
            after_mode
        );
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();

        // Fresh Enter toggles DisplayMode
        app.world_mut()
            .resource_mut::<Messages<KeyboardInput>>()
            .write(KeyboardInput {
                key_code: KeyCode::Enter,
                logical_key: Key::Unidentified(bevy::input::keyboard::NativeKey::Unidentified),
                state: ButtonState::Pressed,
                text: None,
                repeat: false,
                window,
            });
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Enter);
        step_settings_ui(&mut app);
        assert_ne!(
            app.world()
                .resource::<PlayerSettingsState>()
                .draft
                .display
                .display_mode,
            after_mode
        );
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();

        // Tab switches to Footer zone
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Tab);
        step_settings_ui(&mut app);
        assert_eq!(
            app.world().resource::<SettingsUiState>().focus_zone,
            FocusZone::Footer
        );
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();

        // Discard cleanly and press Esc to return to Main
        app.world_mut()
            .resource_mut::<PlayerSettingsState>()
            .discard_draft();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Escape);
        step_settings_ui(&mut app);
        assert_eq!(app.world().resource::<MenuState>().screen, Screen::Main);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn idle_second_pad_does_not_accelerate_navigation_and_reversal_is_immediate() {
        let dir = temp_dir("pad-repeat");
        let mut app = settings_test_app(&dir);
        app.world_mut().spawn(Gamepad::default());
        let id = app.world_mut().spawn(Gamepad::default()).id();
        let stick = |app: &mut App, y| {
            app.world_mut()
                .get_mut::<Gamepad>(id)
                .unwrap()
                .analog_mut()
                .set(bevy::input::gamepad::GamepadAxis::LeftStickY, y);
            step_settings_ui(app);
            app.world().resource::<SettingsUiState>().selected_row
        };
        assert_eq!(stick(&mut app, -1.), 1);
        assert_eq!(stick(&mut app, -1.), 1);
        assert_eq!(stick(&mut app, 1.), 0);
        assert_eq!(stick(&mut app, 0.), 0);
        assert_eq!(stick(&mut app, -1.), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn remapping_bumpers_preserves_tabs_and_legend_omits_conflicting_shortcuts() {
        use BindableGamepadButton::*;
        let dir = temp_dir("bumper-tabs");
        let mut app = settings_test_app(&dir);
        let ctrl = &mut app
            .world_mut()
            .resource_mut::<PlayerSettingsState>()
            .draft
            .controller;
        ctrl.rebind_button(GamepadAction::Confirm, LeftBumper);
        ctrl.rebind_button(GamepadAction::Back, RightBumper);
        let shortcuts = PadShortcuts::new(Some(ctrl));
        assert_eq!(
            (shortcuts.prev, shortcuts.next),
            (LeftTrigger2, RightTrigger2)
        );
        let id = app.world_mut().spawn(Gamepad::default()).id();
        for (trigger, expected) in [
            (GamepadButton::RightTrigger2, SettingsTab::Graphics),
            (GamepadButton::LeftTrigger2, SettingsTab::Display),
        ] {
            let mut pad = app.world_mut().get_mut::<Gamepad>(id).unwrap();
            pad.digital_mut().reset_all();
            pad.digital_mut().press(trigger);
            step_settings_ui(&mut app);
            assert_eq!(app.world().resource::<SettingsUiState>().tab, expected);
        }
        let ctrl = &mut app
            .world_mut()
            .resource_mut::<PlayerSettingsState>()
            .draft
            .controller;
        ctrl.rebind_button(GamepadAction::Confirm, West);
        ctrl.rebind_button(GamepadAction::Back, North);
        let buttons = PadShortcuts::new(Some(ctrl));
        assert!(buttons.apply.is_none() && buttons.reset.is_none());
        let legend = buttons.legend(ControllerPromptStyle::Xbox);
        assert!(legend.contains("X Select") && legend.contains("Y Back"));
        assert!(!legend.contains("X Apply") && !legend.contains("Y Reset"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gamepad_navigation_switches_tabs_adjusts_and_triggers_footer() {
        let dir = temp_dir("gamepad");
        let mut app = settings_test_app(&dir);
        let pad_id = app.world_mut().spawn(Gamepad::default()).id();
        step_settings_ui(&mut app);

        // RightTrigger switches to Graphics tab
        app.world_mut()
            .get_mut::<Gamepad>(pad_id)
            .unwrap()
            .digital_mut()
            .press(GamepadButton::RightTrigger);
        step_settings_ui(&mut app);
        assert_eq!(
            app.world().resource::<SettingsUiState>().tab,
            SettingsTab::Graphics
        );
        app.world_mut()
            .get_mut::<Gamepad>(pad_id)
            .unwrap()
            .digital_mut()
            .reset_all();

        // LeftTrigger switches back to Display tab
        app.world_mut()
            .get_mut::<Gamepad>(pad_id)
            .unwrap()
            .digital_mut()
            .press(GamepadButton::LeftTrigger);
        step_settings_ui(&mut app);
        assert_eq!(
            app.world().resource::<SettingsUiState>().tab,
            SettingsTab::Display
        );
        app.world_mut()
            .get_mut::<Gamepad>(pad_id)
            .unwrap()
            .digital_mut()
            .reset_all();

        // DPadDown moves row; DPadRight adjusts Resolution
        app.world_mut()
            .get_mut::<Gamepad>(pad_id)
            .unwrap()
            .digital_mut()
            .press(GamepadButton::DPadDown);
        step_settings_ui(&mut app);
        assert_eq!(app.world().resource::<SettingsUiState>().selected_row, 1);
        app.world_mut()
            .get_mut::<Gamepad>(pad_id)
            .unwrap()
            .digital_mut()
            .reset_all();

        let before = app.world().resource::<SettingsUiState>().tab;
        app.world_mut()
            .get_mut::<Gamepad>(pad_id)
            .unwrap()
            .digital_mut()
            .press(GamepadButton::North);
        step_settings_ui(&mut app);
        assert!(matches!(
            app.world().resource::<SettingsUiState>().active_modal,
            Some(SettingsModal::ConfirmResetTab { .. })
        ));
        assert_eq!(before, SettingsTab::Display);
        app.world_mut()
            .get_mut::<Gamepad>(pad_id)
            .unwrap()
            .digital_mut()
            .reset_all();

        // East cancels reset modal, then East again exits clean Settings back to Main
        app.world_mut()
            .get_mut::<Gamepad>(pad_id)
            .unwrap()
            .digital_mut()
            .press(GamepadButton::East);
        step_settings_ui(&mut app);
        assert!(app
            .world()
            .resource::<SettingsUiState>()
            .active_modal
            .is_none());
        app.world_mut()
            .get_mut::<Gamepad>(pad_id)
            .unwrap()
            .digital_mut()
            .reset_all();
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .release_gate = false;
        app.world_mut()
            .get_mut::<Gamepad>(pad_id)
            .unwrap()
            .digital_mut()
            .press(GamepadButton::East);
        step_settings_ui(&mut app);
        assert_eq!(app.world().resource::<MenuState>().screen, Screen::Main);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dirty_guard_prompts_unsaved_changes_and_supports_cancel_discard_apply() {
        let dir = temp_dir("dirty");
        let mut app = settings_test_app(&dir);
        step_settings_ui(&mut app);

        // Dirty audio volume and hit Escape -> opens UnsavedChanges modal
        app.world_mut()
            .resource_mut::<PlayerSettingsState>()
            .draft
            .audio
            .master_volume = 45;
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Escape);
        step_settings_ui(&mut app);
        assert!(matches!(
            app.world().resource::<SettingsUiState>().active_modal,
            Some(SettingsModal::UnsavedChanges { selected: 0 })
        ));
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .release_gate = false;

        // Escape inside modal selects Cancel (2)
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Escape);
        step_settings_ui(&mut app);
        assert!(app
            .world()
            .resource::<SettingsUiState>()
            .active_modal
            .is_none());
        assert_eq!(app.world().resource::<MenuState>().screen, Screen::Settings);
        assert_eq!(
            app.world()
                .resource::<PlayerSettingsState>()
                .draft
                .audio
                .master_volume,
            45
        );
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .release_gate = false;

        // Trigger UnsavedChanges again, move right to Discard (selected = 1), confirm
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Escape);
        step_settings_ui(&mut app);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .release_gate = false;
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::ArrowRight);
        step_settings_ui(&mut app);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Enter);
        step_settings_ui(&mut app);
        assert_eq!(app.world().resource::<MenuState>().screen, Screen::Main);
        assert_eq!(
            app.world()
                .resource::<PlayerSettingsState>()
                .draft
                .audio
                .master_volume,
            100
        );
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();

        // Re-open Settings, dirty volume to 62, Escape -> Apply Changes (selected 0) -> saves & exits
        app.world_mut().resource_mut::<MenuState>().screen = Screen::Settings;
        on_enter_settings(app.world_mut());
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .release_gate = false;
        app.world_mut()
            .resource_mut::<PlayerSettingsState>()
            .draft
            .audio
            .master_volume = 62;
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Escape);
        step_settings_ui(&mut app);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Enter);
        step_settings_ui(&mut app);
        assert_eq!(app.world().resource::<MenuState>().screen, Screen::Main);
        assert_eq!(
            app.world()
                .resource::<PlayerSettingsState>()
                .applied
                .audio
                .master_volume,
            62
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gameplay_preferences_sync_only_after_apply_without_rebuilding_graphics() {
        use crate::production_voxel_renderer::settings_runtime::sync_applied_ui_settings;
        use crate::Fvr05ProductionUxStateResource;
        let dir = temp_dir("legacy-sync");
        let mut app = App::new();
        let mut ux = super::super::load_tests::ux();
        ux.ui_settings_path = dir.join("legacy.json");
        ux.settings.source_save_path = "source.json".into();
        ux.settings.runtime_save_path = "runtime.json".into();
        ux.settings.created_world_save_path = "created.json".into();
        ux.settings.asset_manifest_path = "manifest.json".into();
        ux.settings.validation_receipt = "Settings integration test".into();
        ux.settings.validate().unwrap();
        let mut ps = test_settings_state(&dir);
        ux.settings.preferred_profile_for_next_launch = ps.applied.graphics.world_scale_profile;
        ux.settings.camera_mode = ps
            .applied
            .gameplay
            .default_camera_mode
            .runtime_label()
            .into();
        ux.settings.pause_on_focus_loss = ps.applied.gameplay.pause_on_focus_loss;
        ps.draft.gameplay.pause_on_focus_loss = !ps.applied.gameplay.pause_on_focus_loss;
        let expected = ps.draft.gameplay.pause_on_focus_loss;
        app.insert_resource(ux)
            .insert_resource(ps)
            .add_systems(Update, sync_applied_ui_settings);
        app.update();
        assert!(!dir.join("legacy.json").exists());
        app.world_mut()
            .resource_mut::<PlayerSettingsState>()
            .apply_draft()
            .unwrap();
        app.update();
        assert!(
            !app.world()
                .resource::<PlayerSettingsState>()
                .dirty_graphics_apply
        );
        let ux = app.world().resource::<Fvr05ProductionUxStateResource>();
        assert_eq!(ux.settings.pause_on_focus_loss, expected);
        let saved = crate::Fvr05ProductionUxSettings::from_json_file(&ux.ui_settings_path).unwrap();
        assert_eq!(saved.pause_on_focus_loss, expected);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn simultaneous_apply_inputs_cannot_confirm_a_display_change_or_replay_on_timeout() {
        let dir = temp_dir("multi-apply");
        let mut app = settings_test_app(&dir);
        step_settings_ui(&mut app);
        let w = app.world_mut();
        let before = w.resource::<PlayerSettingsState>().applied.display.clone();
        let apply = w
            .query::<(Entity, &SettingsFooterBtn)>()
            .iter(w)
            .find(|(_, b)| b.0 == FooterAction::Apply)
            .unwrap()
            .0;
        w.resource_mut::<PlayerSettingsState>()
            .draft
            .display
            .resolution = (2560, 1440);
        w.entity_mut(apply).insert(Interaction::Pressed);
        w.resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        w.resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Enter);
        w.write_message(ActionRequest(accesskit::ActionRequest {
            action: AccessibleAction::Click,
            target: accesskit::NodeId(apply.to_bits()),
            data: None,
        }));
        step_settings_ui(&mut app);
        let mut ps = app.world_mut().resource_mut::<PlayerSettingsState>();
        assert_eq!(ps.pending_display_revert.as_ref().unwrap().previous, before);
        let saved: PlayerSettings =
            serde_json::from_slice(&std::fs::read(&ps.path).unwrap()).unwrap();
        assert_eq!(saved.display, before);
        ps.revert_display_changes();
        let w = app.world_mut();
        w.resource_mut::<ButtonInput<MouseButton>>().reset_all();
        w.resource_mut::<ButtonInput<KeyCode>>().reset_all();
        w.resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Enter);
        w.resource_mut::<SettingsUiState>().focus_zone = FocusZone::Rows;
        step_settings_ui(&mut app);
        assert_eq!(
            app.world().resource::<PlayerSettingsState>().draft.display,
            before
        );
        assert!(app
            .world()
            .resource::<SettingsUiState>()
            .active_modal
            .is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn display_change_opens_15s_confirm_modal_and_handles_keep_or_timeout_revert() {
        let dir = temp_dir("disp_revert");
        let mut app = settings_test_app(&dir);
        step_settings_ui(&mut app);

        // Apply display resolution change -> DisplayRevertConfirm modal appears
        app.world_mut()
            .resource_mut::<PlayerSettingsState>()
            .draft
            .display
            .resolution = (2560, 1440);
        let needs_confirm = app
            .world_mut()
            .resource_mut::<PlayerSettingsState>()
            .apply_draft()
            .unwrap();
        assert!(needs_confirm);
        step_settings_ui(&mut app);
        assert!(matches!(
            app.world().resource::<SettingsUiState>().active_modal,
            Some(SettingsModal::DisplayRevertConfirm { .. })
        ));

        // Confirm Keep Changes (selected = 0)
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Enter);
        step_settings_ui(&mut app);
        assert!(app
            .world()
            .resource::<SettingsUiState>()
            .active_modal
            .is_none());
        assert!(app
            .world()
            .resource::<PlayerSettingsState>()
            .pending_display_revert
            .is_none());
        assert_eq!(
            app.world()
                .resource::<PlayerSettingsState>()
                .applied
                .display
                .resolution,
            (2560, 1440)
        );
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .release_gate = false;

        // Change again, then simulate 15-second countdown expiring -> reverts and closes modal
        {
            let mut ps = app.world_mut().resource_mut::<PlayerSettingsState>();
            ps.draft.display.resolution = (1280, 720);
            assert!(ps.apply_draft().unwrap());
            ps.pending_display_revert = Some(PendingDisplayRevert {
                previous: crate::player_settings::DisplaySettings {
                    resolution: (2560, 1440),
                    ..ps.applied.display.clone()
                },
                remaining_secs: 0.0,
            });
            ps.revert_display_changes();
        }
        step_settings_ui(&mut app);
        assert!(app
            .world()
            .resource::<SettingsUiState>()
            .active_modal
            .is_none());
        assert_eq!(
            app.world()
                .resource::<PlayerSettingsState>()
                .applied
                .display
                .resolution,
            (2560, 1440)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reset_tab_and_reset_all_modals_restore_defaults() {
        let dir = temp_dir("reset");
        let mut app = settings_test_app(&dir);
        {
            let mut ps = app.world_mut().resource_mut::<PlayerSettingsState>();
            ps.draft.audio.master_volume = 12;
            ps.draft.display.brightness_percent = 80;
        }
        {
            let mut ui = app.world_mut().resource_mut::<SettingsUiState>();
            ui.tab = SettingsTab::Audio;
            ui.active_modal = Some(SettingsModal::ConfirmResetTab { selected: 0 });
        }
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Enter);
        step_settings_ui(&mut app);
        assert_eq!(
            app.world()
                .resource::<PlayerSettingsState>()
                .draft
                .audio
                .master_volume,
            100
        );
        assert_eq!(
            app.world()
                .resource::<PlayerSettingsState>()
                .draft
                .display
                .brightness_percent,
            80
        );
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .release_gate = false;

        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .active_modal = Some(SettingsModal::ConfirmResetAll { selected: 0 });
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Enter);
        step_settings_ui(&mut app);
        assert_eq!(
            app.world()
                .resource::<PlayerSettingsState>()
                .draft
                .display
                .brightness_percent,
            50
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn keybind_and_gamepad_capture_modals_swap_conflicts_clear_and_cancel() {
        let dir = temp_dir("rebind");
        let mut app = settings_test_app(&dir);
        let pad_id = app.world_mut().spawn(Gamepad::default()).id();

        // CaptureKey conflict swap: rebind QuickSave primary to Space (default PlayPause)
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .active_modal = Some(SettingsModal::CaptureKey {
            action: GameAction::QuickSave,
            slot: BindingSlotIndex::Primary,
        });
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Space);
        step_settings_ui(&mut app);
        assert!(app
            .world()
            .resource::<SettingsUiState>()
            .active_modal
            .is_none());
        assert_eq!(
            app.world()
                .resource::<PlayerSettingsState>()
                .draft
                .kbm
                .slot_for(GameAction::QuickSave)
                .primary,
            Some(BindableKey::Space)
        );
        assert!(app
            .world()
            .resource::<SettingsUiState>()
            .last_conflict_notice
            .is_some());
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .release_gate = false;

        // CaptureKey Delete clears slot
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .active_modal = Some(SettingsModal::CaptureKey {
            action: GameAction::QuickSave,
            slot: BindingSlotIndex::Primary,
        });
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Delete);
        step_settings_ui(&mut app);
        assert_eq!(
            app.world()
                .resource::<PlayerSettingsState>()
                .draft
                .kbm
                .slot_for(GameAction::QuickSave)
                .primary,
            None
        );
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .release_gate = false;

        // CaptureKey Escape cancels without modifying slot
        let before_pan = app
            .world()
            .resource::<PlayerSettingsState>()
            .draft
            .kbm
            .slot_for(GameAction::PanUp)
            .primary;
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .active_modal = Some(SettingsModal::CaptureKey {
            action: GameAction::PanUp,
            slot: BindingSlotIndex::Primary,
        });
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Escape);
        step_settings_ui(&mut app);
        assert_eq!(
            app.world()
                .resource::<PlayerSettingsState>()
                .draft
                .kbm
                .slot_for(GameAction::PanUp)
                .primary,
            before_pan
        );
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .release_gate = false;

        // CaptureGamepad rebinds on controller press and clears on Delete
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .active_modal = Some(SettingsModal::CaptureGamepad {
            action: GamepadAction::QuickPet,
        });
        app.world_mut()
            .get_mut::<Gamepad>(pad_id)
            .unwrap()
            .digital_mut()
            .press(GamepadButton::LeftTrigger2);
        step_settings_ui(&mut app);
        assert_eq!(
            app.world()
                .resource::<PlayerSettingsState>()
                .draft
                .controller
                .button_for(GamepadAction::QuickPet),
            Some(BindableGamepadButton::LeftTrigger2)
        );
        app.world_mut()
            .get_mut::<Gamepad>(pad_id)
            .unwrap()
            .digital_mut()
            .reset_all();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn inspector_updates_description_and_performance_impact_for_focused_row() {
        let dir = temp_dir("inspector");
        let mut app = settings_test_app(&dir);
        step_settings_ui(&mut app);

        let initial_title = app
            .world_mut()
            .query_filtered::<&Text, With<SettingsInspectorTitle>>()
            .single(app.world())
            .unwrap()
            .0
            .clone();
        assert!(initial_title.contains("Display Mode"));

        // Switch to Graphics tab & select Shadow Quality (index 6 or further)
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .select_tab(SettingsTab::Graphics);
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .selected_row = 7;
        step_settings_ui(&mut app);

        let title = app
            .world_mut()
            .query_filtered::<&Text, With<SettingsInspectorTitle>>()
            .single(app.world())
            .unwrap()
            .0
            .clone();
        let impact = app
            .world_mut()
            .query_filtered::<&Text, With<SettingsInspectorImpact>>()
            .single(app.world())
            .unwrap()
            .0
            .clone();
        assert_ne!(title, initial_title);
        assert!(impact.contains("GPU:") && impact.contains("CPU:") && impact.contains("VRAM:"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn accessibility_tree_preserves_hierarchy_hides_inactive_and_isolates_external_nodes() {
        let dir = temp_dir("a11y");
        let mut app = settings_test_app(&dir);
        let external = app
            .world_mut()
            .spawn(AccessibilityNode(accesskit::Node::new(Role::Toolbar)))
            .id();
        step_settings_ui(&mut app);

        let world = app.world_mut();
        let settings_dialog = world
            .query::<(Entity, &MenuPanel)>()
            .iter(world)
            .find_map(|(e, p)| (p.0 == Screen::Settings).then_some(e))
            .unwrap();
        assert_eq!(
            world
                .get::<AccessibilityNode>(settings_dialog)
                .unwrap()
                .role(),
            Role::Dialog
        );

        // Every unhidden Settings interactive widget must walk unbroken AccessibilityNode parents up to Dialog
        let widgets: Vec<Entity> = world
            .query_filtered::<(Entity, &AccessibilityNode), Or<(
                With<SettingsTabBtn>,
                With<SettingsRowStepBtn>,
                With<SettingsSliderTrack>,
                With<SettingsRowMuteBtn>,
                With<SettingsRowBindBtn>,
                With<SettingsFooterBtn>,
            )>>()
            .iter(world)
            .filter_map(|(e, node)| (!node.is_hidden()).then_some(e))
            .collect();
        assert!(!widgets.is_empty());
        for w in widgets {
            let mut cur = w;
            let mut reached = false;
            while let Some(parent) = world.get::<ChildOf>(cur) {
                let p = parent.parent();
                let acc = world
                    .get::<AccessibilityNode>(p)
                    .expect("Settings AccessKit chain must be unbroken");
                if p == settings_dialog {
                    assert_eq!(acc.role(), Role::Dialog);
                    reached = true;
                    break;
                }
                assert!(
                    !acc.is_hidden(),
                    "ancestor AccessibilityNode should not be hidden for visible control"
                );
                cur = p;
            }
            assert!(
                reached,
                "Settings widget did not reach MenuPanel(Screen::Settings)"
            );
        }

        // External AccessibilityNode must remain untouched and visible
        assert!(!world
            .get::<AccessibilityNode>(external)
            .unwrap()
            .is_hidden());

        // Switching away from Settings hides every SettingsAccessNode while keeping external intact
        world.resource_mut::<MenuState>().screen = Screen::Main;
        apply_layout(world, Vec2::new(1280.0, 720.0));
        for node in world
            .query_filtered::<&AccessibilityNode, With<SettingsAccessNode>>()
            .iter(world)
        {
            assert!(node.is_hidden());
        }
        assert!(!world
            .get::<AccessibilityNode>(external)
            .unwrap()
            .is_hidden());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn accesskit_focus_slider_set_value_and_input_focus_parity() {
        let dir = temp_dir("a11y_parity");
        let mut app = settings_test_app(&dir);
        step_settings_ui(&mut app);

        let before_mode = app
            .world()
            .resource::<PlayerSettingsState>()
            .draft
            .display
            .display_mode;

        // Focus on Back footer button moves focus_zone to Footer without exiting Settings.
        let back_footer = app
            .world_mut()
            .query::<(Entity, &SettingsFooterBtn)>()
            .iter(app.world())
            .find_map(|(e, f)| (f.0 == FooterAction::Back).then_some((e, f.1)))
            .unwrap();
        app.world_mut()
            .resource_mut::<Messages<ActionRequest>>()
            .write(ActionRequest(accesskit::ActionRequest {
                action: AccessibleAction::Focus,
                target: accesskit::NodeId(back_footer.0.to_bits()),
                data: None,
            }));
        step_settings_ui(&mut app);
        assert_eq!(app.world().resource::<MenuState>().screen, Screen::Settings);
        assert_eq!(
            app.world().resource::<SettingsUiState>().focus_zone,
            FocusZone::Footer
        );
        assert_eq!(
            app.world().resource::<SettingsUiState>().selected_footer,
            back_footer.1
        );
        assert_eq!(app.world().resource::<InputFocus>().0, Some(back_footer.0));

        // Focus on DisplayMode step button returns focus to Rows without mutating DisplayMode.
        let disp_btn = app
            .world_mut()
            .query::<(Entity, &SettingsRowStepBtn)>()
            .iter(app.world())
            .find_map(|(e, b)| (b.index == 0 && b.dir == 0).then_some(e))
            .unwrap();
        app.world_mut()
            .resource_mut::<Messages<ActionRequest>>()
            .write(ActionRequest(accesskit::ActionRequest {
                action: AccessibleAction::Focus,
                target: accesskit::NodeId(disp_btn.to_bits()),
                data: None,
            }));
        step_settings_ui(&mut app);
        assert_eq!(
            app.world().resource::<SettingsUiState>().focus_zone,
            FocusZone::Rows
        );
        assert_eq!(
            app.world()
                .resource::<PlayerSettingsState>()
                .draft
                .display
                .display_mode,
            before_mode
        );
        assert_eq!(app.world().resource::<InputFocus>().0, Some(disp_btn));

        // Slider exposes numeric AccessKit spec and responds to SetValue.
        let bright_idx = rows_for_tab(SettingsTab::Display)
            .iter()
            .position(|id| *id == SettingId::Brightness)
            .unwrap();
        let slider_ent = app
            .world_mut()
            .query::<(Entity, &SettingsSliderTrack)>()
            .iter(app.world())
            .find_map(|(e, s)| (s.0 == bright_idx).then_some(e))
            .unwrap();
        let node = app.world().get::<AccessibilityNode>(slider_ent).unwrap();
        assert_eq!(node.min_numeric_value(), Some(0.0));
        assert_eq!(node.max_numeric_value(), Some(100.0));
        assert_eq!(node.numeric_value_step(), Some(1.0));
        assert_eq!(node.numeric_value(), Some(50.0));

        app.world_mut()
            .resource_mut::<Messages<ActionRequest>>()
            .write(ActionRequest(accesskit::ActionRequest {
                action: AccessibleAction::SetValue,
                target: accesskit::NodeId(slider_ent.to_bits()),
                data: Some(accesskit::ActionData::NumericValue(75.0)),
            }));
        step_settings_ui(&mut app);
        assert_eq!(
            app.world()
                .resource::<PlayerSettingsState>()
                .draft
                .display
                .brightness_percent,
            75
        );
        assert_eq!(
            app.world()
                .get::<AccessibilityNode>(slider_ent)
                .unwrap()
                .numeric_value(),
            Some(75.0)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn audio_mute_toggled_state_and_gamepad_bind_clear_and_fps_300_step() {
        let dir = temp_dir("audio_fps_gp");
        let mut app = settings_test_app(&dir);
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .select_tab(SettingsTab::Audio);
        step_settings_ui(&mut app);

        let master_vol_before = app
            .world()
            .resource::<PlayerSettingsState>()
            .draft
            .audio
            .master_volume;
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Enter);
        step_settings_ui(&mut app);
        assert!(
            app.world()
                .resource::<PlayerSettingsState>()
                .draft
                .audio
                .master_muted
        );
        assert_eq!(
            app.world()
                .resource::<PlayerSettingsState>()
                .draft
                .audio
                .master_volume,
            master_vol_before
        );
        let mute_btn = app
            .world_mut()
            .query::<(Entity, &SettingsRowMuteBtn)>()
            .iter(app.world())
            .find_map(|(e, m)| (m.0 == 0).then_some(e))
            .unwrap();
        assert_eq!(
            app.world()
                .get::<AccessibilityNode>(mute_btn)
                .unwrap()
                .toggled(),
            Some(Toggled::True)
        );
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Enter);
        step_settings_ui(&mut app);
        assert!(
            !app.world()
                .resource::<PlayerSettingsState>()
                .draft
                .audio
                .master_muted
        );
        assert_eq!(
            app.world()
                .get::<AccessibilityNode>(mute_btn)
                .unwrap()
                .toggled(),
            Some(Toggled::False)
        );
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();

        // GamepadBind row cycles ArrowRight -> Clr (sub_slot == 2) and Delete clears binding.
        let pad_rows = rows_for_tab(SettingsTab::Controller);
        let confirm_idx = pad_rows
            .iter()
            .position(|id| *id == SettingId::PadBind(GamepadAction::Confirm))
            .unwrap();
        {
            let mut ui = app.world_mut().resource_mut::<SettingsUiState>();
            ui.select_tab(SettingsTab::Controller);
            ui.selected_row = confirm_idx;
        }
        step_settings_ui(&mut app);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::ArrowRight);
        step_settings_ui(&mut app);
        assert_eq!(app.world().resource::<SettingsUiState>().sub_slot, 2);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Delete);
        step_settings_ui(&mut app);
        assert_eq!(
            app.world()
                .resource::<PlayerSettingsState>()
                .draft
                .controller
                .button_for(GamepadAction::Confirm),
            None
        );

        // GameplayFpsLimit includes 300 FPS and steps cleanly from custom values like 75.
        let mut ps = app.world_mut().resource_mut::<PlayerSettingsState>();
        let mut ui_dummy = SettingsUiState::default();
        ps.draft.display.gameplay_fps_limit = FpsLimit::Fixed(240);
        adjust_setting(
            &mut ps,
            &mut ui_dummy,
            SettingId::GameplayFpsLimit,
            1,
            &mut None,
        );
        assert_eq!(ps.draft.display.gameplay_fps_limit, FpsLimit::Fixed(300));
        ps.draft.display.gameplay_fps_limit = FpsLimit::Fixed(75);
        adjust_setting(
            &mut ps,
            &mut ui_dummy,
            SettingId::GameplayFpsLimit,
            1,
            &mut None,
        );
        assert_eq!(ps.draft.display.gameplay_fps_limit, FpsLimit::Fixed(90));
        ps.draft.display.gameplay_fps_limit = FpsLimit::Fixed(75);
        adjust_setting(
            &mut ps,
            &mut ui_dummy,
            SettingId::GameplayFpsLimit,
            -1,
            &mut None,
        );
        assert_eq!(ps.draft.display.gameplay_fps_limit, FpsLimit::Fixed(60));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn capture_gamepad_back_hold_cancels_tap_rebinds_and_wheel_scroll_persists() {
        let dir = temp_dir("gp_hold_scroll");
        let mut app = settings_test_app(&dir);
        let pad_id = app.world_mut().spawn(Gamepad::default()).id();
        let before_pet = app
            .world()
            .resource::<PlayerSettingsState>()
            .draft
            .controller
            .button_for(GamepadAction::QuickPet);

        // Holding Back (East) for >= 0.45s cancels without overwriting QuickPet.
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .active_modal = Some(SettingsModal::CaptureGamepad {
            action: GamepadAction::QuickPet,
        });
        {
            let mut pad = app.world_mut().get_mut::<Gamepad>(pad_id).unwrap();
            pad.digital_mut().press(GamepadButton::East);
        }
        step_settings_ui(&mut app);
        assert!(app
            .world()
            .resource::<SettingsUiState>()
            .active_modal
            .is_some());
        for _ in 0..2 {
            app.world_mut()
                .get_mut::<Gamepad>(pad_id)
                .unwrap()
                .digital_mut()
                .clear_just_pressed(GamepadButton::East);
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(std::time::Duration::from_secs_f32(0.25));
            step_settings_ui(&mut app);
        }
        assert!(app
            .world()
            .resource::<SettingsUiState>()
            .active_modal
            .is_none());
        assert_eq!(
            app.world()
                .resource::<PlayerSettingsState>()
                .draft
                .controller
                .button_for(GamepadAction::QuickPet),
            before_pet
        );
        app.world_mut()
            .get_mut::<Gamepad>(pad_id)
            .unwrap()
            .digital_mut()
            .reset_all();
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .release_gate = false;

        // Short tap of Back (East) rebinds QuickPet -> East on release.
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .active_modal = Some(SettingsModal::CaptureGamepad {
            action: GamepadAction::QuickPet,
        });
        app.world_mut()
            .get_mut::<Gamepad>(pad_id)
            .unwrap()
            .digital_mut()
            .press(GamepadButton::East);
        step_settings_ui(&mut app);
        {
            let mut pad = app.world_mut().get_mut::<Gamepad>(pad_id).unwrap();
            pad.digital_mut().clear();
            pad.digital_mut().release(GamepadButton::East);
        }
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_secs_f32(0.05));
        step_settings_ui(&mut app);
        assert!(app
            .world()
            .resource::<SettingsUiState>()
            .active_modal
            .is_none());
        assert_eq!(
            app.world()
                .resource::<PlayerSettingsState>()
                .draft
                .controller
                .button_for(GamepadAction::QuickPet),
            Some(BindableGamepadButton::East)
        );
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .release_gate = false;

        let window = primary_window(&mut app);
        // Wheel scroll updates scroll_y and stays put on idle frame (no snap-back).
        app.world_mut()
            .resource_mut::<SettingsUiState>()
            .select_tab(SettingsTab::Graphics);
        app.world_mut()
            .resource_mut::<Messages<MouseWheel>>()
            .write(MouseWheel {
                unit: bevy::input::mouse::MouseScrollUnit::Line,
                x: 0.0,
                y: -3.0,
                window,
            });
        app.world_mut()
            .resource_mut::<Messages<MouseWheel>>()
            .update();
        step_settings_ui(&mut app);
        let scrolled = app.world().resource::<SettingsUiState>().scroll_y;
        assert!(scrolled > 0.0);
        app.world_mut()
            .resource_mut::<Messages<MouseWheel>>()
            .clear();
        step_settings_ui(&mut app);
        assert_eq!(app.world().resource::<SettingsUiState>().scroll_y, scrolled);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn modal_hides_background_access_nodes_and_unsaved_keep_exits() {
        let dir = temp_dir("modal_a11y_exit");
        let mut app = settings_test_app(&dir);
        step_settings_ui(&mut app);

        // Dirty a display setting and press Esc -> opens UnsavedChanges modal.
        app.world_mut()
            .resource_mut::<PlayerSettingsState>()
            .draft
            .display
            .resolution = (2560, 1440);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Escape);
        step_settings_ui(&mut app);
        assert!(matches!(
            app.world().resource::<SettingsUiState>().active_modal,
            Some(SettingsModal::UnsavedChanges { selected: 0 })
        ));

        // Background controls (tabs / rows / footer) must be hidden while modal is open.
        for (node, modal_node) in app
            .world_mut()
            .query_filtered::<(&AccessibilityNode, Option<&SettingsModalNode>), With<SettingsAccessNode>>(
            )
            .iter(app.world())
        {
            if modal_node.is_none() {
                assert!(node.is_hidden());
            }
        }

        // Apply Changes -> enters DisplayRevertConfirm, then Keep Changes exits back to Main.
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Enter);
        step_settings_ui(&mut app);
        assert!(matches!(
            app.world().resource::<SettingsUiState>().active_modal,
            Some(SettingsModal::DisplayRevertConfirm { .. })
        ));
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Enter);
        step_settings_ui(&mut app);
        assert_eq!(app.world().resource::<MenuState>().screen, Screen::Main);
        assert!(app
            .world()
            .resource::<PlayerSettingsState>()
            .pending_display_revert
            .is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
