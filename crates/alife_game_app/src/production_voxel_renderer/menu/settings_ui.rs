//! 8-tab PC Settings Menu UI with Mouse, Keyboard, Gamepad, and AccessKit parity,
//! live preview vs staged Apply, 15s display revert confirmation, Reset confirms,
//! scrollable rows, and dynamic Descriptions & Performance Impact inspector.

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
        transform_color_rgb, AnisotropicLevel, AntiAliasingMode, AspectRatioMode, AutoSaveFrequency,
        BackgroundFpsLimit, BindableGamepadButton, BindingSlotIndex, CameraDistancePreset, CameraViewMode,
        ColorblindMode, ColorblindScope, ControllerPromptStyle, ControllerScheme, ControllerSettings,
        DefaultPlaybackSpeed, DisplayMode, DynamicRangeMode, FpsLimit, GameAction, GamepadAction, GraphicsPreset,
        GraphicsSettings, HoldTimingMode, HudPreset, MenuFpsLimit, OverlayCorner, PerformanceOverlayMode,
        PlayerSettings, QualityLevel, QualityLevelWithOff, SettingsTab, ShadowQuality, SpeechFrequencySetting,
        StickResponseCurve, SubtitleColor, SubtitleSize, SubtitlesMode, TonemappingMode, UiTextSize, VSyncMode,
    },
    production_voxel_renderer::{
        sanctuary_audio::{AudioCue, AudioEventQueue},
        sanctuary_ink as ink,
        settings_runtime::{
            bindable_to_gamepad_button, gamepad_button_to_bindable, keycode_to_bindable, ActiveInputKind,
            DetectedMonitorInfo, PlayerSettingsState,
        },
        ui_kit::{set_display_if_changed, set_text_if_changed, set_width_pct_if_changed},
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

// Keep each identifier in its tab order. Keyboard and controller bindings follow the fixed rows.
macro_rules! setting_rows {
    ($( $tab:ident => [$($row:ident,)+] $(+ $binding:ident($action:ident))?, )+) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub(crate) enum SettingId {
            $( $($row,)+ $($binding($action),)? )+
        }

        fn rows_for_tab(tab: SettingsTab) -> &'static [SettingId] {
            use std::sync::LazyLock;
            static ROWS: LazyLock<[Vec<SettingId>; SettingsTab::ALL.len()]> = LazyLock::new(|| {
                SettingsTab::ALL.map(|tab| match tab {
                    $( SettingsTab::$tab => [$(SettingId::$row),+].into_iter()
                        $(.chain($action::ALL.into_iter().map(SettingId::$binding)))?
                        .collect(), )+
                })
            });
            &ROWS[tab.index()]
        }
    };
}

setting_rows! {
    Display => [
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
    ],
    Graphics => [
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
    ],
    Audio => [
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
    ],
    Keyboard => [
        KbmPanSens,
        KbmDragSensX,
        KbmDragSensY,
        KbmLinkDragXy,
        KbmZoomSens,
        KbmEdgeScrolling,
        KbmInvertDragX,
        KbmInvertDragY,
        KbmInvertZoom,
    ] + Keybind(GameAction),
    Controller => [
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
    ] + PadBind(GamepadAction),
    Gameplay => [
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
    ],
    Interface => [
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
    ],
    Accessibility => [
        ColorblindMode,
        ColorblindScope,
        ColorblindIntensity,
        HighContrastMode,
        UiTextSize,
        ReducedMotion,
        UrgentNeedCaptions,
        HoldToGrabTiming,
        AccessMonoAudio,
    ],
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
        SettingId::Keybind(act) => m(act.label(), "Primary & Secondary keyboard bindings. Click a slot or press Enter to rebind (Esc cancels, Del/Backspace clears; conflicts swap cleanly).", Keybind, LivePreview, Low, Low, Low),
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
        SettingId::PadBind(act) => m(act.label(), "Custom gamepad button assignment. Conflicts automatically swap with the displaced action.", GamepadBind, LivePreview, Low, Low, Low),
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

// ---------- Declarative Setting Binding Tables ----------

#[derive(Clone, Copy)]
enum PostHook {
    None,
    Gfx,
    Hud,
    LinkDragX,
    LinkDragY,
    LinkToggle,
    Mono,
}

impl PostHook {
    fn apply(self, d: &mut PlayerSettings) {
        match self {
            Self::None => {}
            Self::Gfx => d.graphics.sync_preset_from_subsettings(),
            Self::Hud => d.interface.sync_hud_preset(),
            Self::LinkDragX if d.kbm.link_drag_xy => {
                d.kbm.drag_sensitivity_y = d.kbm.drag_sensitivity_x;
            }
            Self::LinkDragY if d.kbm.link_drag_xy => {
                d.kbm.drag_sensitivity_x = d.kbm.drag_sensitivity_y;
            }
            Self::LinkToggle if d.kbm.link_drag_xy => {
                d.kbm.drag_sensitivity_y = d.kbm.drag_sensitivity_x;
            }
            Self::Mono => d.set_mono_audio(d.audio.mono_audio),
            _ => {}
        }
    }
}

#[derive(Clone, Copy)]
enum SliderSpec {
    U8 {
        get: fn(&PlayerSettings) -> u8,
        get_mut: fn(&mut PlayerSettings) -> &mut u8,
        min: u8,
        max: u8,
        drag_step: u8,
        key_step: u8,
        post: PostHook,
    },
    U16 {
        get: fn(&PlayerSettings) -> u16,
        get_mut: fn(&mut PlayerSettings) -> &mut u16,
        min: u16,
        max: u16,
        drag_step: u16,
        key_step: u16,
        post: PostHook,
    },
    Fps,
}

fn slider_spec(id: SettingId) -> Option<SliderSpec> {
    use PostHook::*;
    macro_rules! u8s {
        ($field:tt, $min:expr, $max:expr, $ds:expr, $ks:expr, $post:expr) => {
            Some(SliderSpec::U8 {
                get: |s| s.$field,
                get_mut: |s| &mut s.$field,
                min: $min,
                max: $max,
                drag_step: $ds,
                key_step: $ks,
                post: $post,
            })
        };
        ($a:ident . $b:ident, $min:expr, $max:expr, $ds:expr, $ks:expr, $post:expr) => {
            Some(SliderSpec::U8 {
                get: |s| s.$a.$b,
                get_mut: |s| &mut s.$a.$b,
                min: $min,
                max: $max,
                drag_step: $ds,
                key_step: $ks,
                post: $post,
            })
        };
    }
    macro_rules! u16s {
        ($a:ident . $b:ident, $min:expr, $max:expr, $ds:expr, $ks:expr, $post:expr) => {
            Some(SliderSpec::U16 {
                get: |s| s.$a.$b,
                get_mut: |s| &mut s.$a.$b,
                min: $min,
                max: $max,
                drag_step: $ds,
                key_step: $ks,
                post: $post,
            })
        };
    }
    match id {
        SettingId::GameplayFpsLimit => Some(SliderSpec::Fps),
        SettingId::IslandHatchLimit => u8s!(gameplay.island_hatch_limit, 0, MAX_ISLAND_HATCH_LIMIT, 1, 1, None),
        SettingId::Brightness => u8s!(display.brightness_percent, 0, 100, 1, 5, None),
        SettingId::SafeArea => u8s!(display.safe_area_percent, 85, 100, 1, 1, None),
        SettingId::Sharpening => u8s!(graphics.sharpening_percent, 0, 100, 5, 5, Gfx),
        SettingId::MasterVolume => u8s!(audio.master_volume, 0, 100, 1, 5, None),
        SettingId::MusicVolume => u8s!(audio.music_volume, 0, 100, 1, 5, None),
        SettingId::SfxVolume => u8s!(audio.sfx_volume, 0, 100, 1, 5, None),
        SettingId::VoiceVolume => u8s!(audio.voice_volume, 0, 100, 1, 5, None),
        SettingId::AmbientVolume => u8s!(audio.ambient_volume, 0, 100, 1, 5, None),
        SettingId::UiVolume => u8s!(audio.ui_volume, 0, 100, 1, 5, None),
        SettingId::KbmPanSens => u16s!(kbm.pan_sensitivity, 20, 300, 5, 10, None),
        SettingId::KbmDragSensX => u16s!(kbm.drag_sensitivity_x, 20, 300, 5, 10, LinkDragX),
        SettingId::KbmDragSensY => u16s!(kbm.drag_sensitivity_y, 20, 300, 5, 10, LinkDragY),
        SettingId::KbmZoomSens => u16s!(kbm.zoom_sensitivity, 20, 300, 5, 10, None),
        SettingId::PadSensX => u8s!(controller.stick_sensitivity_x, 10, 200, 5, 10, None),
        SettingId::PadSensY => u8s!(controller.stick_sensitivity_y, 10, 200, 5, 10, None),
        SettingId::PadLeftDeadInner => u8s!(controller.left_deadzone_inner, 0, 40, 1, 2, None),
        SettingId::PadLeftDeadOuter => u8s!(controller.left_deadzone_outer, 70, 100, 1, 2, None),
        SettingId::PadRightDeadInner => u8s!(controller.right_deadzone_inner, 0, 40, 1, 2, None),
        SettingId::PadRightDeadOuter => u8s!(controller.right_deadzone_outer, 70, 100, 1, 2, None),
        SettingId::PadTriggerDeadzone => u8s!(controller.trigger_deadzone, 0, 50, 1, 2, None),
        SettingId::PadVibrationIntensity => u8s!(controller.vibration_intensity, 0, 100, 5, 5, None),
        SettingId::UiScale => u8s!(interface.ui_scale_percent, 75, 150, 5, 5, None),
        SettingId::HudOpacity => u8s!(interface.hud_opacity_percent, 25, 100, 5, 5, None),
        SettingId::SubtitleBgOpacity => u8s!(interface.subtitle_bg_opacity_percent, 0, 100, 5, 10, None),
        SettingId::ColorblindIntensity => u8s!(accessibility.colorblind_intensity_percent, 0, 100, 5, 10, None),
        _ => Option::None,
    }
}

type ToggleSpec = (fn(&PlayerSettings) -> bool, fn(&mut PlayerSettings) -> &mut bool, PostHook);
fn toggle_spec(id: SettingId) -> Option<ToggleSpec> {
    use PostHook::*;
    macro_rules! tog {
        ($a:ident . $b:ident, $post:expr) => {
            Some((|s| s.$a.$b, |s| &mut s.$a.$b, $post))
        };
    }
    match id {
        SettingId::SoftContactShadows => tog!(graphics.soft_contact_shadows, Gfx),
        SettingId::Vignette => tog!(graphics.vignette, Gfx),
        SettingId::SpatialAudio => tog!(audio.spatial_audio, None),
        SettingId::MonoAudio | SettingId::AccessMonoAudio => tog!(audio.mono_audio, Mono),
        SettingId::MuteWhenUnfocused => tog!(audio.mute_when_unfocused, None),
        SettingId::KbmLinkDragXy => tog!(kbm.link_drag_xy, LinkToggle),
        SettingId::KbmEdgeScrolling => tog!(kbm.edge_scrolling, None),
        SettingId::KbmInvertDragX => tog!(kbm.invert_drag_x, None),
        SettingId::KbmInvertDragY => tog!(kbm.invert_drag_y, None),
        SettingId::KbmInvertZoom => tog!(kbm.invert_zoom, None),
        SettingId::PadInvertX => tog!(controller.invert_stick_x, None),
        SettingId::PadInvertY => tog!(controller.invert_stick_y, None),
        SettingId::PadInvertZoom => tog!(controller.invert_zoom, None),
        SettingId::PadVibrationEnabled => tog!(controller.vibration_enabled, None),
        SettingId::PauseOnFocusLoss => tog!(gameplay.pause_on_focus_loss, None),
        SettingId::AutoFollowSelection => tog!(gameplay.auto_follow_selection, None),
        SettingId::SmoothPortraitCamera => tog!(gameplay.smooth_portrait_camera, None),
        SettingId::ContextualHints => tog!(gameplay.contextual_hints, None),
        SettingId::Footprints => tog!(gameplay.field_signs_footprints, None),
        SettingId::CareSleepCues => tog!(gameplay.care_and_sleep_cues, None),
        SettingId::ShowStatusBar => tog!(interface.show_status_bar, Hud),
        SettingId::ShowCreaturePanel => tog!(interface.show_creature_panel, Hud),
        SettingId::ShowCareDock => tog!(interface.show_care_dock, Hud),
        SettingId::ShowCornerButtons => tog!(interface.show_corner_buttons, Hud),
        SettingId::ShowFocusLantern => tog!(interface.show_focus_lantern, Hud),
        SettingId::SubtitleSpeakerNames => tog!(interface.subtitle_speaker_names, None),
        SettingId::HighContrastMode => tog!(accessibility.high_contrast_mode, None),
        SettingId::ReducedMotion => tog!(accessibility.reduced_motion, None),
        SettingId::UrgentNeedCaptions => tog!(accessibility.urgent_need_captions, None),
        _ => Option::None,
    }
}

fn audio_bus_mute_ref(s: &mut PlayerSettings, id: SettingId) -> Option<&mut bool> {
    match id {
        SettingId::MasterVolume => Some(&mut s.audio.master_muted),
        SettingId::MusicVolume => Some(&mut s.audio.music_muted),
        SettingId::SfxVolume => Some(&mut s.audio.sfx_muted),
        SettingId::VoiceVolume => Some(&mut s.audio.voice_muted),
        SettingId::AmbientVolume => Some(&mut s.audio.ambient_muted),
        SettingId::UiVolume => Some(&mut s.audio.ui_muted),
        _ => None,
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
    if let Some(m) = audio_bus_mute_ref(s, id) {
        *m = !*m;
    }
}

// ---------- State & Modals ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SettingsModal {
    UnsavedChanges { selected: usize },
    DisplayRevertConfirm { selected: usize },
    ConfirmResetTab { selected: usize },
    ConfirmResetAll { selected: usize },
    CaptureKey { action: GameAction, slot: BindingSlotIndex },
    CaptureGamepad { action: GamepadAction },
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

impl SettingsUiState {
    pub(crate) fn on_open(&mut self) {
        *self = Self { tab: self.tab, last_panel_size: self.last_panel_size, ..Self::default() };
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

#[derive(Resource, Default)]
pub(super) struct SettingsInputCursors {
    pub accessible_reader: MessageCursor<ActionRequest>,
    pub nav_key_reader: MessageCursor<KeyboardInput>,
    wheel_reader: MessageCursor<MouseWheel>,
}

pub(super) fn on_enter_settings(world: &mut World) {
    world.init_resource::<SettingsUiState>();
    world.init_resource::<SettingsInputCursors>();
    let has_pending_revert =
        world.get_resource::<PlayerSettingsState>().is_some_and(|s| s.pending_display_revert.is_some());
    let mut ui = world.resource_mut::<SettingsUiState>();
    ui.on_open();
    if has_pending_revert {
        ui.active_modal = Some(SettingsModal::DisplayRevertConfirm { selected: 0 });
    }
    discard_settings_input(world);
}

fn discard_settings_input(world: &mut World) {
    world.resource_scope(|world, mut cursors: Mut<SettingsInputCursors>| {
        if let Some(m) = world.get_resource::<Messages<KeyboardInput>>() {
            cursors.nav_key_reader.clear(m);
        }
        if let Some(m) = world.get_resource::<Messages<ActionRequest>>() {
            cursors.accessible_reader.clear(m);
        }
        if let Some(m) = world.get_resource::<Messages<MouseWheel>>() {
            cursors.wheel_reader.clear(m);
        }
    });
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum FooterAction {
    Apply,
    ResetTab,
    ResetAll,
    Back,
}

// ---------- UI Mounting Builders ----------

fn acc_node(role: Role, label: &str) -> AccessibilityNode {
    let mut node = accesskit::Node::new(role);
    if !label.is_empty() {
        node.set_label(label);
    }
    node.set_hidden();
    match role {
        Role::Button | Role::Tab | Role::Switch => node.add_action(AccessibleAction::Click),
        Role::Slider => {
            node.add_action(AccessibleAction::Increment);
            node.add_action(AccessibleAction::Decrement);
            node.add_action(AccessibleAction::SetValue);
        }
        Role::Dialog => node.set_modal(),
        _ => {}
    }
    AccessibilityNode(node)
}

fn btn_node(height: f32) -> Node {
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

fn txt_bundle(s: &str, size: f32, color: Color) -> impl Bundle {
    (
        SettingsAccessNode,
        acc_node(Role::GenericContainer, ""),
        Text::new(s),
        TextFont::from_font_size(size),
        TextColor(color),
        Pickable::IGNORE,
    )
}

fn spawn_labeled_btn(
    parent: &mut ChildSpawner,
    extra: impl Bundle,
    lbl_extra: impl Bundle,
    accessibility: AccessibilityNode,
    height: f32,
    bg: Color,
    (text, font_px): (&str, f32),
) {
    parent
        .spawn((
            extra,
            SettingsAccessNode,
            Interaction::None,
            FocusPolicy::Block,
            accessibility,
            btn_node(height),
            BackgroundColor(bg),
            ink::bevel(true),
        ))
        .with_children(|b| {
            b.spawn((lbl_extra, txt_bundle(text, font_px, ink::PORCELAIN)));
        });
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
                    spawn_labeled_btn(
                        tabs,
                        (Name::new(format!("Settings Tab {}", tab.label())), SettingsTabBtn(tab)),
                        SettingsTabBtnLabel,
                        acc_node(Role::Tab, tab.full_title()),
                        28.0,
                        ink::WELL,
                        (tab.label(), 12.0),
                    );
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
                Node { display: Display::None, flex_shrink: 0.0, ..default() },
            ));

            // Middle Split: Left scrollable settings list + Right Inspector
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
                let mut scroll_acc = acc_node(Role::GenericContainer, "Settings Controls");
                scroll_acc.add_action(AccessibleAction::ScrollUp);
                scroll_acc.add_action(AccessibleAction::ScrollDown);
                split
                    .spawn((
                        Name::new("Settings Scroll List"),
                        SettingsRowsViewport,
                        SettingsAccessNode,
                        scroll_acc,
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

                // Inspector Pane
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
                        insp.spawn((SettingsInspectorTitle, txt_bundle("Display Mode", 14.0, ink::JADE)));
                        insp.spawn((
                            SettingsInspectorImpact,
                            txt_bundle("GPU: Low | CPU: Low | VRAM: Low", 11.5, Color::srgb(0.95, 0.80, 0.44)),
                        ));
                        insp.spawn((SettingsInspectorDesc, txt_bundle("", 12.0, ink::PORCELAIN)));

                        let swatch_strip = Node {
                            width: Val::Percent(100.0),
                            flex_direction: FlexDirection::Row,
                            column_gap: Val::Px(6.0),
                            padding: UiRect::all(Val::Px(4.0)),
                            border: UiRect::all(Val::Px(1.0)),
                            border_radius: BorderRadius::all(Val::Px(6.0)),
                            align_items: AlignItems::Center,
                            ..default()
                        };
                        let border = BorderColor::all(Color::srgb(0.22, 0.30, 0.30));
                        // Luma 3-swatch chart
                        insp.spawn((
                            SettingsAccessNode,
                            acc_node(Role::GenericContainer, "Brightness Reference"),
                            swatch_strip.clone(),
                            BackgroundColor(Color::srgb(0.03, 0.04, 0.04)),
                            border,
                        ))
                        .with_children(|r| {
                            r.spawn(txt_bundle("Luma", 10.0, Color::srgb(0.70, 0.78, 0.78)));
                            for i in 0..3 {
                                r.spawn((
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
                        // Colorblind 4-swatch chart
                        insp.spawn((
                            SettingsAccessNode,
                            acc_node(Role::GenericContainer, "Palette Preview"),
                            swatch_strip,
                            BackgroundColor(Color::srgb(0.05, 0.08, 0.09)),
                            border,
                        ))
                        .with_children(|r| {
                            r.spawn(txt_bundle("Tint", 10.0, Color::srgb(0.70, 0.78, 0.78)));
                            for i in 0..4 {
                                r.spawn((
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
                            border,
                        ))
                        .with_children(|p| {
                            p.spawn((
                                SettingsSubPreviewText,
                                txt_bundle("Pip: \"chirp-warm\" — \"Looking for berries.\"", 11.5, ink::PORCELAIN),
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
                    txt_bundle(
                        "Q/E Tabs | Arrows/WASD Nav & Adjust | Enter Select | Esc Back",
                        12.0,
                        Color::srgb(0.15, 0.22, 0.22),
                    ),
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
                            spawn_labeled_btn(
                                btns,
                                SettingsFooterBtn(act, idx),
                                SettingsFooterBtnLabel(act),
                                acc_node(Role::Button, label),
                                32.0,
                                ink::WELL,
                                (label, 12.5),
                            );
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
                        dialog.spawn((SettingsModalTitle, SettingsModalNode, txt_bundle("Confirm", 15.0, ink::JADE)));
                        dialog.spawn((SettingsModalBody, SettingsModalNode, txt_bundle("", 12.5, ink::PORCELAIN)));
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
                            .with_children(|r| {
                                for btn_idx in 0..3 {
                                    spawn_labeled_btn(
                                        r,
                                        (SettingsModalBtn(btn_idx), SettingsModalNode),
                                        (SettingsModalBtnLabel(btn_idx), SettingsModalNode),
                                        acc_node(Role::Button, "Action"),
                                        32.0,
                                        ink::WELL,
                                        ("OK", 12.5),
                                    );
                                }
                            });
                    });
            });
        });
}

fn spawn_setting_row(list: &mut ChildSpawner, idx: usize) {
    let row_inline = |gap: f32, hidden: bool| Node {
        display: if hidden { Display::None } else { Display::Flex },
        flex_direction: FlexDirection::Row,
        align_items: AlignItems::Center,
        column_gap: Val::Px(gap),
        ..default()
    };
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
        row.spawn((
            SettingsRowMember(idx),
            SettingsAccessNode,
            acc_node(Role::GenericContainer, ""),
            Node { flex_shrink: 1.0, ..row_inline(6.0, false) },
        ))
        .with_children(|left| {
            left.spawn((SettingsRowLabel(idx), SettingsRowMember(idx), txt_bundle("", 12.5, ink::PORCELAIN)));
            left.spawn((
                SettingsRowBadge(idx),
                SettingsRowMember(idx),
                txt_bundle("", 10.0, Color::srgb(0.95, 0.78, 0.42)),
            ));
        });

        row.spawn((
            SettingsRowMember(idx),
            SettingsAccessNode,
            acc_node(Role::GenericContainer, ""),
            Node { flex_shrink: 0.0, ..row_inline(4.0, false) },
        ))
        .with_children(|right| {
            // 1. Stepper / Toggle / Action wrap
            right
                .spawn((
                    SettingsRowStepWrap(idx),
                    SettingsRowMember(idx),
                    SettingsAccessNode,
                    acc_node(Role::GenericContainer, ""),
                    row_inline(4.0, false),
                ))
                .with_children(|wrap| {
                    for (dir, a11y_lbl, txt) in
                        [(-1, "Previous option", "<"), (0, "Value", ""), (1, "Next option", ">")]
                    {
                        if dir == 0 {
                            spawn_labeled_btn(
                                wrap,
                                (SettingsRowStepBtn { index: idx, dir }, SettingsRowMember(idx)),
                                (SettingsRowValueText(idx), SettingsRowMember(idx)),
                                acc_node(Role::Button, a11y_lbl),
                                26.0,
                                ink::GLASS,
                                (txt, 12.0),
                            );
                        } else {
                            spawn_labeled_btn(
                                wrap,
                                (SettingsRowStepBtn { index: idx, dir }, SettingsRowMember(idx)),
                                SettingsRowMember(idx),
                                acc_node(Role::Button, a11y_lbl),
                                26.0,
                                ink::GLASS,
                                (txt, 12.0),
                            );
                        }
                    }
                });

            // 2. Slider + optional Audio Mute wrap
            right
                .spawn((
                    SettingsRowSliderWrap(idx),
                    SettingsRowMember(idx),
                    SettingsAccessNode,
                    acc_node(Role::GenericContainer, ""),
                    row_inline(6.0, true),
                ))
                .with_children(|wrap| {
                    wrap.spawn((
                        SettingsRowValueText(idx),
                        SettingsRowMember(idx),
                        Node { width: Val::Px(64.0), flex_shrink: 0.0, ..default() },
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
                            Node { width: Val::Percent(50.0), height: Val::Percent(100.0), ..default() },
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
                        Node { width: Val::Px(66.0), ..btn_node(24.0) },
                        BackgroundColor(ink::GLASS),
                        ink::bevel(true),
                    ))
                    .with_children(|b| {
                        b.spawn((
                            SettingsRowMuteText(idx),
                            SettingsRowMember(idx),
                            txt_bundle("Mute", 10.5, ink::PORCELAIN),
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
                    row_inline(4.0, true),
                ))
                .with_children(|wrap| {
                    for (slot, a11y_lbl, txt) in
                        [(0, "Primary Binding", "-"), (1, "Secondary Binding", "-"), (2, "Clear Binding", "Clr")]
                    {
                        spawn_labeled_btn(
                            wrap,
                            (SettingsRowBindBtn { index: idx, slot }, SettingsRowMember(idx)),
                            (SettingsRowBindText { index: idx, slot }, SettingsRowMember(idx)),
                            acc_node(Role::Button, a11y_lbl),
                            24.0,
                            ink::GLASS,
                            (txt, 11.0),
                        );
                    }
                });
        });
    });
}

// ---------- Value Reading, Formatting & Mutation ----------

fn monitor_choices(monitors: &[DetectedMonitorInfo]) -> Vec<Option<String>> {
    let mut list = vec![None];
    for mon in monitors {
        if !list.iter().any(|e| e.as_deref() == Some(mon.name.as_str())) {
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
    let mut res = vec![(1280, 720), (1600, 900), (1920, 1080), (2560, 1080), (2560, 1440), (3440, 1440), (3840, 2160)];
    if let Some(mon) = selected_monitor {
        res.extend(mon.video_modes.iter().filter(|&&(w, h, _)| w >= 640 && h >= 360).map(|&(w, h, _)| (w, h)));
        res.push((mon.physical_size.x.max(640), mon.physical_size.y.max(360)));
        res.retain(|&(w, h)| w <= mon.physical_size.x.max(1280) && h <= mon.physical_size.y.max(720));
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
            rates.extend(mon.exclusive_modes().filter_map(|(w, h, hz)| ((w, h) == resolution).then_some(Some(hz))));
            rates.sort_unstable();
            rates.dedup();
            return rates;
        }
    }
    if let Some(mon) = selected_monitor {
        let mut detected: Vec<u32> =
            mon.video_modes.iter().filter_map(|&(w, h, hz)| ((w, h) == resolution && hz >= 30).then_some(hz)).collect();
        if detected.is_empty() {
            detected = mon.video_modes.iter().map(|m| m.2).filter(|&hz| hz >= 30).collect();
            detected.extend(mon.native_refresh_hz);
        } else if mon.physical_size == UVec2::new(resolution.0, resolution.1) {
            detected.extend(mon.native_refresh_hz);
        }
        detected.sort_unstable();
        detected.dedup();
        rates.extend(detected.into_iter().map(Some));
    } else {
        rates.extend([60, 120, 144, 165, 240].into_iter().map(Some));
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
    slice[if dir >= 0 { (pos + 1) % slice.len() } else { (pos + slice.len() - 1) % slice.len() }]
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

fn slider_numeric_spec(settings: &PlayerSettings, id: SettingId) -> Option<(f64, f64, f64, f64)> {
    Some(match slider_spec(id)? {
        SliderSpec::U8 { get, min, max, drag_step, .. } => {
            (f64::from(get(settings).clamp(min, max)), f64::from(min), f64::from(max), f64::from(drag_step))
        }
        SliderSpec::U16 { get, min, max, drag_step, .. } => {
            (f64::from(get(settings).clamp(min, max)), f64::from(min), f64::from(max), f64::from(drag_step))
        }
        SliderSpec::Fps => {
            let val = match settings.display.gameplay_fps_limit {
                FpsLimit::Fixed(fps) => f64::from(fps.clamp(30, 300)),
                FpsLimit::Unlimited => 305.0,
            };
            (val, 30.0, 305.0, 5.0)
        }
    })
}

fn slider_fraction(settings: &PlayerSettings, id: SettingId) -> Option<f32> {
    let (val, min, max, _) = slider_numeric_spec(settings, id)?;
    Some(((val - min) / (max - min).max(1.0)).clamp(0.0, 1.0) as f32)
}

fn apply_slider_fraction(settings: &mut PlayerSettings, id: SettingId, t: f32) {
    let t = t.clamp(0.0, 1.0);
    let Some(spec) = slider_spec(id) else { return };
    match spec {
        SliderSpec::U8 { get_mut, min, max, drag_step, post, .. } => {
            let raw = f32::from(min) + t * f32::from(max - min);
            *get_mut(settings) =
                (((raw / f32::from(drag_step)).round() as u8).saturating_mul(drag_step)).clamp(min, max);
            post.apply(settings);
        }
        SliderSpec::U16 { get_mut, min, max, drag_step, post, .. } => {
            let raw = f32::from(min) + t * f32::from(max - min);
            *get_mut(settings) =
                (((raw / f32::from(drag_step)).round() as u16).saturating_mul(drag_step)).clamp(min, max);
            post.apply(settings);
        }
        SliderSpec::Fps => {
            let v = 30.0 + t * 275.0;
            settings.display.gameplay_fps_limit = if v >= 303.0 {
                FpsLimit::Unlimited
            } else {
                FpsLimit::Fixed(((v / 5.0).round() as u16).saturating_mul(5).clamp(30, 300))
            };
        }
    }
    settings.sanitize();
}

fn apply_slider_numeric_value(settings: &mut PlayerSettings, id: SettingId, value: f64) {
    if !value.is_finite() {
        return;
    }
    let Some((_, min, max, step)) = slider_numeric_spec(settings, id) else { return };
    let stepped = (((value.clamp(min, max) - min) / step).round() * step + min).clamp(min, max);
    apply_slider_fraction(settings, id, ((stepped - min) / (max - min).max(1.0)) as f32);
}

fn value_label(settings_state: &PlayerSettingsState, id: SettingId) -> String {
    let s = &settings_state.draft;
    if let Some((get, _, _)) = toggle_spec(id) {
        return if get(s) { "On" } else { "Off" }.to_string();
    }
    if let Some(spec) = slider_spec(id) {
        return match id {
            SettingId::IslandHatchLimit => match s.gameplay.island_hatch_limit {
                0 => "Paused".to_string(),
                n => n.to_string(),
            },
            SettingId::GameplayFpsLimit => s.display.gameplay_fps_limit.label(),
            _ => match spec {
                SliderSpec::U8 { get, .. } => format!("{}%", get(s)),
                SliderSpec::U16 { get, .. } => format!("{}%", get(s)),
                SliderSpec::Fps => s.display.gameplay_fps_limit.label(),
            },
        };
    }
    match id {
        SettingId::DisplayMode => s.display.display_mode.label().to_string(),
        SettingId::Monitor => s.display.monitor_name.clone().unwrap_or_else(|| "Primary Display".into()),
        SettingId::Resolution if s.display.display_mode == DisplayMode::BorderlessWindowed => {
            format!("{}x{} (Desktop in Borderless)", s.display.resolution.0, s.display.resolution.1)
        }
        SettingId::Resolution => format!("{}x{}", s.display.resolution.0, s.display.resolution.1),
        SettingId::AspectRatio => s.display.aspect_ratio.label().to_string(),
        SettingId::RefreshRate => s.display.refresh_rate_hz.map_or_else(|| "Native".into(), |hz| format!("{hz} Hz")),
        SettingId::Vsync => s.display.vsync.label().to_string(),
        SettingId::MenuFpsLimit => s.display.menu_fps_limit.label().to_string(),
        SettingId::BackgroundFpsLimit => s.display.background_fps_limit.label().to_string(),
        SettingId::GraphicsPreset => s.graphics.preset.label().to_string(),
        SettingId::WorldScaleProfile => s.graphics.world_scale_profile.label().to_string(),
        SettingId::AntiAliasing => s.graphics.anti_aliasing.label().to_string(),
        SettingId::AnisotropicFiltering => s.graphics.anisotropic_filtering.label().to_string(),
        SettingId::ShadowQuality => s.graphics.shadow_quality.label().to_string(),
        SettingId::AmbientOcclusion => s.graphics.ambient_occlusion.label().to_string(),
        SettingId::AtmosphericFog => s.graphics.atmospheric_fog.label().to_string(),
        SettingId::ViewDistance => s.graphics.view_distance.label().to_string(),
        SettingId::FoliageDensity => s.graphics.foliage_density.label().to_string(),
        SettingId::EffectsQuality => s.graphics.effects_quality.label().to_string(),
        SettingId::WaterQuality => s.graphics.water_shader_quality.label().to_string(),
        SettingId::Tonemapping => s.graphics.tonemapping.label().to_string(),
        SettingId::DynamicRange => s.audio.dynamic_range.label().to_string(),
        SettingId::TestAudio => "Play Chime".into(),
        SettingId::PadButtonPrompts => s.controller.button_prompts.label().to_string(),
        SettingId::PadScheme => s.controller.control_scheme.label().to_string(),
        SettingId::PadResponseCurve => s.controller.response_curve.label().to_string(),
        SettingId::PadTestVibration => "Pulse".into(),
        SettingId::DefaultSpeed => s.gameplay.default_speed.label().to_string(),
        SettingId::AutoSave => s.gameplay.auto_save.label().to_string(),
        SettingId::DefaultCameraMode => s.gameplay.default_camera_mode.label().to_string(),
        SettingId::DefaultCameraDistance => s.gameplay.default_camera_distance.label().to_string(),
        SettingId::HudPreset => s.interface.hud_preset.label().to_string(),
        SettingId::SubtitlesMode => s.interface.subtitles_mode.label().to_string(),
        SettingId::SpeechFrequency => s.interface.speech_frequency.label().to_string(),
        SettingId::SubtitleSize => s.interface.subtitle_text_size.label().to_string(),
        SettingId::SubtitleColor => s.interface.subtitle_text_color.label().to_string(),
        SettingId::PerfOverlay => s.interface.performance_overlay.label().to_string(),
        SettingId::OverlayPosition => s.interface.overlay_position.label().to_string(),
        SettingId::ColorblindMode => s.accessibility.colorblind_mode.label().to_string(),
        SettingId::ColorblindScope => s.accessibility.colorblind_scope.label().to_string(),
        SettingId::UiTextSize => s.accessibility.ui_text_size.label().to_string(),
        SettingId::HoldToGrabTiming => s.accessibility.hold_to_grab_timing.label().to_string(),
        _ => String::new(),
    }
}

pub(crate) fn adjust_setting(
    state: &mut PlayerSettingsState,
    ui: &mut SettingsUiState,
    id: SettingId,
    dir: i8,
    audio: &mut Option<AudioEventQueue>,
) {
    let sel_mon = state.draft_selected_monitor().cloned();
    let d = &mut state.draft;
    if let Some((_, get_mut, post)) = toggle_spec(id) {
        let b = get_mut(d);
        *b = !*b;
        post.apply(d);
    } else if let Some(spec) = slider_spec(id) {
        match spec {
            SliderSpec::U8 { get_mut, min, max, key_step, post, .. } => {
                let v = get_mut(d);
                *v = step_u8(*v, min, max, key_step, dir);
                post.apply(d);
            }
            SliderSpec::U16 { get_mut, min, max, key_step, post, .. } => {
                let v = get_mut(d);
                *v = step_u16(*v, min, max, key_step, dir);
                post.apply(d);
            }
            SliderSpec::Fps => {
                const PRESETS: [FpsLimit; 9] = [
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
                let cur = d.display.gameplay_fps_limit;
                d.display.gameplay_fps_limit = if let Some(pos) = PRESETS.iter().position(|&p| p == cur) {
                    PRESETS
                        [if dir >= 0 { (pos + 1) % PRESETS.len() } else { (pos + PRESETS.len() - 1) % PRESETS.len() }]
                } else if let FpsLimit::Fixed(v) = cur {
                    if dir >= 0 {
                        PRESETS
                            .into_iter()
                            .find(|p| matches!(*p, FpsLimit::Fixed(f) if f > v))
                            .unwrap_or(FpsLimit::Unlimited)
                    } else {
                        PRESETS
                            .into_iter()
                            .rev()
                            .find(|p| matches!(*p, FpsLimit::Fixed(f) if f < v))
                            .unwrap_or(FpsLimit::Unlimited)
                    }
                } else {
                    FpsLimit::Fixed(if dir >= 0 { 120 } else { 60 })
                };
            }
        }
    } else {
        macro_rules! step_enum {
            ($field:expr, $ty:ty) => {
                $field = cycle_slice(&<$ty>::ALL, $field, dir)
            };
            ($field:expr, $ty:ty, gfx) => {{
                step_enum!($field, $ty);
                d.graphics.sync_preset_from_subsettings();
            }};
        }
        match id {
            SettingId::DisplayMode => {
                step_enum!(d.display.display_mode, DisplayMode);
                if let Some(mon) = &sel_mon {
                    mon.constrain_exclusive_mode(&mut d.display);
                }
            }
            SettingId::Monitor => {
                let choices = monitor_choices(&state.monitors);
                let pos = choices.iter().position(|c| *c == d.display.monitor_name).unwrap_or(0);
                let next = if dir >= 0 { (pos + 1) % choices.len() } else { (pos + choices.len() - 1) % choices.len() };
                d.display.monitor_name = choices[next].clone();
                let next_mon = match d.display.monitor_name.as_deref() {
                    Some(name) => state.monitors.iter().find(|m| m.name == name),
                    None => state.monitors.iter().find(|m| m.is_primary).or_else(|| state.monitors.first()),
                };
                if let Some(mon) = next_mon {
                    let native = (mon.physical_size.x.max(640), mon.physical_size.y.max(360));
                    mon.constrain_exclusive_mode(&mut d.display);
                    if !resolution_choices(Some(mon), native, d.display.display_mode).contains(&d.display.resolution) {
                        d.display.resolution = native;
                    }
                    let valid_rates = refresh_choices(Some(mon), d.display.resolution, None, d.display.display_mode);
                    if d.display.refresh_rate_hz.is_some_and(|hz| !valid_rates.contains(&Some(hz))) {
                        d.display.refresh_rate_hz = None;
                    }
                }
            }
            SettingId::Resolution => {
                let choices = resolution_choices(sel_mon.as_ref(), d.display.resolution, d.display.display_mode);
                d.display.resolution = cycle_slice(&choices, d.display.resolution, dir);
                if let Some(mon) = sel_mon.as_ref() {
                    let valid_rates = refresh_choices(Some(mon), d.display.resolution, None, d.display.display_mode);
                    if d.display.refresh_rate_hz.is_some_and(|hz| !valid_rates.contains(&Some(hz))) {
                        d.display.refresh_rate_hz = None;
                    }
                }
            }
            SettingId::AspectRatio => step_enum!(d.display.aspect_ratio, AspectRatioMode),
            SettingId::RefreshRate => {
                let choices = refresh_choices(
                    sel_mon.as_ref(),
                    d.display.resolution,
                    d.display.refresh_rate_hz,
                    d.display.display_mode,
                );
                d.display.refresh_rate_hz = cycle_slice(&choices, d.display.refresh_rate_hz, dir);
            }
            SettingId::Vsync => step_enum!(d.display.vsync, VSyncMode),
            SettingId::MenuFpsLimit => step_enum!(d.display.menu_fps_limit, MenuFpsLimit),
            SettingId::BackgroundFpsLimit => step_enum!(d.display.background_fps_limit, BackgroundFpsLimit),
            SettingId::GraphicsPreset => {
                let base =
                    if d.graphics.preset == GraphicsPreset::Custom { GraphicsPreset::High } else { d.graphics.preset };
                d.graphics.apply_preset(cycle_slice(&GraphicsPreset::SELECTABLE, base, dir));
            }
            SettingId::WorldScaleProfile => {
                d.graphics.world_scale_profile =
                    cycle_slice(ProductionFrontendProfileId::all(), d.graphics.world_scale_profile, dir);
            }
            SettingId::AntiAliasing => step_enum!(d.graphics.anti_aliasing, AntiAliasingMode, gfx),
            SettingId::AnisotropicFiltering => step_enum!(d.graphics.anisotropic_filtering, AnisotropicLevel, gfx),
            SettingId::ShadowQuality => step_enum!(d.graphics.shadow_quality, ShadowQuality, gfx),
            SettingId::AmbientOcclusion => step_enum!(d.graphics.ambient_occlusion, QualityLevelWithOff, gfx),
            SettingId::AtmosphericFog => step_enum!(d.graphics.atmospheric_fog, QualityLevelWithOff, gfx),
            SettingId::ViewDistance => step_enum!(d.graphics.view_distance, QualityLevel, gfx),
            SettingId::FoliageDensity => step_enum!(d.graphics.foliage_density, ShadowQuality, gfx),
            SettingId::EffectsQuality => step_enum!(d.graphics.effects_quality, QualityLevelWithOff, gfx),
            SettingId::WaterQuality => step_enum!(d.graphics.water_shader_quality, QualityLevel, gfx),
            SettingId::Tonemapping => step_enum!(d.graphics.tonemapping, TonemappingMode, gfx),
            SettingId::DynamicRange => step_enum!(d.audio.dynamic_range, DynamicRangeMode),
            SettingId::TestAudio => {
                if let Some(q) = audio {
                    q.push(AudioCue::TestTone);
                }
                return;
            }
            SettingId::Keybind(action) => {
                if ui.sub_slot == 2 {
                    d.kbm.clear_key(action, BindingSlotIndex::Primary);
                    d.kbm.clear_key(action, BindingSlotIndex::Secondary);
                } else {
                    let slot = if ui.sub_slot == 1 { BindingSlotIndex::Secondary } else { BindingSlotIndex::Primary };
                    ui.active_modal = Some(SettingsModal::CaptureKey { action, slot });
                    ui.release_gate = true;
                }
            }
            SettingId::PadButtonPrompts => step_enum!(d.controller.button_prompts, ControllerPromptStyle),
            SettingId::PadScheme => {
                let next = cycle_slice(
                    &[ControllerScheme::Default, ControllerScheme::Southpaw],
                    d.controller.control_scheme,
                    dir,
                );
                d.controller.set_control_scheme(next);
            }
            SettingId::PadResponseCurve => step_enum!(d.controller.response_curve, StickResponseCurve),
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
            SettingId::DefaultSpeed => step_enum!(d.gameplay.default_speed, DefaultPlaybackSpeed),
            SettingId::AutoSave => step_enum!(d.gameplay.auto_save, AutoSaveFrequency),
            SettingId::DefaultCameraMode => step_enum!(d.gameplay.default_camera_mode, CameraViewMode),
            SettingId::DefaultCameraDistance => step_enum!(d.gameplay.default_camera_distance, CameraDistancePreset),
            SettingId::HudPreset => {
                let base =
                    if d.interface.hud_preset == HudPreset::Custom { HudPreset::Full } else { d.interface.hud_preset };
                d.interface.apply_hud_preset(cycle_slice(
                    &[HudPreset::Full, HudPreset::Minimal, HudPreset::Off],
                    base,
                    dir,
                ));
            }
            SettingId::SubtitlesMode => step_enum!(d.interface.subtitles_mode, SubtitlesMode),
            SettingId::SpeechFrequency => step_enum!(d.interface.speech_frequency, SpeechFrequencySetting),
            SettingId::SubtitleSize => step_enum!(d.interface.subtitle_text_size, SubtitleSize),
            SettingId::SubtitleColor => step_enum!(d.interface.subtitle_text_color, SubtitleColor),
            SettingId::PerfOverlay => step_enum!(d.interface.performance_overlay, PerformanceOverlayMode),
            SettingId::OverlayPosition => step_enum!(d.interface.overlay_position, OverlayCorner),
            SettingId::ColorblindMode => step_enum!(d.accessibility.colorblind_mode, ColorblindMode),
            SettingId::ColorblindScope => step_enum!(d.accessibility.colorblind_scope, ColorblindScope),
            SettingId::UiTextSize => step_enum!(d.accessibility.ui_text_size, UiTextSize),
            SettingId::HoldToGrabTiming => step_enum!(d.accessibility.hold_to_grab_timing, HoldTimingMode),
            _ => {}
        }
    }
    state.draft.sanitize();
    if let Some(q) = audio {
        q.push(AudioCue::UiToggle);
    }
}

// ---------- Input Handling (Zero-clone snapshot!) ----------

struct KeySnap {
    any_pressed: bool,
    esc: bool,
    tab: bool,
    del_or_bs: bool,
    up: bool,
    down: bool,
    left: bool,
    right: bool,
    key_q: bool,
    key_e: bool,
    key_m: bool,
    enter_fresh: bool,
    capture_key: Option<KeyCode>,
}

impl KeySnap {
    fn read(
        kb: &ButtonInput<KeyCode>,
        key_msgs: &[KeyboardInput],
        window_id: Option<Entity>,
        need_capture: bool,
    ) -> Self {
        let jp = |k| kb.just_pressed(k);
        let enter_fresh = [KeyCode::Enter, KeyCode::NumpadEnter, KeyCode::Space].into_iter().any(|key| {
            if !jp(key) {
                return false;
            }
            let mut presses =
                key_msgs.iter().filter(|m| m.key_code == key && m.state == ButtonState::Pressed).peekable();
            presses.peek().is_none() || presses.any(|m| !m.repeat && window_id.is_none_or(|w| m.window == w))
        });
        let capture_key = need_capture
            .then(|| {
                kb.get_just_pressed()
                    .copied()
                    .find(|&c| matches!(c, KeyCode::F2 | KeyCode::F12) || keycode_to_bindable(c).is_some())
            })
            .flatten();
        Self {
            any_pressed: kb.get_pressed().next().is_some(),
            esc: jp(KeyCode::Escape),
            tab: jp(KeyCode::Tab),
            del_or_bs: jp(KeyCode::Delete) || jp(KeyCode::Backspace),
            up: jp(KeyCode::ArrowUp) || jp(KeyCode::KeyW),
            down: jp(KeyCode::ArrowDown) || jp(KeyCode::KeyS),
            left: jp(KeyCode::ArrowLeft) || jp(KeyCode::KeyA),
            right: jp(KeyCode::ArrowRight) || jp(KeyCode::KeyD),
            key_q: jp(KeyCode::KeyQ),
            key_e: jp(KeyCode::KeyE),
            key_m: jp(KeyCode::KeyM),
            enter_fresh,
            capture_key,
        }
    }
}

fn pressed_control<T: Component>(world: &mut World, left_pressed: bool) -> Option<&T> {
    if !left_pressed {
        return None;
    }
    world
        .query::<(&T, Ref<Interaction>)>()
        .iter(world)
        .find_map(|(c, i)| (i.is_changed() && *i == Interaction::Pressed).then_some(c))
}

fn requested_control<T: Component>(world: &World, target: u64) -> Option<&T> {
    world.get::<T>(Entity::try_from_bits(target)?)
}

pub(super) fn handle_input(world: &mut World) {
    if !world.get_resource::<MenuState>().is_some_and(|m| m.screen == Screen::Settings) {
        return;
    }
    world.init_resource::<SettingsUiState>();
    world.init_resource::<SettingsInputCursors>();

    let primary = world.query_filtered::<(Entity, &Window), With<PrimaryWindow>>().iter(world).next();
    if primary.is_some_and(|(_, w)| !w.focused) {
        discard_settings_input(world);
        let mut ui = world.resource_mut::<SettingsUiState>();
        ui.dragging_slider = None;
        ui.capture_back_pad = None;
        ui.capture_back_hold_secs = 0.0;
        ui.gp_repeat_timer = 0.0;
        ui.gp_repeat_direction = IVec2::ZERO;
        return;
    }
    let window_id = primary.map(|(e, _)| e);
    let cursor = primary.and_then(|(_, w)| w.physical_cursor_position());
    let (left_down, left_pressed, left_released) = {
        let m = world.resource::<ButtonInput<MouseButton>>();
        (m.pressed(MouseButton::Left), m.just_pressed(MouseButton::Left), m.just_released(MouseButton::Left))
    };
    let dt = world.get_resource::<Time>().map_or(0.016, Time::delta_secs);

    // Sync pending display revert modal state
    let has_pending_revert =
        world.get_resource::<PlayerSettingsState>().is_some_and(|s| s.pending_display_revert.is_some());
    {
        let mut ui = world.resource_mut::<SettingsUiState>();
        if has_pending_revert && !matches!(ui.active_modal, Some(SettingsModal::DisplayRevertConfirm { .. })) {
            ui.active_modal = Some(SettingsModal::DisplayRevertConfirm { selected: 0 });
        } else if !has_pending_revert && matches!(ui.active_modal, Some(SettingsModal::DisplayRevertConfirm { .. })) {
            ui.active_modal = None;
            ui.exit_after_display_confirm = false;
            ui.release_gate = true;
            discard_settings_input(world);
            return;
        }
    }

    let need_capture =
        matches!(world.resource::<SettingsUiState>().active_modal, Some(SettingsModal::CaptureKey { .. }));
    let (key_msgs, acc_reqs, wheel_lines, measured, acc_viewport_id, units, viewport_origin_x) = {
        let key_msgs: Vec<KeyboardInput> = world.resource_scope(|world, mut cursors: Mut<SettingsInputCursors>| {
            world
                .get_resource::<Messages<KeyboardInput>>()
                .map(|m| cursors.nav_key_reader.read(m).cloned().collect())
                .unwrap_or_default()
        });
        let acc_reqs: Vec<(u64, AccessibleAction, Option<accesskit::ActionData>)> =
            world.resource_scope(|world, mut cursors: Mut<SettingsInputCursors>| {
                world
                    .get_resource::<Messages<ActionRequest>>()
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
            .map(|(e, n, tf)| (e.to_bits(), *n, *tf));
        let acc_viewport_id = viewport.map(|v| v.0);
        let measured = viewport.filter(|(_, n, _)| n.size().y > 0.0);
        let units = measured.map_or(1.0, |(_, n, _)| n.inverse_scale_factor());
        let viewport_origin_x = world
            .query_filtered::<&ComputedUiTargetCamera, With<SettingsRootMarker>>()
            .iter(world)
            .next()
            .and_then(ComputedUiTargetCamera::get)
            .and_then(|e| world.get::<Camera>(e))
            .and_then(|c| c.viewport.as_ref())
            .map_or(0.0, |v| v.physical_position.x as f32);
        let wheel_lines: f32 = world.resource_scope(|world, mut cursors: Mut<SettingsInputCursors>| {
            let Some(m) = world.get_resource::<Messages<MouseWheel>>() else { return 0.0 };
            cursors
                .wheel_reader
                .read(m)
                .filter(|ev| ev.y.is_finite() && window_id.is_none_or(|w| ev.window == w))
                .map(|ev| match ev.unit {
                    bevy::input::mouse::MouseScrollUnit::Line => ev.y * 36.0,
                    bevy::input::mouse::MouseScrollUnit::Pixel => ev.y * units,
                })
                .sum()
        });
        (key_msgs, acc_reqs, wheel_lines, measured, acc_viewport_id, units, viewport_origin_x)
    };
    let keys = KeySnap::read(world.resource::<ButtonInput<KeyCode>>(), &key_msgs, window_id, need_capture);

    let tab_click = pressed_control::<SettingsTabBtn>(world, left_pressed).map(|b| b.0);
    let footer_click = pressed_control::<SettingsFooterBtn>(world, left_pressed).map(|b| (b.0, b.1));
    let modal_click = pressed_control::<SettingsModalBtn>(world, left_pressed).map(|b| b.0);
    let step_click = pressed_control::<SettingsRowStepBtn>(world, left_pressed).map(|b| (b.index, b.dir));
    let mute_click = pressed_control::<SettingsRowMuteBtn>(world, left_pressed).map(|b| b.0);
    let bind_click = pressed_control::<SettingsRowBindBtn>(world, left_pressed).map(|b| (b.index, b.slot));
    let slider_pressed_row = pressed_control::<SettingsSliderTrack>(world, left_pressed).map(|s| s.0);
    let row_hovered = world
        .query::<(&SettingsRow, &Interaction)>()
        .iter(world)
        .find_map(|(r, i)| (*i != Interaction::None).then_some(r.0));

    let mut ui = world.remove_resource::<SettingsUiState>().unwrap_or_default();
    let mut audio = world.remove_resource::<AudioEventQueue>();
    let mut settings_opt = world.remove_resource::<PlayerSettingsState>();
    let mut exit_to_main = false;

    // Collect gamepad inputs
    let shortcuts = PadShortcuts::new(settings_opt.as_ref().map(|s| &s.draft.controller));
    let confirm_btn = shortcuts.confirm.map(bindable_to_gamepad_button);
    let back_btn = shortcuts.back.map(bindable_to_gamepad_button);
    let (mut gp_confirm, mut back_pressed_by, mut gp_tab_next, mut gp_tab_prev, mut gp_apply, mut gp_reset_tab) =
        (false, None, false, false, false, false);
    let (mut gp_dpad_x, mut gp_dpad_y, mut nav_stick, mut gp_any_bind) = (0_i8, 0_i8, Vec2::ZERO, None);
    const ALL_GP_BTNS: [GamepadButton; 16] = [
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
    ];
    for (entity, pad) in world.query::<(Entity, &Gamepad)>().iter(world) {
        gp_confirm |= confirm_btn.is_some_and(|b| pad.just_pressed(b));
        if back_btn.is_some_and(|b| pad.just_pressed(b)) {
            back_pressed_by = Some(entity);
        }
        let is_cb = |b| Some(b) == confirm_btn || Some(b) == back_btn;
        gp_tab_prev |= pad.just_pressed(bindable_to_gamepad_button(shortcuts.prev));
        gp_tab_next |= pad.just_pressed(bindable_to_gamepad_button(shortcuts.next));
        gp_apply |= shortcuts.apply.is_some_and(|b| pad.just_pressed(bindable_to_gamepad_button(b)));
        gp_reset_tab |= shortcuts.reset.is_some_and(|b| pad.just_pressed(bindable_to_gamepad_button(b)));
        let nav = |b| !is_cb(b) && pad.just_pressed(b);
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
        if gp_any_bind.is_none() {
            gp_any_bind = ALL_GP_BTNS.into_iter().find(|&b| pad.just_pressed(b)).and_then(gamepad_button_to_bindable);
        }
    }
    let dir = if nav_stick.abs().max_element() <= 0.55 {
        IVec2::ZERO
    } else if nav_stick.y.abs() >= nav_stick.x.abs() {
        IVec2::new(0, -nav_stick.y.signum() as i32)
    } else {
        IVec2::new(nav_stick.x.signum() as i32, 0)
    };
    if dir != ui.gp_repeat_direction {
        ui.gp_repeat_timer = 0.0;
        ui.gp_repeat_direction = dir;
    }
    if dir != IVec2::ZERO {
        ui.gp_repeat_timer -= dt;
        if ui.gp_repeat_timer <= 0.0 {
            ui.gp_repeat_timer = 0.20;
            if gp_dpad_x == 0 && gp_dpad_y == 0 {
                gp_dpad_x = dir.x as i8;
                gp_dpad_y = dir.y as i8;
            }
        }
    }
    let gp_back = back_pressed_by.is_some();

    if let Some(mut settings) = settings_opt.take() {
        let previous_focus = (ui.tab, ui.focus_zone, ui.selected_row);
        let current_rows = rows_for_tab(ui.tab);
        let row_shortcut = match current_rows.get(ui.selected_row) {
            Some(SettingId::Keybind(_) | SettingId::PadBind(_)) => keys.del_or_bs,
            Some(id) if keys.key_m => matches!(meta(*id).kind, ControlKind::AudioBus),
            _ => false,
        };
        let keyboard_nav = keys.up
            || keys.down
            || keys.left
            || keys.right
            || keys.tab
            || keys.enter_fresh
            || row_shortcut
            || gp_dpad_x != 0
            || gp_dpad_y != 0
            || gp_confirm;
        if keyboard_nav {
            ui.hovered_row = None;
        } else if cursor != ui.last_cursor || row_hovered.is_none() || wheel_lines.abs() > 0.1 || left_pressed {
            ui.hovered_row = row_hovered;
        }
        ui.last_cursor = cursor;

        if ui.release_gate {
            if !left_down && !keys.any_pressed {
                ui.release_gate = false;
            } else if ui.active_modal.is_none() {
                world.insert_resource(settings);
                if let Some(a) = audio {
                    world.insert_resource(a);
                }
                world.insert_resource(ui);
                return;
            }
        }

        let max_scroll = measured.map_or_else(
            || (current_rows.len() as f32 * ROW_STRIDE_PX - 220.0).max(0.0),
            |(_, n, _)| ((n.content_size().y - n.size().y) * units).max(0.0),
        );
        let original_scroll = ui.scroll_y.clamp(0.0, max_scroll);
        ui.scroll_y = original_scroll;

        let footer_request = footer_click.or_else(|| {
            acc_reqs.iter().find_map(|&(t, a, _)| {
                (a == AccessibleAction::Click)
                    .then(|| requested_control::<SettingsFooterBtn>(world, t).map(|b| (b.0, b.1)))
                    .flatten()
            })
        });
        let tab_request = tab_click.map(|t| (t, true)).or_else(|| {
            acc_reqs.iter().find_map(|&(t, a, _)| {
                let tab = requested_control::<SettingsTabBtn>(world, t)?.0;
                match a {
                    AccessibleAction::Focus if tab != ui.tab => Some((tab, false)),
                    AccessibleAction::Click => Some((tab, true)),
                    _ => None,
                }
            })
        });

        if let Some(modal) = ui.active_modal {
            handle_modal_input(
                world,
                modal,
                &mut settings,
                &mut ui,
                &mut audio,
                &mut exit_to_main,
                &keys,
                &acc_reqs,
                modal_click,
                gp_dpad_x,
                gp_confirm,
                gp_back,
                back_pressed_by,
                gp_any_bind,
                dt,
            );
        } else if keys.esc || gp_back {
            trigger_footer(FooterAction::Back, &mut settings, &mut ui, &mut audio, &mut exit_to_main);
        } else if let Some((action, index)) = footer_request {
            ui.selected_footer = index;
            ui.focus_zone = FocusZone::Footer;
            ui.dragging_slider = None;
            trigger_footer(action, &mut settings, &mut ui, &mut audio, &mut exit_to_main);
        } else if let Some((tab, click)) = tab_request {
            ui.select_tab(tab);
            if click {
                if let Some(a) = &mut audio {
                    a.push(AudioCue::UiClick);
                }
            }
        } else {
            // Slider drag
            if let Some(idx) = slider_pressed_row {
                if let Some(&id) = current_rows.get(idx) {
                    ui.dragging_slider = Some(id);
                    ui.selected_row = idx;
                    ui.focus_zone = FocusZone::Rows;
                }
            }
            if let (Some(drag_id), Some(cur)) = (ui.dragging_slider, cursor.filter(|_| left_down || left_released)) {
                if let Some(pos) = current_rows.iter().position(|&r| r == drag_id) {
                    if let Some((_, cnode, ctf)) = world
                        .query::<(&SettingsSliderTrack, &ComputedNode, &UiGlobalTransform)>()
                        .iter(world)
                        .find(|(t, _, _)| t.0 == pos)
                    {
                        let size_x = cnode.size().x.max(1.0);
                        let t = (((cur.x - viewport_origin_x) - (ctf.translation.x - size_x * 0.5)) / size_x)
                            .clamp(0.0, 1.0);
                        apply_slider_fraction(&mut settings.draft, drag_id, t);
                        if left_pressed {
                            if let Some(a) = &mut audio {
                                a.push(AudioCue::UiClick);
                            }
                        }
                    }
                }
            }
            if !left_down {
                ui.dragging_slider = None;
            }
            if wheel_lines.abs() > 0.1 && ui.dragging_slider.is_none() {
                ui.scroll_y = (ui.scroll_y - wheel_lines).clamp(0.0, max_scroll);
            }

            // AccessKit row actions
            handle_accesskit_rows(
                world,
                &acc_reqs,
                acc_viewport_id,
                current_rows,
                max_scroll,
                &mut settings,
                &mut ui,
                &mut audio,
            );

            // Pointer clicks
            if let Some((idx, dir)) = step_click {
                if let Some(&id) = current_rows.get(idx) {
                    ui.selected_row = idx;
                    ui.focus_zone = FocusZone::Rows;
                    adjust_setting(&mut settings, &mut ui, id, if dir == 0 { 1 } else { dir }, &mut audio);
                }
            }
            if let Some(idx) = mute_click {
                if let Some(&id) = current_rows.get(idx) {
                    ui.selected_row = idx;
                    toggle_audio_bus_mute(&mut settings.draft, id);
                    if let Some(a) = &mut audio {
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

            // Keyboard & Gamepad nav
            handle_nav_input(
                current_rows,
                &keys,
                gp_tab_next,
                gp_tab_prev,
                gp_apply,
                gp_reset_tab,
                gp_dpad_x,
                gp_dpad_y,
                gp_confirm,
                &mut settings,
                &mut ui,
                &mut audio,
                &mut exit_to_main,
            );

            // Keep keyboard-focused row scrolled into view
            if ui.tab == previous_focus.0
                && ui.focus_zone == FocusZone::Rows
                && (previous_focus != (ui.tab, ui.focus_zone, ui.selected_row) || keyboard_nav)
            {
                if let Some((_, view, tf)) = measured {
                    if let Some((_, row, pos)) = world
                        .query::<(&SettingsRow, &ComputedNode, &UiGlobalTransform)>()
                        .iter(world)
                        .find(|(r, _, _)| r.0 == ui.selected_row)
                    {
                        let center = (pos.translation.y - tf.translation.y) * units;
                        let room = ((view.size().y - row.size().y) * units * 0.5 - 6.0).max(0.0);
                        ui.scroll_y = (original_scroll + center - center.clamp(-room, room)).clamp(0.0, max_scroll);
                    }
                }
            }
        }
        world.insert_resource(settings);
    } else {
        if ui.release_gate && !left_down && !keys.any_pressed {
            ui.release_gate = false;
        }
        let back_acc = acc_reqs.iter().any(|&(t, a, _)| {
            a == AccessibleAction::Click
                && requested_control::<SettingsFooterBtn>(world, t).is_some_and(|b| b.0 == FooterAction::Back)
        });
        if back_acc
            || footer_click.is_some_and(|(f, _)| f == FooterAction::Back)
            || (!ui.release_gate && (keys.esc || gp_back))
        {
            exit_to_main = true;
            if let Some(a) = &mut audio {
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
        menu.release_gate = left_down || keys.any_pressed;
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_modal_input(
    world: &World,
    modal: SettingsModal,
    settings: &mut PlayerSettingsState,
    ui: &mut SettingsUiState,
    audio: &mut Option<AudioEventQueue>,
    exit_to_main: &mut bool,
    keys: &KeySnap,
    acc_reqs: &[(u64, AccessibleAction, Option<accesskit::ActionData>)],
    modal_click: Option<usize>,
    gp_dpad_x: i8,
    gp_confirm: bool,
    gp_back: bool,
    back_pressed_by: Option<Entity>,
    gp_any_bind: Option<BindableGamepadButton>,
    dt: f32,
) {
    ui.dragging_slider = None;
    let mut close_modal = false;
    let modal_acc_focus = acc_reqs.iter().find_map(|&(t, a, _)| {
        (a == AccessibleAction::Focus).then(|| requested_control::<SettingsModalBtn>(world, t).map(|b| b.0)).flatten()
    });
    let (prev_sel, cancel_idx) = match modal {
        SettingsModal::UnsavedChanges { selected } => (selected, 2),
        SettingsModal::DisplayRevertConfirm { selected }
        | SettingsModal::ConfirmResetTab { selected }
        | SettingsModal::ConfirmResetAll { selected } => (selected, 1),
        SettingsModal::CaptureKey { .. } | SettingsModal::CaptureGamepad { .. } => (0, 0),
    };
    let modal_acc_hit = acc_reqs
        .iter()
        .filter_map(|&(t, a, _)| {
            (a == AccessibleAction::Click)
                .then(|| requested_control::<SettingsModalBtn>(world, t).map(|b| b.0))
                .flatten()
        })
        .filter(|&i| i <= cancel_idx)
        .min_by_key(|&i| i != cancel_idx);
    let choice = |sel: usize| -> Option<usize> {
        if keys.esc || gp_back || modal_click == Some(cancel_idx) || modal_acc_hit == Some(cancel_idx) {
            return Some(cancel_idx);
        }
        modal_click.or(modal_acc_hit).or(((keys.enter_fresh || gp_confirm) && sel == prev_sel).then_some(sel))
    };
    let step_sel = |sel: usize, count: usize| -> usize {
        if let Some(f) = modal_acc_focus.filter(|&i| i < count) {
            f
        } else if keys.left || gp_dpad_x < 0 {
            (sel + count - 1) % count
        } else if keys.right || gp_dpad_x > 0 {
            (sel + 1) % count
        } else {
            sel
        }
    };

    match modal {
        SettingsModal::CaptureKey { action, slot } => {
            if keys.esc || gp_back || modal_click.is_some() || modal_acc_hit.is_some() {
                close_modal = true;
                if let Some(a) = audio {
                    a.push(AudioCue::UiBack);
                }
            } else if keys.del_or_bs {
                settings.draft.kbm.clear_key(action, slot);
                ui.last_conflict_notice = Some(format!("Cleared {} bind", action.label()));
                close_modal = true;
            } else if let Some(code) = keys.capture_key {
                if matches!(code, KeyCode::F2 | KeyCode::F12) {
                    ui.last_conflict_notice =
                        Some("F2 renames a creature and F12 takes a screenshot. Choose another key.".into());
                } else if let Some(bk) = keycode_to_bindable(code) {
                    ui.last_conflict_notice = settings.draft.kbm.rebind_key(action, slot, bk);
                    if let Some(a) = audio {
                        a.push(AudioCue::UiConfirm);
                    }
                }
                close_modal = true;
            }
        }
        SettingsModal::CaptureGamepad { action } => {
            let back_bind = settings.draft.controller.button_for(GamepadAction::Back);
            if keys.esc || modal_click.is_some() || modal_acc_hit.is_some() {
                close_modal = true;
                if let Some(a) = audio {
                    a.push(AudioCue::UiBack);
                }
            } else if keys.del_or_bs {
                settings.draft.controller.clear_button(action);
                ui.last_conflict_notice = Some(format!("Cleared {}", action.label()));
                close_modal = true;
            } else if let Some(btn) = gp_any_bind.filter(|&b| Some(b) != back_bind) {
                ui.last_conflict_notice = settings.draft.controller.rebind_button(action, btn);
                close_modal = true;
                if let Some(a) = audio {
                    a.push(AudioCue::UiConfirm);
                }
            } else if let (Some(id), Some(btn)) = (ui.capture_back_pad.or(back_pressed_by), back_bind) {
                if ui.capture_back_pad.is_some() {
                    ui.capture_back_hold_secs += dt;
                }
                let button = bindable_to_gamepad_button(btn);
                let pad = world.get::<Gamepad>(id);
                if ui.capture_back_hold_secs >= 0.45 || pad.is_none() {
                    close_modal = true;
                    if let Some(a) = audio {
                        a.push(AudioCue::UiBack);
                    }
                } else if pad.is_some_and(|p| p.just_released(button)) {
                    ui.last_conflict_notice = settings.draft.controller.rebind_button(action, btn);
                    if let Some(a) = audio {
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
        SettingsModal::UnsavedChanges { selected } => {
            let sel = step_sel(selected, 3);
            ui.active_modal = Some(SettingsModal::UnsavedChanges { selected: sel });
            match choice(sel) {
                Some(0) => match settings.apply_draft() {
                    Ok(true) => {
                        ui.exit_after_display_confirm = true;
                        ui.active_modal = Some(SettingsModal::DisplayRevertConfirm { selected: 0 });
                    }
                    Ok(false) => {
                        ui.exit_after_display_confirm = false;
                        close_modal = true;
                        *exit_to_main = true;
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
                    *exit_to_main = true;
                }
                Some(2) => {
                    ui.exit_after_display_confirm = false;
                    close_modal = true;
                }
                _ => {}
            }
        }
        SettingsModal::DisplayRevertConfirm { selected } => {
            let sel = step_sel(selected, 2);
            ui.active_modal = Some(SettingsModal::DisplayRevertConfirm { selected: sel });
            match choice(sel) {
                Some(0) if settings.confirm_display_changes().is_ok() => {
                    close_modal = true;
                    if ui.exit_after_display_confirm {
                        ui.exit_after_display_confirm = false;
                        *exit_to_main = true;
                    }
                    if let Some(a) = audio {
                        a.push(AudioCue::UiConfirm);
                    }
                }
                Some(1) => {
                    ui.exit_after_display_confirm = false;
                    settings.revert_display_changes();
                    close_modal = true;
                    if let Some(a) = audio {
                        a.push(AudioCue::UiBack);
                    }
                }
                _ => {}
            }
        }
        SettingsModal::ConfirmResetTab { selected } => {
            let sel = step_sel(selected, 2);
            ui.active_modal = Some(SettingsModal::ConfirmResetTab { selected: sel });
            match choice(sel) {
                Some(0) => {
                    let (preset, prof) = (settings.hardware_preset, settings.default_profile);
                    settings.draft.reset_tab(ui.tab, preset, prof);
                    ui.last_conflict_notice = Some(format!("Reset {} tab to defaults", ui.tab.label()));
                    close_modal = true;
                    if let Some(a) = audio {
                        a.push(AudioCue::UiToggle);
                    }
                }
                Some(1) => close_modal = true,
                _ => {}
            }
        }
        SettingsModal::ConfirmResetAll { selected } => {
            let sel = step_sel(selected, 2);
            ui.active_modal = Some(SettingsModal::ConfirmResetAll { selected: sel });
            match choice(sel) {
                Some(0) => {
                    let mut fresh = PlayerSettings {
                        graphics: GraphicsSettings::for_preset(settings.hardware_preset, settings.default_profile),
                        ..PlayerSettings::default()
                    };
                    fresh.sanitize();
                    settings.draft = fresh;
                    ui.last_conflict_notice = Some("Reset all settings to defaults".into());
                    close_modal = true;
                    if let Some(a) = audio {
                        a.push(AudioCue::UiToggle);
                    }
                }
                Some(1) => close_modal = true,
                _ => {}
            }
        }
    }
    if close_modal {
        ui.active_modal = None;
        ui.capture_back_pad = None;
        ui.capture_back_hold_secs = 0.0;
        ui.release_gate = true;
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_accesskit_rows(
    world: &World,
    acc_reqs: &[(u64, AccessibleAction, Option<accesskit::ActionData>)],
    acc_viewport_id: Option<u64>,
    rows: &[SettingId],
    max_scroll: f32,
    settings: &mut PlayerSettingsState,
    ui: &mut SettingsUiState,
    audio: &mut Option<AudioEventQueue>,
) {
    for &(target, act, ref data) in acc_reqs {
        if acc_viewport_id == Some(target) && matches!(act, AccessibleAction::ScrollUp | AccessibleAction::ScrollDown) {
            let delta = if act == AccessibleAction::ScrollUp { -ROW_STRIDE_PX * 3.0 } else { ROW_STRIDE_PX * 3.0 };
            ui.scroll_y = (ui.scroll_y + delta).clamp(0.0, max_scroll);
            continue;
        }
        if act == AccessibleAction::Focus {
            if let Some(&SettingsRowStepBtn { index: idx, .. }) = requested_control(world, target) {
                if idx < rows.len() {
                    ui.selected_row = idx;
                    ui.focus_zone = FocusZone::Rows;
                }
            } else if let Some(&SettingsSliderTrack(idx)) = requested_control(world, target) {
                if idx < rows.len() {
                    ui.selected_row = idx;
                    ui.focus_zone = FocusZone::Rows;
                }
            } else if let Some(&SettingsRowMuteBtn(idx)) = requested_control(world, target) {
                if idx < rows.len() {
                    ui.selected_row = idx;
                    ui.focus_zone = FocusZone::Rows;
                }
            } else if let Some(&SettingsRowBindBtn { index: idx, slot }) = requested_control(world, target) {
                if idx < rows.len() {
                    ui.selected_row = idx;
                    ui.sub_slot = slot;
                    ui.focus_zone = FocusZone::Rows;
                }
            } else if let Some(&SettingsFooterBtn(_, fidx)) = requested_control(world, target) {
                ui.selected_footer = fidx;
                ui.focus_zone = FocusZone::Footer;
            }
            continue;
        }
        if act == AccessibleAction::SetValue {
            if let (Some(&SettingsSliderTrack(idx)), Some(accesskit::ActionData::NumericValue(v))) =
                (requested_control(world, target), data)
            {
                if let Some(&id) = rows.get(idx) {
                    apply_slider_numeric_value(&mut settings.draft, id, *v);
                    ui.selected_row = idx;
                    ui.focus_zone = FocusZone::Rows;
                    if let Some(a) = audio {
                        a.push(AudioCue::UiClick);
                    }
                }
            }
            continue;
        }
        if !matches!(act, AccessibleAction::Click | AccessibleAction::Increment | AccessibleAction::Decrement) {
            continue;
        }
        if let Some(&SettingsRowStepBtn { index: idx, dir }) = requested_control(world, target) {
            if let Some(&id) = rows.get(idx) {
                let adj = if act == AccessibleAction::Decrement {
                    -1
                } else if dir == 0 {
                    1
                } else {
                    dir
                };
                adjust_setting(settings, ui, id, adj, audio);
                ui.selected_row = idx;
                ui.focus_zone = FocusZone::Rows;
            }
        } else if let Some(&SettingsSliderTrack(idx)) = requested_control(world, target) {
            if let Some(&id) = rows.get(idx) {
                adjust_setting(settings, ui, id, if act == AccessibleAction::Decrement { -1 } else { 1 }, audio);
                ui.selected_row = idx;
                ui.focus_zone = FocusZone::Rows;
            }
        } else if let Some(&SettingsRowMuteBtn(idx)) = requested_control(world, target) {
            if let Some(&id) = rows.get(idx) {
                ui.selected_row = idx;
                ui.focus_zone = FocusZone::Rows;
                toggle_audio_bus_mute(&mut settings.draft, id);
                if let Some(a) = audio {
                    a.push(AudioCue::UiToggle);
                }
            }
        } else if let Some(&SettingsRowBindBtn { index: idx, slot }) = requested_control(world, target) {
            if let Some(&id) = rows.get(idx) {
                ui.selected_row = idx;
                ui.sub_slot = slot;
                ui.focus_zone = FocusZone::Rows;
                adjust_setting(settings, ui, id, 1, audio);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_nav_input(
    rows: &[SettingId],
    keys: &KeySnap,
    gp_tab_next: bool,
    gp_tab_prev: bool,
    gp_apply: bool,
    gp_reset_tab: bool,
    gp_dpad_x: i8,
    gp_dpad_y: i8,
    gp_confirm: bool,
    settings: &mut PlayerSettingsState,
    ui: &mut SettingsUiState,
    audio: &mut Option<AudioEventQueue>,
    exit_to_main: &mut bool,
) {
    if gp_tab_next || keys.key_e {
        ui.select_tab(ui.tab.next());
        if let Some(a) = audio {
            a.push(AudioCue::UiNavigate);
        }
        return;
    }
    if gp_tab_prev || keys.key_q {
        ui.select_tab(ui.tab.prev());
        if let Some(a) = audio {
            a.push(AudioCue::UiNavigate);
        }
        return;
    }
    if keys.tab {
        ui.focus_zone = if ui.focus_zone == FocusZone::Rows { FocusZone::Footer } else { FocusZone::Rows };
        if let Some(a) = audio {
            a.push(AudioCue::UiNavigate);
        }
        return;
    }
    if gp_apply {
        trigger_footer(FooterAction::Apply, settings, ui, audio, exit_to_main);
        return;
    }
    if gp_reset_tab {
        trigger_footer(FooterAction::ResetTab, settings, ui, audio, exit_to_main);
        return;
    }
    let row_count = rows.len().max(1);
    let (up, down, left, right) =
        (keys.up || gp_dpad_y < 0, keys.down || gp_dpad_y > 0, keys.left || gp_dpad_x < 0, keys.right || gp_dpad_x > 0);
    match ui.focus_zone {
        FocusZone::Rows => {
            if down {
                if ui.selected_row + 1 >= row_count {
                    ui.focus_zone = FocusZone::Footer;
                } else {
                    ui.selected_row += 1;
                    ui.sub_slot = 0;
                }
                if let Some(a) = audio {
                    a.push(AudioCue::UiNavigate);
                }
            } else if up {
                ui.selected_row = if ui.selected_row == 0 { row_count - 1 } else { ui.selected_row - 1 };
                ui.sub_slot = 0;
                if let Some(a) = audio {
                    a.push(AudioCue::UiNavigate);
                }
            }
            if let Some(&id) = rows.get(ui.selected_row) {
                let m = meta(id);
                if left || right {
                    let dir = if right { 1 } else { -1 };
                    match m.kind {
                        ControlKind::Keybind => ui.sub_slot = (ui.sub_slot + if dir > 0 { 1 } else { 2 }) % 3,
                        ControlKind::GamepadBind => ui.sub_slot = if ui.sub_slot == 2 { 0 } else { 2 },
                        _ => adjust_setting(settings, ui, id, dir, audio),
                    }
                } else if keys.enter_fresh || gp_confirm {
                    if m.kind == ControlKind::AudioBus {
                        toggle_audio_bus_mute(&mut settings.draft, id);
                        if let Some(a) = audio {
                            a.push(AudioCue::UiToggle);
                        }
                    } else {
                        adjust_setting(settings, ui, id, 1, audio);
                    }
                } else if m.kind == ControlKind::AudioBus && keys.key_m {
                    toggle_audio_bus_mute(&mut settings.draft, id);
                    if let Some(a) = audio {
                        a.push(AudioCue::UiToggle);
                    }
                } else if matches!(m.kind, ControlKind::Keybind | ControlKind::GamepadBind) && keys.del_or_bs {
                    match id {
                        SettingId::Keybind(act) if ui.sub_slot == 2 => {
                            settings.draft.kbm.clear_key(act, BindingSlotIndex::Primary);
                            settings.draft.kbm.clear_key(act, BindingSlotIndex::Secondary);
                            ui.last_conflict_notice = Some(format!("Cleared {} binds", m.title));
                        }
                        SettingId::Keybind(act) => {
                            let slot =
                                if ui.sub_slot == 1 { BindingSlotIndex::Secondary } else { BindingSlotIndex::Primary };
                            settings.draft.kbm.clear_key(act, slot);
                        }
                        SettingId::PadBind(act) => {
                            settings.draft.controller.clear_button(act);
                            ui.last_conflict_notice = Some(format!("Cleared {}", m.title));
                        }
                        _ => {}
                    }
                }
            }
        }
        FocusZone::Footer => {
            if up {
                ui.focus_zone = FocusZone::Rows;
                ui.selected_row = row_count - 1;
            } else if down {
                ui.focus_zone = FocusZone::Rows;
                ui.selected_row = 0;
            } else if left {
                ui.selected_footer = (ui.selected_footer + 3) % 4;
            } else if right {
                ui.selected_footer = (ui.selected_footer + 1) % 4;
            } else if keys.enter_fresh || gp_confirm {
                let fact = [FooterAction::Apply, FooterAction::ResetTab, FooterAction::ResetAll, FooterAction::Back]
                    [ui.selected_footer.min(3)];
                trigger_footer(fact, settings, ui, audio, exit_to_main);
            }
        }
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
                if let Some(a) = audio {
                    a.push(AudioCue::UiConfirm);
                }
            }
            Ok(false) => {
                if let Some(a) = audio {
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
                if let Some(a) = audio {
                    a.push(AudioCue::UiBack);
                }
            }
        }
    }
}

// ---------- UI Presentation Sync & Zero-Clone Change Guard ----------

fn show_step_button(kind: ControlKind, dir: i8) -> bool {
    matches!((kind, dir), (ControlKind::Stepper, _) | (ControlKind::Toggle | ControlKind::Action, 0))
}

fn modal_view(
    modal: SettingsModal,
    tab: SettingsTab,
    settings_opt: Option<&PlayerSettingsState>,
) -> (&'static str, String, [Option<&'static str>; 3], usize) {
    match modal {
        SettingsModal::UnsavedChanges { selected } => (
            "Unsaved Changes",
            "You have unapplied settings changes. Apply before leaving?".into(),
            [Some("Apply Changes"), Some("Discard"), Some("Cancel")],
            selected,
        ),
        SettingsModal::DisplayRevertConfirm { selected } => {
            let secs = settings_opt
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
            "Restore every setting across all 8 tabs to hardware defaults?".into(),
            [Some("Reset All"), Some("Cancel"), None],
            selected,
        ),
        SettingsModal::CaptureKey { action, slot } => (
            "Press Any Key",
            format!(
                "Rebinding {} ({}).\nPress Del/Backspace to clear, or Esc to cancel.",
                action.label(),
                if slot == BindingSlotIndex::Primary { "Primary" } else { "Secondary" }
            ),
            [Some("Cancel"), None, None],
            0,
        ),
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
        let btn = |a: GamepadAction| ctrl.map_or_else(|| Some(a.default_button()), |c| c.button_for(a));
        let (confirm, back) = (btn(GamepadAction::Confirm), btn(GamepadAction::Back));
        let free = |b| ![confirm, back].contains(&Some(b));
        let tab = |a, b, c| {
            if free(a) {
                a
            } else if free(b) {
                b
            } else {
                c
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
        let mut labels = vec![format!("{}/{} Tabs", self.prev.label_for(style), self.next.label_for(style))];
        for (b, act) in
            [(self.confirm, "Select"), (self.apply, "Apply"), (self.reset, "Reset Tab"), (self.back, "Back")]
        {
            if let Some(b) = b {
                labels.push(format!("{} {act}", b.label_for(style)));
            }
        }
        labels.join(" | ")
    }
}

/// Cached presentation snapshot compared by reference (zero allocations/clones on unchanged frames!).
#[derive(Resource)]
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

impl SettingsPresentation {
    fn matches(
        &self,
        viewport: Vec2,
        ui: &SettingsUiState,
        ps: &PlayerSettingsState,
        hovered_button: Option<Entity>,
    ) -> bool {
        self.viewport == viewport
            && self.tab == ui.tab
            && self.focus == (ui.focus_zone, ui.selected_row, ui.selected_footer, ui.sub_slot)
            && self.hovered_row == ui.hovered_row
            && self.scroll_y == ui.scroll_y
            && self.modal == ui.active_modal
            && self.hovered_button == hovered_button
            && self.dirty == ps.is_dirty()
            && self.input == ps.active_input
            && self.prompts == ps.effective_prompt_style()
            && self.restart == ps.restart_required_pending
            && self.seconds == ps.pending_display_revert.as_ref().map(|r| r.remaining_secs.ceil() as u32)
            && self.conflict == ui.last_conflict_notice
            && self.notices[0] == ps.save_error_notice
            && self.notices[1] == ps.recovery_notice
            && self.notices[2] == ps.status_notice
            && self.monitors.len() == ps.monitors.len()
            && self
                .monitors
                .iter()
                .zip(&ps.monitors)
                .all(|(a, b)| a.0 == b.entity && a.1 == b.physical_size && a.2 == b.name && a.3 == b.native_refresh_hz)
            && self.draft == ps.draft
    }

    fn capture(viewport: Vec2, ui: &SettingsUiState, ps: &PlayerSettingsState, hovered_button: Option<Entity>) -> Self {
        Self {
            viewport,
            tab: ui.tab,
            focus: (ui.focus_zone, ui.selected_row, ui.selected_footer, ui.sub_slot),
            hovered_row: ui.hovered_row,
            scroll_y: ui.scroll_y,
            modal: ui.active_modal,
            conflict: ui.last_conflict_notice.clone(),
            draft: ps.draft.clone(),
            dirty: ps.is_dirty(),
            input: ps.active_input,
            prompts: ps.effective_prompt_style(),
            restart: ps.restart_required_pending,
            notices: [ps.save_error_notice.clone(), ps.recovery_notice.clone(), ps.status_notice.clone()],
            seconds: ps.pending_display_revert.as_ref().map(|r| r.remaining_secs.ceil() as u32),
            monitors: ps
                .monitors
                .iter()
                .map(|m| (m.entity, m.physical_size, m.name.clone(), m.native_refresh_hz))
                .collect(),
            hovered_button,
        }
    }
}

#[derive(Resource)]
struct SettingsHidden;

pub(super) fn sync_and_adapt(world: &mut World, viewport: Vec2) {
    let menu_open = world.get_resource::<MenuState>().is_some_and(|m| m.screen == Screen::Settings);
    world.init_resource::<SettingsUiState>();
    world.init_resource::<SettingsInputCursors>();

    if !menu_open {
        if world.contains_resource::<SettingsHidden>() {
            return;
        }
        world.remove_resource::<SettingsPresentation>();
        world.insert_resource(SettingsHidden);
        for mut node in world.query_filtered::<&mut AccessibilityNode, With<SettingsAccessNode>>().iter_mut(world) {
            node.set_hidden();
        }
        return;
    }

    world.remove_resource::<SettingsHidden>();
    let hovered_button = world
        .query_filtered::<(Entity, &Interaction), Or<(With<SettingsTabBtn>, With<SettingsFooterBtn>)>>()
        .iter(world)
        .find_map(|(e, i)| (*i == Interaction::Hovered).then_some(e));

    if let (Some(ui), Some(ps)) = (world.get_resource::<SettingsUiState>(), world.get_resource::<PlayerSettingsState>())
    {
        if world
            .get_resource::<SettingsPresentation>()
            .is_some_and(|cached| cached.matches(viewport, ui, ps, hovered_button))
        {
            return;
        }
        let next = SettingsPresentation::capture(viewport, ui, ps, hovered_button);
        world.insert_resource(next);
    }

    world.resource_scope(|world, mut ui: Mut<SettingsUiState>| {
        if world.contains_resource::<PlayerSettingsState>() {
            world.resource_scope(|world, ps: Mut<PlayerSettingsState>| {
                sync_open_settings(world, viewport, &mut ui, Some(&*ps));
            });
        } else {
            sync_open_settings(world, viewport, &mut ui, None);
        }
    });
}

fn sync_open_settings(
    world: &mut World,
    viewport: Vec2,
    ui: &mut SettingsUiState,
    settings_opt: Option<&PlayerSettingsState>,
) {
    let fallback;
    let active = match settings_opt {
        Some(settings) => &settings.draft,
        None => {
            fallback = PlayerSettings::default();
            &fallback
        }
    };
    let text_scale = active.accessibility.ui_text_size.scale();
    let high_contrast = active.accessibility.high_contrast_mode;
    let cb_mode = active.accessibility.colorblind_mode;
    let cb_amt = f32::from(active.accessibility.colorblind_intensity_percent.min(100)) / 100.0;
    let rows = rows_for_tab(ui.tab);
    let modal_info = ui.active_modal.map(|m| modal_view(m, ui.tab, settings_opt));
    let modal_labels = modal_info.as_ref().map_or([None; 3], |i| i.2);

    // 1. AccessKit sync
    for (mut node, rm, tab_opt, step_opt, slider_opt, mute_opt, bind_opt, mnode, mbox, mbtn) in world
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
        if ui.active_modal.is_some() {
            if mnode.is_none() {
                node.set_hidden();
                continue;
            }
            if mbox.is_some() {
                node.clear_hidden();
                if let Some((title, body, _, _)) = &modal_info {
                    node.set_label(*title);
                    node.set_description(body.as_str());
                }
                continue;
            }
        } else if mnode.is_some() {
            node.set_hidden();
            continue;
        }
        if let Some(mb) = mbtn {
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
        if let Some(&SettingsRowMember(ridx)) = rm {
            let Some(&sid) = rows.get(ridx) else {
                node.set_hidden();
                continue;
            };
            let m = meta(sid);
            if let Some(sb) = step_opt {
                if !show_step_button(m.kind, sb.dir) {
                    node.set_hidden();
                    continue;
                }
                let val_str = settings_opt.map_or_else(String::new, |s| value_label(s, sid));
                let lbl = match sb.dir {
                    -1 => format!("{}: Previous", m.title),
                    0 if val_str.is_empty() => m.title.to_string(),
                    0 => format!("{}: {val_str}", m.title),
                    _ => format!("{}: Next", m.title),
                };
                node.set_label(lbl);
                if m.kind == ControlKind::Toggle && sb.dir == 0 {
                    node.set_toggled(if val_str == "On" { Toggled::True } else { Toggled::False });
                }
            } else if slider_opt.is_some() {
                if !matches!(m.kind, ControlKind::Slider | ControlKind::AudioBus) {
                    node.set_hidden();
                    continue;
                }
                node.set_label(m.title);
                if let Some((val, min, max, step)) = slider_numeric_spec(active, sid) {
                    node.set_min_numeric_value(min);
                    node.set_max_numeric_value(max);
                    node.set_numeric_value(val);
                    node.set_numeric_value_step(step);
                }
                if let Some(ps) = settings_opt {
                    node.set_value(value_label(ps, sid));
                }
            } else if mute_opt.is_some() {
                if m.kind != ControlKind::AudioBus {
                    node.set_hidden();
                    continue;
                }
                node.set_label(format!("Mute {}", m.title));
                if let Some(muted) = audio_bus_muted(active, sid) {
                    node.set_toggled(if muted { Toggled::True } else { Toggled::False });
                }
            } else if let Some(bb) = bind_opt {
                let show = m.kind == ControlKind::Keybind || (m.kind == ControlKind::GamepadBind && bb.slot != 1);
                if !show {
                    node.set_hidden();
                    continue;
                }
                node.set_label(match bb.slot {
                    0 => format!("{} Primary", m.title),
                    1 => format!("{} Secondary", m.title),
                    _ => format!("Clear {}", m.title),
                });
            }
        }
    }

    // 2. Responsive Layout sizing
    let compact = viewport.x < 720.0 || viewport.y < 420.0;
    let tiny = viewport.x < 400.0 || viewport.y < 300.0;
    let bottom = if viewport.y >= 600.0 {
        100.0
    } else if viewport.y >= 420.0 {
        40.0
    } else {
        32.0
    };
    ui.last_panel_size =
        Vec2::new((viewport.x - 24.0).clamp(288.0, 1060.0), (viewport.y - bottom - 24.0).clamp(184.0, 640.0));

    for (mut node, split_opt, insp_opt, scroll_opt, legend_opt) in
        world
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
            node.flex_direction = if compact { FlexDirection::Column } else { FlexDirection::Row };
        } else if insp_opt.is_some() {
            set_display_if_changed(&mut node, if viewport.y < 300.0 { Display::None } else { Display::Flex });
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
            node.flex_basis = if compact { Val::Auto } else { Val::Percent(64.0) };
        } else if legend_opt.is_some() {
            set_display_if_changed(
                &mut node,
                if viewport.x < 480.0 || viewport.y < 300.0 { Display::None } else { Display::Flex },
            );
        }
    }
    for mut sp in world.query_filtered::<&mut ScrollPosition, With<SettingsRowsViewport>>().iter_mut(world) {
        sp.0.y = ui.scroll_y;
    }

    // 3. Tabs & Banner
    let focus_border = if high_contrast { Color::WHITE } else { ink::JADE };
    for (btn, int, mut node, mut bg, mut border) in world
        .query::<(&SettingsTabBtn, &Interaction, &mut Node, &mut BackgroundColor, &mut BorderColor)>()
        .iter_mut(world)
    {
        node.height = Val::Px(if tiny { 20.0 } else { 28.0 });
        node.padding = UiRect::axes(Val::Px(if tiny { 4.0 } else { 8.0 }), Val::Px(if tiny { 1.0 } else { 3.0 }));
        let active_tab = btn.0 == ui.tab;
        bg.set_if_neq(BackgroundColor(if active_tab {
            Color::srgb(0.10, 0.34, 0.31)
        } else if *int == Interaction::Hovered {
            Color::srgb(0.16, 0.28, 0.30)
        } else {
            ink::WELL
        }));
        border.set_if_neq(if active_tab { BorderColor::all(focus_border) } else { ink::bevel(true) });
    }
    for mut font in world.query_filtered::<&mut TextFont, With<SettingsTabBtnLabel>>().iter_mut(world) {
        font.font_size = if tiny { 9.5 } else { 11.5 * text_scale };
    }

    let save_err = settings_opt.and_then(|s| s.save_error_notice.as_deref());
    let banner_msg = save_err
        .or(ui.last_conflict_notice.as_deref())
        .or_else(|| settings_opt.and_then(|s| s.recovery_notice.as_deref()))
        .or_else(|| settings_opt.and_then(|s| s.status_notice.as_deref()))
        .or_else(|| {
            settings_opt.and_then(|s| {
                (s.restart_required_pending || s.draft.graphics.world_scale_profile != s.launch_profile)
                    .then_some("World Scale Profile change requires restart to take effect")
            })
        });
    for (mut node, mut txt, mut color) in
        world.query_filtered::<(&mut Node, &mut Text, &mut TextColor), With<SettingsBannerText>>().iter_mut(world)
    {
        if let Some(msg) = banner_msg {
            set_display_if_changed(&mut node, Display::Flex);
            set_text_if_changed(&mut txt, msg);
            color.set_if_neq(TextColor(if save_err.is_some() {
                Color::srgb(0.55, 0.09, 0.06)
            } else {
                Color::srgb(0.24, 0.18, 0.08)
            }));
        } else {
            set_display_if_changed(&mut node, Display::None);
        }
    }

    // 4. Visible Rows
    for (row, int, mut node, mut bg, mut border) in
        world.query::<(&SettingsRow, &Interaction, &mut Node, &mut BackgroundColor, &mut BorderColor)>().iter_mut(world)
    {
        let show = row.0 < rows.len();
        set_display_if_changed(&mut node, if show { Display::Flex } else { Display::None });
        if !show {
            continue;
        }
        let focused = ui.focus_zone == FocusZone::Rows && ui.selected_row == row.0;
        bg.set_if_neq(BackgroundColor(if focused {
            Color::srgb(0.14, 0.24, 0.28)
        } else if *int != Interaction::None {
            Color::srgb(0.11, 0.19, 0.22)
        } else {
            ink::WELL
        }));
        border.set_if_neq(BorderColor::all(if focused { focus_border } else { Color::srgba(0.28, 0.40, 0.42, 0.45) }));
    }
    for (lbl, mut text, mut font, mut color) in
        world.query::<(&SettingsRowLabel, &mut Text, &mut TextFont, &mut TextColor)>().iter_mut(world)
    {
        if let Some(&sid) = rows.get(lbl.0) {
            set_text_if_changed(&mut text, meta(sid).title);
            font.font_size = if tiny { 10.5 } else { 12.5 * text_scale };
            color.set_if_neq(TextColor(if high_contrast { Color::WHITE } else { ink::PORCELAIN }));
        }
    }
    for (badge, mut text, mut color) in world.query::<(&SettingsRowBadge, &mut Text, &mut TextColor)>().iter_mut(world)
    {
        if let Some(&sid) = rows.get(badge.0) {
            let mode = meta(sid).apply_mode;
            set_text_if_changed(
                &mut text,
                match mode {
                    SettingApplyMode::RestartRequired => "[Restart]",
                    SettingApplyMode::RequiresApply => "[Apply]",
                    SettingApplyMode::LivePreview => "",
                },
            );
            color.set_if_neq(TextColor(mode.color()));
        }
    }
    for (w, mut n) in world.query::<(&SettingsRowStepWrap, &mut Node)>().iter_mut(world) {
        if let Some(&sid) = rows.get(w.0) {
            set_display_if_changed(
                &mut n,
                if matches!(meta(sid).kind, ControlKind::Toggle | ControlKind::Stepper | ControlKind::Action) {
                    Display::Flex
                } else {
                    Display::None
                },
            );
        }
    }
    for (b, mut n) in world.query::<(&SettingsRowStepBtn, &mut Node)>().iter_mut(world) {
        if let Some(&sid) = rows.get(b.index) {
            set_display_if_changed(
                &mut n,
                if show_step_button(meta(sid).kind, b.dir) { Display::Flex } else { Display::None },
            );
        }
    }
    for (vt, mut text, mut color) in world.query::<(&SettingsRowValueText, &mut Text, &mut TextColor)>().iter_mut(world)
    {
        if let Some(&sid) = rows.get(vt.0) {
            let lbl = settings_opt.map_or_else(String::new, |s| value_label(s, sid));
            set_text_if_changed(&mut text, &lbl);
            color.set_if_neq(TextColor(if lbl == "On" { ink::JADE } else { ink::PORCELAIN }));
        }
    }
    for (sw, mut n) in world.query::<(&SettingsRowSliderWrap, &mut Node)>().iter_mut(world) {
        if let Some(&sid) = rows.get(sw.0) {
            set_display_if_changed(
                &mut n,
                if matches!(meta(sid).kind, ControlKind::Slider | ControlKind::AudioBus) {
                    Display::Flex
                } else {
                    Display::None
                },
            );
        }
    }
    for (fill, mut n) in world.query::<(&SettingsSliderFill, &mut Node)>().iter_mut(world) {
        if let Some(&sid) = rows.get(fill.0) {
            set_width_pct_if_changed(&mut n, slider_fraction(active, sid).unwrap_or(0.0) * 100.0);
        }
    }
    for (mb, mut n) in world.query::<(&SettingsRowMuteBtn, &mut Node)>().iter_mut(world) {
        if let Some(&sid) = rows.get(mb.0) {
            set_display_if_changed(
                &mut n,
                if meta(sid).kind == ControlKind::AudioBus { Display::Flex } else { Display::None },
            );
        }
    }
    for (mt, mut text, mut color) in world.query::<(&SettingsRowMuteText, &mut Text, &mut TextColor)>().iter_mut(world)
    {
        if let Some(&sid) = rows.get(mt.0) {
            let muted = audio_bus_muted(active, sid).unwrap_or(false);
            set_text_if_changed(&mut text, if muted { "Unmute" } else { "Mute" });
            color.set_if_neq(TextColor(if muted { Color::srgb(0.96, 0.50, 0.42) } else { ink::PORCELAIN }));
        }
    }
    for (bw, mut n) in world.query::<(&SettingsRowBindWrap, &mut Node)>().iter_mut(world) {
        if let Some(&sid) = rows.get(bw.0) {
            set_display_if_changed(
                &mut n,
                if matches!(meta(sid).kind, ControlKind::Keybind | ControlKind::GamepadBind) {
                    Display::Flex
                } else {
                    Display::None
                },
            );
        }
    }
    for (bb, mut n, mut border) in world.query::<(&SettingsRowBindBtn, &mut Node, &mut BorderColor)>().iter_mut(world) {
        if let Some(&sid) = rows.get(bb.index) {
            let k = meta(sid).kind;
            let show = k == ControlKind::Keybind || (k == ControlKind::GamepadBind && bb.slot != 1);
            set_display_if_changed(&mut n, if show { Display::Flex } else { Display::None });
            let sub_focused = ui.focus_zone == FocusZone::Rows
                && ui.selected_row == bb.index
                && ((k == ControlKind::Keybind && ui.sub_slot == bb.slot)
                    || (k == ControlKind::GamepadBind
                        && ((bb.slot == 0 && ui.sub_slot != 2) || (bb.slot == 2 && ui.sub_slot == 2))));
            border.set_if_neq(if sub_focused { BorderColor::all(ink::JADE) } else { ink::bevel(true) });
        }
    }
    let prompt_style = settings_opt.map_or(ControllerPromptStyle::Xbox, PlayerSettingsState::effective_prompt_style);
    for (bt, mut text) in world.query::<(&SettingsRowBindText, &mut Text)>().iter_mut(world) {
        if let Some(&sid) = rows.get(bt.index) {
            let next = match sid {
                SettingId::Keybind(act) => {
                    let s = active.kbm.slot_for(act);
                    match bt.slot {
                        0 => s.primary.map_or("-", |k| k.label()),
                        1 => s.secondary.map_or("-", |k| k.label()),
                        _ => "Clr",
                    }
                }
                SettingId::PadBind(act) => {
                    if bt.slot == 0 {
                        active.controller.button_for(act).map_or("-", |b| b.label_for(prompt_style))
                    } else {
                        "Clr"
                    }
                }
                _ => "",
            };
            set_text_if_changed(&mut text, next);
        }
    }

    // 5. Inspector, Calibration Swatches, Subtitle Preview & Hardware
    let inspect_id = rows.get(ui.hovered_row.unwrap_or(ui.selected_row)).copied().unwrap_or(SettingId::DisplayMode);
    let im = meta(inspect_id);
    for (mut t, mut f) in
        world.query_filtered::<(&mut Text, &mut TextFont), With<SettingsInspectorTitle>>().iter_mut(world)
    {
        set_text_if_changed(&mut t, &format!("{}  [{}]", im.title, im.apply_mode.label()));
        f.font_size = if tiny { 11.0 } else { 13.5 * text_scale };
    }
    for (mut t, mut c) in
        world.query_filtered::<(&mut Text, &mut TextColor), With<SettingsInspectorImpact>>().iter_mut(world)
    {
        set_text_if_changed(
            &mut t,
            &format!("Impact — GPU: {} | CPU: {} | VRAM: {}", im.gpu.short(), im.cpu.short(), im.vram.short()),
        );
        c.set_if_neq(TextColor(im.apply_mode.color()));
    }
    for (mut t, mut f) in
        world.query_filtered::<(&mut Text, &mut TextFont), With<SettingsInspectorDesc>>().iter_mut(world)
    {
        set_text_if_changed(&mut t, im.description);
        f.font_size = if tiny { 9.5 } else { 11.5 * text_scale };
    }
    let bright_offset = ((f32::from(active.display.brightness_percent) - 50.0) / 50.0) * 0.14;
    for (sw, mut bg) in world.query::<(&SettingsCalibSwatch, &mut BackgroundColor)>().iter_mut(world) {
        let l = ([0.06_f32, 0.42, 0.86][sw.0.min(2)] + bright_offset).clamp(0.01, 0.99);
        bg.set_if_neq(BackgroundColor(Color::srgb(l, l, l)));
    }
    const BASE_PALETTE: [[f32; 3]; 4] =
        [[0.92, 0.28, 0.24], [0.32, 0.80, 0.48], [0.30, 0.72, 0.92], [0.96, 0.76, 0.28]];
    for (sw, mut bg) in world.query::<(&SettingsCbSwatch, &mut BackgroundColor)>().iter_mut(world) {
        let s = transform_color_rgb(BASE_PALETTE[sw.0.min(3)], cb_mode, cb_amt);
        bg.set_if_neq(BackgroundColor(Color::srgb(s[0], s[1], s[2])));
    }
    let sub_rgb = transform_color_rgb(active.interface.subtitle_text_color.rgb(), cb_mode, cb_amt);
    let sub_alpha = f32::from(active.interface.subtitle_bg_opacity_percent) / 100.0;
    for mut bg in world.query_filtered::<&mut BackgroundColor, With<SettingsSubPreviewBox>>().iter_mut(world) {
        bg.set_if_neq(BackgroundColor(Color::srgba(
            0.05,
            0.08,
            0.07,
            if high_contrast { sub_alpha.max(0.85) } else { sub_alpha },
        )));
    }
    for (mut text, mut font, mut color) in world
        .query_filtered::<(&mut Text, &mut TextFont, &mut TextColor), With<SettingsSubPreviewText>>()
        .iter_mut(world)
    {
        let prefix = if active.interface.subtitle_speaker_names { "Pip: " } else { "" };
        let next = match active.interface.subtitles_mode {
            SubtitlesMode::Off => "(Subtitles Off)".into(),
            SubtitlesMode::SpeechOnly => format!("{prefix}\"chirp-warm\""),
            SubtitlesMode::FullWithTranslation => format!("{prefix}\"chirp-warm\" — \"Looking for berries.\""),
        };
        set_text_if_changed(&mut text, &next);
        font.font_size = (active.interface.subtitle_text_size.font_px() * 0.68).clamp(10.0, 18.0);
        color.set_if_neq(TextColor(if high_contrast {
            Color::WHITE
        } else {
            Color::srgb(sub_rgb[0], sub_rgb[1], sub_rgb[2])
        }));
    }
    for mut hw in world.query_filtered::<&mut Text, With<SettingsInspectorHardware>>().iter_mut(world) {
        let gpu = settings_opt.and_then(|s| s.adapter_name.as_deref()).unwrap_or("Detected GPU");
        let mon_cnt = settings_opt.map_or(0, |s| s.monitors.len());
        let next = match settings_opt.and_then(|s| s.backend_api.as_deref()) {
            Some(api) if !api.is_empty() => format!("Adapter: {gpu} ({api}) | Monitors: {mon_cnt}"),
            _ => format!("Adapter: {gpu} | Monitors: {mon_cnt}"),
        };
        set_text_if_changed(&mut hw, &next);
    }

    // 6. Footer & Modal sync
    let dirty = settings_opt.is_some_and(PlayerSettingsState::is_dirty);
    let active_pad = settings_opt.is_some_and(|s| s.active_input == ActiveInputKind::Gamepad);
    for mut leg in world.query_filtered::<&mut Text, With<SettingsLegendText>>().iter_mut(world) {
        let next = if active_pad {
            PadShortcuts::new(Some(&active.controller)).legend(prompt_style)
        } else if tiny {
            "Q/E Tabs | Enter Act | Esc Back".into()
        } else {
            "Q/E Tabs | Arrows/WASD Nav & Adjust | Enter Select | Esc Back".into()
        };
        set_text_if_changed(&mut leg, &next);
    }
    for (fbtn, int, mut node, mut bg, mut border) in world
        .query::<(&SettingsFooterBtn, &Interaction, &mut Node, &mut BackgroundColor, &mut BorderColor)>()
        .iter_mut(world)
    {
        node.height = Val::Px(if tiny { 22.0 } else { 32.0 });
        node.padding = UiRect::axes(Val::Px(if tiny { 5.0 } else { 8.0 }), Val::Px(if tiny { 1.0 } else { 3.0 }));
        let focused = ui.focus_zone == FocusZone::Footer && ui.selected_footer == fbtn.1;
        bg.set_if_neq(BackgroundColor(if fbtn.0 == FooterAction::Apply && dirty {
            Color::srgb(0.18, 0.42, 0.36)
        } else if *int == Interaction::Hovered || focused {
            Color::srgb(0.16, 0.27, 0.30)
        } else {
            ink::WELL
        }));
        border.set_if_neq(BorderColor::all(if focused { focus_border } else { Color::srgb(0.32, 0.46, 0.46) }));
    }
    for (lbl, mut text, mut font) in
        world.query::<(&SettingsFooterBtnLabel, &mut Text, &mut TextFont)>().iter_mut(world)
    {
        set_text_if_changed(
            &mut text,
            match lbl.0 {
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
            },
        );
        font.font_size = if tiny { 10.0 } else { 12.5 * text_scale };
    }
    for mut node in world.query_filtered::<&mut Node, With<SettingsModalOverlay>>().iter_mut(world) {
        set_display_if_changed(&mut node, if ui.active_modal.is_some() { Display::Flex } else { Display::None });
    }
    if let Some((title, body, labels, selected)) = &modal_info {
        for mut t in world.query_filtered::<&mut Text, With<SettingsModalTitle>>().iter_mut(world) {
            set_text_if_changed(&mut t, title);
        }
        for mut t in world.query_filtered::<&mut Text, With<SettingsModalBody>>().iter_mut(world) {
            set_text_if_changed(&mut t, body);
        }
        for (b, mut node, mut bg, mut border) in
            world.query::<(&SettingsModalBtn, &mut Node, &mut BackgroundColor, &mut BorderColor)>().iter_mut(world)
        {
            set_display_if_changed(
                &mut node,
                if labels.get(b.0).copied().flatten().is_some() { Display::Flex } else { Display::None },
            );
            bg.set_if_neq(BackgroundColor(if b.0 == *selected { Color::srgb(0.18, 0.36, 0.36) } else { ink::WELL }));
            border.set_if_neq(BorderColor::all(if b.0 == *selected {
                ink::JADE
            } else {
                Color::srgb(0.35, 0.45, 0.45)
            }));
        }
        for (bl, mut t) in world.query::<(&SettingsModalBtnLabel, &mut Text)>().iter_mut(world) {
            if let Some(lbl) = labels.get(bl.0).copied().flatten() {
                set_text_if_changed(&mut t, lbl);
            }
        }
    }

    // 7. InputFocus sync
    let focus_target = if let Some((_, _, _, selected)) = modal_info {
        world
            .query::<(Entity, &SettingsModalBtn)>()
            .iter(world)
            .find_map(|(e, b)| (b.0 == selected).then_some(e))
            .or_else(|| world.query_filtered::<Entity, With<SettingsModalBox>>().iter(world).next())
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
                .find_map(|(e, b)| (b.index == ui.selected_row && b.slot == ui.sub_slot).then_some(e)),
            Some(ControlKind::GamepadBind) => {
                let slot = if ui.sub_slot == 2 { 2 } else { 0 };
                world
                    .query::<(Entity, &SettingsRowBindBtn)>()
                    .iter(world)
                    .find_map(|(e, b)| (b.index == ui.selected_row && b.slot == slot).then_some(e))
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
        adapt_layout, apply_layout, handle_input as menu_handle_input, spawn_ui, MenuPanel,
    };
    use crate::production_voxel_renderer::settings_runtime::PendingDisplayRevert;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEST_ID: AtomicU64 = AtomicU64::new(1);

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "alife-settings-ui-{name}-{}-{}",
                std::process::id(),
                NEXT_TEST_ID.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn test_settings_state(dir: &std::path::Path) -> PlayerSettingsState {
        PlayerSettingsState {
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
            monitors: vec![DetectedMonitorInfo {
                entity: Entity::PLACEHOLDER,
                name: "Primary Test Monitor".into(),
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
            adapter_name: Some("Test GPU".into()),
            backend_api: Some("Vulkan".into()),
            test_rumble_requested: false,
        }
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
        app.insert_resource(SettingsUiState { release_gate: false, ..SettingsUiState::default() });
        app
    }

    fn step(app: &mut App) {
        menu_handle_input(app.world_mut());
        apply_layout(app.world_mut(), Vec2::new(1280.0, 720.0));
    }

    fn tap_key(app: &mut App, key: KeyCode) {
        app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(key);
        step(app);
        app.world_mut().resource_mut::<ButtonInput<KeyCode>>().release(key);
        app.world_mut().resource_mut::<ButtonInput<KeyCode>>().clear();
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn tv_safe_area_keeps_the_speech_box_above_the_dock() {
        let mut world = World::new();
        let mut settings = test_settings_state(std::path::Path::new("."));
        settings.draft.display.safe_area_percent = 85;
        world.insert_resource(settings);
        let size = Vec2::new(1280.0, 720.0);
        let top = crate::production_voxel_renderer::care_dock::occupied_top(&mut world, size);
        let bottom = crate::production_conversation_lineage_ui::speech_composer_bottom(&world, size);
        assert!((top - 600.0).abs() < 0.01);
        assert!((top - (size.y - bottom) - 8.0).abs() < 0.01);
    }

    #[test]
    fn closed_and_stable_layout_avoid_churn_and_track_focus() {
        let dir = TempDir::new("layout");
        let mut app = settings_test_app(&dir.0);
        let w = app.world_mut();
        let panel = w.query::<(Entity, &MenuPanel)>().iter(w).find(|(_, p)| p.0 == Screen::Settings).unwrap().0;
        let mut controls = w.query_filtered::<&AccessibilityNode, With<SettingsAccessNode>>();
        w.run_system_cached(adapt_layout).unwrap();
        let first_focus = w.resource::<InputFocus>().0.unwrap();
        assert!(controls.iter(w).any(|a| !a.is_hidden()));

        // Input-only state mutations must not dirty layout nodes
        w.clear_trackers();
        {
            let mut ui = w.resource_mut::<SettingsUiState>();
            ui.last_cursor = Some(Vec2::new(400.0, 200.0));
            ui.gp_repeat_timer = 0.1;
        }
        w.run_system_cached(adapt_layout).unwrap();
        assert_eq!(w.query_filtered::<Entity, Changed<Node>>().iter(w).count(), 0);

        // Focus moves on selection change
        w.resource_mut::<SettingsUiState>().selected_row = 1;
        w.run_system_cached(adapt_layout).unwrap();
        assert_ne!(w.resource::<InputFocus>().0.unwrap(), first_focus);

        // Closed menu stays hidden & idle until resize/reopen
        w.resource_mut::<MenuState>().screen = Screen::Closed;
        w.run_system_cached(adapt_layout).unwrap();
        assert!(controls.iter(w).all(|a| a.is_hidden()));
        w.clear_trackers();
        w.run_system_cached(adapt_layout).unwrap();
        assert!(!w.entity(panel).get_ref::<Node>().unwrap().is_changed());
        w.query::<&mut Window>().single_mut(w).unwrap().resolution.set(680.0, 420.0);
        w.run_system_cached(adapt_layout).unwrap();
        assert_eq!(w.get::<Node>(panel).unwrap().width, Val::Px(656.0));
    }

    #[test]
    fn all_tabs_controls_and_sliders_adjust_cleanly() {
        let dir = TempDir::new("tabs");
        let mut state = test_settings_state(&dir.0);
        let mut ui = SettingsUiState::default();
        let mut audio = Some(AudioEventQueue::default());
        let mut test_tones = Vec::new();
        for tab in SettingsTab::ALL {
            let rows = rows_for_tab(tab);
            assert!(rows.len() <= MAX_ROWS_POOL && !rows.is_empty());
            for &id in rows {
                let m = meta(id);
                assert!(!m.title.is_empty() && !m.description.is_empty());
                let _ = value_label(&state, id);
                if matches!(m.kind, ControlKind::Slider | ControlKind::AudioBus) {
                    assert!(slider_fraction(&state.draft, id).is_some());
                    apply_slider_fraction(&mut state.draft, id, 0.5);
                    apply_slider_numeric_value(&mut state.draft, id, 50.0);
                }
                if !matches!(m.kind, ControlKind::Keybind | ControlKind::GamepadBind) {
                    for dir in [1, -1] {
                        adjust_setting(&mut state, &mut ui, id, dir, &mut audio);
                        // Drain each action before later UI clicks evict it from the bounded queue.
                        for cue in audio.as_mut().unwrap().pending.drain(..) {
                            if matches!(cue, AudioCue::TestTone) {
                                test_tones.push((id, dir));
                            }
                        }
                    }
                }
            }
        }
        assert!(state.test_rumble_requested);
        assert_eq!(test_tones, [(SettingId::TestAudio, 1), (SettingId::TestAudio, -1)]);
    }

    #[test]
    fn unsaved_changes_reset_and_display_revert_modals_flow() {
        let dir = TempDir::new("modals");
        let mut app = settings_test_app(&dir.0);
        step(&mut app);

        // Modify brightness -> Esc opens UnsavedChanges -> Cancel stays -> Discard exits
        app.world_mut().resource_mut::<PlayerSettingsState>().draft.display.brightness_percent = 75;
        tap_key(&mut app, KeyCode::Escape);
        assert!(matches!(
            app.world().resource::<SettingsUiState>().active_modal,
            Some(SettingsModal::UnsavedChanges { .. })
        ));
        tap_key(&mut app, KeyCode::Escape);
        assert!(app.world().resource::<SettingsUiState>().active_modal.is_none());
        assert_eq!(app.world().resource::<MenuState>().screen, Screen::Settings);

        // Reset Tab modal restores defaults
        app.world_mut().resource_mut::<SettingsUiState>().active_modal =
            Some(SettingsModal::ConfirmResetTab { selected: 0 });
        app.world_mut().resource_mut::<SettingsUiState>().release_gate = false;
        tap_key(&mut app, KeyCode::Enter);
        assert_eq!(app.world().resource::<PlayerSettingsState>().draft.display.brightness_percent, 50);

        // Display revert modal appears on pending display revert and reverts on Esc
        let prev = app.world().resource::<PlayerSettingsState>().applied.display.clone();
        {
            let mut ps = app.world_mut().resource_mut::<PlayerSettingsState>();
            ps.draft.display.resolution = (1280, 720);
            ps.pending_display_revert = Some(PendingDisplayRevert { previous: prev, remaining_secs: 15.0 });
        }
        step(&mut app);
        assert!(matches!(
            app.world().resource::<SettingsUiState>().active_modal,
            Some(SettingsModal::DisplayRevertConfirm { .. })
        ));
        tap_key(&mut app, KeyCode::Escape);
        assert!(app.world().resource::<PlayerSettingsState>().pending_display_revert.is_none());
        assert_eq!(app.world().resource::<PlayerSettingsState>().draft.display.resolution, (1920, 1080));
    }

    #[test]
    fn keybind_and_gamepad_capture_rebind_swap_clear_and_reject_reserved() {
        let dir = TempDir::new("rebind");
        let mut app = settings_test_app(&dir.0);
        step(&mut app);

        // Reserved key F2 rejected cleanly
        app.world_mut().resource_mut::<SettingsUiState>().active_modal =
            Some(SettingsModal::CaptureKey { action: GameAction::Pet, slot: BindingSlotIndex::Primary });
        tap_key(&mut app, KeyCode::F2);
        assert!(app.world().resource::<SettingsUiState>().last_conflict_notice.as_deref().unwrap().contains("F2"));
        assert_eq!(
            app.world().resource::<PlayerSettingsState>().draft.kbm.slot_for(GameAction::Pet).primary,
            Some(BindableKey::KeyC)
        );

        // Rebind Pet -> KeyK swaps with Praise
        app.world_mut().resource_mut::<SettingsUiState>().active_modal =
            Some(SettingsModal::CaptureKey { action: GameAction::Pet, slot: BindingSlotIndex::Primary });
        tap_key(&mut app, KeyCode::KeyK);
        assert_eq!(
            app.world().resource::<PlayerSettingsState>().draft.kbm.slot_for(GameAction::Pet).primary,
            Some(BindableKey::KeyK)
        );
        assert_eq!(
            app.world().resource::<PlayerSettingsState>().draft.kbm.slot_for(GameAction::Praise).primary,
            Some(BindableKey::KeyC)
        );

        // Clear via Delete
        app.world_mut().resource_mut::<SettingsUiState>().active_modal =
            Some(SettingsModal::CaptureKey { action: GameAction::Pet, slot: BindingSlotIndex::Primary });
        tap_key(&mut app, KeyCode::Delete);
        assert_eq!(app.world().resource::<PlayerSettingsState>().draft.kbm.slot_for(GameAction::Pet).primary, None);

        // Gamepad clear via Backspace
        app.world_mut().resource_mut::<SettingsUiState>().active_modal =
            Some(SettingsModal::CaptureGamepad { action: GamepadAction::QuickPet });
        tap_key(&mut app, KeyCode::Backspace);
        assert_eq!(
            app.world().resource::<PlayerSettingsState>().draft.controller.button_for(GamepadAction::QuickPet),
            None
        );

        // A bumper rebind must keep tab navigation reachable.
        let mut settings = app.world_mut().resource_mut::<PlayerSettingsState>();
        let ctrl = &mut settings.draft.controller;
        ctrl.rebind_button(GamepadAction::Confirm, BindableGamepadButton::LeftBumper);
        ctrl.rebind_button(GamepadAction::Back, BindableGamepadButton::RightBumper);
        let shortcuts = PadShortcuts::new(Some(ctrl));
        assert_ne!(shortcuts.prev, BindableGamepadButton::LeftBumper);
        assert_ne!(shortcuts.next, BindableGamepadButton::RightBumper);
        let legend = shortcuts.legend(ControllerPromptStyle::PlayStation);
        assert!(legend.contains("Tabs") && legend.contains("Select") && legend.contains("Back"));
    }

    #[test]
    fn accesskit_set_value_click_tab_and_unfocused_window_discard() {
        let dir = TempDir::new("a11y");
        let mut app = settings_test_app(&dir.0);
        step(&mut app);

        // Switch to Audio tab via AccessKit Click
        let audio_tab = app
            .world_mut()
            .query::<(Entity, &SettingsTabBtn)>()
            .iter(app.world())
            .find(|(_, b)| b.0 == SettingsTab::Audio)
            .unwrap()
            .0;
        app.world_mut().resource_mut::<Messages<ActionRequest>>().write(ActionRequest(accesskit::ActionRequest {
            action: AccessibleAction::Click,
            target: accesskit::NodeId(audio_tab.to_bits()),
            data: None,
        }));
        step(&mut app);
        assert_eq!(app.world().resource::<SettingsUiState>().tab, SettingsTab::Audio);

        // Set Master Volume to 37 via AccessKit NumericValue
        let slider = app
            .world_mut()
            .query::<(Entity, &SettingsSliderTrack)>()
            .iter(app.world())
            .find(|(_, s)| s.0 == 0)
            .unwrap()
            .0;
        app.world_mut().resource_mut::<Messages<ActionRequest>>().write(ActionRequest(accesskit::ActionRequest {
            action: AccessibleAction::SetValue,
            target: accesskit::NodeId(slider.to_bits()),
            data: Some(accesskit::ActionData::NumericValue(37.0)),
        }));
        step(&mut app);
        assert_eq!(app.world().resource::<PlayerSettingsState>().draft.audio.master_volume, 37);

        // Unfocused window ignores input & drops drag
        app.world_mut().resource_mut::<SettingsUiState>().dragging_slider = Some(SettingId::MasterVolume);
        app.world_mut()
            .query_filtered::<&mut Window, With<PrimaryWindow>>()
            .single_mut(app.world_mut())
            .unwrap()
            .focused = false;
        tap_key(&mut app, KeyCode::Escape);
        assert!(app.world().resource::<SettingsUiState>().dragging_slider.is_none());
        assert_eq!(app.world().resource::<MenuState>().screen, Screen::Settings);
    }
}
