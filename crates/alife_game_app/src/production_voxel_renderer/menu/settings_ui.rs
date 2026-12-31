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

use super::{MenuState, Screen, UiPointer};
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
        parchment as ink,
        sanctuary_audio::{AudioCue, AudioEventQueue},
        settings_runtime::{
            bindable_to_gamepad_button, gamepad_button_to_bindable, keycode_to_bindable, ActiveInputKind,
            DetectedMonitorInfo, PlayerSettingsState, CAPTURE_BUTTONS,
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
            Self::LivePreview => "Live preview",
            Self::RequiresApply => "Apply to save",
            Self::RestartRequired => "Restart needed",
        }
    }
    const fn color(self) -> Color {
        match self {
            Self::LivePreview => ink::MOSS,
            Self::RequiresApply => ink::WALNUT,
            Self::RestartRequired => ink::RUST,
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

struct Toggle {
    read: fn(&PlayerSettings) -> bool,
    flip: fn(&mut PlayerSettings),
}

struct Slider {
    read: fn(&PlayerSettings) -> u16,
    write: fn(&mut PlayerSettings, u16),
    min: u16,
    max: u16,
    drag_step: u16,
    key_step: u16,
}

enum Control {
    Toggle(Toggle),
    Slider(Slider),
    AudioBus(Slider, Toggle),
    Choice { label: fn(&PlayerSettings) -> &'static str, step: fn(&mut PlayerSettings, i8) },
    DisplayMode,
    Monitor,
    Resolution,
    RefreshRate,
    GameplayFpsLimit,
    GraphicsPreset,
    WorldScaleProfile,
    HudPreset,
    PadScheme,
    TestAudio,
    PadTestVibration,
    Keybind(GameAction),
    PadBind(GamepadAction),
}

impl Control {
    fn kind(&self) -> ControlKind {
        match self {
            Self::Slider(_) | Self::GameplayFpsLimit => ControlKind::Slider,
            Self::AudioBus(..) => ControlKind::AudioBus,
            Self::Toggle(_) => ControlKind::Toggle,
            Self::Keybind(_) => ControlKind::Keybind,
            Self::PadBind(_) => ControlKind::GamepadBind,
            Self::TestAudio | Self::PadTestVibration => ControlKind::Action,
            _ => ControlKind::Stepper,
        }
    }
}

// Sanitization syncs presets, mono audio and linked Y from X. Keep Y edits authoritative too.
fn link_drag_y(s: &mut PlayerSettings) {
    if s.kbm.link_drag_xy {
        s.kbm.drag_sensitivity_x = s.kbm.drag_sensitivity_y;
    }
}

macro_rules! toggle {
    ($group:ident.$field:ident) => {
        Toggle { read: |s| s.$group.$field, flip: |s| s.$group.$field = !s.$group.$field }
    };
}

macro_rules! slider {
    ($group:ident.$field:ident, $min:expr, $max:expr, $drag:expr, $key:expr $(, $sync:ident)?) => {
        Slider {
            read: |s| s.$group.$field.into(),
            write: |s, value| {
                // Slider bounds fit the backing field, including the u8 percentages.
                s.$group.$field = value as _;
                $($sync(s);)?
            },
            min: $min,
            max: $max,
            drag_step: $drag,
            key_step: $key,
        }
    };
}

macro_rules! audio_bus {
    ($volume:ident, $muted:ident) => {
        Control::AudioBus(slider!(audio.$volume, 0, 100, 1, 5), toggle!(audio.$muted))
    };
}

macro_rules! choice {
    ($group:ident.$field:ident, $ty:ty) => {
        Control::Choice {
            label: |s| s.$group.$field.label(),
            step: |s, dir| s.$group.$field = cycle_slice(&<$ty>::ALL, s.$group.$field, dir),
        }
    };
}

// One declaration supplies tab order, the field and its behavior, and the inspector metadata.
// Bindings for every action follow the fixed rows on the keyboard and controller tabs.
macro_rules! setting_rows {
    ($( $tab:ident => [
        $($row:ident => $control:expr, $apply:ident, [$gpu:ident, $cpu:ident, $vram:ident], $title:literal, $desc:literal;)+
    ] $(+ $binding:ident($action:ident, $help:literal))?, )+) => {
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

        impl SettingId {
            fn control(self) -> Control {
                match self {
                    $( $(Self::$row => $control,)+ $(Self::$binding(a) => Control::$binding(a),)? )+
                }
            }
        }

        pub(crate) fn meta(id: SettingId) -> SettingMeta {
            use ImpactLevel::*;
            use SettingApplyMode::*;
            let kind = id.control().kind();
            let (title, description, apply_mode, gpu, cpu, vram) = match id {
                $( $(SettingId::$row => ($title, $desc, $apply, $gpu, $cpu, $vram),)+
                    $(SettingId::$binding(a) => (a.label(), $help, LivePreview, Low, Low, Low),)? )+
            };
            SettingMeta { title, description, kind, apply_mode, gpu, cpu, vram }
        }
    };
}

setting_rows! {
    Display => [
        DisplayMode => Control::DisplayMode, RequiresApply, [Low, Low, Low],
            "Display Mode", "Use a window, fill the desktop, or choose exclusive fullscreen to set the refresh rate.";
        Monitor => Control::Monitor, RequiresApply, [Low, Low, Low],
            "Display Monitor", "Selects which connected display hosts the Sanctuary window.";
        Resolution => Control::Resolution, RequiresApply, [High, Low, Medium],
            "Resolution", "Output window dimensions in pixels. Higher resolutions sharpen terrain and creatures at higher GPU fill cost.";
        AspectRatio => choice!(display.aspect_ratio, AspectRatioMode), RequiresApply, [Low, Low, Low],
            "Aspect Ratio", "Constrains the camera viewport aspect ratio (Auto fills the window; fixed ratios add letterboxing/pillarboxing).";
        RefreshRate => Control::RefreshRate, RequiresApply, [Medium, Low, Low],
            "Refresh Rate", "Target monitor refresh rate in Exclusive Fullscreen mode.";
        Vsync => choice!(display.vsync, VSyncMode), RequiresApply, [Low, Low, Low],
            "V-Sync", "Synchronizes presentation with display vblank to prevent tearing. Half-Rate caps to half monitor Hz.";
        GameplayFpsLimit => Control::GameplayFpsLimit, LivePreview, [Medium, Medium, Low],
            "FPS Limit (Gameplay)", "Caps frame pacing during active habitat play (30-300 FPS or Unlimited) to manage GPU heat.";
        MenuFpsLimit => choice!(display.menu_fps_limit, MenuFpsLimit), LivePreview, [Low, Low, Low],
            "FPS Limit (Menus)", "Caps frame rate while the Sanctuary menu is open to prevent coil whine.";
        BackgroundFpsLimit => choice!(display.background_fps_limit, BackgroundFpsLimit), LivePreview, [Low, Low, Low],
            "Background FPS Limit", "Limits frame rate while unfocused or Alt-Tabbed to save power.";
        Brightness => Control::Slider(slider!(display.brightness_percent, 0, 100, 1, 5)), LivePreview, [Low, Low, Low],
            "Brightness", "Adjust until you can distinguish all three shades below.";
        SafeArea => Control::Slider(slider!(display.safe_area_percent, 85, 100, 1, 1)), LivePreview, [Low, Low, Low],
            "Safe area", "Move the controls inward if your screen cuts off the edges.";
    ],
    Graphics => [
        GraphicsPreset => Control::GraphicsPreset, RequiresApply, [High, Medium, Medium],
            "Graphics Preset", "Sets coordinated visual quality tiers. Automatically switches to Custom if any graphics option is changed.";
        WorldScaleProfile => Control::WorldScaleProfile, RestartRequired, [High, High, High],
            "World Scale Profile", "Selects next-launch habitat scale, creature capacity budget, and neural heap allocation.";
        AntiAliasing => choice!(graphics.anti_aliasing, AntiAliasingMode), RequiresApply, [Medium, Low, Medium],
            "Anti-Aliasing", "Smooths jagged polygon edges using FXAA, SMAA (Low/Med/High), or 4x MSAA.";
        Sharpening => Control::Slider(slider!(graphics.sharpening_percent, 0, 100, 5, 5)), LivePreview, [Low, Low, Low],
            "Contrast Sharpening", "Post-process Contrast Adaptive Sharpening intensity over terrain details and foliage.";
        AnisotropicFiltering => choice!(graphics.anisotropic_filtering, AnisotropicLevel), RequiresApply, [Low, Low, Low],
            "Texture Filtering", "Improves oblique ground and terrain texture clarity at grazing angles.";
        ShadowQuality => choice!(graphics.shadow_quality, ShadowQuality), RequiresApply, [High, Medium, Medium],
            "Shadow Quality", "Controls directional sun shadow map resolution, cascade count, and shadow edge filtering.";
        SoftContactShadows => Control::Toggle(toggle!(graphics.soft_contact_shadows)), RequiresApply, [Low, Low, Low],
            "Contact Shadows", "Renders soft penumbra pools directly beneath resting creatures, toys, and food.";
        AmbientOcclusion => choice!(graphics.ambient_occlusion, QualityLevelWithOff), RequiresApply, [Low, Low, Low],
            "Terrain AO", "Baked horizon-angle crevice darkening across island valleys and ridges.";
        AtmosphericFog => choice!(graphics.atmospheric_fog, QualityLevelWithOff), RequiresApply, [Low, Low, Low],
            "Atmospheric Fog", "Controls warm aerial distance haze and far-plane softening across the island.";
        ViewDistance => choice!(graphics.view_distance, QualityLevel), RequiresApply, [High, Medium, Low],
            "View / Draw Distance", "Scales prop culling distance across the island diorama.";
        FoliageDensity => choice!(graphics.foliage_density, ShadowQuality), RequiresApply, [High, Low, Low],
            "Foliage / Grass Density", "Thins or enriches instanced groundcover tuft clusters across meadows and coasts.";
        EffectsQuality => choice!(graphics.effects_quality, QualityLevelWithOff), RequiresApply, [Medium, Low, Low],
            "Effects / Particles", "Toggles and scales GPU particle emitters and care feedback sparkles.";
        WaterQuality => choice!(graphics.water_shader_quality, QualityLevel), RequiresApply, [Medium, Low, Low],
            "Water Shader Quality", "Scales shoreline wave strength, animated hexagonal ripples, and coastal foam density.";
        Tonemapping => choice!(graphics.tonemapping, TonemappingMode), RequiresApply, [Low, Low, Low],
            "Tonemapping", "Selects HDR-to-display filmic tone curve (TonyMcMapface, ACES Fitted, AgX, Reinhard, None).";
        Vignette => Control::Toggle(toggle!(graphics.vignette)), LivePreview, [Low, Low, Low],
            "Edge Vignette", "Darken the edges of the view.";
    ],
    Audio => [
        MasterVolume => audio_bus!(master_volume, master_muted), LivePreview, [Low, Low, Low],
            "Master Volume", "Adjust all game sounds together.";
        MusicVolume => audio_bus!(music_volume, music_muted), LivePreview, [Low, Low, Low],
            "Music Volume", "Set the volume of the island music.";
        SfxVolume => audio_bus!(sfx_volume, sfx_muted), LivePreview, [Low, Low, Low],
            "SFX Volume", "Controls creature care touches, pebbles, shutter clicks, and save chimes.";
        VoiceVolume => audio_bus!(voice_volume, voice_muted), LivePreview, [Low, Low, Low],
            "Creature Voice Volume", "Controls vocalized creature chirps and syllable tones.";
        AmbientVolume => audio_bus!(ambient_volume, ambient_muted), LivePreview, [Low, Low, Low],
            "Ambient Volume", "Controls gentle habitat wind breeze and continuous environmental ambience.";
        UiVolume => audio_bus!(ui_volume, ui_muted), LivePreview, [Low, Low, Low],
            "UI / Menu Sounds", "Controls tactile menu hover, navigation, toggle, and confirm sounds.";
        DynamicRange => choice!(audio.dynamic_range, DynamicRangeMode), LivePreview, [Low, Low, Low],
            "Dynamic Range", "Shapes stereo dynamics between Wide Cinema, Standard, and compressed Night Mode.";
        SpatialAudio => Control::Toggle(toggle!(audio.spatial_audio)), LivePreview, [Low, Low, Low],
            "Spatial / 3D Stereo", "Applies gentle stereo left/right panning to creature voices and world cues.";
        MonoAudio => Control::Toggle(toggle!(audio.mono_audio)), LivePreview, [Low, Low, Low],
            "Mono Audio", "Mixes left and right stereo channels equally into mono output (mirrored in Accessibility).";
        MuteWhenUnfocused => Control::Toggle(toggle!(audio.mute_when_unfocused)), LivePreview, [Low, Low, Low],
            "Mute When Unfocused", "Silences all active audio buses automatically while Alt-Tabbed away.";
        TestAudio => Control::TestAudio, LivePreview, [Low, Low, Low],
            "Test Audio Output", "Plays a brief 3-note chime across stereo channels using current volume and mix settings.";
    ],
    Keyboard => [
        KbmPanSens => Control::Slider(slider!(kbm.pan_sensitivity, 20, 300, 5, 10)), LivePreview, [Low, Low, Low],
            "Pan Sensitivity", "Scales keyboard and screen-edge camera pan speed (20%-300%).";
        KbmDragSensX => Control::Slider(slider!(kbm.drag_sensitivity_x, 20, 300, 5, 10)), LivePreview, [Low, Low, Low],
            "Mouse Drag X", "Sets horizontal pan speed for left-drag on ground and middle-drag.";
        KbmDragSensY => Control::Slider(slider!(kbm.drag_sensitivity_y, 20, 300, 5, 10, link_drag_y)), LivePreview, [Low, Low, Low],
            "Mouse Drag Y", "Sets vertical pan speed for both drag controls. Follows X when linked.";
        KbmLinkDragXy => Control::Toggle(toggle!(kbm.link_drag_xy)), LivePreview, [Low, Low, Low],
            "Link Drag X/Y", "Keeps horizontal and vertical drag sensitivity synchronized.";
        KbmZoomSens => Control::Slider(slider!(kbm.zoom_sensitivity, 20, 300, 5, 10)), LivePreview, [Low, Low, Low],
            "Zoom Sensitivity", "Scales scroll wheel camera zoom step speed.";
        KbmEdgeScrolling => Control::Toggle(toggle!(kbm.edge_scrolling)), LivePreview, [Low, Low, Low],
            "Edge Scrolling", "Pans the camera when the cursor rests near the edges of the focused window.";
        KbmInvertDragX => Control::Toggle(toggle!(kbm.invert_drag_x)), LivePreview, [Low, Low, Low],
            "Invert Drag X", "Reverses horizontal camera drag direction.";
        KbmInvertDragY => Control::Toggle(toggle!(kbm.invert_drag_y)), LivePreview, [Low, Low, Low],
            "Invert Drag Y", "Reverses vertical camera drag direction.";
        KbmInvertZoom => Control::Toggle(toggle!(kbm.invert_zoom)), LivePreview, [Low, Low, Low],
            "Invert Zoom Scroll", "Reverses scroll wheel zoom direction.";
    ] + Keybind(GameAction, "Primary & Secondary keyboard bindings. Click a slot or press Enter to rebind (Esc cancels, Del/Backspace clears; conflicts swap cleanly)."),
    Controller => [
        PadButtonPrompts => choice!(controller.button_prompts, ControllerPromptStyle), LivePreview, [Low, Low, Low],
            "Button Prompts", "Overrides on-screen controller glyph style (Auto-Detect uses USB vendor ID).";
        PadScheme => Control::PadScheme, LivePreview, [Low, Low, Low],
            "Control Scheme", "Default (Left Stick pan, Right Stick zoom) or Southpaw (swapped sticks).";
        PadSensX => Control::Slider(slider!(controller.stick_sensitivity_x, 10, 200, 5, 10)), LivePreview, [Low, Low, Low],
            "Stick Sens X", "Scales horizontal analog stick camera pan rate (10%-200%).";
        PadSensY => Control::Slider(slider!(controller.stick_sensitivity_y, 10, 200, 5, 10)), LivePreview, [Low, Low, Low],
            "Stick Sens Y", "Scales vertical stick pan & zoom rate (10%-200%).";
        PadInvertX => Control::Toggle(toggle!(controller.invert_stick_x)), LivePreview, [Low, Low, Low],
            "Invert Stick X", "Reverses horizontal controller pan axis.";
        PadInvertY => Control::Toggle(toggle!(controller.invert_stick_y)), LivePreview, [Low, Low, Low],
            "Invert Stick Y", "Reverses vertical controller pan axis.";
        PadInvertZoom => Control::Toggle(toggle!(controller.invert_zoom)), LivePreview, [Low, Low, Low],
            "Invert Stick Zoom", "Reverses controller zoom stick direction.";
        PadResponseCurve => choice!(controller.response_curve, StickResponseCurve), LivePreview, [Low, Low, Low],
            "Response Curve", "Shapes stick ramp across Standard exponential, Linear, or S-Curve Dynamic.";
        PadLeftDeadInner => Control::Slider(slider!(controller.left_deadzone_inner, 0, 40, 1, 2)), LivePreview, [Low, Low, Low],
            "Left Stick Inner DZ", "Ignores slight left-stick drift near center (0%-40%).";
        PadLeftDeadOuter => Control::Slider(slider!(controller.left_deadzone_outer, 70, 100, 1, 2)), LivePreview, [Low, Low, Low],
            "Left Stick Outer DZ", "Outer deflection saturation threshold for Left Stick (70%-100%).";
        PadRightDeadInner => Control::Slider(slider!(controller.right_deadzone_inner, 0, 40, 1, 2)), LivePreview, [Low, Low, Low],
            "Right Stick Inner DZ", "Ignores slight right-stick drift near center (0%-40%).";
        PadRightDeadOuter => Control::Slider(slider!(controller.right_deadzone_outer, 70, 100, 1, 2)), LivePreview, [Low, Low, Low],
            "Right Stick Outer DZ", "Outer deflection saturation threshold for Right Stick (70%-100%).";
        PadTriggerDeadzone => Control::Slider(slider!(controller.trigger_deadzone, 0, 50, 1, 2)), LivePreview, [Low, Low, Low],
            "Trigger Deadzone", "Minimum depression before LT/RT triggers register input.";
        PadVibrationEnabled => Control::Toggle(toggle!(controller.vibration_enabled)), LivePreview, [Low, Low, Low],
            "Vibration / Haptics", "Enables subtle haptic rumble on tactile actions and confirmation pulses.";
        PadVibrationIntensity => Control::Slider(slider!(controller.vibration_intensity, 0, 100, 5, 5)), LivePreview, [Low, Low, Low],
            "Vibration Intensity", "Scales motor strength when gamepad vibration triggers (0%-100%).";
        PadTestVibration => Control::PadTestVibration, LivePreview, [Low, Low, Low],
            "Test Vibration", "Pulses connected controllers using the configured haptic strength.";
    ] + PadBind(GamepadAction, "Custom gamepad button assignment. Conflicts automatically swap with the displaced action."),
    Gameplay => [
        PauseOnFocusLoss => Control::Toggle(toggle!(gameplay.pause_on_focus_loss)), LivePreview, [Low, Low, Low],
            "Pause on Focus Loss", "Automatically pauses world time when window loses focus.";
        ResumeOnFocusGain => Control::Toggle(toggle!(gameplay.resume_on_focus_gain)), LivePreview, [Low, Low, Low],
            "Resume on Return", "Resume when you return to the game if leaving the window paused it. Manual pauses stay paused.";
        DefaultSpeed => choice!(gameplay.default_speed, DefaultPlaybackSpeed), LivePreview, [Low, Medium, Low],
            "Default Playback Speed", "Initial world tick speed chosen on future launches (1x Normal vs Max Speed).";
        PauseInStudio => Control::Toggle(toggle!(gameplay.pause_in_studio)), LivePreview, [Low, Low, Low],
            "Pause in Studio", "Pause the island while shaping a clay ball. When off, only the ball in the Studio waits.";
        IslandHatchLimit => Control::Slider(slider!(gameplay.island_hatch_limit, 0, u16::from(MAX_ISLAND_HATCH_LIMIT), 1, 1)), RequiresApply, [High, High, High],
            "Island Awakening Limit", "Clay balls wait when the living population reaches this number. Only living creatures count. Set to 0 to pause awakenings. Larger populations use more memory.";
        AutoSave => choice!(gameplay.auto_save, AutoSaveFrequency), LivePreview, [Low, Low, Low],
            "Auto-Save Frequency", "Periodically commits a durable habitat save while running unpaused outside menus.";
        DefaultCameraMode => choice!(gameplay.default_camera_mode, CameraViewMode), LivePreview, [Low, Low, Low],
            "Default Camera Mode", "Camera view restored when launching or pressing Reset Camera View.";
        DefaultCameraDistance => choice!(gameplay.default_camera_distance, CameraDistancePreset), LivePreview, [Low, Low, Low],
            "Camera Zoom Distance", "Initial and Reset View zoom framing distance (Close, Medium, Far).";
        AutoFollowSelection => Control::Toggle(toggle!(gameplay.auto_follow_selection)), LivePreview, [Low, Low, Low],
            "Auto-Follow Selection", "Follow the starting or urgent creature. A click inspects in place. Tab always follows.";
        SmoothPortraitCamera => Control::Toggle(toggle!(gameplay.smooth_portrait_camera)), LivePreview, [Low, Low, Low],
            "Smooth Portrait Camera", "Tilts gently into close creature framing and keepsake focus glides.";
        ContextualHints => Control::Toggle(toggle!(gameplay.contextual_hints)), LivePreview, [Low, Low, Low],
            "Contextual Hints", "Shows first-visit floating invitation hints beside the Care Dock.";
        Footprints => Control::Toggle(toggle!(gameplay.field_signs_footprints)), LivePreview, [Low, Low, Low],
            "Creature Footprints", "Renders tactile soft soil trails behind moving creatures.";
        CareSleepCues => Control::Toggle(toggle!(gameplay.care_and_sleep_cues)), LivePreview, [Low, Low, Low],
            "Care & Sleep World Cues", "Renders 3D floating care feedback icons and sleep bubbles above creatures.";
    ],
    Interface => [
        UiScale => Control::Slider(slider!(interface.ui_scale_percent, 75, 150, 5, 5)), LivePreview, [Low, Low, Low],
            "HUD / UI Scale", "Scales interface layout across high-DPI displays (75%-150%; safely locked on small viewports).";
        HudOpacity => Control::Slider(slider!(interface.hud_opacity_percent, 25, 100, 5, 5)), LivePreview, [Low, Low, Low],
            "HUD Opacity", "Controls background translucency for Status Bar and Care Dock (25%-100%).";
        HudPreset => Control::HudPreset, LivePreview, [Low, Low, Low],
            "HUD Preset", "Switches between Full, Minimal, Off, and Custom HUD element visibility.";
        ShowStatusBar => Control::Toggle(toggle!(interface.show_status_bar)), LivePreview, [Low, Low, Low],
            "Status Bar", "Shows top-left rendered creature counter and playback speed chip.";
        ShowCreaturePanel => Control::Toggle(toggle!(interface.show_creature_panel)), LivePreview, [Low, Low, Low],
            "Creature Needs Panel", "Shows top-left selected creature drive bars when a creature is selected.";
        ShowCareDock => Control::Toggle(toggle!(interface.show_care_dock)), LivePreview, [Low, Low, Low],
            "Care Dock", "Shows bottom-center food, pet, toy, praise, scold, garden, and fieldglass tools.";
        ShowCornerButtons => Control::Toggle(toggle!(interface.show_corner_buttons)), LivePreview, [Low, Low, Low],
            "Menu & Shutter Buttons", "Shows top-right corner Menu and Field Camera shutter buttons.";
        ShowFocusLantern => Control::Toggle(toggle!(interface.show_focus_lantern)), LivePreview, [Low, Low, Low],
            "Focus Lantern Marker", "Displays floating 3D marker lantern above hovered/selected creatures.";
        SubtitlesMode => choice!(interface.subtitles_mode, SubtitlesMode), LivePreview, [Low, Low, Low],
            "Dialogue Subtitles", "Displays creature vocalizations and rendered SLM translations at the bottom banner.";
        SpeechFrequency => choice!(interface.speech_frequency, SpeechFrequencySetting), LivePreview, [Low, Low, Low],
            "Speech Frequency", "Controls how frequently nearby creature utterances surface visually.";
        SubtitleSize => choice!(interface.subtitle_text_size, SubtitleSize), LivePreview, [Low, Low, Low],
            "Subtitle Text Size", "Sets Dialogue Subtitle banner typography scale (Small to Extra Large).";
        SubtitleBgOpacity => Control::Slider(slider!(interface.subtitle_bg_opacity_percent, 0, 100, 5, 10)), LivePreview, [Low, Low, Low],
            "Subtitle Backing Opacity", "Controls contrast plate darkness behind Dialogue Subtitles (0%-100%).";
        SubtitleSpeakerNames => Control::Toggle(toggle!(interface.subtitle_speaker_names)), LivePreview, [Low, Low, Low],
            "Subtitle Speaker Names", "Prefixes active subtitles with the speaking creature's name.";
        SubtitleColor => choice!(interface.subtitle_text_color, SubtitleColor), LivePreview, [Low, Low, Low],
            "Subtitle Text Color", "Selects high-legibility ink tint for dialogue subtitles.";
        PerfOverlay => choice!(interface.performance_overlay, PerformanceOverlayMode), LivePreview, [Low, Low, Low],
            "Performance Overlay", "Displays real-time FPS, frame time ms, CPU/RAM usage, adapter, and simulation tick.";
        OverlayPosition => choice!(interface.overlay_position, OverlayCorner), LivePreview, [Low, Low, Low],
            "Overlay Position", "Selects screen corner for the Performance Telemetry overlay.";
    ],
    Accessibility => [
        ColorblindMode => choice!(accessibility.colorblind_mode, ColorblindMode), LivePreview, [Low, Low, Low],
            "Colorblind Mode", "Applies Daltonization shift to warning meters, subtitles, and optional full-world color grading.";
        ColorblindScope => choice!(accessibility.colorblind_scope, ColorblindScope), LivePreview, [Low, Low, Low],
            "Colorblind Scope", "Choose between UI/HUD Only or Full World + UI color adaptation.";
        ColorblindIntensity => Control::Slider(slider!(accessibility.colorblind_intensity_percent, 0, 100, 5, 10)), LivePreview, [Low, Low, Low],
            "Colorblind Intensity", "Scales blend strength of the active colorblind transformation (0%-100%).";
        HighContrastMode => Control::Toggle(toggle!(accessibility.high_contrast_mode)), LivePreview, [Low, Low, Low],
            "High Contrast Mode", "Maximizes borders, text brightness, and subtitle contrast cards for high legibility.";
        UiTextSize => choice!(accessibility.ui_text_size, UiTextSize), LivePreview, [Low, Low, Low],
            "UI Text Size", "Enlarges menu, settings, and subtitle typography (Normal vs Large).";
        ReducedMotion => Control::Toggle(toggle!(accessibility.reduced_motion)), LivePreview, [Low, Low, Low],
            "Reduced Motion", "Disables grass wind sway, camera portrait tilt sweeps, and floating cue bobbing.";
        UrgentNeedCaptions => Control::Toggle(toggle!(accessibility.urgent_need_captions)), LivePreview, [Low, Low, Low],
            "Off-Screen Urgent Captions", "Shows a clear visual alert pill whenever any creature has an urgent unaddressed need.";
        HoldToGrabTiming => choice!(accessibility.hold_to_grab_timing, HoldTimingMode), LivePreview, [Low, Low, Low],
            "Harvest Hold Time", "How long to hold a ripe plant before picking. Right-click loose items instantly.";
        AccessMonoAudio => Control::Toggle(toggle!(audio.mono_audio)), LivePreview, [Low, Low, Low],
            "Mono Audio (Synced)", "Mixes stereo audio down to mono output (mirrored with Audio tab).";
    ],
}

fn audio_bus_muted(s: &PlayerSettings, id: SettingId) -> Option<bool> {
    let Control::AudioBus(_, mute) = id.control() else { return None };
    Some((mute.read)(s))
}

fn toggle_audio_bus_mute(s: &mut PlayerSettings, id: SettingId) {
    if let Control::AudioBus(_, mute) = id.control() {
        (mute.flip)(s);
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
    scroll_drag: Option<(f32, f32)>,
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
            scroll_drag: None,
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
            self.scroll_drag = None;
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
struct SettingsScrollThumb;

/// The thumb follows the measured content. Wrapped bindings and text scaling
/// can make a row several lines tall.
fn scroll_geometry(height: f32, extent: f32, scroll: f32) -> (f32, f32) {
    let track = (height - 16.).max(0.);
    let thumb = (track * height / (height + extent).max(1.)).max(20.).min(track);
    let travel = (track - thumb).max(0.);
    (thumb, 8. + travel * (scroll / extent.max(1.)).clamp(0., 1.))
}

fn sync_scroll_thumb(world: &mut World) {
    let Some(view) = world.query_filtered::<&ComputedNode, With<SettingsRowsViewport>>().iter(world).next() else {
        return;
    };
    let height = view.size().y * view.inverse_scale_factor();
    let extent = view.content_size().y * view.inverse_scale_factor() - height;
    let (length, top) = scroll_geometry(height, extent, world.resource::<SettingsUiState>().scroll_y);
    for mut n in world.query_filtered::<&mut Node, With<SettingsScrollThumb>>().iter_mut(world) {
        set_display_if_changed(&mut n, if extent > 1. && length > 0. { Display::Flex } else { Display::None });
        if n.top != px(top) {
            n.top = px(top);
        }
        if n.height != px(length) {
            n.height = px(length);
        }
    }
}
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
struct InspectorFor(SettingsTab);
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
struct SettingsHeading;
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
        border: UiRect::all(Val::Px(1.0)),
        border_radius: BorderRadius::all(Val::Px(5.0)),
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
            UiPointer::None,
            FocusPolicy::Block,
            accessibility,
            btn_node(height),
            BackgroundColor(bg),
            BorderColor::all(ink::STONE),
        ))
        .with_children(|b| {
            b.spawn((lbl_extra, txt_bundle(text, font_px, ink::INK)));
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
            ink::heading(root, SettingsHeading, ink::text("Settings", 23.0));
            // Top tab bar
            root.spawn((
                Name::new("Settings Tabs"),
                SettingsTabStrip,
                SettingsAccessNode,
                acc_node(Role::TabList, "Settings Categories"),
                Node {
                    justify_content: JustifyContent::Center,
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
                TextColor(ink::WALNUT),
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
                            flex_basis: Val::Percent(69.0),
                            height: Val::Percent(100.0),
                            min_height: Val::Px(48.0),
                            flex_direction: FlexDirection::Column,
                            row_gap: Val::Px(4.0),
                            padding: UiRect { right: px(15), ..UiRect::all(px(6)) },
                            border: UiRect::all(Val::Px(1.0)),
                            border_radius: BorderRadius::all(Val::Px(12.0)),
                            overflow: Overflow::scroll_y(),
                            ..default()
                        },
                        BackgroundColor(ink::PAPER),
                        BorderColor::all(ink::STONE),
                    ))
                    .with_children(|list| {
                        list.spawn((
                            Name::new("Settings scrollbar"),
                            SettingsScrollThumb,
                            bevy::ui::IgnoreScroll(BVec2::TRUE),
                            UiPointer::None,
                            FocusPolicy::Block,
                            Node {
                                display: Display::None,
                                position_type: PositionType::Absolute,
                                right: px(3),
                                width: px(9),
                                ..ink::border(0., 5.)
                            },
                            BackgroundColor(ink::STONE),
                        ));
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
                            flex_basis: Val::Percent(31.0),
                            flex_direction: FlexDirection::Column,
                            row_gap: Val::Px(6.0),
                            padding: UiRect::all(Val::Px(10.0)),
                            border: UiRect::all(Val::Px(1.0)),
                            border_radius: BorderRadius::all(Val::Px(12.0)),
                            overflow: Overflow::clip(),
                            ..default()
                        },
                        BackgroundColor(ink::WELL),
                        BorderColor::all(ink::STONE),
                    ))
                    .with_children(|insp| {
                        insp.spawn((SettingsInspectorTitle, txt_bundle("Display Mode", 14.0, ink::MOSS)));
                        insp.spawn((
                            SettingsInspectorImpact,
                            txt_bundle("GPU: Low | CPU: Low | VRAM: Low", 11.5, ink::WALNUT),
                        ));
                        insp.spawn((SettingsInspectorDesc, txt_bundle("", 12.0, ink::INK)));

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
                            InspectorFor(SettingsTab::Display),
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
                            InspectorFor(SettingsTab::Accessibility),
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
                                    BackgroundColor(ink::MOSS),
                                ));
                            }
                        });
                        // Live Subtitle Card Preview
                        insp.spawn((
                            InspectorFor(SettingsTab::Interface),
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
                            p.spawn((SettingsSubPreviewText, txt_bundle("", 11.5, ink::INK)));
                        });
                        insp.spawn((
                            InspectorFor(SettingsTab::Graphics),
                            SettingsInspectorHardware,
                            SettingsAccessNode,
                            acc_node(Role::GenericContainer, "Hardware Info"),
                            Text::new(""),
                            TextFont::from_font_size(10.5),
                            TextColor(ink::WALNUT),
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
                        "Q/E  Tabs    Wheel  Scroll    Arrows  Adjust    Enter  Select    Esc  Back",
                        12.0,
                        ink::WALNUT,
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
                UiPointer::None,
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
                BackgroundColor(Color::srgba_u8(46, 35, 26, 128)),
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
                        BackgroundColor(ink::PAPER),
                        BorderColor::all(ink::STONE),
                    ))
                    .with_children(|dialog| {
                        dialog.spawn((SettingsModalTitle, SettingsModalNode, txt_bundle("Confirm", 15.0, ink::MOSS)));
                        dialog.spawn((SettingsModalBody, SettingsModalNode, txt_bundle("", 12.5, ink::INK)));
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
        UiPointer::None,
        bevy::picking::Pickable { should_block_lower: false, ..default() },
        acc_node(Role::GenericContainer, ""),
        Node {
            width: Val::Percent(100.0),
            min_height: Val::Px(36.0),
            padding: UiRect::axes(Val::Px(8.0), Val::Px(4.0)),
            border: UiRect::bottom(Val::Px(1.0)),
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
        BorderColor::all(ink::STONE),
    ))
    .with_children(|row| {
        row.spawn((
            SettingsRowMember(idx),
            SettingsAccessNode,
            acc_node(Role::GenericContainer, ""),
            Node { flex_shrink: 1.0, ..row_inline(6.0, false) },
        ))
        .with_children(|left| {
            left.spawn((SettingsRowLabel(idx), SettingsRowMember(idx), txt_bundle("", 14.0, ink::INK)));
            left.spawn((SettingsRowBadge(idx), SettingsRowMember(idx), txt_bundle("", 10.0, ink::WALNUT)));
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
                                ink::PAPER,
                                (txt, 12.0),
                            );
                        } else {
                            spawn_labeled_btn(
                                wrap,
                                (SettingsRowStepBtn { index: idx, dir }, SettingsRowMember(idx)),
                                SettingsRowMember(idx),
                                acc_node(Role::Button, a11y_lbl),
                                26.0,
                                ink::PAPER,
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
                    row_inline(12.0, true),
                ))
                .with_children(|wrap| {
                    wrap.spawn((
                        SettingsRowValueText(idx),
                        SettingsRowMember(idx),
                        Node { width: Val::Px(64.0), flex_shrink: 0.0, ..default() },
                        TextLayout::no_wrap().with_justify(Justify::Right),
                        Text::new(""),
                        TextFont::from_font_size(12.0),
                        TextColor(ink::INK),
                        Pickable::IGNORE,
                    ));
                    wrap.spawn((
                        SettingsSliderTrack(idx),
                        SettingsRowMember(idx),
                        SettingsAccessNode,
                        UiPointer::None,
                        FocusPolicy::Block,
                        acc_node(Role::Slider, "Slider"),
                        Node {
                            width: px(126),
                            height: px(26),
                            margin: UiRect::right(px(4)),
                            align_items: AlignItems::Center,
                            ..default()
                        },
                    ))
                    .with_children(|track| {
                        // Keep the whole row-height hit target. Only the painted rail
                        // is thin, and the thumb never intercepts drag events.
                        track
                            .spawn((
                                Node { width: percent(100), height: px(8), ..ink::border(1., 4.) },
                                BackgroundColor(ink::WELL),
                                BorderColor::all(ink::WALNUT),
                                ink::decoration(),
                            ))
                            .with_children(|rail| {
                                rail.spawn((
                                    SettingsSliderFill(idx),
                                    Node {
                                        width: percent(50),
                                        height: percent(100),
                                        align_items: AlignItems::Center,
                                        ..ink::border(0., 4.)
                                    },
                                    BackgroundColor(ink::SAGE),
                                    ink::decoration(),
                                ))
                                .with_children(|fill| {
                                    fill.spawn((
                                        Node {
                                            position_type: PositionType::Absolute,
                                            right: px(-7),
                                            width: px(14),
                                            height: px(14),
                                            ..ink::border(1.5, 7.)
                                        },
                                        BackgroundColor(ink::PAPER),
                                        BorderColor::all(ink::WALNUT),
                                        ink::decoration(),
                                    ));
                                });
                            });
                    });
                    wrap.spawn((
                        SettingsRowMuteBtn(idx),
                        SettingsRowMember(idx),
                        SettingsAccessNode,
                        UiPointer::None,
                        FocusPolicy::Block,
                        acc_node(Role::Switch, "Mute Bus"),
                        Node { width: Val::Px(66.0), ..btn_node(24.0) },
                        BackgroundColor(ink::PAPER),
                        BorderColor::all(ink::STONE),
                    ))
                    .with_children(|b| {
                        b.spawn((SettingsRowMuteText(idx), SettingsRowMember(idx), txt_bundle("Mute", 12.0, ink::INK)));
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
                            ink::PAPER,
                            (txt, 11.0),
                        );
                    }
                });
        });
    });
}

// ---------- Value Reading, Formatting & Mutation ----------

fn monitor_choices(monitors: &[DetectedMonitorInfo]) -> Vec<Option<&str>> {
    let mut list = vec![None];
    for mon in monitors {
        let name = Some(mon.name.as_str());
        if !list.contains(&name) {
            list.push(name);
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

fn slider_numeric_spec(settings: &PlayerSettings, id: SettingId) -> Option<(f64, f64, f64, f64)> {
    match id.control() {
        Control::Slider(spec) | Control::AudioBus(spec, _) => {
            let value = (spec.read)(settings).clamp(spec.min, spec.max);
            Some((value.into(), spec.min.into(), spec.max.into(), spec.drag_step.into()))
        }
        Control::GameplayFpsLimit => {
            Some((settings.display.gameplay_fps_limit.as_slider_value().into(), 30., 305., 5.))
        }
        _ => None,
    }
}

fn slider_fraction(settings: &PlayerSettings, id: SettingId) -> Option<f32> {
    let (val, min, max, _) = slider_numeric_spec(settings, id)?;
    Some(((val - min) / (max - min).max(1.0)).clamp(0.0, 1.0) as f32)
}

fn apply_slider_fraction(settings: &mut PlayerSettings, id: SettingId, t: f32) {
    let t = t.clamp(0.0, 1.0);
    match id.control() {
        Control::Slider(spec) | Control::AudioBus(spec, _) => {
            let raw = f32::from(spec.min) + t * f32::from(spec.max - spec.min);
            let step = (raw / f32::from(spec.drag_step)).round() as u16;
            (spec.write)(settings, step.saturating_mul(spec.drag_step).clamp(spec.min, spec.max));
        }
        Control::GameplayFpsLimit => {
            let v = 30.0 + t * 275.0;
            settings.display.gameplay_fps_limit = if v >= 303.0 {
                FpsLimit::Unlimited
            } else {
                FpsLimit::Fixed(((v / 5.0).round() as u16).saturating_mul(5).clamp(30, 300))
            };
        }
        _ => return,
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
    match id.control() {
        Control::Toggle(toggle) => if (toggle.read)(s) { "On" } else { "Off" }.into(),
        Control::Slider(spec) if id == SettingId::IslandHatchLimit => match (spec.read)(s) {
            0 => "Paused".into(),
            n => n.to_string(),
        },
        Control::Slider(spec) | Control::AudioBus(spec, _) => format!("{}%", (spec.read)(s)),
        Control::GameplayFpsLimit => s.display.gameplay_fps_limit.label(),
        Control::Choice { label, .. } => label(s).into(),
        Control::PadBind(_) | Control::Keybind(_) => String::new(),
        Control::DisplayMode => s.display.display_mode.label().to_string(),
        Control::Monitor => s.display.monitor_name.clone().unwrap_or_else(|| "Primary Display".into()),
        Control::Resolution if s.display.display_mode == DisplayMode::BorderlessWindowed => {
            format!("{}x{} (Desktop in Borderless)", s.display.resolution.0, s.display.resolution.1)
        }
        Control::Resolution => format!("{}x{}", s.display.resolution.0, s.display.resolution.1),
        Control::RefreshRate => s.display.refresh_rate_hz.map_or_else(|| "Native".into(), |hz| format!("{hz} Hz")),
        Control::GraphicsPreset => s.graphics.preset.label().to_string(),
        Control::WorldScaleProfile => s.graphics.world_scale_profile.label().to_string(),
        Control::TestAudio => "Play Chime".into(),
        Control::PadScheme => s.controller.control_scheme.label().to_string(),
        Control::PadTestVibration => "Pulse".into(),
        Control::HudPreset => s.interface.hud_preset.label().to_string(),
    }
}

// Arrows select the next preset even when the slider is between two presets.
fn step_fps(limit: FpsLimit, dir: i8) -> FpsLimit {
    const STEPS: [u16; 8] = [30, 60, 90, 120, 144, 165, 240, 300];
    let FpsLimit::Fixed(fps) = limit else {
        return FpsLimit::Fixed(if dir >= 0 { 30 } else { 300 });
    };
    let next = if dir >= 0 { STEPS.into_iter().find(|&n| n > fps) } else { STEPS.into_iter().rev().find(|&n| n < fps) };
    next.map_or(FpsLimit::Unlimited, FpsLimit::Fixed)
}

pub(crate) fn adjust_setting(
    state: &mut PlayerSettingsState,
    ui: &mut SettingsUiState,
    id: SettingId,
    dir: i8,
    audio: &mut Option<AudioEventQueue>,
) {
    let d = &mut state.draft;
    let display = &mut d.display;
    let selected = |name: Option<&str>| DetectedMonitorInfo::select(&state.monitors, name);
    match id.control() {
        Control::Toggle(toggle) => (toggle.flip)(d),
        Control::Choice { step, .. } => step(d, dir),
        Control::Slider(spec) | Control::AudioBus(spec, _) => {
            let current = (spec.read)(d);
            let next = if dir >= 0 {
                current.saturating_add(spec.key_step).min(spec.max)
            } else {
                current.saturating_sub(spec.key_step).max(spec.min)
            };
            (spec.write)(d, next);
        }
        Control::GameplayFpsLimit => display.gameplay_fps_limit = step_fps(display.gameplay_fps_limit, dir),
        Control::DisplayMode => {
            display.display_mode = cycle_slice(&DisplayMode::ALL, display.display_mode, dir);
            if let Some(mon) = selected(display.monitor_name.as_deref()) {
                mon.constrain_exclusive_mode(display);
            }
        }
        Control::Monitor | Control::Resolution => {
            if id == SettingId::Monitor {
                let choices = monitor_choices(&state.monitors);
                display.monitor_name = cycle_slice(&choices, display.monitor_name.as_deref(), dir).map(str::to_owned);
            }
            let monitor = selected(display.monitor_name.as_deref());
            if id == SettingId::Resolution {
                let choices = resolution_choices(monitor, display.resolution, display.display_mode);
                display.resolution = cycle_slice(&choices, display.resolution, dir);
            } else if let Some(mon) = monitor {
                let native = (mon.physical_size.x.max(640), mon.physical_size.y.max(360));
                mon.constrain_exclusive_mode(display);
                if !resolution_choices(monitor, native, display.display_mode).contains(&display.resolution) {
                    display.resolution = native;
                }
            }
            if monitor.is_some() && display.refresh_rate_hz.is_some() {
                let rates = refresh_choices(monitor, display.resolution, None, display.display_mode);
                if !rates.contains(&display.refresh_rate_hz) {
                    display.refresh_rate_hz = None;
                }
            }
        }
        Control::RefreshRate => {
            let monitor = selected(display.monitor_name.as_deref());
            let choices = refresh_choices(monitor, display.resolution, display.refresh_rate_hz, display.display_mode);
            display.refresh_rate_hz = cycle_slice(&choices, display.refresh_rate_hz, dir);
        }
        Control::GraphicsPreset => {
            let base =
                if d.graphics.preset == GraphicsPreset::Custom { GraphicsPreset::High } else { d.graphics.preset };
            d.graphics.apply_preset(cycle_slice(&GraphicsPreset::SELECTABLE, base, dir));
        }
        Control::WorldScaleProfile => {
            d.graphics.world_scale_profile =
                cycle_slice(ProductionFrontendProfileId::all(), d.graphics.world_scale_profile, dir);
        }
        Control::TestAudio => {
            if let Some(q) = audio {
                q.push(AudioCue::TestTone);
            }
            return;
        }
        Control::Keybind(action) => {
            if ui.sub_slot == 2 {
                d.kbm.clear_key(action, BindingSlotIndex::Primary);
                d.kbm.clear_key(action, BindingSlotIndex::Secondary);
            } else {
                let slot = if ui.sub_slot == 1 { BindingSlotIndex::Secondary } else { BindingSlotIndex::Primary };
                ui.active_modal = Some(SettingsModal::CaptureKey { action, slot });
                ui.release_gate = true;
            }
        }
        Control::PadScheme => {
            let next =
                cycle_slice(&[ControllerScheme::Default, ControllerScheme::Southpaw], d.controller.control_scheme, dir);
            d.controller.set_control_scheme(next);
        }
        Control::PadTestVibration => {
            state.test_rumble_requested = true;
            return;
        }
        Control::PadBind(action) => {
            if ui.sub_slot == 2 {
                d.controller.clear_button(action);
            } else {
                ui.active_modal = Some(SettingsModal::CaptureGamepad { action });
                ui.release_gate = true;
            }
        }
        Control::HudPreset => {
            let base =
                if d.interface.hud_preset == HudPreset::Custom { HudPreset::Full } else { d.interface.hud_preset };
            d.interface.apply_hud_preset(cycle_slice(
                &[HudPreset::Full, HudPreset::Minimal, HudPreset::Off],
                base,
                dir,
            ));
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
    fn read<'a>(
        kb: &ButtonInput<KeyCode>,
        key_msgs: impl Iterator<Item = &'a KeyboardInput>,
        window_id: Option<Entity>,
        need_capture: bool,
    ) -> Self {
        let jp = |k| kb.just_pressed(k);
        // Synthetic button presses may lack messages. When present, require a fresh press in this window.
        let mut activate = [KeyCode::Enter, KeyCode::NumpadEnter, KeyCode::Space].map(|k| (k, None));
        for m in key_msgs.filter(|m| m.state == ButtonState::Pressed) {
            if let Some((_, fresh)) = activate.iter_mut().find(|(k, _)| *k == m.key_code) {
                *fresh.get_or_insert(false) |= !m.repeat && window_id.is_none_or(|w| m.window == w);
            }
        }
        let enter_fresh = activate.into_iter().any(|(key, fresh)| jp(key) && fresh.unwrap_or(true));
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
        .query::<(&T, Ref<UiPointer>)>()
        .iter(world)
        .find_map(|(c, i)| (i.is_changed() && *i == UiPointer::Pressed).then_some(c))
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
        ui.scroll_drag = None;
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
    let (keys, acc_reqs, wheel_lines, measured, acc_viewport_id, units, viewport_origin_x) = {
        let keys = world.resource_scope(|world, mut cursors: Mut<SettingsInputCursors>| {
            let events = world.get_resource::<Messages<KeyboardInput>>().map(|m| cursors.nav_key_reader.read(m));
            KeySnap::read(
                world.resource::<ButtonInput<KeyCode>>(),
                events.into_iter().flatten(),
                window_id,
                need_capture,
            )
        });
        let acc_reqs: Vec<(u64, AccessibleAction, Option<accesskit::ActionData>)> =
            world.resource_scope(|world, mut cursors: Mut<SettingsInputCursors>| {
                world
                    .get_resource::<Messages<ActionRequest>>()
                    .map(|m| {
                        cursors
                            .accessible_reader
                            .read(m)
                            .map(|r| (r.0.target_node.0, r.0.action, r.0.data.clone()))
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
        (keys, acc_reqs, wheel_lines, measured, acc_viewport_id, units, viewport_origin_x)
    };

    let tab_click = pressed_control::<SettingsTabBtn>(world, left_pressed).map(|b| b.0);
    let footer_click = pressed_control::<SettingsFooterBtn>(world, left_pressed).map(|b| (b.0, b.1));
    let modal_click = pressed_control::<SettingsModalBtn>(world, left_pressed).map(|b| b.0);
    let step_click = pressed_control::<SettingsRowStepBtn>(world, left_pressed).map(|b| (b.index, b.dir));
    let mute_click = pressed_control::<SettingsRowMuteBtn>(world, left_pressed).map(|b| b.0);
    let bind_click = pressed_control::<SettingsRowBindBtn>(world, left_pressed).map(|b| (b.index, b.slot));
    let slider_pressed_row = pressed_control::<SettingsSliderTrack>(world, left_pressed).map(|s| s.0);
    let row_hovered = world
        .query::<(&SettingsRow, &UiPointer)>()
        .iter(world)
        .find_map(|(r, i)| (*i != UiPointer::None).then_some(r.0));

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
            gp_any_bind =
                CAPTURE_BUTTONS.iter().copied().find(|&b| pad.just_pressed(b)).and_then(gamepad_button_to_bindable);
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
            ui.scroll_drag = None;
            trigger_footer(action, &mut settings, &mut ui, &mut audio, &mut exit_to_main);
        } else if let Some((tab, click)) = tab_request {
            ui.select_tab(tab);
            if click {
                if let Some(a) = &mut audio {
                    a.push(AudioCue::UiClick);
                }
            }
        } else {
            if let Some((_, view, _)) = measured {
                let height = view.size().y * units;
                let (length, _) = scroll_geometry(height, max_scroll, original_scroll);
                let travel = height - 16. - length;
                if pressed_control::<SettingsScrollThumb>(world, left_pressed).is_some() {
                    ui.scroll_drag = cursor.map(|p| (p.y, original_scroll));
                }
                if let (Some((start, scroll)), Some(p)) = (ui.scroll_drag, cursor) {
                    if travel > 0. && (left_down || left_released) {
                        ui.scroll_y = (scroll + (p.y - start) * units * max_scroll / travel).clamp(0., max_scroll);
                    }
                }
            }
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
                ui.scroll_drag = None;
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
    ui.scroll_drag = None;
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
            "Apply your changes before leaving?".into(),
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
            "Restore the defaults for all tabs?".into(),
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

// Navigation changes frequently. Keep it separate so moving focus never clones key maps or monitors.
#[derive(PartialEq)]
struct SettingsView {
    viewport: Vec2,
    tab: SettingsTab,
    focus: (FocusZone, usize, usize, usize),
    hovered_row: Option<usize>,
    hovered_button: Option<Entity>,
    scroll_y: f32,
    modal: Option<SettingsModal>,
    dirty: bool,
    input: ActiveInputKind,
    prompts: ControllerPromptStyle,
    restart: bool,
    seconds: Option<u32>,
}

#[derive(Resource)]
struct SettingsPresentation {
    view: SettingsView,
    conflict: Option<String>,
    draft: PlayerSettings,
    notices: [Option<String>; 3],
    monitors: Vec<(Entity, UVec2, String, Option<u32>)>,
}

impl SettingsPresentation {
    fn matches_settings(&self, ui: &SettingsUiState, ps: &PlayerSettingsState) -> bool {
        self.conflict == ui.last_conflict_notice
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
    sync_scroll_thumb(world);
    let hovered_button = world
        .query_filtered::<(Entity, &UiPointer), Or<(With<SettingsTabBtn>, With<SettingsFooterBtn>)>>()
        .iter(world)
        .find_map(|(e, i)| (*i == UiPointer::Hovered).then_some(e));

    if let (Some(ui), Some(ps)) = (world.get_resource::<SettingsUiState>(), world.get_resource::<PlayerSettingsState>())
    {
        let view = SettingsView {
            viewport,
            tab: ui.tab,
            focus: (ui.focus_zone, ui.selected_row, ui.selected_footer, ui.sub_slot),
            hovered_row: ui.hovered_row,
            hovered_button,
            scroll_y: ui.scroll_y,
            modal: ui.active_modal,
            dirty: ps.is_dirty(),
            input: ps.active_input,
            prompts: ps.effective_prompt_style(),
            restart: ps.restart_required_pending,
            seconds: ps.pending_display_revert.as_ref().map(|r| r.remaining_secs.ceil() as u32),
        };
        if let Some(cache) = world.get_resource::<SettingsPresentation>().filter(|c| c.matches_settings(ui, ps)) {
            if cache.view == view {
                return;
            }
            world.resource_mut::<SettingsPresentation>().view = view;
        } else {
            world.insert_resource(SettingsPresentation {
                view,
                conflict: ui.last_conflict_notice.clone(),
                draft: ps.draft.clone(),
                notices: [ps.save_error_notice.clone(), ps.recovery_notice.clone(), ps.status_notice.clone()],
                monitors: ps
                    .monitors
                    .iter()
                    .map(|m| (m.entity, m.physical_size, m.name.clone(), m.native_refresh_hz))
                    .collect(),
            });
        }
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
                let val_str = settings_opt.filter(|_| sb.dir == 0).map_or_else(String::new, |s| value_label(s, sid));
                let lbl = match sb.dir {
                    -1 => format!("{}: Previous", m.title),
                    0 if val_str.is_empty() => m.title.to_string(),
                    0 => format!("{}: {val_str}", m.title),
                    _ => format!("{}: Next", m.title),
                };
                node.set_label(lbl);
                if m.kind == ControlKind::Toggle && sb.dir == 0 {
                    node.set_toggled(if val_str == "On" { Toggled::True } else { Toggled::False });
                } else {
                    // A pooled toggle can become a stepper or action after changing tabs.
                    node.clear_toggled();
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
        Vec2::new((viewport.x - 24.0).clamp(288.0, 940.0), (viewport.y - bottom - 24.0).clamp(184.0, 640.0));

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
                node.flex_basis = Val::Percent(31.0);
                node.flex_grow = 1.0;
                node.max_height = Val::Auto;
                node.padding = UiRect::all(Val::Px(10.0));
            }
        } else if scroll_opt.is_some() {
            node.flex_basis = if compact { Val::Auto } else { Val::Percent(69.0) };
        } else if legend_opt.is_some() {
            set_display_if_changed(
                &mut node,
                if viewport.x < 480.0 || viewport.y < 380.0 { Display::None } else { Display::Flex },
            );
        }
    }
    for mut sp in world.query_filtered::<&mut ScrollPosition, With<SettingsRowsViewport>>().iter_mut(world) {
        sp.0.y = ui.scroll_y;
    }

    for mut node in world.query_filtered::<&mut Node, With<SettingsHeading>>().iter_mut(world) {
        set_display_if_changed(&mut node, if compact { Display::None } else { Display::Flex });
    }

    // 3. Tabs & Banner
    let focus_border = if high_contrast { ink::INK } else { ink::WALNUT };
    for (btn, int, mut node, mut bg, mut border) in world
        .query::<(&SettingsTabBtn, &UiPointer, &mut Node, &mut BackgroundColor, &mut BorderColor)>()
        .iter_mut(world)
    {
        node.height = Val::Px(if tiny {
            20.0
        } else if compact {
            28.0
        } else {
            32.0
        });
        node.flex_grow = if compact { 0. } else { 1. };
        node.padding = UiRect::axes(Val::Px(if tiny { 4.0 } else { 8.0 }), Val::Px(if tiny { 1.0 } else { 3.0 }));
        let active_tab = btn.0 == ui.tab;
        bg.set_if_neq(BackgroundColor(if active_tab {
            ink::GOLD
        } else if *int == UiPointer::Hovered {
            ink::HOVER
        } else {
            ink::WELL
        }));
        border.set_if_neq(BorderColor::all(if active_tab { focus_border } else { ink::STONE }));
    }
    for mut font in world.query_filtered::<&mut TextFont, With<SettingsTabBtnLabel>>().iter_mut(world) {
        font.font_size = bevy::text::FontSize::Px(if tiny { 9.5 } else { 13.5 * text_scale });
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
        world.query::<(&SettingsRow, &UiPointer, &mut Node, &mut BackgroundColor, &mut BorderColor)>().iter_mut(world)
    {
        let show = row.0 < rows.len();
        set_display_if_changed(&mut node, if show { Display::Flex } else { Display::None });
        if !show {
            continue;
        }
        let focused = ui.focus_zone == FocusZone::Rows && ui.selected_row == row.0;
        bg.set_if_neq(BackgroundColor(if focused {
            ink::HOVER
        } else if *int != UiPointer::None {
            ink::WELL
        } else {
            Color::NONE
        }));
        border.set_if_neq(BorderColor::all(if focused { focus_border } else { ink::STONE }));
    }
    for (lbl, mut text, mut font, mut color) in
        world.query::<(&SettingsRowLabel, &mut Text, &mut TextFont, &mut TextColor)>().iter_mut(world)
    {
        if let Some(&sid) = rows.get(lbl.0) {
            set_text_if_changed(&mut text, meta(sid).title);
            font.font_size = bevy::text::FontSize::Px(if tiny { 10.5 } else { 14.0 * text_scale });
            color.set_if_neq(TextColor(if high_contrast { Color::BLACK } else { ink::INK }));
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
            color.set_if_neq(TextColor(if lbl == "On" { ink::MOSS } else { ink::INK }));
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
            color.set_if_neq(TextColor(if muted { ink::RUST } else { ink::INK }));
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
            border.set_if_neq(if sub_focused { BorderColor::all(ink::MOSS) } else { BorderColor::all(ink::STONE) });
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

    // The performance estimate only applies to graphics and display controls.
    for mut node in world.query_filtered::<&mut Node, With<SettingsInspectorImpact>>().iter_mut(world) {
        set_display_if_changed(
            &mut node,
            if matches!(ui.tab, SettingsTab::Graphics | SettingsTab::Display) && !compact {
                Display::Flex
            } else {
                Display::None
            },
        );
    }

    // 5. Inspector, Calibration Swatches, Subtitle Preview & Hardware
    // Keep the relevant preview next to the selected setting. Hide hardware
    // information and calibration strips on unrelated pages.
    for (scope, mut node, mut access) in
        world.query::<(&InspectorFor, &mut Node, &mut AccessibilityNode)>().iter_mut(world)
    {
        let shown = scope.0 == ui.tab && !compact;
        set_display_if_changed(&mut node, if shown { Display::Flex } else { Display::None });
        if !shown {
            access.set_hidden();
        }
    }
    let inspect_id = rows.get(ui.hovered_row.unwrap_or(ui.selected_row)).copied().unwrap_or(SettingId::DisplayMode);
    let im = meta(inspect_id);
    for (mut t, mut f) in
        world.query_filtered::<(&mut Text, &mut TextFont), With<SettingsInspectorTitle>>().iter_mut(world)
    {
        set_text_if_changed(&mut t, &format!("{}   ·   {}", im.title, im.apply_mode.label()));
        f.font_size = bevy::text::FontSize::Px(if tiny { 11.0 } else { 16.0 * text_scale });
    }
    for (mut t, mut c) in
        world.query_filtered::<(&mut Text, &mut TextColor), With<SettingsInspectorImpact>>().iter_mut(world)
    {
        set_text_if_changed(
            &mut t,
            &format!("GPU  {}      CPU  {}      VRAM  {}", im.gpu.short(), im.cpu.short(), im.vram.short()),
        );
        c.set_if_neq(TextColor(im.apply_mode.color()));
    }
    for (mut t, mut f) in
        world.query_filtered::<(&mut Text, &mut TextFont), With<SettingsInspectorDesc>>().iter_mut(world)
    {
        set_text_if_changed(&mut t, im.description);
        f.font_size = bevy::text::FontSize::Px(if tiny { 9.5 } else { 13.5 * text_scale });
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
        font.font_size =
            bevy::text::FontSize::Px((active.interface.subtitle_text_size.font_px() * 0.68).clamp(10.0, 18.0));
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
            "Q/E  Tabs    Wheel  Scroll    Arrows  Adjust    Enter  Select    Esc  Back".into()
        };
        set_text_if_changed(&mut leg, &next);
    }
    for (fbtn, int, mut node, mut bg, mut border) in world
        .query::<(&SettingsFooterBtn, &UiPointer, &mut Node, &mut BackgroundColor, &mut BorderColor)>()
        .iter_mut(world)
    {
        node.height = Val::Px(if tiny { 22.0 } else { 32.0 });
        node.padding = UiRect::axes(Val::Px(if tiny { 5.0 } else { 8.0 }), Val::Px(if tiny { 1.0 } else { 3.0 }));
        let focused = ui.focus_zone == FocusZone::Footer && ui.selected_footer == fbtn.1;
        bg.set_if_neq(BackgroundColor(if fbtn.0 == FooterAction::Apply && dirty {
            ink::GOLD
        } else if *int == UiPointer::Hovered || focused {
            ink::HOVER
        } else {
            ink::WELL
        }));
        border.set_if_neq(BorderColor::all(if focused { focus_border } else { ink::STONE }));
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
        font.font_size = bevy::text::FontSize::Px(if tiny { 10.0 } else { 14.0 * text_scale });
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
            bg.set_if_neq(BackgroundColor(if b.0 == *selected { ink::GOLD } else { ink::WELL }));
            border.set_if_neq(BorderColor::all(if b.0 == *selected { ink::MOSS } else { ink::STONE }));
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
    crate::production_voxel_renderer::set_input_focus(&mut input_focus, focus_target);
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
            adapter_name: Some("Test GPU".into()),
            backend_api: Some("Vulkan".into()),
            ..crate::production_voxel_renderer::settings_runtime::tests::test_state(dir)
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
        let height = crate::production_voxel_renderer::care_dock::dock_size(size).y;
        let safe_inset = size.y * 0.075;
        assert!((size.y - top - height - safe_inset - 12.0).abs() < 0.01);
        assert!((top - (size.y - bottom) - 8.0).abs() < 0.01);
    }

    #[test]
    fn subtitle_preview_starts_with_speech_and_tracks_optional_names_and_translation() {
        let dir = TempDir::new("subtitle-preview");
        let mut app = settings_test_app(&dir.0);
        let w = app.world_mut();
        w.resource_mut::<SettingsUiState>().select_tab(SettingsTab::Interface);
        let mut preview = w.query_filtered::<&Text, With<SettingsSubPreviewText>>();
        w.run_system_cached(adapt_layout).unwrap();
        assert_eq!(preview.single(w).unwrap().0, "\"chirp-warm\"");

        w.resource_mut::<PlayerSettingsState>().draft.interface.subtitle_speaker_names = true;
        w.run_system_cached(adapt_layout).unwrap();
        assert_eq!(preview.single(w).unwrap().0, "Pip: \"chirp-warm\"");

        w.resource_mut::<PlayerSettingsState>().draft.interface.subtitles_mode = SubtitlesMode::FullWithTranslation;
        w.run_system_cached(adapt_layout).unwrap();
        assert_eq!(preview.single(w).unwrap().0, "Pip: \"chirp-warm\" — \"Looking for berries.\"");
    }

    #[test]
    fn closed_and_stable_layout_avoid_churn_and_track_focus() {
        let dir = TempDir::new("layout");
        let mut app = settings_test_app(&dir.0);
        let w = app.world_mut();
        let panel = w.query::<(Entity, &MenuPanel)>().iter(w).find(|(_, p)| p.0 == Screen::Settings).unwrap().0;
        let mut controls = w.query_filtered::<&AccessibilityNode, With<SettingsAccessNode>>();
        w.run_system_cached(adapt_layout).unwrap();
        let first_focus = w.resource::<InputFocus>().get().unwrap();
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
        assert_ne!(w.resource::<InputFocus>().get().unwrap(), first_focus);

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
    fn scroll_thumb_follows_measured_content_including_wrapped_rows() {
        let (length, start) = scroll_geometry(300., 900., 0.);
        let (_, last) = scroll_geometry(300., 900., 900.);
        assert_eq!(start, 8.);
        assert_eq!(last + length, 292.);
        assert_eq!(scroll_geometry(300., 900., 450.).1, (start + last) * 0.5);
        assert_eq!(scroll_geometry(300., 0., 0.), (284., 8.));
        assert_eq!(scroll_geometry(0., 0., 0.), (0., 8.));
    }

    #[test]
    fn switching_tabs_refreshes_the_pooled_controls_and_only_shows_relevant_previews() {
        let dir = TempDir::new("tab-pool");
        let mut app = settings_test_app(&dir.0);
        for tab in SettingsTab::ALL.into_iter().chain([SettingsTab::Display]) {
            let w = app.world_mut();
            w.resource_mut::<SettingsUiState>().select_tab(tab);
            sync_and_adapt(w, Vec2::new(1280., 720.));
            let rows = rows_for_tab(tab);
            let mut count = 0;
            for (button, access) in w.query::<(&SettingsRowStepBtn, &AccessibilityNode)>().iter(w) {
                let kind = rows.get(button.index).map(|id| meta(*id).kind);
                let visible = kind.is_some_and(|k| show_step_button(k, button.dir));
                assert_eq!(!access.is_hidden(), visible);
                if visible {
                    assert_eq!(access.toggled().is_some(), kind == Some(ControlKind::Toggle));
                    count += 1;
                }
            }
            assert_eq!(
                count,
                rows.iter()
                    .map(|id| match meta(*id).kind {
                        ControlKind::Stepper => 3usize,
                        ControlKind::Toggle | ControlKind::Action => 1,
                        _ => 0,
                    })
                    .sum::<usize>()
            );
            for (scope, node, access) in w.query::<(&InspectorFor, &Node, &AccessibilityNode)>().iter(w) {
                assert_eq!(node.display != Display::None, scope.0 == tab);
                assert_eq!(access.is_hidden(), scope.0 != tab);
            }
        }
    }

    #[test]
    fn applied_setting_values_survive_reopening_each_tab() {
        let dir = TempDir::new("apply-and-reopen");
        for tab in SettingsTab::ALL {
            for &id in rows_for_tab(tab) {
                if matches!(meta(id).kind, ControlKind::Keybind | ControlKind::GamepadBind | ControlKind::Action) {
                    continue;
                }
                let mut state = test_settings_state(&dir.0);
                let mut ui = SettingsUiState::default();
                ui.select_tab(tab);
                adjust_setting(&mut state, &mut ui, id, 1, &mut None);
                if !state.is_dirty() {
                    adjust_setting(&mut state, &mut ui, id, -1, &mut None);
                }
                let changed = value_label(&state, id);
                if state.apply_draft().unwrap() {
                    state.confirm_display_changes().unwrap();
                }
                let (loaded, notice) =
                    PlayerSettings::load_or_recover(&state.path, None, None, None, state.default_profile);
                assert!(notice.is_none(), "{id:?}: {notice:?}");
                state.draft = loaded;
                assert_eq!(value_label(&state, id), changed, "{tab:?} {id:?}");
            }
        }
    }

    #[test]
    fn all_tabs_controls_and_sliders_adjust_cleanly() {
        let dir = TempDir::new("tabs");
        let mut state = test_settings_state(&dir.0);
        let mut ui = SettingsUiState::default();
        let mut audio = Some(AudioEventQueue::default());
        for tab in SettingsTab::ALL {
            ui.select_tab(tab);
            let rows = rows_for_tab(tab);
            assert!(rows.len() <= MAX_ROWS_POOL && !rows.is_empty());
            for &id in rows {
                let m = meta(id);
                assert!(!m.title.is_empty() && !m.description.is_empty());
                let before = value_label(&state, id);
                let mut changed = false;
                for dir in [1, -1] {
                    adjust_setting(&mut state, &mut ui, id, dir, &mut audio);
                    match id {
                        SettingId::TestAudio => {
                            assert!(matches!(audio.as_ref().unwrap().pending.last(), Some(AudioCue::TestTone)))
                        }
                        SettingId::PadTestVibration => assert!(std::mem::take(&mut state.test_rumble_requested)),
                        SettingId::Keybind(action) => assert_eq!(
                            ui.active_modal.take(),
                            Some(SettingsModal::CaptureKey { action, slot: BindingSlotIndex::Primary })
                        ),
                        SettingId::PadBind(action) => {
                            assert_eq!(ui.active_modal.take(), Some(SettingsModal::CaptureGamepad { action }))
                        }
                        _ => {
                            changed |= value_label(&state, id) != before && state.is_dirty();
                            assert_eq!(state.draft.audio.mono_audio, state.draft.accessibility.mono_audio);
                            assert_eq!(state.draft.kbm.drag_sensitivity_x, state.draft.kbm.drag_sensitivity_y);
                        }
                    }
                    audio.as_mut().unwrap().pending.clear();
                    state.discard_draft();
                }
                if !matches!(m.kind, ControlKind::Keybind | ControlKind::GamepadBind | ControlKind::Action) {
                    assert!(changed && !before.is_empty(), "{id:?}");
                }
                if matches!(m.kind, ControlKind::Slider | ControlKind::AudioBus) {
                    for end in [0., 1.] {
                        apply_slider_fraction(&mut state.draft, id, end);
                        assert_eq!(slider_fraction(&state.draft, id), Some(end), "{id:?}");
                    }
                    apply_slider_fraction(&mut state.draft, id, 0.5);
                    apply_slider_numeric_value(&mut state.draft, id, 50.);
                    let value = value_label(&state, id);
                    apply_slider_numeric_value(&mut state.draft, id, f64::NAN);
                    if m.kind == ControlKind::AudioBus {
                        toggle_audio_bus_mute(&mut state.draft, id);
                        assert_eq!(audio_bus_muted(&state.draft, id), Some(true));
                    }
                    assert_eq!(value_label(&state, id), value);
                    state.discard_draft();
                }
                assert!(!state.is_dirty() && value_label(&state, id) == before);
            }
        }

        let hatch = SettingId::IslandHatchLimit;
        apply_slider_numeric_value(&mut state.draft, hatch, 0.);
        assert_eq!(state.draft.gameplay.island_hatch_limit, 0);
        adjust_setting(&mut state, &mut ui, hatch, 1, &mut audio);
        assert_eq!(state.draft.gameplay.island_hatch_limit, 1);

        use FpsLimit::{Fixed, Unlimited};
        for (from, dir, to) in [
            (Fixed(245), 1, Fixed(300)),
            (Fixed(300), 1, Unlimited),
            (Unlimited, -1, Fixed(300)),
            (Fixed(148), -1, Fixed(144)),
        ] {
            state.draft.display.gameplay_fps_limit = from;
            adjust_setting(&mut state, &mut ui, SettingId::GameplayFpsLimit, dir, &mut audio);
            assert_eq!(state.draft.display.gameplay_fps_limit, to);
        }

        // Unsupported exclusive resolution and rate must fall back to a pair on this display.
        let custom = (1600, 900);
        let exclusive = DisplayMode::ExclusiveFullscreen;
        let monitor = state.monitors.first();
        assert_eq!(resolution_choices(monitor, custom, exclusive), [(1280, 720), (1920, 1080)]);
        assert_eq!(refresh_choices(monitor, (1280, 720), Some(144), exclusive), [None, Some(60)]);
        assert!(resolution_choices(monitor, custom, DisplayMode::Windowed).contains(&custom));
        assert!(resolution_choices(None, custom, exclusive).contains(&custom));
        state.draft.display.resolution = custom;
        state.draft.display.refresh_rate_hz = Some(60);
        adjust_setting(&mut state, &mut ui, SettingId::DisplayMode, -1, &mut audio);
        assert_eq!(state.draft.display.display_mode, exclusive);
        assert_eq!(state.draft.display.resolution, (1920, 1080));
        assert_eq!(state.draft.display.refresh_rate_hz, None);
        adjust_setting(&mut state, &mut ui, SettingId::RefreshRate, 1, &mut audio);
        assert_eq!(state.draft.display.refresh_rate_hz, Some(144));
        adjust_setting(&mut state, &mut ui, SettingId::Resolution, 1, &mut audio);
        assert_eq!(state.draft.display.resolution, (1280, 720));
        assert_eq!(state.draft.display.refresh_rate_hz, None);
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

        // A repeat on the primary window and a fresh press elsewhere cannot confirm a row.
        let w = app.world_mut();
        let primary = w.query_filtered::<Entity, With<PrimaryWindow>>().single(w).unwrap();
        let foreign = w.spawn_empty().id();
        for (window, repeat) in [(foreign, false), (primary, true)] {
            w.write_message(KeyboardInput {
                key_code: KeyCode::Space,
                logical_key: bevy::input::keyboard::Key::Space,
                state: ButtonState::Pressed,
                repeat,
                text: None,
                window,
            });
        }
        tap_key(&mut app, KeyCode::Space);
        assert!(!app.world().resource::<PlayerSettingsState>().is_dirty());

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
            target_tree: accesskit::TreeId::ROOT,
            target_node: accesskit::NodeId(audio_tab.to_bits()),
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
            target_tree: accesskit::TreeId::ROOT,
            target_node: accesskit::NodeId(slider.to_bits()),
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
