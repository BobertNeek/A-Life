//! 8-tab PC Settings Menu UI with Mouse, Keyboard, Gamepad, and AccessKit parity,
//! live preview vs staged Apply, 15s display revert confirmation, Reset confirms,
//! scrollable rows, and dynamic Descriptions & Performance Impact inspector.

use accesskit::{Action as AccessibleAction, Role};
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
        ui_kit::{
            self, set_a11y_toggled, set_display_shown, set_text_if_changed, set_width_pct_if_changed,
            wheel_scroll_delta,
        },
    },
    FrontendProfileId,
};

const MAX_ROWS_POOL: usize = 9 + GameAction::ALL.len();
const ROW_STRIDE_PX: f32 = 42.0;
const KEYBOARD_LEGEND: &str = "Q/E  Tabs    Wheel  Scroll    Arrows  Adjust    Enter  Select    Esc  Back";
const FOOTER_ACTIONS: [(FooterAction, &str); 4] = [
    (FooterAction::Apply, "Apply"),
    (FooterAction::ResetTab, "Reset Tab"),
    (FooterAction::ResetAll, "Reset All"),
    (FooterAction::Back, "Back"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SettingApplyMode {
    LivePreview,
    RequiresApply,
    RestartRequired,
}

impl SettingApplyMode {
    const fn label(self) -> &'static str {
        ["Live preview", "Apply to save", "Restart needed"][self as usize]
    }
    const fn color(self) -> Color {
        [ink::MOSS, ink::WALNUT, ink::RUST][self as usize]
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
        ["Low", "Med", "High"][self as usize]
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

macro_rules! tog {
    ($g:ident.$f:ident) => {
        Control::Toggle(Toggle { read: |s| s.$g.$f, flip: |s| s.$g.$f = !s.$g.$f })
    };
}
macro_rules! sld_spec {
    ($g:ident.$f:ident, $min:expr, $max:expr, $drag:expr, $key:expr $(, $sync:ident)?) => {
        Slider {
            read: |s| s.$g.$f.into(),
            write: |s, value| { s.$g.$f = value as _; $($sync(s);)? },
            min: $min, max: $max, drag_step: $drag, key_step: $key,
        }
    };
}
macro_rules! sld { ($($t:tt)*) => { Control::Slider(sld_spec!($($t)*)) }; }
macro_rules! bus {
    ($vol:ident, $muted:ident) => {
        Control::AudioBus(
            sld_spec!(audio.$vol, 0, 100, 1, 5),
            Toggle { read: |s| s.audio.$muted, flip: |s| s.audio.$muted = !s.audio.$muted },
        )
    };
}
macro_rules! opt {
    ($g:ident.$f:ident, $ty:ty) => {
        Control::Choice { label: |s| s.$g.$f.label(), step: |s, dir| s.$g.$f = cycle_slice(&<$ty>::ALL, s.$g.$f, dir) }
    };
}

// One declaration supplies tab order, field behavior, and inspector metadata.
// Rows omit apply/impact when they are the common (LivePreview, [Low, Low, Low]) default.
macro_rules! setting_rows {
    ($( $tab:ident => [
        $($row:ident => $control:expr $(, $apply:ident, [$gpu:ident, $cpu:ident, $vram:ident])?, $title:literal, $desc:literal;)+
    ] $(+ $binding:ident($action:ident, $help:literal))?, )+) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub(crate) enum SettingId { $( $($row,)+ $($binding($action),)? )+ }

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
                $( $(SettingId::$row => setting_rows!(@meta $title, $desc $(, $apply, $gpu, $cpu, $vram)?),)+
                    $(SettingId::$binding(a) => (a.label(), $help, LivePreview, Low, Low, Low),)? )+
            };
            SettingMeta { title, description, kind, apply_mode, gpu, cpu, vram }
        }
    };
    (@meta $t:literal, $d:literal) => { ($t, $d, SettingApplyMode::LivePreview, ImpactLevel::Low, ImpactLevel::Low, ImpactLevel::Low) };
    (@meta $t:literal, $d:literal, $a:ident, $g:ident, $c:ident, $v:ident) => { ($t, $d, $a, $g, $c, $v) };
}

setting_rows! {
    Display => [
        DisplayMode => Control::DisplayMode, RequiresApply, [Low, Low, Low], "Display Mode", "Use a window, fill the desktop, or choose exclusive fullscreen to set the refresh rate.";
        Monitor => Control::Monitor, RequiresApply, [Low, Low, Low], "Display Monitor", "Selects which connected display hosts the Sanctuary window.";
        Resolution => Control::Resolution, RequiresApply, [High, Low, Medium], "Resolution", "Output window dimensions in pixels. Higher resolutions sharpen terrain and creatures at higher GPU fill cost.";
        AspectRatio => opt!(display.aspect_ratio, AspectRatioMode), RequiresApply, [Low, Low, Low], "Aspect Ratio", "Constrains the camera viewport aspect ratio (Auto fills the window; fixed ratios add letterboxing/pillarboxing).";
        RefreshRate => Control::RefreshRate, RequiresApply, [Medium, Low, Low], "Refresh Rate", "Target monitor refresh rate in Exclusive Fullscreen mode.";
        Vsync => opt!(display.vsync, VSyncMode), RequiresApply, [Low, Low, Low], "V-Sync", "Synchronizes presentation with display vblank to prevent tearing. Half-Rate caps to half monitor Hz.";
        GameplayFpsLimit => Control::GameplayFpsLimit, LivePreview, [Medium, Medium, Low], "FPS Limit (Gameplay)", "Caps frame pacing during active habitat play (30-300 FPS or Unlimited) to manage GPU heat.";
        MenuFpsLimit => opt!(display.menu_fps_limit, MenuFpsLimit), "FPS Limit (Menus)", "Caps frame rate while the Sanctuary menu is open to prevent coil whine.";
        BackgroundFpsLimit => opt!(display.background_fps_limit, BackgroundFpsLimit), "Background FPS Limit", "Limits frame rate while unfocused or Alt-Tabbed to save power.";
        Brightness => sld!(display.brightness_percent, 0, 100, 1, 5), "Brightness", "Adjust until you can distinguish all three shades below.";
        SafeArea => sld!(display.safe_area_percent, 85, 100, 1, 1), "Safe area", "Move the controls inward if your screen cuts off the edges.";
    ],
    Graphics => [
        GraphicsPreset => Control::GraphicsPreset, RequiresApply, [High, Medium, Medium], "Graphics Preset", "Sets coordinated visual quality tiers. Automatically switches to Custom if any graphics option is changed.";
        WorldScaleProfile => Control::WorldScaleProfile, RestartRequired, [High, High, High], "World Scale Profile", "Selects next-launch habitat scale, creature capacity budget, and neural heap allocation.";
        AntiAliasing => opt!(graphics.anti_aliasing, AntiAliasingMode), RequiresApply, [Medium, Low, Medium], "Anti-Aliasing", "Smooths jagged polygon edges using FXAA, SMAA (Low/Med/High), or 4x MSAA.";
        Sharpening => sld!(graphics.sharpening_percent, 0, 100, 5, 5), "Contrast Sharpening", "Post-process Contrast Adaptive Sharpening intensity over terrain details and foliage.";
        AnisotropicFiltering => opt!(graphics.anisotropic_filtering, AnisotropicLevel), RequiresApply, [Low, Low, Low], "Texture Filtering", "Improves oblique ground and terrain texture clarity at grazing angles.";
        ShadowQuality => opt!(graphics.shadow_quality, ShadowQuality), RequiresApply, [High, Medium, Medium], "Shadow Quality", "Controls directional sun shadow map resolution, cascade count, and shadow edge filtering.";
        SoftContactShadows => tog!(graphics.soft_contact_shadows), RequiresApply, [Low, Low, Low], "Contact Shadows", "Renders soft penumbra pools directly beneath resting creatures, toys, and food.";
        AmbientOcclusion => opt!(graphics.ambient_occlusion, QualityLevelWithOff), RequiresApply, [Low, Low, Low], "Terrain AO", "Baked horizon-angle crevice darkening across island valleys and ridges.";
        AtmosphericFog => opt!(graphics.atmospheric_fog, QualityLevelWithOff), RequiresApply, [Low, Low, Low], "Atmospheric Fog", "Controls warm aerial distance haze and far-plane softening across the island.";
        ViewDistance => opt!(graphics.view_distance, QualityLevel), RequiresApply, [High, Medium, Low], "View / Draw Distance", "Scales prop culling distance across the island diorama.";
        FoliageDensity => opt!(graphics.foliage_density, ShadowQuality), RequiresApply, [High, Low, Low], "Foliage / Grass Density", "Thins or enriches instanced groundcover tuft clusters across meadows and coasts.";
        EffectsQuality => opt!(graphics.effects_quality, QualityLevelWithOff), RequiresApply, [Medium, Low, Low], "Effects / Particles", "Toggles and scales GPU particle emitters and care feedback sparkles.";
        WaterQuality => opt!(graphics.water_shader_quality, QualityLevel), RequiresApply, [Medium, Low, Low], "Water Shader Quality", "Scales shoreline wave strength, animated hexagonal ripples, and coastal foam density.";
        Tonemapping => opt!(graphics.tonemapping, TonemappingMode), RequiresApply, [Low, Low, Low], "Tonemapping", "Selects HDR-to-display filmic tone curve (TonyMcMapface, ACES Fitted, AgX, Reinhard, None).";
        Vignette => tog!(graphics.vignette), "Edge Vignette", "Darken the edges of the view.";
    ],
    Audio => [
        MasterVolume => bus!(master_volume, master_muted), "Master Volume", "Adjust all game sounds together.";
        MusicVolume => bus!(music_volume, music_muted), "Music Volume", "Set the volume of the island music.";
        SfxVolume => bus!(sfx_volume, sfx_muted), "SFX Volume", "Controls creature care touches, pebbles, shutter clicks, and save chimes.";
        VoiceVolume => bus!(voice_volume, voice_muted), "Creature Voice Volume", "Controls vocalized creature chirps and syllable tones.";
        AmbientVolume => bus!(ambient_volume, ambient_muted), "Ambient Volume", "Controls gentle habitat wind breeze and continuous environmental ambience.";
        UiVolume => bus!(ui_volume, ui_muted), "UI / Menu Sounds", "Controls tactile menu hover, navigation, toggle, and confirm sounds.";
        DynamicRange => opt!(audio.dynamic_range, DynamicRangeMode), "Dynamic Range", "Shapes stereo dynamics between Wide Cinema, Standard, and compressed Night Mode.";
        SpatialAudio => tog!(audio.spatial_audio), "Spatial / 3D Stereo", "Applies gentle stereo left/right panning to creature voices and world cues.";
        MonoAudio => tog!(audio.mono_audio), "Mono Audio", "Mixes left and right stereo channels equally into mono output (mirrored in Accessibility).";
        MuteWhenUnfocused => tog!(audio.mute_when_unfocused), "Mute When Unfocused", "Silences all active audio buses automatically while Alt-Tabbed away.";
        TestAudio => Control::TestAudio, "Test Audio Output", "Plays a brief 3-note chime across stereo channels using current volume and mix settings.";
    ],
    Keyboard => [
        KbmPanSens => sld!(kbm.pan_sensitivity, 20, 300, 5, 10), "Pan Sensitivity", "Scales keyboard and screen-edge camera pan speed (20%-300%).";
        KbmDragSensX => sld!(kbm.drag_sensitivity_x, 20, 300, 5, 10), "Mouse Drag X", "Sets horizontal pan speed for left-drag on ground and middle-drag.";
        KbmDragSensY => sld!(kbm.drag_sensitivity_y, 20, 300, 5, 10, link_drag_y), "Mouse Drag Y", "Sets vertical pan speed for both drag controls. Follows X when linked.";
        KbmLinkDragXy => tog!(kbm.link_drag_xy), "Link Drag X/Y", "Keeps horizontal and vertical drag sensitivity synchronized.";
        KbmZoomSens => sld!(kbm.zoom_sensitivity, 20, 300, 5, 10), "Zoom Sensitivity", "Scales scroll wheel camera zoom step speed.";
        KbmEdgeScrolling => tog!(kbm.edge_scrolling), "Edge Scrolling", "Pans the camera when the cursor rests near the edges of the focused window.";
        KbmInvertDragX => tog!(kbm.invert_drag_x), "Invert Drag X", "Reverses horizontal camera drag direction.";
        KbmInvertDragY => tog!(kbm.invert_drag_y), "Invert Drag Y", "Reverses vertical camera drag direction.";
        KbmInvertZoom => tog!(kbm.invert_zoom), "Invert Zoom Scroll", "Reverses scroll wheel zoom direction.";
    ] + Keybind(GameAction, "Primary & Secondary keyboard bindings. Click a slot or press Enter to rebind (Esc cancels, Del/Backspace clears; conflicts swap cleanly)."),
    Controller => [
        PadButtonPrompts => opt!(controller.button_prompts, ControllerPromptStyle), "Button Prompts", "Overrides on-screen controller glyph style (Auto-Detect uses USB vendor ID).";
        PadScheme => Control::PadScheme, "Control Scheme", "Default (Left Stick pan, Right Stick zoom) or Southpaw (swapped sticks).";
        PadSensX => sld!(controller.stick_sensitivity_x, 10, 200, 5, 10), "Stick Sens X", "Scales horizontal analog stick camera pan rate (10%-200%).";
        PadSensY => sld!(controller.stick_sensitivity_y, 10, 200, 5, 10), "Stick Sens Y", "Scales vertical stick pan & zoom rate (10%-200%).";
        PadInvertX => tog!(controller.invert_stick_x), "Invert Stick X", "Reverses horizontal controller pan axis.";
        PadInvertY => tog!(controller.invert_stick_y), "Invert Stick Y", "Reverses vertical controller pan axis.";
        PadInvertZoom => tog!(controller.invert_zoom), "Invert Stick Zoom", "Reverses controller zoom stick direction.";
        PadResponseCurve => opt!(controller.response_curve, StickResponseCurve), "Response Curve", "Shapes stick ramp across Standard exponential, Linear, or S-Curve Dynamic.";
        PadLeftDeadInner => sld!(controller.left_deadzone_inner, 0, 40, 1, 2), "Left Stick Inner DZ", "Ignores slight left-stick drift near center (0%-40%).";
        PadLeftDeadOuter => sld!(controller.left_deadzone_outer, 70, 100, 1, 2), "Left Stick Outer DZ", "Outer deflection saturation threshold for Left Stick (70%-100%).";
        PadRightDeadInner => sld!(controller.right_deadzone_inner, 0, 40, 1, 2), "Right Stick Inner DZ", "Ignores slight right-stick drift near center (0%-40%).";
        PadRightDeadOuter => sld!(controller.right_deadzone_outer, 70, 100, 1, 2), "Right Stick Outer DZ", "Outer deflection saturation threshold for Right Stick (70%-100%).";
        PadTriggerDeadzone => sld!(controller.trigger_deadzone, 0, 50, 1, 2), "Trigger Deadzone", "Minimum depression before LT/RT triggers register input.";
        PadVibrationEnabled => tog!(controller.vibration_enabled), "Vibration / Haptics", "Enables subtle haptic rumble on tactile actions and confirmation pulses.";
        PadVibrationIntensity => sld!(controller.vibration_intensity, 0, 100, 5, 5), "Vibration Intensity", "Scales motor strength when gamepad vibration triggers (0%-100%).";
        PadTestVibration => Control::PadTestVibration, "Test Vibration", "Pulses connected controllers using the configured haptic strength.";
    ] + PadBind(GamepadAction, "Custom gamepad button assignment. Conflicts automatically swap with the displaced action."),
    Gameplay => [
        PauseOnFocusLoss => tog!(gameplay.pause_on_focus_loss), "Pause on Focus Loss", "Automatically pauses world time when window loses focus.";
        ResumeOnFocusGain => tog!(gameplay.resume_on_focus_gain), "Resume on Return", "Resume when you return to the game if leaving the window paused it. Manual pauses stay paused.";
        DefaultSpeed => opt!(gameplay.default_speed, DefaultPlaybackSpeed), LivePreview, [Low, Medium, Low], "Default Playback Speed", "Initial world tick speed chosen on future launches (1x Normal vs Max Speed).";
        PauseInStudio => tog!(gameplay.pause_in_studio), "Pause in Studio", "Pause the island while shaping a clay ball. When off, only the ball in the Studio waits.";
        IslandHatchLimit => sld!(gameplay.island_hatch_limit, 0, u16::from(MAX_ISLAND_HATCH_LIMIT), 1, 1), RequiresApply, [High, High, High], "Island Awakening Limit", "Clay balls wait when the living population reaches this number. Only living creatures count. Set to 0 to pause awakenings. Larger populations use more memory.";
        AutoSave => opt!(gameplay.auto_save, AutoSaveFrequency), "Auto-Save Frequency", "Periodically commits a durable habitat save while running unpaused outside menus.";
        DefaultCameraMode => opt!(gameplay.default_camera_mode, CameraViewMode), "Default Camera Mode", "Camera view restored when launching or pressing Reset Camera View.";
        DefaultCameraDistance => opt!(gameplay.default_camera_distance, CameraDistancePreset), "Camera Zoom Distance", "Initial and Reset View zoom framing distance (Close, Medium, Far).";
        AutoFollowSelection => tog!(gameplay.auto_follow_selection), "Auto-Follow Selection", "Follow the starting or urgent creature. A click inspects in place. Tab always follows.";
        SmoothPortraitCamera => tog!(gameplay.smooth_portrait_camera), "Smooth Portrait Camera", "Tilts gently into close creature framing and keepsake focus glides.";
        ContextualHints => tog!(gameplay.contextual_hints), "Contextual Hints", "Shows first-visit floating invitation hints beside the Care Dock.";
        Footprints => tog!(gameplay.field_signs_footprints), "Creature Footprints", "Renders tactile soft soil trails behind moving creatures.";
        CareSleepCues => tog!(gameplay.care_and_sleep_cues), "Care & Sleep World Cues", "Renders 3D floating care feedback icons and sleep bubbles above creatures.";
    ],
    Interface => [
        UiScale => sld!(interface.ui_scale_percent, 75, 150, 5, 5), "HUD / UI Scale", "Scales interface layout across high-DPI displays (75%-150%; safely locked on small viewports).";
        HudOpacity => sld!(interface.hud_opacity_percent, 25, 100, 5, 5), "HUD Opacity", "Controls background translucency for Status Bar and Care Dock (25%-100%).";
        HudPreset => Control::HudPreset, "HUD Preset", "Switches between Full, Minimal, Off, and Custom HUD element visibility.";
        ShowStatusBar => tog!(interface.show_status_bar), "Status Bar", "Shows top-left rendered creature counter and playback speed chip.";
        ShowCreaturePanel => tog!(interface.show_creature_panel), "Creature Needs Panel", "Shows top-left selected creature drive bars when a creature is selected.";
        ShowCareDock => tog!(interface.show_care_dock), "Care Dock", "Shows bottom-center food, pet, toy, praise, scold, garden, and fieldglass tools.";
        ShowCornerButtons => tog!(interface.show_corner_buttons), "Menu & Shutter Buttons", "Shows top-right corner Menu and Field Camera shutter buttons.";
        ShowFocusLantern => tog!(interface.show_focus_lantern), "Focus Lantern Marker", "Displays floating 3D marker lantern above hovered/selected creatures.";
        SubtitlesMode => opt!(interface.subtitles_mode, SubtitlesMode), "Dialogue Subtitles", "Displays creature vocalizations and rendered SLM translations at the bottom banner.";
        SpeechFrequency => opt!(interface.speech_frequency, SpeechFrequencySetting), "Speech Frequency", "Controls how frequently nearby creature utterances surface visually.";
        SubtitleSize => opt!(interface.subtitle_text_size, SubtitleSize), "Subtitle Text Size", "Sets Dialogue Subtitle banner typography scale (Small to Extra Large).";
        SubtitleBgOpacity => sld!(interface.subtitle_bg_opacity_percent, 0, 100, 5, 10), "Subtitle Backing Opacity", "Controls contrast plate darkness behind Dialogue Subtitles (0%-100%).";
        SubtitleSpeakerNames => tog!(interface.subtitle_speaker_names), "Subtitle Speaker Names", "Prefixes active subtitles with the speaking creature's name.";
        SubtitleColor => opt!(interface.subtitle_text_color, SubtitleColor), "Subtitle Text Color", "Selects high-legibility ink tint for dialogue subtitles.";
        PerfOverlay => opt!(interface.performance_overlay, PerformanceOverlayMode), "Performance Overlay", "Displays real-time FPS, frame time ms, CPU/RAM usage, adapter, and simulation tick.";
        OverlayPosition => opt!(interface.overlay_position, OverlayCorner), "Overlay Position", "Selects screen corner for the Performance Telemetry overlay.";
    ],
    Accessibility => [
        ColorblindMode => opt!(accessibility.colorblind_mode, ColorblindMode), "Colorblind Mode", "Applies Daltonization shift to warning meters, subtitles, and optional full-world color grading.";
        ColorblindScope => opt!(accessibility.colorblind_scope, ColorblindScope), "Colorblind Scope", "Choose between UI/HUD Only or Full World + UI color adaptation.";
        ColorblindIntensity => sld!(accessibility.colorblind_intensity_percent, 0, 100, 5, 10), "Colorblind Intensity", "Scales blend strength of the active colorblind transformation (0%-100%).";
        HighContrastMode => tog!(accessibility.high_contrast_mode), "High Contrast Mode", "Maximizes borders, text brightness, and subtitle contrast cards for high legibility.";
        UiTextSize => opt!(accessibility.ui_text_size, UiTextSize), "UI Text Size", "Enlarges menu, settings, and subtitle typography (Normal vs Large).";
        ReducedMotion => tog!(accessibility.reduced_motion), "Reduced Motion", "Disables grass wind sway, camera portrait tilt sweeps, and floating cue bobbing.";
        UrgentNeedCaptions => tog!(accessibility.urgent_need_captions), "Off-Screen Urgent Captions", "Shows a clear visual alert pill whenever any creature has an urgent unaddressed need.";
        HoldToGrabTiming => opt!(accessibility.hold_to_grab_timing, HoldTimingMode), "Harvest Hold Time", "How long to hold a ripe plant before picking. Right-click loose items instantly.";
        AccessMonoAudio => tog!(audio.mono_audio), "Mono Audio (Synced)", "Mixes stereo audio down to mono output (mirrored with Audio tab).";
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

fn cue(audio: &mut Option<AudioEventQueue>, sound: AudioCue) {
    if let Some(q) = audio {
        q.push(sound);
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

impl SettingsModal {
    fn select_info(self) -> (usize, usize) {
        match self {
            Self::UnsavedChanges { selected } => (selected, 2),
            Self::DisplayRevertConfirm { selected }
            | Self::ConfirmResetTab { selected }
            | Self::ConfirmResetAll { selected } => (selected, 1),
            Self::CaptureKey { .. } | Self::CaptureGamepad { .. } => (0, 0),
        }
    }
    fn with_selected(self, selected: usize) -> Self {
        match self {
            Self::UnsavedChanges { .. } => Self::UnsavedChanges { selected },
            Self::DisplayRevertConfirm { .. } => Self::DisplayRevertConfirm { selected },
            Self::ConfirmResetTab { .. } => Self::ConfirmResetTab { selected },
            Self::ConfirmResetAll { .. } => Self::ConfirmResetAll { selected },
            other => other,
        }
    }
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
            exit_after_display_confirm: false,
            capture_back_hold_secs: 0.0,
            capture_back_pad: None,
        }
    }
}

impl SettingsUiState {
    pub(crate) fn on_open(&mut self) {
        *self = Self { tab: self.tab, ..Self::default() };
    }
    pub(crate) fn select_tab(&mut self, tab: SettingsTab) {
        if self.tab != tab {
            *self = Self {
                tab,
                release_gate: self.release_gate,
                active_modal: self.active_modal,
                last_cursor: self.last_cursor,
                last_conflict_notice: self.last_conflict_notice.take(),
                ..Self::default()
            };
        }
    }
    fn focus_row(&mut self, idx: usize) {
        (self.selected_row, self.focus_zone) = (idx, FocusZone::Rows);
    }
    fn clear_drags(&mut self) {
        (self.dragging_slider, self.scroll_drag) = (None, None);
    }
    fn reset_transient(&mut self) {
        self.clear_drags();
        (self.capture_back_pad, self.capture_back_hold_secs, self.gp_repeat_timer, self.gp_repeat_direction) =
            (None, 0.0, 0.0, IVec2::ZERO);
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

// ---------- Unified UI Component Tags ----------

#[derive(Clone, Copy, PartialEq, Eq)]
enum FooterAction {
    Apply,
    ResetTab,
    ResetAll,
    Back,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WrapKind {
    Step,
    Slider,
    Bind,
}

#[derive(Component, Clone, Copy, PartialEq, Eq)]
enum UiControl {
    Tab(SettingsTab),
    Footer(FooterAction, usize),
    Modal(usize),
    ScrollThumb,
    Step(usize, i8),
    Slider(usize),
    Mute(usize),
    Bind(usize, usize),
}

#[derive(Component, Clone, Copy, PartialEq, Eq)]
enum LayoutPart {
    BodySplit,
    InspectorPane,
    RowsViewport,
    Legend,
    Heading,
    Impact,
    ModalOverlay,
}

#[derive(Component, Clone, Copy, PartialEq, Eq)]
enum TextSlot {
    TabLabel,
    Banner,
    Legend,
    FooterLabel(FooterAction),
    InspectorTitle,
    InspectorImpact,
    InspectorDesc,
    InspectorHardware,
    SubPreview,
    RowLabel(usize),
    RowBadge(usize),
    RowValue(usize),
    RowMute(usize),
    RowBind(usize, usize),
    ModalTitle,
    ModalBody,
    ModalBtn(usize),
}

#[derive(Component, Clone, Copy, PartialEq, Eq)]
enum InspectorTint {
    Calib(usize),
    Colorblind(usize),
    SubPreviewBox,
}

#[derive(Component)]
pub(crate) struct SettingsRootMarker;
#[derive(Component)]
pub(super) struct SettingsAccessNode;
#[derive(Component)]
struct SettingsRowMember(usize);
#[derive(Component)]
struct SettingsModalNode;
#[derive(Component)]
struct SettingsModalBox;
#[derive(Component)]
struct InspectorFor(SettingsTab);
#[derive(Component)]
struct SettingsRow(usize);
#[derive(Component)]
struct RowWrap(usize, WrapKind);
#[derive(Component)]
struct SettingsSliderFill(usize);

/// The thumb follows the measured content. Wrapped bindings and text scaling can make a row several lines tall.
fn scroll_geometry(height: f32, extent: f32, scroll: f32) -> (f32, f32) {
    let track = (height - 16.).max(0.);
    let thumb = (track * height / (height + extent).max(1.)).max(20.).min(track);
    let travel = (track - thumb).max(0.);
    (thumb, 8. + travel * (scroll / extent.max(1.)).clamp(0., 1.))
}

fn sync_scroll_thumb(world: &mut World) {
    let Some(view) = world
        .query::<(&LayoutPart, &ComputedNode)>()
        .iter(world)
        .find_map(|(p, n)| (*p == LayoutPart::RowsViewport).then_some(*n))
    else {
        return;
    };
    let height = view.size().y * view.inverse_scale_factor();
    let extent = view.content_size().y * view.inverse_scale_factor() - height;
    let (length, top) = scroll_geometry(height, extent, world.resource::<SettingsUiState>().scroll_y);
    for (ctrl, mut n) in world.query::<(&UiControl, &mut Node)>().iter_mut(world) {
        if *ctrl != UiControl::ScrollThumb {
            continue;
        }
        set_display_shown(&mut n, extent > 1. && length > 0.);
        if n.top != px(top) {
            n.top = px(top);
        }
        if n.height != px(length) {
            n.height = px(length);
        }
    }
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

fn row_inline(gap: f32, hidden: bool) -> Node {
    Node {
        display: if hidden { Display::None } else { Display::Flex },
        ..ui_kit::row(gap, AlignItems::Center, JustifyContent::Default)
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
    node: Node,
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
            node,
            BackgroundColor(bg),
            BorderColor::all(ink::STONE),
        ))
        .with_children(|b| {
            b.spawn((lbl_extra, txt_bundle(text, font_px, ink::INK)));
        });
}

fn spawn_swatch_strip(
    parent: &mut ChildSpawner,
    tab: SettingsTab,
    acc_label: &str,
    bg: Color,
    tag: &str,
    (count, height, default_color): (usize, f32, Color),
    tint: impl Fn(usize) -> InspectorTint,
) {
    parent
        .spawn((
            SettingsAccessNode,
            InspectorFor(tab),
            acc_node(Role::GenericContainer, acc_label),
            Node {
                width: percent(100),
                padding: UiRect::all(px(4)),
                ..ui_kit::row(6., AlignItems::Center, JustifyContent::Default)
            },
            BackgroundColor(bg),
            BorderColor::all(Color::srgb(0.22, 0.30, 0.30)),
        ))
        .with_children(|r| {
            r.spawn(txt_bundle(tag, 10.0, Color::srgb(0.70, 0.78, 0.78)));
            for i in 0..count {
                r.spawn((
                    tint(i),
                    SettingsAccessNode,
                    acc_node(Role::GenericContainer, ""),
                    Node { flex_grow: 1.0, height: px(height), ..ink::border(0., 3.) },
                    BackgroundColor(default_color),
                ));
            }
        });
}

fn acc_box(role: Role, label: &str, node: Node) -> (SettingsAccessNode, AccessibilityNode, Node) {
    (SettingsAccessNode, acc_node(role, label), node)
}

fn col_panel(gap: f32, pad: f32, border: f32, radius: f32) -> Node {
    Node {
        padding: UiRect::all(px(pad)),
        border: UiRect::all(px(border)),
        border_radius: BorderRadius::all(px(radius)),
        ..ui_kit::column(gap)
    }
}

fn wrap_row(col_gap: f32, row_gap: f32) -> Node {
    Node {
        flex_wrap: FlexWrap::Wrap,
        row_gap: px(row_gap),
        ..ui_kit::row(col_gap, AlignItems::Default, JustifyContent::Default)
    }
}

pub(super) fn mount(panel: &mut ChildSpawner) {
    panel
        .spawn((
            Name::new("Settings Container"),
            SettingsRootMarker,
            acc_box(
                Role::GenericContainer,
                "Settings Content",
                Node {
                    width: percent(100),
                    height: percent(100),
                    flex_direction: FlexDirection::Column,
                    row_gap: px(6),
                    ..default()
                },
            ),
        ))
        .with_children(|root| {
            ink::heading(root, LayoutPart::Heading, ink::text("Settings", 23.0));
            root.spawn((
                Name::new("Settings Tabs"),
                acc_box(
                    Role::TabList,
                    "Settings Categories",
                    Node {
                        justify_content: JustifyContent::Center,
                        width: percent(100),
                        flex_shrink: 0.0,
                        ..wrap_row(4.0, 4.0)
                    },
                ),
            ))
            .with_children(|tabs| {
                for tab in SettingsTab::ALL {
                    spawn_labeled_btn(
                        tabs,
                        (Name::new(format!("Settings Tab {}", tab.label())), UiControl::Tab(tab)),
                        TextSlot::TabLabel,
                        acc_node(Role::Tab, tab.full_title()),
                        btn_node(28.0),
                        ink::WELL,
                        (tab.label(), 12.0),
                    );
                }
            });

            root.spawn((
                Name::new("Settings Status Banner"),
                TextSlot::Banner,
                acc_box(
                    Role::GenericContainer,
                    "Settings Notice",
                    Node { display: Display::None, flex_shrink: 0.0, ..default() },
                ),
                Text::new(""),
                TextFont::from_font_size(11.5),
                TextColor(ink::WALNUT),
            ));

            root.spawn((
                Name::new("Settings Body Split"),
                LayoutPart::BodySplit,
                acc_box(
                    Role::GenericContainer,
                    "Settings Body",
                    Node {
                        width: percent(100),
                        flex_grow: 1.0,
                        min_height: px(60),
                        flex_direction: FlexDirection::Row,
                        column_gap: px(10),
                        row_gap: px(6),
                        ..default()
                    },
                ),
            ))
            .with_children(|split| {
                let mut scroll_acc = acc_node(Role::GenericContainer, "Settings Controls");
                scroll_acc.add_action(AccessibleAction::ScrollUp);
                scroll_acc.add_action(AccessibleAction::ScrollDown);
                split
                    .spawn((
                        Name::new("Settings Scroll List"),
                        LayoutPart::RowsViewport,
                        SettingsAccessNode,
                        scroll_acc,
                        ScrollPosition(Vec2::ZERO),
                        Node {
                            flex_grow: 1.8,
                            flex_basis: percent(69),
                            height: percent(100),
                            min_height: px(48),
                            padding: UiRect { right: px(15), ..UiRect::all(px(6)) },
                            overflow: Overflow::scroll_y(),
                            ..col_panel(4.0, 6.0, 1.0, 12.0)
                        },
                        BackgroundColor(ink::PAPER),
                        BorderColor::all(ink::STONE),
                    ))
                    .with_children(|list| {
                        list.spawn((
                            Name::new("Settings scrollbar"),
                            UiControl::ScrollThumb,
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

                split
                    .spawn((
                        Name::new("Settings Inspector Panel"),
                        LayoutPart::InspectorPane,
                        acc_box(
                            Role::Region,
                            "Setting Description & Performance Impact",
                            Node {
                                flex_grow: 1.0,
                                flex_basis: percent(31),
                                overflow: Overflow::clip(),
                                ..col_panel(6.0, 10.0, 1.0, 12.0)
                            },
                        ),
                        BackgroundColor(ink::WELL),
                        BorderColor::all(ink::STONE),
                    ))
                    .with_children(|insp| {
                        insp.spawn((TextSlot::InspectorTitle, txt_bundle("Display Mode", 14.0, ink::MOSS)));
                        insp.spawn((
                            LayoutPart::Impact,
                            TextSlot::InspectorImpact,
                            txt_bundle("GPU: Low | CPU: Low | VRAM: Low", 11.5, ink::WALNUT),
                        ));
                        insp.spawn((TextSlot::InspectorDesc, txt_bundle("", 12.0, ink::INK)));
                        spawn_swatch_strip(
                            insp,
                            SettingsTab::Display,
                            "Brightness Reference",
                            Color::srgb(0.03, 0.04, 0.04),
                            "Luma",
                            (3, 16.0, Color::srgb(0.2, 0.2, 0.2)),
                            InspectorTint::Calib,
                        );
                        spawn_swatch_strip(
                            insp,
                            SettingsTab::Accessibility,
                            "Palette Preview",
                            Color::srgb(0.05, 0.08, 0.09),
                            "Tint",
                            (4, 14.0, ink::MOSS),
                            InspectorTint::Colorblind,
                        );
                        insp.spawn((
                            InspectorFor(SettingsTab::Interface),
                            InspectorTint::SubPreviewBox,
                            acc_box(
                                Role::GenericContainer,
                                "Subtitle Preview",
                                Node {
                                    width: percent(100),
                                    padding: UiRect::axes(px(8), px(4)),
                                    ..ink::border(1., 6.)
                                },
                            ),
                            BackgroundColor(Color::srgba(0.05, 0.08, 0.07, 0.60)),
                            BorderColor::all(Color::srgb(0.22, 0.30, 0.30)),
                        ))
                        .with_children(|p| {
                            p.spawn((TextSlot::SubPreview, txt_bundle("", 11.5, ink::INK)));
                        });
                        insp.spawn((
                            InspectorFor(SettingsTab::Graphics),
                            TextSlot::InspectorHardware,
                            SettingsAccessNode,
                            acc_node(Role::GenericContainer, "Hardware Info"),
                            Text::new(""),
                            TextFont::from_font_size(10.5),
                            TextColor(ink::WALNUT),
                        ));
                    });
            });

            root.spawn((
                Name::new("Settings Footer"),
                acc_box(
                    Role::GenericContainer,
                    "Settings Actions",
                    Node {
                        width: percent(100),
                        justify_content: JustifyContent::SpaceBetween,
                        align_items: AlignItems::Center,
                        flex_shrink: 0.0,
                        ..wrap_row(6.0, 4.0)
                    },
                ),
            ))
            .with_children(|footer| {
                footer.spawn((LayoutPart::Legend, TextSlot::Legend, txt_bundle(KEYBOARD_LEGEND, 12.0, ink::WALNUT)));
                footer.spawn(acc_box(Role::GenericContainer, "Footer Buttons", wrap_row(6.0, 4.0))).with_children(
                    |btns| {
                        for (idx, (act, label)) in FOOTER_ACTIONS.into_iter().enumerate() {
                            spawn_labeled_btn(
                                btns,
                                UiControl::Footer(act, idx),
                                TextSlot::FooterLabel(act),
                                acc_node(Role::Button, label),
                                btn_node(32.0),
                                ink::WELL,
                                (label, 12.5),
                            );
                        }
                    },
                );
            });

            let (ov_node, ov_bg, ov_z) = ui_kit::overlay(Color::srgba_u8(46, 35, 26, 128), 125);
            root.spawn((
                Name::new("Settings Modal Overlay"),
                LayoutPart::ModalOverlay,
                SettingsModalNode,
                UiPointer::None,
                FocusPolicy::Block,
                acc_box(
                    Role::GenericContainer,
                    "Confirmation Dialog Overlay",
                    Node { display: Display::None, ..ov_node },
                ),
                ov_bg,
                ov_z,
            ))
            .with_children(|overlay| {
                overlay
                    .spawn((
                        Name::new("Settings Modal Dialog"),
                        SettingsModalBox,
                        SettingsModalNode,
                        acc_box(
                            Role::Dialog,
                            "Confirm",
                            Node { width: px(340), max_width: percent(92), ..col_panel(10.0, 14.0, 3.0, 14.0) },
                        ),
                        BackgroundColor(ink::PAPER),
                        BorderColor::all(ink::STONE),
                    ))
                    .with_children(|dialog| {
                        dialog.spawn((TextSlot::ModalTitle, SettingsModalNode, txt_bundle("Confirm", 15.0, ink::MOSS)));
                        dialog.spawn((TextSlot::ModalBody, SettingsModalNode, txt_bundle("", 12.5, ink::INK)));
                        dialog
                            .spawn((
                                SettingsModalNode,
                                acc_box(
                                    Role::GenericContainer,
                                    "Modal Actions",
                                    Node {
                                        width: percent(100),
                                        justify_content: JustifyContent::FlexEnd,
                                        ..wrap_row(8.0, 6.0)
                                    },
                                ),
                            ))
                            .with_children(|r| {
                                for i in 0..3 {
                                    spawn_labeled_btn(
                                        r,
                                        (UiControl::Modal(i), SettingsModalNode),
                                        (TextSlot::ModalBtn(i), SettingsModalNode),
                                        acc_node(Role::Button, "Action"),
                                        btn_node(32.0),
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
    let rm = || SettingsRowMember(idx);
    let inline = |gap, hidden| (rm(), acc_box(Role::GenericContainer, "", row_inline(gap, hidden)));
    list.spawn((
        Name::new(format!("Settings Row {idx}")),
        SettingsRow(idx),
        rm(),
        UiPointer::None,
        bevy::picking::Pickable { should_block_lower: false, ..default() },
        acc_box(
            Role::GenericContainer,
            "",
            Node {
                width: percent(100),
                min_height: px(36),
                padding: UiRect::axes(px(8), px(4)),
                border: UiRect::bottom(px(1)),
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::Center,
                flex_shrink: 0.0,
                ..wrap_row(6.0, 4.0)
            },
        ),
        BackgroundColor(ink::WELL),
        BorderColor::all(ink::STONE),
    ))
    .with_children(|row| {
        row.spawn((rm(), acc_box(Role::GenericContainer, "", Node { flex_shrink: 1.0, ..row_inline(6.0, false) })))
            .with_children(|left| {
                left.spawn((TextSlot::RowLabel(idx), rm(), txt_bundle("", 14.0, ink::INK)));
                left.spawn((TextSlot::RowBadge(idx), rm(), txt_bundle("", 10.0, ink::WALNUT)));
            });

        row.spawn((rm(), acc_box(Role::GenericContainer, "", Node { flex_shrink: 0.0, ..row_inline(4.0, false) })))
            .with_children(|right| {
                right.spawn((RowWrap(idx, WrapKind::Step), inline(4.0, false))).with_children(|wrap| {
                    spawn_labeled_btn(
                        wrap,
                        (UiControl::Step(idx, -1), rm()),
                        rm(),
                        acc_node(Role::Button, "Previous option"),
                        btn_node(26.0),
                        ink::PAPER,
                        ("<", 12.0),
                    );
                    spawn_labeled_btn(
                        wrap,
                        (UiControl::Step(idx, 0), rm()),
                        (TextSlot::RowValue(idx), rm()),
                        acc_node(Role::Button, "Value"),
                        btn_node(26.0),
                        ink::PAPER,
                        ("", 12.0),
                    );
                    spawn_labeled_btn(
                        wrap,
                        (UiControl::Step(idx, 1), rm()),
                        rm(),
                        acc_node(Role::Button, "Next option"),
                        btn_node(26.0),
                        ink::PAPER,
                        (">", 12.0),
                    );
                });

                right.spawn((RowWrap(idx, WrapKind::Slider), inline(12.0, true))).with_children(|wrap| {
                    wrap.spawn((
                        TextSlot::RowValue(idx),
                        rm(),
                        Node { width: px(64), flex_shrink: 0.0, ..default() },
                        TextLayout::no_wrap().with_justify(Justify::Right),
                        Text::new(""),
                        TextFont::from_font_size(12.0),
                        TextColor(ink::INK),
                        Pickable::IGNORE,
                    ));
                    wrap.spawn((
                        UiControl::Slider(idx),
                        rm(),
                        UiPointer::None,
                        FocusPolicy::Block,
                        acc_box(
                            Role::Slider,
                            "Slider",
                            Node {
                                width: px(126),
                                height: px(26),
                                margin: UiRect::right(px(4)),
                                align_items: AlignItems::Center,
                                ..default()
                            },
                        ),
                    ))
                    .with_children(|track| {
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
                    spawn_labeled_btn(
                        wrap,
                        (UiControl::Mute(idx), rm()),
                        (TextSlot::RowMute(idx), rm()),
                        acc_node(Role::Switch, "Mute Bus"),
                        Node { width: px(66), ..btn_node(24.0) },
                        ink::PAPER,
                        ("Mute", 12.0),
                    );
                });

                right.spawn((RowWrap(idx, WrapKind::Bind), inline(4.0, true))).with_children(|wrap| {
                    for (slot, a11y_lbl, txt) in
                        [(0, "Primary Binding", "-"), (1, "Secondary Binding", "-"), (2, "Clear Binding", "Clr")]
                    {
                        spawn_labeled_btn(
                            wrap,
                            (UiControl::Bind(idx, slot), rm()),
                            (TextSlot::RowBind(idx, slot), rm()),
                            acc_node(Role::Button, a11y_lbl),
                            btn_node(24.0),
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
        if !list.contains(&Some(mon.name.as_str())) {
            list.push(Some(mon.name.as_str()));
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
    if current.is_some_and(|cur| !rates.contains(&Some(cur))) {
        rates.push(current);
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
        Control::Slider(spec) | Control::AudioBus(spec, _) => Some((
            (spec.read)(settings).clamp(spec.min, spec.max).into(),
            spec.min.into(),
            spec.max.into(),
            spec.drag_step.into(),
        )),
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
        Control::DisplayMode => s.display.display_mode.label().into(),
        Control::Monitor => s.display.monitor_name.clone().unwrap_or_else(|| "Primary Display".into()),
        Control::Resolution if s.display.display_mode == DisplayMode::BorderlessWindowed => {
            format!("{}x{} (Desktop in Borderless)", s.display.resolution.0, s.display.resolution.1)
        }
        Control::Resolution => format!("{}x{}", s.display.resolution.0, s.display.resolution.1),
        Control::RefreshRate => s.display.refresh_rate_hz.map_or_else(|| "Native".into(), |hz| format!("{hz} Hz")),
        Control::GraphicsPreset => s.graphics.preset.label().into(),
        Control::WorldScaleProfile => s.graphics.world_scale_profile.label().into(),
        Control::TestAudio => "Play Chime".into(),
        Control::PadScheme => s.controller.control_scheme.label().into(),
        Control::PadTestVibration => "Pulse".into(),
        Control::HudPreset => s.interface.hud_preset.label().into(),
    }
}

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
            let cur = (spec.read)(d);
            (spec.write)(
                d,
                if dir >= 0 {
                    cur.saturating_add(spec.key_step).min(spec.max)
                } else {
                    cur.saturating_sub(spec.key_step).max(spec.min)
                },
            );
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
            if monitor.is_some()
                && display.refresh_rate_hz.is_some()
                && !refresh_choices(monitor, display.resolution, None, display.display_mode)
                    .contains(&display.refresh_rate_hz)
            {
                display.refresh_rate_hz = None;
            }
        }
        Control::RefreshRate => {
            let choices = refresh_choices(
                selected(display.monitor_name.as_deref()),
                display.resolution,
                display.refresh_rate_hz,
                display.display_mode,
            );
            display.refresh_rate_hz = cycle_slice(&choices, display.refresh_rate_hz, dir);
        }
        Control::GraphicsPreset => {
            let base =
                if d.graphics.preset == GraphicsPreset::Custom { GraphicsPreset::High } else { d.graphics.preset };
            d.graphics.apply_preset(cycle_slice(&GraphicsPreset::SELECTABLE, base, dir));
        }
        Control::WorldScaleProfile => {
            d.graphics.world_scale_profile = cycle_slice(FrontendProfileId::all(), d.graphics.world_scale_profile, dir)
        }
        Control::TestAudio => {
            cue(audio, AudioCue::TestTone);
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
    cue(audio, AudioCue::UiToggle);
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

#[derive(Default)]
struct PadSnap {
    confirm: bool,
    back_by: Option<Entity>,
    tab_next: bool,
    tab_prev: bool,
    apply: bool,
    reset_tab: bool,
    dpad_x: i8,
    dpad_y: i8,
    any_bind: Option<BindableGamepadButton>,
}

impl PadSnap {
    fn back(&self) -> bool {
        self.back_by.is_some()
    }

    fn read(world: &mut World, ctrl: Option<&ControllerSettings>, ui: &mut SettingsUiState, dt: f32) -> Self {
        let shortcuts = PadShortcuts::new(ctrl);
        let (confirm_btn, back_btn) =
            (shortcuts.confirm.map(bindable_to_gamepad_button), shortcuts.back.map(bindable_to_gamepad_button));
        let mut s = Self::default();
        let mut nav_stick = Vec2::ZERO;
        for (entity, pad) in world.query::<(Entity, &Gamepad)>().iter(world) {
            s.confirm |= confirm_btn.is_some_and(|b| pad.just_pressed(b));
            if back_btn.is_some_and(|b| pad.just_pressed(b)) {
                s.back_by = Some(entity);
            }
            let is_cb = |b| Some(b) == confirm_btn || Some(b) == back_btn;
            s.tab_prev |= pad.just_pressed(bindable_to_gamepad_button(shortcuts.prev));
            s.tab_next |= pad.just_pressed(bindable_to_gamepad_button(shortcuts.next));
            s.apply |= shortcuts.apply.is_some_and(|b| pad.just_pressed(bindable_to_gamepad_button(b)));
            s.reset_tab |= shortcuts.reset.is_some_and(|b| pad.just_pressed(bindable_to_gamepad_button(b)));
            let nav = |b| !is_cb(b) && pad.just_pressed(b);
            if nav(GamepadButton::DPadUp) {
                s.dpad_y = -1;
            } else if nav(GamepadButton::DPadDown) {
                s.dpad_y = 1;
            }
            if nav(GamepadButton::DPadLeft) {
                s.dpad_x = -1;
            } else if nav(GamepadButton::DPadRight) {
                s.dpad_x = 1;
            }
            let stick = pad.left_stick();
            if stick.is_finite() && stick.abs().max_element() > nav_stick.abs().max_element() {
                nav_stick = stick;
            }
            if s.any_bind.is_none() {
                s.any_bind =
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
                if s.dpad_x == 0 && s.dpad_y == 0 {
                    s.dpad_x = dir.x as i8;
                    s.dpad_y = dir.y as i8;
                }
            }
        }
        s
    }
}

fn requested_ctrl(world: &World, target: u64) -> Option<UiControl> {
    world.get::<UiControl>(Entity::try_from_bits(target)?).copied()
}

fn find_acc_ctrl<T>(
    world: &World,
    reqs: &[(u64, AccessibleAction, Option<accesskit::ActionData>)],
    mut f: impl FnMut(AccessibleAction, UiControl) -> Option<T>,
) -> Option<T> {
    reqs.iter().find_map(|&(t, a, _)| f(a, requested_ctrl(world, t)?))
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
        world.resource_mut::<SettingsUiState>().reset_transient();
        return;
    }
    let window_id = primary.map(|(e, _)| e);
    let cursor = primary.and_then(|(_, w)| w.physical_cursor_position());
    let (left_down, left_pressed, left_released) = {
        let m = world.resource::<ButtonInput<MouseButton>>();
        (m.pressed(MouseButton::Left), m.just_pressed(MouseButton::Left), m.just_released(MouseButton::Left))
    };
    let dt = world.get_resource::<Time>().map_or(0.016, Time::delta_secs);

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
    let viewport = world
        .query::<(Entity, &LayoutPart, &ComputedNode, &UiGlobalTransform)>()
        .iter(world)
        .find_map(|(e, p, n, tf)| (*p == LayoutPart::RowsViewport).then_some((e.to_bits(), *n, *tf)));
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
    let (keys, acc_reqs, wheel_lines) = world.resource_scope(|world, mut cursors: Mut<SettingsInputCursors>| {
        let events = world.get_resource::<Messages<KeyboardInput>>().map(|m| cursors.nav_key_reader.read(m));
        let keys = KeySnap::read(
            world.resource::<ButtonInput<KeyCode>>(),
            events.into_iter().flatten(),
            window_id,
            need_capture,
        );
        let acc_reqs: Vec<_> = world
            .get_resource::<Messages<ActionRequest>>()
            .map(|m| {
                cursors.accessible_reader.read(m).map(|r| (r.0.target_node.0, r.0.action, r.0.data.clone())).collect()
            })
            .unwrap_or_default();
        let wheel = wheel_scroll_delta(world, &mut cursors.wheel_reader, window_id, 36.0, units);
        (keys, acc_reqs, wheel)
    });

    let clicked_ctrl = left_pressed
        .then(|| {
            world
                .query::<(&UiControl, Ref<UiPointer>)>()
                .iter(world)
                .find_map(|(&c, i)| (i.is_changed() && *i == UiPointer::Pressed).then_some(c))
        })
        .flatten();
    let row_hovered = world
        .query::<(&SettingsRow, &UiPointer)>()
        .iter(world)
        .find_map(|(r, i)| (*i != UiPointer::None).then_some(r.0));

    let mut ui = world.remove_resource::<SettingsUiState>().unwrap_or_default();
    let mut audio = world.remove_resource::<AudioEventQueue>();
    let mut settings_opt = world.remove_resource::<PlayerSettingsState>();
    let pad = PadSnap::read(world, settings_opt.as_ref().map(|s| &s.draft.controller), &mut ui, dt);
    let mut exit_to_main = false;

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
            || pad.dpad_x != 0
            || pad.dpad_y != 0
            || pad.confirm;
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

        let footer_request = match clicked_ctrl {
            Some(UiControl::Footer(a, i)) => Some((a, i)),
            _ => find_acc_ctrl(world, &acc_reqs, |a, c| match (a, c) {
                (AccessibleAction::Click, UiControl::Footer(act, idx)) => Some((act, idx)),
                _ => None,
            }),
        };
        let tab_request = match clicked_ctrl {
            Some(UiControl::Tab(t)) => Some((t, true)),
            _ => find_acc_ctrl(world, &acc_reqs, |a, c| match (a, c) {
                (AccessibleAction::Focus, UiControl::Tab(tab)) if tab != ui.tab => Some((tab, false)),
                (AccessibleAction::Click, UiControl::Tab(tab)) => Some((tab, true)),
                _ => None,
            }),
        };
        let modal_click = match clicked_ctrl {
            Some(UiControl::Modal(i)) => Some(i),
            _ => None,
        };

        if let Some(modal) = ui.active_modal {
            handle_modal_input(
                world,
                modal,
                &mut settings,
                &mut ui,
                &mut audio,
                &mut exit_to_main,
                &keys,
                &pad,
                &acc_reqs,
                modal_click,
                dt,
            );
        } else if keys.esc || pad.back() {
            trigger_footer(FooterAction::Back, &mut settings, &mut ui, &mut audio, &mut exit_to_main);
        } else if let Some((action, index)) = footer_request {
            ui.selected_footer = index;
            ui.focus_zone = FocusZone::Footer;
            ui.clear_drags();
            trigger_footer(action, &mut settings, &mut ui, &mut audio, &mut exit_to_main);
        } else if let Some((tab, click)) = tab_request {
            ui.select_tab(tab);
            if click {
                cue(&mut audio, AudioCue::UiClick);
            }
        } else {
            if let Some((_, view, _)) = measured {
                let height = view.size().y * units;
                let (length, _) = scroll_geometry(height, max_scroll, original_scroll);
                let travel = height - 16. - length;
                if clicked_ctrl == Some(UiControl::ScrollThumb) {
                    ui.scroll_drag = cursor.map(|p| (p.y, original_scroll));
                }
                if let (Some((start, scroll)), Some(p)) = (ui.scroll_drag, cursor) {
                    if travel > 0. && (left_down || left_released) {
                        ui.scroll_y = (scroll + (p.y - start) * units * max_scroll / travel).clamp(0., max_scroll);
                    }
                }
            }
            if let Some(UiControl::Slider(idx)) = clicked_ctrl {
                if let Some(&id) = current_rows.get(idx) {
                    ui.dragging_slider = Some(id);
                    ui.focus_row(idx);
                }
            }
            if let (Some(drag_id), Some(cur)) = (ui.dragging_slider, cursor.filter(|_| left_down || left_released)) {
                if let Some(pos) = current_rows.iter().position(|&r| r == drag_id) {
                    if let Some((_, cnode, ctf)) = world
                        .query::<(&UiControl, &ComputedNode, &UiGlobalTransform)>()
                        .iter(world)
                        .find(|(c, _, _)| **c == UiControl::Slider(pos))
                    {
                        let size_x = cnode.size().x.max(1.0);
                        let t = (((cur.x - viewport_origin_x) - (ctf.translation.x - size_x * 0.5)) / size_x)
                            .clamp(0.0, 1.0);
                        apply_slider_fraction(&mut settings.draft, drag_id, t);
                        if left_pressed {
                            cue(&mut audio, AudioCue::UiClick);
                        }
                    }
                }
            }
            if !left_down {
                ui.clear_drags();
            }
            if wheel_lines.abs() > 0.1 && ui.dragging_slider.is_none() {
                ui.scroll_y = (ui.scroll_y - wheel_lines).clamp(0.0, max_scroll);
            }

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

            if let Some(ctrl) = clicked_ctrl {
                activate_row_control(ctrl, 1, current_rows, &mut settings, &mut ui, &mut audio);
            }

            handle_nav_input(current_rows, &keys, &pad, &mut settings, &mut ui, &mut audio, &mut exit_to_main);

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
                && matches!(requested_ctrl(world, t), Some(UiControl::Footer(FooterAction::Back, _)))
        });
        if back_acc
            || matches!(clicked_ctrl, Some(UiControl::Footer(FooterAction::Back, _)))
            || (!ui.release_gate && (keys.esc || pad.back()))
        {
            exit_to_main = true;
            cue(&mut audio, AudioCue::UiBack);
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
    pad: &PadSnap,
    acc_reqs: &[(u64, AccessibleAction, Option<accesskit::ActionData>)],
    modal_click: Option<usize>,
    dt: f32,
) {
    ui.clear_drags();
    let mut close_modal = false;
    let (prev_sel, cancel_idx) = modal.select_info();
    let modal_acc_focus = find_acc_ctrl(world, acc_reqs, |a, c| match (a, c) {
        (AccessibleAction::Focus, UiControl::Modal(i)) => Some(i),
        _ => None,
    });
    let modal_acc_hit = acc_reqs
        .iter()
        .filter_map(|&(t, a, _)| match (a, requested_ctrl(world, t)) {
            (AccessibleAction::Click, Some(UiControl::Modal(i))) if i <= cancel_idx => Some(i),
            _ => None,
        })
        .min_by_key(|&i| i != cancel_idx);
    let choice = |sel: usize| -> Option<usize> {
        if keys.esc || pad.back() || modal_click == Some(cancel_idx) || modal_acc_hit == Some(cancel_idx) {
            return Some(cancel_idx);
        }
        modal_click.or(modal_acc_hit).or(((keys.enter_fresh || pad.confirm) && sel == prev_sel).then_some(sel))
    };

    match modal {
        SettingsModal::CaptureKey { action, slot } => {
            if keys.esc || pad.back() || modal_click.is_some() || modal_acc_hit.is_some() {
                close_modal = true;
                cue(audio, AudioCue::UiBack);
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
                    cue(audio, AudioCue::UiConfirm);
                }
                close_modal = true;
            }
        }
        SettingsModal::CaptureGamepad { action } => {
            let back_bind = settings.draft.controller.button_for(GamepadAction::Back);
            if keys.esc || modal_click.is_some() || modal_acc_hit.is_some() {
                close_modal = true;
                cue(audio, AudioCue::UiBack);
            } else if keys.del_or_bs {
                settings.draft.controller.clear_button(action);
                ui.last_conflict_notice = Some(format!("Cleared {}", action.label()));
                close_modal = true;
            } else if let Some(btn) = pad.any_bind.filter(|&b| Some(b) != back_bind) {
                ui.last_conflict_notice = settings.draft.controller.rebind_button(action, btn);
                close_modal = true;
                cue(audio, AudioCue::UiConfirm);
            } else if let (Some(id), Some(btn)) = (ui.capture_back_pad.or(pad.back_by), back_bind) {
                if ui.capture_back_pad.is_some() {
                    ui.capture_back_hold_secs += dt;
                }
                let button = bindable_to_gamepad_button(btn);
                let gp = world.get::<Gamepad>(id);
                if ui.capture_back_hold_secs >= 0.45 || gp.is_none() {
                    close_modal = true;
                    cue(audio, AudioCue::UiBack);
                } else if gp.is_some_and(|p| p.just_released(button)) {
                    ui.last_conflict_notice = settings.draft.controller.rebind_button(action, btn);
                    cue(audio, AudioCue::UiConfirm);
                    close_modal = true;
                } else if gp.is_some_and(|p| p.pressed(button)) {
                    ui.capture_back_pad = Some(id);
                } else {
                    close_modal = true;
                }
            }
        }
        _ => {
            let count = cancel_idx + 1;
            let sel = if let Some(f) = modal_acc_focus.filter(|&i| i < count) {
                f
            } else if keys.left || pad.dpad_x < 0 {
                (prev_sel + count - 1) % count
            } else if keys.right || pad.dpad_x > 0 {
                (prev_sel + 1) % count
            } else {
                prev_sel
            };
            ui.active_modal = Some(modal.with_selected(sel));
            match (modal, choice(sel)) {
                (SettingsModal::UnsavedChanges { .. }, Some(0)) => match settings.apply_draft() {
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
                (SettingsModal::UnsavedChanges { .. }, Some(1)) => {
                    ui.exit_after_display_confirm = false;
                    settings.discard_draft();
                    close_modal = true;
                    *exit_to_main = true;
                }
                (SettingsModal::UnsavedChanges { .. }, Some(2)) => {
                    ui.exit_after_display_confirm = false;
                    close_modal = true;
                }
                (SettingsModal::DisplayRevertConfirm { .. }, Some(0)) if settings.confirm_display_changes().is_ok() => {
                    close_modal = true;
                    if std::mem::take(&mut ui.exit_after_display_confirm) {
                        *exit_to_main = true;
                    }
                    cue(audio, AudioCue::UiConfirm);
                }
                (SettingsModal::DisplayRevertConfirm { .. }, Some(1)) => {
                    ui.exit_after_display_confirm = false;
                    settings.revert_display_changes();
                    close_modal = true;
                    cue(audio, AudioCue::UiBack);
                }
                (SettingsModal::ConfirmResetTab { .. }, Some(0)) => {
                    let (preset, prof) = (settings.hardware_preset, settings.default_profile);
                    settings.draft.reset_tab(ui.tab, preset, prof);
                    ui.last_conflict_notice = Some(format!("Reset {} tab to defaults", ui.tab.label()));
                    close_modal = true;
                    cue(audio, AudioCue::UiToggle);
                }
                (SettingsModal::ConfirmResetAll { .. }, Some(0)) => {
                    let mut fresh = PlayerSettings {
                        graphics: GraphicsSettings::for_preset(settings.hardware_preset, settings.default_profile),
                        ..PlayerSettings::default()
                    };
                    fresh.sanitize();
                    settings.draft = fresh;
                    ui.last_conflict_notice = Some("Reset all settings to defaults".into());
                    close_modal = true;
                    cue(audio, AudioCue::UiToggle);
                }
                (SettingsModal::ConfirmResetTab { .. } | SettingsModal::ConfirmResetAll { .. }, Some(1)) => {
                    close_modal = true
                }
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

fn activate_row_control(
    ctrl: UiControl,
    default_dir: i8,
    rows: &[SettingId],
    settings: &mut PlayerSettingsState,
    ui: &mut SettingsUiState,
    audio: &mut Option<AudioEventQueue>,
) {
    match ctrl {
        UiControl::Step(idx, dir) => {
            if let Some(&id) = rows.get(idx) {
                ui.focus_row(idx);
                let step = if default_dir < 0 {
                    -1
                } else if dir == 0 {
                    1
                } else {
                    dir
                };
                adjust_setting(settings, ui, id, step, audio);
            }
        }
        UiControl::Mute(idx) => {
            if let Some(&id) = rows.get(idx) {
                ui.focus_row(idx);
                toggle_audio_bus_mute(&mut settings.draft, id);
                cue(audio, AudioCue::UiToggle);
            }
        }
        UiControl::Bind(idx, slot) => {
            if let Some(&id) = rows.get(idx) {
                ui.focus_row(idx);
                ui.sub_slot = slot;
                adjust_setting(settings, ui, id, 1, audio);
            }
        }
        _ => {}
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
            ui.scroll_y = (ui.scroll_y
                + if act == AccessibleAction::ScrollUp { -ROW_STRIDE_PX * 3.0 } else { ROW_STRIDE_PX * 3.0 })
            .clamp(0.0, max_scroll);
            continue;
        }
        let Some(ctrl) = requested_ctrl(world, target) else { continue };
        match act {
            AccessibleAction::Focus => match ctrl {
                UiControl::Step(idx, _) | UiControl::Slider(idx) | UiControl::Mute(idx) if idx < rows.len() => {
                    ui.focus_row(idx)
                }
                UiControl::Bind(idx, slot) if idx < rows.len() => {
                    ui.focus_row(idx);
                    ui.sub_slot = slot;
                }
                UiControl::Footer(_, fidx) => {
                    ui.selected_footer = fidx;
                    ui.focus_zone = FocusZone::Footer;
                }
                _ => {}
            },
            AccessibleAction::SetValue => {
                if let (UiControl::Slider(idx), Some(accesskit::ActionData::NumericValue(v))) = (ctrl, data) {
                    if let Some(&id) = rows.get(idx) {
                        apply_slider_numeric_value(&mut settings.draft, id, *v);
                        ui.focus_row(idx);
                        cue(audio, AudioCue::UiClick);
                    }
                }
            }
            AccessibleAction::Click | AccessibleAction::Increment | AccessibleAction::Decrement => {
                let dir = if act == AccessibleAction::Decrement { -1 } else { 1 };
                if let UiControl::Slider(idx) = ctrl {
                    if let Some(&id) = rows.get(idx) {
                        adjust_setting(settings, ui, id, dir, audio);
                        ui.focus_row(idx);
                    }
                } else {
                    activate_row_control(ctrl, dir, rows, settings, ui, audio);
                }
            }
            _ => {}
        }
    }
}

fn handle_nav_input(
    rows: &[SettingId],
    keys: &KeySnap,
    pad: &PadSnap,
    settings: &mut PlayerSettingsState,
    ui: &mut SettingsUiState,
    audio: &mut Option<AudioEventQueue>,
    exit_to_main: &mut bool,
) {
    if pad.tab_next || keys.key_e {
        ui.select_tab(ui.tab.next());
        cue(audio, AudioCue::UiNavigate);
        return;
    }
    if pad.tab_prev || keys.key_q {
        ui.select_tab(ui.tab.prev());
        cue(audio, AudioCue::UiNavigate);
        return;
    }
    if keys.tab {
        ui.focus_zone = if ui.focus_zone == FocusZone::Rows { FocusZone::Footer } else { FocusZone::Rows };
        cue(audio, AudioCue::UiNavigate);
        return;
    }
    if pad.apply {
        trigger_footer(FooterAction::Apply, settings, ui, audio, exit_to_main);
        return;
    }
    if pad.reset_tab {
        trigger_footer(FooterAction::ResetTab, settings, ui, audio, exit_to_main);
        return;
    }
    let row_count = rows.len().max(1);
    let (up, down, left, right) = (
        keys.up || pad.dpad_y < 0,
        keys.down || pad.dpad_y > 0,
        keys.left || pad.dpad_x < 0,
        keys.right || pad.dpad_x > 0,
    );
    match ui.focus_zone {
        FocusZone::Rows => {
            if down {
                if ui.selected_row + 1 >= row_count {
                    ui.focus_zone = FocusZone::Footer;
                } else {
                    ui.selected_row += 1;
                    ui.sub_slot = 0;
                }
                cue(audio, AudioCue::UiNavigate);
            } else if up {
                ui.selected_row = if ui.selected_row == 0 { row_count - 1 } else { ui.selected_row - 1 };
                ui.sub_slot = 0;
                cue(audio, AudioCue::UiNavigate);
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
                } else if m.kind == ControlKind::AudioBus && (keys.enter_fresh || pad.confirm || keys.key_m) {
                    toggle_audio_bus_mute(&mut settings.draft, id);
                    cue(audio, AudioCue::UiToggle);
                } else if keys.enter_fresh || pad.confirm {
                    adjust_setting(settings, ui, id, 1, audio);
                } else if matches!(m.kind, ControlKind::Keybind | ControlKind::GamepadBind) && keys.del_or_bs {
                    match id {
                        SettingId::Keybind(act) if ui.sub_slot == 2 => {
                            settings.draft.kbm.clear_key(act, BindingSlotIndex::Primary);
                            settings.draft.kbm.clear_key(act, BindingSlotIndex::Secondary);
                            ui.last_conflict_notice = Some(format!("Cleared {} binds", m.title));
                        }
                        SettingId::Keybind(act) => settings.draft.kbm.clear_key(
                            act,
                            if ui.sub_slot == 1 { BindingSlotIndex::Secondary } else { BindingSlotIndex::Primary },
                        ),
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
                ui.focus_row(row_count - 1);
            } else if down {
                ui.focus_row(0);
            } else if left {
                ui.selected_footer = (ui.selected_footer + 3) % 4;
            } else if right {
                ui.selected_footer = (ui.selected_footer + 1) % 4;
            } else if keys.enter_fresh || pad.confirm {
                trigger_footer(FOOTER_ACTIONS[ui.selected_footer.min(3)].0, settings, ui, audio, exit_to_main);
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
                cue(audio, AudioCue::UiConfirm);
            }
            Ok(false) => cue(audio, AudioCue::SaveChime),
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
                cue(audio, AudioCue::UiBack);
            }
        }
    }
}

// ---------- UI Presentation Sync & Zero-Clone Change Guard ----------

fn show_step_button(kind: ControlKind, dir: i8) -> bool {
    matches!((kind, dir), (ControlKind::Stepper, _) | (ControlKind::Toggle | ControlKind::Action, 0))
}
fn show_bind_slot(kind: ControlKind, slot: usize) -> bool {
    kind == ControlKind::Keybind || (kind == ControlKind::GamepadBind && slot != 1)
}

type ModalView = (&'static str, String, [Option<&'static str>; 3], usize);

fn modal_view(modal: SettingsModal, tab: SettingsTab, settings_opt: Option<&PlayerSettingsState>) -> ModalView {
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
                .all(|(a, b)| (a.0, a.1, &a.2, a.3) == (b.entity, b.physical_size, &b.name, b.native_refresh_hz))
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
    let hovered_button = world.query::<(Entity, &UiControl, &UiPointer)>().iter(world).find_map(|(e, c, i)| {
        (*i == UiPointer::Hovered && matches!(c, UiControl::Tab(_) | UiControl::Footer(..))).then_some(e)
    });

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
                sync_open_settings(world, viewport, &mut ui, Some(&*ps))
            });
        } else {
            sync_open_settings(world, viewport, &mut ui, None);
        }
    });
}

fn sync_accesskit(
    world: &mut World,
    ui: &SettingsUiState,
    active: &PlayerSettings,
    settings_opt: Option<&PlayerSettingsState>,
    rows: &[SettingId],
    modal_info: Option<&ModalView>,
) {
    let modal_labels = modal_info.map_or([None; 3], |i| i.2);
    for (mut node, rm, ctrl_opt, mnode, mbox) in world
        .query_filtered::<(
            &mut AccessibilityNode,
            Option<&SettingsRowMember>,
            Option<&UiControl>,
            Option<&SettingsModalNode>,
            Option<&SettingsModalBox>,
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
                if let Some((title, body, _, _)) = modal_info {
                    node.set_label(*title);
                    node.set_description(body.as_str());
                }
                continue;
            }
        } else if mnode.is_some() {
            node.set_hidden();
            continue;
        }
        if let Some(UiControl::Modal(idx)) = ctrl_opt {
            if let Some(lbl) = modal_labels.get(*idx).copied().flatten() {
                node.clear_hidden();
                node.set_label(lbl);
            } else {
                node.set_hidden();
            }
            continue;
        }
        node.clear_hidden();
        if let Some(&UiControl::Tab(tab)) = ctrl_opt {
            node.set_selected(tab == ui.tab);
        }
        let Some(&SettingsRowMember(ridx)) = rm else { continue };
        let Some(&sid) = rows.get(ridx) else {
            node.set_hidden();
            continue;
        };
        let m = meta(sid);
        match ctrl_opt {
            Some(&UiControl::Step(_, dir)) => {
                if !show_step_button(m.kind, dir) {
                    node.set_hidden();
                    continue;
                }
                let val_str = settings_opt.filter(|_| dir == 0).map_or_else(String::new, |s| value_label(s, sid));
                node.set_label(match dir {
                    -1 => format!("{}: Previous", m.title),
                    0 if val_str.is_empty() => m.title.to_string(),
                    0 => format!("{}: {val_str}", m.title),
                    _ => format!("{}: Next", m.title),
                });
                if m.kind == ControlKind::Toggle && dir == 0 {
                    set_a11y_toggled(&mut node, val_str == "On");
                } else {
                    node.clear_toggled();
                }
            }
            Some(UiControl::Slider(_)) => {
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
            }
            Some(UiControl::Mute(_)) => {
                if m.kind != ControlKind::AudioBus {
                    node.set_hidden();
                    continue;
                }
                node.set_label(format!("Mute {}", m.title));
                if let Some(muted) = audio_bus_muted(active, sid) {
                    set_a11y_toggled(&mut node, muted);
                }
            }
            Some(&UiControl::Bind(_, slot)) => {
                if !show_bind_slot(m.kind, slot) {
                    node.set_hidden();
                    continue;
                }
                node.set_label(match slot {
                    0 => format!("{} Primary", m.title),
                    1 => format!("{} Secondary", m.title),
                    _ => format!("Clear {}", m.title),
                });
            }
            _ => {}
        }
    }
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

    // 1. AccessKit sync
    sync_accesskit(world, ui, active, settings_opt, rows, modal_info.as_ref());

    // 2. Responsive Layout & Visibility
    let compact = viewport.x < 720.0 || viewport.y < 420.0;
    let tiny = viewport.x < 400.0 || viewport.y < 300.0;

    for (&part, mut node, sp) in world.query::<(&LayoutPart, &mut Node, Option<&mut ScrollPosition>)>().iter_mut(world)
    {
        match part {
            LayoutPart::BodySplit => {
                node.flex_direction = if compact { FlexDirection::Column } else { FlexDirection::Row }
            }
            LayoutPart::InspectorPane => {
                set_display_shown(&mut node, viewport.y >= 300.0);
                if compact {
                    (node.flex_basis, node.flex_grow, node.max_height, node.padding) = (
                        Val::Auto,
                        0.0,
                        px(if tiny { 64.0 } else { 96.0 }),
                        UiRect::all(px(if tiny { 4.0 } else { 6.0 })),
                    );
                } else {
                    (node.flex_basis, node.flex_grow, node.max_height, node.padding) =
                        (percent(31), 1.0, Val::Auto, UiRect::all(px(10)));
                }
            }
            LayoutPart::RowsViewport => {
                node.flex_basis = if compact { Val::Auto } else { percent(69) };
                if let Some(mut sp) = sp {
                    sp.0.y = ui.scroll_y;
                }
            }
            LayoutPart::Legend => set_display_shown(&mut node, viewport.x >= 480.0 && viewport.y >= 380.0),
            LayoutPart::Heading => set_display_shown(&mut node, !compact),
            LayoutPart::Impact => {
                set_display_shown(&mut node, matches!(ui.tab, SettingsTab::Graphics | SettingsTab::Display) && !compact)
            }
            LayoutPart::ModalOverlay => set_display_shown(&mut node, ui.active_modal.is_some()),
        }
    }
    for (scope, mut node, mut access) in
        world.query::<(&InspectorFor, &mut Node, &mut AccessibilityNode)>().iter_mut(world)
    {
        let shown = scope.0 == ui.tab && !compact;
        set_display_shown(&mut node, shown);
        if !shown {
            access.set_hidden();
        }
    }

    // 3. Interactive Controls, Rows, Wraps & Sliders
    let focus_border = if high_contrast { ink::INK } else { ink::WALNUT };
    let dirty = settings_opt.is_some_and(PlayerSettingsState::is_dirty);
    for (&ctrl, int, mut node, mut bg, mut border) in world
        .query::<(&UiControl, &UiPointer, &mut Node, Option<&mut BackgroundColor>, Option<&mut BorderColor>)>()
        .iter_mut(world)
    {
        let mut paint = |fill: Color, rim: Color| {
            if let (Some(bg), Some(b)) = (&mut bg, &mut border) {
                ui_kit::paint_surface(bg, b, fill, rim);
            }
        };
        match ctrl {
            UiControl::Tab(tab) => {
                node.height = px(if tiny {
                    20.
                } else if compact {
                    28.
                } else {
                    32.
                });
                node.flex_grow = if compact { 0. } else { 1. };
                node.padding = UiRect::axes(px(if tiny { 4. } else { 8. }), px(if tiny { 1. } else { 3. }));
                let active_tab = tab == ui.tab;
                paint(
                    if active_tab {
                        ink::GOLD
                    } else if *int == UiPointer::Hovered {
                        ink::HOVER
                    } else {
                        ink::WELL
                    },
                    if active_tab { focus_border } else { ink::STONE },
                );
            }
            UiControl::Footer(act, idx) => {
                node.height = px(if tiny { 22. } else { 32. });
                node.padding = UiRect::axes(px(if tiny { 5. } else { 8. }), px(if tiny { 1. } else { 3. }));
                let focused = ui.focus_zone == FocusZone::Footer && ui.selected_footer == idx;
                paint(
                    if act == FooterAction::Apply && dirty {
                        ink::GOLD
                    } else if *int == UiPointer::Hovered || focused {
                        ink::HOVER
                    } else {
                        ink::WELL
                    },
                    if focused { focus_border } else { ink::STONE },
                );
            }
            UiControl::Modal(idx) => {
                if let Some((_, _, labels, selected)) = &modal_info {
                    set_display_shown(&mut node, labels.get(idx).copied().flatten().is_some());
                    paint(
                        if idx == *selected { ink::GOLD } else { ink::WELL },
                        if idx == *selected { ink::MOSS } else { ink::STONE },
                    );
                }
            }
            UiControl::Step(idx, dir) => {
                if let Some(&sid) = rows.get(idx) {
                    set_display_shown(&mut node, show_step_button(meta(sid).kind, dir));
                }
            }
            UiControl::Mute(idx) => {
                if let Some(&sid) = rows.get(idx) {
                    set_display_shown(&mut node, meta(sid).kind == ControlKind::AudioBus);
                }
            }
            UiControl::Bind(idx, slot) => {
                if let Some(&sid) = rows.get(idx) {
                    let k = meta(sid).kind;
                    set_display_shown(&mut node, show_bind_slot(k, slot));
                    let sub_focused = ui.focus_zone == FocusZone::Rows
                        && ui.selected_row == idx
                        && ((k == ControlKind::Keybind && ui.sub_slot == slot)
                            || (k == ControlKind::GamepadBind
                                && ((slot == 0 && ui.sub_slot != 2) || (slot == 2 && ui.sub_slot == 2))));
                    if let Some(mut b) = border {
                        b.set_if_neq(BorderColor::all(if sub_focused { ink::MOSS } else { ink::STONE }));
                    }
                }
            }
            UiControl::ScrollThumb | UiControl::Slider(_) => {}
        }
    }
    for (row, int, mut node, mut bg, mut border) in
        world.query::<(&SettingsRow, &UiPointer, &mut Node, &mut BackgroundColor, &mut BorderColor)>().iter_mut(world)
    {
        let show = row.0 < rows.len();
        set_display_shown(&mut node, show);
        if !show {
            continue;
        }
        let focused = ui.focus_zone == FocusZone::Rows && ui.selected_row == row.0;
        ui_kit::paint_surface(
            &mut bg,
            &mut border,
            if focused {
                ink::HOVER
            } else if *int != UiPointer::None {
                ink::WELL
            } else {
                Color::NONE
            },
            if focused { focus_border } else { ink::STONE },
        );
    }
    for (RowWrap(idx, kind), mut n) in world.query::<(&RowWrap, &mut Node)>().iter_mut(world) {
        if let Some(&sid) = rows.get(*idx) {
            let k = meta(sid).kind;
            set_display_shown(
                &mut n,
                match kind {
                    WrapKind::Step => matches!(k, ControlKind::Toggle | ControlKind::Stepper | ControlKind::Action),
                    WrapKind::Slider => matches!(k, ControlKind::Slider | ControlKind::AudioBus),
                    WrapKind::Bind => matches!(k, ControlKind::Keybind | ControlKind::GamepadBind),
                },
            );
        }
    }
    for (fill, mut n) in world.query::<(&SettingsSliderFill, &mut Node)>().iter_mut(world) {
        if let Some(&sid) = rows.get(fill.0) {
            set_width_pct_if_changed(&mut n, slider_fraction(active, sid).unwrap_or(0.0) * 100.0);
        }
    }

    // 4. Swatches & Subtitle Preview Background
    let bright_offset = ((f32::from(active.display.brightness_percent) - 50.0) / 50.0) * 0.14;
    const BASE_PALETTE: [[f32; 3]; 4] =
        [[0.92, 0.28, 0.24], [0.32, 0.80, 0.48], [0.30, 0.72, 0.92], [0.96, 0.76, 0.28]];
    let sub_alpha = f32::from(active.interface.subtitle_bg_opacity_percent) / 100.0;
    for (&tint, mut bg) in world.query::<(&InspectorTint, &mut BackgroundColor)>().iter_mut(world) {
        let color = match tint {
            InspectorTint::Calib(i) => {
                let l = ([0.06_f32, 0.42, 0.86][i.min(2)] + bright_offset).clamp(0.01, 0.99);
                Color::srgb(l, l, l)
            }
            InspectorTint::Colorblind(i) => {
                let s = transform_color_rgb(BASE_PALETTE[i.min(3)], cb_mode, cb_amt);
                Color::srgb(s[0], s[1], s[2])
            }
            InspectorTint::SubPreviewBox => {
                Color::srgba(0.05, 0.08, 0.07, if high_contrast { sub_alpha.max(0.85) } else { sub_alpha })
            }
        };
        bg.set_if_neq(BackgroundColor(color));
    }

    // 5. All Text, Font Sizes & Text Colors (single unified query!)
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
    let prompt_style = settings_opt.map_or(ControllerPromptStyle::Xbox, PlayerSettingsState::effective_prompt_style);
    let active_pad = settings_opt.is_some_and(|s| s.active_input == ActiveInputKind::Gamepad);
    let im = meta(rows.get(ui.hovered_row.unwrap_or(ui.selected_row)).copied().unwrap_or(SettingId::DisplayMode));
    let sub_rgb = transform_color_rgb(active.interface.subtitle_text_color.rgb(), cb_mode, cb_amt);

    for (&slot, mut text, mut font, mut color, mut node_opt) in
        world.query::<(&TextSlot, &mut Text, &mut TextFont, &mut TextColor, Option<&mut Node>)>().iter_mut(world)
    {
        match slot {
            TextSlot::TabLabel => font.font_size = bevy::text::FontSize::Px(if tiny { 9.5 } else { 13.5 * text_scale }),
            TextSlot::Banner => {
                if let Some(ref mut node) = node_opt {
                    set_display_shown(node, banner_msg.is_some());
                    if let Some(msg) = banner_msg {
                        set_text_if_changed(&mut text, msg);
                        color.set_if_neq(TextColor(if save_err.is_some() {
                            Color::srgb(0.55, 0.09, 0.06)
                        } else {
                            Color::srgb(0.24, 0.18, 0.08)
                        }));
                    }
                }
            }
            TextSlot::Legend => {
                let next = if active_pad {
                    PadShortcuts::new(Some(&active.controller)).legend(prompt_style)
                } else if tiny {
                    "Q/E Tabs | Enter Act | Esc Back".into()
                } else {
                    KEYBOARD_LEGEND.into()
                };
                set_text_if_changed(&mut text, &next);
            }
            TextSlot::FooterLabel(act) => {
                set_text_if_changed(
                    &mut text,
                    if act == FooterAction::Apply && dirty { "Apply*" } else { FOOTER_ACTIONS[act as usize].1 },
                );
                font.font_size = bevy::text::FontSize::Px(if tiny { 10.0 } else { 14.0 * text_scale });
            }
            TextSlot::InspectorTitle => {
                set_text_if_changed(&mut text, &format!("{}   ·   {}", im.title, im.apply_mode.label()));
                font.font_size = bevy::text::FontSize::Px(if tiny { 11.0 } else { 16.0 * text_scale });
            }
            TextSlot::InspectorImpact => {
                set_text_if_changed(
                    &mut text,
                    &format!("GPU  {}      CPU  {}      VRAM  {}", im.gpu.short(), im.cpu.short(), im.vram.short()),
                );
                color.set_if_neq(TextColor(im.apply_mode.color()));
            }
            TextSlot::InspectorDesc => {
                set_text_if_changed(&mut text, im.description);
                font.font_size = bevy::text::FontSize::Px(if tiny { 9.5 } else { 13.5 * text_scale });
            }
            TextSlot::InspectorHardware => {
                let gpu = settings_opt.and_then(|s| s.adapter_name.as_deref()).unwrap_or("Detected GPU");
                let mon_cnt = settings_opt.map_or(0, |s| s.monitors.len());
                let next = match settings_opt.and_then(|s| s.backend_api.as_deref()) {
                    Some(api) if !api.is_empty() => format!("Adapter: {gpu} ({api}) | Monitors: {mon_cnt}"),
                    _ => format!("Adapter: {gpu} | Monitors: {mon_cnt}"),
                };
                set_text_if_changed(&mut text, &next);
            }
            TextSlot::SubPreview => {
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
            TextSlot::RowLabel(idx) => {
                if let Some(&sid) = rows.get(idx) {
                    set_text_if_changed(&mut text, meta(sid).title);
                    font.font_size = bevy::text::FontSize::Px(if tiny { 10.5 } else { 14.0 * text_scale });
                    color.set_if_neq(TextColor(if high_contrast { Color::BLACK } else { ink::INK }));
                }
            }
            TextSlot::RowBadge(idx) => {
                if let Some(&sid) = rows.get(idx) {
                    let mode = meta(sid).apply_mode;
                    set_text_if_changed(&mut text, ["", "[Apply]", "[Restart]"][mode as usize]);
                    color.set_if_neq(TextColor(mode.color()));
                }
            }
            TextSlot::RowValue(idx) => {
                if let Some(&sid) = rows.get(idx) {
                    let lbl = settings_opt.map_or_else(String::new, |s| value_label(s, sid));
                    set_text_if_changed(&mut text, &lbl);
                    color.set_if_neq(TextColor(if lbl == "On" { ink::MOSS } else { ink::INK }));
                }
            }
            TextSlot::RowMute(idx) => {
                if let Some(&sid) = rows.get(idx) {
                    let muted = audio_bus_muted(active, sid).unwrap_or(false);
                    set_text_if_changed(&mut text, if muted { "Unmute" } else { "Mute" });
                    color.set_if_neq(TextColor(if muted { ink::RUST } else { ink::INK }));
                }
            }
            TextSlot::RowBind(idx, slot) => {
                if let Some(&sid) = rows.get(idx) {
                    let next = match sid {
                        SettingId::Keybind(act) => {
                            let s = active.kbm.slot_for(act);
                            match slot {
                                0 => s.primary.map_or("-", |k| k.label()),
                                1 => s.secondary.map_or("-", |k| k.label()),
                                _ => "Clr",
                            }
                        }
                        SettingId::PadBind(act) => {
                            if slot == 0 {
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
            TextSlot::ModalTitle => {
                if let Some((title, ..)) = &modal_info {
                    set_text_if_changed(&mut text, title);
                }
            }
            TextSlot::ModalBody => {
                if let Some((_, body, ..)) = &modal_info {
                    set_text_if_changed(&mut text, body);
                }
            }
            TextSlot::ModalBtn(i) => {
                if let Some((_, _, labels, _)) = &modal_info {
                    if let Some(lbl) = labels.get(i).copied().flatten() {
                        set_text_if_changed(&mut text, lbl);
                    }
                }
            }
        }
    }

    // 6. InputFocus sync (single unified UiControl query)
    let wanted_ctrl = if let Some((_, _, _, selected)) = modal_info {
        Some(UiControl::Modal(selected))
    } else if ui.focus_zone == FocusZone::Footer {
        Some(UiControl::Footer(FOOTER_ACTIONS[ui.selected_footer.min(3)].0, ui.selected_footer))
    } else {
        rows.get(ui.selected_row).map(|&sid| match meta(sid).kind {
            ControlKind::Keybind => UiControl::Bind(ui.selected_row, ui.sub_slot),
            ControlKind::GamepadBind => UiControl::Bind(ui.selected_row, if ui.sub_slot == 2 { 2 } else { 0 }),
            ControlKind::Slider | ControlKind::AudioBus => UiControl::Slider(ui.selected_row),
            ControlKind::Stepper | ControlKind::Toggle | ControlKind::Action => UiControl::Step(ui.selected_row, 0),
        })
    };
    let focus_target = wanted_ctrl
        .and_then(|wanted| {
            world.query::<(Entity, &UiControl)>().iter(world).find_map(|(e, &c)| (c == wanted).then_some(e))
        })
        .or_else(|| {
            modal_info.and_then(|_| world.query_filtered::<Entity, With<SettingsModalBox>>().iter(world).next())
        });
    world.init_resource::<InputFocus>();
    let mut input_focus = world.resource_mut::<InputFocus>();
    crate::production_voxel_renderer::set_input_focus(&mut input_focus, focus_target);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::player_settings::BindableKey;
    use crate::production_voxel_renderer::menu::{apply_layout, handle_input as menu_handle_input, spawn_ui};
    use crate::production_voxel_renderer::settings_runtime::PendingDisplayRevert;

    fn set_modal(app: &mut App, modal: SettingsModal) {
        let mut ui = app.world_mut().resource_mut::<SettingsUiState>();
        ui.active_modal = Some(modal);
        ui.release_gate = false;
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
        app.insert_resource(menu)
            .insert_resource(test_settings_state(dir))
            .insert_resource(SettingsUiState { release_gate: false, ..SettingsUiState::default() });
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

    #[test]
    fn all_tabs_controls_and_sliders_adjust_cleanly() {
        let dir = alife_storage::TemporaryDirectory::new().unwrap();
        let mut state = test_settings_state(dir.path());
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

        let (custom, exclusive, monitor) = ((1600, 900), DisplayMode::ExclusiveFullscreen, state.monitors.first());
        assert_eq!(resolution_choices(monitor, custom, exclusive), [(1280, 720), (1920, 1080)]);
        assert_eq!(refresh_choices(monitor, (1280, 720), Some(144), exclusive), [None, Some(60)]);
        assert!(resolution_choices(monitor, custom, DisplayMode::Windowed).contains(&custom));
        assert!(resolution_choices(None, custom, exclusive).contains(&custom));
        state.draft.display.resolution = custom;
        state.draft.display.refresh_rate_hz = Some(60);
        adjust_setting(&mut state, &mut ui, SettingId::DisplayMode, -1, &mut audio);
        assert_eq!(
            (state.draft.display.display_mode, state.draft.display.resolution, state.draft.display.refresh_rate_hz),
            (exclusive, (1920, 1080), None)
        );
        adjust_setting(&mut state, &mut ui, SettingId::RefreshRate, 1, &mut audio);
        assert_eq!(state.draft.display.refresh_rate_hz, Some(144));
        adjust_setting(&mut state, &mut ui, SettingId::Resolution, 1, &mut audio);
        assert_eq!((state.draft.display.resolution, state.draft.display.refresh_rate_hz), ((1280, 720), None));
    }

    #[test]
    fn unsaved_changes_reset_and_display_revert_modals_flow() {
        let dir = alife_storage::TemporaryDirectory::new().unwrap();
        let mut app = settings_test_app(dir.path());
        step(&mut app);

        app.world_mut().resource_mut::<PlayerSettingsState>().draft.display.brightness_percent = 75;
        tap_key(&mut app, KeyCode::Escape);
        assert!(matches!(
            app.world().resource::<SettingsUiState>().active_modal,
            Some(SettingsModal::UnsavedChanges { .. })
        ));
        tap_key(&mut app, KeyCode::Escape);
        assert!(app.world().resource::<SettingsUiState>().active_modal.is_none());
        assert_eq!(app.world().resource::<MenuState>().screen, Screen::Settings);

        set_modal(&mut app, SettingsModal::ConfirmResetTab { selected: 0 });
        tap_key(&mut app, KeyCode::Enter);
        assert_eq!(app.world().resource::<PlayerSettingsState>().draft.display.brightness_percent, 50);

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
        let dir = alife_storage::TemporaryDirectory::new().unwrap();
        let mut app = settings_test_app(dir.path());
        step(&mut app);

        set_modal(&mut app, SettingsModal::CaptureKey { action: GameAction::Pet, slot: BindingSlotIndex::Primary });
        tap_key(&mut app, KeyCode::F2);
        assert!(app.world().resource::<SettingsUiState>().last_conflict_notice.as_deref().unwrap().contains("F2"));
        assert_eq!(
            app.world().resource::<PlayerSettingsState>().draft.kbm.slot_for(GameAction::Pet).primary,
            Some(BindableKey::KeyC)
        );

        set_modal(&mut app, SettingsModal::CaptureKey { action: GameAction::Pet, slot: BindingSlotIndex::Primary });
        tap_key(&mut app, KeyCode::KeyK);
        assert_eq!(
            app.world().resource::<PlayerSettingsState>().draft.kbm.slot_for(GameAction::Pet).primary,
            Some(BindableKey::KeyK)
        );
        assert_eq!(
            app.world().resource::<PlayerSettingsState>().draft.kbm.slot_for(GameAction::Praise).primary,
            Some(BindableKey::KeyC)
        );

        set_modal(&mut app, SettingsModal::CaptureKey { action: GameAction::Pet, slot: BindingSlotIndex::Primary });
        tap_key(&mut app, KeyCode::Delete);
        assert_eq!(app.world().resource::<PlayerSettingsState>().draft.kbm.slot_for(GameAction::Pet).primary, None);

        set_modal(&mut app, SettingsModal::CaptureGamepad { action: GamepadAction::QuickPet });
        tap_key(&mut app, KeyCode::Backspace);
        assert_eq!(
            app.world().resource::<PlayerSettingsState>().draft.controller.button_for(GamepadAction::QuickPet),
            None
        );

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
}
