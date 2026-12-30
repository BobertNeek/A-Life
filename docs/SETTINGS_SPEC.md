# A-Life Settings Specification (`SETTINGS_SPEC.md`)

> **Document role:** Controlling reference for A-Life's PC settings architecture, audited against `crates/alife_game_app` (Bevy 0.20.1, custom WESL shaders, `alife_world`, `alife_gpu_backend`, `alife_runtime`).
>
> **Core authority invariant:** Settings affect presentation, windowing, audio, input, and UX preferences only. They never mutate creature neural execution, GPU learning semantics, or authoritative world physics.

---

## 1. Settings Tabs & Control Inventory

### Tab 1: Display

Controls window presentation, monitor placement, frame pacing, brightness, and UI safe bounds. Changes to Display Mode, Monitor, Resolution, or Refresh Rate trigger a **15-second "Keep Changes?"** confirmation dialog that automatically reverts if unconfirmed.

| Setting | Control Type | Options / Values | Default | Apply Mode | Impact (`GPU/CPU/VRAM`) | Engine Wiring Target |
| --- | --- | --- | --- | --- | --- | --- |
| **Display Mode** | Dropdown | `Exclusive Fullscreen`, `Borderless Windowed`, `Windowed` | `Borderless Windowed` | Requires Apply (+15s revert) | Low / Low / Low | `Window.mode` (`WindowMode`) |
| **Display Monitor** | Dropdown | `Primary Display` + enumerated OS monitors | `Primary Display` | Requires Apply (+15s revert) | Low / Low / Low | `MonitorSelection` / `Window.position` |
| **Resolution** | Dropdown | Detected monitor video modes + standard 16:9 / 16:10 / 21:9 / 32:9 modes | Native Monitor / `1920x1080` | Requires Apply (+15s revert) | High / Low / Med | `Window.resolution` |
| **Aspect Ratio** | Dropdown | `Auto`, `16:9`, `16:10`, `21:9`, `32:9`, `4:3` | `Auto` | Requires Apply | Low / Low / Low | `Camera.viewport` letterbox/pillarbox |
| **Refresh Rate** | Dropdown | `Native` + detected monitor refresh rates (e.g., 60–360 Hz) | `Native` (Highest) | Requires Apply (+15s revert) | Med / Low / Low | `VideoModeSelection::Specific` in Exclusive Fullscreen |
| **V-Sync** | Dropdown | `Off`, `On`, `Adaptive`, `Half-Rate` | `Adaptive` | Requires Apply | Low / Low / Low | `Window.present_mode` (`AutoNoVsync`, `Fifo`, `AutoVsync`) + frame pacer |
| **Frame Rate Limit (Gameplay)** | Slider / Presets | `Unlimited`, `30`–`300` FPS (presets: `30, 60, 90, 120, 144, 165, 240`, `Unlimited`) | `Unlimited` | Live Preview | Med / Med / Low | `pace_frame_rate` in `Last` schedule |
| **Frame Rate Limit (Menus)** | Dropdown | `30 FPS`, `60 FPS`, `Match Gameplay` | `60 FPS` | Live Preview | Low / Low / Low | `pace_frame_rate` when `menu::is_open` |
| **Background FPS Limit** | Dropdown | `15 FPS`, `30 FPS`, `60 FPS`, `Unlimited` | `30 FPS` | Live Preview | Low / Low / Low | `pace_frame_rate` when `!window.focused` |
| **Brightness / Gamma** | Slider | `0%` to `100%` (with 3-swatch calibration chart) | `50%` | Live Preview | Low / Low / Low | `ColorGrading` global exposure & midtone gamma |
| **Safe Area / Screen Bounds** | Slider | `85%` to `100%` | `100%` | Live Preview | Low / Low / Low | Corner HUD / Care Dock / Overlay inset margins |

---

### Tab 2: Graphics (Video)

Controls rendering quality, post-processing, lighting, shadows, and world scale budgets. Any change to a sub-setting automatically switches **Graphics Preset** to `Custom`. Options requiring a world reload show a **`[Restart Required]`** badge. Hardware auto-detection sets the initial preset on first launch or GPU change.

| Setting | Control Type | Options / Values | Default | Apply Mode | Impact (`GPU/CPU/VRAM`) | Engine Wiring Target |
| --- | --- | --- | --- | --- | --- | --- |
| **Graphics Preset** | Dropdown | `Low`, `Medium`, `High`, `Ultra`, `Custom` | Auto-detected | Requires Apply | High / Med / Med | Applies coordinated quality settings |
| **World Scale Profile** | Dropdown | `MinimumSettings30x30`, `MinSpecComfort1080p`, `Balanced1080p`, `HighSpecScaleUp`, `ResearchScale` | `MinSpecComfort1080p` | **Restart Required** | High / High / High | `Fvr05ProductionUxSettings.preferred_profile_for_next_launch` |
| **Anti-Aliasing** | Dropdown | `Off`, `FXAA`, `SMAA Low`, `SMAA Medium`, `SMAA High`, `MSAA 4x` | `FXAA` | Requires Apply | Med / Low / Med | `Fxaa.enabled`, `Smaa`, `Msaa::Off`/`Sample4` |
| **Sharpening (CAS)** | Slider | `0%` to `100%` | `25%` | Live Preview | Low / Low / Low | `ContrastAdaptiveSharpening` |
| **Texture Filtering (Anisotropic)** | Dropdown | `Trilinear`, `2x`, `4x`, `8x`, `16x` | `16x` | Requires Apply | Low / Low / Low | `ImageSamplerDescriptor.anisotropy_clamp` on terrain/material textures |
| **Shadow Quality** | Dropdown | `Off`, `Low`, `Medium`, `High`, `Ultra` | `High` | Requires Apply | High / Med / Med | `DirectionalLightShadowMap.size`, `shadows_enabled`, `ShadowFilteringMethod`, cascades |
| **Soft Contact Shadows** | Toggle | `Off`, `On` | `On` | Requires Apply | Low / Low / Low | `groundlight::Pool` & `Fvr11ProductionContactShadow` visibility |
| **Terrain Ambient Occlusion** | Dropdown | `Off`, `Low`, `Medium`, `High` | `High` | Requires Apply | Low / Low / Low | `IslandTerrainUniform.detail_params.y` (horizon AO strength) |
| **Atmospheric Fog** | Dropdown | `Off`, `Low`, `Medium`, `High` | `Medium` | Requires Apply | Low / Low / Low | `DistanceFog` alpha and falloff distances |
| **View / Draw Distance** | Dropdown | `Low`, `Medium`, `High`, `Ultra` | `High` | Requires Apply | High / Med / Low | `island.rs` chunk LOD & prop visibility distance multiplier |
| **Foliage / Grass Density** | Dropdown | `Off`, `Low`, `Medium`, `High`, `Ultra` | `High` | Requires Apply | High / Low / Low | `island.rs` `GroundcoverCell` deterministic culling & draw range |
| **Effects / Particle Quality** | Dropdown | `Off`, `Low`, `Medium`, `High` | `High` | Requires Apply | Med / Low / Low | `Fvr07ProductionGpuVfxMarker` & `Fvr07ProductionHanabiVfxEmitter` visibility/budget |
| **Water Shader Quality** | Dropdown | `Low`, `Medium`, `High`, `Ultra` | `High` | Requires Apply | Med / Low / Low | `IslandWaterUniform` wave, ripple, and foam parameters |
| **Tonemapping** | Dropdown | `TonyMcMapface`, `ACES Fitted`, `AgX`, `Reinhard`, `None` | `TonyMcMapface` | Requires Apply | Low / Low / Low | `Tonemapping` component on camera |
| **Vignette** | Toggle | `Off`, `On` | `Off` | Live Preview | Low / Low / Low | Subtle edge-vignette presentation overlay |

---

### Tab 3: Audio

Separates audio buses using Bevy's procedural `rodio` mixer (`sanctuary_audio.rs`) so volume, mute, focus muting, mono downmix, and dynamic range work live immediately.

| Setting | Control Type | Options / Values | Default | Apply Mode | Impact (`GPU/CPU/VRAM`) | Engine Wiring Target |
| --- | --- | --- | --- | --- | --- | --- |
| **Master Volume** | Slider + Mute | `0%` to `100%`, Mute toggle | `100%`, Unmuted | Live Preview | Low / Low / Low | `GlobalVolume` + all bus gains |
| **Music Volume** | Slider + Mute | `0%` to `100%`, Mute toggle | `70%`, Unmuted | Live Preview | Low / Low / Low | `AudioBus::Music` active `AudioSink` volume |
| **Sound Effects (SFX) Volume** | Slider + Mute | `0%` to `100%`, Mute toggle | `100%`, Unmuted | Live Preview | Low / Low / Low | `AudioBus::Sfx` active `AudioSink` volume |
| **Creature Voice Volume** | Slider + Mute | `0%` to `100%`, Mute toggle | `100%`, Unmuted | Live Preview | Low / Low / Low | `AudioBus::Voice` active `AudioSink` volume |
| **Ambient / Environment Volume** | Slider + Mute | `0%` to `100%`, Mute toggle | `80%`, Unmuted | Live Preview | Low / Low / Low | `AudioBus::Ambient` active `AudioSink` volume |
| **UI / Menu Sounds Volume** | Slider + Mute | `0%` to `100%`, Mute toggle | `80%`, Unmuted | Live Preview | Low / Low / Low | `AudioBus::Ui` active `AudioSink` volume |
| **Dynamic Range** | Dropdown | `Wide / Cinema`, `Standard`, `Night Mode (Compressed)` | `Standard` | Live Preview | Low / Low / Low | `AudioMixAtomics` real-time dynamic compression curve |
| **Spatial / 3D Audio** | Toggle | `Off`, `On` | `On` | Live Preview | Low / Low / Low | Stereo/spatial pan scaling for world voices & cues |
| **Mono Audio** | Toggle | `Off`, `On` | `Off` | Live Preview | Low / Low / Low | `AudioMixAtomics` stereo-to-mono downmix (synced with Accessibility) |
| **Mute When Unfocused** | Toggle | `Off`, `On` | `On` | Live Preview | Low / Low / Low | Zeroes all active bus gains when `!window.focused` |
| **Test Audio** | Action Button | Plays 3-note chime | — | Live Preview | Low / Low / Low | Queues `AudioCue::TestTone` |

---

### Tab 4: Keyboard & Mouse

Routes all camera, care, simulation, and tool inputs through `GameAction` with conflict-safe Primary/Secondary rebinding.

| Setting | Control Type | Options / Values | Default | Apply Mode | Impact (`GPU/CPU/VRAM`) | Engine Wiring Target |
| --- | --- | --- | --- | --- | --- | --- |
| **Camera Pan Sensitivity** | Slider | `20%` to `300%` | `100%` | Live Preview | Low / Low / Low | `camera_navigation::pan_camera` keyboard/edge pan speed |
| **Mouse Drag Sensitivity (X)** | Slider | `20%` to `300%` | `100%` | Live Preview | Low / Low / Low | `camera_navigation::pan_camera` middle-drag X multiplier |
| **Mouse Drag Sensitivity (Y)** | Slider | `20%` to `300%` | `100%` | Live Preview | Low / Low / Low | `camera_navigation::pan_camera` middle-drag Y multiplier (linked when Link X/Y On) |
| **Link Drag X/Y Sensitivity** | Toggle | `Off`, `On` | `On` | Live Preview | Low / Low / Low | Locks X and Y drag sensitivity together |
| **Zoom Sensitivity** | Slider | `20%` to `300%` | `100%` | Live Preview | Low / Low / Low | `camera_navigation::zoom_camera` wheel multiplier |
| **Edge Scrolling** | Toggle | `Off`, `On` | `On` | Live Preview | Low / Low / Low | Enables/disables viewport edge panning |
| **Invert Drag X** | Toggle | `Off`, `On` | `Off` | Live Preview | Low / Low / Low | Negates middle-mouse drag X axis |
| **Invert Drag Y** | Toggle | `Off`, `On` | `Off` | Live Preview | Low / Low / Low | Negates middle-mouse drag Y axis |
| **Invert Zoom Scroll** | Toggle | `Off`, `On` | `Off` | Live Preview | Low / Low / Low | Negates mouse-wheel zoom direction |
| **Keybindings Table** | Input Listener Rows | Primary & Secondary slots + Clear (`Esc` cancels, `Del`/`Backspace` clears, conflict swaps) | Legacy defaults (`Arrows`, `E/G/C/J/K/V/B/Enter/U/Z`, `Space/P/1/2/S/L`, `F1/F5/F6/F7/F8`) | Live Preview | Low / Low / Low | `GameAction` lookup in `camera_navigation`, `care_dock`, `ux_input`, `production_voxel_renderer`, `orchard`, `production_conversation_lineage_ui` |

---

### Tab 5: Controller / Gamepad

Full gamepad support using `bevy_gilrs` with automatic hardware glyph detection, deadzones, response curves, Southpaw scheme, button mapping, and haptic rumble.

| Setting | Control Type | Options / Values | Default | Apply Mode | Impact (`GPU/CPU/VRAM`) | Engine Wiring Target |
| --- | --- | --- | --- | --- | --- | --- |
| **Controller Button Prompts** | Dropdown | `Auto-Detect`, `Xbox`, `PlayStation`, `Nintendo Switch`, `Generic` | `Auto-Detect` | Live Preview | Low / Low / Low | Footer & modal prompt glyph labels (`vendor_id` inspection) |
| **Control Scheme Preset** | Dropdown | `Default`, `Southpaw`, `Custom` | `Default` | Live Preview | Low / Low / Low | Swaps pan/zoom sticks (`Southpaw`) |
| **Stick Sensitivity (X & Y)** | Sliders | `10%` to `200%` (X & Y) | `100%` | Live Preview | Low / Low / Low | Gamepad camera pan & zoom multipliers |
| **Invert Look / Pan X & Y** | Toggles | `Off`, `On` | `Off` | Live Preview | Low / Low / Low | Negates stick X / Y axes |
| **Invert Trigger / Stick Zoom** | Toggle | `Off`, `On` | `Off` | Live Preview | Low / Low / Low | Negates gamepad zoom axis |
| **Response Curve** | Dropdown | `Standard (Exponential)`, `Linear`, `Dynamic (S-Curve)` | `Standard` | Live Preview | Low / Low / Low | `StickResponseCurve::shape_axis` |
| **Left Stick Deadzone (Inner / Outer)** | Sliders | Inner: `0%`–`40%`, Outer: `70%`–`100%` | `12%` / `95%` | Live Preview | Low / Low / Low | `GamepadSettings` + `shape_axis` |
| **Right Stick Deadzone (Inner / Outer)** | Sliders | Inner: `0%`–`40%`, Outer: `70%`–`100%` | `12%` / `95%` | Live Preview | Low / Low / Low | `GamepadSettings` + `shape_axis` |
| **Trigger Deadzone** | Slider | `0%` to `50%` | `5%` | Live Preview | Low / Low / Low | `GamepadSettings` trigger thresholds |
| **Vibration / Haptics** | Toggle + Intensity Slider | `Off`/`On`, `0%` to `100%` | `On`, `100%` | Live Preview | Low / Low / Low | `GamepadRumbleRequest` |
| **Test Vibration** | Action Button | Pulses connected gamepad | — | Live Preview | Low / Low / Low | Sends `GamepadRumbleRequest::Add` |
| **Controller Button Mapping** | Input Listener Rows | Remap `Confirm`, `Back`, `Play/Pause`, `Next Creature`, `Prev Creature`, `Urgent Creature`, `Follow Toggle`, `Reset View`, `Quick Pet`, `Open Menu` | Standard Xbox/PS layout | Live Preview | Low / Low / Low | `GamepadAction` map with conflict swap |

---

### Tab 6: Gameplay & Camera

Controls simulation focus pause, default playback speed, periodic auto-save, camera behavior, and world cues.

| Setting | Control Type | Options / Values | Default | Apply Mode | Impact (`GPU/CPU/VRAM`) | Engine Wiring Target |
| --- | --- | --- | --- | --- | --- | --- |
| **Pause on Focus Loss** | Toggle | `Off`, `On` | `On` | Live Preview | Low / Low / Low | `handle_pause_on_focus_loss` & `Fvr05ProductionUxSettings.pause_on_focus_loss` |
| **Default Playback Speed** | Dropdown | `1x`, `Max` | `1x` | Live Preview | Low / Low / Low | Startup `ProductionRunMode` |
| **Auto-Save Frequency** | Dropdown | `Off`, `Every 5 Min`, `Every 10 Min`, `Every 15 Min` | `Every 10 Min` | Live Preview | Low / Low / Low | `tick_auto_save` calling `menu::save` |
| **Default Camera Mode** | Dropdown | `Isometric`, `Orbit` | `Isometric` | Live Preview | Low / Low / Low | `Fvr05ProductionUxSettings.camera_mode` & reset view |
| **Camera Zoom Distance** | Dropdown | `Close`, `Medium`, `Far` | `Medium` | Live Preview | Low / Low / Low | `OrthographicProjection.scale` on reset |
| **Auto-Follow Selection** | Toggle | `Off`, `On` | `On` | Live Preview | Low / Low / Low | `Fvr04ProductionCreatureFollowResource` default |
| **Smooth Portrait Camera** | Toggle | `Off`, `On` | `On` | Live Preview | Low / Low / Low | `encounter_camera` tilt & `orchard::fx::frame_hand_focus` |
| **Contextual Hints** | Toggle | `Off`, `On` | `On` | Live Preview | Low / Low / Low | `care_dock::FirstGesture` invitation visibility |
| **Creature Footprints** | Toggle | `Off`, `On` | `On` | Live Preview | Low / Low / Low | `field_signs::Trail` visibility |
| **Care & Sleep World Cues** | Toggle | `Off`, `On` | `On` | Live Preview | Low / Low / Low | `live_care_feedback` & `live_sleep_feedback` visibility |

---

### Tab 7: Interface (HUD) & Subtitles

Controls HUD visibility, opacity, UI scale, speech subtitles, and the live performance telemetry overlay.

| Setting | Control Type | Options / Values | Default | Apply Mode | Impact (`GPU/CPU/VRAM`) | Engine Wiring Target |
| --- | --- | --- | --- | --- | --- | --- |
| **HUD / UI Scale** | Slider | `75%` to `150%` | `100%` | Live Preview | Low / Low / Low | `UiScale` (with tiny-viewport safeguard) |
| **HUD Opacity** | Slider | `25%` to `100%` | `100%` | Live Preview | Low / Low / Low | Alpha multiplier on Status HUD & Care Dock |
| **HUD Preset** | Dropdown | `Full`, `Minimal`, `Off`, `Custom` | `Full` | Live Preview | Low / Low / Low | Batch-sets individual HUD element toggles |
| **Status Bar** | Toggle | `Off`, `On` | `On` | Live Preview | Low / Low / Low | `status_hud::StatusRoot` visibility |
| **Selected Creature Panel** | Toggle | `Off`, `On` | `On` | Live Preview | Low / Low / Low | `status_hud::HudRoot` visibility |
| **Care Dock** | Toggle | `Off`, `On` | `On` | Live Preview | Low / Low / Low | `care_dock::DockRoot` visibility |
| **Menu & Shutter Buttons** | Toggle | `Off`, `On` | `On` | Live Preview | Low / Low / Low | Corner menu button & field camera shutter button visibility |
| **Creature Focus Lantern** | Toggle | `Off`, `On` | `On` | Live Preview | Low / Low / Low | `Fvr04ProductionCreatureWorldLabel` visibility |
| **Subtitles** | Dropdown | `Off`, `Speech Only`, `Full + Translation` | `Full + Translation` | Live Preview | Low / Low / Low | Subtitle Banner & `ProductionConversationLineageUiState` |
| **Speech Frequency** | Dropdown | `Off`, `Sparse`, `Normal`, `Frequent` | `Normal` | Live Preview | Low / Low / Low | `NarrationDisplayFrequency` sync |
| **Subtitle Text Size** | Dropdown | `Small`, `Medium`, `Large`, `Extra Large` | `Medium` | Live Preview | Low / Low / Low | Subtitle Banner font size |
| **Subtitle Background Opacity** | Slider | `0%` to `100%` | `60%` | Live Preview | Low / Low / Low | Subtitle Banner background alpha |
| **Subtitle Speaker Names** | Toggle | `Off`, `On` | `On` | Live Preview | Low / Low / Low | Prefixes speaker name colored with `ink::Crest` |
| **Subtitle Text Color** | Dropdown | `Porcelain`, `White`, `Yellow`, `Cyan`, `Green` | `Porcelain` | Live Preview | Low / Low / Low | Subtitle Banner text color |
| **Performance Overlay** | Dropdown | `Off`, `FPS Only`, `Detailed` | `Off` | Live Preview | Low / Low / Low | Real-time FPS, frame time ms, CPU %, RAM MB, GPU, tick overlay |
| **Overlay Position** | Dropdown | `Top-Left`, `Top-Right`, `Bottom-Left`, `Bottom-Right` | `Top-Right` | Live Preview | Low / Low / Low | Performance Overlay anchor corner respecting safe area |

---

### Tab 8: Accessibility

Centralizes visual, auditory, and motor accessibility settings.

| Setting | Control Type | Options / Values | Default | Apply Mode | Impact (`GPU/CPU/VRAM`) | Engine Wiring Target |
| --- | --- | --- | --- | --- | --- | --- |
| **Colorblind Mode** | Dropdown | `Off`, `Deuteranopia`, `Protanopia`, `Tritanopia` | `Off` | Live Preview | Low / Low / Low | `transform_color_rgb` Daltonization shift |
| **Colorblind Filter Scope** | Dropdown | `UI/HUD Only`, `Full World + UI` | `UI/HUD Only` | Live Preview | Low / Low / Low | Applies to HUD meters/warnings vs HUD + `ColorGrading` |
| **Colorblind Intensity** | Slider | `0%` to `100%` | `100%` | Live Preview | Low / Low / Low | Blend weight for `transform_color_rgb` |
| **High Contrast Mode** | Toggle | `Off`, `On` | `Off` | Live Preview | Low / Low / Low | High-contrast borders, text, subtitle card & lantern boost |
| **UI Text Size** | Dropdown | `Normal`, `Large` | `Normal` | Live Preview | Low / Low / Low | Scales menu & settings typography |
| **Reduced Motion** | Toggle | `Off`, `On` | `Off` | Live Preview | Low / Low / Low | Disables camera portrait sweeps, wind sway, care/sleep cue bobbing |
| **Off-Screen Urgent Captions** | Toggle | `Off`, `On` | `Off` | Live Preview | Low / Low / Low | Displays physiological urgent alert pill (`"<Name> needs <need>"`) |
| **Hold-to-Grab Timing** | Dropdown | `Standard`, `Short`, `Instant` | `Standard` | Live Preview | Low / Low / Low | `god_hand::hold_activation_delay_secs` |
| **Mono Audio** | Toggle | `Off`, `On` | `Off` | Live Preview | Low / Low / Low | Bidirectional sync with `Audio.mono_audio` |

---

## 2. Intentionally Omitted Generic Spec Items

Every omitted control from the generic PC settings template is excluded deliberately because A-Life does not have the underlying system, and shipping un-wired fake controls violates honest UI design:

1. **Tab 9 — Network, Account & Privacy (Entire Tab Omitted):**
   A-Life is an offline, local, single-player sanctuary simulation with zero online matchmaking, cross-play, voice chat lobbies, cloud saves, telemetry servers, or user accounts.
2. **Display — HDR & HDR Calibration:**
   Bevy 0.20.1's `Hdr` camera component configures an intermediate floating-point render buffer for tonemapping/bloom, not OS HDR10/scRGB display output or EDID peak-luminance negotiation.
3. **Graphics — Upscalers (DLSS/FSR/XeSS/TSR), Frame Generation, Reflex/Anti-Lag 2, Render Scale / Dynamic Resolution, Ray Tracing / Path Tracing:**
   `wgpu` / Bevy 0.20.1 forward rendering in this repository does not expose vendor upscalers, frame generation, or ray tracing pipelines, and scaling the scene target independently breaks orthographic ray-to-ground picking coordinates.
4. **Graphics — Motion Blur, Depth of Field, Film Grain, Chromatic Aberration, Lens Flare, Bloom:**
   `bevy_post_process` is not included in the locked `Cargo.lock` dependency graph for `alife_game_app`; furthermore, orthographic diorama readability avoids lens flare, motion blur, and chromatic fringes. (Tactile `Vignette` is provided cleanly as a subtle edge-framing overlay.)
5. **Audio — Output Device Picker, Speaker Configuration, Voice Chat / Mic Input, Streamer Licensed Music Mode:**
   `bevy_audio` (`rodio::OutputStream::try_default()`) binds the OS default playback device only and has no audio input/voice chat or licensed third-party music tracks.
6. **Controls — ADS / Per-Zoom Sensitivity, Mouse Smoothing/Acceleration, Sprint/Crouch/ADS/Walk Toggles, Aim Assist, DualSense Adaptive Triggers, Gyro Aiming:**
   A-Life is an isometric/orbit sanctuary care game with no first-person/third-person shooter combat, sprinting, crouching, ADS aiming, or native HID DualSense trigger protocol.
7. **Gameplay — Difficulty, Combat FOV Degrees, Camera Shake, Head Bob, Damage Numbers/Hit Markers, Crosshair Customization, Language Selectors, Gore/Profanity/Phobia Filters:**
   A-Life has no combat damage, hit markers, weapon crosshairs, gore, or multi-language localization packs (English-only; `FOV` is replaced cleanly by `Camera Zoom Distance`).
8. **HUD & Accessibility — Ammo/Minimap/Quest Tracker/Kill Feed, Screen Reader TTS Synthesis, Dyslexia Font Swap, QTE Behavior, Invincibility/Infinite Stamina/Auto-Aim:**
   `accesskit` provides complete OS screen-reader tree exposure (no built-in OS TTS engine dependency is needed), and A-Life has no QTEs, combat health/stamina cheats, or minimap HUD clutter. (Directional Combat Radar is replaced cleanly by `Off-Screen Urgent Captions`.)

---

## 3. Required System Behaviors

1. **Plain-Text Versioned Config File:**
   Stored as pretty-printed JSON (`alife.player_settings.v1`, `schema_version: 1`) at `<launch_root>/config/player_settings.json` (or `<ui_settings_parent>/config/player_settings.json` when `--ui-settings` is supplied), completely separate from world save files. Writes use atomic temp-file replacement.
2. **Safe-Mode & Hardware Change Recovery:**
   - Missing or unreadable config recovers cleanly to hardware auto-detected defaults without crashing.
   - Invalid JSON or an unrecognized settings format falls back to defaults and surfaces a clear recovery notice banner in Settings.
   - Detected GPU adapter change triggers a fresh graphics preset auto-detection pass.
   - Missing saved monitor or out-of-range resolution resets safely to the detected primary monitor's native dimensions in `Borderless Windowed` mode.
3. **Dirty State & Unsaved Changes Guard:**
   Modifies a `draft` copy separate from `applied`. Attempting to exit `Screen::Settings` with pending unapplied changes opens the **"Apply Changes / Discard / Cancel"** prompt.
4. **Live Preview vs. Apply + 15-Second Revert Timer:**
   - Audio, KBM sensitivities/bindings, Controller sensitivities/deadzones/bindings, Gameplay, Interface/HUD/Subtitles, Accessibility, Brightness, and Safe Area preview immediately (`Discard` restores `applied` cleanly).
   - Display Mode, Monitor, Resolution, Refresh Rate, V-Sync, Graphics Preset, AA, Shadows, Anisotropic Filtering, AO, Fog, View Distance, Foliage, VFX, Water, Tonemapping, and World Scale Profile wait for **Apply**.
   - Display hardware changes trigger a live **15.0-second "Keep Changes?"** countdown that automatically restores the previous safe display mode on timeout and only commits the new display settings to disk after confirmation.
5. **Reset Controls:**
   Provides both **"Reset Tab to Defaults"** and **"Reset All Settings to Defaults"** behind confirmation modals.
6. **Input Navigation Parity:**
   Every tab, row, dropdown, toggle, slider, keybind/gamepad capture modal, footer control, and confirmation dialog is navigable via Mouse (click, drag slider, scroll wheel), Keyboard (`Q`/`E` tabs, `Arrows`/`WASD` navigate & adjust, `Tab` focus section, `Enter`/`Space` activate, `Esc` cancel/back), Gamepad (`LB`/`RB` tabs, `D-Pad`/`Left Stick` navigate & adjust, `A` activate, `B` back, `X` apply, `Y` reset tab), and AccessKit accessibility actions.
7. **Descriptions & Performance Impact Panel:**
   A dedicated right-hand (or bottom on compact viewports) inspector panel dynamically displays the focused/hovered setting's description, apply mode, `GPU / CPU / VRAM` performance impact badges, live visual calibration/preview swatches (Brightness 3-swatch chart, Colorblind 4-swatch palette, Subtitle preview), and hardware status.
