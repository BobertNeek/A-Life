//! Silent mouse walkthrough of the sanctuary, using the real widget bounds.
use super::*;
use crate::player_settings::SettingsTab;

#[test]
#[ignore = "Run alone with a fresh QUALIA_CARE_RUN on the guarded GPU."]
fn menu_playthrough() {
    run_walkthrough(visit);
}

fn target(w: &mut World, label: &str) -> Vec2 {
    let scale = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().scale_factor();
    let center = w
        .query::<(&Text, &ComputedNode, &bevy::ui::UiGlobalTransform, &InheritedVisibility)>()
        .iter(w)
        .find_map(|(t, n, tr, vis)| {
            (t.as_str() == label && vis.get() && n.size().min_element() > 0.).then_some(tr.translation / scale)
        });
    center.unwrap_or_else(|| panic!("Missing visible control {label}"))
}

fn visit(w: &mut World, mut clock: Local<u32>) {
    if !w.get_resource::<island::IslandAssets>().is_some_and(|a| a.spawned)
        || w.query_filtered::<&Name, With<ImageNode>>().iter(w).any(|n| n.as_str() == "First light")
    {
        return;
    }
    *clock += 1;
    let Some(frame) = clock.checked_sub(12) else { return };
    w.resource_mut::<Controls>().button = None;
    // Exercise the actual track and footer hit areas. Always use an
    // isolated profile: applying here must never touch a player's audio.
    if (28..46).contains(&frame) {
        let settings = |w: &World| w.resource::<settings_runtime::PlayerSettingsState>().draft.audio.master_volume;
        match frame {
            28 | 30 => {
                let scale = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().scale_factor();
                let (_, tr) = w
                    .query::<(&bevy::a11y::AccessibilityNode, &bevy::ui::UiGlobalTransform)>()
                    .iter(w)
                    .find(|(n, _)| {
                        n.role() == accesskit::Role::Slider && !n.is_hidden() && n.label() == Some("Master Volume")
                    })
                    .unwrap();
                let at = tr.translation / scale;
                let mut controls = w.resource_mut::<Controls>();
                controls.at = at;
                if frame == 30 {
                    controls.click(at);
                }
            }
            34 => {
                assert_eq!(settings(w), 50);
                shot(w, "volume");
            }
            36 | 38 => {
                let pos = target(w, "Apply*");
                let mut controls = w.resource_mut::<Controls>();
                controls.at = pos;
                if frame == 38 {
                    controls.click(pos);
                }
            }
            43 => {
                let state = w.resource::<settings_runtime::PlayerSettingsState>();
                assert_eq!(state.applied.audio.master_volume, 50);
                let saved = crate::player_settings::PlayerSettings::load_or_recover(
                    &state.path,
                    state.adapter_name.as_deref(),
                    state.backend_api.as_deref(),
                    None,
                    state.default_profile,
                )
                .0;
                assert_eq!(saved.audio.master_volume, 50);
            }
            _ => {}
        }
        return;
    }
    let frame = if frame >= 46 { frame - 18 } else { frame };
    // The Controls list extends far beyond its viewport. Verify dragging the
    // thumb, releasing it and switching to a fresh tab.
    if (37..49).contains(&frame) {
        match frame {
            37 | 39 => {
                let scale = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().scale_factor();
                let (_, _, tr) = w
                    .query::<(&Name, &ComputedNode, &bevy::ui::UiGlobalTransform)>()
                    .iter(w)
                    .find(|(name, n, _)| name.as_str() == "Settings scrollbar" && n.size().y > 0.)
                    .expect("Controls scrollbar");
                let at = tr.translation / scale;
                let mut controls = w.resource_mut::<Controls>();
                controls.at = at;
                if frame == 39 {
                    controls.click(at);
                }
            }
            40..=42 => {
                let mut controls = w.resource_mut::<Controls>();
                controls.at.y += 36.;
                controls.button = Some(MouseButton::Left);
            }
            46 => {
                assert!(w.resource::<menu::settings_ui::SettingsUiState>().scroll_y > 90.);
                shot(w, "bindings");
            }
            _ => {}
        }
        return;
    }
    let frame = if frame >= 49 { frame - 12 } else { frame };
    let phase = frame / 9;
    let click = match phase {
        0 => "Settings",
        1..=7 => SettingsTab::ALL[phase as usize].label(),
        8 => "Back",
        9 => "Worlds",
        10 | 12 | 14 | 16 | 18 => "",
        11 => "New",
        13 => "Speed",
        15 => "Photos",
        17 => "Garden",
        19 => "Quit…",
        20 => "Cancel",
        22 => "Play",
        _ => "",
    };
    match frame % 9 {
        0 if phase <= 23 => {
            let name = match phase {
                0 => "sanctuary",
                1..=8 => {
                    assert!(menu::settings_open(w.resource::<menu::MenuState>()));
                    let tab = SettingsTab::ALL[phase as usize - 1];
                    let ui = w.resource::<menu::settings_ui::SettingsUiState>();
                    assert_eq!(ui.tab, tab);
                    assert_eq!(ui.scroll_y, 0.);
                    tab.label()
                }
                10 => "worlds",
                12 => "new",
                14 => "speed",
                16 => "photos",
                18 => "garden",
                20 => "quit",
                21 | 23 => {
                    assert!(!menu::is_open(w.resource::<menu::MenuState>()));
                    if phase == 21 {
                        "cancelled"
                    } else {
                        "island"
                    }
                }
                _ => return,
            };
            shot(w, name);
        }
        2 if !click.is_empty() => {
            let at = target(w, click);
            w.resource_mut::<Controls>().at = at;
        }
        4 if !click.is_empty() => {
            let at = target(w, click);
            w.resource_mut::<Controls>().click(at);
        }
        4 if phase < 20 || phase == 21 => w.resource_mut::<Controls>().tap(KeyCode::Escape),
        _ => {}
    }
    if phase >= 25 && w.resource::<Run>().captures.iter().all(|path| path.is_file()) {
        w.resource::<Finished>().0.store(true, Ordering::Relaxed);
        w.write_message(AppExit::Success);
    }
    assert!(phase < 40, "captures timed out");
}
