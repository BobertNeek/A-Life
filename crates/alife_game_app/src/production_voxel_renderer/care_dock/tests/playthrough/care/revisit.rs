//! After the offer, watch real choices, inspect the result, then try both
//! ways out of the Continue warning on this disposable save.
use super::*;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    Watch,
    Pause { offered: u64 },
    Inspect { offered: u64 },
    Menu { retry: bool },
    Browse,
    CardWarning,
    CardBack,
    ResumeMenu,
    Warning { retry: bool, hovered: bool },
    Loaded,
    Back,
}

fn is_shown(vis: &InheritedVisibility, computed: &ComputedNode, clip: Option<&bevy::ui::CalculatedClip>) -> bool {
    vis.get() && !computed.is_empty() && !clip.is_some_and(bevy::ui::CalculatedClip::is_fully_clipped)
}

fn visible_text(w: &mut World, matches: impl Fn(&str) -> bool) -> Option<String> {
    w.query::<(&Text, &InheritedVisibility, &ComputedNode, Option<&bevy::ui::CalculatedClip>)>()
        .iter(w)
        .find(|&(t, v, n, clip)| is_shown(v, n, clip) && matches(&t.0))
        .map(|(t, ..)| t.0.clone())
}

pub(super) fn visible(w: &mut World, matches: impl Fn(&str) -> bool) -> bool {
    visible_text(w, matches).is_some()
}

fn visible_texts(w: &mut World) -> Vec<String> {
    w.query::<(&Text, &InheritedVisibility, &ComputedNode, Option<&bevy::ui::CalculatedClip>)>()
        .iter(w)
        .filter(|&(t, v, n, clip)| is_shown(v, n, clip) && !t.0.trim().is_empty())
        .map(|(t, ..)| t.0.clone())
        .collect()
}

fn visible_button(w: &mut World, label: &str) -> Vec2 {
    let window = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap();
    let (scale, size) = (window.scale_factor(), window.size());
    let found = w
        .query::<(&Text, &ChildOf, &InheritedVisibility, &ComputedNode, Option<&bevy::ui::CalculatedClip>)>()
        .iter(w)
        .find_map(|(t, parent, v, n, clip)| {
            if !is_shown(v, n, clip) || t.0 != label {
                return None;
            }
            let button = parent.parent();
            let b_vis = w.get::<InheritedVisibility>(button)?;
            let b_node = w.get::<ComputedNode>(button)?;
            if !is_shown(b_vis, b_node, w.get::<bevy::ui::CalculatedClip>(button)) {
                return None;
            }
            let at = w.get::<bevy::ui::UiGlobalTransform>(button)?.affine().transform_point2(Vec2::ZERO) / scale;
            let half = b_node.size() * (0.5 / scale);
            ((at - half).cmpge(Vec2::ZERO).all() && (at + half).cmple(size).all()).then_some(at)
        });
    found.unwrap_or_else(|| {
        let shown = visible_texts(w);
        panic!("no visibly laid-out button labeled {label:?}; visible texts: {shown:?}");
    })
}

fn save_diag(path: &Path) -> String {
    let mut parts = path.components().rev().filter_map(|c| match c {
        std::path::Component::Normal(name) => Some(name.to_string_lossy()),
        _ => None,
    });
    let label = match (parts.next(), parts.next()) {
        (Some(file), Some(dir)) => format!("{dir}/{file}"),
        (Some(file), None) => file.into_owned(),
        _ => return "<empty>".into(),
    };
    match PortableSaveFile::from_json_file(path) {
        Ok(f) => format!(
            "{label} (seed={} tick={} creatures={})",
            f.deterministic_seed,
            f.world.tick.raw(),
            f.creatures.len()
        ),
        Err(err) => format!("{label} (unreadable: {err})"),
    }
}

// Fieldglass saw a single remaining portion before the island resumed.
// Independently check any surviving physical record of that bite. The animal
// selected for the offer need not have been the one who ate it.
fn pear_eater(w: &World, gift: WorldEntityId, offered: u64) -> Option<&str> {
    let rt = runtime(w);
    let eaten = rt.sealed_patches().iter().chain(rt.last_sealed_patches()).find(|p| {
        let outcome = p.outcome();
        p.header().world_tick.raw() >= offered
            && outcome.outcome_tick <= scene(w).tick()
            && outcome.joint.as_ref().is_some_and(|joint| {
                joint.channel_outcomes.iter().any(|c| {
                    c.physical.target_entity == Some(gift)
                        && c.physical.contact == alife_core::PhysicalContactKind::Consumed
                        && c.execution_evidence.is_some_and(|e| {
                            e.succeeded
                                && e.primitive == alife_world::HeadlessActionIds::EAT
                                && e.command_target == Some(gift)
                        })
                })
            })
    })?;
    let record = scene(w).organism_registry().get(eaten.header().organism_id)?;
    if !record.lifecycle().is_alive() {
        return None;
    }
    let body = scene(w).entity(record.world_entity_id())?;
    eprintln!("single pear bite recorded for {:?} at {:?}", body.id, eaten.outcome().outcome_tick);
    Some(&body.label)
}

fn saved(w: &World) -> String {
    std::fs::read_to_string(w.resource::<Run>().folder.join("state.json")).unwrap()
}

impl Walk {
    pub(super) fn revisit(&mut self, step: Step, w: &mut World, c: &mut Controls, tick: u64) -> Stage {
        use Step::*;
        let wait = self.stage;
        let pear = self.fruit.unwrap();
        let next = match step {
            Watch => {
                c.button = None;
                // Two seconds of ordinary simulation. Do not force a choice,
                // move an animal or require that anyone eat the pear.
                if tick < self.entered + 40 {
                    return wait;
                }
                assert!(!paused(w));
                authority(w);
                assert_eq!(w.resource::<State>().last_gift, Some(pear));
                assert!(!visible(w, |s| s.starts_with("Lantern pear") && s.contains("Resume to watch")));
                shot(w, "26-watch");
                c.click(button(w, "Pause"));
                Pause { offered: self.entered }
            }
            Pause { offered } => {
                c.button = None;
                if !paused(w) || self.frames < 2 {
                    return wait;
                }
                c.tap(KeyCode::KeyZ);
                Inspect { offered }
            }
            Inspect { offered } => {
                assert!(paused(w) && tick == self.entered);
                if self.frames < 4 {
                    return wait;
                }
                let object = scene(w).entity(pear).expect("the exact harvested pear");
                let food = scene(w).island_food(pear).expect("recoverable pear receipt");
                let (left, carrier, gone) = (food.bites_left, object.carried_by, object.consumed);
                eprintln!("watched harvest {pear:?} tick={tick} stage={:?} bites_left={left} carrier={carrier:?} consumed={gone}", food.stage);
                if left == 0 {
                    assert!(gone);
                    let caption = visible_text(w, |s| s.starts_with("Food eaten.")).expect("Fieldglass meal result");
                    eprintln!("Inspected harvest: {caption}");
                    if let Some(name) = pear_eater(w, pear, offered) {
                        assert_eq!(caption, format!("Food eaten. {name} took the last bite here."));
                    }
                } else if gone {
                    assert!(visible(w, |s| s.starts_with("Food gone.")));
                } else {
                    assert_eq!(left, 1);
                    let loose = carrier.is_none() && food.stage == alife_world::FoodStage::Fresh;
                    assert!(visible(w, |s| s.contains("1 bite left")));
                    if loose {
                        assert!(visible(w, |s| s.contains("Right-click to pick up") && s.contains("satchel")));
                    }
                    assert!(!visible(w, |s| s.starts_with("Food eaten.") || s.contains("bite of your food")));
                }
                shot(w, "26a-harvest");
                c.tap(KeyCode::Escape);
                Menu { retry: false }
            }
            Menu { retry } => {
                c.button = None;
                // Cancel at the original size. Return to the same save and use
                // the actual Load button at the compact reading size.
                if retry && self.frames == 2 {
                    self.camera.display_scale = navigate::set_display_scale(w, Some(3.));
                    c.at = Vec2::new(320., 180.);
                }
                if self.frames < 8 || !visible(w, |s| s == "Reload last save") {
                    return wait;
                }
                assert!(menu::is_open(w.resource::<menu::MenuState>()) && paused(w));
                assert_eq!(tick, self.entered);
                assert!(scene(w).island_dressing_state().unwrap().satchel.is_empty());
                assert_eq!(w.resource::<State>().last_gift, Some(pear));
                if retry {
                    c.click(visible_button(w, "Worlds"));
                    Browse
                } else {
                    c.click(visible_button(w, "Continue"));
                    Warning { retry, hovered: false }
                }
            }
            Browse | CardBack => {
                c.button = None;
                assert!(paused(w) && tick == self.entered);
                assert_eq!(w.resource::<State>().last_gift, Some(pear));
                if self.frames < 5 || !visible(w, |s| s.starts_with("Current Island\nDay ")) {
                    assert!(self.frames < 400, "no current world on shelf: {:?}", visible_texts(w));
                    return wait;
                }
                let back = visible_button(w, "Back");
                let load = visible_button(w, "Load");
                assert!(load.y < back.y);
                assert!(!visible(w, |s| s == "Delete"), "current island offered for deletion");
                if step == Browse {
                    shot(w, "27a-worlds-compact");
                    c.click(load);
                    CardWarning
                } else {
                    c.click(back);
                    ResumeMenu
                }
            }
            CardWarning => {
                c.button = None;
                if self.frames < 4 {
                    return wait;
                }
                let target = w
                    .resource::<menu::MenuState>()
                    .slot_to_load
                    .as_ref()
                    .expect("clicking a World must open its own confirmation");
                let ux = w.resource::<Fvr05ProductionUxStateResource>();
                assert_eq!(target.path, Path::new(&ux.settings.runtime_save_path));
                assert!(visible(w, |s| s.starts_with("Load Current Island?") && s.contains(&format!("Seed {SEED}"))));
                assert!(paused(w) && tick == self.entered);
                c.click(visible_button(w, "Cancel"));
                CardBack
            }
            ResumeMenu => {
                c.button = None;
                if self.frames < 5 || !visible(w, |s| s == "Reload last save") {
                    return wait;
                }
                assert!(paused(w) && tick == self.entered);
                assert_eq!(w.resource::<State>().last_gift, Some(pear));
                c.click(visible_button(w, "Continue"));
                Warning { retry: true, hovered: false }
            }
            Warning { retry, hovered } => {
                c.button = None;
                assert!(paused(w) && tick == self.entered);
                if let Some(err) = w.resource::<Fvr05ProductionUxStateResource>().last_error.clone() {
                    let shown = visible_texts(w);
                    panic!("Continue failed before warning (retry={retry}): {err}; visible texts: {shown:?}");
                }
                if let Some(recovery) = visible_text(w, |s| s.starts_with("Couldn’t open ")) {
                    let shown = visible_texts(w);
                    panic!(
                        "Continue opened recovery instead of warning (retry={retry}): {recovery:?}; visible texts: {shown:?}"
                    );
                }
                if !hovered && self.frames < 3 {
                    return wait;
                }
                let Some(caption) = visible_text(w, |s| s.contains("Unsaved changes will be lost.")) else {
                    return wait;
                };
                let expected: serde_json::Value = serde_json::from_str(&saved(w)).unwrap();
                let expected_tick = expected["tick"].as_u64().expect("saved state.json tick");
                let expected_population = expected["organisms"].as_array().expect("saved residents").len();
                let line = format!("Day 1 · {expected_population} creatures\nSeed {SEED}\nTick {expected_tick}\n");
                if !caption.contains(&line) {
                    let selected_diag = w
                        .resource::<menu::MenuState>()
                        .slot_to_load
                        .as_ref()
                        .map_or_else(|| "none".into(), |s| save_diag(&s.path));
                    let ux = w.resource::<Fvr05ProductionUxStateResource>();
                    let runtime_diag = save_diag(Path::new(&ux.settings.runtime_save_path));
                    let last_action = ux.last_action.clone();
                    let shown = visible_texts(w);
                    panic!(
                        "Continue warning mismatch (retry={retry}): expected {line:?} in caption {caption:?}; \
                         live_tick={tick}, state_tick={expected_tick}, selected={selected_diag}, \
                         runtime_save={runtime_diag}, last_action={last_action:?}, visible_texts={shown:?}"
                    );
                }
                assert_ne!(
                    expected_tick, tick,
                    "saved tick {expected_tick} unexpectedly matched live tick {tick}; caption={caption:?}"
                );
                let label = if retry { "Load" } else { "Cancel" };
                let at = visible_button(w, label);
                // A destructive button deliberately needs a hover with the
                // button released before a fresh press is allowed.
                if !hovered || c.at != at {
                    c.at = at;
                    return Stage::Revisit(Warning { retry, hovered: true });
                }
                if retry {
                    assert_eq!(
                        w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size(),
                        Vec2::new(640., 360.)
                    );
                    assert!(visible_button(w, "Cancel").y < at.y);
                    shot(w, "27b-continue-compact");
                } else {
                    shot(w, "27-continue");
                }
                c.click(at);
                if retry {
                    Loaded
                } else {
                    Menu { retry: true }
                }
            }
            Loaded => {
                c.button = None;
                let ux = w.resource::<Fvr05ProductionUxStateResource>();
                assert!(ux.last_error.is_none(), "Continue failed: {:?}", ux.last_error);
                if !ux.last_action.starts_with("Loaded authoritative production runtime") || self.frames < 3 {
                    return wait;
                }
                assert!(paused(w));
                assert_eq!(saved(w), serde_json::to_string_pretty(&checkpoint(w)).unwrap());
                assert_eq!(w.resource::<State>().last_gift, None, "old offer survived an explicit reload");
                navigate::set_display_scale(w, self.camera.display_scale);
                c.tap(KeyCode::Escape);
                Back
            }
            Back => {
                if menu::captures_input_state(w.resource::<menu::MenuState>()) || self.frames < 4 {
                    return wait;
                }
                assert!(paused(w));
                let state = checkpoint(w);
                assert_eq!(serde_json::to_string_pretty(&state).unwrap(), saved(w));
                assert!(scene(w).island_dressing_state().unwrap().satchel.contains_key(&pear.raw()));
                if w.contains_resource::<WorkshopCard>() {
                    let path = w.resource::<Run>().folder.join("fired-resident.json");
                    let pair = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
                    let child = fired_resident(&scene(w).organism_entity_ids(), pair).unwrap();
                    assert_eq!(scene(w).entity(pair.1).unwrap().label, workshop::NEWBORN_NAME);
                    workshop::verify_rendered_card(w, child);
                }
                assert!(w.query_filtered::<Entity, With<live_care_feedback::CareCue>>().iter(w).next().is_none());
                authority(w);
                eprintln!("mouse Continue cancel preserved offer, confirmed reload matched {state}");
                shot(w, "28-reopened");
                return Stage::Navigate(navigate::Step::Ground);
            }
        };
        Stage::Revisit(next)
    }
}

#[test]
fn visible_queries_ignore_display_none_and_hidden_screens_and_pick_confirm_load_button() {
    let mut app = crate::production_voxel_renderer::care_dock::tests::layout_app(Vec2::new(1280.0, 720.0));
    app.add_systems(PostUpdate, bevy::ui::update::update_clipping_system.after(bevy::ui::ui_layout_system));

    let spawn_screen = |w: &mut World, left: f32, top: f32, display: Display, heading: Option<&str>| {
        let (mut heading_id, mut button_id) = (None, Entity::PLACEHOLDER);
        let root = w
            .spawn((
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Px(left),
                    top: Val::Px(top),
                    width: Val::Px(260.0),
                    height: Val::Px(180.0),
                    display,
                    flex_direction: FlexDirection::Column,
                    ..default()
                },
                InheritedVisibility::VISIBLE,
            ))
            .with_children(|root| {
                if let Some(text) = heading {
                    heading_id = Some(
                        root.spawn((
                            Text::new(text),
                            Node { width: Val::Px(220.0), height: Val::Px(48.0), ..default() },
                            InheritedVisibility::VISIBLE,
                        ))
                        .id(),
                    );
                }
                button_id = root
                    .spawn((
                        Node { width: Val::Px(200.0), height: Val::Px(46.0), ..default() },
                        InheritedVisibility::VISIBLE,
                    ))
                    .with_children(|btn| {
                        btn.spawn((
                            Text::new("Load"),
                            Node { width: Val::Px(120.0), height: Val::Px(24.0), ..default() },
                            InheritedVisibility::VISIBLE,
                        ));
                    })
                    .id();
            })
            .id();
        (root, heading_id, button_id)
    };
    let center = |w: &World, entity: Entity| {
        w.get::<bevy::ui::UiGlobalTransform>(entity).unwrap().affine().transform_point2(Vec2::ZERO)
    };

    let w = app.world_mut();
    let (main_root, _, main_load_button) = spawn_screen(w, 80.0, 80.0, Display::Flex, None);
    let (confirm_root, confirm_heading, confirm_load_button) =
        spawn_screen(w, 520.0, 260.0, Display::None, Some("Load the current Island?\nUnsaved changes will be lost."));
    let confirm_heading = confirm_heading.unwrap();
    w.spawn((
        Text::new("Hidden via visibility"),
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(20.0),
            top: Val::Px(20.0),
            width: Val::Px(180.0),
            height: Val::Px(24.0),
            ..default()
        },
        InheritedVisibility::HIDDEN,
    ));

    app.update();
    let w = app.world_mut();
    assert!(w.get::<bevy::ui::CalculatedClip>(confirm_heading).is_some_and(bevy::ui::CalculatedClip::is_fully_clipped));
    assert!(!visible(w, |s| s.contains("Unsaved changes will be lost.")));
    assert_eq!(visible_text(w, |s| s.contains("Unsaved changes will be lost.")), None);
    assert!(!visible(w, |s| s == "Hidden via visibility"));
    assert_eq!(visible_texts(w), vec!["Load"]);
    let main_at = visible_button(w, "Load");
    assert!((main_at - center(w, main_load_button)).length() < 1.0);

    w.get_mut::<Node>(main_root).unwrap().display = Display::None;
    w.get_mut::<Node>(confirm_root).unwrap().display = Display::Flex;
    let updated_heading =
        format!("Load Current Island?\nDay 1 · 5 creatures\nSeed {SEED}\nTick 1547\nUnsaved changes will be lost.");
    w.get_mut::<Text>(confirm_heading).unwrap().0 = updated_heading.clone();
    app.update();

    let w = app.world_mut();
    assert!(w
        .get::<bevy::ui::CalculatedClip>(main_load_button)
        .is_some_and(bevy::ui::CalculatedClip::is_fully_clipped));
    let laid_out = w.get::<ComputedNode>(confirm_heading).unwrap();
    assert!(!laid_out.is_empty());
    assert!(is_shown(&InheritedVisibility::VISIBLE, laid_out, None));
    assert!(!is_shown(&InheritedVisibility::HIDDEN, laid_out, None));
    assert!(!is_shown(&InheritedVisibility::VISIBLE, laid_out, Some(&bevy::ui::CalculatedClip::FullyClipped)));

    let heading = visible_text(w, |s| s.contains("Unsaved changes will be lost.")).unwrap();
    assert!(heading.contains(&format!("Day 1 · 5 creatures\nSeed {SEED}\nTick 1547\n")));
    let shown = visible_texts(w);
    assert_eq!(shown.len(), 2);
    assert!(shown.contains(&updated_heading) && shown.iter().any(|s| s == "Load"));
    let confirm_at = visible_button(w, "Load");
    assert!((confirm_at - center(w, confirm_load_button)).length() < 1.0);
    assert!((confirm_at - main_at).length() > 100.0);
}
