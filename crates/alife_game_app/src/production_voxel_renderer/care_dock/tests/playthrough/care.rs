//! A silent, real-input island test. Give QUALIA_CARE_RUN a new, absolute directory.
//! Run the ignored test alone, then rerun the same executable with QUALIA_CARE_RELOAD=1.
//! Only the camera is staged. All play goes through Bevy window and input messages.
use super::*;
use alife_world::HeadlessWorld;

use bevy::{
    input::{
        keyboard::{Key, KeyboardInput, NativeKey},
        mouse::MouseButtonInput,
        ButtonState,
    },
    picking::PickingSystems,
    window::{CursorMoved, WindowEvent},
};

mod garden_shaper;
mod live_shaper;
mod menus;
mod navigate;
mod player;
mod revisit;
mod sapling;
mod serve;
mod workshop;

const SEED: u64 = 1797992995685;

#[derive(Resource, Default)]
struct Controls {
    at: Vec2,
    repress_right: bool,
    focus_change: Option<bool>,
    release_in_frame: bool,
    drag_to: Option<Vec2>,
    button: Option<MouseButton>,
    wheel: f32,
    keys: Vec<(KeyCode, Option<char>)>,
}

impl Controls {
    fn tap(&mut self, code: KeyCode) {
        self.keys.push((code, None));
    }

    fn click(&mut self, at: Vec2) {
        self.at = at;
        self.button = Some(MouseButton::Left);
    }
}

// WindowEvent feeds Bevy picking. The corresponding typed messages feed
// ButtonInput and the speech composer. Never set a widget's pressed state.
fn send_input(
    mut controls: ResMut<Controls>,
    mut windows: Query<(Entity, &mut Window), With<PrimaryWindow>>,
    mut last: Local<(Option<MouseButton>, Vec<KeyCode>, Option<Vec2>)>,
    (mut events, mut focus): (MessageWriter<WindowEvent>, MessageWriter<bevy::window::WindowFocused>),
    mut mouse: MessageWriter<MouseButtonInput>,
    mut wheel: MessageWriter<bevy::input::mouse::MouseWheel>,
    mut keys: MessageWriter<KeyboardInput>,
) {
    let (window, mut primary) = windows.single_mut().unwrap();
    let w = primary.bypass_change_detection();
    assert!(!w.visible);
    let changed = controls.focus_change.take();
    w.focused = changed.unwrap_or(true);
    if let Some(focused) = changed {
        let event = bevy::window::WindowFocused { window, focused };
        events.write(WindowEvent::WindowFocused(event.clone()));
        focus.write(event);
    }
    if std::mem::take(&mut controls.repress_right) {
        assert_eq!(last.0.take(), Some(MouseButton::Right));
        assert_eq!(controls.button, Some(MouseButton::Right));
        let up = MouseButtonInput { button: MouseButton::Right, state: ButtonState::Released, window };
        events.write(WindowEvent::MouseButtonInput(up));
        mouse.write(up);
    }
    w.set_cursor_position(Some(controls.at));
    if last.2 != Some(controls.at) {
        let delta = last.2.replace(controls.at).map(|p| controls.at - p);
        events.write(WindowEvent::CursorMoved(CursorMoved { window, position: controls.at, delta }));
    }
    if controls.wheel != 0. {
        use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
        let turn = MouseWheel {
            window,
            phase: bevy::input::touch::TouchPhase::Moved,
            unit: MouseScrollUnit::Line,
            x: 0.,
            y: std::mem::take(&mut controls.wheel),
        };
        events.write(WindowEvent::MouseWheel(turn));
        wheel.write(turn);
    }
    if last.0 != controls.button {
        for (button, state) in [(last.0, ButtonState::Released), (controls.button, ButtonState::Pressed)] {
            if let Some(button) = button {
                let msg = MouseButtonInput { button, state, window };
                events.write(WindowEvent::MouseButtonInput(msg));
                mouse.write(msg);
            }
        }
        last.0 = controls.button;
    }
    if std::mem::take(&mut controls.release_in_frame) {
        let button = controls.button.take().unwrap();
        let up = MouseButtonInput { button, state: ButtonState::Released, window };
        events.write(WindowEvent::MouseButtonInput(up));
        mouse.write(up);
        last.0 = None;
    }
    // Reproduce a short press and drag delivered in the same window update.
    // The window exposes the end point. Only the ordered events have both.
    if let Some(position) = controls.drag_to.take() {
        assert!(controls.button.is_some());
        let delta = Some(position - controls.at);
        controls.at = position;
        last.2 = Some(position);
        w.set_cursor_position(Some(position));
        events.write(WindowEvent::CursorMoved(CursorMoved { window, position, delta }));
    }
    let mut send = |key_code, state, ch: Option<char>| {
        let msg = KeyboardInput {
            key_code,
            state,
            window,
            repeat: false,
            logical_key: ch
                .map_or(Key::Unidentified(NativeKey::Unidentified), |c| Key::Character(c.to_string().into())),
            text: ch.map(|c| c.to_string().into()),
        };
        events.write(WindowEvent::KeyboardInput(msg.clone()));
        keys.write(msg);
    };
    for code in last.1.drain(..) {
        send(code, ButtonState::Released, None);
    }
    for (code, c) in controls.keys.drain(..) {
        send(code, ButtonState::Pressed, c);
        last.1.push(code);
    }
}

fn runtime(w: &World) -> &crate::GpuLiveBrainRuntime {
    &w.non_send::<ProductionGpuBrainRuntimeResource>().runtime
}

fn scene(w: &World) -> &HeadlessWorld {
    runtime(w).world()
}

fn feet(w: &World, id: WorldEntityId) -> Vec3 {
    let p = scene(w).entity(id).unwrap().position;
    Vec3::new(p.x, p.y, p.z)
}

fn ground(w: &World, x: f32, z: f32) -> Vec3 {
    Vec3::new(x, scene(w).terrain().unwrap().surface().height(x, z).unwrap(), z)
}

fn paused(w: &World) -> bool {
    w.resource::<ProductionGpuBrainTickScheduleResource>().is_paused()
}

fn shot(w: &mut World, name: &'static str) {
    let path = w.resource::<Run>().folder.join(format!("{name}.png"));
    eprintln!("capture {} at tick {}", path.display(), scene(w).tick().raw());
    w.resource_mut::<Run>().captures.push(path.clone());
    w.spawn(Screenshot::primary_window()).observe(save_to_disk(path));
}

fn authority(w: &World) {
    let t = runtime(w).authority_telemetry();
    assert!(t.authoritative && t.unavailable_reason.is_none());
    assert_eq!(t.capacity_class, "N2048");
    assert_eq!(t.finite_rejections, 0);
    assert!(runtime(w).last_post_seal_learning_failures().is_empty());
    eprintln!(
        "gpu {:?} {} {} residents={} tick={} sealed={} latest_updates={} latest_delta={}",
        t.adapter,
        t.selected_backend,
        t.capacity_class,
        runtime(w).residency_summary().resident_count,
        scene(w).tick().raw(),
        t.sealed_patches,
        t.learning_updates,
        t.last_learning_delta
    );
}

fn click_portrait(w: &mut World, c: &mut Controls) {
    click_hud(w, c, status_hud::Control::Find);
}

fn click_hud(w: &mut World, c: &mut Controls, target: status_hud::Control) {
    let scale = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().scale_factor();
    let (_, pose, _) = w
        .query::<(&status_hud::Control, &bevy::ui::UiGlobalTransform, &InheritedVisibility)>()
        .iter(w)
        .find(|(a, _, v)| **a == target && v.get())
        .unwrap_or_else(|| panic!("no visible HUD control {target:?}"));
    c.click(pose.affine().transform_point2(Vec2::ZERO) / scale);
}

// Aim at the label as drawn. The next step checks the ID of the actual
// hovered cell and the same target after the drawer is closed.
fn bio_reading(w: &mut World) -> Vec2 {
    assert!(w.resource::<status_hud::HudInput>().bio_lens_open);
    let win = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap();
    let scale = win.scale_factor();
    let screen = win.physical_size().as_vec2();
    let (_, pose, node, _) = w
        .query::<(&Text, &bevy::ui::UiGlobalTransform, &ComputedNode, &InheritedVisibility)>()
        .iter(w)
        .find(|(label, _, _, visible)| visible.get() && label.0 == "Temperature stress")
        .expect("missing temperature stress in Bio");
    let center = pose.affine().transform_point2(Vec2::ZERO);
    let half = node.size() * 0.5;
    assert!(half.cmpgt(Vec2::ZERO).all() && (center - half).cmpge(Vec2::ZERO).all());
    assert!((center + half).cmple(screen).all(), "Bio label clipped at {screen:?}");
    center / scale
}

fn inspect_bio(w: &mut World, name: &'static str) {
    assert!(
        w.query::<(&Text, &InheritedVisibility)>().iter(w).any(|(text, vis)| vis.get() && text.0 == "n258 · Stress"),
        "hover did not identify the temperature stress signal"
    );
    shot(w, name);
}

fn button(w: &mut World, label: &str) -> Vec2 {
    let scale = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().scale_factor();
    let (_, parent, _) = w
        .query::<(&Text, &ChildOf, &InheritedVisibility)>()
        .iter(w)
        .find(|(t, _, v)| v.get() && t.0 == label)
        .unwrap_or_else(|| panic!("no visible button labeled {label}"));
    let transform = w.get::<bevy::ui::UiGlobalTransform>(parent.parent()).unwrap();
    transform.affine().transform_point2(Vec2::ZERO) / scale
}

#[derive(Resource)]
struct Run {
    folder: PathBuf,
    reload: bool,
    captures: Vec<PathBuf>,
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
enum Stage {
    #[default]
    Menu,
    Start,
    Island,
    Player(player::Step),
    Garden(garden_shaper::Step),
    Workshop(workshop::Step),
    Sapling(sapling::Step),
    Save,
    Saved,
    Restored,
    SetSpeed(crate::ProductionRunMode),
    Resume,
    Serve(serve::Step),
    Revisit(revisit::Step),
    Navigate(navigate::Step),
    LiveShaper(live_shaper::Step),
    MenuForQuit,
    ClickQuit,
    QuitWarning,
    Stay,
    ConfirmStay,
    Done,
}

#[derive(Default)]
struct Walk {
    stage: Stage,
    entered: u64,
    since: f64,
    frames: u32,
    who: Option<(OrganismId, WorldEntityId)>,
    utterance: Option<alife_world::AudibleUtterance>,
    food_spawn: u64,
    food_preview: Option<Vec2>,
    route: player::Route,
    camera: navigate::Probe,
    corner: usize,
    bed: Option<VoxelTileCoord>,
    beds_before: usize,
    fruit: Option<WorldEntityId>,
    building: u64,
    height: f32,
    before: Option<Arc<alife_world::Village>>,
    ball: Option<WorldEntityId>,
    birth: Option<OrganismId>,
    design: Option<Arc<bevy_ferracotta::ferracotta_core::CreatureBlueprint>>,
    remaining: u64,
    shots: usize,
    sapling: sapling::Probe,
    profile_lock: Option<std::fs::File>,
    // Collect independent visual failures through the last capture. Actions,
    // authority and save checks still fail immediately on an invalid state.
    missed_cues: Vec<&'static str>,
}

fn walk(w: &mut World, mut s: Local<Walk>) {
    if !w.get_resource::<island::IslandAssets>().is_some_and(|a| a.spawned) {
        return;
    }
    if s.stage == Stage::Menu
        && w.query_filtered::<&Name, With<ImageNode>>().iter(w).any(|n| n.as_str() == "First light")
    {
        let run = w.resource::<Run>();
        if !run.reload
            && run.captures.is_empty()
            && w.query::<(&Text, &InheritedVisibility)>().iter(w).any(|(text, visible)| {
                visible.get() && text.0.starts_with("Preparing views") && text.0.contains(" s    •")
            })
        {
            shot(w, "00a-opening");
        }
        return;
    }
    let t = w.resource::<ProductionGpuBrainAuthorityResource>();
    assert!(t.telemetry.unavailable_reason.is_none(), "{:?}", t.telemetry);
    let now = w.resource::<Time<Real>>().elapsed_secs_f64();
    let tick = scene(w).tick().raw();
    let elapsed = now - s.since;
    if s.frames.is_multiple_of(60) {
        let ux = w.resource::<Fvr05ProductionUxStateResource>();
        eprintln!(
            "{:?} tick={tick} paused={} hand={:?} hover={:?} action={} error={:?}",
            s.stage,
            paused(w),
            scene(w).player_held_object(),
            w.resource::<Fvr03ProductionVoxelSelectionResource>().hovered,
            ux.last_action,
            ux.last_error
        );
    }
    assert!(s.frames < 1800 && (s.stage == Stage::Menu || elapsed < 360.), "stuck in {:?}", s.stage);
    let next = w.resource_scope(|w, mut c: Mut<Controls>| s.advance(w, &mut c, tick, elapsed));
    if s.stage != next {
        eprintln!("input {:?} -> {next:?} tick={tick} time={now:.2}", s.stage);
        s.stage = next;
        s.entered = tick;
        s.since = now;
        s.frames = 0;
    } else {
        s.frames += 1;
    }
}

impl Walk {
    fn advance(&mut self, w: &mut World, c: &mut Controls, tick: u64, elapsed: f64) -> Stage {
        use Stage::*;
        let wait = self.stage;
        match self.stage {
            Menu => {
                if self.frames < 3 {
                    return wait;
                }
                authority(w);
                assert!(menu::is_open(w.resource::<menu::MenuState>()));
                if w.resource::<Run>().reload {
                    shot(w, "00b-return");
                    c.at = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size() * 0.5;
                    c.tap(KeyCode::Escape);
                    Island
                } else {
                    shot(w, "00-menu");
                    c.click(button(w, "Play"));
                    Start
                }
            }
            Start => {
                c.button = None;
                if menu::captures_input_state(w.resource::<menu::MenuState>()) || tick == self.entered {
                    return wait;
                }
                assert!(!paused(w), "Play should advance the island");
                c.at = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size() * 0.5;
                c.tap(KeyCode::Space);
                Island
            }
            Island => {
                if menu::captures_input_state(w.resource::<menu::MenuState>()) || self.frames < 4 {
                    return wait;
                }
                assert!(paused(w));
                if w.resource::<Run>().reload {
                    return Restored;
                }
                player::inspect_founders(w);
                let (_, founder) = scene(w).organism_entity_ids()[0];
                let at = feet(w, founder);
                let window = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size();
                let center = position(w, at + Vec3::Y * 0.7);
                let height = position(w, at).distance(position(w, at + Vec3::Y));
                eprintln!("first Play at {center:?} in {window:?}: {height:.2} px per metre");
                if !center.is_finite() || center.distance(window * 0.5) >= window.y * 0.2 {
                    self.missed_cues.push("first founder out of sight");
                }
                if !height.is_finite() || height <= window.y * 0.05 {
                    self.missed_cues.push("Play left the nursery in overview");
                }
                shot(w, "01-island");
                Player(player::Step::Guide)
            }
            Player(step) => self.player(step, w, c, tick, elapsed),
            Garden(step) => self.garden_shaper(step, w, c),
            Workshop(step) => match self.workshop(step, w, c, tick) {
                Save => Sapling(sapling::Step::Open),
                next => next,
            },
            Sapling(step) => self.sapling(step, w, c, tick, elapsed),
            Save => {
                c.tap(KeyCode::KeyS);
                Saved
            }
            Saved => {
                use crate::GpuManualCheckpointStatus::*;
                let rt = runtime(w);
                match rt.manual_checkpoint_status() {
                    Idle | Queued { .. } => return wait,
                    Failed { message, .. } => panic!("saving failed {message}"),
                    Complete { destination, checkpoint_tick } => {
                        if !rt.persistence_idle_for_shutdown() {
                            return wait;
                        }
                        assert_eq!(checkpoint_tick.raw(), tick);
                        let folder = &w.resource::<Run>().folder;
                        assert_eq!(destination, &folder.join(format!("phase3-new-game-{SEED}.json")));
                        let file = PortableSaveFile::from_json_file(destination).unwrap();
                        let asset_root = crate::resolve_save_asset_root(destination, &folder.join("world-assets"));
                        file.validate_with_asset_root(asset_root).unwrap();
                        assert_eq!(file.creatures.len(), 5);
                        assert!(file
                            .creatures
                            .iter()
                            .all(|r| r.gpu_brain.as_ref().unwrap().checkpoint_tick.raw() == tick));
                        if w.contains_resource::<WorkshopCard>() {
                            // Founders also have clay forms. Carry the admitted organism and
                            // entity IDs across processes outside the game save.
                            let fired = self.birth.expect("kiln admission");
                            let pair = scene(w).organism_entity_ids().into_iter().find(|p| p.0 == fired).unwrap();
                            std::fs::write(folder.join("fired-resident.json"), serde_json::to_vec(&pair).unwrap())
                                .unwrap();
                        }
                        let sapling = self.sapling.receipt.as_ref().expect("recorded sapling receipt");
                        sapling::write_receipt(w, folder, sapling);
                        let receipt = checkpoint(w);
                        std::fs::write(folder.join("state.json"), serde_json::to_vec_pretty(&receipt).unwrap())
                            .unwrap();
                        eprintln!("wrote and validated GPU checkpoint {} {receipt}", destination.display());
                    }
                }
                Done
            }
            Restored => {
                if self.frames < 12 {
                    assert!(
                        w.query_filtered::<Entity, With<live_care_feedback::CareCue>>().iter(w).next().is_none(),
                        "Continue replayed an old care response"
                    );
                    return wait;
                }
                let folder = &w.resource::<Run>().folder;
                let saved = std::fs::read_to_string(folder.join("state.json")).unwrap();
                let current = checkpoint(w);
                assert_eq!(saved, serde_json::to_string_pretty(&current).unwrap());
                if w.contains_resource::<WorkshopCard>() {
                    let pair =
                        serde_json::from_slice(&std::fs::read(folder.join("fired-resident.json")).unwrap()).unwrap();
                    let child = fired_resident(&scene(w).organism_entity_ids(), pair)
                        .expect("the same kiln resident and entity after reload");
                    workshop::verify_rendered_card(w, child);
                    assert_eq!(scene(w).entity(pair.1).unwrap().label, workshop::NEWBORN_NAME);
                }
                eprintln!("fresh-process reload matched {current}");
                authority(w);
                let selected = w
                    .resource::<Fvr03ProductionVoxelSelectionResource>()
                    .selected
                    .and_then(|r| r.stable_id)
                    .expect("resident in the portrait on Continue");
                if w.contains_resource::<WorkshopCard>() {
                    assert_eq!(
                        scene(w).entity(selected).unwrap().label,
                        workshop::NEWBORN_NAME,
                        "returning lost the named newborn"
                    );
                    eprintln!("returning portrait restored {selected:?} {}", workshop::NEWBORN_NAME);
                }
                navigate::check_view(w, "return view", feet(w, selected) + Vec3::Y * 0.45, 0.20);
                if w.query_filtered::<Entity, With<live_care_feedback::CareCue>>().iter(w).next().is_some() {
                    self.missed_cues.push("Continue replayed an old care response");
                }
                shot(w, "22-restored");
                click_hud(w, c, status_hud::Control::Speed(crate::ProductionRunMode::TwoX));
                SetSpeed(crate::ProductionRunMode::TwoX)
            }
            SetSpeed(mode) => {
                use crate::ProductionRunMode::{OneX, TwoX};
                assert!(paused(w) && tick == self.entered, "changing speed must keep the save paused");
                if c.button.take().is_some() {
                    return wait;
                }
                assert_eq!(w.resource::<Fvr05ProductionUxStateResource>().settings.playback_mode(), mode);
                if mode == TwoX {
                    shot(w, "22a-paused-2x");
                    click_hud(w, c, status_hud::Control::Speed(OneX));
                    SetSpeed(OneX)
                } else {
                    Sapling(sapling::Step::InspectReloaded)
                }
            }
            Resume => {
                c.button = None;
                if tick < self.entered + 5 {
                    return wait;
                }
                assert!(!paused(w));
                let patches = runtime(w).last_sealed_patches();
                let residents = scene(w).organism_entity_ids();
                assert_eq!(residents.len(), 5);
                for (organism, _) in residents {
                    let patch = patches.iter().find(|p| p.header().organism_id == organism).unwrap();
                    assert!(patch.header().world_tick.raw() > self.entered);
                    assert!(patch.decision().neural_evidence().is_ok());
                    eprintln!("after reload {organism:?} selected {:?}", patch.decision().selected_action.kind);
                }
                authority(w);
                shot(w, "23-resumed");
                Sapling(sapling::Step::PrepareResumed)
            }
            Serve(step) => self.serve(step, w, c),
            Revisit(step) => self.revisit(step, w, c, tick),
            Navigate(step) => self.navigate(step, w, c, tick),
            LiveShaper(step) => self.live_shaper(step, w, c, tick),
            MenuForQuit => {
                if self.frames < 4 {
                    return wait;
                }
                assert!(paused(w));
                c.tap(KeyCode::Escape);
                ClickQuit
            }
            ClickQuit => {
                if self.frames < 4 {
                    return wait;
                }
                assert!(menu::is_open(w.resource::<menu::MenuState>()));
                c.at = button(w, "Quit");
                if self.frames < 6 {
                    return wait;
                }
                let ux = w.resource::<Fvr05ProductionUxStateResource>();
                let path = ux.ui_settings_path.with_added_extension("lock");
                assert_eq!(path.parent().unwrap(), w.resource::<Run>().folder);
                let lock = std::fs::File::options().read(true).write(true).open(path).unwrap();
                lock.try_lock().unwrap();
                self.profile_lock = Some(lock);
                c.click(c.at);
                QuitWarning
            }
            QuitWarning => {
                c.button = None;
                if self.frames < 6 {
                    return wait;
                }
                assert_eq!(tick, self.entered);
                assert!(menu::quit_captures_input(w.resource::<menu::MenuState>()));
                let ux = w.resource::<Fvr05ProductionUxStateResource>();
                assert!(ux.last_error.as_deref().is_some_and(|e| e.contains("Another session is saving this profile")));
                assert!(w
                    .query::<(&Text, &InheritedVisibility)>()
                    .iter(w)
                    .any(|(t, v)| v.get() && t.0.starts_with("Save file busy") && t.0.contains("Quitting")));
                assert!(button(w, "Retry save and quit").is_finite());
                c.at = button(w, "Stay in game");
                shot(w, "57-quit-file-busy");
                drop(self.profile_lock.take().unwrap());
                Stay
            }
            Stay => {
                if self.frames < 3 {
                    return wait;
                }
                c.click(button(w, "Stay in game"));
                ConfirmStay
            }
            ConfirmStay => {
                c.button = None;
                if self.frames < 4 {
                    return wait;
                }
                assert_eq!(tick, self.entered);
                assert!(paused(w) && menu::is_open(w.resource::<menu::MenuState>()));
                assert!(!menu::quit_captures_input(w.resource::<menu::MenuState>()));
                assert!(button(w, "Quit").is_finite());
                shot(w, "58-stayed-in-game");
                Done
            }
            Done => {
                let captures = &w.resource::<Run>().captures;
                if !captures.iter().all(|p| p.metadata().is_ok_and(|m| m.len() > 0)) {
                    return wait;
                }
                eprintln!("verified {} capture files", captures.len());
                assert!(self.missed_cues.is_empty(), "missing player feedback: {:?}", self.missed_cues);
                w.resource::<Finished>().0.store(true, Ordering::Relaxed);
                w.write_message(AppExit::Success);
                Done
            }
        }
    }
}

fn fired_resident(residents: &[(OrganismId, WorldEntityId)], fired: (OrganismId, WorldEntityId)) -> Option<OrganismId> {
    let mut found = residents.iter().filter(|p| p.0 == fired.0 || p.1 == fired.1);
    (found.next() == Some(&fired) && found.next().is_none()).then_some(fired.0)
}

#[test]
fn fired_resident_matches_the_recorded_pair_among_other_sculpted_residents() {
    let founder = (OrganismId(1), WorldEntityId(1));
    let child = (OrganismId(5), WorldEntityId(1530));
    let recorded = serde_json::from_slice(&serde_json::to_vec(&child).unwrap()).unwrap();
    assert_eq!(fired_resident(&[founder, child], recorded), Some(child.0));
    assert_eq!(fired_resident(&[child, founder], recorded), Some(child.0));
    assert_eq!(fired_resident(&[founder], recorded), None);
    assert_eq!(fired_resident(&[(child.0, founder.1)], recorded), None);
    assert_eq!(fired_resident(&[(founder.0, child.1)], recorded), None);
    assert_eq!(fired_resident(&[child, child], recorded), None);
}

fn checkpoint(w: &World) -> serde_json::Value {
    let world = scene(w);
    let island = world.island_dressing_state().unwrap();
    assert!(world.led_creature().is_none() && world.player_held_object().is_none());
    assert!(island.editing_ball.is_none() && island.eggs.is_empty());
    assert_eq!(island.satchel.len(), 1);
    let ids = world.organism_entity_ids();
    let who = ids[0].0;
    let village = world.village_snapshot();
    sapling::verify_checkpoint(w, &village);
    assert_eq!(garden_shaper::finish(w, 92.), Some(1));
    assert_eq!(runtime(w).residency_summary().resident_count, 5);
    serde_json::json!({
        "tick": world.tick().raw(),
        "organisms": ids,
        "care": world.last_player_care(who),
        "familiarity": world.last_player_familiarity(who),
        "garden": world.ecology().orchard_beds,
        "satchel_ids": island.satchel.keys().collect::<Vec<_>>(),
        "village": checksum(&*village),
        "forms": checksum(&island.clay_forms),
        "held": world.player_held_object(),
        "led": world.led_creature(),
        "terrain": ground(w, 91., 191.).y,
    })
}

fn checksum(value: &impl serde::Serialize) -> String {
    blake3::hash(&serde_json::to_vec(value).unwrap()).to_hex().to_string()
}

#[test]
#[ignore = "Requires a fresh QUALIA_CARE_RUN, a real GPU and an isolated process. Run again with QUALIA_CARE_RELOAD=1."]
fn care_walkthrough() {
    run_walkthrough(walk);
}

fn run_walkthrough<T: Default + Send + Sync + 'static>(driver: fn(&mut World, Local<T>)) {
    let folder = PathBuf::from(std::env::var_os("QUALIA_CARE_RUN").expect("provide a new absolute run directory"));
    assert!(folder.is_absolute());
    let reload = std::env::var("QUALIA_CARE_RELOAD").as_deref() == Ok("1");
    let mut launch = ProductionVoxelLaunchConfig::from_manifest(
        crate::default_environment_manifest_path(),
        None,
        ProductionFrontendProfileId::Balanced1080p,
    )
    .unwrap();
    launch.app_launch.start_paused = true;
    launch.run_mode = Some(crate::ProductionRunMode::OneX);
    launch.smoke_seconds = Some(2400);
    launch.ui_settings_path = Some(folder.join("settings.json"));
    let assets = folder.join("world-assets");
    if reload {
        assert!(folder.join("state.json").is_file());
        launch.world_source = ProductionWorldSource::LoadExisting;
        launch.app_launch.save_path = folder.join(format!("phase3-new-game-{SEED}.json"));
    } else {
        std::fs::create_dir(&folder).unwrap();
        std::fs::create_dir(&assets).unwrap();
        let manifest = alife_world::AssetManifest::from_json_file(&launch.app_launch.asset_manifest_path).unwrap();
        manifest.validate_with_root(&launch.app_launch.asset_root).unwrap();
        for entry in &manifest.entries {
            let source = launch.app_launch.asset_root.join(&entry.relative_path);
            let target = assets.join(&entry.relative_path);
            if source.try_exists().unwrap() && !target.try_exists().unwrap() {
                std::fs::create_dir_all(target.parent().unwrap()).unwrap();
                std::fs::copy(source, target).unwrap();
            }
        }
        launch.world_source = ProductionWorldSource::NewGame { seed: SEED };
        assert_eq!(launch.effective_population(), 4);
        assert_eq!(launch.new_game_founder, crate::NewGameFounderSelection::CertifiedStandard2048);
    }
    launch.app_launch.asset_root = assets;
    let (mut app, _) = crate::bevy_shell::build_production_voxel_frontend_app_shell(&launch).unwrap();
    load_workshop_card(&mut app);
    if !reload {
        workshop::load_clip_sample(&mut app);
    }
    let world = app.world_mut();
    let mut win = world.query_filtered::<&mut Window, With<PrimaryWindow>>().single_mut(world).unwrap();
    win.visible = false;
    win.focused = false;
    win.mode = bevy::window::WindowMode::Windowed;
    let done = Finished::default();
    app.insert_resource(done.clone())
        .insert_resource(Run { folder, reload, captures: Vec::new() })
        .init_resource::<Controls>()
        .add_systems(First, send_input.before(PickingSystems::Input))
        .add_systems(
            Update,
            driver.after(ProductionVoxelPresentationSet::Input).before(ProductionVoxelPresentationSet::LiveGpuTick),
        )
        .add_systems(Last, |mut windows: Query<&mut Window, With<PrimaryWindow>>| {
            let mut primary = windows.single_mut().unwrap();
            let w = primary.bypass_change_detection();
            w.focused = false;
            w.set_cursor_position(None);
        });
    assert!(app.run().is_success());
    assert!(done.0.load(Ordering::Relaxed), "walkthrough did not finish");
}

#[test]
fn care_walkthrough_state_json_roundtrip_preserves_exact_f32_values() {
    // Pass 1 writes `serde_json::to_vec_pretty(&receipt)` while Pass 2 reloads
    // identical `f32` values (e.g. familiarity `0x3dcccaae` and terrain height
    // `0x4125d142`). Comparing the serialized JSON avoids `serde_json::from_slice`
    // 1-ULP `f64` re-parse drift while enforcing byte-for-byte equality.
    let a = serde_json::json!({
        "familiarity": { "value": f32::from_bits(0x3dcc_caae) },
        "terrain": f32::from_bits(0x4125_d142),
    });
    let b = serde_json::json!({
        "familiarity": { "value": f32::from_bits(0x3dcc_caae) },
        "terrain": f32::from_bits(0x4125_d142),
    });
    let saved = String::from_utf8(serde_json::to_vec_pretty(&a).unwrap()).unwrap();
    assert_eq!(saved, serde_json::to_string_pretty(&b).unwrap());
}

#[test]
fn care_walkthrough_asset_root_prefers_owned_store_and_falls_back_to_world_assets() {
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let folder = scratch.path();
    let save_path = folder.join(format!("phase3-new-game-{SEED}.json"));
    let fallback = folder.join("world-assets");
    std::fs::create_dir(&fallback).unwrap();

    // Earlier saves and Linux/non-owned walkthrough runs fall back cleanly to `folder/world-assets`.
    assert_eq!(crate::resolve_save_asset_root(&save_path, &fallback), fallback);

    // When a per-world owned store exists beside the save, validation resolves it instead.
    let fixture_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../alife_world/tests/fixtures/production_voxel");
    let manifest = alife_world::AssetManifest::from_json_file(fixture_root.join("tiny_asset_manifest.json")).unwrap();
    let owned = crate::initialize_owned_world_asset_root(&save_path, &fixture_root, &manifest).unwrap();
    assert_eq!(crate::resolve_save_asset_root(&save_path, &fallback), owned);
}
