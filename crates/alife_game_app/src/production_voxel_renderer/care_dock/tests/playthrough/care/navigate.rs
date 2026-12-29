//! Ordinary pointer gestures after Continue. Keep the game's arrival view
//! and pick an empty patch through the live Hand, not a staged camera.
use super::*;

// A projected point alone can be centred directly behind a timber post.
// Check the visible scene on the same frame that gets photographed.
pub(super) fn check_view(w: &mut World, subject: &'static str, target: Vec3, half_width: f32) {
    use bevy::ecs::system::RunSystemOnce;
    use bevy::picking::mesh_picking::ray_cast::{MeshRayCast, MeshRayCastSettings, RayCastVisibility};
    let (cam, tf) =
        w.query_filtered::<(&Camera, &GlobalTransform), With<Fvr03ProductionVoxelCamera>>().single(w).unwrap();
    let screen = cam.logical_viewport_size().unwrap();
    let at = cam.world_to_viewport(tf, target).unwrap();
    let metre = at.distance(cam.world_to_viewport(tf, target + Vec3::Y).unwrap());
    assert!(at.distance(screen * 0.5) < screen.y * 0.20, "{subject} at {at:?} in {screen:?}");
    assert!(metre > screen.y * 0.06, "{subject} too small at {metre:.1} px/m");
    let samples = [-half_width, 0., half_width].map(|side| {
        let p = target + tf.right() * side;
        let pixel = cam.world_to_viewport(tf, p).unwrap();
        let ray = cam.viewport_to_world(tf, pixel).unwrap();
        (ray, p.distance(ray.origin))
    });
    w.run_system_once(move |mut rays: MeshRayCast, obstacles: Query<(), With<PortraitObstacle>>| {
        assert!(!obstacles.is_empty(), "no scenery was ready for {subject}");
        let filter = |e| obstacles.contains(e);
        let settings = MeshRayCastSettings::default().with_visibility(RayCastVisibility::Visible).with_filter(&filter);
        for (ray, depth) in samples {
            let nearest = rays.cast_ray(ray, &settings).first().map(|(e, hit)| (*e, hit.distance));
            assert!(nearest.is_none_or(|(_, d)| d >= depth), "{subject} occluded at {nearest:?} before {depth}");
        }
    })
    .unwrap();
    eprintln!("{subject} at {at:?} in {screen:?}: {metre:.2} px per metre, three clear sightlines");
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    Ground,
    Pan,
    Wheel,
    Orbit,
    Release,
    ScaleGuide,
    OpenGuide,
    CareGuide,
    ScrollGuide,
    ReadGuide,
    PageGuide,
    CloseGuide,
    OpenMap,
    AimPin,
    ReadPin(Entity),
    CloseMap(Entity),
    MapClosed,
    NextCreature,
    PreviousCreature,
    Pack,
    CheckCareHint,
    CheckPack,
    ClickPackHint,
    OpenBasket,
    AimRoot,
    PlaceRoot,
    CheckRoot,
    FindRoot(WorldEntityId),
    VisitRoot(WorldEntityId),
}

#[derive(Default)]
pub(super) struct Probe {
    ground: Vec3,
    zoom: f32,
    pub(super) forward: Vec3,
    guide_start: f32,
    guide_cursor: Vec2,
    map_view: Option<MapView>,
    pub(super) display_scale: Option<f32>,
    cycled_to: Option<WorldEntityId>,
    shaper_button: Vec2,
}

fn selected_creature(w: &World) -> WorldEntityId {
    let selection = w.resource::<Fvr03ProductionVoxelSelectionResource>();
    selection.selected.filter(|r| r.kind == StableVoxelRefKind::Creature).and_then(|r| r.stable_id)
        .unwrap_or_else(|| {
            let dock = w.resource::<State>();
            let hud = w.resource::<status_hud::HudInput>();
            panic!("expected a creature, got {selection:?}, dock captured={}, picker={}, release={}, HUD pointer={}, held={}, action={:?}",
                dock.captured, dock.picker_open(), dock.release_gate, hud.pointer, hud.held, hud.action)
        })
}

pub(super) fn camera(w: &mut World) -> (Vec3, f32) {
    let (pose, projection) =
        w.query_filtered::<(&Transform, &Projection), With<Fvr03ProductionVoxelCamera>>().single(w).unwrap();
    let zoom = match projection {
        Projection::Perspective(p) => p.fov,
        Projection::Orthographic(o) => o.scale,
        _ => panic!("expected the game's standard projection"),
    };
    (*pose.forward(), zoom)
}

// The isolated test window remains hidden and 1920x1080. Change only Bevy's
// logical DPI to exercise a 640x360 reading area during the walk.
pub(super) fn set_display_scale(w: &mut World, scale: Option<f32>) -> Option<f32> {
    let (window, mut primary) = w.query_filtered::<(Entity, &mut Window), With<PrimaryWindow>>().single_mut(w).unwrap();
    assert!(!primary.visible);
    let resolution = &mut primary.bypass_change_detection().resolution;
    let old = resolution.scale_factor_override();
    resolution.set_scale_factor_override(scale);
    let factor = resolution.scale_factor();
    w.write_message(bevy::window::WindowScaleFactorChanged { window, scale_factor: f64::from(factor) });
    old
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct MapView {
    pose: Transform,
    zoom: f32,
    selection: StableVoxelObjectRef,
    follow: Fvr04ProductionCreatureFollowResource,
    tab: Fvr05ProductionInspectorTab,
}

fn map_view(w: &mut World) -> MapView {
    MapView {
        pose: *w.query_filtered::<&Transform, With<Fvr03ProductionVoxelCamera>>().single(w).unwrap(),
        zoom: camera(w).1,
        selection: w.resource::<Fvr03ProductionVoxelSelectionResource>().selected.expect("Tab selected a creature"),
        follow: *w.resource::<Fvr04ProductionCreatureFollowResource>(),
        tab: w.resource::<Fvr05ProductionUxStateResource>().settings.active_inspector_tab,
    }
}

// A crowded nursery can put several residents at the same chart position.
fn front_resident(w: &mut World) -> (Entity, Vec2) {
    let scale = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().scale_factor();
    let live = scene(w);
    let residents = live.organism_entity_ids();
    w.resource::<bevy::ui::UiStack>()
        .uinodes
        .iter()
        .rev()
        .find_map(|&pin| {
            let acc = w.get::<AccessibilityNode>(pin)?;
            let label = acc.label()?;
            let name = label.strip_suffix(", urgent").unwrap_or(label);
            let chart = w.get::<ChildOf>(pin)?.parent();
            if name.is_empty()
                || acc.is_hidden()
                || acc.is_disabled()
                || !w.get::<InheritedVisibility>(pin)?.get()
                || w.get::<AccessibilityNode>(chart)?.label()? != "Island terrain"
                || !residents.iter().any(|&(_, id)| live.entity(id).is_some_and(|o| o.label == name))
            {
                return None;
            }
            let pose = w.get::<bevy::ui::UiGlobalTransform>(pin)?;
            Some((pin, pose.affine().transform_point2(Vec2::ZERO) / scale))
        })
        .expect("named resident on the map")
}

fn guide_text_top(w: &mut World) -> f32 {
    let (_, pose, _, node) = w
        .query::<(&Text, &bevy::ui::UiGlobalTransform, &InheritedVisibility, &ComputedNode)>()
        .iter(w)
        .find(|(text, _, visible, _)| visible.get() && text.0.contains("pick a food"))
        .expect("Care instructions");
    pose.affine().transform_point2(Vec2::ZERO).y - node.size().y * 0.5
}

impl Walk {
    pub(super) fn navigate(&mut self, step: Step, w: &mut World, c: &mut Controls, tick: u64) -> Stage {
        use Step::*;
        let wait = self.stage;
        assert!(paused(w) && tick == self.entered);
        assert!(scene(w).led_creature().is_none() && scene(w).player_held_object().is_none());
        let size = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size();
        if let Some(before) = self.camera.map_view.filter(|_| step != OpenMap) {
            assert_eq!(map_view(w), before, "map inspection changed the island view at {step:?}");
        }
        let empty = w
            .resource::<Fvr03ProductionVoxelSelectionResource>()
            .hovered
            .is_some_and(|s| s.kind == StableVoxelRefKind::Tile && s.stable_id.is_none());
        let hand = w.resource::<god_hand::HandInteraction>();
        let next = match step {
            Ground => {
                if self.frames.is_multiple_of(3) {
                    let i = self.frames / 3;
                    assert!(i < 12, "no open ground to pan");
                    c.at = size * Vec2::new(0.28 + 0.09 * (i % 6) as f32, 0.71 - 0.34 * (i / 6) as f32);
                    return wait;
                }
                if !empty || self.frames % 3 != 2 {
                    return wait;
                }
                self.camera.ground = hand.ground.expect("pointed to bare ground");
                c.click(c.at);
                Pan
            }
            Pan => {
                if self.frames == 0 {
                    c.at += Vec2::new(120., -48.);
                    return wait;
                }
                c.button = None;
                if self.frames < 4 {
                    return wait;
                }
                let at = position(w, self.camera.ground);
                assert!(at.distance(c.at) < 5., "grab slipped: ground {at:?}, cursor {:?}", c.at);
                self.camera.zoom = camera(w).1;
                c.wheel = -2.;
                Wheel
            }
            Wheel => {
                if self.frames < 4 {
                    return wait;
                }
                let (forward, zoom) = camera(w);
                assert!(zoom > self.camera.zoom, "scroll missed the island");
                self.camera.forward = forward;
                if !empty {
                    // Move to the next visible patch of ground after zoom.
                    assert!(self.frames < 14, "no empty ground to begin a turn");
                    c.at.x += if c.at.x > size.x * 0.65 { -270. } else { 42. };
                    return wait;
                }
                c.button = Some(MouseButton::Right);
                Orbit
            }
            Orbit => {
                assert!(hand.leading.is_none() && !hand.right_claimed, "a turn became a lead");
                if self.frames == 0 {
                    c.at -= Vec2::new(170., 36.);
                    return wait;
                }
                c.button = None;
                Release
            }
            Release => {
                if self.frames < 3 {
                    return wait;
                }
                let (forward, zoom) = camera(w);
                let angle = forward.angle_between(self.camera.forward);
                assert!(angle > 0.1 && angle < 1.0, "expected a controlled turn: {angle}");
                eprintln!(
                    "mouse pan kept its anchor, wheel {:?} to {zoom}, orbit {angle:.3} rad, no creature grabbed",
                    self.camera.zoom
                );
                shot(w, "29-camera");
                ScaleGuide
            }
            ScaleGuide => {
                if self.frames < 4 {
                    return wait;
                }
                self.camera.display_scale = set_display_scale(w, Some(3.));
                c.at = Vec2::new(240., 160.);
                OpenGuide
            }
            OpenGuide => {
                if self.frames < 6 {
                    return wait;
                }
                assert_eq!(size, Vec2::new(640., 360.));
                click_hud(w, c, status_hud::Control::Help);
                CareGuide
            }
            CareGuide => {
                c.button = None;
                if self.frames < 3 {
                    return wait;
                }
                assert!(w.resource::<Fvr05ProductionUxStateResource>().show_help);
                c.click(button(w, "Care"));
                ScrollGuide
            }
            ScrollGuide => {
                c.button = None;
                c.at = Vec2::new(203., 195.);
                if self.frames < 6 {
                    return wait;
                }
                self.camera.guide_start = guide_text_top(w);
                self.camera.zoom = camera(w).1;
                shot(w, "30-guide-compact");
                c.wheel = -1.;
                ReadGuide
            }
            ReadGuide => {
                if self.frames < 4 {
                    return wait;
                }
                assert_eq!(self.camera.zoom, camera(w).1, "the guide wheel also zoomed the world");
                let top = guide_text_top(w);
                assert!(top + 5. < self.camera.guide_start, "wheel did not reveal more guide text");
                self.camera.guide_start = top;
                let down = button(w, "Scroll down");
                assert!(down.cmpgt(Vec2::ZERO).all() && down.cmplt(size).all());
                c.click(down);
                PageGuide
            }
            PageGuide => {
                c.button = None;
                if self.frames < 4 {
                    return wait;
                }
                assert!(guide_text_top(w) < self.camera.guide_start, "guide button did not advance");
                assert_eq!(self.camera.zoom, camera(w).1);
                shot(w, "31-guide-end");
                c.tap(KeyCode::Escape);
                CloseGuide
            }
            CloseGuide => {
                if self.frames < 3 {
                    return wait;
                }
                assert!(!w.resource::<Fvr05ProductionUxStateResource>().show_help);
                assert!(!menu::captures_input_state(w.resource::<menu::MenuState>()));
                eprintln!("Care guide scrolled by wheel and button in {size:?} without island zoom");
                // Leave the cursor where the guide's down arrow was. A passive hover
                // on the newly exposed HUD must not eat the next shortcut.
                let dock = w.resource::<State>();
                let hud = w.resource::<status_hud::HudInput>();
                eprintln!(
                    "after guide at {:?}: dock captured={}, HUD pointer={}, held={}",
                    c.at, dock.captured, hud.pointer, hud.held
                );
                shot(w, "31b-guide-closed");
                c.tap(KeyCode::Tab);
                OpenMap
            }
            OpenMap => {
                // Continue clears selection. Keep the original Tab and let its follow glide finish.
                if self.frames < 4 {
                    return wait;
                }
                selected_creature(w);
                let view = map_view(w);
                if self.camera.map_view.replace(view) != Some(view) {
                    return wait;
                }
                self.camera.guide_cursor = c.at;
                click_hud(w, c, status_hud::Control::Map);
                AimPin
            }
            AimPin => {
                c.button = None;
                if self.frames < 5 {
                    return wait;
                }
                assert_eq!(size, Vec2::new(640., 360.));
                assert!(menu::is_open(w.resource::<menu::MenuState>()));
                let (pin, at) = front_resident(w);
                c.at = at;
                ReadPin(pin)
            }
            ReadPin(pin) => {
                use bevy::picking::{hover::HoverMap, pointer::PointerId};
                if self.frames < 4 {
                    return wait;
                }
                assert!(w.resource::<HoverMap>().get(&PointerId::Mouse).is_some_and(|hits| hits.contains_key(&pin)));
                let chart = w.get::<ChildOf>(pin).unwrap().parent();
                let panel = w.get::<ChildOf>(chart).unwrap().parent();
                let screen =
                    w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().physical_size().as_vec2();
                let mut labels = w.query::<(Entity, &Text, &ChildOf, &InheritedVisibility)>();
                let name = w.get::<AccessibilityNode>(pin).unwrap().label().unwrap();
                let (line, ..) = labels
                    .iter(w)
                    .find(|(_, t, parent, vis)| {
                        t.0 == name
                            && vis.get()
                            && w.get::<ChildOf>(parent.parent()).is_some_and(|p| p.parent() == panel)
                    })
                    .expect("visible pin caption on the map panel");
                let node = w.get::<ComputedNode>(line).unwrap();
                assert!(!node.is_empty());
                let center = w.get::<bevy::ui::UiGlobalTransform>(line).unwrap().affine().transform_point2(Vec2::ZERO);
                let half = node.size() * 0.5;
                assert!((center - half).cmpge(Vec2::ZERO).all() && (center + half).cmple(screen).all());
                eprintln!("Map pin {name} at {:?} in {size:?}", c.at);
                shot(w, "31c-map-pin");
                c.at = button(w, "Close");
                CloseMap(line)
            }
            CloseMap(line) => {
                if self.frames < 4 {
                    return wait;
                }
                assert!(menu::is_open(w.resource::<menu::MenuState>()));
                assert!(w.get::<Text>(line).unwrap().0.is_empty(), "caption stayed after leaving the pin");
                c.click(c.at);
                MapClosed
            }
            MapClosed => {
                c.button = None;
                if self.frames < 4 {
                    return wait;
                }
                assert!(!menu::captures_input_state(w.resource::<menu::MenuState>()));
                self.camera.map_view = None;
                c.at = self.camera.guide_cursor;
                NextCreature
            }
            NextCreature => {
                if self.frames < 4 {
                    return wait;
                }
                self.camera.cycled_to = Some(selected_creature(w));
                c.tap(KeyCode::ShiftLeft);
                c.tap(KeyCode::Tab);
                PreviousCreature
            }
            PreviousCreature => {
                if self.frames < 4 {
                    return wait;
                }
                assert_ne!(Some(selected_creature(w)), self.camera.cycled_to, "Shift+Tab stayed on the same creature");
                c.tap(KeyCode::Tab);
                Pack
            }
            Pack => {
                if self.frames < 4 {
                    return wait;
                }
                assert_eq!(Some(selected_creature(w)), self.camera.cycled_to, "Tab did not undo Shift+Tab");
                eprintln!("Tab and Shift+Tab cycled back to {:?} with cursor at {:?}", self.camera.cycled_to, c.at);
                // Hover only. Verify the warning is legible at the compact size
                // and names the same target after cycling creatures.
                let scale = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().scale_factor();
                let (_, pose, _) = w
                    .query::<(&care_dock::Action, &bevy::ui::UiGlobalTransform, &InheritedVisibility)>()
                    .iter(w)
                    .find(|(a, _, v)| **a == care_dock::Action::Slap && v.get())
                    .expect("slap button");
                c.at = pose.affine().transform_point2(Vec2::ZERO) / scale;
                CheckCareHint
            }
            CheckCareHint => {
                if self.frames < 4 {
                    return wait;
                }
                let id = selected_creature(w);
                assert_eq!(Some(id), self.camera.cycled_to);
                assert!(c.button.is_none());
                let label = &scene(w).entity(id).unwrap().label;
                let prefix = format!("Slap {}", label.chars().take(10).collect::<String>());
                assert!(revisit::visible(w, |s| s.starts_with(&prefix) && s.contains("can hurt")));
                shot(w, "31d-care-warning");
                self.camera.shaper_button = button(w, "Shaper    F9");
                c.tap(KeyCode::KeyX);
                CheckPack
            }
            CheckPack => {
                if self.frames < 5 {
                    return wait;
                }
                assert!(w.resource::<State>().drawer.open);
                let at = button(w, "Lantern pear");
                assert!(at.cmpgt(Vec2::ZERO).all() && at.cmplt(size).all());
                assert!(!revisit::visible(w, |s| s.starts_with("Shaper    ")));
                assert!(revisit::visible(w, |s| s.starts_with("Select an item to hold it")));
                shot(w, "32-satchel-compact");
                // This spot used to be a Shaper click through the drawer hint.
                c.at = self.camera.shaper_button;
                ClickPackHint
            }
            ClickPackHint => {
                assert!(w.resource::<State>().drawer.open && !w.resource::<shaper::Tray>().active());
                if self.frames == 1 {
                    c.click(c.at);
                } else {
                    c.button = None;
                }
                if self.frames < 4 {
                    return wait;
                }
                assert!(scene(w).island_dressing_state().unwrap().satchel.contains_key(&self.fruit.unwrap().raw()));
                c.tap(KeyCode::Escape);
                OpenBasket
            }
            OpenBasket => {
                if self.frames < 3 {
                    return wait;
                }
                assert!(!w.resource::<State>().drawer.open);
                assert_eq!(button(w, "Shaper    F9"), self.camera.shaper_button);
                assert!(!menu::captures_input_state(w.resource::<menu::MenuState>()));
                let at = player::apple_button(w);
                if c.at != at {
                    c.at = at;
                    return wait;
                }
                c.click(at);
                AimRoot
            }
            AimRoot => {
                c.button = None;
                if self.frames < 5 {
                    return wait;
                }
                assert!(w.resource::<State>().feed_open);
                c.at = button(w, "Root");
                assert!(c.at.cmpgt(Vec2::ZERO).all() && c.at.cmplt(size).all());
                PlaceRoot
            }
            PlaceRoot => {
                if self.frames < 3 {
                    return wait;
                }
                assert_eq!(w.resource::<State>().feed_focus, 1, "the cursor did not reach the root");
                shot(w, "33-root-compact");
                c.click(c.at);
                CheckRoot
            }
            CheckRoot => {
                c.button = None;
                if self.frames < 4 {
                    return wait;
                }
                let dock = w.resource::<State>();
                assert!(!dock.feed_open && !dock.drawer.open);
                let gift = dock.last_gift.expect("placed sweet root");
                assert_eq!(scene(w).island_food(gift).unwrap().variety, alife_world::FoodVariety::SweetRoot);
                assert!(scene(w).island_dressing_state().unwrap().satchel.contains_key(&self.fruit.unwrap().raw()));
                eprintln!("Placed a sweet root by mouse and kept the pear in the satchel at {size:?}");
                c.at = button(w, "Find food");
                assert!(c.at.cmpgt(Vec2::ZERO).all() && c.at.cmplt(size).all());
                FindRoot(gift)
            }
            FindRoot(gift) => {
                if self.frames < 3 {
                    return wait;
                }
                c.click(c.at);
                VisitRoot(gift)
            }
            VisitRoot(gift) => {
                c.button = None;
                assert_eq!(w.resource::<State>().last_gift, Some(gift));
                if self.frames < 6 {
                    return wait;
                }
                let scale = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().scale_factor();
                let (text, pose, _, node) = w
                    .query::<(&Text, &bevy::ui::UiGlobalTransform, &InheritedVisibility, &ComputedNode)>()
                    .iter(w)
                    .find(|(text, _, vis, _)| vis.get() && text.0.starts_with("Sweet root · Fresh"))
                    .expect("compact Find food did not reach the placed root");
                assert!(
                    text.0.contains("Resume to watch")
                        && text.0.contains("Hold and drag")
                        && text.0.contains("satchel")
                );
                let middle = pose.affine().transform_point2(Vec2::ZERO) / scale;
                let half = node.size() * (0.5 / scale);
                assert!(half.cmpgt(Vec2::ZERO).all() && (middle - half).cmpge(Vec2::ZERO).all());
                assert!((middle + half).cmple(size).all(), "Find food clipped at {size:?}");
                assert_eq!(Some(selected_creature(w)), self.camera.cycled_to);
                shot(w, "33b-found-root-compact");
                set_display_scale(w, self.camera.display_scale);
                return Stage::LiveShaper(live_shaper::Step::Resume);
            }
        };
        Stage::Navigate(next)
    }
}
