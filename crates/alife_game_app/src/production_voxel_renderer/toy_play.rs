//! A rattle can be pointed and rolled like a marble. Pearls show intention;
//! a ripple at the instrument means its physical body was actually struck.
use super::*;
#[cfg(feature = "gpu-runtime")]
use bevy::prelude::*;

pub(super) fn default_aim(world: &alife_world::HeadlessWorld, ball: &alife_world::WorldObject) -> Vec2 {
    world
        .entity_id("player-activity-toy")
        .and_then(|id| world.entity(id))
        .filter(|station| station.kind == WorldObjectKind::ActivityToy && !station.consumed)
        .map(|s| Vec2::new(s.position.x - ball.position.x, s.position.z - ball.position.z))
        .filter(|offset| offset.length_squared() > 0.04)
        .unwrap_or(Vec2::new(2.2, 0.8))
        .clamp_length_max(6.)
}

#[cfg(feature = "gpu-runtime")]
mod articulation;

#[cfg(feature = "gpu-runtime")]
pub(super) fn claim_roll(
    hand: &mut god_hand::HandInteraction,
    world: &alife_world::HeadlessWorld,
    target: StableVoxelObjectRef,
    press: RightPress,
) {
    if press.lift
        && target.kind == StableVoxelRefKind::Resource
        && target.stable_id.is_some_and(|id| world.can_roll_toy(id))
        && hand.held.is_none()
        && hand.leading.is_none()
        && world.led_creature().is_none()
    {
        // Keep even a complete click. The picker projects the endpoint
        // through the same camera while retaining the pressed subject.
        hand.right_claimed = true;
        hand.right_press = Some(press);
    }
}

#[cfg(feature = "gpu-runtime")]
pub(super) use live::{install, roll_caption};
#[cfg(feature = "gpu-runtime")]
mod live {
    use super::*;

    #[derive(Resource, Default)]
    struct Gesture {
        anchor: Option<(WorldEntityId, Vec2)>,
        preview: Option<(Vec3, Vec2)>,
        notice: Option<(RollNotice, f32)>,
    }

    enum RollNotice {
        Queued(&'static str),
        Rejected,
    }

    impl Gesture {
        fn report(&mut self, world: &alife_world::HeadlessWorld, id: WorldEntityId, accepted: bool, paused: bool) {
            self.notice = if !accepted {
                Some((RollNotice::Rejected, 3.))
            } else if paused {
                let subject = if world.entity(id).is_some_and(|o| o.kind == WorldObjectKind::Food) {
                    world.island_food(id).map_or("Food", |food| care_dock::food_name(food.visible_variety()))
                } else {
                    "Toy"
                };
                Some((RollNotice::Queued(subject), 3.))
            } else {
                None
            };
        }
    }

    pub(in crate::production_voxel_renderer) fn roll_caption(
        world: &mut World,
        paused: bool,
        hidden: bool,
        current: &str,
    ) -> Option<String> {
        let dt = world.get_resource::<Time<Real>>().map_or(0., |time| time.delta_secs().min(0.25));
        let mut gesture = world.get_resource_mut::<Gesture>()?;
        let (notice, seconds) = gesture.notice.as_mut()?;
        *seconds -= dt;
        if hidden || *seconds <= 0. || (!paused && matches!(notice, RollNotice::Queued(_))) {
            gesture.notice = None;
            return None;
        }
        let line = match notice {
            RollNotice::Queued(subject) => format!("{subject} roll queued. Resume time."),
            RollNotice::Rejected => "Roll rejected. Try aiming farther away.".to_owned(),
        };
        Some(if current.is_empty() { line } else { format!("{current}\n{line}") })
    }

    #[derive(Component)]
    enum Sign {
        Pearl(u8),
        Ripple(u8),
    }
    #[derive(Default)]
    struct Art {
        spawned: bool,
    }

    /// The glTF origins sit on the floor. Keep the roll on the art child so
    /// the hand, picking and ground contact all retain the shared care root.
    #[derive(Component)]
    struct Roll {
        previous: Option<Vec3>,
        orientation: Quat,
        wheel: bool,
    }

    fn register_rolls(
        mut commands: Commands,
        art: Query<(Entity, &WorldAssetRoot, &Transform), Added<live_food_projection::CareArt>>,
    ) {
        for (entity, scene, pose) in &art {
            let Some(path) = scene.0.path() else { continue };
            let wheel = match path.path().file_name().and_then(|name| name.to_str()) {
                Some("wooden_bell_wheel.glb") => true,
                Some("stitched_ball.glb") => false,
                _ => continue,
            };
            commands.entity(entity).insert(Roll { previous: None, orientation: pose.rotation, wheel });
        }
    }

    impl Roll {
        fn advance(&mut self, position: Option<Vec3>, radius: f32) {
            let previous = std::mem::replace(&mut self.previous, position);
            let (Some(from), Some(to)) = (previous, position) else {
                return;
            };
            let travel = (to - from).with_y(0.);
            let distance = travel.length();
            // Match the care projection's cutoff for teleports and releases.
            if !(0.0001..=0.72).contains(&distance) {
                return;
            }
            let axis = Vec3::Y.cross(travel) / distance;
            if self.wheel {
                // Steer the local Z axle to the nearest perpendicular. Reversing
                // travel then reverses the spin without flipping the bell over.
                let axle = self.orientation * Vec3::Z;
                let nearest = if axle.dot(axis) < 0. { -axis } else { axis };
                self.orientation = Quat::from_rotation_arc(axle, nearest) * self.orientation;
            }
            self.orientation = (Quat::from_axis_angle(axis, distance / radius) * self.orientation).normalize();
        }
    }

    fn roll_art(
        frame: Option<Res<LiveBrainPresentationFrameResource>>,
        hand: Option<Res<god_hand::HandInteraction>>,
        roots: Query<(&live_food_projection::LiveCareObject, &Transform), Without<Roll>>,
        mut art: Query<(&ChildOf, &mut Transform, &mut Roll)>,
    ) {
        let Some(frame) = frame.filter(|f| f.is_changed()) else {
            return;
        };
        let held = hand.as_ref().and_then(|hand| hand.held);
        for (child, mut pose, mut roll) in &mut art {
            let Ok((id, root)) = roots.get(child.parent()) else {
                continue;
            };
            let Some(object) = frame.current.object(id.0) else {
                continue;
            };
            let loose = object.carried_by.is_none() && held != Some(id.0);
            // Measured from the exported soles to the hub and leather centre.
            let radius = pose.scale.y * if roll.wheel { 0.313 } else { 0.202 };
            roll.advance(loose.then_some(root.translation), radius);
            // Undo the parent's sphere rotation, then pin the authored centre
            // one visual radius above the original foot, even while carried.
            let inverse = root.rotation.inverse();
            let lift = live_food_projection::keepsake_lift(object);
            pose.rotation = inverse * roll.orientation;
            pose.translation = inverse * (Vec3::Y * (radius - lift)) - pose.rotation * (Vec3::Y * radius);
        }
    }

    pub(in crate::production_voxel_renderer) fn install(app: &mut App) {
        articulation::install(app);
        app.add_systems(
            Update,
            (register_rolls, roll_art).chain().in_set(ProductionVoxelPresentationSet::ProceduralAnimation),
        );
        app.init_resource::<Gesture>().add_systems(
            Update,
            (
                gesture.run_if(allowed.and_then(ordinary_world_input)),
                cancel.run_if(not(allowed.and_then(ordinary_world_input))),
            )
                .after(handle_fvr03_mouse_selection)
                .after(care_dock::collect_input)
                .after(menu::handle_input)
                .before(god_hand::input)
                .in_set(ProductionVoxelPresentationSet::Input),
        );
        app.add_systems(Update, draw.in_set(ProductionVoxelPresentationSet::AuthoritativeProjection));
    }
    fn allowed(
        menu: Option<Res<menu::MenuState>>,
        dock: Option<Res<care_dock::State>>,
        conversation: Option<Res<ProductionConversationLineageUiState>>,
        ux: Option<Res<Fvr05ProductionUxStateResource>>,
    ) -> bool {
        menu::world_input_allowed(menu)
            && orchard::ordinary_hand(dock.as_ref().map(Res::clone))
            && care_dock::world_input_allowed(dock)
            && !conversation.is_some_and(|s| s.blocks_world_shortcuts())
            && !ux.is_some_and(|s| s.debug_mode)
    }
    fn cancel(mut state: ResMut<Gesture>) {
        state.anchor = None;
        state.preview = None;
    }

    // The picker already resolves the down batch, including a same-batch
    // release. Later batches can also contain motion *after* button-up.
    fn drag_cursor<'a>(
        events: impl Iterator<Item = &'a bevy::window::WindowEvent>,
        window: Entity,
        cursor: Vec2,
        press: Option<RightPress>,
        released: bool,
        admitted: impl Fn(Vec2) -> bool,
    ) -> Option<Vec2> {
        use bevy::window::WindowEvent;
        let mut active = press.is_none();
        let mut position = None;
        let mut up = false;
        for event in events {
            match event {
                WindowEvent::CursorLeft(e) if e.window == window => return None,
                WindowEvent::WindowFocused(e) if e.window == window && !e.focused => return None,
                WindowEvent::MouseButtonInput(b) if b.window == window && b.button == MouseButton::Right => {
                    if b.state.is_pressed() {
                        active = true;
                        up = false;
                    } else if active {
                        up = true;
                    }
                }
                WindowEvent::CursorMoved(m) if m.window == window => {
                    if active && !up && !admitted(m.position) {
                        return None;
                    }
                    if up {
                        // No preceding move in this batch. Rewind only the first
                        // subsequent delta, or reject an unknown release point.
                        if position.is_none() {
                            position = Some(m.position - m.delta?);
                        }
                    } else {
                        position = Some(m.position);
                    }
                }
                _ => {}
            }
        }
        if !active || up != released {
            return None;
        }
        let at = press.map_or_else(|| position.unwrap_or(cursor), |p| p.at);
        admitted(at).then_some(at)
    }

    impl Gesture {
        fn advance(
            &mut self,
            world: &alife_world::HeadlessWorld,
            hand: &god_hand::HandInteraction,
            hovered: StableVoxelObjectRef,
            mouse: &ButtonInput<MouseButton>,
            cursor: Vec2,
            ground: Option<Vec3>,
        ) -> Option<(WorldEntityId, Vec2)> {
            let previous = self.anchor.take();
            self.preview = None;
            let ground = ground?;
            if hand.held.is_some()
                || hand.leading.is_some()
                || world.led_creature().is_some()
                || mouse.pressed(MouseButton::Left)
                || mouse.just_pressed(MouseButton::Left)
                || !cursor.is_finite()
                || !ground.is_finite()
            {
                return None;
            }
            let pointed = hovered.stable_id.filter(|id| world.can_roll_toy(*id));
            let held = mouse.pressed(MouseButton::Right);
            let released = !held && mouse.just_released(MouseButton::Right);
            let anchor = if mouse.just_pressed(MouseButton::Right) {
                let press = hand.right_press.filter(|p| p.lift && p.origin.is_finite())?;
                Some((pointed?, press.origin))
            } else if held || released {
                previous
            } else {
                None
            };
            let id = anchor.map(|p| p.0).or(pointed).filter(|id| world.can_roll_toy(*id))?;
            let ball = world.entity(id)?;
            let start = Vec3::new(ball.position.x, ball.position.y, ball.position.z);
            let aim = if anchor.is_some_and(|(_, p)| cursor.distance(p) > 7.) {
                (ground - start).xz().clamp_length_max(6.)
            } else {
                default_aim(world, ball)
            };
            if released && anchor.is_some() {
                return Some((id, aim));
            }
            self.anchor = anchor;
            self.preview = Some((start, aim));
            None
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Optical picking, physical world and window input are independent Bevy resources."
    )]
    fn gesture(
        mut state: ResMut<Gesture>,
        mouse: Res<ButtonInput<MouseButton>>,
        keys: Res<ButtonInput<KeyCode>>,
        windows: Query<(Entity, &Window), With<PrimaryWindow>>,
        selection: Res<Fvr03ProductionVoxelSelectionResource>,
        ux: Option<Res<Fvr05ProductionUxStateResource>>,
        hand: Res<god_hand::HandInteraction>,
        runtime: Option<NonSendMut<ProductionGpuBrainRuntimeResource>>,
        mut events: MessageReader<bevy::window::WindowEvent>,
        cameras: Query<(&Camera, &GlobalTransform), With<Fvr03ProductionVoxelCamera>>,
        highland: Option<Res<creature_grounding::SelectedTerrain>>,
        controls: PointerControls,
        review: Option<Res<graphics_capture::ReviewPointer>>,
    ) {
        let sample = (|| {
            let hovered = selection.hovered?;
            let (window, win) = windows.single().ok()?;
            if !win.focused || keys.just_pressed(KeyCode::Escape) || review.is_some() {
                return None;
            }
            let cursor = win.cursor_position()?;
            if !mouse.just_pressed(MouseButton::Right) && state.anchor.is_none() {
                return Some((hovered, cursor, hand.ground));
            }
            let (camera, pose) = cameras.single().ok()?;
            if !camera.is_active {
                return None;
            }
            let viewport = camera_navigation::game_viewport(win, Some(camera));
            let press = if mouse.just_pressed(MouseButton::Right) { Some(hand.right_press?) } else { None };
            let released = !mouse.pressed(MouseButton::Right) && mouse.just_released(MouseButton::Right);
            let at = drag_cursor(events.read(), window, cursor, press, released, |p| {
                p.cmpge(viewport.min).all()
                    && p.cmplt(viewport.max).all()
                    && !over_pointer_control(&controls, camera, p)
            })?;
            let ground = if press.is_some() || at == cursor {
                hand.ground
            } else {
                let ray = camera.viewport_to_world(pose, at).ok()?;
                pointer_ground(&ray, highland.as_ref().map(|t| &t.0))
            };
            Some((hovered, at, ground))
        })();
        events.clear();
        let (Some(mut runtime), Some((hovered, cursor, ground))) = (runtime, sample) else {
            cancel(state);
            return;
        };
        if let Some((id, aim)) = state.advance(runtime.runtime.world(), &hand, hovered, &mouse, cursor, ground) {
            let accepted = runtime.runtime.roll_player_toy(id, aim.to_array()).is_ok();
            state.report(runtime.runtime.world(), id, accepted, ux.is_some_and(|ux| ux.settings.paused));
        }
    }

    #[allow(clippy::too_many_arguments, reason = "The two tiny optical effects share a persistent mesh pool.")]
    fn draw(
        mut commands: Commands,
        mut art: Local<Art>,
        state: Res<Gesture>,
        runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
        surface: Res<creature_grounding::RenderedTerrainSurface>,
        mut meshes: ResMut<Assets<Mesh>>,
        mut materials: ResMut<Assets<StandardMaterial>>,
        mut signs: Query<(&Sign, &mut Transform, &mut Visibility)>,
    ) {
        let strike = runtime.as_ref().and_then(|r| {
            let world = r.runtime.world();
            let (tick, id) = world.last_chime_strike()?;
            let age = world.tick().raw().checked_sub(tick.raw())?;
            if age >= 25 {
                return None;
            }
            let p = world.entity(id)?.position;
            Some((Vec3::new(p.x, p.y, p.z), age as f32 / 25.))
        });
        if !art.spawned {
            if state.preview.is_none() && strike.is_none() {
                return;
            }
            let bead = meshes.add(Sphere::new(1.).mesh().ico(1).unwrap());
            let ring = meshes.add(Annulus::new(0.93, 1.));
            let pigment = |color: Color| StandardMaterial { base_color: color, unlit: true, ..default() };
            let pearl = materials.add(pigment(Color::srgb(0.91, 0.86, 0.55)));
            let chime = materials.add(pigment(Color::srgb(0.48, 0.96, 0.89)));
            for i in 0..5 {
                commands.spawn((
                    Name::new("Rattle aiming pearl"),
                    crate::terrain_lighting::player_guide_layer(),
                    Sign::Pearl(i),
                    Mesh3d(bead.clone()),
                    MeshMaterial3d(pearl.clone()),
                    Transform::default(),
                    Visibility::Hidden,
                    bevy::picking::Pickable::IGNORE,
                ));
            }
            for i in 0..3 {
                commands.spawn((
                    Name::new("Struck chime ripple"),
                    Sign::Ripple(i),
                    Mesh3d(ring.clone()),
                    MeshMaterial3d(chime.clone()),
                    Transform::default(),
                    Visibility::Hidden,
                    bevy::picking::Pickable::IGNORE,
                ));
            }
            art.spawned = true;
        }
        for (sign, mut t, mut vis) in &mut signs {
            let pose = match sign {
                Sign::Pearl(i) => state.preview.filter(|(_, v)| v.length_squared() > 0.10).map(|(start, aim)| {
                    let f = (*i as f32 + 1.) / 6.;
                    let mut p = start + Vec3::new(aim.x, 0., aim.y) * f;
                    p.y = surface.height(p).unwrap_or(start.y) + 0.085 + (f * std::f32::consts::PI).sin() * 0.10;
                    Transform::from_translation(p).with_scale(Vec3::splat(0.048 + f * 0.038))
                }),
                Sign::Ripple(i) => strike.and_then(|(p, age)| {
                    let phase = age * 1.6 - f32::from(*i) * 0.29;
                    (0.0..1.).contains(&phase).then(|| {
                        let y = surface.height(p).unwrap_or(p.y) + 0.17 + phase * 0.42;
                        Transform::from_xyz(p.x, y, p.z)
                            .with_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
                            .with_scale(Vec3::splat(0.32 + phase * 0.9))
                    })
                }),
            };
            if let Some(pose) = pose {
                t.set_if_neq(pose);
                vis.set_if_neq(Visibility::Visible);
            } else {
                vis.set_if_neq(Visibility::Hidden);
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use bevy::camera::{CameraProjection, ComputedCameraValues, RenderTargetInfo};
        use bevy::input::{mouse::MouseButtonInput, ButtonState};
        use bevy::window::{CursorMoved, WindowEvent};

        const WINDOW: Entity = Entity::PLACEHOLDER;
        const DOWN: Vec2 = Vec2::new(400., 200.);
        const END: Vec2 = Vec2::new(500., 250.);

        fn right(state: ButtonState) -> WindowEvent {
            WindowEvent::MouseButtonInput(MouseButtonInput { button: MouseButton::Right, state, window: WINDOW })
        }

        fn motion(from: Vec2, position: Vec2) -> WindowEvent {
            WindowEvent::CursorMoved(CursorMoved { window: WINDOW, position, delta: Some(position - from) })
        }

        #[test]
        fn tap_quick_throw_and_split_drag_pick_the_same_loose_ball() {
            let mut world = alife_world::HeadlessScenarioBuilder::new(17)
                .toy("ball", Vec3f::new(2., 0., 2.), true)
                .toy("player-activity-toy", Vec3f::new(1., 0., 2.), false)
                .build()
                .unwrap();
            let ball = world.entity_id("ball").unwrap();
            let frame = LiveBrainPresentationFrameResource::from_authoritative_world(&world).unwrap();
            let surface = creature_grounding::RenderedTerrainSurface::from_meshes([], 0.);
            let terrain = alife_world::WorldTerrain::new(
                alife_world::TerrainData {
                    width: 2,
                    depth: 2,
                    origin_x: 0.,
                    origin_z: 0.,
                    spacing: 8.,
                    heights: vec![0.; 4],
                    obstacles: vec![],
                    water_level: None,
                },
                Default::default(),
            )
            .unwrap();
            let lens = PerspectiveProjection { fov: std::f32::consts::FRAC_PI_2, aspect_ratio: 2., ..default() };
            let camera = Camera {
                computed: ComputedCameraValues {
                    target_info: Some(RenderTargetInfo { physical_size: UVec2::new(800, 400), scale_factor: 1. }),
                    clip_from_view: lens.get_clip_from_view(),
                    ..default()
                },
                ..default()
            };
            let pose = GlobalTransform::from(Transform::from_xyz(2., 4., 2.).looking_to(Vec3::NEG_Y, Vec3::NEG_Z));
            let pick = |at| {
                let ray = camera.viewport_to_world(&pose, at).unwrap();
                sample_fvr03_world_pointer(&ray, None, Some(&terrain), Some(&frame.current), &surface, || None).unwrap()
            };
            let (ground, tile) = pick(END);
            assert_eq!(tile.kind, StableVoxelRefKind::Tile);
            assert!(ground.distance(Vec3::new(4., 0., 3.)) < 0.001);
            let mut hand = god_hand::HandInteraction::default();
            let ground_press = RightPress { origin: END, at: DOWN, lift: false };
            claim_roll(&mut hand, &world, tile, ground_press);
            assert!(!hand.right_claimed && hand.right_press.is_none());

            let mut throws = Vec::new();
            for case in ["tap", "quick", "first_move", "slow"] {
                let split = matches!(case, "first_move" | "slow");
                let mut batch = vec![right(ButtonState::Pressed)];
                if case == "tap" {
                    batch.push(right(ButtonState::Released));
                }
                if case != "slow" {
                    batch.push(motion(DOWN, END));
                }
                if case == "quick" {
                    batch.push(right(ButtonState::Released));
                    batch.push(motion(END, DOWN));
                }
                let cursor = if matches!(case, "quick" | "slow") { DOWN } else { END };
                let mut keys = ButtonInput::default();
                keys.press(KeyCode::ShiftLeft);
                let press = right_button_press(&batch.iter().collect::<Vec<_>>(), WINDOW, cursor, &keys).unwrap();
                let (_, target) = pick(press.origin);
                assert_eq!(target.stable_id, Some(ball));
                let mut hand = god_hand::HandInteraction::default();
                claim_roll(&mut hand, &world, target, press);
                assert!(hand.right_claimed);
                assert_eq!(hand.right_press, Some(press));
                let at = drag_cursor(batch.iter(), WINDOW, cursor, hand.right_press, !split, |_| true).unwrap();
                assert_eq!(at, if matches!(case, "tap" | "slow") { DOWN } else { END });
                hand.ground = Some(pick(at).0);
                let mut mouse = ButtonInput::default();
                mouse.press(MouseButton::Right);
                if !split {
                    mouse.release(MouseButton::Right);
                }
                let mut state = Gesture::default();
                let mut roll = state.advance(&world, &hand, target, &mouse, at, hand.ground);
                if split {
                    assert!(roll.is_none());
                    let expected = if case == "slow" { Vec2::NEG_X } else { Vec2::new(2., 1.) };
                    assert!(state.preview.unwrap().1.distance(expected) < 0.001);
                    assert_eq!(state.anchor, Some((ball, DOWN)));
                    hand.right_press = None;
                    mouse.clear();
                    mouse.release(MouseButton::Right);
                    let mut release = vec![right(ButtonState::Released), motion(END, DOWN)];
                    if case == "slow" {
                        release.insert(0, motion(DOWN, END));
                    }
                    let at = drag_cursor(release.iter(), WINDOW, DOWN, None, true, |_| true).unwrap();
                    assert_eq!(at, END);
                    roll = state.advance(&world, &hand, tile, &mouse, at, Some(pick(at).0));
                }
                let (id, aim) = roll.unwrap();
                assert_eq!(id, ball);
                assert!(state.anchor.is_none() && state.preview.is_none());
                world.roll_player_toy(id, aim.to_array()).unwrap();
                throws.push(aim);
            }
            assert_eq!(throws[0], Vec2::NEG_X);
            assert!(throws[1].distance(Vec2::new(2., 1.)) < 0.001);
            assert_eq!(throws[1], throws[2]);
            assert_eq!(throws[1], throws[3]);
        }

        #[test]
        fn roll_feedback_keeps_the_pear_offer_and_only_reports_world_acceptance() {
            let mut scene = alife_world::HeadlessScenarioBuilder::new(17)
                .toy("ball", Vec3f::new(2., 0., 2.), true)
                .build()
                .unwrap();
            scene.enable_island_v2_for_new_game().unwrap();
            let ball = scene.entity_id("ball").unwrap();
            let pear =
                scene.spawn_player_food(Vec3f::new(97.5, 0., 186.5), alife_world::FoodVariety::LanternPear).unwrap();
            let mut app = care_dock::tests::layout_app(Vec2::new(1280., 720.));
            let w = app.world_mut();
            w.init_resource::<Gesture>();
            w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&scene).unwrap());
            w.resource_mut::<care_dock::State>().pear_offered(pear, &scene);
            for (id, aim, paused, expected) in [
                (pear, [1., 0.], true, "Lantern pear roll queued. Resume time."),
                (ball, [1., 0.], true, "Toy roll queued. Resume time."),
                (ball, [0., 0.], true, "Roll rejected. Try aiming farther away."),
                (ball, [0., 0.], false, "Roll rejected. Try aiming farther away."),
                (ball, [1., 0.], false, ""),
            ] {
                let accepted = scene.roll_player_toy(id, aim).is_ok();
                w.resource_mut::<Gesture>().report(&scene, id, accepted, paused);
                w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = paused;
                care_dock::sync(w);
                let caption = w.query::<&Text>().iter(w).find(|t| t.0.starts_with("Pear placed nearby.")).unwrap();
                assert_eq!(caption.0.lines().nth(1).unwrap_or_default(), expected);
                assert_eq!(w.resource::<care_dock::State>().active_offer(w), Some(pear));
                assert!(w.query::<&status_hud::Control>().iter(w).any(|c| *c == status_hud::Control::FindOffer(pear)));
                assert_eq!(scene.last_player_gift(), Some(pear));
                if accepted && paused {
                    w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = false;
                    care_dock::sync(w);
                    assert!(w.resource::<Gesture>().notice.is_none());
                }
            }
        }

        #[test]
        fn occupied_hand_lift_and_missing_ground_do_not_roll() {
            let world = alife_world::HeadlessScenarioBuilder::new(17)
                .agent("walker", OrganismId(1), Vec3f::ZERO)
                .toy("ball", Vec3f::new(2., 0., 2.), true)
                .build()
                .unwrap();
            let ball = world.entity_id("ball").unwrap();
            let tile = VoxelTileCoord::new(2, 2);
            let target = StableVoxelObjectRef {
                kind: StableVoxelRefKind::Resource,
                stable_id: Some(ball),
                tile: Some(tile),
                chunk: VoxelChunkCoord::for_tile(16, tile),
            };
            let mut mouse = ButtonInput::default();
            mouse.press(MouseButton::Right);
            mouse.release(MouseButton::Right);
            for case in ["leading", "held", "lift", "miss", "left"] {
                let mut hand = god_hand::HandInteraction::default();
                let mut buttons = mouse.clone();
                match case {
                    "leading" => hand.leading = world.entity_id("walker"),
                    "held" => hand.held = Some(ball),
                    "left" => buttons.press(MouseButton::Left),
                    _ => {}
                }
                let press = RightPress { origin: DOWN, at: END, lift: case != "lift" };
                claim_roll(&mut hand, &world, target, press);
                assert_eq!(hand.right_press.is_some(), matches!(case, "miss" | "left"));
                let mut state = Gesture::default();
                let ground = (case != "miss").then_some(Vec3::new(4., 0., 3.));
                assert_eq!(state.advance(&world, &hand, target, &buttons, END, ground), None, "{case}");
                assert!(state.anchor.is_none() && state.preview.is_none());
            }
        }

        #[test]
        fn lost_release_or_crossing_a_control_cannot_supply_an_aim() {
            let up = right(ButtonState::Released);
            let unknown = WindowEvent::CursorMoved(CursorMoved { position: DOWN, delta: None, window: WINDOW });
            assert_eq!(drag_cursor([&up, &unknown].into_iter(), WINDOW, DOWN, None, true, |_| true), None);
            let path = [motion(DOWN, END), motion(END, DOWN), up];
            assert_eq!(drag_cursor(path.iter(), WINDOW, DOWN, None, true, |p| p != END), None);
            assert_eq!(drag_cursor(path[..1].iter(), WINDOW, END, None, true, |_| true), None);
        }
    }
}
