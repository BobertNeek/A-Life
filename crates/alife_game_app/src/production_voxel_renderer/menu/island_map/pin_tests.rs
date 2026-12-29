use super::*;
use bevy::picking::backend::HitData;

fn marker(pin: Pin, name: &str) -> Marker {
    Marker { pin, label: String::new(), accessible: name.into(), uv: Vec2::splat(0.5), urgent: false, ripe: false }
}

fn mounted(pins: &[Marker]) -> (World, Entity, Vec<Entity>) {
    let mut world = World::new();
    world.spawn(Node::default()).with_children(mount);
    let (line, buttons) = add_pins(&mut world, pins);
    (world, line, buttons)
}

fn add_pins(world: &mut World, pins: &[Marker]) -> (Entity, Vec<Entity>) {
    world.insert_resource(Atlas { pins: pins.to_vec(), ..default() });
    world.init_resource::<HoverMap>();
    let mut state = MenuState { screen: Screen::Map, ..default() };
    refresh_pin_rows(&mut state, pins);
    world.insert_resource(state);
    let chart = world.query_filtered::<Entity, With<Chart>>().single(world).unwrap();
    let line = world.query_filtered::<Entity, With<PinReadout>>().single(world).unwrap();
    for (i, m) in pins.iter().enumerate() {
        mount_marker(world, chart, m, MAP.len() + i, &Handle::default());
    }
    let mut buttons = vec![Entity::PLACEHOLDER; pins.len()];
    for (e, b, mut acc, mut vis) in world
        .query_filtered::<(Entity, &MenuButton, &mut AccessibilityNode, &mut InheritedVisibility), With<MarkerNode>>()
        .iter_mut(world)
    {
        acc.clear_hidden();
        *vis = InheritedVisibility::VISIBLE;
        buttons[b.index - MAP.len()] = e;
    }
    (line, buttons)
}

fn caption(world: &mut World, line: Entity) -> &str {
    sync_pin_readout(world);
    &world.get::<Text>(line).unwrap().0
}

fn point_at(world: &mut World, target: Entity) {
    let hit = HitData::new(Entity::PLACEHOLDER, 0.0, None, None);
    world.resource_mut::<HoverMap>().insert(PointerId::Mouse, [(target, hit)].into_iter().collect());
    world.entity_mut(target).insert(UiPointer::Hovered);
}

#[test]
fn only_the_mouse_hit_names_a_pin_and_hover_does_not_travel() {
    let bed = marker(Pin::Garden(VoxelTileCoord::new(95, 190)), "Ripe garden bed");
    let nest = marker(Pin::Shelter(WorldEntityId(2)), "Woven nest bed");
    let (mut world, line, buttons) = mounted(&[bed, nest]);
    let follow = Fvr04ProductionCreatureFollowResource { enabled: true, target_stable_id: Some(WorldEntityId(42)) };
    world.insert_resource(follow);
    world.insert_resource(Fvr03ProductionVoxelSelectionResource { hovered: None, selected: None });
    world.init_resource::<Glide>();
    // Both controls report hover, but only the front one is picked by the mouse.
    point_at(&mut world, buttons[0]);
    assert_eq!(caption(&mut world, line), "Ripe garden bed");
    point_at(&mut world, buttons[1]);
    assert_eq!(caption(&mut world, line), "Woven nest bed");
    let mut outcome = InputOutcome::default();
    handle(&mut world, &mut outcome, true, false, Some(Vec2::ZERO));
    assert!(outcome.resume.is_none());
    assert_eq!(world.resource::<MenuState>().selected, 0);
    assert!(world.resource::<Fvr03ProductionVoxelSelectionResource>().selected.is_none());
    assert_eq!(*world.resource::<Fvr04ProductionCreatureFollowResource>(), follow);
    assert!(world.resource::<Glide>().0.is_none());

    world.resource_mut::<MenuState>().conversation_capture = true;
    assert_eq!(caption(&mut world, line), "");
    world.resource_mut::<MenuState>().conversation_capture = false;
    world.entity_mut(buttons[1]).insert(Visibility::Hidden);
    assert_eq!(caption(&mut world, line), "");
    world.despawn(buttons[1]);
    assert_eq!(caption(&mut world, line), "");
}

#[test]
fn overlapping_pins_keep_pointer_and_keyboard_destinations_distinct() {
    let a = marker(Pin::Creature(WorldEntityId(5)), "Fenn, urgent");
    let b = marker(Pin::Creature(WorldEntityId(8)), "Moss");
    let (mut world, line, buttons) = mounted(&[a.clone(), b.clone()]);
    point_at(&mut world, buttons[1]);
    world.resource_mut::<MenuState>().selected = MAP.len() - 1;
    let press = |state: &mut MenuState, key| {
        let mut kb = ButtonInput::default();
        kb.press(key);
        state.input(&kb, false, false, true, None, false, &[], true, false, LoadAvailability::Unavailable);
    };
    press(&mut world.resource_mut::<MenuState>(), KeyCode::Tab);
    assert_eq!(caption(&mut world, line), "Pointer · Moss     Focus · Fenn, urgent");
    world.resource_mut::<HoverMap>().clear();
    assert_eq!(caption(&mut world, line), "Focus · Fenn, urgent");
    world.resource_mut::<Atlas>().cursor_uv = Some(a.uv);
    assert_eq!(caption(&mut world, line), "");
    world.resource_mut::<Atlas>().focus_row();
    press(&mut world.resource_mut::<MenuState>(), KeyCode::ArrowRight);
    assert_eq!(caption(&mut world, line), "Focus · Moss");

    refresh_pin_rows(&mut world.resource_mut::<MenuState>(), &[b.clone(), a.clone()]);
    assert_eq!(caption(&mut world, line), ""); // stale nodes do not match the new rows
    let mut state = world.resource_mut::<MenuState>();
    assert_eq!(state.selected, MAP.len());
    press(&mut state, KeyCode::Enter);
    assert_eq!(state.map_action.take(), Some(Action::MapPin(b.pin)));
    refresh_pin_rows(&mut state, &[a]);
    assert!(state.selected < MAP.len());
}

#[test]
fn gamepad_focus_follows_the_same_pin_as_confirm_and_respects_visibility() {
    let first = marker(Pin::Egg(WorldEntityId(8)), "Clay ball, awakening");
    let last = marker(Pin::Memorial(WorldEntityId(9)), "Memorial blossom stone");
    let (mut world, line, buttons) = mounted(&[first, last.clone()]);
    let navigate = |world: &mut World, shortcuts| {
        world.resource_mut::<MenuState>().input_with_shortcuts(
            &ButtonInput::default(),
            false,
            false,
            false,
            None,
            false,
            &[],
            true,
            false,
            LoadAvailability::Unavailable,
            shortcuts,
        );
    };
    navigate(&mut world, MenuShortcuts { gp_up: true, ..default() });
    assert_eq!(caption(&mut world, line), "Focus · Memorial blossom stone");
    world.entity_mut(buttons[1]).insert(InheritedVisibility::HIDDEN);
    assert_eq!(caption(&mut world, line), "");
    world.entity_mut(buttons[1]).insert(InheritedVisibility::VISIBLE);
    navigate(&mut world, MenuShortcuts { gp_confirm: true, ..default() });
    assert_eq!(world.resource::<MenuState>().map_action, Some(Action::MapPin(last.pin)));
}

fn bounds(w: &World, entity: Entity) -> Rect {
    let center = w.get::<UiGlobalTransform>(entity).unwrap().affine().transform_point2(Vec2::ZERO);
    Rect::from_center_size(center, w.get::<ComputedNode>(entity).unwrap().size())
}

fn assert_inside(inner: Rect, outer: Rect) {
    assert!(
        inner.size().min_element() > 0.0 && outer.contains(inner.min) && outer.contains(inner.max),
        "{inner:?} outside {outer:?}"
    );
}

fn check_text(w: &World, entity: Entity, area: Rect) {
    let node = bounds(w, entity);
    assert_inside(node, area);
    let layout = w.get::<bevy::text::TextLayoutInfo>(entity).unwrap();
    assert!(!layout.glyphs.is_empty());
    for glyph in &layout.glyphs {
        let size = glyph.atlas_info.rect.size();
        if size.min_element() > 0.0 {
            assert_inside(Rect::from_center_size(node.min + glyph.position, size), area);
        }
    }
}

#[test]
fn compact_places_keep_their_names_and_actions_after_resize() {
    let mut live = alife_world::HeadlessWorld::new(26);
    live.enable_island_v2_for_new_game().unwrap();
    assert!(markers(&live, [false; 4]).is_empty());
    let mut pins = markers(&live, [false, false, false, true]);
    assert_eq!(pins.len(), 14);
    let mut resident = marker(Pin::Creature(WorldEntityId(1)), "Cinder");
    resident.uv = pins.iter().find(|m| m.label == "Nursery").unwrap().uv;
    pins.push(resident);
    let (mut w, line, buttons) = mounted(&pins);
    fit(&mut w, Vec2::new(540., 360.) * 0.85, 1.18);
    let i = buttons.iter().position(|&button| w.get::<Node>(button).unwrap().height == Val::Px(16.)).unwrap();
    let button = buttons[i];
    let action = w.get::<MenuButton>(button).unwrap().action;
    assert_eq!(action, Action::MapPin(pins[i].pin));
    point_at(&mut w, button);
    assert_eq!(caption(&mut w, line), pins[i].accessible);
    assert_eq!(w.resource::<MenuState>().selected, 0);
    let mut state = w.resource_mut::<MenuState>();
    state.input(
        &ButtonInput::default(),
        true,
        true,
        false,
        None,
        false,
        &[(Screen::Map, action)],
        true,
        false,
        LoadAvailability::Unavailable,
    );
    assert_eq!(state.map_action.take(), Some(action));
    state.selected = MAP.len() + i;
    w.resource_mut::<HoverMap>().clear();
    fit(&mut w, Vec2::new(1920., 1080.), 1.0);
    assert_eq!(caption(&mut w, line), format!("Focus · {}", pins[i].accessible));
    assert_eq!(w.get::<Node>(button).unwrap().height, Val::Px(22.));
    let mut kb = ButtonInput::default();
    kb.press(KeyCode::Enter);
    let mut state = w.resource_mut::<MenuState>();
    state.input(&kb, false, false, true, None, false, &[], true, false, LoadAvailability::Unavailable);
    assert_eq!(state.map_action.take(), Some(action));
}

fn check_places(w: &mut World, pins: &[Entity], frame: Rect, square: Rect) {
    let mut named = 0;
    let mut places = 0;
    let river = w.query_filtered::<Entity, With<RiverLabel>>().single(w).unwrap();
    let mut occupied: Vec<_> = pins.iter().map(|&e| bounds(w, e)).collect();
    if w.get::<Node>(river).unwrap().display != Display::None {
        let rect = bounds(w, river);
        assert!(occupied.iter().all(|b| rect.intersect(*b).is_empty()));
        occupied.push(rect);
    }
    for (i, &entity) in pins.iter().enumerate() {
        let button = w.get::<MenuButton>(entity).unwrap();
        let Action::MapPin(Pin::Place(_)) = button.action else { continue };
        places += 1;
        let rect = occupied[i];
        assert_inside(rect, frame);
        assert!(rect.min.y >= square.min.y && rect.max.y <= square.max.y);
        assert!(rect.size().min_element() >= 16.);
        for (j, &other) in occupied.iter().enumerate() {
            assert!(i == j || rect.intersect(other).is_empty(), "{rect:?} overlaps {other:?} on {square:?}");
        }
        let text = w.get::<Children>(entity).unwrap()[0];
        if w.get::<Node>(text).unwrap().display != Display::None {
            check_text(w, text, rect);
            named += 1;
        }
    }
    assert_eq!(places, 14);
    assert!(named > 0);
    if square.width() >= 800. {
        assert_eq!(named, places);
    }
}

#[test]
fn map_controls_and_long_pin_captions_fit_without_moving_the_chart() {
    use crate::player_settings::UiTextSize;
    use crate::production_voxel_renderer::{care_dock, settings_runtime};
    use bevy::app::PropagateSet;
    use bevy::text::{self, FontAtlasSet, LayoutCx, ScaleCx};
    use bevy::ui::{ui_layout_system, widget, ComputedUiRenderTargetInfo};

    let mut live = alife_world::HeadlessWorld::new(26);
    live.enable_island_v2_for_new_game().unwrap();
    live.tend_orchard(VoxelTileCoord::new(95, 190)).unwrap();
    let island = markers(&live, [true; 4]);
    for (width, height, large, percent) in [
        (540., 360., false, 100),
        (540., 360., true, 100),
        (540., 360., true, 85),
        (640., 360., false, 100),
        (640., 360., true, 100),
        (1280., 720., false, 100),
        (1920., 1080., false, 100),
        (1920., 1080., true, 100),
    ] {
        let size = Vec2::new(width, height);
        let mut app = care_dock::tests::layout_app(size);
        // Measure real labels and inspect the resulting glyphs, without a renderer.
        let mut fonts = Assets::<Font>::default();
        fonts.insert(AssetId::default(), Font::from_bytes(text::DEFAULT_FONT_DATA.to_vec())).unwrap();
        app.insert_resource(fonts)
            .init_resource::<LayoutCx>()
            .init_resource::<ScaleCx>()
            .init_resource::<FontAtlasSet>()
            .add_systems(
                PostUpdate,
                (
                    text::load_font_assets_into_font_collection,
                    text::detect_text_needs_rerender,
                    widget::measure_text_system,
                )
                    .chain()
                    .after(PropagateSet::<ComputedUiRenderTargetInfo>::default())
                    .before(ui_layout_system),
            )
            .add_systems(PostUpdate, widget::text_system.after(ui_layout_system));

        let mut settings = settings_runtime::tests::test_state(std::path::Path::new("."));
        settings.draft.display.safe_area_percent = percent;
        settings.draft.accessibility.ui_text_size = if large { UiTextSize::Large } else { UiTextSize::Normal };
        app.insert_resource(settings);
        let w = app.world_mut();
        spawn_ui(w);
        for (root, mut node, mut vis) in w.query::<(&MenuRoot, &mut Node, &mut Visibility)>().iter_mut(w) {
            if root.0 == Screen::Map {
                *vis = Visibility::Inherited;
            } else {
                node.display = Display::None;
            }
        }
        let mut top = marker(Pin::Creature(WorldEntityId(999_001)), &format!("{}, urgent", "W".repeat(32)));
        let mut bottom = marker(Pin::Creature(WorldEntityId(999_002)), &format!("{}, urgent", "M".repeat(32)));
        top.uv.y = 0.0;
        bottom.uv.y = 1.0;
        let mut rows = vec![top.clone(), bottom.clone()];
        rows.extend_from_slice(&island);
        let (line, pins) = add_pins(w, &rows);
        let chart = w.query_filtered::<Entity, With<Chart>>().single(w).unwrap();
        let panel = w.get::<ChildOf>(chart).unwrap().parent();
        let slot = w.get::<ChildOf>(line).unwrap().parent();
        apply_layout(w, size);
        app.update();

        let w = app.world_mut();
        let square = bounds(w, chart);
        let surface = w.query_filtered::<Entity, With<ChartSurface>>().single(w).unwrap();
        assert_eq!(w.get::<ChildOf>(surface).unwrap().parent(), chart);
        assert!(w.get::<ImageNode>(chart).is_none());
        assert_eq!(w.get::<AccessibilityNode>(chart).unwrap().label(), Some("Island terrain"));
        assert!(w.get::<AccessibilityNode>(surface).unwrap().is_hidden());
        let background = bounds(w, surface);
        assert!(background.center().distance(square.center()) < 1.5);
        assert!((background.size() - square.size()).abs().max_element() <= 5.);
        assert!((square.width() - square.height()).abs() <= 1.0 && square.width() >= 110.);
        let frame = bounds(w, panel);
        assert_inside(frame, Rect::from_center_size(size * 0.5, size * (f32::from(percent) * 0.01)));
        assert_inside(square, frame);
        check_places(w, &pins, frame, square);
        let caption_area = bounds(w, slot);
        assert_inside(caption_area, frame);
        assert!(bounds(w, pins[1]).max.y <= caption_area.min.y);
        let mut controls = [Rect::EMPTY; MAP.len()];
        for (e, button, children) in w.query::<(Entity, &MenuButton, &Children)>().iter(w) {
            if button.screen != Screen::Map || button.index >= MAP.len() {
                continue;
            }
            let rect = bounds(w, e);
            assert_inside(rect, frame);
            assert!(rect.height() >= 36. && rect.max.y <= bounds(w, pins[0]).min.y);
            controls[button.index] = rect;
            let label = children.iter().find(|&child| w.get::<Text>(child).is_some()).unwrap();
            assert_eq!(w.get::<Text>(label).unwrap().0, MAP[button.index].1);
            check_text(w, label, rect);
            if let Some(lamp) = children.iter().find(|&child| w.get::<FilterLamp>(child).is_some()) {
                assert_inside(bounds(w, lamp), rect);
                assert!(bounds(w, lamp).max.x < bounds(w, label).min.x);
            }
        }
        assert!(controls.iter().all(|r| r.width() > 0.));
        assert!(controls.windows(2).all(|p| p[0].max.x < p[1].min.x && p[0].min.y == p[1].min.y));

        point_at(w, pins[1]);
        assert_eq!(caption(w, line), bottom.accessible);
        app.update();
        check_text(app.world(), line, caption_area);
        assert_eq!(bounds(app.world(), chart), square);
        let w = app.world_mut();
        w.resource_mut::<MenuState>().selected = MAP.len();
        apply_layout(w, size);
        assert_eq!(caption(w, line), format!("Pointer · {}     Focus · {}", bottom.accessible, top.accessible));
        app.update();
        check_text(app.world(), line, caption_area);
        assert_eq!(bounds(app.world(), chart), square);
        let w = app.world_mut();
        w.resource_mut::<HoverMap>().clear();
        assert_eq!(caption(w, line), format!("Focus · {}", top.accessible));
        app.update();
        check_text(app.world(), line, caption_area);
        assert_eq!(bounds(app.world(), chart), square);
    }
}
