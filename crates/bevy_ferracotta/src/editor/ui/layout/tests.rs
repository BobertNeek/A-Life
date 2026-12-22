use super::*;

#[test]
fn mouse_steps_turn_both_sides_and_undo_without_keys() {
    use crate::editor::tests::{pointer, pointer_fixture};
    for mirrored in [false, true] {
        let (mut app, win, actor, _) = pointer_fixture();
        let w = app.world_mut();
        w.init_resource::<Time<Real>>();
        let input = w.register_system(crate::editor::ui::input);
        let viewport = w.register_system(handle_viewport_sculpt_and_snap);
        let before = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
        let mut s = w.resource_mut::<StudioState>();
        s.selected_attachment = Some(before.attachments[0].id);
        s.selected_mirrored = mirrored;
        let click = |w: &mut World, action: Act| {
            let bp = &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint;
            let cells = layout(
                Vec2::new(1280., 760.),
                w.resource::<StudioState>(),
                w.resource::<StudioFormBank>(),
                w.resource::<CreaturePartRegistry>(),
                bp,
                &default(),
            );
            let cursor =
                cells.iter().find(|c| c.action.as_ref() == Some(&action)).expect("mouse control").rect.center();
            w.resource_mut::<Hud>().items = cells;
            for held in [true, false] {
                pointer(w, win, cursor, held);
                w.run_system(input).unwrap();
                w.run_system(viewport).unwrap();
            }
        };
        click(w, tool(Cmd::Edit(Tool::Rotate)));
        for axis in 0..3 {
            let mut angles = [0.; 3];
            angles[axis] = std::f32::consts::PI / 12.;
            click(w, Act::RotateSelectedPart(angles));
            let bp = &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint;
            let change = bp.attachments[0].rotation_xyz[axis] - before.attachments[0].rotation_xyz[axis];
            let expected = if mirrored && axis != 0 { -angles[axis] } else { angles[axis] };
            assert!((change - expected).abs() < 0.001);
            bp.validate().unwrap();
        }
        for _ in 0..3 {
            click(w, Act::UndoEdit);
        }
        assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint, before);
        assert!(w.resource::<ButtonInput<KeyCode>>().get_pressed().next().is_none());
    }
}

#[test]
fn optional_accept_button_is_reachable_and_separate_from_save_and_cancel() {
    let (mut app, win, actor, _) = crate::editor::tests::pointer_fixture();
    let w = app.world_mut();
    w.init_resource::<Time<Real>>();
    let rules = StudioRules { alternate_accept: Some(("Fire now".into(), "Awaken".into())), ..default() };
    let menu = game::Menu::new(rules, Vec::new(), Some(w.resource::<CreaturePartRegistry>())).unwrap();
    w.resource_mut::<StudioState>().tools.shelf.game = Some(Arc::new(menu));
    for (command, expected) in [
        (Cmd::FinishAlternate, tools::Decision::Alternate),
        (Cmd::Finish(true), tools::Decision::Accept),
        (Cmd::Finish(false), tools::Decision::Cancel),
    ] {
        press(w, actor, win, tool(command));
        assert_eq!(w.resource_mut::<StudioState>().tools.finish.take(), Some(expected));
    }
}

#[test]
fn restricted_layout_has_only_host_controls_and_no_brand_or_file_tips() {
    let mut state = StudioState::initial(PathBuf::new());
    let bank = StudioFormBank::new(CreatureBlueprint::preset_blank());
    let registry = CreaturePartRegistry::starter();
    let rules = StudioRules {
        branding: false,
        forms: false,
        lighting: false,
        part_ids: Some(vec!["eye-round".into()]),
        ..default()
    };
    let menu = Arc::new(game::Menu::new(rules, Vec::new(), Some(&registry)).unwrap());
    state.tools.shelf.game = Some(menu.clone());
    state.active_part_category = "Eyes".into();
    for tab in [StudioTab::Sculpt, StudioTab::Paint, StudioTab::TestDrive] {
        state.active_tab = tab;
        let cells = layout(Vec2::new(1280., 760.), &state, &bank, &registry, &bank.female, &default());
        assert!(cells.iter().any(|c| c.action == Some(tool(Cmd::Finish(true)))));
        assert!(cells.iter().any(|c| c.action == Some(tool(Cmd::Finish(false)))));
        assert!(cells.iter().all(|c| c.action != Some(tool(Cmd::FinishAlternate))));
        for c in &cells {
            if let Some(action) = &c.action {
                assert!(menu.allows(action));
            }
            for word in ["ferracotta", "kilnivore", "sculptiary", "ctrl s", "ctrl o"] {
                assert!(!c.tip.to_lowercase().contains(word), "{}", c.tip);
            }
        }
        if tab == StudioTab::Sculpt {
            let parts: Vec<_> = cells
                .iter()
                .filter_map(|c| match &c.action {
                    Some(Act::SelectPart(id)) => Some(id.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(parts, ["eye-round"]);
        }
    }
}

#[test]
fn gallery_separates_blank_and_basic_plans_and_keeps_saved_cards_clickable() {
    let bank = StudioFormBank::new(CreatureBlueprint::preset_kilnivore());
    let registry = CreaturePartRegistry::starter();
    let mut state = StudioState::initial(PathBuf::new());
    state.open_sculptiary(true);
    for id in ["pip", "bramble", "ochre", "forest", "nova", "riptide", "caldera"] {
        state.tools.shelf.examples.push(samples::Example { id, name: id.into(), icon: default() });
    }
    let starter = |id| tool(Cmd::Shape(files::STARTERS.iter().position(|s| s.id == id).unwrap()));
    let example = |id| file(FileAction::Example(id));
    let featured = [
        starter("kilnivore"),
        example("pip"),
        example("bramble"),
        starter("ripple"),
        example("ochre"),
        example("forest"),
        example("nova"),
        example("riptide"),
        example("caldera"),
    ];
    for n in 0..=11 {
        let size = if n % 2 == 0 { Vec2::new(1280., 760.) } else { Vec2::new(800., 480.) };
        state.tools.plans = false;
        state.tools.page = usize::from(n > 10);
        let cells = layout(size, &state, &bank, &registry, &bank.female, &default());
        let scrim = cells.iter().rposition(|c| c.shape == Shape::Scrim).unwrap();
        let cells = &cells[scrim + 1..];
        let mut previous = cells.iter().find(|c| c.action == Some(starter("blank"))).unwrap().rect.max.x;
        for action in &featured {
            let tile = cells.iter().find(|c| c.action.as_ref() == Some(action)).unwrap();
            assert!(tile.rect.min.x > previous);
            previous = tile.rect.max.x;
        }
        for c in cells.iter().filter(|c| c.action.is_some()) {
            assert!(c.rect.min.min_element() >= 0. && c.rect.max.cmple(size).all());
            let hit = cells.iter().rfind(|b| b.rect.contains(c.rect.center())).unwrap();
            assert_eq!(hit.action, c.action);
            assert!(!c.tip.is_empty());
        }
        assert_eq!(
            cells.iter().filter(|c| matches!(c.action, Some(Act::Tool(Cmd::File(FileAction::Choose(_)))))).count(),
            n - state.tools.page * 10
        );
        assert_eq!(cells.iter().any(|c| c.action == Some(tool(Cmd::Page(-1)))), n > 10);
        assert!(!cells.iter().any(|c| c.action == Some(starter("biped"))));
        state.tools.plans = true;
        let plans = layout(size, &state, &bank, &registry, &bank.female, &default());
        for action in [tool(Cmd::Plans), starter("blank"), tool(Cmd::Gallery)] {
            let button = |items: &[Cell]| items.iter().rfind(|c| c.action.as_ref() == Some(&action)).unwrap().rect;
            assert_eq!(button(cells), button(&plans), "switching shelves must keep the controls still");
        }
        for id in ["biped", "quadruped", "serpent", "glider", "blank"] {
            assert!(plans.iter().any(|c| c.action == Some(starter(id))));
        }
        state.tools.cards.push(files::Entry { title: format!("Card {n}"), icon: default(), path: default() });
    }
}

#[test]
fn mouse_only_drag_options_and_shortcuts_have_reachable_controls() {
    use crate::editor::tests::{pointer, pointer_fixture};
    use tools::DragMode::*;
    let (mut app, win, actor, joint) = pointer_fixture();
    let w = app.world_mut();
    w.init_resource::<Time<Real>>();
    let input = w.register_system(crate::editor::ui::input);
    let viewport = w.register_system(handle_viewport_sculpt_and_snap);
    let event = |w: &mut World, p, held| {
        pointer(w, win, p, held);
        w.run_system(input).unwrap();
        w.run_system(viewport).unwrap();
    };
    let choose = |w: &mut World, action: Act| {
        let bp = &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint;
        let cells = layout(
            Vec2::new(1280., 760.),
            w.resource::<StudioState>(),
            w.resource::<StudioFormBank>(),
            w.resource::<CreaturePartRegistry>(),
            bp,
            &default(),
        );
        let rect = cells.iter().find(|c| c.action.as_ref() == Some(&action)).expect("mouse option").rect;
        w.resource_mut::<Hud>().items = cells;
        event(w, rect.center(), true);
        event(w, rect.center(), false);
    };
    choose(w, tool(Cmd::Edit(Tool::Body)));
    choose(w, tool(Cmd::ToggleExtras));
    for option in [Join, Free, Separate, Copy] {
        choose(w, tool(Cmd::Drag(option)));
        assert_eq!(w.resource::<StudioState>().tools.modifier, Some(option));
    }
    let count = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.attachments.len();
    event(w, joint, true);
    event(w, joint + Vec2::X * 16., false);
    assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.attachments.len(), count + 1);
    choose(w, tool(Cmd::Edit(Tool::Move)));
    let state = w.resource::<StudioState>();
    assert_eq!(state.tools.modifier, None);
    assert!(state.selected_attachment.is_some());
    choose(w, tool(Cmd::ToggleExtras));
    for option in [Copy, Free, Separate] {
        choose(w, tool(Cmd::Drag(option)));
        choose(w, tool(Cmd::Drag(option)));
        assert_eq!(w.resource::<StudioState>().tools.modifier, None);
    }
    choose(w, Act::SwitchTab(StudioTab::TestDrive));
    choose(w, tool(Cmd::Sprint));
    assert!(w.resource::<StudioState>().tools.sprint && w.resource::<StudioState>().tools.arena);
    choose(w, tool(Cmd::Jump));
    assert!(w.resource::<StudioState>().tools.jump);
    assert!(w.resource::<ButtonInput<KeyCode>>().get_pressed().next().is_none());
}

#[test]
fn every_bundled_shape_is_reachable_and_a_mouse_drop_saves_a_personal_copy() {
    use crate::editor::tests::{pointer, pointer_fixture};
    use std::sync::OnceLock;
    static TEST_CARD: OnceLock<Vec<u8>> = OnceLock::new();
    static TEST_SET: OnceLock<StudioSamples> = OnceLock::new();
    let sample = TEST_SET.get_or_init(|| {
        let bytes = TEST_CARD.get_or_init(|| {
            let mut bp = CreatureBlueprint::preset_biped();
            bp.name = "Cinder".into();
            encode_card(&bp).unwrap()
        });
        static PAIRS: OnceLock<[(&'static str, &'static [u8]); 1]> = OnceLock::new();
        StudioSamples::new(PAIRS.get_or_init(|| [("cinder", bytes.as_slice())]))
    });
    let (mut app, win, actor, _) = pointer_fixture();
    let w = app.world_mut();
    w.init_resource::<Time<Real>>();
    w.init_resource::<Assets<Image>>();
    w.init_resource::<Messages<bevy::window::FileDragAndDrop>>();
    w.insert_resource(sample.clone());
    let generate = w.register_system(samples::prepare);
    let start = std::time::Instant::now();
    while w.resource::<StudioState>().tools.shelf.examples.is_empty() {
        w.run_system(generate).unwrap();
        assert!(start.elapsed().as_secs() < 20);
        std::thread::yield_now();
    }
    let size = Vec2::new(1280., 760.);
    let refresh = |w: &mut World| {
        let cells = layout(
            size,
            w.resource::<StudioState>(),
            w.resource::<StudioFormBank>(),
            w.resource::<CreaturePartRegistry>(),
            &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint,
            &default(),
        );
        w.resource_mut::<Hud>().items = cells;
    };
    let hud = w.register_system(crate::editor::ui::input);
    let viewport = w.register_system(handle_viewport_sculpt_and_snap);
    let update = w.register_system(files::update);
    let at = |w: &World, action: Act| {
        w.resource::<Hud>().items.iter().find(|c| c.action.as_ref() == Some(&action)).unwrap().rect.center()
    };
    let event = |w: &mut World, p, held| {
        pointer(w, win, p, held);
        w.run_system(hud).unwrap();
        w.run_system(viewport).unwrap();
    };
    let click = |w: &mut World, action: Act| {
        refresh(w);
        let p = at(w, action);
        event(w, p, true);
        event(w, p, false);
    };
    let drain = |w: &mut World| {
        let start = std::time::Instant::now();
        while w.resource::<StudioState>().tools.gallery || w.resource::<StudioState>().tools.pending.is_some() {
            w.run_system(update).unwrap();
            assert!(start.elapsed().as_secs() < 20);
            std::thread::yield_now();
        }
    };
    let base = w.resource::<StudioState>().save_path.clone();
    let shelf = base.with_file_name("Parts");
    assert!(!shelf.exists());
    click(w, tool(Cmd::Gallery));
    click(w, file(FileAction::Example("cinder")));
    drain(w);
    assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.name, "Cinder");
    click(w, tool(Cmd::Gallery));
    click(w, tool(Cmd::Shape(files::STARTERS.iter().position(|s| s.id == "blank").unwrap())));
    drain(w);
    assert_eq!(w.resource::<StudioState>().tools.edit, Tool::Body);
    let mut found = std::collections::BTreeSet::new();
    click(w, tool(Cmd::Categories));
    refresh(w);
    let categories: Vec<_> = w
        .resource::<Hud>()
        .items
        .iter()
        .filter_map(|item| match &item.action {
            Some(Act::SelectPartCategory(cat)) if cat != library::CATEGORY => Some(cat.clone()),
            _ => None,
        })
        .collect();
    for category in categories {
        let mut state = w.resource_mut::<StudioState>();
        state.active_part_category = category;
        state.tools.category_open = false;
        state.tools.parts_page = 0;
        loop {
            refresh(w);
            let hud = w.resource::<Hud>();
            found.extend(hud.items.iter().filter_map(|item| match &item.action {
                Some(Act::SelectPart(id)) => Some(id.clone()),
                _ => None,
            }));
            let Some(page) = hud
                .items
                .iter()
                .filter_map(|c| match c.action {
                    Some(Act::Tool(Cmd::Browse(page))) if page > w.resource::<StudioState>().tools.parts_page => {
                        Some(page)
                    }
                    _ => None,
                })
                .min()
            else {
                break;
            };
            w.resource_mut::<StudioState>().tools.parts_page = page;
        }
    }
    let parts = sample.parts().unwrap();
    for key in parts.keys() {
        assert!(found.contains(key), "missing {key}");
    }
    let (key, item) = parts.iter().find(|(_, item)| item.category() == ferracotta_core::PartCategory::Eyes).unwrap();
    w.resource_mut::<StudioState>().active_part_category = "Eyes".into();
    w.resource_mut::<StudioState>().tools.parts_page = 0;
    refresh(w);
    let p = at(w, Act::SelectPart(key.clone()));
    event(w, p, true);
    // Project a point inside this starter's small, low torso. The test
    // camera is fixed, unlike the auto-framing desktop camera.
    let mut cameras = w.query_filtered::<(&Camera, &GlobalTransform), With<StudioCamera>>();
    let (cam, view) = cameras.single(w).unwrap();
    let bp = &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint;
    let driver = w.get::<CreatureAnimationDriver>(actor).unwrap();
    let pose = solve_creature_pose(bp, driver.activity, driver.time_sec, driver.speed, driver.ground_y);
    let world = crate::runtime::visual_transform(driver, &pose)
        .transform_point(Vec3::from_array(pose.spine_positions[1]) + Vec3::X * 0.035);
    let drop_point = cam.world_to_viewport(view, world).unwrap();
    event(w, drop_point, true);
    assert!(w.resource::<StudioState>().hover_snap.is_some());
    event(w, drop_point, false);
    assert_eq!(w.resource::<StudioState>().tools.edit, Tool::Move);
    let bp = &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint;
    assert_eq!(bp.attachments.len(), 1);
    assert_eq!(bp.attachments[0].part_id, item.part.part_id);
    assert_eq!(PartLibrary::new(base.parent().unwrap()).open(&item.key()).unwrap(), *item);
}

fn controls(w: &World, actor: Entity) -> Vec<Cell> {
    layout(
        Vec2::new(1280., 760.),
        w.resource::<StudioState>(),
        w.resource::<StudioFormBank>(),
        w.resource::<CreaturePartRegistry>(),
        &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint,
        w.get::<CreatureAnimationDriver>(actor).unwrap(),
    )
}

fn press(w: &mut World, actor: Entity, win: Entity, action: Act) {
    let cells = controls(w, actor);
    let pos = cells
        .iter()
        .rfind(|c| c.action.as_ref() == Some(&action))
        .unwrap_or_else(|| panic!("missing control {action:?}"))
        .rect
        .center();
    let hit = cells.iter().rfind(|b| b.rect.contains(pos)).unwrap();
    assert_eq!(hit.action, Some(action));
    w.resource_mut::<Hud>().items = cells;
    for down in [true, false] {
        crate::editor::tests::pointer(w, win, pos, down);
        w.run_system_cached(crate::editor::ui::input).unwrap();
    }
}

#[test]
fn material_swatches_have_unique_labels_and_distinct_shading_at_brush_size() {
    let mut labels = std::collections::HashSet::new();
    for surface in SurfaceTexture::ALL {
        let label = Art::Surface(surface, [0; 3]).swatch_label().unwrap();
        assert!(!label.is_empty() && labels.insert(label));
    }
    for tint in [[0; 3], [255; 3], [35, 172, 151]] {
        let icons = SurfaceTexture::ALL.map(|surface| {
            let rgba = material::pixels(surface, tint);
            assert_eq!(rgba.len(), 128 * 128 * 4);
            // Sample luminance at the small material brush's display size.
            let mut shades = Vec::new();
            for y in 0..36 {
                for x in 0..36 {
                    let i = ((2 * y + 1) * 128 / 72 * 128 + (2 * x + 1) * 128 / 72) * 4;
                    let [r, g, b] = [rgba[i], rgba[i + 1], rgba[i + 2]].map(u16::from);
                    shades.push((r + 2 * g + b) / 4);
                }
            }
            shades
        });
        for (i, a) in icons.iter().enumerate() {
            for (j, b) in icons[..i].iter().enumerate() {
                let changed = a.iter().zip(b).filter(|(x, y)| x.abs_diff(**y) > 25).count();
                assert!(
                    changed > 120,
                    "{:?} resembles {:?} at {tint:?}",
                    SurfaceTexture::ALL[i],
                    SurfaceTexture::ALL[j]
                );
            }
        }
    }
}

#[test]
fn part_finish_cannot_erase_body_strokes_or_recolor_the_coat_even_after_undo() {
    let (mut app, win, actor, _) = crate::editor::tests::pointer_fixture();
    let w = app.world_mut();
    w.init_resource::<Time<Real>>();
    w.get_mut::<CreatureBlueprintComponent>(actor).unwrap().blueprint.design.paint.push(ferracotta_core::Stamp {
        target: None,
        center: [0., 0.4, 0.],
        angle: 0.,
        radius: 0.11,
        rgb: [20, 100, 8],
        bilateral: true,
        strength: 0.95,
        kind: BrushKind::Color,
    });
    let get = |world: &World| world.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    let before = get(w);
    let click = |w: &mut World, action| press(w, actor, win, action);
    click(w, Act::SwitchTab(StudioTab::Paint));
    click(w, tool(Cmd::PartPaint));
    let color = COLOR_SWATCHES[5];
    let swatch = tool(Cmd::SetColor(color));
    let clear = tool(Cmd::ClearPaint);
    assert!(!controls(w, actor).iter().any(|c| matches!(
        c.action,
        Some(Act::ApplyTheme(_) | Act::SetPattern(_) | Act::SelectPaintChannel(_) | Act::ToggleWhiteBelly)
    )));
    for selection in [None, Some(u32::MAX)] {
        w.resource_mut::<StudioState>().selected_attachment = selection;
        for action in [clear.clone(), swatch.clone(), Act::SetSurface(SurfaceTexture::Chitin), tool(Cmd::PickColor)] {
            click(w, action);
            assert!(w.resource::<StudioHistory>().undo_stack.is_empty());
            assert_eq!(get(w), before);
            assert!(!w.resource::<StudioState>().tools.dropper);
        }
    }
    w.resource_mut::<StudioState>().selected_attachment = Some(before.attachments[0].id);
    click(w, swatch.clone());
    click(w, Act::SetSurface(SurfaceTexture::Chitin));
    let finished = get(w);
    assert_eq!(finished.attachments[0].design.pigment, Some(color));
    assert_eq!(finished.attachments[0].design.surface, Some(SurfaceTexture::Chitin));
    click(w, Act::UndoEdit);
    assert_eq!(get(w).attachments[0].design.pigment, Some(color));
    assert_eq!(get(w).attachments[0].design.surface, None);
    click(w, Act::RedoEdit);
    assert_eq!(get(w), finished);
    w.resource_mut::<StudioState>().selected_attachment = Some(before.attachments[0].id);
    assert_eq!(finished.attachments[1..], before.attachments[1..]);
    assert_eq!(finished.design, before.design);
    assert_eq!(finished.coat, before.coat);
    click(w, clear.clone());
    assert_eq!(get(w).attachments[0].design.pigment, None);
    assert_eq!(get(w).attachments[0].design.surface, None);
    assert_eq!(get(w).design, before.design);
    click(w, Act::UndoEdit);
    click(w, clear.clone());
    assert_eq!(get(w), finished);
    click(w, tool(Cmd::Brush(Some(BrushKind::Wet))));
    click(w, swatch);
    assert_eq!(w.resource::<StudioState>().tools.brush, Some(BrushKind::Color));
    assert_eq!(get(w), finished);
    click(w, clear);
    assert!(get(w).design.paint.is_empty());
    click(w, Act::UndoEdit);
    assert_eq!(get(w), finished);
}

#[test]
fn brightness_drag_through_black_retains_hue_and_uses_one_undo() {
    let (mut app, win, actor, _) = crate::editor::tests::pointer_fixture();
    let w = app.world_mut();
    w.init_resource::<Time<Real>>();
    let click = |w: &mut World, action| press(w, actor, win, action);
    click(w, Act::SwitchTab(StudioTab::Paint));
    click(w, Act::SelectPaintChannel(PaintChannel::Iris));
    click(w, tool(Cmd::SetColor(COLOR_SWATCHES[10])));
    click(w, tool(Cmd::CustomColor));
    let before = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    let history = w.resource::<StudioHistory>().undo_stack.len();
    for (u, y, down) in [(0.9, 0., true), (-0.05, 0., true), (0.2, 0., true), (1.1, -45., true), (0.6, -65., false)] {
        let cells = controls(w, actor);
        let rect = cells.iter().find(|c| c.art == Some(Art::Value)).unwrap().rect;
        w.resource_mut::<Hud>().items = cells;
        crate::editor::tests::pointer(w, win, Vec2::new(rect.min.x + u * rect.width(), rect.center().y + y), down);
        w.run_system_cached(crate::editor::ui::input).unwrap();
        let color = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.coat.iris_rgb;
        if u < 0. {
            assert_eq!(color, [0; 3]);
        } else if u > 1. {
            assert_eq!(color[1], 255);
        }
    }
    let [r, g, b] = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.coat.iris_rgb;
    assert!(g > r && g > b && (152..=154).contains(&g));
    assert_eq!(w.resource::<StudioHistory>().undo_stack.len(), history + 1);
    click(w, Act::UndoEdit);
    assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint, before);
}

#[test]
fn studio_buttons_are_reachable_at_small_tall_and_wide_window_sizes() {
    let bank = StudioFormBank::new(CreatureBlueprint::preset_kilnivore());
    let registry = CreaturePartRegistry::starter();
    let mut state = StudioState::initial(PathBuf::new());
    state.selected_attachment = Some(bank.female.attachments[0].id);
    for (width, height) in [(480, 320), (960, 600), (1280, 760), (1920, 1080), (600, 900), (2160, 900)] {
        let size = Vec2::new(width as f32, height as f32);
        let check = |s: &StudioState| {
            let items = layout(size, s, &bank, &registry, &bank.female, &default());
            for cell in items.iter().filter(|c| c.action.is_some()) {
                let pos = cell.rect.center();
                assert!(
                    cell.rect.min.min_element() >= 0. && cell.rect.max.cmple(size + Vec2::splat(0.01)).all(),
                    "off screen at {size:?}: {cell:?}"
                );
                let top = items.iter().rfind(|c| c.rect.contains(pos)).unwrap();
                assert_eq!(top.action, cell.action, "covered at {size:?}: {cell:?} by {top:?}");
                assert!(!cell.tip.is_empty(), "unlabeled {cell:?}");
                if cell.rect.max.x > size.x - 95. * scale(size) {
                    let tip = Vec2::new(280., 40.) * scale(size);
                    let origin = tip_origin(size, pos, tip, &items);
                    let bounds = Rect::from_corners(origin, origin + tip);
                    assert!(bounds.max.cmple(size).all() && !bounds.contains(pos));
                    assert!(
                        !items.iter().any(|c| c.action.is_some() && bounds.contains(c.rect.center())),
                        "tooltip for {cell:?} conceals another tool at {size:?}"
                    );
                }
            }
        };
        state.active_tab = StudioTab::Sculpt;
        for tool in [Tool::Move, Tool::Body, Tool::Size, Tool::Rotate, Tool::Morph] {
            state.tools.edit = tool;
            for extra in [false, true] {
                state.tools.extras = extra;
                check(&state);
            }
        }
        state.tools.extras = false;
        state.active_tab = StudioTab::Paint;
        for (target, brush) in [(false, None), (true, None), (false, Some(BrushKind::Color))] {
            state.tools.part_paint = target;
            state.tools.brush = brush;
            for picker in [false, true] {
                state.tools.picker = picker;
                check(&state);
            }
        }
        state.tools.part_paint = false;
        state.tools.brush = None;
        for page in [palette::Page::Patterns, palette::Page::Materials, palette::Page::Brushes] {
            state.tools.kit.page = page;
            check(&state);
        }
        state.tools.kit.page = palette::Page::Colors;
        state.active_tab = StudioTab::TestDrive;
        check(&state);
    }
}

#[test]
fn drive_buttons_override_a_walk_or_dance_and_leave_the_model_unchanged() {
    use std::time::Duration;
    let (mut app, win, actor, _) = crate::editor::tests::pointer_fixture();
    let w = app.world_mut();
    w.init_resource::<Time<Real>>();
    w.init_resource::<Time>();
    w.resource_mut::<Time>().advance_by(Duration::from_millis(16));
    w.entity_mut(actor).insert(Transform::IDENTITY);
    let original = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    let drive = w.register_system(drive::update);
    let click = |w: &mut World, action| {
        press(w, actor, win, action);
        w.run_system(drive).unwrap();
    };
    click(w, Act::SwitchTab(StudioTab::TestDrive));
    click(w, tool(Cmd::Arena));
    click(w, tool(Cmd::Sprint));
    for down in [true, false] {
        crate::editor::tests::pointer(w, win, Vec2::new(510., 560.), down);
        w.run_system_cached(crate::editor::ui::input).unwrap();
        w.run_system(drive).unwrap();
    }
    let at = *w.get::<Transform>(actor).unwrap();
    assert!(at.translation.xz().length() > 0.01);
    assert_eq!(w.get::<CreatureAnimationDriver>(actor).unwrap().speed, 1.);
    click(w, tool(Cmd::Dance));
    assert_eq!(w.get::<Transform>(actor).unwrap().translation.xz(), at.translation.xz());
    assert_eq!(w.get::<CreatureAnimationDriver>(actor).unwrap().activity, AnimationActivity::Signaling);
    let mut count = (0, 0);
    for entry in controls(w, actor) {
        match entry.action {
            Some(a @ Act::SetActivity(activity, speed)) => {
                click(w, tool(Cmd::Sing));
                click(w, a);
                w.run_system(drive).unwrap();
                let d = w.get::<CreatureAnimationDriver>(actor).unwrap();
                assert_eq!((d.activity, d.speed), (activity, speed));
                assert!(!w.resource::<StudioState>().tools.sing);
                count.0 += 1;
            }
            Some(a @ Act::Tool(Cmd::Emotion(e))) => {
                click(w, a);
                assert_eq!(w.get::<CreatureAnimationDriver>(actor).unwrap().expression, e);
                count.1 += 1;
            }
            _ => {}
        }
    }
    assert_eq!(count, (11, 8));
    click(w, Act::TogglePause);
    assert!(w.get::<CreatureAnimationDriver>(actor).unwrap().paused);
    click(w, Act::ToggleTurntableSpin);
    let d = w.get::<CreatureAnimationDriver>(actor).unwrap();
    assert!(!d.paused && d.turntable_spin_rad_per_sec > 0.);
    click(w, tool(Cmd::Jump));
    assert!(w.get::<Transform>(actor).unwrap().translation.y > 0.);
    click(w, tool(Cmd::Companion));
    assert_eq!(w.query_filtered::<Entity, With<drive::Follower>>().iter(w).count(), 1);
    click(w, tool(Cmd::Home));
    assert_eq!(w.get::<Transform>(actor).unwrap().translation, Vec3::ZERO);
    click(w, Act::SwitchTab(StudioTab::Sculpt));
    let drv = w.get::<CreatureAnimationDriver>(actor).unwrap();
    assert_eq!(drv.activity, AnimationActivity::Idle);
    assert_eq!(drv.grip, 0.0);
    assert_eq!(drv.speed, 0.0);
    assert_eq!(w.query_filtered::<Entity, With<drive::Follower>>().iter(w).count(), 0);
    assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint, original);
    assert!(w.resource::<StudioHistory>().undo_stack.is_empty());
}

#[test]
fn a_name_typed_in_sculptiary_round_trips_on_all_forms_and_undo_does_not_change_the_model() {
    use bevy::input::{
        keyboard::{Key, KeyboardInput},
        ButtonState,
    };
    let (mut app, win, actor, _) = crate::editor::tests::pointer_fixture();
    let w = app.world_mut();
    w.init_resource::<Time<Real>>();
    let original = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    w.resource_mut::<StudioFormBank>().load_from_blueprint(original.clone());
    let click = |w: &mut World, action| press(w, actor, win, action);
    let type_name = |w: &mut World, text: &str| {
        w.write_message(KeyboardInput {
            window: win,
            key_code: KeyCode::KeyG,
            state: ButtonState::Pressed,
            logical_key: Key::Character(text.into()),
            text: Some(text.into()),
            repeat: false,
        });
        w.run_system_cached(handle_keyboard_shortcuts).unwrap();
    };
    click(w, Act::SwitchForm(CreatureFormId::Elder));
    click(w, tool(Cmd::Gallery));
    click(w, tool(Cmd::Name));
    type_name(w, "Maybe");
    click(w, tool(Cmd::EndName(false)));
    assert_eq!(w.resource::<StudioFormBank>().female.name, original.name);
    assert!(w.resource::<StudioHistory>().undo_stack.is_empty());
    click(w, tool(Cmd::Name));
    type_name(w, "  ");
    click(w, tool(Cmd::EndName(true)));
    assert!(w.resource::<StudioState>().tools.rename.is_some());
    type_name(w, "Génie");
    click(w, tool(Cmd::EndName(true)));
    let bank = w.resource::<StudioFormBank>();
    let saved = decode_card(&encode_card(&bank.pack_for_save()).unwrap()).unwrap();
    let forms = StudioFormBank::new(saved);
    for f in CreatureFormId::ALL {
        assert_eq!(forms.get_form(f).name, "Génie");
    }
    assert_eq!(w.resource::<StudioHistory>().undo_stack.len(), 1);
    click(w, tool(Cmd::Gallery));
    click(w, Act::UndoEdit);
    let bank = w.resource::<StudioFormBank>();
    assert_eq!(bank.female, original);
    assert_eq!(bank.active_form, CreatureFormId::Elder);
    assert_eq!(bank.elder, w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint);
    click(w, Act::RedoEdit);
    assert_eq!(w.resource::<StudioFormBank>().female.name, "Génie");
}

#[test]
fn build_can_breed_a_saved_five_form_creature_with_a_starter_then_undo() {
    let (mut app, win, actor, _) = crate::editor::tests::pointer_fixture();
    let w = app.world_mut();
    w.init_resource::<Time<Real>>();
    w.init_resource::<Assets<Image>>();
    w.init_resource::<Messages<bevy::window::FileDragAndDrop>>();
    let update = w.register_system(files::update);
    let click = |w: &mut World, action| press(w, actor, win, action);
    let wait_for = |w: &mut World, ready: fn(&StudioState) -> bool| {
        let start = std::time::Instant::now();
        while !ready(w.resource::<StudioState>()) {
            w.run_system(update).unwrap();
            assert!(start.elapsed().as_secs() < 20, "{:?}", w.resource::<StudioState>().tools.notice);
            std::thread::yield_now();
        }
    };
    let initial = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    w.resource_mut::<StudioFormBank>().load_from_blueprint(initial.clone());
    click(w, Act::SwitchTab(StudioTab::Paint));
    for (i, form) in CreatureFormId::ALL.into_iter().enumerate() {
        click(w, Act::SwitchForm(form));
        click(w, Act::SelectPaintChannel(PaintChannel::Accent));
        click(w, tool(Cmd::SetColor(COLOR_SWATCHES[i + 5])));
    }
    click(w, Act::SwitchTab(StudioTab::Sculpt));
    click(w, tool(Cmd::Gallery));
    click(w, file(FileAction::Stash));
    wait_for(w, |s| s.sculptiary_ready() && s.tools.cards.len() == 1);
    let card = w.resource::<StudioState>().tools.cards[0].path.clone();
    let saved = files::read(&card).unwrap();
    let bank = StudioFormBank::new(saved.clone());
    for (i, form) in CreatureFormId::ALL.into_iter().enumerate() {
        assert_eq!(bank.get_form(form).coat.accent_rgb, COLOR_SWATCHES[i + 5]);
    }
    click(w, tool(Cmd::Gallery));
    let before_autogen = w.resource::<StudioFormBank>().clone();
    click(w, tool(Cmd::PromptAutoGen));
    assert!(w.resource::<StudioState>().tools.confirm_autogen);
    click(w, tool(Cmd::CancelAutoGen));
    assert!(!w.resource::<StudioState>().tools.confirm_autogen);
    assert_eq!(w.resource::<StudioFormBank>().clone(), before_autogen);
    click(w, tool(Cmd::PromptAutoGen));
    click(w, Act::AutoGenAllForms);
    assert!(!w.resource::<StudioState>().tools.confirm_autogen);
    // Active form (Elder) stays untouched; the other four forms rebuild from it.
    let after_autogen = w.resource::<StudioFormBank>();
    assert_eq!(after_autogen.active_form, CreatureFormId::Elder);
    assert_eq!(after_autogen.elder.coat.accent_rgb, COLOR_SWATCHES[9]);
    assert_ne!(after_autogen.female.coat.accent_rgb, COLOR_SWATCHES[6]);
    assert_ne!(after_autogen.baby.coat.accent_rgb, COLOR_SWATCHES[5]);
    click(w, Act::UndoEdit);
    let current = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    assert_eq!(current.coat.accent_rgb, COLOR_SWATCHES[9]);
    assert_eq!(w.resource::<StudioFormBank>().female.coat.accent_rgb, COLOR_SWATCHES[6]);
    click(w, Act::SwitchTab(StudioTab::TestDrive));
    assert!(!controls(w, actor).iter().any(|c| matches!(c.action, Some(Act::Tool(Cmd::Parent(_) | Cmd::Breed)))));
    click(w, Act::SwitchTab(StudioTab::Sculpt));
    click(w, tool(Cmd::Parent(0)));
    click(w, file(FileAction::Choose(files::STARTERS.len())));
    wait_for(w, |s| s.tools.parents[0].is_some());
    click(w, tool(Cmd::Gallery));
    click(w, tool(Cmd::Parent(1)));
    click(w, tool(Cmd::Shape(files::STARTERS.iter().position(|s| s.id == "kilnivore").unwrap())));
    wait_for(w, |s| s.tools.parents[1].is_some());
    click(w, tool(Cmd::Gallery));
    assert!(!w.resource::<StudioState>().tools.gallery);
    for parent in 0..2 {
        let cells = controls(w, actor);
        let slot = cells.iter().find(|c| c.action == Some(tool(Cmd::Parent(parent)))).unwrap();
        assert!(slot.active && matches!(slot.art, Some(Art::Portrait(_))));
    }
    assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint, current);
    let before = w.resource::<StudioHistory>().undo_stack.len();
    click(w, tool(Cmd::Breed));
    let state = w.resource::<StudioState>();
    assert!(!state.tools.gallery && state.tools.frame && state.tools.parent.is_none());
    assert_eq!(state.active_tab, StudioTab::Sculpt);
    assert_eq!(w.resource::<StudioHistory>().undo_stack.len(), before + 1);
    w.resource::<StudioFormBank>().pack_for_save().validate().unwrap();
    click(w, Act::UndoEdit);
    let mut restored = w.resource::<StudioFormBank>().clone();
    restored.store_current(&w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint);
    assert_eq!(restored.pack_for_save(), saved);
}

#[test]
fn quick_help_and_tooltips_stay_current() {
    let sculpt_help = super::super::shortcuts(StudioTab::Sculpt, None);
    assert!(sculpt_help.contains("Move   Drag parts, joints, or spine"));
    assert!(sculpt_help.contains("Resize  (S)"));
    assert!(sculpt_help.contains("Ctrl P  Save part"));
    assert!(!sculpt_help.contains("Choose Body to edit this limb"));
    let drive_help = super::super::shortcuts(StudioTab::TestDrive, None);
    assert!(drive_help.contains("Space  Jump"));
    assert!(drive_help.contains("Shift  Run"));
}

#[test]
fn confirm_autogen_modal_reaches_both_buttons_across_window_sizes() {
    let mut bank = StudioFormBank::new(CreatureBlueprint::preset_kilnivore());
    let registry = CreaturePartRegistry::starter();
    let mut state = StudioState::initial(PathBuf::new());
    state.tools.confirm_autogen = true;
    for form in CreatureFormId::ALL {
        bank.active_form = form;
        for (width, height) in [(480, 320), (960, 600), (1280, 760), (1920, 1080), (600, 900), (2160, 900)] {
            let size = Vec2::new(width as f32, height as f32);
            let items = layout(size, &state, &bank, &registry, &bank.get_form(form), &default());
            let cancel = items.iter().find(|c| c.action == Some(tool(Cmd::CancelAutoGen))).unwrap();
            let confirm = items.iter().find(|c| c.action == Some(Act::AutoGenAllForms)).unwrap();
            let prompt = items.iter().find(|c| matches!(c.art, Some(Art::Prompt { .. }))).unwrap();
            if let Some(Art::Prompt { title, body }) = &prompt.art {
                assert_eq!(title, "Are you sure?");
                assert!(body.contains(form.label()), "{body} missing {}", form.label());
            }
            assert!(cancel.rect.intersect(confirm.rect).is_empty(), "buttons overlap at {size:?}");
            for cell in [cancel, confirm] {
                let pos = cell.rect.center();
                assert!(cell.rect.min.min_element() >= 0. && cell.rect.max.cmple(size + Vec2::splat(0.01)).all());
                assert_eq!(items.iter().rfind(|c| c.rect.contains(pos)).unwrap().action, cell.action);
                assert!(!cell.tip.is_empty());
            }
        }
    }
}

#[test]
fn paint_tabs_apply_surface_pattern_layers_and_color_locks() {
    use crate::editor::palette::{Action as P, Knob, Page};
    let (mut app, win, actor, _) = crate::editor::tests::pointer_fixture();
    let w = app.world_mut();
    w.init_resource::<Time<Real>>();
    let click = |w: &mut World, action| press(w, actor, win, action);
    let kit = |p| tool(Cmd::Paint(p));
    let get = |w: &World| w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    click(w, Act::SwitchTab(StudioTab::Paint));
    let start = get(w);
    click(w, kit(P::Lock(0)));
    click(w, kit(P::Harmony));
    click(w, kit(P::Daylight));
    assert_eq!(w.resource::<StudioState>().tools.light, 3);
    click(w, kit(P::Page(Page::Materials)));
    click(w, Act::SetSurface(SurfaceTexture::Metal));
    click(w, kit(P::Adjust(Knob::Gloss, 1)));
    assert_eq!(get(w).design.style.finishes[SurfaceTexture::Metal as usize].gloss, 1);
    click(w, kit(P::Page(Page::Patterns)));
    click(w, Act::ApplyTheme(1));
    assert_eq!(get(w).coat.primary_rgb, start.coat.primary_rgb);
    click(w, kit(P::Anatomy));
    assert_eq!(get(w).coat.pattern, CoatPattern::Mask);
    click(w, kit(P::Page(Page::Brushes)));
    click(w, kit(P::Gradient));
    click(w, kit(P::Layer(2)));
    click(w, kit(P::Move(1)));
    click(w, kit(P::Visible(1)));
    assert_eq!(get(w).design.style.order, [0, 1, 3, 2]);
    assert!(get(w).design.style.hidden[1]);
    click(w, Act::SwitchTab(StudioTab::Sculpt));
    click(w, Act::MutateSlight);
    assert_eq!(start.coat.primary_rgb, get(w).coat.primary_rgb);
    assert_eq!(get(w).coat.surface, COAT_THEMES[1].coat.surface);
    assert!(get(w).validate().is_ok());
}
