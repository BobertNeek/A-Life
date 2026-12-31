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
