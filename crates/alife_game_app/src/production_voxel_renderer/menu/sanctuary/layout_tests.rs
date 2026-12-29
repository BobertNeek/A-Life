//! Exercise the real card hierarchy, font metrics and scrolling on Bevy's CPU UiSurface.
use super::*;
use crate::player_settings::UiTextSize;
use crate::production_voxel_renderer::{care_dock, settings_runtime};
use bevy::app::PropagateSet;
use bevy::text::{self, FontAtlasSet, LayoutCx, ScaleCx};
use bevy::ui::{ui_layout_system, widget, ComputedUiRenderTargetInfo, UiScale};

fn full_shelf(root: &Path) -> PathBuf {
    let live = alife_world::HeadlessScenarioBuilder::new(21).food("food", Vec3f::ZERO, 0.25).build().unwrap();
    let save = PortableSaveFile::from_headless_world(
        "island",
        &live,
        alife_world::RuntimeConfig::deterministic_default(live.seed(), alife_core::BrainScaleTier::Nano512),
        alife_world::AssetManifest::empty(),
        Vec::new(),
    )
    .unwrap();
    let current = root.join("island.json");
    let slots = root.join("world-slots");
    for path in (0..SLOT_COUNT).map(|i| slot_dir(&slots, i).join("sanctuary.json")).chain([current.clone()]) {
        let photos = path.parent().unwrap().join("field-photographs");
        fs::create_dir_all(&photos).unwrap();
        crate::GpuDurableSaveManifest::publish_snapshot(&path, root, &save).unwrap();
        image::DynamicImage::new_rgba8(640, 360).save(photos.join("qualia-00000000000000000001-000.png")).unwrap();
    }
    current
}

fn bounds(w: &World, e: Entity) -> Rect {
    let center = w.get::<UiGlobalTransform>(e).unwrap().affine().transform_point2(Vec2::ZERO);
    Rect::from_center_size(center, w.get::<ComputedNode>(e).unwrap().size())
}

fn inside(inner: Rect, outer: Rect) {
    assert!(
        inner.size().min_element() > 0.
            && outer.min.cmple(inner.min + Vec2::ONE).all()
            && outer.max.cmpge(inner.max - Vec2::ONE).all(),
        "{inner:?} outside {outer:?}"
    );
}

fn frame(app: &mut App) {
    let w = app.world_mut();
    prepare(w);
    w.resource_scope(|w, mut shelf: Mut<Shelf>| scroll(w, &mut shelf, true, None));
    let size = ui_layout_size(w);
    apply_layout(w, size);
    app.update();
}

#[test]
fn seven_photographs_and_every_action_fit_or_scroll_into_view() {
    let temp = alife_storage::TemporaryDirectory::new().unwrap();
    let root = temp.path();
    let current = full_shelf(root);
    for screen in [Screen::Worlds, Screen::NewWorld] {
        for (width, height, percent, large, ui) in [
            (1920., 1080., 100, false, 100),
            (1920., 1080., 85, true, 150),
            (640., 360., 100, false, 100),
            (640., 360., 85, true, 150),
        ] {
            let size = Vec2::new(width, height);
            let mut app = care_dock::tests::layout_app(size);
            let mut fonts = Assets::<Font>::default();
            fonts.insert(AssetId::default(), Font::from_bytes(text::DEFAULT_FONT_DATA.to_vec())).unwrap();
            let mut settings = settings_runtime::tests::test_state(root);
            settings.draft.display.safe_area_percent = percent;
            settings.draft.accessibility.ui_text_size = if large { UiTextSize::Large } else { UiTextSize::Normal };
            let mut catalog = catalog(&root.join("world-slots"), &current, root, screen, None);
            assert_eq!(catalog.slots.len(), SLOT_COUNT + 1);
            for slot in &mut catalog.slots {
                assert!(slot.plate.is_some());
                slot.residents = (1..=6).map(|i| (alife_core::OrganismId(i), format!("Kin {i}"))).collect();
            }
            app.insert_resource(fonts)
                .init_resource::<Assets<Image>>()
                .init_resource::<LayoutCx>()
                .init_resource::<ScaleCx>()
                .init_resource::<FontAtlasSet>()
                .insert_resource(UiScale(settings_runtime::safe_ui_scale_for_viewport(size, ui)))
                .insert_resource(settings)
                .insert_resource(MenuState { screen, ..default() })
                .insert_resource(Shelf { screen, catalog, seed: u64::MAX.to_string(), ..default() })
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
            app.world_mut().resource_mut::<Fvr05ProductionUxStateResource>().settings.runtime_save_path =
                current.display().to_string();
            frame(&mut app);
            frame(&mut app);
            let w = app.world_mut();
            let panel = w.query_filtered::<Entity, With<MenuPanel>>().single(w).unwrap();
            let viewport = w.query_filtered::<Entity, With<ShelfViewport>>().single(w).unwrap();
            let footer = w.query_filtered::<Entity, With<ShelfFooter>>().single(w).unwrap();
            inside(bounds(w, panel), Rect::from_center_size(size * 0.5, size * (f32::from(percent) * 0.01)));
            inside(bounds(w, viewport), bounds(w, panel));
            inside(bounds(w, footer), bounds(w, panel));
            assert!(bounds(w, viewport).max.y <= bounds(w, footer).min.y);
            let cards: Vec<_> = w.query_filtered::<Entity, With<WorldCard>>().iter(w).collect();
            assert_eq!(cards.len(), 7);
            for (i, &card) in cards.iter().enumerate() {
                let rect = bounds(w, card);
                for &other in &cards[..i] {
                    assert!(rect.intersect(bounds(w, other)).is_empty());
                }
                let photo = w.get::<Children>(card).unwrap()[0];
                assert!(w.get::<ImageNode>(photo).is_some());
                inside(bounds(w, photo), rect);
                assert!(bounds(w, photo).width() >= 95.);
                if width == 1920. && !large {
                    inside(rect, bounds(w, viewport));
                }
            }
            let rows = w.resource::<MenuState>().rows().to_vec();
            assert_eq!(rows.iter().filter(|r| matches!(r.0, Action::Sanctuary(Control::Load(_)))).count(), 7);
            if height == 360. {
                assert_eq!(rows.last().unwrap().0, Action::Sanctuary(Control::ScrollDown));
            }
            let mut buttons =
                w.query::<(Entity, &MenuButton)>().iter(w).map(|(e, b)| (b.index, b.action, e)).collect::<Vec<_>>();
            buttons.sort_by_key(|b| b.0);
            assert_eq!(buttons.len(), rows.len());
            for (i, &(index, action, e)) in buttons.iter().enumerate() {
                assert_eq!((index, action), (i, rows[i].0));
                let w = app.world_mut();
                if i != 0 {
                    let mut kb = ButtonInput::default();
                    kb.press(KeyCode::Tab);
                    w.resource_mut::<MenuState>().input(
                        &kb,
                        false,
                        false,
                        false,
                        None,
                        false,
                        &[],
                        true,
                        false,
                        LoadAvailability::Ready,
                    );
                }
                assert_eq!(w.resource::<MenuState>().selected, i);
                frame(&mut app);
                let w = app.world();
                let rect = bounds(w, e);
                inside(
                    rect,
                    bounds(w, if w.get::<ChildOf>(e).unwrap().parent() == footer { footer } else { viewport }),
                );
                for &(_, _, other) in &buttons[..i] {
                    if w.get::<ChildOf>(other).unwrap().parent() != footer
                        && w.get::<ChildOf>(e).unwrap().parent() != footer
                    {
                        assert!(rect.intersect(bounds(w, other)).is_empty(), "{action:?} overlaps another button");
                    }
                }
                let label = w.get::<Children>(e).unwrap()[0];
                inside(bounds(w, label), rect);
                let info = w.get::<text::TextLayoutInfo>(label).unwrap();
                assert!(!info.glyphs.is_empty());
                for glyph in &info.glyphs {
                    let size = glyph.atlas_info.rect.size();
                    if size.min_element() > 0. {
                        inside(Rect::from_center_size(bounds(w, label).min + glyph.position, size), rect);
                    }
                }
            }
            if height == 360. {
                // A real error can coexist with a full shelf. Read it first, then
                // scroll to the cards without keyboard focus snapping us back.
                let w = app.world_mut();
                w.resource_mut::<Fvr05ProductionUxStateResource>().last_error =
                    Some("World shelf is full. ".repeat(10));
                frame(&mut app);
                frame(&mut app);
                let w = app.world_mut();
                assert_eq!(w.resource::<Shelf>().scroll_y, 0.);
                assert_eq!(w.resource::<MenuState>().rows()[w.resource::<MenuState>().selected].0, Action::Back);
                let view = w.query_filtered::<Entity, With<ShelfViewport>>().single(w).unwrap();
                let alert =
                    w.query::<(Entity, &AccessibilityNode)>().iter(w).find(|(_, a)| a.role() == Role::Alert).unwrap().0;
                inside(bounds(w, alert), bounds(w, view));
                w.resource_scope(|w, mut shelf: Mut<Shelf>| {
                    scroll(w, &mut shelf, true, Some(Action::Sanctuary(Control::ScrollDown)))
                });
                app.update();
                assert!(app.world().resource::<Shelf>().scroll_y > 0.);
            }
            // A resize invalidates the old access target before menu input.
            let w = app.world_mut();
            let old = w.query_filtered::<Entity, With<MenuButton>>().iter(w).next().unwrap();
            w.query_filtered::<&mut Window, With<PrimaryWindow>>().single_mut(w).unwrap().resolution.set(800., 450.);
            prepare(w);
            assert!(w.get::<MenuButton>(old).is_none());
        }
    }
}
