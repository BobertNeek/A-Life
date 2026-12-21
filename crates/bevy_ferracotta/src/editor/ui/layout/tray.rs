//! The current part family stays under the pointer as the contents change.
//! The flyout and its hit area use the same cells, even in a custom skin.
use super::*;
use ferracotta_core::{PartCategory as C, PartRole};
use library::PAGE_SIZE;

struct Choice {
    glyph: &'static str,
    tip: String,
    action: Act,
    selected: bool,
}

pub(super) fn tray(
    l: &mut Rail,
    y: f32,
    state: &StudioState,
    registry: &CreaturePartRegistry,
    current: Option<&ModularAttachment>,
    groups: &[(C, &'static str)],
) {
    let t = &state.tools;
    let cat = state.active_part_category.as_str();
    let game = t.shelf.game.as_deref();
    let mine = game.is_none() && cat == library::CATEGORY;
    let mut options = Vec::new();
    for &(kind, glyph) in groups {
        if let Some(m) = game {
            if !m.slots.values().any(|slot| slot.category == kind) {
                continue;
            }
        } else if matches!(kind, C::Body | C::Arms | C::Other) {
            let label = library::label(kind);
            let has_stock = t.shelf.sample_parts().any(|(_, item)| library::label(item.category()) == label);
            if !has_stock && cat != label {
                continue;
            }
        }
        let label = if game.is_some() { kind.title() } else { library::label(kind) };
        options.push(Choice {
            glyph,
            action: Act::SelectPartCategory(label.into()),
            tip: if game.is_some() { label.into() } else { format!("{label} • Catalog, examples and saved parts") },
            selected: cat == label,
        });
    }
    if game.is_none() {
        options.push(Choice {
            glyph: "all_parts",
            tip: "All parts • Catalog, examples and saved parts".into(),
            action: Act::SelectPartCategory(library::ALL.into()),
            selected: cat == library::ALL,
        });
    }
    if game.is_none() && registry.catalog.iter().any(|d| library::custom(&d.category)) {
        options.push(Choice {
            glyph: "cube",
            tip: "Game parts • Browse custom categories".into(),
            action: Act::SelectPartCategory("Custom".into()),
            selected: cat == "Custom",
        });
    }

    let (icon, name) = options
        .iter()
        .find(|o| o.selected)
        .map_or(("shelf", library::CATEGORY), |o| (o.glyph, if mine { cat } else { o.tip.as_str() }));
    if game.is_none() {
        l.circle(
            20.,
            y + 11.,
            if mine { "back" } else { "shelf" },
            Act::SelectPartCategory(if mine { library::ALL } else { library::CATEGORY }.into()),
            if mine { "Show all parts" } else { "My Parts • Only imports and saved shapes" },
        );
        l.circle(
            88.,
            y + 11.,
            "keep",
            file(FileAction::SavePart(current.map(|a| a.id))),
            if current.is_some() {
                "Keep the selected part with its edits • Ctrl P"
            } else {
                "Save the sculpted body as a reusable part • Ctrl P"
            },
        );
    }
    let tip = format!("{name} • Hover or click to choose a category");
    // One hit target: the chevron is drawn inside the pill by the renderer.
    l.add(166., y + 4., 126., 72., Shape::Category, Art::Glyph(icon), tool(Cmd::Categories), tip, true);

    let mut tiles = Vec::new();
    let last;
    if let Some(m) = game {
        for (id, slot) in &m.slots {
            if slot.category.title() == cat {
                tiles.push((
                    id.as_str(),
                    Art::Part(id.clone()),
                    format!("{} • Drag to place", slot.descriptor.display_name),
                ));
            }
        }
        last = tiles.len().saturating_sub(1) / PAGE_SIZE;
    } else {
        for stock in t.shelf.stock(registry, cat) {
            match stock {
                library::Stock::Catalog(d) => {
                    let hint = match d.default_role {
                        PartRole::ManipulatorLimb => "Drag onto the body or snap to a wrist",
                        _ if topology::tip_for(d).is_some() => "Drag to an ankle to replace the foot",
                        _ => "Drag or click to place",
                    };
                    tiles.push((d.id.as_str(), Art::Part(d.id.clone()), format!("{} • {hint}", d.display_name)));
                }
                library::Stock::Example(id, item) => {
                    tiles.push((id.as_str(), Art::Part(id.clone()), format!("{} • Drag or click to place", item.name)));
                }
            }
        }
        last = t.shelf.last.max(tiles.len().saturating_sub(1) / PAGE_SIZE);
    }

    let page = t.parts_page.min(last);
    let mut tiles: Vec<_> = tiles.into_iter().skip(page * PAGE_SIZE).take(PAGE_SIZE).collect();
    if game.is_none() {
        for tile in &t.shelf.tiles {
            let tip = tile.item.part.design.tag.as_ref().map_or_else(
                || format!("{} • My Parts • Drag or click to place", tile.item.name),
                |t| format!("{} • My Parts • {} • Drag to place", t.label, t.kind),
            );
            tiles.push((tile.key.as_str(), Art::Portrait(tile.icon.clone()), tip));
        }
    }
    let cols = if last == 0 && tiles.len() <= 8 { 2 } else { 3 };
    let pitch = 252. / cols as f32;
    let rows = if last > 0 { PAGE_SIZE / cols } else { tiles.len().div_ceil(cols).max(1) };
    let row_pitch = pitch.min(416. / rows as f32);
    let height = if tiles.is_empty() { 174. } else { row_pitch * rows as f32 + 16. };
    l.panel(16., y + 88., 276., height);
    if last > 0 {
        for (i, (glyph, dest, tip)) in [
            ("back", page.checked_sub(1).unwrap_or(last), "Previous parts"),
            ("next", (page + 1) % (last + 1), "More parts"),
        ]
        .into_iter()
        .enumerate()
        {
            let hint = format!("{tip} • Page {} of {} • Scroll over the tray", page + 1, last + 1);
            l.circle(91. + i as f32 * 68., y + 452., glyph, tool(Cmd::Browse(dest)), &hint);
        }
    }
    if last == 0 && game.is_none() && tiles.is_empty() {
        l.add(
            82.,
            y + 101.,
            144.,
            144.,
            Shape::Tile,
            Art::Glyph("import"),
            file(FileAction::Blend),
            "Import a Blender part or a creature • Ctrl I",
            false,
        );
    }
    for (i, (id, art, tip)) in tiles.into_iter().take(PAGE_SIZE).enumerate() {
        l.add(
            32. + pitch * (i % cols) as f32,
            y + 100. + row_pitch * (i / cols) as f32,
            pitch - 8.,
            row_pitch - 8.,
            Shape::Tile,
            art,
            Act::SelectPart(id.to_owned()),
            tip,
            state.placing_part_id.as_deref() == Some(id) || current.is_some_and(|a| a.part_id == id),
        );
    }

    if t.category_open {
        let columns = if options.len() > 12 { 4 } else { options.len().clamp(1, 3) };
        let width = if columns == 4 { 64. } else { 74. };
        let height = (options.len().div_ceil(columns) as f32) * width + 18.;
        l.panel(302., y, width * columns as f32 + 18., height);
        l.items.last_mut().unwrap().shape = Shape::Bubble;
        for (i, o) in options.into_iter().enumerate() {
            l.add(
                314. + width * (i % columns) as f32,
                y + 12. + width * (i / columns) as f32,
                width - 6.,
                width - 6.,
                Shape::Tile,
                Art::Glyph(o.glyph),
                o.action,
                o.tip,
                o.selected,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::editor::tests::{pointer, pointer_fixture};

    fn refresh(w: &mut World, size: Vec2) {
        let bank = w.resource::<StudioFormBank>();
        let items = layout(
            size,
            w.resource::<StudioState>(),
            bank,
            w.resource::<CreaturePartRegistry>(),
            &bank.female,
            &default(),
        );
        w.resource_mut::<Hud>().items = items;
    }

    #[test]
    fn legs_after_my_parts_include_every_stock_leg_and_each_distinct_saved_variant() {
        let (mut app, win, _, _) = pointer_fixture();
        let w = app.world_mut();
        w.init_resource::<Time<Real>>();
        w.init_resource::<Assets<Image>>();
        let base = w.resource::<StudioState>().save_path.clone();
        let catalog = &w.resource::<CreaturePartRegistry>().catalog;
        let legs: Vec<_> = catalog.iter_category("Legs").map(|d| d.id.clone()).collect();
        assert!(legs.len() >= 9);
        let mut leg = ferracotta_core::PartBlueprint::from_descriptor(catalog.get("leg-stout").unwrap()).unwrap();
        let copy = library::store(&base, &leg).unwrap();
        let mut edits = Vec::new();
        for n in 0..18 {
            leg.part.scale[0] = 1.1 + n as f32 * 0.01;
            edits.push(library::store(&base, &leg).unwrap());
        }
        let input = w.register_system(crate::editor::ui::input);
        let browse = w.register_system(library::browse);
        let size = Vec2::new(1280., 760.);
        let click = |w: &mut World, act: Act| {
            refresh(w, size);
            let pos = w.resource::<Hud>().items.iter().find(|i| i.action.as_ref() == Some(&act)).unwrap().rect.center();
            for held in [true, false] {
                pointer(w, win, pos, held);
                w.run_system(input).unwrap();
            }
        };
        let load = |w: &mut World| {
            let start = std::time::Instant::now();
            loop {
                w.run_system(browse).unwrap();
                if !w.resource::<StudioState>().tools.shelf.tiles.is_empty() {
                    break;
                }
                assert!(start.elapsed().as_secs() < 10, "No saved page");
                std::thread::yield_now();
            }
            refresh(w, size);
        };
        click(w, Act::SelectPartCategory(library::CATEGORY.into()));
        load(w);
        click(w, tool(Cmd::Categories));
        click(w, Act::SelectPartCategory("Legs".into()));
        load(w);
        let mut found = std::collections::BTreeSet::new();
        let last = w.resource::<StudioState>().tools.shelf.last;
        assert_eq!(last, (legs.len() + edits.len() - 1) / PAGE_SIZE);
        for page in 0..=last {
            if page > 0 {
                click(w, tool(Cmd::Browse(page)));
                load(w);
            }
            let mut hud = w.resource_mut::<Hud>();
            hud.hover = hud.items.iter().position(|c| matches!(c.action, Some(Act::SelectPart(_))));
            assert_eq!(hud.scroll_parts(-1.), Some((page + 1) % (last + 1)));
            for cell in &hud.items {
                if let Some(Act::SelectPart(id)) = &cell.action {
                    assert!(found.insert(id.clone()), "Duplicate {id}");
                }
            }
        }
        assert!(!found.contains(&copy));
        for key in legs.iter().chain(&edits) {
            assert!(found.contains(key), "Missing {key}");
        }
        assert_eq!(found.len(), legs.len() + edits.len());
    }

    #[test]
    fn category_header_is_single_hit_target() {
        let (mut app, _, _, _) = pointer_fixture();
        let w = app.world_mut();
        for size in [Vec2::new(1280., 760.), Vec2::new(480., 320.), Vec2::new(1920., 1080.)] {
            refresh(w, size);
            let hud = w.resource::<Hud>();
            let hits: Vec<_> = hud.items.iter().filter(|c| c.action == Some(tool(Cmd::Categories))).collect();
            assert_eq!(hits.len(), 1, "{size}");
            assert_eq!(hits[0].shape, Shape::Category);
            // The chevron corner of the pill hovers the pill itself.
            let corner = Vec2::new(hits[0].rect.max.x - 2., hits[0].rect.center().y);
            let top = hud.items.iter().rposition(|c| c.rect.contains(corner)).unwrap();
            assert_eq!(hud.items[top].shape, Shape::Category);
        }
    }

    #[test]
    fn hover_cross_the_gap_select_and_drag_without_changing_categories() {
        let (mut app, win, _, _) = pointer_fixture();
        let w = app.world_mut();
        w.init_resource::<Time<Real>>();
        // Studio runs viewport picking between HUD input and layout.
        // Its idle cleanup must leave an open flyout alone.
        let hud = w.register_system(crate::editor::ui::input);
        let viewport = w.register_system(crate::editor::handle_viewport_sculpt_and_snap);
        let input = |w: &mut World| {
            w.run_system(hud).unwrap();
            w.run_system(viewport).unwrap();
        };
        let size = Vec2::new(1280., 760.);
        refresh(w, size);
        let find = |w: &World, shape| w.resource::<Hud>().items.iter().find(|i| i.shape == shape).unwrap().rect;
        let header = find(w, Shape::Category);
        assert!(!w
            .resource::<Hud>()
            .items
            .iter()
            .any(|c| matches!(c.action,Some(Act::SelectPartCategory(ref s)) if s == "Eyes")));
        pointer(w, win, header.center(), false);
        input(w);
        refresh(w, size);
        let bubble = find(w, Shape::Bubble);
        assert!(bubble.min.x >= header.max.x);
        let gap = Vec2::new((header.max.x + bubble.min.x) * 0.5, header.center().y);
        pointer(w, win, gap, false);
        w.resource_mut::<Time<Real>>().advance_by(std::time::Duration::from_millis(270));
        input(w);
        assert!(w.resource::<StudioState>().tools.category_open);
        let eyes = w
            .resource::<Hud>()
            .items
            .iter()
            .find(|c| c.action == Some(Act::SelectPartCategory("Eyes".into())))
            .unwrap()
            .rect
            .center();
        pointer(w, win, eyes, true);
        input(w);
        refresh(w, size);
        let state = w.resource::<StudioState>();
        assert_eq!(state.active_part_category, "Eyes");
        assert!(!state.tools.category_open);
        assert!(state.placing_part_id.is_none());
        pointer(w, win, eyes, false);
        input(w);
        let tile =
            w.resource::<Hud>().items.iter().find(|c| matches!(c.action, Some(Act::SelectPart(_)))).unwrap().rect;
        pointer(w, win, tile.center(), true);
        input(w);
        pointer(w, win, header.center(), true);
        input(w);
        assert!(!w.resource::<StudioState>().tools.category_open);
        assert!(w.resource::<StudioState>().placing_part_id.is_some());
    }
}
