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

