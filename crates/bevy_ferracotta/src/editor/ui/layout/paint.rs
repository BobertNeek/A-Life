use super::*;
use crate::editor::palette::{Action as Paint, Knob, Page, Rgb};

fn paint_cmd(action: Paint) -> Act {
    tool(Cmd::Paint(action))
}
fn adjust(l: &mut Rail, y: f32, label: &str, value: impl std::fmt::Display, minus: Act, plus: Act) {
    l.label([74., y, 178., 34.], format!("{label}   {value}"));
    for (x, name, act, word) in [(31., "minus", minus, "Decrease"), (258., "plus", plus, "Increase")] {
        l.tile([x, y, 36., 34.], Art::Glyph(name), act, format!("{word} {label}"), false);
    }
}
fn swatch_grid(l: &mut Rail, y: f32, target: Option<Rgb>) {
    for (i, &rgb) in COLOR_SWATCHES.iter().enumerate() {
        let tip = format!("Color  #{:02X}{:02X}{:02X}", rgb[0], rgb[1], rgb[2]);
        l.flat(
            [30. + 44. * (i % 6) as f32, y + 37. * (i / 6) as f32, 42., 36.],
            Art::Swatch(rgb),
            tool(Cmd::SetColor(rgb)),
            tip,
            target == Some(rgb),
        );
    }
}
fn materials(l: &mut Rail, y: f32, coat: &CoatAppearance, brush: bool, selected: Option<SurfaceTexture>) {
    let row = if brush { 60. } else { 65. };
    for (i, m) in SurfaceTexture::ALL.into_iter().enumerate() {
        let act = if brush { paint_cmd(Paint::Material(m)) } else { Act::SetSurface(m) };
        l.flat(
            [30. + 67. * (i % 4) as f32, y + row * (i / 4) as f32, 61., row - 3.],
            Art::Surface(m, coat.primary_rgb),
            act,
            m.label(),
            Some(m) == selected,
        );
    }
}
fn colors(l: &mut Rail, y: f32, state: &StudioState, bp: &CreatureBlueprint, coat: &CoatAppearance) {
    let (t, target) = (&state.tools, paint_target(state, bp));
    if t.part_paint && !t.picker {
        l.label([30., y, 263., 38.], if target.is_some() { "Part finish" } else { "Click a part on the creature" });
        materials(l, y + 47., coat, false, target.map(|_| coat.surface));
        l.label([30., y + 240., 263., 38.], "Part color");
        swatch_grid(l, y + 288., target);
        return;
    }
    if t.brush.is_none() && !t.part_paint {
        channels(l, y, state, coat);
        for (i, &locked) in bp.design.style.locks.iter().enumerate() {
            l.flat(
                [30. + 62.5 * i as f32, y + 48., 58., 28.],
                Art::Label(if locked { "Held" } else { "Lock" }.into()),
                paint_cmd(Paint::Lock(i)),
                "Keep this color during Randomize and palette changes",
                locked,
            );
        }
    } else {
        l.label([30., y, 263., 34.], if t.part_paint { "Part color" } else { "Brush color" });
        if let Some(rgb) = target {
            l.tile([118., y + 36., 88., 42.], Art::Swatch(rgb), tool(Cmd::PickColor), "Sample from creature", false);
        }
    }
    let side = if t.picker { 248. } else { 172. };
    l.flat(
        [162. - side * 0.5, y + 82., side, side],
        Art::Spectrum,
        tool(Cmd::SetColor(t.paint)),
        "Hue around the wheel • Saturation from center to edge",
        false,
    );
    let row = y + side + 86.;
    l.flat([32., row, 260., 30.], Art::Value, tool(Cmd::SetColor(t.paint)), "Drag to set brightness", false);
    let [r, g, b] = target.unwrap_or(t.paint);
    let hex = t.kit.hex.as_ref().map_or_else(|| format!("#{r:02X}{g:02X}{b:02X}"), |v| v.display(9));
    l.tile(
        [32., row + 36., 155., 36.],
        Art::Name(hex),
        paint_cmd(Paint::Hex),
        "Type a hex color • Enter to apply • Esc to cancel",
        t.kit.hex.is_some(),
    );
    if t.brush.is_none() && !t.part_paint {
        l.tile(
            [193., row + 36., 99., 36.],
            Art::Label("Harmony".into()),
            paint_cmd(Paint::Harmony),
            "Coordinate colors around the primary with a complementary iris",
            false,
        );
    } else {
        l.tile([193., row + 36., 99., 36.], Art::Glyph("pick"), tool(Cmd::PickColor), "Pick color", t.dropper);
    }
    if !t.picker {
        swatch_grid(l, row + 83., target);
    }
}
fn layers(l: &mut Rail, y: f32, state: &StudioState, bp: &CreatureBlueprint) {
    let (k, x) = (&state.tools.kit, l.w - 323.);
    l.panel([x, y, 216., 245.]);
    l.label([x + 10., y + 6., 196., 30.], "Paint layers");
    for (row, &layer) in bp.design.style.order.iter().rev().enumerate() {
        let (i, top, shown) = (layer as usize, y + 41. + 39. * row as f32, !bp.design.style.hidden[layer as usize]);
        let (icon, tip) = if shown { ("eye", "Hide layer") } else { ("close", "Show layer") };
        l.flat([x + 10., top, 36., 35.], Art::Glyph(icon), paint_cmd(Paint::Visible(i)), tip, false);
        l.tile(
            [x + 50., top, 155., 35.],
            Art::Label(format!("Layer {}   ·   {}", i + 1, bp.design.layer(i).len())),
            paint_cmd(Paint::Layer(i)),
            "Select layer • Number shows brush samples",
            k.layer == i,
        );
    }
    for (i, (icon, action, tip)) in [
        ("up", paint_cmd(Paint::Move(1)), "Raise selected layer"),
        ("down", paint_cmd(Paint::Move(-1)), "Lower selected layer"),
        ("clear", paint_cmd(Paint::Erase), "Erase within this layer"),
        ("trash", tool(Cmd::ClearPaint), "Clear selected layer"),
    ]
    .into_iter()
    .enumerate()
    {
        l.flat([x + 12. + 49. * i as f32, y + 200., 44., 36.], Art::Glyph(icon), action, tip, false);
    }
}
fn book(l: &mut Rail, y: f32, state: &StudioState, bp: &CreatureBlueprint) {
    let (k, x) = (&state.tools.kit, l.w - 323.);
    l.panel([x, y, 216., 245.]);
    l.label([x + 10., y + 6., 196., 29.], "Recent colors");
    for (i, &rgb) in k.recent.iter().take(5).enumerate() {
        l.flat(
            [x + 10. + 40. * i as f32, y + 36., 37., 36.],
            Art::Swatch(rgb),
            tool(Cmd::SetColor(rgb)),
            "Use this color",
            false,
        );
    }
    if k.recent.is_empty() {
        l.label([x + 10., y + 36., 196., 34.], "Pick a color to start");
    }
    l.line(x + 15., y + 78., 186.);
    let offset = k.offset.min(k.saved.len().saturating_sub(1) / 3) * 3;
    l.label([x + 41., y + 83., 134., 30.], format!("Palettes   {}", offset / 3 + 1));
    for (dx, icon, step) in [(8., "back", -1), (176., "next", 1)] {
        l.flat(
            [x + dx, y + 82., 31., 32.],
            Art::Glyph(icon),
            paint_cmd(Paint::Book(step)),
            "Browse saved palettes",
            false,
        );
    }
    for (row, colors) in k.saved.iter().skip(offset).take(3).enumerate() {
        for (j, &color) in colors.iter().enumerate() {
            l.flat(
                [x + 12. + 49. * j as f32, y + 115. + 29. * row as f32, 45., 28.],
                Art::Swatch(color),
                paint_cmd(Paint::Recall(offset + row)),
                "Apply four colors to unlocked coat channels",
                false,
            );
        }
    }
    if k.saved.is_empty() {
        l.label([x + 10., y + 136., 196., 40.], "No palettes saved");
    }
    let active = k.saved.first() == Some(&crate::editor::palette::colors(&bp.coat));
    l.tile(
        [x + 12., y + 205., 192., 32.],
        Art::Label("Save coat palette".into()),
        paint_cmd(Paint::Save),
        "Save these four colors in your library",
        active,
    );
}

pub(super) fn paint(l: &mut Rail, y: f32, state: &StudioState, bp: &CreatureBlueprint) {
    use Knob::*;
    let (t, k) = (&state.tools, &state.tools.kit);
    let part = bp.attachments.iter().find(|a| Some(a.id) == state.selected_attachment && t.part_paint);
    let coat = part.map_or(bp.coat, |a| a.design.coat(&bp.coat));
    let style = &bp.design.style;
    let top = y - 12.;
    l.panel([16., top, 292., 552.]);
    const PAGES: [(Page, &str, &str); 4] = [
        (Page::Colors, "palette", "Colors"),
        (Page::Materials, "cube", "Materials"),
        (Page::Patterns, "spots", "Patterns"),
        (Page::Brushes, "brush", "Brushes"),
    ];
    let title = PAGES.iter().find(|&&(p, ..)| p == k.page).map_or("Colors", |&(_, _, s)| s);
    l.label([29., top + 5., 266., 29.], title);
    for (i, (page, icon, title)) in PAGES.into_iter().enumerate() {
        l.flat(
            [30. + 67. * i as f32, top + 37., 62., 47.],
            Art::Glyph(icon),
            paint_cmd(Paint::Page(page)),
            title,
            k.page == page,
        );
    }
    let y = top + 94.;
    match k.page {
        Page::Colors => colors(l, y, state, bp, &coat),
        Page::Materials => {
            let f = style.finishes[coat.surface as usize];
            materials(l, y, &coat, false, Some(coat.surface));
            l.label([30., y + 193., 263., 22.], coat.surface.label());
            for (i, (name, key, v)) in [
                ("Texture size", Size, f.size),
                ("Depth", Depth, f.depth),
                ("Gloss", Gloss, f.gloss),
                ("Roughness", Roughness, f.roughness),
                ("Wear", Weather, f.weathering),
            ]
            .into_iter()
            .enumerate()
            {
                adjust(
                    l,
                    y + 215. + 39. * i as f32,
                    name,
                    format!("{v:+}"),
                    paint_cmd(Paint::Adjust(key, -1)),
                    paint_cmd(Paint::Adjust(key, 1)),
                );
            }
            l.tile(
                [30., y + 413., 263., 32.],
                Art::Label("Reset this material".into()),
                paint_cmd(Paint::Reset),
                "Restore original surface settings • Negative wear polishes, positive wear ages",
                false,
            );
        }
        Page::Patterns => {
            for (i, p) in CoatPattern::ALL.into_iter().enumerate() {
                l.flat(
                    [30. + 67. * (i % 4) as f32, y + 65. * (i / 4) as f32, 61., 62.],
                    Art::Pattern(p, [coat.primary_rgb, coat.secondary_rgb, coat.accent_rgb]),
                    Act::SetPattern(p),
                    p.label(),
                    coat.pattern == p,
                );
            }
            l.tile(
                [30., y + 132., 263., 35.],
                Art::Label("Natural markings".into()),
                paint_cmd(Paint::Anatomy),
                "Dark back, eye masks, ear and limb shading, pale belly",
                coat.pattern == CoatPattern::Mask,
            );
            for (i, (name, key, v)) in [
                ("Spacing", Spacing, style.spacing as i16),
                ("Width", Width, style.width as i16),
                ("Angle", Direction, style.direction as i16 * 15),
            ]
            .into_iter()
            .enumerate()
            {
                adjust(
                    l,
                    y + 173. + 38. * i as f32,
                    name,
                    v,
                    paint_cmd(Paint::Adjust(key, -1)),
                    paint_cmd(Paint::Adjust(key, 1)),
                );
            }
            for (i, (name, pct, minus, plus)) in [
                ("Density", coat.marking_density, Act::AdjustDensity(-0.08), Act::AdjustDensity(0.08)),
                ("Belly", coat.belly_patch, Act::AdjustBellyPatch(-0.08), Act::AdjustBellyPatch(0.08)),
                ("Fur length", coat.fur_fluff, Act::AdjustFluff(-0.08), Act::AdjustFluff(0.08)),
            ]
            .into_iter()
            .enumerate()
            {
                adjust(l, y + 287. + 38. * i as f32, name, format!("{:.0}%", pct * 100.), minus, plus);
            }
            l.tile(
                [30., y + 405., 263., 35.],
                Art::Label("Toggle pale belly".into()),
                Act::ToggleWhiteBelly,
                "Toggle belly marking",
                coat.belly_patch >= 0.45,
            );
        }
        Page::Brushes => {
            let material = if let Some(BrushKind::Material(m, _)) = t.brush { Some(m) } else { None };
            for (i, (label, cmd, active)) in [
                ("Airbrush", Paint::Airbrush, matches!(t.brush, Some(BrushKind::Airbrush(_))) && !k.gradient),
                ("Gradient", Paint::Gradient, k.gradient),
                ("Eraser", Paint::Erase, matches!(t.brush, Some(BrushKind::Erase(_)))),
            ]
            .into_iter()
            .enumerate()
            {
                l.tile([30. + 89. * i as f32, y, 85., 36.], Art::Label(label.into()), paint_cmd(cmd), label, active);
            }
            l.tile(
                [32., y + 42., 74., 44.],
                Art::Swatch(t.paint),
                paint_cmd(Paint::Page(Page::Colors)),
                "Choose brush or gradient start color",
                false,
            );
            l.flat(
                [113., y + 42., 92., 44.],
                Art::Label("Swap".into()),
                paint_cmd(Paint::Swap),
                "Swap the two gradient colors",
                false,
            );
            l.tile(
                [213., y + 42., 74., 44.],
                Art::Swatch(k.end),
                paint_cmd(Paint::Swap),
                "Swap colors, then edit the first color",
                false,
            );
            adjust(
                l,
                y + 92.,
                "Radius",
                format!("{:.0}", t.radius * 1000.),
                tool(Cmd::BrushSize(0.8)),
                tool(Cmd::BrushSize(1.25)),
            );
            for (i, (label, key, v)) in
                [("Hardness", Hardness, k.hardness), ("Opacity", Opacity, k.opacity), ("Airbrush flow", Flow, k.flow)]
                    .into_iter()
                    .enumerate()
            {
                adjust(
                    l,
                    y + 130. + 37. * i as f32,
                    label,
                    format!("{v}%"),
                    paint_cmd(Paint::Adjust(key, -1)),
                    paint_cmd(Paint::Adjust(key, 1)),
                );
            }
            if material.is_some() {
                materials(l, y + 244., &coat, true, material);
                l.flat(
                    [30., y + 422., 263., 25.],
                    Art::Label("Return to color brush".into()),
                    tool(Cmd::Brush(Some(BrushKind::Color))),
                    "Paint colors again",
                    false,
                );
            } else {
                l.tile(
                    [30., y + 245., 263., 40.],
                    Art::Label("Paint a material".into()),
                    paint_cmd(Paint::Material(coat.surface)),
                    "Choose a texture to brush onto the body",
                    false,
                );
                swatch_grid(l, y + 298., Some(t.paint));
            }
        }
    }
    if k.page == Page::Patterns {
        let x = l.w - 323.;
        l.panel([x, top, 216., 245.]);
        l.label([x + 10., top + 6., 196., 32.], "Coat presets");
        for (i, theme) in COAT_THEMES.iter().enumerate() {
            l.flat(
                [x + 10. + 50. * (i % 4) as f32, top + 44. + 63. * (i / 4) as f32, 47., 55.],
                Art::Ball(i),
                Act::ApplyTheme(i),
                theme.label,
                bp.coat == theme.coat,
            );
        }
    } else if !t.part_paint {
        layers(l, top, state, bp);
    }
    if t.shelf.game.is_none() && !t.part_paint && t.brush.is_none() {
        book(l, top + 254., state, bp);
    }
    l.tile(
        [l.w - 312., top + 508., 195., 39.],
        Art::Label("Neutral daylight".into()),
        paint_cmd(Paint::Daylight),
        "Compare colors under white lights",
        t.light == 3,
    );
    let mut tools = vec![
        ("body", tool(Cmd::Brush(None)), "Whole coat", t.brush.is_none() && !t.part_paint),
        ("target", tool(Cmd::PartPaint), "Part finish • Click a part, then choose a swatch or texture", t.part_paint),
    ];
    for (icon, kind, tip) in [
        ("brush", BrushKind::Color, "Brush color onto the body"),
        ("wet", BrushKind::Wet, "Paint wet skin"),
        ("sun", BrushKind::Dry, "Dry wet skin"),
        ("trim", BrushKind::Trim, "Trim fur"),
        ("fur", BrushKind::Grow, "Restore fur"),
        ("comb", BrushKind::Comb, "Comb fur along your stroke"),
    ] {
        tools.push((icon, tool(Cmd::Brush(Some(kind))), tip, t.brush == Some(kind)));
    }
    let clear_tip = if t.part_paint {
        "Reset the selected part’s color and texture"
    } else {
        "Clear only the selected paint layer"
    };
    tools.push(("mirror", tool(Cmd::StampPair), "Mirror brush strokes", t.brush_pair));
    tools.push(("clear", tool(Cmd::ClearPaint), clear_tip, false));
    l.rail(tools);
    let sample_tip = if t.part_paint {
        "Pick a color from the creature for the selected part"
    } else if t.brush.is_some() {
        "Pick a brush color from the creature"
    } else {
        "Pick a color from the creature for the active coat channel"
    };
    for (i, (name, cmd, tip, active)) in [
        ("palette", Cmd::CustomColor, "Colors • Enlarge the color wheel", t.picker),
        ("pick", Cmd::PickColor, sample_tip, t.dropper),
        ("minus", Cmd::BrushSize(0.8), "Smaller brush", false),
        ("plus", Cmd::BrushSize(1.25), "Larger brush", false),
    ]
    .into_iter()
    .enumerate()
    {
        if i < 2 || t.brush.is_some() {
            l.add([20. + 70. * i as f32, l.h - 80., 58., 58.], Shape::Button, Art::Glyph(name), tool(cmd), tip, active);
        }
    }
}
