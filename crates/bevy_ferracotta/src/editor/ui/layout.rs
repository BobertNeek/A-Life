use super::*;

struct Rail {
    items: Vec<Cell>,
    s: f32,
    w: f32,
    h: f32,
}
impl Rail {
    fn rect(&self, x: f32, y: f32, w: f32, h: f32) -> Rect {
        Rect::from_corners(self.s * Vec2::new(x, y), self.s * Vec2::new(x + w, y + h))
    }
    fn panel(&mut self, x: f32, y: f32, w: f32, h: f32) {
        self.items.push(Cell {
            rect: self.rect(x, y, w, h),
            shape: Shape::Panel,
            art: None,
            action: None,
            tip: String::new(),
            active: false,
        });
    }
    fn line(&mut self, x: f32, y: f32, w: f32) {
        self.items.push(Cell {
            rect: self.rect(x, y, w, 1.6),
            shape: Shape::Divider,
            art: None,
            action: None,
            tip: String::new(),
            active: false,
        });
    }
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        shape: Shape,
        art: Art,
        action: Act,
        tip: impl Into<String>,
        active: bool,
    ) {
        self.items.push(Cell {
            rect: self.rect(x, y, w, h),
            shape,
            art: Some(art),
            action: Some(action),
            tip: tip.into(),
            active,
        });
    }
    fn circle(&mut self, x: f32, y: f32, name: &'static str, action: Act, tip: &str) {
        self.add(x, y, 58., 58., Shape::Button, Art::Glyph(name), action, tip, false)
    }
    fn rail(&mut self, buttons: Vec<(&'static str, Act, &'static str, bool)>) {
        let dy = (534. / buttons.len() as f32).min(68.);
        let y = (self.h - dy * buttons.len() as f32) * 0.5;
        self.panel(self.w - 93., y - 10., 76., dy * buttons.len() as f32 + 20.);
        for (i, (name, act, tip, active)) in buttons.into_iter().enumerate() {
            self.add(
                self.w - 85.,
                y + i as f32 * dy + 2.,
                60.,
                dy - 4.,
                Shape::Flat,
                Art::Glyph(name),
                act,
                tip,
                active,
            );
        }
    }
}
fn tool(c: Cmd) -> Act {
    Act::Tool(c)
}
fn file(f: FileAction) -> Act {
    tool(Cmd::File(f))
}

pub(super) fn layout(
    size: Vec2,
    state: &StudioState,
    bank: &StudioFormBank,
    registry: &CreaturePartRegistry,
    bp: &CreatureBlueprint,
    driver: &CreatureAnimationDriver,
) -> Vec<Cell> {
    let s = scale(size);
    let mut l = Rail { items: Vec::with_capacity(70), s, w: size.x / s, h: size.y / s };
    let mid = l.w * 0.5;
    let bottom = l.h - 88.;
    let t = &state.tools;
    for (i, (icon, action, tip)) in [
        ("open", file(FileAction::Open), "Open a blueprint or creature card • Ctrl O"),
        ("save", file(FileAction::Save), "Save all five forms as JSON • Ctrl S"),
        ("import", file(FileAction::Blend), "Import a Blender model as a part or a whole creature • Ctrl I"),
        ("gallery", tool(Cmd::Gallery), "Sculptiary • Starters, saved cards and breeding • G"),
        (
            "export_model",
            file(FileAction::ExportBlend),
            "Export this form to Blender with its rig and actions • Ctrl E",
        ),
        ("glb", file(FileAction::Glb), "Export a rigged GLB for 3D tools and games • Ctrl Shift E"),
    ]
    .into_iter()
    .enumerate()
    {
        l.circle(20. + i as f32 * 70., 15., icon, action, tip);
    }
    l.panel(mid - 161., 10., 322., 68.);
    for (i, (icon, tab, tip)) in [
        (
            "hand",
            StudioTab::Sculpt,
            "Build • Drag parts or spine joints. Wheel over a part to resize. Right drag to orbit. • 1",
        ),
        ("brush", StudioTab::Paint, "Paint • Coat, eyes, fur, markings and local brushes • 2"),
        ("test", StudioTab::TestDrive, "Test Drive • Move with WASD. Shift to run. • 3"),
    ]
    .into_iter()
    .enumerate()
    {
        l.add(
            mid - 135. + i as f32 * 97.,
            16.,
            76.,
            56.,
            Shape::Flat,
            Art::Glyph(icon),
            Act::SwitchTab(tab),
            tip,
            state.active_tab == tab,
        );
    }
    for (i, (icon, action, tip)) in [
        ("undo", Act::UndoEdit, "Undo • Ctrl Z"),
        ("redo", Act::RedoEdit, "Redo • Ctrl Y"),
        ("photo", file(FileAction::Photo), "Take a clean photo without menus or handles • F12"),
    ]
    .into_iter()
    .enumerate()
    {
        l.circle(l.w - 216. + i as f32 * 70., 15., icon, action, tip);
    }
    l.panel(mid - 225., bottom, 450., 73.);
    for (i, form) in CreatureFormId::ALL.into_iter().enumerate() {
        l.add(
            mid - 213. + 86. * i as f32,
            bottom + 7.,
            81.,
            59.,
            Shape::Flat,
            Art::Glyph(["baby", "adult", "male", "expecting", "elder"][i]),
            Act::SwitchForm(form),
            format!("Edit {} • Each form keeps its own edits", form.label()),
            bank.active_form == form,
        );
    }
    for (i, (icon, act, tip)) in [
        ("frame", tool(Cmd::Frame), "Frame the whole creature • F"),
        ("sun", tool(Cmd::Light), "Cycle studio lighting and backdrop"),
    ]
    .into_iter()
    .enumerate()
    {
        l.circle(l.w - 147. + 70. * i as f32, bottom + 8., icon, act, tip);
    }
    let y = (l.h - 528.) * 0.5;
    l.panel(16., y, 276., 528.);
    match state.active_tab {
        StudioTab::Sculpt => build(&mut l, y, state, bp, registry),
        StudioTab::Paint => paint(&mut l, y, state, bp),
        StudioTab::TestDrive => test(&mut l, y, state, driver),
    }
    if t.gallery {
        gallery(&mut l, state);
    }
    if let Some(path) = &t.import {
        import_options(&mut l, path);
    }
    l.items
}

fn import_options(l: &mut Rail, path: &std::path::Path) {
    let x = l.w * 0.5 - 240.;
    let y = l.h * 0.5 - 116.;
    l.items.push(Cell {
        rect: l.rect(0., 0., l.w, l.h),
        shape: Shape::Scrim,
        art: None,
        action: None,
        tip: String::new(),
        active: false,
    });
    l.panel(x, y, 480., 232.);
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    l.add(
        x + 18.,
        y + 24.,
        182.,
        184.,
        Shape::Tile,
        Art::Part("ear-imp".into()),
        file(FileAction::AsPart),
        format!("One part • Keep {name} in My Parts and place it on this creature • P"),
        false,
    );
    l.add(
        x + 215.,
        y + 24.,
        182.,
        184.,
        Shape::Tile,
        Art::Plan(0),
        file(FileAction::AsCreature),
        format!("Whole creature • Split {name} into editable pieces and save to Sculptiary • Enter"),
        false,
    );
    l.circle(x + 407., y + 20., "close", tool(Cmd::CancelImport), "Cancel import • Esc");
}

fn build(l: &mut Rail, y: f32, state: &StudioState, bp: &CreatureBlueprint, registry: &CreaturePartRegistry) {
    let t = &state.tools;
    let current = bp.attachments.iter().find(|a| Some(a.id) == state.selected_attachment);
    use ferracotta_core::PartCategory as C;
    let cat = state.active_part_category.as_str();
    let mine = cat == library::CATEGORY;
    let groups = [
        (C::Ears, "ear"),
        (C::Mouths, "mouth"),
        (C::Eyes, "eye"),
        (C::Noses, "nose"),
        (C::Hands, "hand"),
        (C::Legs, "leg"),
        (C::Feet, "paw"),
        (C::Horns, "horn"),
        (C::Shells, "shell"),
        (C::Tails, "tail"),
        (C::Wings, "wing"),
        (C::Slime, "drop"),
        (C::Body, "torso"),
        (C::Head, "head"),
        (C::Arms, "arm"),
        (C::Other, "spark"),
    ];
    let (columns, pitch) = if mine { (4, 63.25) } else { (3, 85.) };
    for (i, (category, glyph)) in groups.into_iter().take(columns * 4).enumerate() {
        let name = if category == C::Slime { STARTER_PART_CATEGORIES[10] } else { category.title() };
        let (action, tip, active) = if mine {
            let selected = t.shelf.filter == Some(category);
            let tip =
                if selected { "Show all of My Parts".to_owned() } else { format!("My Parts • {}", category.title()) };
            (tool(Cmd::Filter(category)), tip, selected)
        } else {
            (Act::SelectPartCategory(name.into()), name.into(), cat == name)
        };
        l.add(
            30. + pitch * (i % columns) as f32,
            y + 14. + 78. * (i / columns) as f32,
            pitch - 7.,
            70.,
            Shape::Tile,
            Art::Glyph(glyph),
            action,
            tip,
            active,
        );
    }
    l.line(36., y + 333., 236.);
    l.add(
        298.,
        y + 15.,
        46.,
        46.,
        Shape::Button,
        Art::Glyph("shelf"),
        Act::SelectPartCategory(if mine { "Ears" } else { library::CATEGORY }.into()),
        if mine { "Back to the part catalog" } else { "My Parts • Imports and saved shapes" },
        mine,
    );
    l.add(
        298.,
        y + 72.,
        46.,
        46.,
        Shape::Button,
        Art::Glyph("keep"),
        file(FileAction::SavePart(current.map(|a| a.id))),
        if current.is_some() {
            "Keep the selected part with its edits • Ctrl P"
        } else {
            "Save the sculpted body as a reusable part • Ctrl P"
        },
        false,
    );
    let group = if matches!(cat, "Tails" | "Wings") { "Tails & Wings" } else { cat };
    let custom = |name: &str| !STARTER_PART_CATEGORIES.contains(&name);
    if !mine && registry.catalog.iter().any(|d| custom(&d.category)) {
        l.add(
            298.,
            y + 254.,
            46.,
            46.,
            Shape::Button,
            Art::Glyph("cube"),
            Act::SelectPartCategory("Custom".into()),
            "Game parts • Browse all custom categories",
            cat == "Custom",
        );
    }
    let choices = || {
        registry.catalog.iter().filter(|d| match cat {
            library::CATEGORY => false,
            "Custom" => custom(&d.category),
            "Tails" => d.category == group && d.default_role == ferracotta_core::PartRole::Tail,
            "Wings" => d.category == group && d.default_role != ferracotta_core::PartRole::Tail,
            _ => d.category == group,
        })
    };
    let last = if cat == library::CATEGORY { t.shelf.last } else { choices().count().saturating_sub(1) / 6 };
    let page = t.parts_page.min(last);
    if last > 0 {
        for (i, (glyph, dest, tip)) in [
            ("back", page.checked_sub(1).unwrap_or(last), "Previous parts"),
            ("next", (page + 1) % (last + 1), "More parts"),
        ]
        .into_iter()
        .enumerate()
        {
            l.add(
                298.,
                y + 365. + i as f32 * 64.,
                46.,
                46.,
                Shape::Button,
                Art::Glyph(glyph),
                tool(Cmd::Browse(dest)),
                tip,
                false,
            );
        }
    }
    if cat == library::CATEGORY {
        for (i, tile) in t.shelf.tiles.iter().enumerate() {
            l.add(
                30. + 85. * (i % 3) as f32,
                y + 347. + 84. * (i / 3) as f32,
                78.,
                77.,
                Shape::Tile,
                Art::Portrait(tile.icon.clone()),
                Act::SelectPart(tile.key.clone()),
                tile.item.part.design.tag.as_ref().map_or_else(
                    || format!("{} • Drag onto a creature or click to place", tile.item.name),
                    |t| format!("{} • {} • {} • Drag to place", t.label, t.category.title(), t.kind),
                ),
                state.placing_part_id.as_deref() == Some(tile.key.as_str()),
            );
        }
        if t.shelf.tiles.is_empty() {
            l.add(
                75.,
                y + 357.,
                158.,
                130.,
                Shape::Tile,
                Art::Glyph("import"),
                file(FileAction::Blend),
                "Import a Blender part or a creature • Ctrl I",
                false,
            );
        }
    }
    for (i, d) in choices().skip(6 * page).take(6).enumerate() {
        l.add(
            30. + 85. * (i % 3) as f32,
            y + 347. + 84. * (i / 3) as f32,
            78.,
            77.,
            Shape::Tile,
            Art::Part(d.id.clone()),
            Act::SelectPart(d.id.clone()),
            format!("{} • Drag onto the body or click to place", d.display_name),
            state.placing_part_id.as_deref() == Some(d.id.as_str()) || current.is_some_and(|a| a.part_id == d.id),
        );
    }
    let paired = current.map_or(t.pair, |a| a.symmetry == SymmetryMode::BilateralX);
    l.rail(vec![
        (
            "move",
            tool(Cmd::Edit(Tool::Move)),
            "Move • Alt drag copies. Drag clear of the body or back to the catalog to delete.",
            t.edit == Tool::Move,
        ),
        ("rotate", tool(Cmd::Edit(Tool::Rotate)), "Rotate along three axes • Tab", t.edit == Tool::Rotate),
        (
            "scale",
            tool(Cmd::Edit(Tool::Size)),
            "Resize • Mint for overall size. Colored arrows stretch one axis.",
            t.edit == Tool::Size,
        ),
        (
            "morph",
            tool(Cmd::Edit(Tool::Morph)),
            "Reshape • Bend, flare and twist the selected part.",
            t.edit == Tool::Morph,
        ),
        (
            "spine",
            tool(Cmd::Edit(Tool::Body)),
            "Body • Drag the spine or lift the whole torso. Pull the end arrows to extend.",
            t.edit == Tool::Body,
        ),
        (
            if paired { "mirror" } else { "sides" },
            if current.is_some() { Act::CycleSelectedSymmetry } else { tool(Cmd::TogglePair) },
            "Symmetry • X cycles modes. Hold A to place or move one side independently.",
            paired,
        ),
        ("clone", Act::DuplicateSelectedPart, "Duplicate selection • Ctrl D", false),
        (
            "trash",
            if current.is_some() { Act::DeleteSelectedPart } else { Act::RemoveSpineNode },
            "Remove selection • Delete",
            false,
        ),
        ("spark", tool(Cmd::ToggleExtras), "More shape tools", t.extras),
    ]);
    let bottom = l.h - 80.;
    for (i, (icon, act, tip)) in [
        ("cube", tool(Cmd::Gallery), "Sculptiary • Starter bodies and saved creatures • G"),
        ("random", Act::MutateSlight, "Randomize proportions and colors"),
        ("dna", Act::AutoGenAllForms, "Regenerate the four alternate forms from the adult female • Undo restores them"),
        ("export", file(FileAction::Card), "Export a shareable PNG creature card"),
    ]
    .into_iter()
    .enumerate()
    {
        l.circle(20. + 70. * i as f32, bottom, icon, act, tip);
    }
    if t.extras || t.edit == Tool::Body {
        let tools = if current.is_some_and(|a| a.limb_chain.is_some()) {
            vec![
                ("plus", Act::AdjustLimbLength(0.025), "Lengthen"),
                ("minus", Act::AdjustLimbLength(-0.025), "Shorten"),
                ("size", Act::AdjustLimbThickness(0.008), "Thicker joints"),
                ("trim", Act::AdjustLimbThickness(-0.008), "Thinner joints"),
                ("cross", Act::FlipLimbKnee, "Reverse knee or elbow"),
                ("paw", Act::CycleEndEffector, "Change hand, foot or tail tip"),
                ("rotate", tool(Cmd::Flip), "Flip the selected limb • Ctrl F"),
            ]
        } else if current.is_some() && t.edit != Tool::Body {
            vec![
                ("rotate", tool(Cmd::Flip), "Flip handedness • Ctrl F"),
                ("mirror", tool(Cmd::MirrorAcross), "Move to other side"),
                ("back", Act::RotateSelectedPart([0., -0.15, 0.]), "Turn left"),
                ("next", Act::RotateSelectedPart([0., 0.15, 0.]), "Turn right"),
            ]
        } else {
            vec![
                ("hand", Act::SculptMode, "Return to spine editing"),
                ("plus", Act::AddSpineNode, "Insert a vertebra"),
                ("minus", Act::RemoveSpineNode, "Remove a vertebra"),
            ]
        };
        let h = tools.len() as f32 * 56.;
        l.panel(l.w - 166., (l.h - h) * 0.5 - 8., 64., h + 16.);
        for (i, (icon, act, tip)) in tools.into_iter().enumerate() {
            l.add(
                l.w - 160.,
                (l.h - h) * 0.5 + 56. * i as f32,
                52.,
                50.,
                Shape::Flat,
                Art::Glyph(icon),
                act,
                tip,
                false,
            );
        }
    }
}

fn paint(l: &mut Rail, y: f32, state: &StudioState, bp: &CreatureBlueprint) {
    let t = &state.tools;
    let part = bp.attachments.iter().find(|a| Some(a.id) == state.selected_attachment && t.part_paint);
    let coat = part.map_or(bp.coat, |a| a.design.coat(&bp.coat));
    for (i, theme) in COAT_THEMES.iter().enumerate() {
        l.add(
            29. + 50.5 * (i % 5) as f32,
            y + 13. + 48. * (i / 5) as f32,
            46.,
            45.,
            Shape::Flat,
            Art::Ball(i),
            Act::ApplyTheme(i),
            theme.label,
            bp.coat == theme.coat,
        );
    }
    l.line(35., y + 114., 238.);
    for (i, surface) in SurfaceTexture::ALL.into_iter().enumerate() {
        l.add(
            29. + 42. * (i % 6) as f32,
            y + 124. + 48. * (i / 6) as f32,
            39.,
            45.,
            Shape::Tile,
            Art::Surface(i),
            Act::SetSurface(surface),
            surface.label(),
            surface == coat.surface,
        );
    }
    for (i, pattern) in CoatPattern::ALL.into_iter().enumerate() {
        l.add(
            30. + 62.5 * (i % 4) as f32,
            y + 231. + 53. * (i / 4) as f32,
            59.,
            49.,
            Shape::Flat,
            Art::Pattern(i),
            Act::SetPattern(pattern),
            pattern.label(),
            pattern == coat.pattern,
        );
    }
    l.line(35., y + 342., 238.);
    for (i, (channel, rgb)) in [
        (PaintChannel::Primary, coat.primary_rgb),
        (PaintChannel::Secondary, coat.secondary_rgb),
        (PaintChannel::Accent, coat.accent_rgb),
        (PaintChannel::Iris, coat.iris_rgb),
    ]
    .into_iter()
    .enumerate()
    {
        l.add(
            30. + 62.5 * i as f32,
            y + 351.,
            58.,
            45.,
            Shape::Tile,
            Art::Swatch(rgb),
            Act::SelectPaintChannel(channel),
            channel.label(),
            state.paint_channel == channel,
        );
    }
    if t.picker {
        l.add(
            29.,
            y + 400.,
            249.,
            82.,
            Shape::Flat,
            Art::Spectrum,
            tool(Cmd::SetColor(t.paint)),
            "Drag to set hue and saturation",
            false,
        );
        l.add(
            29.,
            y + 483.,
            249.,
            34.,
            Shape::Flat,
            Art::Value,
            tool(Cmd::SetColor(t.paint)),
            "Drag to set brightness",
            false,
        );
    } else {
        for (i, &rgb) in COLOR_SWATCHES.iter().enumerate() {
            l.add(
                30. + 42. * (i % 6) as f32,
                y + 400. + 39. * (i / 6) as f32,
                37.,
                37.,
                Shape::Flat,
                Art::Swatch(rgb),
                tool(Cmd::SetColor(rgb)),
                format!("Color  #{:02X}{:02X}{:02X}", rgb[0], rgb[1], rgb[2]),
                t.paint == rgb,
            );
        }
    }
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
        ("wing", BrushKind::Comb, "Comb fur along your stroke"),
    ] {
        tools.push((icon, tool(Cmd::Brush(Some(kind))), tip, t.brush == Some(kind)));
    }
    tools.push(("mirror", tool(Cmd::StampPair), "Mirror brush strokes", t.brush_pair));
    tools.push(("clear", tool(Cmd::ClearPaint), "Clear local strokes or selected part finish", false));
    l.rail(tools);
    for (i, (name, cmd, tip)) in [
        ("palette", Cmd::CustomColor, "Full color picker"),
        ("pick", Cmd::PickColor, "Sample color from the creature"),
        ("minus", Cmd::BrushSize(0.8), "Smaller brush"),
        ("plus", Cmd::BrushSize(1.25), "Larger brush"),
    ]
    .into_iter()
    .enumerate()
    {
        l.circle(20. + 70. * i as f32, l.h - 80., name, tool(cmd), tip);
    }
    l.panel(l.w - 166., l.h * 0.5 - 252., 63., 504.);
    for (i, (ico, action, label)) in [
        ("plus", Act::AdjustFluff(0.08), "Longer fur"),
        ("fur", tool(Cmd::Brush(Some(BrushKind::Grow))), "Restore fur"),
        ("minus", Act::AdjustFluff(-0.08), "Shorter fur"),
        ("plus", Act::AdjustDensity(0.08), "Denser markings"),
        ("spots", Act::SetPattern(CoatPattern::Spotted), "Spots"),
        ("minus", Act::AdjustDensity(-0.08), "Fewer markings"),
        ("plus", Act::AdjustBellyPatch(0.08), "Expand belly marking"),
        ("belly", Act::ToggleWhiteBelly, "Toggle white belly"),
        ("minus", Act::AdjustBellyPatch(-0.08), "Reduce belly marking"),
    ]
    .into_iter()
    .enumerate()
    {
        l.add(
            l.w - 161.,
            l.h * 0.5 - 241. + i as f32 * 54.,
            53.,
            47.,
            Shape::Flat,
            Art::Glyph(ico),
            action,
            label,
            ico == "belly" && coat.belly_patch >= 0.45,
        );
    }
}

fn family_icon(t: &tools::Tools, action: Cmd, glyph: &'static str) -> (Art, bool) {
    let Cmd::Parent(index) = action else { return (Art::Glyph(glyph), false) };
    let icon = t.parent_icons[index].clone().map(Art::Portrait).unwrap_or(Art::Glyph(glyph));
    (icon, t.parent == Some(index) || t.parents[index].is_some())
}

fn test(l: &mut Rail, y: f32, state: &StudioState, driver: &CreatureAnimationDriver) {
    use AnimationActivity::*;
    for (i, (name, a, speed, tip)) in [
        ("idle", Idle, 0., "Idle"),
        ("walk", Moving, 0.45, "Walk"),
        ("run", Moving, 1., "Run"),
        ("wave", Signaling, 0., "Wave"),
        ("grab", Interacting, 0., "Reach and grip"),
        ("inspect", Inspecting, 0., "Inspect"),
        ("curious", Curious, 0., "Look around"),
        ("rest", Resting, 0., "Rest"),
        ("sleep", Sleeping, 0., "Fall asleep"),
        ("afraid", Afraid, 0., "Startled"),
        ("hurt", Hurt, 0., "Flinch"),
    ]
    .into_iter()
    .enumerate()
    {
        l.add(
            30. + 85. * (i % 3) as f32,
            y + 14. + 76. * (i / 3) as f32,
            78.,
            69.,
            Shape::Tile,
            Art::Glyph(name),
            Act::SetActivity(a, speed),
            tip,
            a == driver.activity && (a != Moving || (speed - driver.speed).abs() < 0.01),
        );
    }
    l.add(
        200.,
        y + 242.,
        78.,
        69.,
        Shape::Tile,
        Art::Glyph("jump"),
        tool(Cmd::Jump),
        "Jump • Space in the arena",
        false,
    );
    l.line(34., y + 326., 240.);
    for (i, (name, e)) in [
        ("idle", CreatureExpression::Neutral),
        ("happy", CreatureExpression::Happy),
        ("tired", CreatureExpression::Tired),
        ("afraid", CreatureExpression::Afraid),
        ("hurt", CreatureExpression::Pained),
        ("curious", CreatureExpression::Curious),
        ("hungry", CreatureExpression::Hungry),
        ("spark", CreatureExpression::Energized),
    ]
    .into_iter()
    .enumerate()
    {
        l.add(
            30. + 62.5 * (i % 4) as f32,
            y + 345. + 84. * (i / 4) as f32,
            59.,
            68.,
            Shape::Flat,
            Art::Glyph(name),
            tool(Cmd::Emotion(e)),
            format!("Expression • {e:?}"),
            driver.expression == e,
        );
    }
    let t = &state.tools;
    l.rail(vec![
        ("mountain", tool(Cmd::Arena), "Explore the arena • WASD, Shift to run, Space to jump", t.arena),
        ("baby", tool(Cmd::Companion), "Show a youngster that follows and imitates", t.companion),
        ("dance", tool(Cmd::Dance), "Dance", t.dance),
        ("sing", tool(Cmd::Sing), "Singing pose", t.sing),
        ("spin", Act::ToggleTurntableSpin, "Turntable", driver.turntable_spin_rad_per_sec != 0.),
        (if driver.paused { "play" } else { "pause" }, Act::TogglePause, "Pause or resume", driver.paused),
        ("target", tool(Cmd::Home), "Return to the center", false),
    ]);
    for (i, (name, action, tip)) in [
        ("parent_left", Cmd::Parent(0), "Choose first parent"),
        ("parent_right", Cmd::Parent(1), "Choose second parent"),
        ("love", Cmd::Breed, "Create a child from the two chosen creatures"),
        ("export", Cmd::File(FileAction::Card), "Share as a PNG card"),
    ]
    .into_iter()
    .enumerate()
    {
        let (art, active) = family_icon(t, action, name);
        l.add(20. + 70. * i as f32, l.h - 80., 58., 58., Shape::Button, art, tool(action), tip, active);
    }
}

fn gallery(l: &mut Rail, state: &StudioState) {
    l.items.push(Cell {
        rect: l.rect(0., 0., l.w, l.h),
        shape: Shape::Scrim,
        art: None,
        action: None,
        tip: String::new(),
        active: false,
    });
    let x = l.w * 0.5 - 308.;
    let y = l.h * 0.5 - 248.;
    let t = &state.tools;
    l.panel(x, y, 616., 496.);
    for (i, starter) in files::STARTERS.iter().enumerate() {
        let title = starter.label;
        l.add(
            x + 18. + 88. * i as f32,
            y + 20.,
            82.,
            100.,
            Shape::Tile,
            Art::Plan(i),
            tool(Cmd::Shape(i)),
            t.parent.map_or_else(|| title.to_owned(), |k| format!("Use {title} as parent {}", k + 1)),
            false,
        );
    }
    l.circle(x + 547., y + 26., "close", tool(Cmd::Gallery), "Close Sculptiary • Esc");
    l.line(x + 22., y + 137., 570.);
    for (index, card) in t.cards.iter().enumerate().skip(t.page * 10).take(10) {
        let i = index % 10;
        let tip = if let Some(k) = t.parent {
            format!("Use {} as parent {}", card.title, k + 1)
        } else {
            format!("Open {}", card.title)
        };
        l.add(
            x + 20. + 116. * (i % 5) as f32,
            y + 154. + 119. * (i / 5) as f32,
            108.,
            108.,
            Shape::Tile,
            Art::Portrait(card.icon.clone()),
            file(FileAction::Choose(index + files::STARTERS.len())),
            tip,
            false,
        );
    }
    if t.cards.is_empty() {
        l.add(
            x + 235.,
            y + 188.,
            146.,
            146.,
            Shape::Tile,
            Art::Glyph("save"),
            file(FileAction::Stash),
            "Save your first creature to the Sculptiary",
            false,
        );
    }
    for (i, (glyph, cmd, tip)) in [
        ("back", Cmd::Page(-1), "Previous page"),
        ("next", Cmd::Page(1), "Next page"),
        ("save", Cmd::File(FileAction::Stash), "Add all forms to the Sculptiary"),
        ("parent_left", Cmd::Parent(0), "Choose first parent"),
        ("parent_right", Cmd::Parent(1), "Choose second parent"),
        ("love", Cmd::Breed, "Create child"),
        ("export", Cmd::File(FileAction::Card), "Export PNG card"),
    ]
    .into_iter()
    .enumerate()
    {
        let (icon, active) = family_icon(t, cmd, glyph);
        l.add(x + 26. + 82. * i as f32, y + 412., 65., 63., Shape::Tile, icon, tool(cmd), tip, active);
    }
}
