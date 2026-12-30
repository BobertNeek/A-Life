use super::*;
mod rig;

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
fn form_glyph(form: CreatureFormId) -> &'static str {
    match form {
        CreatureFormId::Baby => "baby",
        CreatureFormId::AdultFemale => "adult",
        CreatureFormId::AdultMale => "male",
        CreatureFormId::Pregnant => "expecting",
        CreatureFormId::Elder => "elder",
    }
}

fn other_forms_list(source: CreatureFormId) -> String {
    let mut others: Vec<&str> =
        CreatureFormId::ALL.into_iter().filter(|&f| f != source).map(CreatureFormId::label).collect();
    let last = others.pop().unwrap_or_default();
    format!("{} & {last}", others.join(", "))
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
    let game = t.shelf.game.as_deref();
    if let Some(game) = game {
        if let Some((label, tip)) = &game.rules.alternate_accept {
            l.add(
                if game.cards { 300. } else { 160. },
                15.,
                if game.rules.transfer_accept.is_some() { 106. } else { 154. },
                58.,
                Shape::Tile,
                if game.rules.transfer_accept.is_some() {
                    Art::Label(label.clone())
                } else {
                    Art::Choice { icon: "spark", label: label.clone() }
                },
                tool(Cmd::FinishAlternate),
                tip,
                true,
            );
        }
        if let Some((label, tip)) = &game.rules.transfer_accept {
            let start = if game.cards { 300. } else { 160. };
            l.add(
                start + if game.rules.alternate_accept.is_some() { 110. } else { 0. },
                15.,
                64.,
                58.,
                Shape::Tile,
                Art::Label(label.clone()),
                tool(Cmd::FinishTransfer),
                tip,
                false,
            );
        }
        let finish_tip = if let Some(tip) = t.accept_tip.as_deref() {
            tip
        } else if game.cards {
            "Apply and return • Enter • Export a card to keep a copy"
        } else {
            "Apply changes and return • Enter"
        };
        l.circle(20., 15., "check", tool(Cmd::Finish(true)), finish_tip);
        l.circle(90., 15., "close", tool(Cmd::Finish(false)), "Cancel and discard changes");
        if game.cards {
            l.circle(
                160.,
                15.,
                "open",
                file(FileAction::Open),
                "Open a Ferracotta PNG card • You can also drop it here",
            );
            l.circle(230., 15., "export", file(FileAction::Card), "Save all five forms to an editable PNG card");
        }
    } else {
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
    }
    let tabs = [
        (
            "hand",
            StudioTab::Sculpt,
            "Build • Drag parts or spine joints. Wheel over a part to resize. Right drag to orbit. • 1",
        ),
        ("brush", StudioTab::Paint, "Paint • Coat, eyes, fur, markings and local brushes • 2"),
        ("test", StudioTab::TestDrive, "Test Drive • Move with WASD. Shift to run. • 3"),
    ]
    .into_iter()
    .filter(|(_, tab, _)| game.is_none_or(|g| g.rules.tab(*tab)))
    .collect::<Vec<_>>();
    let radius = 64. + (tabs.len() as f32 - 1.) * 48.5;
    l.panel(mid - radius, 10., radius * 2., 68.);
    for (i, (icon, tab, tip)) in tabs.into_iter().enumerate() {
        l.add(
            mid - radius + 26. + i as f32 * 97.,
            16.,
            76.,
            56.,
            Shape::Flat,
            Art::Glyph(icon),
            Act::SwitchTab(tab),
            tip,
            state.active_tab == tab && !t.rig.open,
        );
    }
    if game.is_none_or(|m| m.rules.build) && state.active_tab == StudioTab::Sculpt {
        l.add(
            mid + radius + 12.,
            16.,
            110.,
            56.,
            Shape::Tile,
            Art::Choice {
                icon: if t.rig.open { "back" } else { "chain" },
                label: if t.rig.open { "Build" } else { "Rig" }.into(),
            },
            tool(Cmd::Rig(rigging::Action::Toggle)),
            if t.rig.open {
                "Return to the Build tray"
            } else {
                "Rig • Branch joints, shape individual vertices, paint weights and bend the result"
            },
            t.rig.open,
        );
    }
    let utilities = [
        ("help", tool(Cmd::QuickHelp), "Controls for this mode • F1"),
        ("undo", Act::UndoEdit, "Undo • Ctrl Z"),
        ("redo", Act::RedoEdit, "Redo • Ctrl Y"),
        ("photo", file(FileAction::Photo), "Take a clean photo without menus or handles • F12"),
    ]
    .into_iter()
    .filter(|(_, a, _)| game.is_none_or(|g| g.allows(a)))
    .collect::<Vec<_>>();
    let start = l.w - 6. - utilities.len() as f32 * 70.;
    for (i, (icon, action, tip)) in utilities.into_iter().enumerate() {
        l.circle(start + i as f32 * 70., 15., icon, action, tip);
    }
    if game.is_none_or(|g| g.rules.forms) {
        l.panel(mid - 225., bottom, 450., 73.);
        for (i, form) in CreatureFormId::ALL.into_iter().enumerate() {
            l.add(
                mid - 213. + 86. * i as f32,
                bottom + 7.,
                81.,
                59.,
                Shape::Flat,
                Art::Glyph(form_glyph(form)),
                Act::SwitchForm(form),
                format!("Edit {} • Each form keeps its own edits", form.label()),
                bank.active_form == form,
            );
        }
    }
    if state.active_tab != StudioTab::TestDrive && !t.rig.open {
        l.circle(
            l.w - 357.,
            bottom + 8.,
            if driver.paused { "play" } else { "pause" },
            Act::TogglePause,
            "Pause or resume the preview • P",
        );
    }
    for (i, (icon, act, tip)) in [
        ("minus", tool(Cmd::Zoom(-1.5)), "Zoom out • Scroll over empty space"),
        ("plus", tool(Cmd::Zoom(1.5)), "Zoom in • Scroll over empty space"),
        ("frame", tool(Cmd::Frame), "Frame the whole creature • F"),
        ("sun", tool(Cmd::Light), "Cycle studio lighting and backdrop"),
    ]
    .into_iter()
    .enumerate()
    {
        l.circle(l.w - 287. + 70. * i as f32, bottom + 8., icon, act, tip);
    }
    let y = (l.h - 528.) * 0.5;
    let palette = game.and_then(|m| m.rules.palette.as_deref());
    let compact = match state.active_tab {
        StudioTab::Sculpt => true,
        StudioTab::Paint => true,
        StudioTab::TestDrive => false,
    };
    if !compact {
        l.panel(16., y, 276., 528.);
    }
    match state.active_tab {
        StudioTab::Sculpt if t.rig.open => rig::workspace(&mut l, y, state, bp),
        StudioTab::Sculpt => build(&mut l, y, state, bp, registry, bank.active_form),
        StudioTab::Paint => match palette {
            Some(colors) => swatches(&mut l, state, &bp.coat, colors),
            None => paint(&mut l, y, state, bp),
        },
        StudioTab::TestDrive => test(&mut l, y, state, driver),
    }
    if t.gallery {
        gallery(&mut l, state);
    }
    if let Some(path) = &t.import {
        import_options(&mut l, path);
    }
    if t.confirm_autogen {
        confirm_autogen(&mut l, bank.active_form);
    }
    if let Some(menu) = game {
        l.items.retain(|c| c.action.as_ref().is_none_or(|a| menu.allows(a)));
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

fn game_part(l: &mut Rail, state: &StudioState, id: &str, slot: &game::Slot, x: f32, y: f32) {
    l.add(
        x,
        y,
        78.,
        77.,
        Shape::Tile,
        Art::Part(id.to_owned()),
        Act::SelectPart(id.to_owned()),
        format!("{} • Drag to place", slot.descriptor.display_name),
        state.placing_part_id.as_deref() == Some(id),
    );
}

mod tray;
use tray::tray;

fn confirm_autogen(l: &mut Rail, form: CreatureFormId) {
    let x = (l.w - 580.) * 0.5;
    let y = (l.h - 230.) * 0.5;
    l.items.push(Cell {
        rect: l.rect(0., 0., l.w, l.h),
        shape: Shape::Scrim,
        art: None,
        action: None,
        tip: String::new(),
        active: false,
    });
    l.panel(x, y, 580., 230.);
    l.items.push(Cell {
        rect: l.rect(x + 26., y + 32., 76., 76.),
        shape: Shape::Tile,
        art: Some(Art::Glyph(form_glyph(form))),
        action: None,
        tip: String::new(),
        active: true,
    });
    l.items.push(Cell {
        rect: l.rect(x + 120., y + 24., 434., 106.),
        shape: Shape::Flat,
        art: Some(Art::Prompt {
            title: "Are you sure?".into(),
            body: format!(
                "Rebuild the other 4 forms from {}?\n{} will be overwritten. Undo restores them.",
                form.label(),
                other_forms_list(form)
            ),
        }),
        action: None,
        tip: String::new(),
        active: false,
    });
    l.line(x + 26., y + 144., 528.);
    l.add(
        x + 104.,
        y + 160.,
        164.,
        50.,
        Shape::Tile,
        Art::Choice { icon: "close", label: "Cancel".into() },
        tool(Cmd::CancelAutoGen),
        "Keep all five forms as they are • Esc",
        false,
    );
    l.add(
        x + 292.,
        y + 160.,
        184.,
        50.,
        Shape::Tile,
        Art::Choice { icon: "check", label: format!("Use {}", form.label()) },
        Act::AutoGenAllForms,
        format!("Overwrite the other four forms from {} • Enter", form.label()),
        true,
    );
}

fn build(
    l: &mut Rail,
    y: f32,
    state: &StudioState,
    bp: &CreatureBlueprint,
    registry: &CreaturePartRegistry,
    active_form: CreatureFormId,
) {
    let t = &state.tools;
    let current = bp.attachments.iter().find(|a| Some(a.id) == state.selected_attachment);
    use ferracotta_core::PartCategory as C;
    let groups = [
        (C::Head, "head"),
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
        (C::Arms, "arm"),
        (C::Other, "spark"),
    ];
    if let Some(menu) = t.shelf.game.as_ref().filter(|m| m.slots.len() <= 12) {
        // A game that offers a handful of cosmetics needs no category navigation.
        let n = menu.slots.len();
        if n > 0 {
            let cols = match n {
                1 => 1,
                2 | 4 => 2,
                _ => 3,
            };
            let w = (cols as f32) * 85. + 21.;
            let h = (n.div_ceil(cols) as f32) * 84. + 21.;
            let top = (l.h - h) * 0.5;
            l.panel(16., top, w, h);
            for (i, (id, slot)) in menu.slots.iter().enumerate() {
                game_part(l, state, id, slot, 30. + (i % cols) as f32 * 85., top + 14. + (i / cols) as f32 * 84.);
            }
        }
    } else {
        tray(l, y, state, registry, current, &groups);
    }
    let paired = current.map_or(t.pair, |a| a.symmetry == SymmetryMode::BilateralX);
    l.rail(vec![
        (
            "move",
            tool(Cmd::Edit(Tool::Move)),
            "Move • Drag parts, limb joints, or spine sections. Click a body section to shape it.",
            t.edit == Tool::Move,
        ),
        (
            "rotate",
            tool(Cmd::Edit(Tool::Rotate)),
            "Rotate • Select a part, then drag a ring or click an arrow • R or Tab",
            t.edit == Tool::Rotate,
        ),
        (
            "scale",
            tool(Cmd::Edit(Tool::Size)),
            "Resize • S • Mint for overall size. Blue grips change limb thickness.",
            t.edit == Tool::Size,
        ),
        (
            "morph",
            tool(Cmd::Edit(Tool::Morph)),
            "Reshape • M • Bend, flare and twist the selected part.",
            t.edit == Tool::Morph,
        ),
        (
            "spine",
            tool(Cmd::Edit(Tool::Body)),
            "Body • Full spine skeleton, end grow arrows, torso lift, and click-through accessories • B",
            t.edit == Tool::Body,
        ),
        (
            if paired { "mirror" } else { "sides" },
            if current.is_some() { Act::CycleSelectedSymmetry } else { tool(Cmd::TogglePair) },
            "Symmetry • Toggle paired placement or cycle the selection’s symmetry • X",
            paired,
        ),
        ("clone", Act::DuplicateSelectedPart, "Duplicate selection • Ctrl D", false),
        (
            "trash",
            if current.is_some() { Act::DeleteSelectedPart } else { Act::RemoveSpineNode },
            "Remove selection • Delete",
            false,
        ),
        ("spark", tool(Cmd::ToggleExtras), "Drag options • Separate a pair, copy, move freely or join limbs", t.extras),
    ]);
    if t.shelf.game.is_some() {
        // Embedded editors group PNG exchange with the session controls.
        // Leave the space next to the age selector for the age action.
        rig::apply_to_ages(l, 32.);
    } else {
        // Leave a gap between single-creature actions and the two-parent group.
        // The life-stage panel starts 225 units left of center.
        let pitch = ((l.w * 0.5 - 225. - 35.) / 7.).min(70.);
        let size = pitch * 0.86;
        let bottom = l.h - 51. - size * 0.5;
        let dna_tip = format!("Regenerate other forms from {} • Confirms first", active_form.label());
        for (i, (icon, act, tip)) in [
            ("cube", tool(Cmd::Gallery), "Sculptiary • Starter bodies and saved creatures • G"),
            ("random", Act::MutateSlight, "Randomize shape and colors from the same design"),
            ("dna", tool(Cmd::PromptAutoGen), dna_tip.as_str()),
            ("export", file(FileAction::Card), "Export a shareable PNG creature card"),
        ]
        .into_iter()
        .enumerate()
        {
            l.add(20. + pitch * i as f32, bottom, size, size, Shape::Button, Art::Glyph(icon), act, tip, false);
        }
        for (i, (glyph, cmd, tip)) in FAMILY.into_iter().enumerate() {
            let (art, active) = family_icon(t, cmd, glyph);
            l.add(30. + pitch * (4 + i) as f32, bottom, size, size, Shape::Button, art, tool(cmd), tip, active);
        }
    }
    use tools::DragMode as Drag;
    let limb = current.is_some_and(|a| a.limb_chain.is_some());
    let mut options = Vec::new();
    if t.extras {
        if matches!(t.edit, Tool::Move | Tool::Body) {
            options.extend([
                ("sides", tool(Cmd::Drag(Drag::Separate)), "Drag one side away from its partner • A"),
                ("clone", tool(Cmd::Drag(Drag::Copy)), "Drag to make a copy • Alt"),
                (
                    "grab",
                    tool(Cmd::Drag(Drag::Free)),
                    if t.edit == Tool::Body {
                        "Drag a spine point sideways • Shift"
                    } else {
                        "Drag a part off the surface • Shift"
                    },
                ),
            ]);
            if t.edit == Tool::Body {
                options.push((
                    "chain",
                    tool(Cmd::Drag(Drag::Join)),
                    "Split a limb at a joint and drop it on another joint • Ctrl",
                ));
            }
        }
        if current.is_some() {
            options.extend([
                ("rotate", tool(Cmd::Flip), "Flip handedness or bend direction • Ctrl F"),
                ("mirror", tool(Cmd::MirrorAcross), "Move to the other side"),
                ("plus", Act::ScaleSelectedPart(0.12), "Grow the part • ]"),
                ("minus", Act::ScaleSelectedPart(-0.12), "Shrink the part • ["),
            ]);
        } else if t.edit == Tool::Body {
            options.extend([
                ("plus", Act::InflateNode(0.025), "Thicken the selected spine point • ]"),
                ("minus", Act::InflateNode(-0.025), "Thin the selected spine point • ["),
            ]);
        }
    } else if t.edit == Tool::Rotate {
        let step = std::f32::consts::PI / 12.;
        options.extend([
            ("up", Act::RotateSelectedPart([-step, 0., 0.]), "Pitch up 15°"),
            ("down", Act::RotateSelectedPart([step, 0., 0.]), "Pitch down 15°"),
            ("back", Act::RotateSelectedPart([0., -step, 0.]), "Turn left 15°"),
            ("next", Act::RotateSelectedPart([0., step, 0.]), "Turn right 15°"),
            ("undo", Act::RotateSelectedPart([0., 0., step]), "Roll counterclockwise 15°"),
            ("redo", Act::RotateSelectedPart([0., 0., -step]), "Roll clockwise 15°"),
            ("target", tool(Cmd::Drag(Drag::Snap)), "Snap the rings to 15° steps • Shift"),
        ]);
    } else if t.edit == Tool::Body {
        if limb {
            options.extend([
                ("plus", Act::AdjustLimbLength(0.025), "Lengthen"),
                ("minus", Act::AdjustLimbLength(-0.025), "Shorten"),
                ("thicker", Act::AdjustLimbThickness(0.008), "Thicker joints"),
                ("thinner", Act::AdjustLimbThickness(-0.008), "Thinner joints"),
                ("cross", Act::FlipLimbKnee, "Reverse knee or elbow"),
                ("paw", Act::CycleEndEffector, "Change hand, foot or tail tip"),
                ("chain", tool(Cmd::Drag(Drag::Join)), "Split a limb at a joint and drop it on another joint • Ctrl"),
            ]);
        } else {
            options.extend([
                ("plus", Act::AddSpineNode, "Insert a vertebra • Insert"),
                ("minus", Act::RemoveSpineNode, "Remove a vertebra • Delete"),
                ("grab", tool(Cmd::Drag(Drag::Free)), "Drag a spine point sideways • Shift"),
            ]);
        }
    }
    if !options.is_empty() {
        let h = options.len() as f32 * 56.;
        l.panel(l.w - 166., (l.h - h) * 0.5 - 8., 64., h + 16.);
        for (i, (icon, act, tip)) in options.into_iter().enumerate() {
            let active = matches!(act, Act::Tool(Cmd::Drag(mode)) if t.modifier == Some(mode));
            l.add(
                l.w - 160.,
                (l.h - h) * 0.5 + 56. * i as f32,
                52.,
                50.,
                Shape::Flat,
                Art::Glyph(icon),
                act,
                tip,
                active,
            );
        }
    }
}

fn channels(l: &mut Rail, y: f32, state: &StudioState, coat: &CoatAppearance) {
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
            y,
            58.,
            45.,
            Shape::Tile,
            Art::Swatch(rgb),
            Act::SelectPaintChannel(channel),
            channel.label(),
            state.paint_channel == channel,
        );
    }
}

fn swatches(l: &mut Rail, state: &StudioState, coat: &CoatAppearance, palette: &[[u8; 3]]) {
    let h = 88. + palette.len().div_ceil(4) as f32 * 52.;
    let y = (l.h - h) * 0.5;
    l.panel(16., y, 276., h);
    channels(l, y + 14., state, coat);
    l.line(35., y + 68., 238.);
    for (i, &c) in palette.iter().enumerate() {
        l.add(
            30. + 62.5 * (i % 4) as f32,
            y + 78. + 52. * (i / 4) as f32,
            58.,
            45.,
            Shape::Tile,
            Art::Swatch(c),
            Act::PickSwatch(c),
            format!("{} • #{:02X}{:02X}{:02X}", state.paint_channel.label(), c[0], c[1], c[2]),
            false,
        );
    }
}

mod paint;
use paint::paint;

const FAMILY: [(&str, Cmd, &str); 3] = [
    ("parent_left", Cmd::Parent(0), "Choose first parent"),
    ("parent_right", Cmd::Parent(1), "Choose second parent"),
    ("love", Cmd::Breed, "Create a child from both parents"),
];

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
    for (i, (name, e, label)) in [
        ("idle", CreatureExpression::Neutral, "Calm"),
        ("happy", CreatureExpression::Happy, "Happy"),
        ("tired", CreatureExpression::Tired, "Tired"),
        ("afraid", CreatureExpression::Afraid, "Afraid"),
        ("hurt", CreatureExpression::Pained, "Hurt"),
        ("curious", CreatureExpression::Curious, "Curious"),
        ("hungry", CreatureExpression::Hungry, "Hungry"),
        ("spark", CreatureExpression::Energized, "Excited"),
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
            format!("Expression • {label}"),
            driver.expression == e,
        );
    }
    let t = &state.tools;
    l.rail(vec![
        ("mountain", tool(Cmd::Arena), "Explore the arena • Click a destination or use WASD", t.arena),
        ("run", tool(Cmd::Sprint), "Run to clicked destinations • Shift", t.sprint),
        ("baby", tool(Cmd::Companion), "Show a youngster that follows and imitates", t.companion),
        ("dance", tool(Cmd::Dance), "Dance", t.dance),
        ("sing", tool(Cmd::Sing), "Singing pose", t.sing),
        ("spin", Act::ToggleTurntableSpin, "Turntable", driver.turntable_spin_rad_per_sec != 0.),
        (if driver.paused { "play" } else { "pause" }, Act::TogglePause, "Pause or resume", driver.paused),
        ("target", tool(Cmd::Home), "Return to the center", false),
    ]);
    if t.shelf.game.is_none() {
        l.circle(20., l.h - 80., "export", file(FileAction::Card), "Share as a PNG card");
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
    let t = &state.tools;
    if let Some(entry) = &t.rename {
        let x = (l.w - 704.) * 0.5;
        let y = (l.h - 106.) * 0.5;
        l.panel(x, y, 704., 106.);
        l.items.push(Cell {
            rect: l.rect(x + 20., y + 21., 510., 64.),
            shape: Shape::Tile,
            art: Some(Art::Name(entry.display(32))),
            action: None,
            tip: "Type a name for all five forms • Ctrl A to replace".into(),
            active: entry.replace,
        });
        l.circle(x + 548., y + 24., "check", tool(Cmd::EndName(true)), "Keep this name • Enter");
        l.circle(x + 626., y + 24., "close", tool(Cmd::EndName(false)), "Cancel renaming • Esc");
        return;
    }
    let tip =
        |name: &str| t.parent.map_or_else(|| format!("Open {name}"), |k| format!("Use {name} as parent {}", k + 1));
    // Keep a separate start-from-scratch button. The main shelf contains
    // finished examples; the alternate shelf keeps older body plans available.
    let mut plans = Vec::new();
    let mut blank = None;
    for (i, plan) in files::STARTERS.iter().enumerate() {
        if plan.id == "blank" {
            blank = Some(i);
            continue;
        }
        let featured = matches!(plan.id, "kilnivore" | "ripple");
        if featured != t.plans {
            plans.push((Art::Plan(i), tool(Cmd::Shape(i)), tip(plan.label)));
        }
    }
    if !t.plans {
        for (index, card) in t.shelf.examples.iter().enumerate() {
            let at = if index < 2 { (index + 1).min(plans.len()) } else { plans.len() };
            plans.insert(at, (Art::Portrait(card.icon.clone()), file(FileAction::Example(card.id)), tip(&card.name)));
        }
    }
    let rows = t.cards.len().min(10).div_ceil(5);
    // The same button switches shelves in both directions. Keep it still.
    let shelf_size = (2 + t.shelf.examples.len()).max(files::STARTERS.len().saturating_sub(3));
    let width = (shelf_size as f32 * 146. + 198.).clamp(804., 1180.);
    let height = 280. + rows as f32 * 136.;
    let x = (l.w - width) * 0.5;
    let y = (l.h - height) * 0.5;
    l.panel(x, y, width, height);
    if let Some(index) = blank {
        l.circle(x + 22., y + 26., "spine", tool(Cmd::Shape(index)), "Start from scratch with a bare spine");
    }
    l.add(
        x + 22.,
        y + 98.,
        58.,
        58.,
        Shape::Button,
        Art::Glyph(if t.plans { "gallery" } else { "cube" }),
        tool(Cmd::Plans),
        if t.plans { "Show featured creatures" } else { "Browse basic body plans" },
        t.plans,
    );
    l.items.push(Cell {
        rect: l.rect(x + 100., y + 24., 1.6, 133.),
        shape: Shape::Divider,
        art: None,
        action: None,
        tip: String::new(),
        active: false,
    });
    let pitch = ((width - 198.) / plans.len().max(1) as f32).min(146.);
    let tile = pitch - 8.;
    let left = x + 10. + (width - pitch * plans.len() as f32) * 0.5;
    for (i, (art, action, tip)) in plans.into_iter().enumerate() {
        l.add(left + i as f32 * pitch + 4., y + 91. - tile * 0.5, tile, tile, Shape::Tile, art, action, tip, false);
    }
    l.circle(x + width - 73., y + 18., "close", tool(Cmd::Gallery), "Close Sculptiary • Esc");
    l.line(x + 24., y + 179., width - 48.);
    for (index, card) in t.cards.iter().enumerate().skip(t.page * 10).take(10) {
        let i = index % 10;
        l.add(
            x + (width - 680.) * 0.5 + 136. * (i % 5) as f32 + 6.,
            y + 194. + 136. * (i / 5) as f32,
            124.,
            124.,
            Shape::Tile,
            Art::Portrait(card.icon.clone()),
            file(FileAction::Choose(index + files::STARTERS.len())),
            tip(&card.title),
            false,
        );
    }
    let mut actions = vec![
        ("open", Cmd::File(FileAction::Open), "Open a blueprint or creature card"),
        ("rename", Cmd::Name, "Rename the current creature • F2"),
        ("save", Cmd::File(FileAction::Stash), "Add all five forms to the Sculptiary"),
    ];
    actions.extend(FAMILY);
    actions.push(("export", Cmd::File(FileAction::Card), "Export an editable creature card PNG"));
    if t.cards.len() > 10 {
        actions.insert(0, ("back", Cmd::Page(-1), "Previous page"));
        actions.push(("next", Cmd::Page(1), "Next page"));
    }
    let left = x + (width - 86. * actions.len() as f32) * 0.5;
    for (i, (glyph, cmd, tip)) in actions.into_iter().enumerate() {
        let (icon, active) = family_icon(t, cmd, glyph);
        l.add(left + 11. + 86. * i as f32, y + height - 82., 64., 64., Shape::Tile, icon, tool(cmd), tip, active);
    }
}

#[cfg(test)]
mod tests;
