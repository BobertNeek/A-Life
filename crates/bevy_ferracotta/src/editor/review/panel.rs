//! The import form is separate from the icon-only studio. Everything is
//! laid out once in logical pixels for both drawing and hit testing.
use super::*;

use theme::Rgb;

#[derive(PartialEq)]
pub(super) struct Control {
    pub rect: Rect,
    pub action: Option<Action>,
    fill: Option<Rgb>,
    line: Option<Rgb>,
    radius: f32,
    content: Content,
    color: Rgb,
}
#[derive(PartialEq)]
enum Content {
    Empty,
    Text(String, f32, bool),
    Icon(&'static str),
    Model(Handle<Image>),
}

pub(super) struct Layout {
    pub viewport: Rect,
    pub list: Rect,
    pub scale: f32,
    origin: Vec2,
}
impl Layout {
    pub fn new(wh: Vec2) -> Self {
        let scale = (wh.x / 1220.).min(wh.y / 754.).max(0.1);
        let origin = (wh - Vec2::new(1200., 734.) * scale) * 0.5;
        let area = |p: Vec2, size: Vec2| Rect::from_corners(origin + p * scale, origin + (p + size) * scale);
        Self {
            viewport: area(Vec2::new(14., 70.), Vec2::new(734., 577.)),
            list: area(Vec2::new(778., 134.), Vec2::new(386., 210.)),
            scale,
            origin,
        }
    }
    fn rect(&self, [x, y, w, h]: [f32; 4]) -> Rect {
        Rect::from_corners(
            self.origin + Vec2::new(x, y) * self.scale,
            self.origin + Vec2::new(x + w, y + h) * self.scale,
        )
    }
}

struct Panel<'a> {
    layout: &'a Layout,
    style: &'a StudioTheme,
    items: Vec<Control>,
    hover: Option<Action>,
}

impl Panel<'_> {
    fn add(&mut self, rect: [f32; 4], fill: Option<Rgb>, line: Option<Rgb>, radius: f32) -> &mut Control {
        self.items.push(Control {
            rect: self.layout.rect(rect),
            action: None,
            fill,
            line,
            radius: radius * self.layout.scale,
            content: Content::Empty,
            color: self.style.text,
        });
        self.items.last_mut().unwrap()
    }
    fn text(&mut self, rect: [f32; 4], s: impl Into<String>, size: f32, color: Rgb) {
        let px = size * self.layout.scale;
        let c = self.add(rect, None, None, 0.);
        c.content = Content::Text(s.into(), px, false);
        c.color = color;
    }
    fn button(&mut self, r: [f32; 4], action: Action, active: bool) -> &mut Control {
        let style = self.style;
        let hover = self.hover == Some(action);
        let fill = match (active, hover) {
            (true, true) => style.highlight,
            (true, false) => style.accent,
            (false, true) => style.hover,
            (false, false) => style.button,
        };
        let c = self.add(r, Some(fill), Some(if hover || active { style.accent } else { style.border }), 9.);
        c.action = Some(action);
        c.color = if active { style.ink } else { style.text };
        c
    }
    fn icon(&mut self, r: [f32; 4], glyph: &'static str, action: Action, active: bool) {
        self.button(r, action, active).content = Content::Icon(glyph);
    }
    fn label(&mut self, r: [f32; 4], title: &str, action: Action, active: bool) {
        let px = 16. * self.layout.scale;
        self.button(r, action, active).content = Content::Text(title.into(), px, true);
    }
    fn glyph(&mut self, r: [f32; 4], name: &'static str, color: Rgb) {
        let c = self.add(r, None, None, 0.);
        c.content = Content::Icon(name);
        c.color = color;
    }
    fn field(
        &mut self,
        y: f32,
        title: &str,
        value: &str,
        action: Action,
        menu: Option<Menu>,
        edit: Option<&TextEntry>,
    ) {
        let style = self.style;
        self.text([784., y, 110., 42.], title, 18., style.text);
        let c = self.button([903., y, 258., 42.], action, false);
        c.fill = Some(if edit.is_some_and(|e| e.replace) { style.active } else { style.ink });
        if edit.is_some() {
            c.line = Some(style.accent);
        }
        let display = if value.chars().count() > 22 {
            format!("…{}", value.chars().skip(value.chars().count() - 21).collect::<String>())
        } else {
            value.into()
        };
        self.text([915., y, 200., 42.], display, 17., if edit.is_some() { style.accent } else { style.text });
        if let Some(m) = menu {
            let c = self.button([1121., y + 2., 38., 38.], Action::Toggle(m), false);
            c.content = Content::Icon("down");
            c.fill = None;
            c.line = None;
        }
    }
}

fn caption(t: &str, count: usize) -> String {
    if t.chars().count() <= count {
        t.into()
    } else {
        format!("{}…", t.chars().take(count.saturating_sub(1)).collect::<String>())
    }
}

fn hint(s: &Session, hover: Option<Action>) -> String {
    use Action::*;
    if s.saving {
        return "Saving the reviewed model…".into();
    }
    if let Some(error) = &s.error {
        return caption(error, 76);
    }
    if s.entry.is_some() {
        return "Type a name   •   Enter to keep   •   Esc to discard   •   Tab to switch fields".into();
    }
    match hover {
        Some(New) => "Create a selection and brush it onto the model   •   N",
        Some(Remove) => "Return this selection to the body",
        Some(Undo) => "Undo the last change   •   Ctrl Z",
        Some(Redo) => "Redo the last change   •   Ctrl Y",
        Some(Through) => "Paint through to the back instead of visible faces only   •   T",
        Some(Brush(self::Brush::Pick)) => "Select a part by clicking on the model   •   V",
        Some(Brush(self::Brush::Assign)) => "Paint faces into this part   •   B",
        Some(Brush(self::Brush::Erase)) => "Brush faces back to the body   •   E",
        Some(Pair) => "Place a matching pair when reusing this part from My Parts",
        Some(Focus(Field::Kind)) => "Enter your own type or choose one from the list",
        Some(Reset) => "Center the model and reset the camera   •   F",
        Some(Abort) => "Cancel without saving or replacing anything   •   Esc",
        Some(Commit) if s.whole() => "Save the creature in Sculptiary and each selection in My Parts",
        Some(Commit) => "Save in My Parts and choose where to attach it",
        _ if s.tool != self::Brush::Pick => "Drag to paint   •   Shift + wheel for size   •   Right drag to rotate",
        _ if s.whole() => "Click to select   •   Right drag to rotate   •   Scroll to zoom   •   Middle drag to pan",
        _ => "Right drag to rotate   •   Wheel to zoom   •   Middle drag to pan",
    }
    .into()
}
pub(super) fn build(
    layout: &Layout,
    style: &StudioTheme,
    s: &Session,
    model: Handle<Image>,
    hover: Option<Action>,
    mouse: Option<Vec2>,
) -> Vec<Control> {
    let mut p = Panel { style, layout, items: Vec::with_capacity(75), hover };
    p.add([0., 0., 1200., 734.], Some(style.panel), Some(style.rim), 21.);
    p.text([30., 8., 236., 52.], if s.whole() { "Identify parts" } else { "Import part" }, 29., style.text);
    p.add([250., 18., 1., 32.], Some(style.border), None, 0.);
    p.glyph([267., 14., 41., 41.], "glb", style.muted);
    p.text([316., 9., 790., 50.], caption(s.draft.filename(), 62), 19., style.muted);
    p.icon([1142., 13., 42., 40.], "close", Action::Abort, false);
    p.add([12., 68., 738., 581.], Some(style.ink), Some(style.border), 15.);
    p.add([14., 70., 734., 577.], None, None, 13.).content = Content::Model(model);
    p.add([761., 68., 425., 581.], Some(style.recess), Some(style.border), 15.);
    for (i, (name, action)) in
        [("frame", Action::Reset), ("redo", Action::Redo), ("undo", Action::Undo)].into_iter().enumerate()
    {
        p.icon([684. - i as f32 * 52., 88., 44., 42.], name, action, false);
    }
    let form_y = if s.whole() {
        for (i, (glyph, b)) in
            [("select", Brush::Pick), ("brush", Brush::Assign), ("erase", Brush::Erase)].into_iter().enumerate()
        {
            p.icon([32., 88. + i as f32 * 51., 46., 46.], glyph, Action::Brush(b), s.tool == b);
        }
        if s.tool != Brush::Pick {
            p.icon([32., 250., 46., 42.], "minus", Action::Resize(-1), false);
            p.icon([32., 298., 46., 42.], "plus", Action::Resize(1), false);
            p.label(
                [32., 590., 153., 39.],
                if s.through { "Paint through" } else { "Visible faces" },
                Action::Through,
                s.through,
            );
            // Typing a label after New must not show a paint cursor.
            if let Some(at) = mouse
                .filter(|&at| layout.viewport.contains(at) && hover.is_none() && s.menu.is_none() && s.entry.is_none())
            {
                let size = Vec2::splat(2. * s.radius * layout.scale);
                let ring =
                    p.add([0.; 4], None, Some(if s.tool == Brush::Erase { style.warning } else { style.accent }), 200.);
                ring.rect = Rect::from_center_size(at, size);
            }
        }
        p.text([783., 81., 205., 44.], "Selections", 23., style.text);
        p.text([957., 81., 89., 44.], format!("{}", s.plan.groups.len()), 17., style.muted);
        if s.current != 0 {
            p.icon([1061., 82., 44., 40.], "minus", Action::Remove, false);
        }
        p.icon([1116., 82., 44., 40.], "plus", Action::New, false);
        p.add([779., 134., 384., 210.], Some(style.ink), Some(style.border), 11.);
        for (index, tag) in s.plan.groups.iter().enumerate().skip(s.first).take(5) {
            let y = 138. + (index - s.first) as f32 * 40.4;
            let selected = index == s.current;
            let action = Action::Pick(index);
            let c = p.button([784., y, 334., 38.], action, selected);
            if !selected {
                c.line = None;
                if hover != Some(action) {
                    c.fill = None;
                }
            }
            let color = if selected { style.ink } else { style.text };
            p.add([797., y + 11., 15., 15.], Some(if selected { style.active } else { group_color(index) }), None, 10.);
            let label =
                if index == 0 && tag.label != "Body" { format!("Body · {}", tag.label) } else { tag.label.clone() };
            p.text([826., y, 247., 38.], caption(&label, 24), 17., color);
            if selected {
                p.glyph([1078., y + 2., 32., 32.], "check", style.ink);
            }
        }
        if s.plan.groups.len() > 5 {
            p.icon([1124., 139., 33., 34.], "up", Action::Scroll(-1), false);
            p.icon([1124., 305., 33., 34.], "down", Action::Scroll(1), false);
            let t = s.first as f32 / (s.plan.groups.len() - 5) as f32;
            p.add([1138., 180., 5., 117.], Some(style.panel), None, 3.);
            p.add([1138., 180. + t * 79., 5., 38.], Some(style.muted), None, 3.);
        }
        p.add([783., 364., 377., 1.], Some(style.border), None, 1.);
        385.
    } else {
        p.text([784., 154., 360., 44.], "My Parts", 25., style.text);
        p.text([784., 203., 360., 38.], "One reusable mesh", 18., style.muted);
        p.text(
            [784., 242., 360., 36.],
            format!("{} vertices   •   {} triangles", s.draft.mesh().vertices.len(), s.plan.assignments.len()),
            16.,
            style.muted,
        );
        p.add([783., 306., 377., 1.], Some(style.border), None, 1.);
        // Leave room above Category for both columns of the full menu.
        357.
    };
    let t = &s.plan.groups[s.current];
    let field = |p: &mut Panel, what, title, y, value: &str, menu| {
        let edit = s.entry.as_ref().filter(|e| e.field == what);
        let display = edit.map_or_else(|| value.to_string(), |e| e.display(22));
        p.field(y, title, &display, Action::Focus(what), menu, edit);
    };
    field(&mut p, Field::Label, "Label", form_y, &t.label, None);
    p.field(form_y + 60., "Category", t.category.title(), Action::Toggle(Menu::Category), Some(Menu::Category), None);
    field(&mut p, Field::Kind, "Type", form_y + 120., &t.kind, Some(Menu::Types));
    p.text([784., form_y + 181., 263., 40.], "Mirror on reuse", 18., style.text);
    let x = 1091.;
    let y = form_y + 186.;
    let switch = p.button([x, y, 68., 33.], Action::Pair, t.paired);
    switch.radius = 18. * layout.scale;
    p.add(
        [x + if t.paired { 39. } else { 4. }, y + 4., 25., 25.],
        Some(if t.paired { style.ink } else { style.muted }),
        None,
        14.,
    );
    p.text([31., 662., 745., 53.], hint(s, hover), 15., if s.error.is_some() { style.warning } else { style.muted });
    p.label([795., 667., 154., 48.], "Cancel", Action::Abort, false);
    let px = 18. * layout.scale;
    let ok = p.button([965., 667., 199., 48.], Action::Commit, true);
    ok.fill = Some(if hover == Some(Action::Commit) { style.accent } else { style.highlight });
    ok.line = None;
    ok.content = Content::Text(
        if s.saving {
            "Saving…"
        } else if s.whole() {
            "Import creature"
        } else {
            "Import part"
        }
        .into(),
        px,
        true,
    );
    if let Some(menu) = s.menu {
        let entries = match menu {
            Menu::Category => PartCategory::ALL
                .into_iter()
                .map(|c| (c.title(), Action::Category(c), t.category == c))
                .collect::<Vec<_>>(),
            Menu::Types => t.category.types().iter().map(|&ty| (ty, Action::Kind(ty), t.kind == ty)).collect(),
        };
        let rows = entries.len().div_ceil(2);
        let base = form_y + if menu == Menu::Types { 120. } else { 60. } - rows as f32 * 41. - 17.;
        p.add([774., base, 400., rows as f32 * 41. + 13.], Some(style.ink), Some(style.border), 11.);
        for (i, (text, action, active)) in entries.into_iter().enumerate() {
            p.label([782. + (i % 2) as f32 * 193., base + 7. + (i / 2) as f32 * 41., 190., 38.], text, action, active);
        }
    }
    p.items
}
#[allow(clippy::too_many_arguments)]
fn draw(
    commands: &mut Commands,
    images: &mut Assets<Image>,
    skin: &mut icons::Skin,
    root: Entity,
    index: usize,
    item: &Control,
    scale: f32,
    fonts: &ui::StudioFonts,
) -> Entity {
    let r = item.rect;
    let mut node = Node {
        position_type: PositionType::Absolute,
        left: px(r.min.x),
        top: px(r.min.y),
        width: px(r.width()),
        height: px(r.height()),
        align_items: AlignItems::Center,
        justify_content: JustifyContent::Center,
        overflow: Overflow::clip(),
        border_radius: BorderRadius::all(px(item.radius)),
        ..default()
    };
    let rgb = |[r, g, b]: Rgb| Color::srgb_u8(r, g, b);
    if item.line.is_some() {
        node.border = UiRect::all(px((1.5 * scale).max(1.)));
    }
    if matches!(item.content, Content::Text(_, _, false)) {
        node.justify_content = JustifyContent::FlexStart;
    }
    let mut e = commands.spawn((node, ChildOf(root), ZIndex(index as i32 + 1), Pickable::IGNORE));
    if let Some(c) = item.fill {
        e.insert(BackgroundColor(rgb(c)));
    }
    if let Some(c) = item.line {
        e.insert(BorderColor::all(rgb(c)));
    }
    match &item.content {
        Content::Empty => {}
        Content::Text(text, size, centered) => {
            let font = if *centered || *size >= 22. * scale || (item.color == skin.theme.text && *size >= 18. * scale) {
                &fonts.bold
            } else {
                &fonts.regular
            };
            e.with_child((
                Text::new(text.clone()),
                TextFont::from(font.clone()).with_font_size(*size),
                TextColor(rgb(item.color)),
                TextLayout::no_wrap(),
                Pickable::IGNORE,
            ));
        }
        Content::Icon(key) => {
            let wh = px(r.size().min_element() * 0.57);
            e.with_child((
                skin.node(key, rgb(item.color), images),
                Node { width: wh, height: wh, ..default() },
                Pickable::IGNORE,
            ));
        }
        Content::Model(handle) => {
            e.insert(ImageNode::new(handle.clone()));
        }
    }
    e.id()
}

pub(super) fn render(
    commands: &mut Commands,
    images: &mut Assets<Image>,
    review: &mut ImportReview,
    skin: &mut icons::Skin,
    layout: &Layout,
    items: Vec<Control>,
    fonts: &ui::StudioFonts,
) {
    let root = *review.root.get_or_insert_with(|| {
        commands
            .spawn((
                Node { width: percent(100), height: percent(100), ..default() },
                GlobalZIndex(200),
                Pickable::IGNORE,
                BackgroundColor(theme::rgb(skin.theme.ink).with_alpha(0.86)),
            ))
            .id()
    });
    if skin.changed() {
        commands.entity(root).insert(BackgroundColor(theme::rgb(skin.theme.ink).with_alpha(0.86)));
        review.last.clear();
    }
    // Reuse stable controls while orbiting, brushing and typing.
    for (i, item) in items.iter().enumerate() {
        if review.last.get(i) == Some(item) {
            continue;
        }
        let e = draw(commands, images, skin, root, i, item, layout.scale, fonts);
        if let Some(old) = review.entities.get_mut(i) {
            commands.entity(*old).try_despawn();
            *old = e;
        } else {
            review.entities.push(e);
        }
    }
    for entity in review.entities.drain(items.len()..) {
        commands.entity(entity).try_despawn();
    }
    review.last = items;
}
