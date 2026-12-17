//! Modal review. Opening this window never replaces the current subject.
//! The importer consumes the proposal only when the artist accepts it.
use super::*;
use bevy::input::{keyboard::KeyboardInput, ButtonState};
use blender::ImportDraft;
use ferracotta_core::{ImportMode, ImportPlan, PartCategory, PartTag};
mod panel;
#[cfg(test)]
mod tests;
mod view;
use panel::{Control, Layout};
use view::View;

#[derive(Default, Resource)]
pub struct ImportReview {
    current: Option<Session>,
    root: Option<Entity>,
    last: Vec<Control>,
    entities: Vec<Entity>,
}

impl ImportReview {
    /// Start from the converter's suggestions or a previously reviewed plan.
    pub fn open(&mut self, draft: ImportDraft, plan: Option<ImportPlan>) -> Result<(), String> {
        let plan = plan.unwrap_or_else(|| draft.plan().clone());
        plan.check(draft.plan())?;
        self.current = Some(Session::new(draft, plan));
        Ok(())
    }
    pub fn active(&self) -> bool {
        self.current.is_some()
    }
    pub(super) fn take_request(&mut self) -> Option<(ImportDraft, ImportPlan)> {
        let session = self.current.as_mut()?;
        if !std::mem::take(&mut session.accept) {
            return None;
        }
        session.saving = true;
        Some((session.draft.clone(), session.plan.clone()))
    }
    pub(super) fn finish(&mut self, error: Option<String>) {
        if let (Some(e), Some(s)) = (error, self.current.as_mut()) {
            s.saving = false;
            s.error = Some(e);
        } else {
            self.current = None;
        }
    }
}

pub(super) fn closed(review: Res<ImportReview>) -> bool {
    !review.active()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Brush {
    Pick,
    Assign,
    Erase,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Field {
    Label,
    Kind,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Menu {
    Category,
    Types,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Action {
    Abort,
    Commit,
    Brush(Brush),
    Through,
    Reset,
    Undo,
    Redo,
    New,
    Remove,
    Pick(usize),
    Scroll(i32),
    Focus(Field),
    Toggle(Menu),
    Category(PartCategory),
    Kind(&'static str),
    Pair,
    Resize(i32),
}

fn group_color(index: usize) -> [u8; 3] {
    const COLORS: [[u8; 3]; 10] = [
        [159, 182, 199],
        [255, 182, 153],
        [154, 196, 255],
        [247, 201, 112],
        [187, 168, 238],
        [162, 217, 226],
        [239, 158, 204],
        [176, 216, 123],
        [243, 158, 115],
        [203, 177, 168],
    ];
    COLORS[index % COLORS.len()]
}

struct TextEntry {
    field: Field,
    buffer: String,
    cursor: usize,
    replace: bool,
}

impl TextEntry {
    fn key(&mut self, event: &KeyboardInput, ctrl: bool) {
        let len = self.buffer.chars().count();
        match event.key_code {
            KeyCode::KeyA if ctrl => {
                self.replace = true;
                self.cursor = len;
                return;
            }
            KeyCode::ArrowLeft => self.cursor = if self.replace { 0 } else { self.cursor.saturating_sub(1) },
            KeyCode::ArrowRight => self.cursor = if self.replace { len } else { (self.cursor + 1).min(len) },
            KeyCode::Home => self.cursor = 0,
            KeyCode::End => self.cursor = len,
            KeyCode::Backspace | KeyCode::Delete => {
                if self.replace {
                    self.buffer.clear();
                    self.cursor = 0;
                } else {
                    let before = event.key_code == KeyCode::Backspace;
                    if before && self.cursor == 0 {
                        return;
                    }
                    self.cursor -= usize::from(before);
                    if let Some((index, _)) = self.buffer.char_indices().nth(self.cursor) {
                        self.buffer.remove(index);
                    }
                }
            }
            _ if !ctrl => {
                let Some(text) = &event.text else {
                    return;
                };
                let limit = if self.field == Field::Label { 48 } else { 32 };
                for c in text.chars().filter(|c| !c.is_control()) {
                    if self.replace {
                        self.buffer.clear();
                        self.cursor = 0;
                        self.replace = false;
                    }
                    if self.buffer.chars().count() >= limit {
                        break;
                    }
                    let index = self.buffer.char_indices().nth(self.cursor).map_or(self.buffer.len(), |v| v.0);
                    self.buffer.insert(index, c);
                    self.cursor += 1;
                }
            }
            _ => return,
        }
        self.replace = false;
    }
}

struct Session {
    draft: ImportDraft,
    plan: ImportPlan,
    view: View,
    current: usize,
    first: usize,
    tool: Brush,
    through: bool,
    radius: f32,
    previous: Option<Vec2>,
    last_paint: Option<Vec2>,
    undo: Vec<(ImportPlan, usize)>,
    redo: Vec<(ImportPlan, usize)>,
    entry: Option<TextEntry>,
    menu: Option<Menu>,
    error: Option<String>,
    accept: bool,
    saving: bool,
    cancel: bool,
}

impl Session {
    fn new(draft: ImportDraft, plan: ImportPlan) -> Self {
        let current = plan
            .groups
            .iter()
            .position(|g| g.category == PartCategory::Ears)
            .unwrap_or_else(|| usize::from(plan.groups.len() > 1));
        let view = View::new(&draft);
        Self {
            draft,
            plan,
            view,
            current,
            first: current.saturating_sub(3),
            tool: Brush::Pick,
            through: false,
            radius: 26.,
            previous: None,
            last_paint: None,
            undo: vec![],
            redo: vec![],
            entry: None,
            menu: None,
            error: None,
            accept: false,
            saving: false,
            cancel: false,
        }
    }
    fn whole(&self) -> bool {
        self.plan.mode == ImportMode::Creature
    }
    fn checkpoint(&mut self) {
        self.error = None;
        if self.undo.len() >= 32 {
            self.undo.remove(0);
        }
        self.undo.push((self.plan.clone(), self.current));
        self.redo.clear();
    }
    fn select(&mut self, index: usize) {
        self.current = index.min(self.plan.groups.len() - 1);
        self.first = self
            .first
            .min(self.current)
            .max(self.current.saturating_sub(4))
            .min(self.plan.groups.len().saturating_sub(5));
        self.view.dirty = true;
    }
    fn history(&mut self, redo: bool) {
        let (src, dst) = if redo { (&mut self.redo, &mut self.undo) } else { (&mut self.undo, &mut self.redo) };
        if let Some((plan, index)) = src.pop() {
            dst.push((std::mem::replace(&mut self.plan, plan), self.current));
            self.select(index);
        }
    }
    fn focus(&mut self, field: Field) {
        let group = &self.plan.groups[self.current];
        let buffer = if field == Field::Label { group.label.clone() } else { group.kind.clone() };
        self.entry = Some(TextEntry { field, cursor: buffer.chars().count(), buffer, replace: true });
    }
    fn submit_text(&mut self) -> bool {
        let Some(entry) = self.entry.take() else { return true };
        let mut tag = self.plan.groups[self.current].clone();
        let s = entry.buffer.trim().to_string();
        match entry.field {
            Field::Label => tag.label = s,
            Field::Kind => tag.kind = s,
        }
        if let Err(e) = tag.validate() {
            self.error = Some(e.into());
            self.entry = Some(entry);
            return false;
        }
        self.error = None;
        if self.plan.groups[self.current] != tag {
            self.checkpoint();
            self.plan.groups[self.current] = tag;
        }
        true
    }
    fn act(&mut self, action: Action) {
        if self.saving {
            return;
        }
        if action == Action::Abort {
            self.cancel = true;
            return;
        }
        if !self.submit_text() {
            return;
        }
        let last = self.menu.take();
        self.last_paint = None;
        self.error = None;
        use Action::*;
        match action {
            Abort => unreachable!(),
            Commit => match self.plan.check(self.draft.plan()) {
                Ok(()) => self.accept = true,
                Err(e) => self.error = Some(e),
            },
            Undo => self.history(false),
            Redo => self.history(true),
            Reset => self.view.reset(),
            Brush(tool) => self.tool = tool,
            Through => self.through = !self.through,
            New => {
                if self.plan.groups.len() > ferracotta_core::blueprint::MAX_ATTACHMENTS {
                    self.error = Some("A creature can have up to 32 parts".into());
                    return;
                }
                self.checkpoint();
                let n = self.plan.groups.len();
                self.plan.groups.push(PartTag::new(&format!("Part {n}"), PartCategory::Other));
                self.select(n);
                self.tool = self::Brush::Assign;
                self.focus(Field::Label);
            }
            Remove if self.current > 0 => {
                self.checkpoint();
                self.plan.remove(self.current);
                self.select(self.current.saturating_sub(1));
                self.tool = self::Brush::Pick;
            }
            Remove => {}
            Pick(i) => self.select(i),
            Resize(steps) => self.radius = (self.radius * 1.22f32.powi(steps)).clamp(4., 100.),
            Scroll(d) => {
                self.first = self.first.saturating_add_signed(d as isize).min(self.plan.groups.len().saturating_sub(5))
            }
            Focus(field) => self.focus(field),
            Toggle(m) => self.menu = (last != Some(m)).then_some(m),
            Category(cat) => {
                self.checkpoint();
                let t = &mut self.plan.groups[self.current];
                t.category = cat;
                t.kind = cat.types()[0].into();
                t.paired = cat.paired();
            }
            Kind(name) => {
                self.checkpoint();
                self.plan.groups[self.current].kind = name.into();
            }
            Pair => {
                self.checkpoint();
                let t = &mut self.plan.groups[self.current];
                t.paired = !t.paired;
            }
        }
    }
    fn stroke(&mut self, uv: Vec2, radius: f32, pressed: bool) {
        if !self.whole() {
            return;
        }
        if self.tool == Brush::Pick {
            if pressed {
                if let Some(f) = self.view.pick(uv) {
                    self.select(self.plan.assignments[f] as usize);
                }
            }
            return;
        }
        if self.current == 0 && self.tool == Brush::Assign {
            self.error = Some("Select a part first or use + to create one".into());
            return;
        }
        if pressed {
            self.checkpoint();
        }
        let prev = self.last_paint.replace(uv).unwrap_or(uv);
        let id = self.current as u8;
        self.view.stroke([prev, uv], radius, self.through, |i| {
            let slot = &mut self.plan.assignments[i];
            if self.tool == Brush::Assign {
                *slot = id;
            } else if *slot == id || id == 0 {
                *slot = 0;
            }
        });
        self.view.dirty = true;
    }
    fn keys(&mut self, input: &ButtonInput<KeyCode>, events: &mut MessageReader<KeyboardInput>) {
        if self.saving {
            events.clear();
            return;
        }
        let ctrl = input.pressed(KeyCode::ControlLeft) || input.pressed(KeyCode::ControlRight);
        let shift = input.pressed(KeyCode::ShiftLeft) || input.pressed(KeyCode::ShiftRight);
        for event in events.read().filter(|e| e.state == ButtonState::Pressed) {
            use KeyCode::*;
            if event.key_code == Escape {
                self.error = None;
                if self.entry.take().is_none() && self.menu.take().is_none() {
                    self.act(Action::Abort);
                }
            } else if let Some(e) = &mut self.entry {
                match event.key_code {
                    Enter | NumpadEnter => {
                        self.submit_text();
                    }
                    Tab => {
                        let next = if e.field == Field::Label { Field::Kind } else { Field::Label };
                        self.act(Action::Focus(next));
                    }
                    _ => e.key(event, ctrl),
                }
            } else if !event.repeat {
                match event.key_code {
                    KeyZ if ctrl && shift => self.act(Action::Redo),
                    KeyZ if ctrl => self.act(Action::Undo),
                    KeyY if ctrl => self.act(Action::Redo),
                    KeyF => self.act(Action::Reset),
                    KeyN if self.whole() => self.act(Action::New),
                    KeyB if self.whole() => self.act(Action::Brush(Brush::Assign)),
                    KeyE if self.whole() => self.act(Action::Brush(Brush::Erase)),
                    KeyV if self.whole() => self.act(Action::Brush(Brush::Pick)),
                    KeyT if self.whole() => self.act(Action::Through),
                    BracketLeft => self.act(Action::Resize(-1)),
                    BracketRight => self.act(Action::Resize(1)),
                    Tab => self.act(Action::Focus(Field::Label)),
                    Enter | NumpadEnter => self.act(Action::Commit),
                    _ => {}
                }
            }
        }
    }
}

/// Own the input while a proposal is visible. Opening and closing cannot
/// click through to the normal editor or leave keyboard text in its queue.
#[allow(clippy::too_many_arguments)]
pub(super) fn update(
    mut commands: Commands,
    mut review: ResMut<ImportReview>,
    mut skin: icons::Skin,
    fonts: Res<ui::StudioFonts>,
    windows: Query<&Window>,
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    mut events: MessageReader<KeyboardInput>,
    mut wheel: MessageReader<MouseWheel>,
    mut images: ResMut<Assets<Image>>,
) {
    let review = &mut *review;
    let Some(s) = review.current.as_mut() else {
        if let Some(root) = review.root.take() {
            commands.entity(root).try_despawn();
        }
        review.last.clear();
        review.entities.clear();
        events.clear();
        wheel.clear();
        return;
    };
    let Ok(window) = windows.single() else { return };
    let layout = Layout::new(window.size());
    if skin.theme.is_changed() {
        s.view.size = UVec2::ZERO;
    }
    let mouse = window.cursor_position();
    s.keys(&keys, &mut events);
    let scroll = wheel
        .read()
        .map(|ev| if ev.unit == bevy::input::mouse::MouseScrollUnit::Line { ev.y } else { ev.y / 48. })
        .sum::<f32>();
    let previous = std::mem::replace(&mut s.previous, mouse);
    let left = buttons.pressed(MouseButton::Left);
    let pressed = buttons.just_pressed(MouseButton::Left);
    if !left {
        s.last_paint = None;
    }
    let mut hover = None;
    if let Some(cursor) = mouse.filter(|_| !s.saving) {
        let hit = review.last.iter().rev().find(|item| item.action.is_some() && item.rect.contains(cursor));
        hover = hit.and_then(|item| item.action);
        if scroll.abs() > 0.001 && layout.list.contains(cursor) && s.whole() {
            s.act(Action::Scroll(if scroll > 0. { -1 } else { 1 }));
        }
        let popup = s.menu.is_some();
        if pressed {
            if let Some(action) = hover {
                if !popup || matches!(action, Action::Category(_) | Action::Kind(_) | Action::Toggle(_) | Action::Abort)
                {
                    s.act(action);
                } else {
                    s.menu = None;
                }
            } else if popup {
                s.menu = None;
            } else {
                s.submit_text();
            }
        }
        if !popup && hover.is_none() && layout.viewport.contains(cursor) && s.entry.is_none() {
            let delta = cursor - previous.unwrap_or(cursor);
            let wh = layout.viewport.size();
            let uv = (cursor - layout.viewport.min) / wh;
            if buttons.pressed(MouseButton::Right) && delta != Vec2::ZERO {
                s.view.orbit(delta / layout.scale);
            } else if buttons.pressed(MouseButton::Middle) && delta != Vec2::ZERO {
                s.view.pan(delta / wh);
            }
            if scroll.abs() > 0.001 {
                if keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight) {
                    s.act(Action::Resize(if scroll > 0. { 1 } else { -1 }));
                } else {
                    s.view.zoom(scroll, uv - Vec2::splat(0.5));
                }
            }
            if pressed || (left && s.last_paint.is_some() && delta != Vec2::ZERO) {
                s.view.project(wh, &skin.theme);
                s.stroke(uv, s.radius * layout.scale * s.view.size.x as f32 / wh.x, pressed);
            }
        }
    }
    if s.cancel {
        review.current = None;
        if let Some(root) = review.root.take() {
            commands.entity(root).try_despawn();
        }
        review.last.clear();
        review.entities.clear();
        return;
    }
    s.view.project(layout.viewport.size(), &skin.theme);
    let handle = s.view.texture(&mut images, &s.plan, s.current, &skin.theme);
    let items = panel::build(&layout, &skin.theme, s, handle, hover, mouse);
    if review.last != items || skin.changed() {
        panel::render(&mut commands, &mut images, review, &mut skin, &layout, items, &fonts);
    }
}
